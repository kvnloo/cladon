"""Regression tests for pathlib.Path inputs and gzipped FASTA parsing."""
from __future__ import annotations

import gzip
import zlib
import os
import threading
import time
from pathlib import Path

import pytest

import cladon
from cladon.io import parse_fasta, write_fasta


def test_parse_and_write_fasta_accept_path_and_gzip(tmp_path: Path):
    recs = [
        ("seq1", "ACGTACGTACGTACGTACGT"),
        ("seq2", "ACGTACGAACGTACGTACGT"),
    ]
    plain = tmp_path / "in.fa"
    write_fasta(plain, recs)
    assert parse_fasta(plain) == recs

    gz = tmp_path / "in.fa.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as f:
        for nm, sq in recs:
            f.write(f">{nm}\n{sq}\n")
    assert parse_fasta(gz) == recs
    assert parse_fasta(str(gz)) == recs


def test_engine_apis_accept_pathlib_and_gzip_inputs(tmp_path: Path):
    base_recs = [
        ("t1", "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSEQVQEELLSSQVTQELRA"),
        ("t2", "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWQSGQRWELALGRFWDYLRWVQTLSDQVQEELLSSQVTQELRA"),
        ("t3", "MKVLWAALLVTFLAGCQAKVEQAVETEPEPELRQQTEWKSGQRWELALGRFWDYLRWVQTLSEQVQEELLSTQVTQELRA"),
    ]
    fa_gz = tmp_path / "seqs.fa.gz"
    with gzip.open(fa_gz, "wt", encoding="utf-8") as f:
        for nm, sq in base_recs:
            f.write(f">{nm}\n{sq}\n")

    s3_gz = tmp_path / "struct.3di.fa.gz"
    with gzip.open(s3_gz, "wt", encoding="utf-8") as f:
        for nm, sq in base_recs:
            f.write(f">{nm}\n{'D' * len(sq)}\n")

    msa = cladon.align(fa_gz, device="cpp_lite", run_null_calibration=False, struct_3di=s3_gz)
    assert msa.stats["used_direct_3di"] == 3

    aln_path = tmp_path / "aligned.fa"
    msa.to_fasta(aln_path)
    tree = cladon.infer_tree(aln_path, device="cpp_lite")
    assert tree.newick.endswith(";")

    extra_gz = tmp_path / "extra.fa.gz"
    with gzip.open(extra_gz, "wt", encoding="utf-8") as f:
        f.write(f">t4\n{base_recs[0][1]}\n")
    added = cladon.add_to_alignment(aln_path, extra_gz, device="cpp_lite")
    assert len(added.names) == 4


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFO requires POSIX os.mkfifo")
@pytest.mark.parametrize("compressed", [False, True])
def test_parse_fasta_reads_non_seekable_fifo_in_single_open(tmp_path: Path, compressed: bool):
    recs = [("s1", "ACGTACGTACGT"), ("s2", "TGCATGCATGCA")]
    raw = "".join(f">{nm}\n{sq}\n" for nm, sq in recs).encode("utf-8")
    payload = gzip.compress(raw) if compressed else raw
    fifo = tmp_path / ("in.fa.gz" if compressed else "in.fa")
    os.mkfifo(fifo)

    def _writer() -> None:
        with open(fifo, "wb", buffering=0) as w:
            # Write 1 byte first to exercise short-read peek handling on pipes.
            w.write(payload[:1])
            time.sleep(0.01)
            w.write(payload[1:])

    t = threading.Thread(target=_writer, daemon=True)
    t.start()
    try:
        assert parse_fasta(fifo) == recs
    finally:
        t.join(timeout=5.0)
        assert not t.is_alive()


def test_parse_fasta_rejects_corrupt_or_truncated_gzip(tmp_path: Path):
    trunc = tmp_path / "trunc.fa.gz"
    trunc.write_bytes(gzip.compress(b">s1\nACGTACGT\n")[:10])
    with pytest.raises((EOFError, gzip.BadGzipFile, zlib.error, OSError)):
        parse_fasta(trunc)

    corrupt = tmp_path / "corrupt.fa.gz"
    corrupt.write_bytes(b"\x1f\x8b\x08\x00not_a_valid_gzip_payload")
    with pytest.raises((EOFError, gzip.BadGzipFile, zlib.error, OSError)):
        parse_fasta(corrupt)


def test_plain_fasta_parse_does_not_import_gzip(tmp_path: Path):
    import subprocess
    import sys

    fa = tmp_path / "plain.fa"
    fa.write_text(">s1\nACGTACGT\n", encoding="utf-8")
    code = (
        "import sys; from cladon.io import parse_fasta; "
        f"recs = parse_fasta({str(fa)!r}); "
        "assert recs == [('s1', 'ACGTACGT')]; "
        "assert 'gzip' not in sys.modules, sorted(m for m in sys.modules if 'gzip' in m)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
