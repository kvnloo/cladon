"""Regression tests for pathlib.Path inputs and gzipped FASTA parsing."""
from __future__ import annotations

import gzip
from pathlib import Path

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
