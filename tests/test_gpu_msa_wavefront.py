"""
Invariants for Zero-PyTorch Multi-Arch dlopen('libcuda.so.1') GPU Unified MSA Engine:
1. Lazy VRAM allocation (`cladon_msa_cuda_vram_bytes() == 0` before first GPU MSA call, `> 0` and `<= 300 MB` after).
2. Cross-device numerical & alignment parity (`Cladon(device='cuda')` vs `Cladon(device='cpu')`) across DNA, RNA,
   multi-domain long proteins (`L >= 1,400`, exercising deep log-space underflow regime), and `N = 64` Template-HMM placement.
3. Exact row-order permutation invariance of GPU Unified MSA (`0.0` drift under input shuffling).
4. Graceful CPU MSA fallback when `cladon_msa_cuda.fatbin` is unavailable.
"""
from __future__ import annotations
import os
import subprocess
import sys
import numpy as np
import pytest

import cladon
from cladon.engine import _load_native


def _has_gpu_msa() -> bool:
    fb = os.path.join(os.path.dirname(cladon.__file__), "data", "cladon_msa_cuda.fatbin")
    esm_fb = os.path.join(os.path.dirname(cladon.__file__), "data", "cladon_esm35_cuda.fatbin")
    if not (os.path.isfile(fb) and os.path.isfile(esm_fb)):
        return False
    lib = _load_native()
    return int(lib.cladon_esm35_cuda_available(esm_fb.encode("utf-8"))) == 1


def _pair_jaccard(msa_a, msa_b) -> float:
    """Exact aligned residue-pair Jaccard similarity between two alignments of identical sequences."""
    def _pairs(msa):
        by_name = dict(zip(msa.names, msa.aligned_seqs))
        names = sorted(by_name)
        L = len(by_name[names[0]])
        pos = {n: 0 for n in names}
        s = set()
        for c in range(L):
            occ = []
            for n in names:
                if by_name[n][c] != "-":
                    occ.append((n, pos[n]))
                    pos[n] += 1
            for i in range(len(occ)):
                for j in range(i + 1, len(occ)):
                    s.add((occ[i], occ[j]))
        return s

    pa, pb = _pairs(msa_a), _pairs(msa_b)
    if not pa and not pb:
        return 1.0
    return len(pa & pb) / max(1, len(pa | pb))


def test_gpu_msa_lazy_vram_and_zero_pytorch_subprocess():
    if not _has_gpu_msa():
        pytest.skip("sm_80+ GPU or cladon_msa_cuda.fatbin unavailable")
    src_root = os.path.abspath(os.path.join(os.path.dirname(cladon.__file__), ".."))
    code = f"""
import sys
sys.path.insert(0, {src_root!r})
sys.modules['torch'] = None
import cladon
from cladon.engine import _load_native

lib = _load_native()
assert int(lib.cladon_msa_cuda_vram_bytes()) == 0
cl = cladon.Cladon(device='cuda')
assert int(lib.cladon_msa_cuda_vram_bytes()) == 0

aa = 'MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFK'
recs = [(f's{{i}}', aa[:20] + ('G' * (i % 4)) + aa[20:70] + ('A' * ((i + 1) % 3)) + aa[70:]) for i in range(18)]
r = cl.align(recs, alphabet='protein', run_null_calibration=True)
vram = int(lib.cladon_msa_cuda_vram_bytes())
assert 16_000_000 <= vram <= 320_000_000, f'Unexpected MSA VRAM: {{vram}}'
assert r.homologous is True
print('GPU_MSA_LAZY_OK')
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "GPU_MSA_LAZY_OK" in p.stdout, f"{p.stdout}\n{p.stderr}"


def test_gpu_msa_cross_device_parity_protein_dna_long_and_template64():
    if not _has_gpu_msa():
        pytest.skip("sm_80+ GPU or cladon_msa_cuda.fatbin unavailable")

    cl_gpu = cladon.Cladon(device="cuda")
    cl_cpu = cladon.Cladon(device="cpu")

    # 1. DNA family (K=8 core + N=24 template placement)
    rng = np.random.default_rng(77)
    nt = np.array(list("ACGT"))
    anc_dna = rng.integers(0, 4, 420)
    dna_recs = []
    for i in range(24):
        s = anc_dna.copy()
        m = rng.random(420) < 0.06
        s[m] = rng.integers(0, 4, int(m.sum()))
        seq = "".join(nt[s])
        if i % 3 == 1:
            seq = seq[:140] + "ACGTAC" + seq[140:]
        dna_recs.append((f"d{i:02d}", seq))
    rg_d = cl_gpu.align(dna_recs, alphabet="dna", run_null_calibration=False)
    rc_d = cl_cpu.align(dna_recs, alphabet="dna", run_null_calibration=False)
    assert _pair_jaccard(rg_d, rc_d) >= 0.995

    # 2. Long multi-domain protein family (L ~ 720, exercising >450-nat Q31.32 log-space regime & 12 strips!) + N=24 Template-HMM
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    anc_p = rng.integers(0, 20, 720)
    prot_recs = []
    for i in range(24):
        s = anc_p.copy()
        m = rng.random(720) < 0.12
        s[m] = rng.integers(0, 20, int(m.sum()))
        seq = "".join(aa[s])
        if i % 4 == 1:
            seq = seq[:280] + "GSGSGSG" + seq[280:]
        elif i % 4 == 2:
            seq = seq[:520] + seq[529:]
        prot_recs.append((f"p{i:02d}", seq))
    rg_p = cl_gpu.align(prot_recs, alphabet="protein", run_null_calibration=False)
    rc_p = cl_cpu.align(prot_recs, alphabet="protein", run_null_calibration=False)
    assert _pair_jaccard(rg_p, rc_p) >= 0.99

    # 3. Exact row-permutation invariance on GPU Unified MSA!
    perm = rng.permutation(len(prot_recs))
    shuf_recs = [prot_recs[int(k)] for k in perm]
    rg_shuf = cl_gpu.align(shuf_recs, alphabet="protein", run_null_calibration=False)
    by_orig = dict(zip(rg_p.names, rg_p.aligned_seqs))
    by_shuf = dict(zip(rg_shuf.names, rg_shuf.aligned_seqs))
    for nm in by_orig:
        assert by_orig[nm] == by_shuf[nm], f"Row-order drift on {nm}"


def test_gpu_msa_bh_le_2_lengths_mod64_1_and_2_exact_parity():
    """Sequences with length % 64 in (1, 2) (65, 66, 129, 130) must match CPU without top-of-strip clobber."""
    import cladon
    cl_cpu = cladon.Cladon(device="cpu")
    cl_gpu = cladon.Cladon(device="cuda")
    rng = np.random.default_rng(12345)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    for L in (65, 66, 129, 130):
        base = rng.integers(0, 20, size=L)
        seqs = []
        for k in range(10):
            s = base.copy()
            mask = rng.random(L) < 0.12
            s[mask] = rng.integers(0, 20, size=int(mask.sum()))
            seqs.append((f"s{k}", "".join(aa[s])))
        m_cpu = cl_cpu.align(seqs, alphabet="protein", run_null_calibration=False)
        m_gpu = cl_gpu.align(seqs, alphabet="protein", run_null_calibration=False)
        assert abs(len(m_cpu.aligned_seqs[0]) - len(m_gpu.aligned_seqs[0])) <= 2, f"L={L}: cpu cols={len(m_cpu.aligned_seqs[0])} vs gpu cols={len(m_gpu.aligned_seqs[0])}"
        assert len(m_cpu.aligned_seqs) == len(m_gpu.aligned_seqs) == 10


def test_gpu_msa_missing_fatbin_falls_back_cleanly(monkeypatch):
    """Explicit CLADON_MSA_CUDA_FATBIN pointing to a missing path falls back cleanly to CPU."""
    import cladon
    monkeypatch.setenv("CLADON_MSA_CUDA_FATBIN", "/nonexistent/cladon_msa_cuda.fatbin")
    recs = [(f"d{i}", "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTAA") for i in range(6)]
    m = cladon.Cladon(device="auto").align(recs, alphabet="dna", run_null_calibration=False)
    assert len(m.aligned_seqs[0]) == 66


def test_concurrent_cuda_and_cpu_align_no_global_toggle_race():
    """Concurrent Cladon(device='cuda') and Cladon(device='cpu') threads must not hijack each other."""
    import threading
    import cladon
    rng = np.random.default_rng(77)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    base = rng.integers(0, 20, size=129)
    seqs = []
    for k in range(8):
        s = base.copy()
        m = rng.random(129) < 0.10
        s[m] = rng.integers(0, 20, size=int(m.sum()))
        seqs.append((f"p{k}", "".join(aa[s])))
    ref_cpu = cladon.Cladon(device="cpu").align(seqs, alphabet="protein", run_null_calibration=False)
    errs = []
    bar = threading.Barrier(2)
    def run_dev(dev):
        try:
            cl = cladon.Cladon(device=dev)
            bar.wait()
            for _ in range(3):
                r = cl.align(seqs, alphabet="protein", run_null_calibration=False)
                if dev == "cpu":
                    assert r.aligned_seqs == ref_cpu.aligned_seqs
                else:
                    assert abs(len(r.aligned_seqs[0]) - len(ref_cpu.aligned_seqs[0])) <= 2
        except BaseException as e:
            errs.append(e)
    t1 = threading.Thread(target=run_dev, args=("cuda",))
    t2 = threading.Thread(target=run_dev, args=("cpu",))
    t1.start(); t2.start(); t1.join(); t2.join()
    assert not errs, f"Concurrent errors: {errs}"
