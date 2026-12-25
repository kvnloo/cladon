import hashlib
import os
import subprocess
import sys
import time
import numpy as np
import cladon


def test_large_bucket_kb_above_256_aligns_shifted_subfamily_domain_and_thread_exact():
    """Large subfamily domain with 340 carriers and variable linkers must align accurately (>= 0.85 modal share) and stay row-order invariant."""
    rg = np.random.default_rng(20261224)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    core_l = rg.choice(aa, 60)
    core_r = rg.choice(aa, 140)
    sub_dom = rg.choice(aa, 36)

    # 1,200 sequences: 860 canonical full-length (60 + 140 = 200 aa) and 340 carriers
    # (60 L + 1..24 variable linker + 36 conserved subfamily domain + 25..2 linker + 28 R = 149 aa < 200 aa).
    # 1,200 sequences: 860 canonical full-length (200 aa) and 340 carriers with variable-linker 36-aa subfamily domain.
    recs = []
    dom_ranges = {}
    for i in range(1200):
        l_mut = core_l.copy()
        m1 = rg.random(60) < 0.06; l_mut[m1] = rg.choice(aa, int(m1.sum()))
        r_mut = core_r.copy()
        m2 = rg.random(140) < 0.06; r_mut[m2] = rg.choice(aa, int(m2.sum()))
        if i < 340:
            d_mut = sub_dom.copy()
            md = rg.random(36) < 0.04; d_mut[md] = rg.choice(aa, int(md.sum()))
            ln = 1 + (i % 24)
            pad_l = "".join(rg.choice(aa, ln))
            pad_r = "".join(rg.choice(aa, 25 - ln))
            seq = "".join(l_mut) + pad_l + "".join(d_mut) + pad_r + "".join(r_mut[:28])
            dom_ranges[f"s{i:04d}"] = 60 + ln
        else:
            seq = "".join(l_mut) + "".join(r_mut)
        recs.append((f"s{i:04d}", seq))

    cl = cladon.Cladon(device="cpp_lite")
    res = cl.align(recs, alphabet="protein", run_null_calibration=False)
    amap = dict(zip(res.names, res.aligned_seqs))

    col_pos = {}
    for nm, st0 in dom_ranges.items():
        cols = [c for c, ch in enumerate(amap[nm]) if ch != "-"]
        col_pos[nm] = cols[st0 : st0 + 36]
    mat = np.array([col_pos[f"s{i:04d}"] for i in range(340)], dtype=np.int32)
    modal_shares = [np.bincount(mat[:, j]).max() / 340.0 for j in range(36)]
    assert float(np.mean(modal_shares)) >= 0.85, f"K_b=340 domain failed to align: mean modal share={np.mean(modal_shares):.3f}"

    shuf = list(recs)
    np.random.default_rng(77).shuffle(shuf)
    res_shuf = cl.align(shuf, alphabet="protein", run_null_calibration=False)
    smap = dict(zip(res_shuf.names, res_shuf.aligned_seqs))
    assert all(amap[k] == smap[k] for k in amap)

def test_competing_domain_swap_pair_hmm_no_posterior_wipeout():
    """Domain-swapped multi-domain proteins (>= 600 aa) must retain full larger-domain recall (regression guard for linear-DP underflow)."""
    rg = np.random.default_rng(100)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    S = "".join(rg.choice(aa, 300))
    B_arr = rg.choice(aa, 450)
    B = "".join(B_arr)
    B_m = B_arr.copy(); m1 = rg.random(450) < 0.05; B_m[m1] = rg.choice(aa, int(m1.sum()))
    S_arr = np.array(list(S)); m2 = rg.random(300) < 0.05; S_arr[m2] = rg.choice(aa, int(m2.sum()))
    seq_a = S + B
    seq_b = "".join(B_m) + "".join(S_arr)

    cl = cladon.Cladon(device="cpp_lite")
    res = cl.align([("a", seq_a), ("b", seq_b)], alphabet="protein", run_null_calibration=False)
    mp = dict(zip(res.names, res.aligned_seqs))
    ia = ib = 0
    aligned = set()
    for ca, cb in zip(mp["a"], mp["b"]):
        if ca != "-" and cb != "-":
            aligned.add((ia, ib))
        if ca != "-":
            ia += 1
        if cb != "-":
            ib += 1
    truth_B = {(300 + k, k) for k in range(450)}
    recall_B = len(aligned & truth_B) / 450.0
    assert recall_B >= 0.95, f"Domain-swap larger-domain recall collapsed: {recall_B:.4f}"


def test_large_n_divergent_nucleotide_and_nonascii_no_cliff_or_crash():
    """N > 256 divergent nucleotide family must keep > 0.90 SP (no 1/A = 0.25 gamma_floor collapse) and handle non-ASCII characters cleanly."""
    rg = np.random.default_rng(2026)
    nt = np.array(list("ACGT"))
    anc = rg.choice(nt, 160)
    clades = []
    for _ in range(4):
        c = anc.copy(); m = rg.random(160) < 0.25; c[m] = rg.choice(nt, int(m.sum()))
        clades.append(c)
    recs = []
    for i in range(300):
        s = clades[i % 4].copy()
        m = rg.random(160) < 0.65; s[m] = rg.choice(nt, int(m.sum()))
        seq = "".join(s)
        if i == 3:
            seq = seq[:40] + "\u00e9" + seq[41:]
        recs.append((f"d{i:03d}", seq))

    cl = cladon.Cladon(device="cpp_lite")
    res = cl.align(recs, alphabet="dna", run_null_calibration=False)
    assert len(res.aligned_seqs) == 300
    mp = dict(zip(res.names, res.aligned_seqs))
    assert "\u00c9" in mp["d003"] or "\u00e9" in mp["d003"]
    # Check alignment accuracy over non-mutated positions
    cm = np.array([[c for c, ch in enumerate(mp[f"d{i:03d}"]) if ch != "-"] for i in range(300)])
    sh = st = 0
    for j in range(160):
        if j == 40:
            continue
        v = np.unique(cm[:, j], return_counts=True)[1]
        st += 300 * 299 // 2
        sh += int((v * (v - 1) // 2).sum())
    sp = sh / st
    assert sp >= 0.90, f"Divergent N=300 DNA SP collapsed: {sp:.4f}"


def test_dna_rc_invariance_kb90_two_subfamily_insert_bucket():
    """K_b = 90 > 64 DNA two-subfamily insert bucket must be exact under reverse complement."""
    cl = cladon.Cladon(device="cpp_lite")
    rg = np.random.default_rng(91)
    nt = np.array(list("ACGT"))
    flank_l = "".join(rg.choice(nt, 40))
    flank_r = "".join(rg.choice(nt, 40))
    ins_a = rg.choice(nt, 24)
    ins_b = rg.choice(nt, 24)
    recs = []
    for i in range(280):
        if i < 45:
            ia = ins_a.copy(); m = rg.random(24) < 0.1; ia[m] = rg.choice(nt, int(m.sum()))
            s = flank_l + "".join(ia) + flank_r
        elif i < 90:
            ib = ins_b.copy(); m = rg.random(24) < 0.1; ib[m] = rg.choice(nt, int(m.sum()))
            s = flank_l + "".join(ib) + flank_r
        else:
            s = flank_l + flank_r
        recs.append((f"q{i:03d}", s))
    tr = str.maketrans("ACGT", "TGCA")
    rc_recs = [(n, s.translate(tr)[::-1]) for n, s in recs]
    r_fwd = cl.align(recs, alphabet="dna", run_null_calibration=False)
    r_rev = cl.align(rc_recs, alphabet="dna", run_null_calibration=False)
    assert len(r_fwd.aligned_seqs[0]) == len(r_rev.aligned_seqs[0])
    mf = dict(zip(r_fwd.names, r_fwd.aligned_seqs))
    mr = dict(zip(r_rev.names, r_rev.aligned_seqs))
    for n in mf:
        assert mf[n].translate(tr)[::-1] == mr[n]
