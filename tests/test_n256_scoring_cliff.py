"""Regression test for eliminating the N<=256 scoring cliff in Pair-HMM posterior estimation."""
from __future__ import annotations

import numpy as np

from cladon import Cladon


def test_no_cliff_across_n256_on_dna_fragments():
    """Removing the arbitrary N<=256 switch eliminates misalignment of the shared half on DNA fragments at N=262."""
    rng = np.random.default_rng(19)
    A = np.array(list("ACGT"))
    anc = rng.choice(A, 300)
    recs = []
    truth = {}
    for i in range(262):
        st = 0 if i % 2 == 0 else 150
        sub = anc[st:300].copy()
        m = rng.random(len(sub)) < 0.12
        sub[m] = rng.choice(A, int(m.sum()))
        nm = f"s{i}"
        recs.append((nm, "".join(sub)))
        truth[nm] = st
    res = Cladon(device="cpu").align(recs, alphabet="dna", run_null_calibration=False)
    assert res.stats["n_cols"] <= 340
    mp = dict(zip(res.names, res.aligned_seqs))
    nms = list(mp)[:20]
    pos = {}
    for nm in nms:
        st = truth[nm]
        r = 0
        for c, ch in enumerate(mp[nm]):
            if ch != "-":
                pos[(nm, st + r)] = c
                r += 1
    hits = tots = 0
    for a in range(len(nms)):
        for b in range(a + 1, len(nms)):
            for p in range(150, 300):
                tots += 1
                if pos.get((nms[a], p), -1) == pos.get((nms[b], p), -2):
                    hits += 1
    assert hits / tots >= 0.99
