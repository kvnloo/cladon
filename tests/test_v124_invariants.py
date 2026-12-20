import hashlib
import numpy as np
from cladon import Cladon


def _splits(nwk: str):
    s = nwk.strip().rstrip(";")
    pos = [0]

    def pn():
        if s[pos[0]] == "(":
            pos[0] += 1
            ch = []
            while True:
                ch.append(pn())
                if pos[0] < len(s) and s[pos[0]] == ",":
                    pos[0] += 1
                else:
                    break
            if pos[0] < len(s) and s[pos[0]] == ")":
                pos[0] += 1
            while pos[0] < len(s) and s[pos[0]] not in ",)":
                pos[0] += 1
            return ch
        st = pos[0]
        if s[pos[0]] == "'":
            pos[0] += 1
            while pos[0] < len(s) and s[pos[0]] != "'":
                pos[0] += 1
            nm = s[st + 1 : pos[0]]
            pos[0] += 1
        else:
            while pos[0] < len(s) and s[pos[0]] not in ",):":
                pos[0] += 1
            nm = s[st : pos[0]].strip()
        while pos[0] < len(s) and s[pos[0]] not in ",)":
            pos[0] += 1
        return nm

    tree = pn()
    all_h = [0]
    n_tot = [0]

    def hl(nm: str) -> int:
        return int.from_bytes(hashlib.blake2b(nm.encode(), digest_size=16).digest(), "little")

    def p1(nd):
        if isinstance(nd, str):
            all_h[0] ^= hl(nd)
            n_tot[0] += 1
            return
        for c in nd:
            p1(c)

    p1(tree)
    sp = set()

    def p2(nd):
        if isinstance(nd, str):
            return hl(nd), 1
        h = 0
        cnt = 0
        for c in nd:
            hc, cc = p2(c)
            h ^= hc
            cnt += cc
        if 1 < cnt < n_tot[0] - 1:
            sp.add(min(h, all_h[0] ^ h))
        return h, cnt

    p2(tree)
    return sp


def test_row_order_permutation_invariance_align_and_tree():
    # Shuffling input sequence order produces identical alignments, homology calls, and ML tree topologies.
    rng = np.random.default_rng(101)
    DNA = np.array(list("ACGT"))
    anc = rng.choice(DNA, 240)
    recs = []
    for i in range(12):
        s = anc.copy()
        m = rng.random(240) < (0.04 + 0.015 * (i % 4))
        s[m] = rng.choice(DNA, int(m.sum()))
        recs.append((f"seq_{i:02d}", "".join(s)))

    cl = Cladon(device="cpu")
    res0 = cl.align(recs, alphabet="dna", run_null_calibration=True)
    tr0 = cl.infer_tree(list(zip(res0.names, res0.aligned_seqs)), alphabet="dna")
    map0 = dict(zip(res0.names, res0.aligned_seqs))
    sp0 = _splits(tr0.newick)

    for seed in (1, 2, 3):
        perm = list(recs)
        np.random.default_rng(seed).shuffle(perm)
        res_p = cl.align(perm, alphabet="dna", run_null_calibration=True)
        tr_p = cl.infer_tree(list(zip(res_p.names, res_p.aligned_seqs)), alphabet="dna")
        map_p = dict(zip(res_p.names, res_p.aligned_seqs))
        assert map_p == map0
        assert res_p.homologous == res0.homologous
        assert abs(res_p.homology_p - res0.homology_p) < 1e-12
        assert _splits(tr_p.newick) == sp0
        assert abs(tr_p.loglik - tr0.loglik) < 1e-3


def test_iid_null_calibration_reports_zero_false_calls():
    # Independent random protein and DNA families yield 0 false homology calls.
    cl = Cladon(device="cpp_lite")
    AA = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    DNA = np.array(list("ACGT"))

    prot_fps = 0
    for seed in range(10):
        rng = np.random.default_rng(3000 + seed)
        recs = [(f"p{i}", "".join(rng.choice(AA, 120))) for i in range(8)]
        r = cl.align(recs, alphabet="protein", run_null_calibration=True)
        prot_fps += int(bool(r.homologous))

    dna_fps = 0
    for seed in range(10):
        rng = np.random.default_rng(4000 + seed)
        recs = [(f"d{i}", "".join(rng.choice(DNA, 200))) for i in range(8)]
        r = cl.align(recs, alphabet="dna", run_null_calibration=True)
        dna_fps += int(bool(r.homologous))

    assert prot_fps == 0, f"Unexpected protein null false calls: {prot_fps}/10"
    assert dna_fps == 0, f"Unexpected DNA null false calls: {dna_fps}/10"


def test_long_pair_empirical_null_3prime_deletion_and_at_rich_speed():
    # Composition-exact empirical-null envelope captures short 3' flanks after deletions without inflating on AT-rich DNA.
    rng = np.random.default_rng(29)
    A = np.array(list("ACGT"))
    p75 = np.array([0.375, 0.125, 0.125, 0.375])
    s1 = rng.choice(A, 16000, p=p75)
    s2 = s1.copy()
    m = rng.random(16000) < 0.04
    s2[m] = rng.choice(A, int(m.sum()), p=p75)
    s2 = np.concatenate([s2[:13918], s2[14300:]])
    res = Cladon(device="cpu").align([("a", "".join(s1)), ("b", "".join(s2))], alphabet="dna", run_null_calibration=False)
    assert res.stats["n_cols"] <= 16060
    a_al, b_al = res.aligned_seqs[0], res.aligned_seqs[1]
    pa = pb = 0
    tail_match = tail_tot = 0
    for ca, cb in zip(a_al, b_al):
        if ca != "-" and cb != "-" and pa >= 14500:
            tail_tot += 1
            if pb == pa - 382:
                tail_match += 1
        if ca != "-":
            pa += 1
        if cb != "-":
            pb += 1
    assert tail_tot > 1400 and tail_match / tail_tot >= 0.98



def test_long_pair_colinear_chain_ignores_ltr_repeats_and_circular_wrap():
    # Non-colinear 5'/3' LTR repeats and circular wrap-around matches must not inflate the alignment band.
    rng = np.random.default_rng(73)
    A = np.array(list("ACGT"))
    ltr = rng.choice(A, 640)
    body = rng.choice(A, 8400)
    g1 = np.concatenate([ltr, body, ltr])
    g2 = g1.copy()
    m = rng.random(len(g2)) < 0.06
    g2[m] = rng.choice(A, int(m.sum()))
    res = Cladon(device="cpu").align([("a", "".join(g1)), ("b", "".join(g2))], alphabet="dna", run_null_calibration=False)
    assert res.stats["n_cols"] <= len(g1) + 40
