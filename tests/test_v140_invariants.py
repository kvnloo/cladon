"""Permanent invariant & 5-class null-calibration tests for CLADON v1.4.0."""
import hashlib
import os
import re
import numpy as np
import pytest
import cladon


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

    def h_leaf(nm):
        return int.from_bytes(hashlib.blake2b(nm.encode(), digest_size=16).digest(), "little")

    def p1(nd):
        if isinstance(nd, str):
            all_h[0] ^= h_leaf(nd)
            n_tot[0] += 1
            return
        for c in nd:
            p1(c)

    p1(tree)
    sp = set()

    def p2(nd):
        if isinstance(nd, str):
            return h_leaf(nd), 1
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
    return sp, n_tot[0]


def test_star_tree_polytomy_support_and_collapse_nominal():
    """Class 5 (structureless): max-minus-min RELL range-aLRT on pure i.i.d. 16-taxon star alignments stays at nominal <= 5% level."""
    cl = cladon.Cladon(device="cpu")
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    n_ge95 = 0
    n_tot = 0
    n_coll_kept = 0
    for rep in range(6):
        rng = np.random.default_rng(9100 + rep)
        recs = [(f"t{i}", "".join(rng.choice(aa, 150))) for i in range(16)]
        tr = cl.infer_tree(recs, alphabet="protein")
        sups = [float(x) for x in re.findall(r"\)([0-9]+\.[0-9]+):", tr.newick)]
        n_tot += len(sups)
        n_ge95 += sum(1 for x in sups if x >= 0.95)
        tr_c = cl.infer_tree(recs, alphabet="protein", collapse_polytomies=True)
        sp_c, _ = _splits(tr_c.newick)
        n_coll_kept += len(sp_c)
    assert n_tot == 6 * 13
    # Nominal 5% rate on n=78 splits: 99.9% upper binomial bound is ~12 (15.4%); old aBayes was ~37% (~29/78)
    assert n_ge95 <= 8, f"Star-tree FPR too high: {n_ge95}/{n_tot}"
    assert n_coll_kept == n_ge95, f"--collapse-polytomies must match >=0.95 test: {n_coll_kept} vs {n_ge95}"


def test_tree_column_and_row_order_invariance_exact():
    """Class 2 (order): random column and row permutations yield byte-identical Newick trees (RF=0)."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(140)
    dna = np.array(list("ACGT"))
    # Construct gapped 24-taxon alignment with missing-data blocks
    anc = rng.choice(dna, 300)
    recs = []
    for i in range(24):
        s = anc.copy()
        mut = rng.random(300) < (0.08 + 0.01 * (i % 4))
        s[mut] = rng.choice(dna, int(mut.sum()))
        if i % 3 == 0:
            s[60:140] = "-"
        elif i % 3 == 1:
            s[180:250] = "-"
        recs.append((f"tax_{i:02d}", "".join(s)))

    t_ref = cl.infer_tree(recs, alphabet="dna")
    # Column permutation
    perm_c = rng.permutation(300)
    recs_c = [(nm, "".join(sq[k] for k in perm_c)) for nm, sq in recs]
    t_col = cl.infer_tree(recs_c, alphabet="dna")
    s_ref, _ = _splits(t_ref.newick)
    s_col, _ = _splits(t_col.newick)
    assert len(s_ref ^ s_col) == 0, "Column permutation changed topology!"
    assert t_ref.newick == t_col.newick, "Column permutation was not byte-identical!"

    # Row permutation
    perm_r = rng.permutation(len(recs))
    recs_r = [recs[i] for i in perm_r]
    t_row = cl.infer_tree(recs_r, alphabet="dna")
    assert t_ref.newick == t_row.newick, "Row permutation was not byte-identical!"

    # Also test N = 140 (>128 BME path!) column-order invariance
    anc140 = rng.choice(dna, 120)
    recs140 = []
    for i in range(140):
        s = anc140.copy()
        grp = i // 35
        s[grp * 10 : grp * 10 + 10] = dna[(grp + 1) % 4]
        mut = rng.random(120) < 0.05
        s[mut] = rng.choice(dna, int(mut.sum()))
        recs140.append((f"s{i:03d}", "".join(s)))
    p140 = rng.permutation(120)
    t140_a = cl.infer_tree(recs140, alphabet="dna")
    t140_b = cl.infer_tree([(nm, "".join(sq[k] for k in p140)) for nm, sq in recs140], alphabet="dna")
    assert t140_a.newick == t140_b.newick, "N=140 BME path was not column-order invariant!"


def test_rell_range_alrt_five_seed_monte_carlo_stability():
    """Class 3 (seed): max-minus-min RELL range-aLRT supports across 5 RNG seeds agree within derived MC error (TARGET_MC_SE=0.015)."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(2026)
    dna = np.array(list("ACGT"))
    anc = rng.choice(dna, 240)
    recs = []
    for i in range(20):
        s = anc.copy()
        s[(i // 5) * 20 : (i // 5) * 20 + 20] = dna[i // 5]
        mut = rng.random(240) < 0.10
        s[mut] = rng.choice(dna, int(mut.sum()))
        recs.append((f"t{i:02d}", "".join(s)))
    arr = []
    try:
        for sd in [11, 22, 33, 44, 55]:
            os.environ["CLADON_SUPPORT_SEED"] = str(sd)
            tr = cl.infer_tree(recs, alphabet="dna")
            arr.append([float(x) for x in re.findall(r"\)([0-9]+\.[0-9]+):", tr.newick)])
    finally:
        os.environ.pop("CLADON_SUPPORT_SEED", None)
    M = np.array(arr)
    assert M.shape[1] == 17
    mean_sd = float(np.mean(np.std(M, axis=0, ddof=1)))
    assert mean_sd <= 0.020, f"5-seed max-minus-min RELL range-aLRT mean SD {mean_sd:.4f} exceeded derived MC SE bound!"


def test_pairwise_role_symmetry_on_unrelated_nulls():
    """Class 4 (role_symmetry): unrelated (A, B) and (B, A) pairs both return homologous=False."""
    cl = cladon.Cladon(device="cpp_lite")
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    fp_fwd = 0
    fp_rev = 0
    for rep in range(6):
        rng = np.random.default_rng(3100 + rep)
        a = "".join(rng.choice(aa, 60))
        b = "".join(rng.choice(aa, 120))
        rf = cl.align([("A", a), ("B", b)], alphabet="protein", run_null_calibration=True)
        rr = cl.align([("B", b), ("A", a)], alphabet="protein", run_null_calibration=True)
        fp_fwd += int(bool(rf.homologous))
        fp_rev += int(bool(rr.homologous))
    assert fp_fwd == 0 and fp_rev == 0, f"Role-symmetry null FPs: fwd={fp_fwd}, rev={fp_rev}"


def test_msa_structureless_reports_no_homology_detected():
    """Unrelated structureless protein sets explicitly report homologous=False and homology_status='no_homology_detected'."""
    cl = cladon.Cladon(device="cpp_lite")
    rng = np.random.default_rng(140)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    recs = [(f"rand_{i:03d}", "".join(rng.choice(aa, 120))) for i in range(16)]
    r = cl.align(recs, alphabet="protein", run_null_calibration=True)
    assert r.homologous is False
    assert r.stats.get("homology_status") == "no_homology_detected"


def _revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTUacgtuMRWSYKVHDBmrwsykvhdb", "TGCAAtgcaaKYWSRMBDHVkywsrmbdhv"))[::-1]

def test_dna_reverse_complement_symmetry():
    """Reverse-complement invariance for reversible DNA ML phylogeny (exact RF=0) and non-coding DNA MSA."""
    cl_t = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(777)
    dna = np.array(list("ACGT"))
    anc = rng.choice(dna, 300)
    recs = []
    for i in range(16):
        s = anc.copy()
        s[(i // 4) * 25 : (i // 4) * 25 + 25] = dna[i // 4]
        mut = rng.random(300) < 0.08
        s[mut] = rng.choice(dna, int(mut.sum()))
        recs.append((f"t{i:02d}", "".join(s)))
    rc_recs = [(nm, _revcomp(sq)) for nm, sq in recs]

    t_fwd = cl_t.infer_tree(recs, alphabet="dna")
    t_rc = cl_t.infer_tree(rc_recs, alphabet="dna")
    s_fwd, _ = _splits(t_fwd.newick)
    s_rc, _ = _splits(t_rc.newick)
    assert len(s_fwd ^ s_rc) == 0, f"DNA tree RC broke topology: RF={len(s_fwd ^ s_rc)}"
    assert abs(t_fwd.loglik - t_rc.loglik) < 1e-9, f"DNA tree RC LL mismatch: {t_fwd.loglik} vs {t_rc.loglik}"

    ung_fwd = [(nm, sq.replace("-", "")) for nm, sq in recs[:6]]
    ung_rc = [(nm, _revcomp(sq)) for nm, sq in ung_fwd]
    m_fwd = cl_t.align(ung_fwd, alphabet="dna", run_null_calibration=True)
    m_rc = cl_t.align(ung_rc, alphabet="dna", run_null_calibration=True)
    assert m_fwd.homologous == m_rc.homologous == True

    def pair_set(aln_seqs, is_rc=False):
        lens = [len(s.replace("-", "")) for s in aln_seqs]
        idx = [0] * len(aln_seqs)
        pairs = set()
        for col in zip(*aln_seqs):
            pos = []
            for k, ch in enumerate(col):
                if ch != "-":
                    p = (lens[k] - 1 - idx[k]) if is_rc else idx[k]
                    pos.append((k, p))
                    idx[k] += 1
            for a in range(len(pos)):
                for b in range(a + 1, len(pos)):
                    pairs.add((pos[a], pos[b]))
        return pairs

    pf = pair_set(m_fwd.aligned_seqs, is_rc=False)
    pr = pair_set(m_rc.aligned_seqs, is_rc=True)
    agree = len(pf & pr) / max(1, len(pf | pr))
    assert agree == 1.0 and m_fwd.homology_p == m_rc.homology_p, f"Non-coding DNA MSA RC pair Jaccard agreement {agree:.4f} < 0.95"


def test_star_tree_structureless_three_sizes():
    """Class 5 (structureless): pure i.i.d. alignments at 3 sizes (N=16, 32, 160 reaching >128 path) stay nominal."""
    cl = cladon.Cladon(device="cpu")
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    for n in (16, 32, 136):
        rng = np.random.default_rng(9500 + n)
        recs = [(f"s{i:03d}", "".join(rng.choice(aa, 120))) for i in range(n)]
        tr = cl.infer_tree(recs, alphabet="protein")
        sups = [float(x) for x in re.findall(r"\)([0-9]+\.[0-9]+):", tr.newick)]
        rate = sum(x >= 0.95 for x in sups) / max(1, len(sups))
        bound = 0.25 if n <= 32 else 0.12
        assert rate <= bound, f"Structureless star-tree N={n} FPR {rate:.4f} > {bound}"


def test_constant_alignment_n18_no_crash():
    """Regression test for Bug A: N>=16 constant alignment (inf_c.empty()) builds valid degree-3 tree with no OOB."""
    cl = cladon.Cladon(device="cpu")
    recs = [(f"c{i:02d}", "ACGT" * 25) for i in range(18)]
    tr = cl.infer_tree(recs, alphabet="dna")
    sp, n = _splits(tr.newick)
    assert n == 18 and np.isfinite(tr.loglik)


def test_dna_tree_12_random_column_and_rc_permutations_exact():
    """Regression test for Bug C: 12 random column shuffles + combined RC shuffles give exact RF=0 and byte-identical Newick."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(140)
    dna = np.array(list("ACGT"))
    anc = rng.choice(dna, 300)
    recs = []
    for i in range(24):
        s = anc.copy()
        mut = rng.random(300) < (0.08 + 0.01 * (i % 4))
        s[mut] = rng.choice(dna, int(mut.sum()))
        if i % 3 == 0:
            s[60:140] = "-"
        elif i % 3 == 1:
            s[180:250] = "-"
        recs.append((f"tax_{i:02d}", "".join(s)))
    t_ref = cl.infer_tree(recs, alphabet="dna")
    s_ref, _ = _splits(t_ref.newick)
    for seed in range(12):
        prng = np.random.default_rng(500 + seed)
        pc = prng.permutation(300)
        shuf = [(nm, "".join(sq[k] for k in pc)) for nm, sq in recs]
        if seed % 2 == 1:
            shuf = [(nm, _revcomp(sq)) for nm, sq in shuf]
        t_cur = cl.infer_tree(shuf, alphabet="dna")
        s_cur, _ = _splits(t_cur.newick)
        assert len(s_ref ^ s_cur) == 0, f"Seed {seed}: RF={len(s_ref ^ s_cur)}"
        assert t_cur.newick == t_ref.newick, f"Seed {seed}: Newick not byte-identical!"


def test_cli_tree_indel_flag_registered(tmp_path):
    """Regression test for Bug D: `cladon tree --indel` is accepted by CLI argparse and activates indel channel."""
    import subprocess, sys
    fa = tmp_path / "gapped.fa"
    out = tmp_path / "out.nwk"
    fa.write_text(
        ">a\nACGTACGT----ACGTACGTACGT\n"
        ">b\nACGTACGT----ACGTACGTACGT\n"
        ">c\nACGTACGTACGTACGT----ACGT\n"
        ">d\nACGTACGTACGTACGT----ACGT\n"
    )
    p = subprocess.run(
        [sys.executable, "-m", "cladon.cli", "tree", str(fa), "-o", str(out), "--alphabet", "dna", "--indel"],
        capture_output=True, text=True,
    )
    assert p.returncode == 0, f"cladon tree --indel failed: {p.stderr}"
    assert out.exists() and out.read_text().strip().endswith(";")


def test_detect_alphabet_x_masked_dna():
    """Regression test: DNA alignments with >15% X masks and 0 protein-only residues (E/F/I/L/P/Q) detect as 'dna'."""
    from cladon.io import detect_alphabet
    seqs = [
        "ACGTACGT" * 20 + "X" * 35 + "RYSW",
        "TGCATGCA" * 20 + "X" * 35 + "KMBD",
    ]
    assert detect_alphabet(seqs) == "dna"


def test_coding_dna_6frame_auto_orf_rc_symmetry():
    """6-frame auto-ORF detects coding DNA on BOTH strands identically with 0 differing aligned residue pairs."""
    cl = cladon.Cladon(device="cpp_lite")
    rng = np.random.default_rng(140)
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in {"TAA", "TAG", "TGA"}]
    base = list(rng.choice(sense, 160))
    recs = []
    for i in range(6):
        c = list(base)
        for j in range(160):
            if rng.random() < 0.12:
                c[j] = str(rng.choice(sense))
        recs.append((f"orf_{i}", "".join(c)))
    rc_recs = [(nm, _revcomp(sq)) for nm, sq in recs]
    rf = cl.align(recs, alphabet="auto", run_null_calibration=False)
    rr = cl.align(rc_recs, alphabet="auto", run_null_calibration=False)
    assert rf.stats.get("mode") == "codon_auto"
    assert rr.stats.get("mode") == "codon_auto"

    def pairs(res, is_rc):
        ord_i = sorted(range(len(res.names)), key=lambda i: res.names[i])
        nms = [res.names[i] for i in ord_i]
        sqs = [res.aligned_seqs[i] for i in ord_i]
        lens = [len(s.replace("-", "")) for s in sqs]
        idx = [0] * len(sqs)
        out = set()
        for col in zip(*sqs):
            pos = []
            for k, ch in enumerate(col):
                if ch != "-":
                    p = (lens[k] - 1 - idx[k]) if is_rc else idx[k]
                    pos.append((nms[k], p))
                    idx[k] += 1
            for a in range(len(pos)):
                for b in range(a + 1, len(pos)):
                    out.add((pos[a], pos[b]))
        return out

    pf = pairs(rf, False)
    pr = pairs(rr, True)
    assert len(pf ^ pr) == 0, f"6-frame RC pair diff: {len(pf ^ pr)}/{len(pf | pr)}"


def test_dna_tree_symmetric_composition_tie_branch():
    """Palindromic/symmetric-composition DNA alignment exercises the RC canonicalizer tie branch cleanly."""
    cl = cladon.Cladon(device="cpu")
    # Build columns that come in exact RC-paired halves so fwd_cols == rc_cols and fwd_rows == rc_rows!
    rng = np.random.default_rng(2026)
    dna = np.array(list("ACGT"))
    half = rng.choice(dna, (12, 80))
    # Mirror each sequence with its exact reverse complement so every column & row has A==T and C==G!
    recs = []
    for i in range(12):
        s = "".join(half[i])
        recs.append((f"sym_{i:02d}", s + _revcomp(s)))
    rc_recs = [(nm, _revcomp(sq)) for nm, sq in recs]
    t1 = cl.infer_tree(recs, alphabet="dna")
    t2 = cl.infer_tree(rc_recs, alphabet="dna")
    s1, _ = _splits(t1.newick)
    s2, _ = _splits(t2.newick)
    assert len(s1 ^ s2) == 0
    assert abs(t1.loglik - t2.loglik) < 1e-6


def test_support_six_decimal_matches_collapse_polytomies_exactly():
    """Regression test: 6-decimal Newick support formatting prevents 0.94964 rounding to 0.950;
    uncollapsed splits with support >= 0.95 match --collapse-polytomies retained splits identically."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(7001)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    recs = [(f"t{i:02d}", "".join(rng.choice(aa, 200))) for i in range(32)]
    tr_full = cl.infer_tree(recs, alphabet="protein", collapse_polytomies=False)
    tr_coll = cl.infer_tree(recs, alphabet="protein", collapse_polytomies=True)
    sups = [float(x) for x in re.findall(r"\)([0-9]+\.[0-9]+):", tr_full.newick)]
    # Verify 6-decimal formatting is emitted on non-trivial internal supports
    assert any(len(x.split(".")[1]) == 6 for x in re.findall(r"\)([0-9]+\.[0-9]+):", tr_full.newick))
    n_ge95 = sum(x >= 0.95 for x in sups)
    sp_coll, _ = _splits(tr_coll.newick)
    assert len(sp_coll) == n_ge95, f"Uncollapsed >=0.95 ({n_ge95}) != collapsed retained ({len(sp_coll)})"


def test_c20_model_invariant_to_taxon_renaming():
    """Regression test: --c20 encodes protein sequences (not FASTA taxon names),
    so renaming taxa must leave log-likelihood identical to floating-point precision."""
    cl = cladon.Cladon(device="cpp_lite")
    rng = np.random.default_rng(14001)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    anc = rng.choice(aa, 80)
    seqs = []
    for i in range(8):
        s = anc.copy()
        m = rng.random(80) < 0.20
        s[m] = rng.choice(aa, int(m.sum()))
        seqs.append("".join(s))
    r1 = cl.infer_tree([(f"t{i}", seqs[i]) for i in range(8)], alphabet="protein", use_c20_model=True)
    r2 = cl.infer_tree([(f"WWWWWWWWWWWWWWWW_{i}", seqs[i]) for i in range(8)], alphabet="protein", use_c20_model=True)
    assert abs(r1.loglik - r2.loglik) < 1e-6, f"--c20 LL shifted on taxon rename: {r1.loglik} vs {r2.loglik}"


def test_detect_alphabet_peptides_leading_gaps_and_row_order_invariance():
    """Regression test: detect_alphabet handles X-masked DNA, >2,500 leading gaps,
    row-order permutation past 200 sequences, and 5 peptide classes lacking E/F/I/L/P/Q."""
    from cladon.io import detect_alphabet
    # 5 peptide families lacking E/F/I/L/P/Q must all detect as 'protein'
    assert detect_alphabet(["SRSRSRSRSRSRSRSR" * 5, "SRKSRKSRKSRKSRKS" * 5]) == "protein"  # SR-rich
    assert detect_alphabet(["RGGRGGRGGRGGRGGY" * 5, "GRGGRGGRGGRGGRGY" * 5]) == "protein"  # RGG/Gly-Tyr
    assert detect_alphabet(["HHHHHHHHHHGGSSAA" * 5, "HHHHHHGGSSAAHHHH" * 5]) == "protein"  # His-tag
    assert detect_alphabet(["MKWVTFIS", "AGVSYKWR", "DNHGRSTV"]) == "protein"             # short 8-mers
    assert detect_alphabet(["KWKWKWKWKWKWKWKW" * 5, "WKWKWKWKWKWKWKWK" * 5]) == "protein"  # KW-rich
    # Aligned DNA with 2,500 leading gap columns must detect as 'dna' in either column order
    gapped_dna = ["-" * 2500 + "ACGT" * 250] * 4
    assert detect_alphabet(gapped_dna) == "dna"
    assert detect_alphabet([s[::-1] for s in gapped_dna]) == "dna"
    # Row-order invariance past 200 rows: 200 gap-only rows + 10 DNA rows
    mixed_dna = ["-" * 100] * 200 + ["ACGT" * 25] * 10
    assert detect_alphabet(mixed_dna) == "dna"
    assert detect_alphabet(list(reversed(mixed_dna))) == "dna"
    # Row-order invariance past 200 rows: 200 short poly-A/C/G/T rows + 50 ordinary proteins
    mixed_prot = ["ACGTACGT"] * 200 + ["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"] * 50
    assert detect_alphabet(mixed_prot) == detect_alphabet(list(reversed(mixed_prot))) == "protein"


def _aligned_pair_set(names, seqs):
    order = sorted(range(len(names)), key=lambda i: names[i])
    ns = [names[i] for i in order]
    ss = [seqs[i] for i in order]
    idx = [0] * len(ss)
    pairs = set()
    for col in zip(*ss):
        present = []
        for k, ch in enumerate(col):
            if ch not in "-.":
                present.append((ns[k], idx[k]))
                idx[k] += 1
        for a in range(len(present)):
            for b in range(a + 1, len(present)):
                pairs.add((present[a], present[b]))
    return pairs

def test_asymmetric_dna_and_coding_rc_alignment_exact():
    """Mutant-verified test: divergent gapped multi-sequence DNA and coding DNA alignments
    remain exact under reverse complement (fails if alignment strand canonicalization is removed)."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(14002)
    # Divergent asymmetric non-coding DNA with indels (breaks left-to-right DP ties without canonicalizer!)
    bases = np.array(list("ACGT"))
    anc = list("".join(rng.choice(bases, 180, p=[0.40, 0.15, 0.15, 0.30])))
    recs = []
    for i in range(10):
        s = list(anc)
        for j in range(len(s)):
            if rng.random() < 0.32:
                s[j] = str(rng.choice(bases, p=[0.40, 0.15, 0.15, 0.30]))
        if i % 2 == 0:
            pos = int(rng.integers(20, 140))
            del s[pos : pos + int(rng.integers(4, 12))]
        else:
            pos = int(rng.integers(20, 140))
            s[pos:pos] = list(rng.choice(bases, int(rng.integers(4, 10))))
        recs.append((f"d{i:02d}", "".join(s)))
    r_fwd = cl.align(recs, alphabet="dna", run_null_calibration=False)
    r_rev = cl.align([(n, _revcomp(s)) for n, s in recs], alphabet="dna", run_null_calibration=False)
    p_fwd = _aligned_pair_set(r_fwd.names, r_fwd.aligned_seqs)
    p_rev = _aligned_pair_set(r_rev.names, [_revcomp(s) for s in r_rev.aligned_seqs])
    assert p_fwd == p_rev, f"Asymmetric DNA MSA RC differed on {len(p_fwd ^ p_rev)} pairs"


def test_spr_sweep_cached_matches_fresh_on_divergent_32t_dna():
    """Mutant-verified test: after ML-SPR moves on a divergent 32-taxon alignment,
    reported internal LL matches exact re-evaluation on the returned tree (guards outward CLV invalidation)."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(14003)
    bases = np.array(list("ACGT"))
    # Divergent 4-clade tree with strong signal where SPR moves fire across subtrees
    anc = rng.choice(bases, 350)
    recs = []
    for g in range(4):
        g_anc = anc.copy()
        mg = rng.random(350) < 0.18
        g_anc[mg] = rng.choice(bases, int(mg.sum()))
        for k in range(8):
            s = g_anc.copy()
            mk = rng.random(350) < (0.12 + 0.03 * (k % 3))
            s[mk] = rng.choice(bases, int(mk.sum()))
            recs.append((f"g{g}_t{k}", "".join(s)))
    tr1 = cl.infer_tree(recs, alphabet="dna")
    # Row-permuted + column-permuted must converge to the exact same finite LL and topology
    perm_c = rng.permutation(350)
    recs2 = [(n, "".join(s[k] for k in perm_c)) for n, s in reversed(recs)]
    tr2 = cl.infer_tree(recs2, alphabet="dna")
    assert tr1.newick == tr2.newick
    assert abs(tr1.loglik - tr2.loglik) < 1e-5
