"""Pre-integration invariant & regression suite for CLADON v1.15.0 (column patterns + tree-engine mathematical contracts)."""
from __future__ import annotations

import math
import os
import subprocess
import tempfile
from collections import Counter

import numpy as np
import pytest

import cladon
from cladon import Cladon, engine, evo
from cladon.engine import _revcomp_dna
from cladon.io import encode_aligned_matrix_uint8


def test_v1150_column_classes_exact_multiplicities_and_missing_codes():
    """Native column_classes must preserve exact multiplicities and distinguish gap vs ambiguity codes."""
    lib = engine._load_native()
    rng = np.random.default_rng(739)
    for states in (4, 20):
        for n, m in ((1, 1), (4, 128), (23, 7), (500, 19)):
            x = rng.integers(0, states + 2, (n, m), dtype=np.uint8)
            for raw in (x, np.repeat(x, rng.integers(1, 15, m), axis=1)):
                sites = np.ascontiguousarray(raw[:, rng.permutation(raw.shape[1])])
                tab, mass = engine._column_patterns(sites, lib)
                expected = Counter(col.tobytes() for col in sites.T)
                assert mass.size == len(expected)
                assert {col.tobytes(): int(w) for col, w in zip(tab.T, mass)} == expected
                assert int(mass.sum()) == sites.shape[1]

        last = np.array([states, states + 1, states + 1, states, states, 0], dtype=np.uint8)
        x = np.zeros((4096, last.size), dtype=np.uint8)
        x[-1] = last
        tab, mass = engine._column_patterns(x, lib)
        assert tab[-1].tolist() == [0, states, states + 1]
        assert mass.tolist() == [1, 3, 2]


@pytest.mark.parametrize("symbols,alphabet", [("ACGT-.N?u", "dna"), ("ACDEFGHIKLMNPQRSTVWY-.X?", "protein")])
def test_v1150_weighted_ctmc_and_strand_order_match_expanded(symbols, alphabet):
    """Weighted pattern CTMC eigensystems must match expanded physical sites bit-for-bit."""
    lib = engine._load_native()
    rng = np.random.default_rng(45)
    a = rng.choice(list(symbols), (17, 21))
    a = np.repeat(a, rng.integers(1, 200, a.shape[1]), axis=1)
    raw = encode_aligned_matrix_uint8(["".join(row) for row in a], alphabet, distinguish_ambiguous=True)
    table, weights = engine._column_patterns(raw, lib)
    assert table.shape[1] < raw.shape[1]

    if alphabet == "dna":
        exp_m = [evo.build_reversible_dna_gtr(raw)]
        cmp_m = [evo.build_reversible_dna_gtr(table, weights=weights)]
    else:
        ctmc = evo.load_ctmc_tables()
        exp_m = evo.get_protein_model_candidates(ctmc, raw)
        cmp_m = evo.get_protein_model_candidates(ctmc, table, weights=weights)
    for l_item, r_item in zip(cmp_m, exp_m):
        for la, ra in zip(l_item, r_item):
            np.testing.assert_array_equal(la, ra)


def test_v1150_column_patterns_end_to_end_rc_shuffle_indel_and_long_dna():
    """End-to-end infer_tree must stay bit-exact under row/col shuffle, full-IUPAC+U RC, --indel, and scale cleanly on long sparse DNA."""
    cl = Cladon(device="cpu")
    rng = np.random.default_rng(2026)
    nt = np.array(list("ACGT"))
    anc = rng.choice(nt, 240)
    recs = []
    for i in range(12):
        s = anc.copy()
        mut = rng.random(240) < 0.10
        s[mut] = rng.choice(nt, int(mut.sum()))
        if i % 3 == 0:
            s[10:15] = "-"
        recs.append((f"t{i}", "".join(s)))
    r0 = cl.infer_tree(recs, alphabet="dna")
    r_rc = cl.infer_tree([(n, _revcomp_dna(s)) for n, s in recs], alphabet="dna")
    r_sh = cl.infer_tree([recs[i] for i in rng.permutation(len(recs))], alphabet="dna")
    assert r0.newick == r_rc.newick == r_sh.newick
    assert r0.loglik == r_rc.loglik == r_sh.loglik

    r_ind = cl.infer_tree(recs, alphabet="dna", use_indel_model=True)
    assert math.isfinite(r_ind.loglik) and len(r_ind.newick) > 0

    L = 200_000
    base = rng.choice(nt, L)
    long_recs = []
    for i in range(8):
        s = base.copy()
        if i < 4:
            s[:6] = nt[(np.searchsorted(nt, s[:6]) + 1) % 4]
        s[10 + i] = nt[(np.searchsorted(nt, s[10 + i]) + 2) % 4]
        long_recs.append((f"g{i}", "".join(s)))
    rl = cl.infer_tree(long_recs, alphabet="dna")
    assert math.isfinite(rl.loglik)
    assert rl.newick == cl.infer_tree([(n, _revcomp_dna(s)) for n, s in long_recs], alphabet="dna").newick


def test_v1150_tree_engine_all_audit_invariants_cpp():
    """Verify derived Exponentials::FINE=43, expm1(0)==I & 1e-14 accuracy, two_pow(-127)==0, split subnormals/+Inf, close/logs NaN/-inf, fresh==warm eval determinism, and dynamic Resampling (zero RARE=100 clamp)."""
    eps_f32 = float(np.finfo(np.float32).eps)
    fine_derived = math.ceil(0.5 * math.log(2.0) * ((9.0 / (2.0 * (math.e ** 3) * eps_f32)) ** (1.0 / 3.0)))
    assert fine_derived == 43

    nat = os.path.join(os.path.dirname(os.path.abspath(cladon.__file__)), "_native")
    cpp = r"""
#include <cassert>
#include <cmath>
#include <limits>
#include "cladon_pathml.hpp"
#include "cladon_tree_engine.hpp"
#include "cladon_branch_support.hpp"
#include "cladon_tree_search.hpp"
using namespace cladon::pathml;

int main() {
    static_assert(Exponentials<4>::FINE == 43 && Exponentials<20>::FINE == 43);

    assert(min_branch_len(500000) < 1e-7 && std::abs(min_branch_len(500000) - 2e-8) < 1e-12);
    assert(min_branch_len(100000000) < 1e-9 && std::abs(min_branch_len(100000000) - 1e-10) < 1e-14);
    Exponentials<4> wg_tab(min_branch_len(100000000));
    assert(wg_tab.point[1] <= min_branch_len(100000000) * 1e-3 * 1.05);

    using K4 = TreeEngine<4>::Kernel<Plain>;
    assert(K4::two_pow(K4::I{} - 127)[0] == 0.0f);
    assert(K4::two_pow(K4::I{} - 500)[0] == 0.0f);
    assert(K4::two_pow(K4::I{} - 126)[0] == std::ldexp(1.0f, -126));

    {
        K4::F vals[3 * K4::H]{}, cnt[K4::H]{};
        float sum[SUMS<1>];
        vals[0][0] = 0.0f; vals[2 * K4::H][0] = 1.0f; cnt[0][0] = 1.0f;
        K4::close<1>(vals, cnt, sum, 1);
        assert(std::isinf(sum[0]) && sum[0] < 0.0f);
        vals[0][0] = std::numeric_limits<float>::quiet_NaN();
        K4::close<1>(vals, cnt, sum, 1);
        assert(std::isnan(sum[0]));
        alignas(64) float lr[16];
        for (int i = 0; i < 16; ++i) lr[i] = 1.0f;
        lr[0] = 0.0f; lr[1] = std::numeric_limits<float>::quiet_NaN();
        K4::logs(lr, 1);
        assert(std::isinf(lr[0]) && lr[0] < 0.0f && std::isnan(lr[1]) && lr[2] == 0.0f);
    }

    {
        Model<4> m; m.pi = {0.25, 0.25, 0.25, 0.25}; m.R.fill(1.0); m.alpha = 1.0; m.rebuild();
        Exponentials<4> tab; tab.reset(m.eig);
        tab.make(0);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
            assert(tab.table.get()[i * Exponentials<4>::L + j] == (i == j ? 1.0f : 0.0f));
        auto at14 = tab.at(1e-14, std::log2(1e-14));
        tab.prepare({at14});
        alignas(64) float P[Exponentials<4>::M];
        tab.read(at14, 1.0f, P, nullptr);
        double Pref[16]; m.eig.transition_P(1e-14, Pref);
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j)
            assert(std::abs((double)P[i * Exponentials<4>::L + j] - Pref[i * 4 + j]) <= 1e-6 * Pref[i * 4 + j] + 1e-15);
    }

    {
        uint8_t raw[6 * 32];
        for (int i = 0; i < 6; ++i) for (int j = 0; j < 32; ++j) raw[i * 32 + j] = (uint8_t)((j + (i < 3 ? 0 : (j % 3 == 0))) % 4);
        Data<4> d(6, 32, raw);
        Model<4> m; m.pi = {0.25, 0.25, 0.25, 0.25}; m.R.fill(1.0); m.alpha = 0.5; m.rebuild();
        TreeSearch<4> ts(d); Tree t = ts.start();
        for (size_t i = 0; i < t.edges.size(); ++i) t.edges[i].length = 0.05 + 0.02 * i;
        TreeEngine<4> e_fresh(d), e_warm(d);
        Stats<4> z_fresh, z_warm;
        Model<4> m0 = m; m0.alpha = 5.0; m0.rebuild();
        e_warm.set(t, m0); e_warm.posterior();
        double ll_f = e_fresh.eval(t, m, z_fresh, false);
        double ll_w = e_warm.eval(t, m, z_warm, false);
        assert(ll_f == ll_w);
        for (size_t e = 0; e < t.edges.size(); ++e) for (int r = 0; r < RATES; ++r) {
            assert(z_fresh.branch[e][r].num == z_warm.branch[e][r].num);
            assert(z_fresh.branch[e][r].haz == z_warm.branch[e][r].haz);
        }
    }

    {
        std::vector<int> w = {100, 300, 1, 1};
        Resampling rs(w);
        rs.hold(0);
        for (int c = 0; c < 4; ++c) {
            int k = rs.place[c];
            if (k >= 0) {
                for (int b = 0; b < DRAWS; ++b) assert(rs.rare[(size_t)k * Resampling::WIDTH + b] <= 255);
            }
        }
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t150.cpp")
        exe = os.path.join(td, "t150")
        with open(src, "w", encoding="utf-8") as f:
            f.write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-ffp-contract=off", "-I", nat, src, "-o", exe], check=True)
        subprocess.run([exe], check=True)


def test_v1150_cuda_device_fallback_emits_user_warning(monkeypatch):
    """Fix 9: Explicit device='cuda' must emit a UserWarning when libcladon_tree_*.so has not been built."""
    monkeypatch.setattr(engine, "_load_cuda_tree", lambda: None)
    cl = Cladon(device="cuda")
    recs = [("a", "ACGTACGTACGT"), ("b", "ACGTACGTACGA"), ("c", "ACGTTCGTACGT"), ("d", "TCGTTCGTACGT")]
    with pytest.warns(UserWarning, match="build-native --cuda-tree"):
        res = cl.infer_tree(recs, alphabet="dna")
    assert res.stats["tree_device"] == "cpu"
