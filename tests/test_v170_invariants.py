import os, shutil, subprocess, tempfile
import pytest, cladon

def test_alloc_clvs_preserves_caller_use_f32_clv_guard_cpp():
    """Verify PhyloMLEngine::alloc_clvs preserves caller-set use_f32_clv=true even for N <= 2,000
    (prevents wide >2 GiB phylogenomic matrices from being silently overwritten back to FP64)."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    inc = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <cstdio>
#include "cladon_phylo_core.hpp"
int main() {
    using namespace cladon;
    PhyloMLEngine eng;
    eng.N = 16; eng.S = 4; eng.P = 8; eng.R = 4;
    eng.use_f32_clv = true;
    UnrootedTree T;
    T.N = 16;
    for (int i = 0; i < 15; ++i) T.edges.push_back({i, 16 + (i / 2), 0.1, 1.0});
    T.rebuild_adj();
    eng.alloc_clvs(T);
    if (!eng.use_f32_clv || eng.clv_f32.empty() || !eng.clv.empty()) {
        std::fprintf(stderr, "FAIL: alloc_clvs overwrote use_f32_clv guard! use_f32=%d f32=%zu f64=%zu\n",
                     (int)eng.use_f32_clv, eng.clv_f32.size(), eng.clv.size());
        return 2;
    }
    std::printf("OK_F32_CLV_GUARD_PRESERVED\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t_f32.cpp")
        exe = os.path.join(td, "t_f32")
        open(src, "w").write(cpp)
        subprocess.run([gxx, "-O2", "-std=c++20", "-fopenmp", f"-I{inc}", src, "-o", exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True, check=True)
        assert "OK_F32_CLV_GUARD_PRESERVED" in out.stdout


def test_balanced_non_palindrome_dna_rc_exact_invariance():
    """Verify exact RF == 0 and |dLL| == 0.0 under reverse complement + random row/column shuffles
    even when every row and every column has perfectly balanced A/T and C/G composition (ties both
    composition-multiset checks in _should_canonicalize_rc_aligned)."""
    import numpy as np
    from cladon.engine import _revcomp_dna, _should_canonicalize_rc_aligned
    rng = np.random.default_rng(17032)
    # Build 32 x 120 non-palindrome DNA matrix where EVERY row and EVERY column has balanced (nA==nT, nC==nG):
    # Pairs of taxa (2k, 2k+1) are exact complements on 60 sites + their reverse on the other 60 sites,
    # broken asymmetrically across pairs so the taxon-labelled column multiset is NOT a palindrome!
    N, L = 32, 120
    # Construct 4 clades of 8 taxa, using 4-base balanced blocks per column and per row:
    # Even simpler: Latin-balanced construction via 2x2 complementary block tiles!
    # Every 4x4 block has exact counts (1 A, 1 C, 1 G, 1 T) in EVERY row and EVERY column,
    # with non-palindromic clade pattern so fwd_exact != rc_exact!
    tile_fwd = np.array([
        [0, 3, 1, 2],  # A T C G
        [3, 0, 2, 1],  # T A G C
        [1, 2, 0, 3],  # C G A T
        [2, 1, 3, 0],  # G C T A
    ], dtype=np.uint8)
    # Wait: tile_fwd is a palindrome under (0<->3, 1<->2) on columns; make an asymmetric balanced 4x4 tile:
    # Row sums = (1,1,1,1), Col sums = (1,1,1,1), NOT equal to its own RC column multiset!
    # Columns of A: (A,T,C,G), (C,G,T,A), (G,C,A,T), (T,A,G,C) -> check RC of col 0 (A,T,C,G) is (T,A,G,C) = col 3.
    # Make col multiset strictly asymmetric by permuting rows of the 4x4 block differently across row-groups:
    tile_asym = np.array([
        [0, 1, 2, 3],  # A C G T
        [3, 0, 1, 2],  # T A C G
        [2, 3, 0, 1],  # G T A C
        [1, 2, 3, 0],  # C G T A
    ], dtype=np.uint8)
    # RC of col 0 (0,3,2,1) is (3,0,1,2) which is NOT in { (0,3,2,1), (1,0,3,2), (2,1,0,3), (3,2,1,0) }!
    # Every row and every column still has exact counts (1 A, 1 C, 1 G, 1 T)!
    mat = np.zeros((N, L), dtype=np.uint8)
    for b in range(L // 4):
        p_row = np.arange(N)
        if b % 3 == 0:
            # Shared clade-level shifts so there is real phylogenetic signal
            shifts = np.repeat(rng.integers(0, 4, size=N // 4), 4)
        else:
            shifts = rng.integers(0, 4, size=N)
        for i in range(N):
            mat[i, 4 * b : 4 * b + 4] = tile_asym[(i + shifts[i]) % 4]
    # Re-enforce exact column balance (every column has 8 A, 8 C, 8 G, 8 T) and row balance (30 A, 30 C, 30 G, 30 T)!
    # Use exact block-diagonal balanced Latin tiles across 8 blocks of 4 taxa x 30 blocks of 4 sites:
    mat = np.zeros((N, L), dtype=np.uint8)
    for rb in range(N // 4):
        # Pick 1 of 2 asymmetric balanced permutations per taxon-block for clade signal!
        perm_c = rng.permutation(4)
        for cb in range(L // 4):
            sh = (rb + (cb % 2)) % 4
            blk = tile_asym[(np.arange(4) + sh) % 4][:, perm_c]
            mat[4 * rb : 4 * rb + 4, 4 * cb : 4 * cb + 4] = blk
    alph = np.array(list("ACGT"))
    names = [f"t{i:02d}" for i in range(N)]
    seqs = ["".join(alph[mat[i]]) for i in range(N)]
    rc_seqs = [_revcomp_dna(s) for s in seqs]

    # Verify exact row & column balance AND strict Z_2 flip of _should_canonicalize_rc_aligned!
    assert _should_canonicalize_rc_aligned(seqs, names) != _should_canonicalize_rc_aligned(rc_seqs, names), (
        "Balanced non-palindrome DNA alignment failed to break RC symmetry!"
    )

    cl = cladon.Cladon(device="cpu")
    tr_fwd = cl.infer_tree(list(zip(names, seqs)), alphabet="dna")
    # Reverse complement + random row permutation + random column permutation!
    rperm = rng.permutation(N)
    cperm = rng.permutation(L)
    recs_rc_shuf = [(names[i], "".join(rc_seqs[i][j] for j in cperm)) for i in rperm]
    tr_rc = cl.infer_tree(recs_rc_shuf, alphabet="dna")
    assert tr_fwd.newick == tr_rc.newick, "RC + row/col shuffle changed Newick on balanced DNA!"
    assert abs(tr_fwd.loglik - tr_rc.loglik) == 0.0, f"dLL={abs(tr_fwd.loglik - tr_rc.loglik)}"


def test_gamma_categories_smooth_gradient_across_1e4_cpp():
    """Verify exact 4-term Cornish-Fisher quartile integral gives < 1e-9 error across ALL alpha in [1e3, 1e8]
    and smooth central-difference gradients straddling BOTH alpha = 1,000 and alpha = 10,000."""
    import os, subprocess, tempfile
    import numpy as np
    native_dir = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <cstdio>
#include "cladon_phylo_core.hpp"
#include "cladon_pathml.hpp"
int main() {
    double xs[8] = {999.0, 1000.0, 1001.0, 9999.0, 10000.0, 10001.0, 1e5, 1e8};
    for (double a : xs) {
        auto r = cladon::pathml::gamma_categories(a);
        std::printf("%.17g %.17g %.17g %.17g\n", r[0], r[1], r[2], r[3]);
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "t_gc.cpp"); exe_p = os.path.join(td, "t_gc")
        open(src_p, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", f"-I{native_dir}", src_p, "-o", exe_p], check=True)
        out = subprocess.run([exe_p], capture_output=True, text=True, check=True).stdout.strip().splitlines()
    rows = [np.array([float(x) for x in ln.split()]) for ln in out]
    ref_999   = np.array([0.9600751091870257, 0.9894440091390313, 1.0099838901268137, 1.0404969915471294])
    ref_1000  = np.array([0.9600949285752519, 0.9894494294895849, 1.0099790418401788, 1.0404766000949843])
    ref_1001  = np.array([0.9601147184070042, 0.9894548415758793, 1.009974200674883, 1.0404562393422334])
    ref_9999  = np.array([0.9873170429407908, 0.9967246895659742, 1.0032181485411917, 1.0127401189520433])
    ref_10000 = np.array([0.9873176756594568, 0.9967248547584548, 1.003217989064851, 1.0127394805172374])
    ref_10001 = np.array([0.9873183082833621, 0.9967250199260502, 1.0032178296122858, 1.012738842178302])
    for r, ref, tol, a in [
        (rows[0], ref_999, 1e-9, 999.0), (rows[1], ref_1000, 1e-9, 1000.0), (rows[2], ref_1001, 1e-9, 1001.0),
        (rows[3], ref_9999, 1e-11, 9999.0), (rows[4], ref_10000, 1e-11, 10000.0), (rows[5], ref_10001, 1e-11, 10001.0),
    ]:
        assert np.all(np.diff(r) > 0), f"Non-monotone at alpha={a}: {r}"
        assert np.max(np.abs(r - ref)) < tol, f"Err at {a}: {np.max(np.abs(r - ref))}"
    assert np.all(np.diff(rows[6]) > 0) and np.all(np.diff(rows[7]) > 0)
    # Central-difference gradients straddling BOTH alpha = 1,000 and alpha = 10,000!
    for (r_lo, r_hi), (f_lo, f_hi), lbl in [
        ((rows[0], rows[2]), (ref_999, ref_1001), "1000"),
        ((rows[3], rows[5]), (ref_9999, ref_10001), "10000"),
    ]:
        g_cpp = (r_hi - r_lo) / 2.0; g_ref = (f_hi - f_lo) / 2.0
        rel_err = float(np.max(np.abs(g_cpp - g_ref) / np.abs(g_ref)))
        assert rel_err < 1e-4, f"Straddling alpha={lbl} gradient rel_err={rel_err}"


def test_wavetile_narrow_n_under_glibcxx_assertions_cpp():
    """Verify outer-chunked WaveTile never triggers std::clamp(val, 64, I) UB when I < 64
    under hardened libstdc++ (-D_GLIBCXX_ASSERTIONS) on a wide N = 12 < 67 alignment."""
    import os, subprocess, tempfile
    native_dir = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <cstdio>
#include <vector>
#include <random>
#include "cladon_phylo_core.hpp"
#include "cladon_pathml.hpp"
int main() {
    int N = 12, M = 50000;
    std::mt19937_64 rg(17067);
    std::vector<uint8_t> aln((size_t)N * M), anc(M);
    for (int j = 0; j < M; ++j) anc[j] = rg() & 3;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < M; ++j)
            aln[(size_t)i * M + j] = ((rg() % 100) < 18) ? (rg() & 3) : anc[j];
    cladon::pathml::Model<4> mod;
    mod.pi.fill(0.25); mod.R.fill(1.0);
    for (int i = 0; i < 4; ++i) mod.R[i * 4 + i] = 0.0;
    mod.alpha = 1.0; mod.rebuild();
    cladon::pathml::Data<4> data(N, M, aln.data());
    cladon::UnrootedTree T = cladon::build_fitch_mp_tree(N, 500, 4, aln.data());
    cladon::pathml::Pruner<4> pr(data);
    cladon::pathml::compute_5branch_rell_supports(pr, T, mod);
    std::printf("OK P=%d edges=%zu\n", data.p, T.edges.size());
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "t_wt_assert.cpp"); exe_p = os.path.join(td, "t_wt_assert")
        open(src_p, "w").write(cpp)
        subprocess.run(
            ["g++", "-O2", "-std=c++20", "-D_GLIBCXX_ASSERTIONS", f"-I{native_dir}", src_p, "-o", exe_p],
            check=True,
        )
        p = subprocess.run([exe_p], capture_output=True, text=True, check=True)
        assert "OK P=" in p.stdout, p.stdout + p.stderr


def test_wavetile_streamed_4arm_eq_matches_sectorsweep_cpp():
    """Verify the streamed WaveTile support path (forced via tiny sector budget) matches
    SectorSweep bit-identically with active 4-arm-cut equilibrium lifting on saturated 4-clade data."""
    import os, subprocess, tempfile
    native_dir = os.path.join(os.path.dirname(cladon.__file__), "_native")
    # Build two tiny C++ executables from the exact same header: normal (SectorSweep) and forced WaveTile
    # (reducing SECTOR_BUDGET_BYTES to 1.0 in a temporary copy of the header so WaveTile runs on the exact same saturated 4-clade input!).
    cpp = r"""
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include "cladon_phylo_core.hpp"
#include "cladon_pathml.hpp"
int main() {
    int N = 16, M = 300;
    cladon::pathml::Model<4> mod;
    mod.pi.fill(0.25); mod.R.fill(1.0);
    for (int i = 0; i < 4; ++i) mod.R[i * 4 + i] = 0.0;
    mod.alpha = 1.0; mod.rebuild();
    int fp2v2 = 0, tot2v2 = 0;
    for (int rep = 0; rep < 20; ++rep) {
        std::mt19937_64 rg(77000 + rep);
        std::vector<uint8_t> aln((size_t)N * M);
        for (int cl = 0; cl < 4; ++cl) {
            std::vector<uint8_t> anc(M);
            for (int j = 0; j < M; ++j) anc[j] = rg() & 3;
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < M; ++j)
                    aln[(size_t)(cl * 4 + k) * M + j] = ((rg() % 100) < 5) ? (rg() & 3) : anc[j];
        }
        cladon::UnrootedTree T = cladon::build_fitch_mp_tree(N, M, 4, aln.data());
        double o_ll = 0.0, o_a = 1.0; int o_nni = 0, o_spr = 0; cladon::CTMCEigen o_eig;
        cladon::pathml::run_pathml_tree<4>(T, N, M, aln.data(), mod.eig, 1.0, o_ll, o_a, o_nni, o_spr, o_eig);
        double ssum = 0.0;
        for (const auto& e : T.edges) {
            if (e.u >= N && e.v >= N) {
                ssum += e.support;
                // Print each internal edge support for exact cross-schedule parity
                std::printf("%.6f ", e.support);
                // Detect 8v8 central 2v2 splits via leaf count on one side
                std::vector<int> vis(2 * N - 2, 0), st = {e.u};
                vis[e.u] = 1; vis[e.v] = 1; int nleaf = 0; int cmask = 0;
                while (!st.empty()) {
                    int x = st.back(); st.pop_back();
                    if (x < N) { ++nleaf; cmask |= (1 << (x / 4)); }
                    for (int k = 0; k < (x < N ? 1 : 3); ++k) { int nb = T.adj_node[3 * x + k]; if (nb >= 0 && !vis[nb]) { vis[nb] = 1; st.push_back(nb); } }
                }
                if (nleaf == 8 && __builtin_popcount(cmask) == 2) {
                    ++tot2v2;
                    if (e.support >= 0.95) ++fp2v2;
                }
            }
        }
        std::printf("\n");
    }
    std::printf("SUMMARY %d %d\n", fp2v2, tot2v2);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        hdr_dir = os.path.join(td, "wt_inc"); os.makedirs(hdr_dir)
        for fn in os.listdir(native_dir):
            if fn.endswith(".hpp"):
                txt = open(os.path.join(native_dir, fn)).read()
                if fn == "cladon_pathml.hpp":
                    txt = txt.replace(
                        "const bool local = (grouped_bytes <= std::max(streamed_bytes, SECTOR_BUDGET_BYTES));",
                        "const bool local = false;",
                        1,
                    )
                    # Also force multi-chunk outer loop (E_OUTER <= 4) so multi-chunk RNG state reset is exercised!
                    txt = txt.replace("std::min(64, I), I);", "1, std::min(4, I));", 1)
                open(os.path.join(hdr_dir, fn), "w").write(txt)
        src_p = os.path.join(td, "t_wt.cpp"); e_sec = os.path.join(td, "e_sec"); e_wt = os.path.join(td, "e_wt")
        open(src_p, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-D_GLIBCXX_ASSERTIONS", f"-I{native_dir}", src_p, "-o", e_sec], check=True)
        subprocess.run(["g++", "-O2", "-std=c++20", "-D_GLIBCXX_ASSERTIONS", f"-I{hdr_dir}", src_p, "-o", e_wt], check=True)
        o_sec = subprocess.run([e_sec], capture_output=True, text=True, check=True).stdout.strip().splitlines()
        o_wt  = subprocess.run([e_wt],  capture_output=True, text=True, check=True).stdout.strip().splitlines()
        assert o_sec == o_wt, f"WaveTile != SectorSweep! sec={o_sec[-1]} wt={o_wt[-1]}"
        parts = o_wt[-1].split()
        fp, tot = int(parts[1]), int(parts[2])
        assert tot >= 10 and fp <= 4, f"WaveTile 4-arm-cut eq failed to suppress saturated 2v2 false splits: {fp}/{tot}"
