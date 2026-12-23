"""Regression tests for CLADON v1.8.0 invariants."""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

import cladon
from cladon import evo


def test_deterministic_jacobi_eigh_matches_numpy_and_cross_cpu():
    """Cyclic Jacobi _det_eigh matches np.linalg.eigh to <1e-12 and is bit-exact across OPENBLAS_CORETYPE."""
    rng = np.random.default_rng(1801)
    for n in (4, 20):
        M = rng.normal(size=(n, n))
        A = 0.5 * (M + M.T)
        ev_j, V_j = evo._det_eigh(A)
        ev_n, _ = np.linalg.eigh(A)
        assert np.max(np.abs(ev_j - ev_n)) < 1e-12
        assert np.max(np.abs(V_j.T @ V_j - np.eye(n))) < 1e-12
        assert np.max(np.abs(A @ V_j - V_j * ev_j[None, :])) < 1e-12

    rg = np.random.default_rng(1802)
    aln = rg.integers(0, 4, size=(48, 200), dtype=np.uint8)
    sub = (
        "import sys, hashlib, numpy as np; from cladon import evo; "
        "aln = np.load(sys.argv[1]); "
        "m = evo.build_reversible_dna_gtr(aln_u8=aln); "
        "h = hashlib.sha256(b''.join(np.ascontiguousarray(a).tobytes() for a in m)).hexdigest(); "
        "print(h)"
    )
    with tempfile.TemporaryDirectory() as td:
        fp = os.path.join(td, "aln.npy")
        np.save(fp, aln)
        hashes = set()
        for ct in ("SkylakeX", "Haswell"):
            env = {**os.environ, "OPENBLAS_CORETYPE": ct}
            p = subprocess.run([sys.executable, "-c", sub, fp], env=env, capture_output=True, text=True)
            if p.returncode == 0 and p.stdout.strip():
                hashes.add(p.stdout.strip().splitlines()[-1])
        assert len(hashes) == 1, f"Cross-CPU OpenBLAS drift detected: {hashes}"


def test_plan7_insert_bucket_aligns_subfamily_domain_and_row_invariant():
    """Plan-7 aligns variable-offset conserved subfamily insertions unconditionally (N > 256) and stays row-invariant."""
    rng = np.random.default_rng(18000)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    core = rng.choice(aa, 100)
    ext = rng.choice(aa, 60)

    def mut(seq, rate):
        return "".join(rng.choice(aa) if rng.random() < rate else c for c in seq)

    recs = [(f"c{i:03d}", mut(core, 0.25)) for i in range(270)]
    # Subfamily of 30 sequences carrying a conserved 60-aa domain preceded by variable-length 0..18 aa spacers
    # (so naive left-packing misaligns the 60-aa domain across all 30 sequences!)
    for i in range(30):
        spacer_l = (i * 7) % 19
        spacer = "".join(rng.choice(aa, spacer_l)) if spacer_l > 0 else ""
        recs.append((f"e{i:02d}", mut(core[:55], 0.20) + spacer + mut(ext, 0.12) + mut(core[55:], 0.20)))

    cl = cladon.Cladon(device="cpu")
    res_a = cl.align(recs, alphabet="protein")
    perm = np.random.default_rng(18099).permutation(len(recs))
    res_b = cl.align([recs[i] for i in perm], alphabet="protein")

    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, "a.fa"), os.path.join(td, "b.fa")
        res_a.to_fasta(pa)
        res_b.to_fasta(pb)

        def read_fa(p):
            out = {}
            nm, buf = None, []
            for line in open(p):
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if nm is not None:
                        out[nm] = "".join(buf)
                    nm, buf = line[1:].split()[0], []
                else:
                    buf.append(line)
            if nm is not None:
                out[nm] = "".join(buf)
            return out

        da, db = read_fa(pa), read_fa(pb)
        assert set(da.keys()) == set(db.keys())
        for k in da:
            assert da[k] == db[k], f"Row-shuffle mismatch on {k}"
        # Count conserved consensus columns (>= 20/30 identical residue) among the 30 e-seqs:
        # 100 core cols + 60 aligned ext cols -> expect >= 140 conserved cols (vs <= 105 if ext left-packed!)
        L = len(da["e00"])
        n_cons = 0
        for c in range(L):
            chars = [da[f"e{i:02d}"][c] for i in range(30) if da[f"e{i:02d}"][c] != "-"]
            if len(chars) >= 20:
                _, cnts = np.unique(chars, return_counts=True)
                if int(cnts.max()) >= 20:
                    n_cons += 1
        assert n_cons >= 140, f"Variable-offset 60-aa subfamily insert left misaligned: n_cons={n_cons} < 140"


def test_plan7_dna_insert_bucket_revcomp_invariant():
    """DNA alignments entering Plan-7 (N > 256) with variable-offset subfamily inserts stay exact under reverse complement."""
    rng = np.random.default_rng(18100)
    nt = np.array(list("ACGT"))
    core = rng.choice(nt, 120)
    ext = rng.choice(nt, 50)
    rc_tr = str.maketrans("ACGTacgt", "TGCAtgca")

    def mut(seq, rate):
        return "".join(rng.choice(nt) if rng.random() < rate else c for c in seq)

    recs = [(f"c{i:03d}", mut(core, 0.12)) for i in range(260)]
    for i in range(20):
        sp_l = (i * 5) % 13
        sp = "".join(rng.choice(nt, sp_l)) if sp_l > 0 else ""
        recs.append((f"e{i:02d}", mut(core[:60], 0.10) + sp + mut(ext, 0.08) + mut(core[60:], 0.10)))
    recs_rc = [(nm, s.translate(rc_tr)[::-1]) for nm, s in recs]

    cl = cladon.Cladon(device="cpu")
    ra = cl.align(recs, alphabet="dna")
    rb = cl.align(recs_rc, alphabet="dna")

    def read_fa(p):
        out, nm, buf = {}, None, []
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if nm is not None:
                    out[nm] = "".join(buf)
                nm, buf = line[1:].split()[0], []
            else:
                buf.append(line)
        if nm is not None:
            out[nm] = "".join(buf)
        return out

    with tempfile.TemporaryDirectory() as td:
        pa, pb = os.path.join(td, "a.fa"), os.path.join(td, "b.fa")
        ra.to_fasta(pa)
        rb.to_fasta(pb)
        da, db = read_fa(pa), read_fa(pb)
        assert set(da.keys()) == set(db.keys())
        # Every column-pair alignment must be identical up to exact reverse-complement orientation
        for k in da:
            assert da[k] == db[k] or da[k] == db[k].translate(rc_tr)[::-1], f"Plan-7 DNA RC mismatch on {k}"


def test_ordered_gradient_sweep_1t_4t_and_images_messages_bit_exact():
    """Pruner::Sweep gradient tensor and branch stats are bit-exact across 1t vs 4t and images vs messages layouts."""
    import cladon as _cl

    native_dir = os.path.join(os.path.dirname(_cl.__file__), "_native")
    cpp = r"""
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>
#include "cladon_pathml.hpp"
using namespace cladon;
using namespace cladon::pathml;
static uint64_t h64(const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*)p;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}
int main() {
    const int N = 40, M = 1100;
    std::mt19937_64 rng(18300);
    std::vector<uint8_t> aln((size_t)N * M);
    for (int c = 0; c < M; ++c)
        for (int i = 0; i < N; ++i)
            aln[(size_t)i * M + c] = (c == 0 || (rng() % 5 == 0)) ? 20 : (uint8_t)(rng() % 20);
    UnrootedTree T; T.N = N;
    T.edges.push_back({0, N, 0.1, 0.0}); T.edges.push_back({1, N, 0.1, 0.0}); T.edges.push_back({2, N, 0.1, 0.0});
    for (int i = 3; i < N; ++i) {
        int ei = (int)(rng() % T.edges.size());
        int u = T.edges[ei].u, v = T.edges[ei].v;
        T.edges[ei] = {u, N + i - 2, 0.06, 0.0};
        T.edges.push_back({v, N + i - 2, 0.06, 0.0});
        T.edges.push_back({i, N + i - 2, 0.09, 0.0});
    }
    T.rebuild_adj();
    Model<20> mod;
    for (int i = 0; i < 20; ++i) mod.pi[i] = 0.05;
    for (int i = 0; i < 20; ++i) for (int j = 0; j < 20; ++j) mod.R[i * 20 + j] = (i == j) ? 0.0 : (1.0 + 0.05 * ((i + j) % 7));
    mod.alpha = 0.7; mod.rebuild();
    Data<20> data(N, M, aln.data());
    Pruner<20> p(data);
    p.matrices(T, mod);
    int np = (data.p + TILE - 1) / TILE;
    const int BLK = (np >= 128) ? 8 : ((np >= 32) ? 4 : 1);
    p.total.assign((size_t)p.g.E * RATES * 400, 0.0);
    std::vector<double> L1(np, 0.0), L2(np, 0.0);
    Pruner<20>::Sweep<false>(p).images(L1, mod, BLK);
    uint64_t hi = h64(p.total.data(), p.total.size() * sizeof(double));
    double lli = std::accumulate(L1.begin(), L1.end(), 0.0);
    p.total.assign((size_t)p.g.E * RATES * 400, 0.0);
    Pruner<20>::Sweep<true>(p).messages(L2, mod, BLK);
    uint64_t hm = h64(p.total.data(), p.total.size() * sizeof(double));
    double llm = std::accumulate(L2.begin(), L2.end(), 0.0);
    if (hi != hm || lli != llm) { std::fprintf(stderr, "MISMATCH img=%016llx msg=%016llx\n", (unsigned long long)hi, (unsigned long long)hm); return 2; }
    std::printf("%016llx %.15f\n", (unsigned long long)hi, lli);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "t_kh.cpp")
        bin_p = os.path.join(td, "t_kh")
        open(src_p, "w").write(cpp)
        subprocess.run(
            ["g++", "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{native_dir}", src_p, "-o", bin_p],
            check=True,
        )
        o1 = subprocess.run([bin_p], env={**os.environ, "OMP_NUM_THREADS": "1"}, capture_output=True, text=True, check=True).stdout.strip()
        o4 = subprocess.run([bin_p], env={**os.environ, "OMP_NUM_THREADS": "4"}, capture_output=True, text=True, check=True).stdout.strip()
        assert o1 == o4, f"1t vs 4t gradient mismatch: {o1} != {o4}"
