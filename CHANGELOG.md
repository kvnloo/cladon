# Changelog

All notable changes to CLADON. Benchmarks are in the [README](README.md).

## v1.4.0 (2026-12-20)

### Fixed
- **Canonical LG and C20 substitution tables (`src/cladon/data/ctmc_tables.npz`):** Corrected 6 published Le & Gascuel (2008) amino-acid exchangeabilities (`C-M`, `I-P`, `K-P`, `L-P`, `M-P`, `L-S`) present since v1.0.0 and regenerated `Q_lg`, its eigensystem, and all 20 empirical 3Di-conditioned `c20` substitution matrices from canonical `R_lg` (verified within <= 5e-5 log-likelihood against fixed-branch `IQ-TREE 3.1.4 -blfix` across `LG`, `WAG`, `JTT`, and `Q.pfam`, with permanent SHA-256 table checksum regression tests).
- **Star-tree polytomy support calibration and collapse level:** Replaced parametric aBayes / column-order-dependent HAC support with an OpenMP pre-drawn RELL 3-NNI max-minus-min range-aLRT contrast (`B = 1,112` resamples derived from target Monte Carlo SE 0.015; exact Vose-Alias multinomial for `M_eff <= 65,536`, Poisson/normal bootstrap for `M_eff > 65,536`, star-polytomy floor `t = BL_MIN`, deterministic canonical-pattern-order RNG with optional `CLADON_SUPPORT_SEED`). On 20 pure i.i.d. 32-taxon star trees (580 internal splits), false splits with support >= 0.95 drop from 217 of 580 (37.4%) to 18-21 of 580 (3.10-3.62%) across 5 seeds, and on an N = 2,048 structureless tree (2,045 splits) from 302 (14.8%) to 43 (2.10%). Aligned `--collapse-polytomies` default to 0.95 with exact 6-decimal Newick support formatting (matches uncollapsed >= 0.95 identically; note power tradeoff: true-split TPR at >= 0.95 on 50 simulated 32-taxon trees is 0.6324 vs. 0.8496 in v1.2.4 and 0.660 for IQ-TREE `-alrt`, at 0.0000 vs. 0.0230 FPR). `PhyloResult.c_hac` is retained at 1.0 for backwards compatibility.
- **Exact column-order, row-order, and reverse-complement symmetry:** Implemented canonical taxon sorting, integer rational Gini BME column ordering (removing `1e-12` comparator tolerances across all 4 comparators), missing-data default gaps (`use_indel_model=False`, with registered opt-in `--indel` CLI flag), exact canonical-strand orientation for unstranded DNA MSA and DNA phylogeny, and 6-frame `detect_coding_orf` auto-ORF detection. Verified byte-identical RF = 0 under column shuffle across all 11 of 11 open empirical matrices, byte-identical RF = 0 under reverse complement across all 10 of 10 empirical DNA matrices, 0 of 741,588 differing pairs across 20 Rfam families as unstranded DNA, and 0 differing characters on the 16.5 kb human-vs-chimp mitogenome pair.
- **Alphabet detection for `X`-masked DNA (`src/cladon/io.py`):** Full-input C-speed `str.count()` scanner (zero row/column truncation) excluding `-`, `.`, `*`, `?`, whitespace, and `X` from the denominator so `X`-masked DNA (e.g. `dna_101.fa`, 15.6% `X`) detects as `'dna'` while peptides lacking `E/F/I/L/P/Q` stay `'protein'`.
- **Iterative `O(N)` Newick writer (`src/cladon/_native/cladon_phylo_core.hpp`):** Replaced recursive `to_newick` with an iterative single-buffer `O(N)` writer (verified on a 2,500-tip comb tree under a 512 KiB stack limit where v1.2.4 stack-overflows) with 6-decimal support formatting.
- **Explicit homology status on unrelated sets:** `MSAResult.stats["homology_status"]` explicitly reports `"homologous"`, `"no_homology_detected"`, or `"not_tested"`.
- **Test suite (`tests/test_v140_invariants.py`, `tests/test_cladon.py`):** Added permanent SHA-256 CTMC table integrity, `--c20` taxon-renaming invariance, full-input `detect_alphabet` (peptides, leading gaps, row order, `X`-mask), 6-decimal collapse parity, asymmetric multi-sequence DNA RC, 6-frame coding DNA RC, symmetric palindromic tie, and divergent 32-taxon SPR invariance tests (replaced `test_msa_large_n_expansion_stays_flat` with `test_msa_structureless_reports_no_homology_detected`; 92 passed, 1 skipped CUDA).

### Changed
- **Empirical and large-scale ML phylogeny search:** Removed `D_ij = 3.5` zero-overlap imputation (replaced with max observed finite distance), removed the `N <= 128` ML-SPR cutoff and 12-round NNI cap, added exact bit-parallel Fitch maximum-parsimony stepwise-addition starting tree compared against BIONJ by ML log-likelihood, added `O(1)` zero-copy 2-hop `spr2_sweep` at every size, self-widening lazy ML-SPR for `N <= 2,000`, and `CAT20` full-tree rate refresh for `N > 2,000` proteins (DNA `N > 2,000` uses `Gamma2 + FP32 + 2-hop SPR`). On the 11 open development empirical matrices (10 unique), beats v1.2.4 on 11 of 11 (mean +806.5 LL), VeryFastTree on 11 of 11, FastTree 2 on 10 of 11, and IQ-TREE 3.1.4 `-fast` on 8 of 11 (tying 2 within 0.2 LL, trailing `dna_59` by -2.0 LL). Improves `sim_1000taxa` nRF 0.0883 -> 0.0812, `sim_10000taxa` nRF 0.0902 -> 0.0861, and `SILVA 138.2` N = 2,500 empirical 16S rRNA by +886.5 LL (0.69 -> 0.50 GB VmHWM peak RAM).
- **CTMC mutual-information quadrature:** Replaced hardcoded `(0.30, 0.90)` / `(0.55, 1.90)` Pair-HMM times with universal CTMC normalized mutual-information inversion I(t)/H(pi) in {e^-1, e^-2}. Under 6-frame auto-ORF detection (`alphabet="auto"`), BAliBASE-DNA (n = 141) shifts from 0.9014 / 0.7683 (105/141 auto-ORF) to 0.8956 / 0.7593 (98/141 auto-ORF) due to the 6-frame union bound on short 360-450 nt coding families.
- **Open constant cliffs:** 3 kept cliffs remain open (`_W_EMB = 2.0`, `n_valid < 5`, `tie_gap_open = -1e-4`), plus openly inventoried scaling switches and search budgets (`M_eff <= 65,536`, `N > 2,000`, `N > 1,200`, `128 < N <= 1,200`, `rad_evals > 4,000`, `6`-vs-`2` support Newton iterations).

## v1.2.4 — 2026-12-19

- **Empirical-null spaced-seed long-pair diagonal envelope.** Replaced exact `k = 11` seeds, symmetric `L / 32768` strides, and the `max(4, best_v / 6)` vote cutoff in `estimate_long_diag_envelope` with spaced seeds (`w = 8 / span = 10` DNA exact 65,536 table, `w = 4 / span = 5` protein), coprime asymmetric strides, empirical composition-preserving collision expectation `sum_h c1(h) * c2(h)`, Poisson upper-tail Bonferroni filtering across 32-diagonal bins, and exact weighted colinear tile-chaining DP — fixing dropped 3' flanks (e.g. 382-nt deletion 1,700 nt from the 3' end) and odd-offset stride blindness past 65 kb while keeping tight linear-memory envelopes on repeat-bearing (5'/3' LTR) and circular-rotated genomes. Closes 1 of 3 audited fixed-constant cliffs (**2 kept cliffs remain open**: per-alphabet 2-scale quadrature nodes `(t_near, t_far)` and `_W_EMB = 2.0`).
- **SIMD-specialized CTMC transition kernels.** Added compile-time `S = 20` and `S = 4` SIMD loops in `CTMCEigen::transition_P` and `transition_P_d1_d2` (bit-identical to the generic loops across all tree benchmarks, reducing phylogeny runtime with zero topology or likelihood change).
- **Citation metadata and invariant tests.** Restored `cff-version: 1.2.0` with `version: 1.2.4` in `CITATION.cff`, and added `tests/test_v124_invariants.py` covering row-order permutation invariance (identical alignments, homology calls, and ML tree splits), explicit i.i.d. null false-call counts, and AT-rich 16 kb 3'-deletion long-pair alignment.

## v1.2.3 — 2026-12-19

- **Unified two-scale Pair-HMM scoring at all dataset sizes.** Removed the arbitrary N <= 256 gate in `src/cladon/_native/cladon_native.cpp` so all pairs with Lu * Lv <= 4,000,000 use the unified two-scale log-evidence Pair-HMM mixture (reusing shared edge channels across both passes). Eliminates the scoring discontinuity above N = 256 (DNA half-length fragments at N = 262 improve from 0.9809 to 1.0000 with 33% fewer columns; N = 600 DNA indels gain +9.08 percentage points with 41% fewer columns; N = 1,000 protein recall gains +14.24 percentage points; N <= 256 remains bit-identical). Tradeoff: roughly 1.7–1.8x Step-2 runtime on N > 256 full pairs. Added regression test `tests/test_n256_scoring_cliff.py`.
- **Empty FASTA headers.** Handled bare and whitespace-only FASTA headers in `parse_fasta` (#5, @birnayt).
- **Citation metadata.** Restored `cff-version: 1.2.0` and updated package version/date in `CITATION.cff`.

## v1.2.2 — 2026-12-19

- Separated explicit alignment gaps (`-`, `.` -> `S`) from ambiguous/missing characters (`N`, `X`, `?`, IUPAC -> `S + 1`) so indel CTMC scoring treats sequencing-dropout masks as missing rather than biological deletions (#3, @birnayt).
- Filtered untestable sequences (`< 5` canonical residues or homopolymers) before disjoint homology pairing with a 64-sequence early stop and exact Python/C++ `is_untestable` parity (#4, @birnayt).

## v1.2.1 — 2026-12-18

- Extended `compute_ml_distance_matrix` log-grid to `geomspace(1e-5, 4.5, 64)` (and log guard `1e-12 -> 1e-15`) so distinct short DNA and protein distances below `0.005` are resolved before BIONJ (#2, @Ruheng-W).
- Replaced fixed `-0.01` downward trust bound and `1e-5` stop check in 1D branch optimization (`eval_edge_opt_bl`, `optimize_branch`, `spr_sweep`) with scale-relative `-0.75 * t` and `min(1e-5, 0.05 * t)` (#2).

## v1.2.0 — 2026-12-17

- **Calibrated divergence mixture and cached edge channels.** Cached divergence-independent bidirectional embedding (EBA) and PSSM matrices once per edge (capped at 256 MB across EM edges) and weighted two-scale Pair-HMM posteriors by Karlin-Altschul-scaled `logZ(t)` instead of per-residue `exp_score_per_res / beta_ka`. Cached long-pair k-mer anchor envelopes once per edge, fixed reversed-sequence anchoring, and prevented double-counting clipped EM transitions on band retries.
- **Associative hub-frame consistency and lazy seriation.** For alignments with N > 1,000 sequences, aligned up to 64 canonical farthest-point Voronoi hubs into a consensus frame and projected every sequence associatively into that frame with balanced guide-tree weights at all N and shift-invariant exponential-tilt centering on fallback merges. Made isotonic seriation lazy (and banded megascale merges on weighted hub-column indices), cutting 30,000-nt viral genome peak RAM from 0.949 GB to 0.172 GB and lifting synthetic large-N core SP/TC substantially.
- **Phylogeny upgrades.** Moved BIC protein model selection ahead of BME-SPR refinement, switched BME column selection from top-Gini (most saturated) to Gini-quantile-stratified parsimony-informative columns, replaced global variance subtraction with exact site-wise Euclidean profile distance and continuous-Gamma spectral CTMC distance inversion, replaced Yang-median with Yang-mean discrete Gamma rates, added continuous-Gamma(alpha=1) BIONJ distance initialization (raising 32-taxon dev LG recovery from 57/80 to 79/80), added Hobolth-Jensen (2005) spectral-integral EM with branch-length rescaling for DNA GTR, replaced the O(N·M) indel run-length table with streaming O(M) accumulation plus pattern compression (including all-present sites), saved/restored the two local edge CLVs on rejected NNI swaps, widened SPR screening to -15.0, fixed HAC column inclusion to >= 0.1, and added stack-allocated CAT8 (R = 1) for protein trees with N > 2,000 (10,000-taxon peak RAM 1.118 GB -> 0.583 GB, nRF 0.0915 -> 0.0892).
- **Orientation-preserving forward homology test.** Reused already-encoded forward features (zero extra encoder passes) on residue-level channels (sequence, 3Di, PSSM; omitting the contextual embedding channel whose local correlations break block-permutation exchangeability), with pLM terminal trimming, 2D non-constant degree-3 Legendre score-matrix detrending, canonical SHA-256-ordered disjoint pairing (removing k-NN selection bias past N = 36), and B = 5 forward block permutations.
- **Deferred optional encoder import.** Deferred `from .encoder import encode_proteins_esm35` inside `Cladon._encode_proteins()` so DNA and `cpp_lite` runs do not import `cladon.encoder` or `torch` (preserving PR #1).

## v1.1.0 — 2026-12-15

- **Production scaling.** Added 64-bit sequence offsets, memory-mapped FP16 embeddings for corpora over 500,000 residues, bounded recursive Voronoi spanner partitioning, lazy leaf profiles, adaptive banded checkpointed Pair-HMM DP, and lean uint8-tip / FP32 internal CLVs for large trees.
- **Direct 3Di input, incremental `--add`, and auto-ORF codon mode.** Added `struct_3di` support, `add_to_alignment()` / `cladon add`, and automatic non-coding ORF detection for `alphabet="auto"` nucleotide inputs.
- **Phylogeny model selection.** Added BIC selection over LG, WAG, JTT, and Q.pfam (with and without +F), plus telescoping CTMC-similarity BME-NNI/SPR for N > 128.

## v1.0.1 — 2026-12-15

- **Precompiled wheels.** Universal `py3-none` platform wheels for Linux (x86_64, aarch64) and macOS (arm64, x86_64) bundle the multi-core C++20 library, so `pip install cladon` needs no compiler.
- **Identical-sequence inputs.** Sets of identical sequences no longer produce a NaN homology result; they go through the same dual internal-decoy Student-t test (self-pair vs 12 salted shuffles plus reversal).
- **RNA alphabet.** `U` is preserved in RNA input and output, with results matching the equivalent DNA input.
- **Accuracy unchanged.** BAliBASE 3 RV11 stays bit-identical at 0.8037 SP / 0.5807 TC.

## v1.0.0

First release: structure-aware multiple sequence alignment and maximum-likelihood tree inference in one C++20/OpenMP engine with the `CladonESM35` encoder.

- +11.8 pp SP / +14.6 pp TC over MUSCLE 5.3 on BAliBASE 3 RV11, and +14.7 / +17.6 pp on held-out SABRE (+16.0 / +18.4 pp on its sequence-disjoint families).
- Trees 15–40× faster than single-threaded IQ-TREE 3.1.4 on protein data.
- 10,000-sequence protein MSA in 46.57s.
- Byte-identical output under any input sequence order.
