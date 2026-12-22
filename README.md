# CLADON

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/cladon/blob/main/paper/CLADON.pdf)

https://github.com/user-attachments/assets/4937bf23-dbb5-40a0-aa81-c444e52279b3

**Structure-aware multiple sequence alignment and maximum-likelihood phylogenetic tree inference with no dataset-specific tuning.**

*Current release: v1.7.0 (budget-aware sector/wavefront support scheduling with O(log N) Ershov root pruning, tiled PathML admission to N = 6,000 DNA and ~2,790 protein, smooth 4-term Cornish–Fisher Gamma4 rates at alpha >= 1,000, exact balanced-DNA reverse-complement tie-breaking, and 1.1–1.45x faster paired trees; v1.7.0 open tables appear below, while earlier internal panels, figure plates, and the paper PDF are retained from v1.2.0/v1.1.0).*

CLADON aligns protein, DNA, RNA and coding sequences and infers maximum-likelihood trees in one C++20/OpenMP engine, with optional PyTorch CUDA acceleration.

For proteins it combines amino-acid substitutions (LG), predicted 3Di structural states, evolutionary profiles and protein-language-model embeddings from a bundled 33.5M-parameter encoder (`CladonESM35`). A Pair-HMM, consistency diffusion, Plan-7 Match-State projection (for N > 256), and tree-guided refinement turn these signals into one alignment.

- **Twilight-zone & large-N protein alignment:** 0.8012 SP / 0.5804 TC on BAliBASE 3 RV11 (< 20% identity), 0.8588 / 0.7478 on HOMSTRAD, 0.8999 SP on Balifam 100, and **0.8922 SP / 0.6529 TC at 2.66x width on Balifam 1000** (+10.04 pp SP, +17.60 pp TC, 4.2x narrower, and 5.9x faster than v1.4.0).
- **Fast, low-RAM ML phylogenies:** Tiled PathML runs DNA to N = 6,000 and protein to ~2,790: `SILVA 5,000` drops 1.45x to 389.2 s (< 600 s, lower RAM), `SILVA 6,000` gains +27,720.7 LL (+4,248.2 vs. FastTreeMP, trading 71.9→668.7 s), `SILVA 2,500` runs 1.37–1.44x faster, `N = 2,000` DNA supports run 4.38x faster, and synthetic 94 × 270k AA support RAM is 110.6 MiB.
- **Calibrated 4-arm equilibrium-lifted quartet support:** Lifting rivals to the best reachable incident-arm stationary face cuts 20x32t stars 4 → 1/580 (all 5 seeds), saturated 4-clade 2v2 false splits 7 → 3/18, Prot 256 to 0/253, and DNA 3,500/5,000 to 4/3,497 & 5/4,997 while keeping 96/96 long-stem (t = 0.25..10), 15/15 outgroup, 2x200 clonal (1.0000), and `sim32` power intact.
- **Calibrated NaN-free forward homology & gzip FASTA:** 4/100 on unrelated CATH folds with 0 NaNs even on short/excised domains, plus single-open `os.PathLike` and `.fa.gz` streaming support with lazy `gzip` import.
- **Direct 3Di input, incremental `--add`, and exact invariance:** accepts Foldseek 3Di strings via `struct_3di`, adds new sequences without altering existing columns, and is byte-identical under row/column permutations and DNA / coding-auto reverse complement (protein, 3Di, and RNA stay directional).


## Known issues

- **PathML admission trades & thread scaling:** Admitting 2,000–2,790 proteins and 5,001–6,000 DNA into PathML cuts false splits 11–40x and boosts LL (+1,077 on `P2500`, +27,721 on `SILVA 6,000`), trading 2–8x longer runtime and 4–13x higher `VmHWM` (`P2500` 45→375 s, 0.21→1.72 GB; `SILVA 6,000` 72→669 s). RAM scales ~190 MiB/thread on large proteins (proxy assumes 8 threads).
- **Wide matrices, boundary steps & deep support:** Wide `SILVA 5,000 × 1,891` takes ~1,104 s (1.26 GB). Past N = 6,000 DNA or ~2,790 protein (`CAT20`), null false splits step up (`DNA 6,000→6,001`: 10→146; `Prot 2,500→4,000`: 3→60). On deep 32-taxon trees, local RELL keeps 13.4% false splits (IQ-TREE `-alrt` 20.9%, UFBoot2 3.5%). Cross-CPU BLAS can shift sums slightly.
- **Null-star policy, MSA limits & open constants:** `align_and_tree()` returns `collapsed_null_star` when `homologous is False` (`infer_tree()` bypasses it). Proteins, 3Di, and RNA are directional. Random `N = 256` protein MSA expands 56.01x; above 256 usually 1.00x, up to 4.67x at 40 aa. 7/56 `Balifam 1000` families trail FAMSA2 by > 2 pp SP (worst -31 pp). Nine open constants remain tracked.

## Install and quick start

```bash
pip install "cladon[plm]"   # full CladonESM35 structural-pLM encoder (CPU or CUDA)
# or: pip install cladon    # minimal pure-CPU install (numpy only, uses cpp_lite fallback)
# Optional: rebuild with -march=native for this CPU (wheels bundle a precompiled multi-core library)
# cladon build-native
```

```python
from cladon import align, add_to_alignment, infer_tree, align_and_tree

# Joint structure-aware MSA + ML phylogenetic tree (protein, DNA, RNA, or auto-detected coding)
msa, tree = align_and_tree("family.fasta")
print(f"Homologous: {msa.homologous} (z={msa.homology_z:.2f}, p={msa.homology_p:.2e})")
msa.to_fasta("aligned.fasta")

# Optional direct 3Di structures or incremental alignment
msa_3di = align("family.fasta", struct_3di="family_3di.fasta")
expanded = add_to_alignment(msa, "new_seqs.fasta")

# Tree inference from an existing alignment
tree = infer_tree("aligned.fasta")
```

```bash
cladon align family.fasta -o aligned.fasta [--alphabet auto|protein|dna|rna|codon] [--struct-3di 3di.fasta]
cladon add aligned.fasta new_seqs.fasta -o combined.fasta
cladon tree aligned.fasta -o tree.nwk [--c20] [--collapse-polytomies] [--indel]
cladon run family.fasta --aln-out aligned.fasta --tree-out tree.nwk
```

CPU only is fine: weights ship in the package, and the optional encoder module and PyTorch are imported lazily only when `CladonESM35` runs, keeping DNA, RNA, tree, and `cpp_lite` processes free of PyTorch.

## What's new in v1.7.0

- **Bounded-memory support & `O(log N)` root pruning:** Budget-aware sector/wavefront support scheduling, cached Ershov root plans, and 32 MiB quartet collection stay bit-identical to v1.6.0 while accelerating `SILVA 5,000` 1.45x (563→389 s, < 600 s), `SILVA 2,500` 1.37–1.44x, paired `dev32` 1.10–1.21x, and `N = 2,000` DNA supports 4.38x, capping synthetic 94 × 270k AA support RAM at 110.6 MiB.
- **Expanded Gamma4 PathML admission:** Admits N <= 6,000 DNA and ~2,790 protein (200 patterns; `CAT20` fallback above). `SILVA 6,000` gains +27,720.7 LL (+4,248.2 vs. FastTreeMP, trading 71.9→668.7 s) while large-N null false splits drop 11–40x (`P2048` 24→1, `P2600` 32→1, `P2500` 33→3, `D5001` 120→3, `D6000` 142→10, trading higher wall/RAM).
- **Smooth Gamma4 shape rates & exact invariants:** A closed-form 4-term Cornish–Fisher quartile integral at `alpha >= 1,000` removes the shape-gradient jump across `alpha = 10,000` (< 3e-10 vs. SciPy). Aligned DNA reverse-complement canonicalization adds an exact taxon-ordered column-multiset tie-breaker, and legacy `alloc_clvs` no longer overwrites caller-requested FP32 CLV limits.
- **Cleanup & verification:** Removes 332 lines of dead legacy Voronoi code, deduplicates gap-parameter clamping, verifies 5 newly audited optimization constants flat under 0.5x/2x sweeps, adds hardened `-D_GLIBCXX_ASSERTIONS` and streamed `WaveTile` tests, and passes 125 unit and invariant tests (1 skipped) with zero ASan/UBSan errors.

## Benchmarks

Every CLADON number uses the default `Cladon().align()` / `Cladon().infer_tree()` call with zero subsampling. Comparators are sequence-only aligners (retained from v1.1.0); CLADON's protein mode uses `CladonESM35` (distilled on 29,772 UniRef/AlphaFold proteins sharing 0 exact sequences with HOMSTRAD, SABRE and OXBench, and 15/3,904 with BAliBASE 3).


### Independent Open Benchmark (measured on v1.2.3, Audited)

On 5 independent MSA suites (394 families), 8 simulated tree regimes, and 11 real Stamatakis empirical alignments (10 unique matrices, as `dna_125`/`dna_128` share a base matrix; exact fixed-topology ML log-likelihood via `IQ-TREE 3.1.4 -te`), measured on `cladon==1.2.3` (1× H100 GPU for protein MSA `cladon[plm]`; C++20/OpenMP CLI for Rfam ncRNA and trees; `v1.2.4` leaves all 394 open MSA families [max `L1 * L2` = 854,582 < 4,000,000] and all trees bit-identical):

| Comparison (v1.2.3) | Paired N | W / T / L | CLADON 1.2.3 | Incumbent | Mean Delta |
|---|---:|---:|---:|---:|---:|
| Open MSA (5 suites) SP vs. MAFFT | 5 | 4/0/1 | 0.7371 | 0.6727 | +0.0643 |
| Open MSA (5 suites, matched-46 Balifam 1000) SP vs. MUSCLE 5.3 | 5 | 4/0/1 | — | — | +0.0428 |
| Protein MSA (4 suites) SP vs. FAMSA 2.4.1 | 4 | 3/0/1 | 0.6975 | 0.6124 | +0.0851 |
| Protein MSA (4 suites) Column expansion vs. FAMSA 2.4.1 | 4 | 0/2/2 | 3.79× | 1.61× | +2.18× |
| Simulated trees (8 regimes) nRF vs. FastTree 2.2.0 | 8 | 3/3/2 | 0.0690 | 0.0919 | −0.0229 |
| Simulated trees (6 regimes) nRF vs. IQ-TREE 3.1.4 `-fast` | 6 | 2/1/3 | 0.0707 | 0.0571 | +0.0136 |
| Empirical phylogenies (10 unique matrices) ML LL vs. FastTree 2.2.0 | 10 | 3/0/7 | — | — | −611.0 LL (med −65.0) |
| Empirical phylogenies (9 unique matrices) ML LL vs. IQ-TREE 3.1.4 `-fast` | 9 | 1/0/8 | — | — | −628.8 LL (med −90.6) |
| Empirical phylogenies (5 unique matrices) ML LL vs. RAxML-NG 2.0.4 | 5 | 0/1/4 | — | — | −63.6 LL (med −45.9) |

- **MSA wins (`v1.2.3`):** Ahead on 4 of 5 suites vs. MAFFT and MUSCLE 5.3 (and 3 of 4 protein suites vs. FAMSA 2.4.1): `Mattbench twilight` (SP 0.4010 vs. MUSCLE5 0.2305, +17.05 pp), `superfamily` (0.6962 vs. 0.5898, +10.64 pp), `Balifam 100` (vs. MUSCLE5 `-super5`: 27W/12T/20L, mean +0.0132), and `Rfam ncRNA` (11W/5T/4L, mean +0.0096).
- **MSA losses (`v1.2.3`):** Behind on the 1,000-sequence Pfam suite (`Balifam 1000`, 56 families): trails FAMSA 2.4.1 (20W/4T/32L, mean SP −0.0510, TC −0.0811) and MUSCLE 5.3 `-super5` on 46 completed families (11W/6T/29L, mean SP −0.0858, 95% CI −0.1417 to −0.0375), with 11.252× column expansion vs. ClustalO 2.477× and FAMSA2 3.155×.
- **Empirical tree losses (`v1.2.3`, bit-identical in `v1.2.4`):** Trails IQ-TREE 3.1.4 `-fast` on 8 of 9 unique matrices (9/10 incl. shared matrix), FastTree 2.2.0 on 7 of 10 (7/11), and RAxML-NG 2.0.4 on 4 of 5 (4/6). Largest deficits: `dna_404` (−4,862.9 LL vs. IQ-TREE3, −3,966.6 vs. FastTree2), `dna_994` (−2,136.4 vs. FastTree2), `dna_500` (−208.0 vs. IQ-TREE3), and `prot_140` (−45.9 vs. RAxML-NG). On simulated trees, leads `deep128_prot_indel` (0.0608 vs. RAxML-NG 0.0720, IQ-TREE3 0.0816) and ties FastTree2 on `scale_2000t_prot` (0.0546 vs. 0.0566), while trailing IQ-TREE3 on `lba4_felsenstein` (0.10 vs. 0.00) and `scale_500t_prot/dna` (0.0583/0.0805 vs. 0.0443/0.0664).
- **Homology-gate nulls (`v1.2.3`):** 0/60 (0.0%) on shuffled protein/DNA nulls (N = 2, 16, 40), 0/20 on distinct-motif 15%-mutated tandem repeats, N = 1,024 random proteins passes (`homologous=False`, p = 0.135), and 4/100 on natural unrelated CATH folds (0/20 at N = 2/8/16; 2/20 at N = 40 and 64).


### Independent Sealed Evaluation (v1.6.0 vs. v1.5.0 and v1.2.4, aggregate-only)

- **Large empirical phylogenies (9 unseen alignments, fixed-topology IQ-TREE -te ML LL, same-container 8 threads, dual timeout disclosure):** Across all 9 alignments, ML log-likelihood improves by **+1,008.89** mean LL over v1.5.0 and **+5,430.32** mean LL (**9W / 0T / 0L**, SE 1,786.31) over v1.2.4. Record flips from 5W / 0T / 4L in v1.5.0 to **8W / 0T / 1L** vs. FastTree 2.2.0 (mean -63.62 LL, up from -1,072.51 LL) and **8W / 0T / 1L** vs. VeryFastTree 4.0.5 (mean **+148.11 LL**, up from -860.78 LL). Mean peak VmHWM RSS drops **3.23×** from 1.79 GB to **0.55 GB** (6W / 3T / 0L vs. v1.5.0; 9W / 0T / 0L vs. v1.2.4 at 1.63 GB). Under the strict 600 s cap, completion holds at **8/9** (1/9 exceeded 600 s and completed cleanly under the lifted 11,500 s cap); mean wall time is 216.78 s vs. 189.59 s in v1.5.0 (+27.19 s, faster on 6 of 9: 6W / 0T / 3L).
- **Large simulated trees (2 unseen alignments, both under 600 s):** Mean nRF improves by -0.0075 vs. v1.5.0 and -0.0166 vs. v1.2.4 to **0.0655**, now **-0.0028 ahead of FastTree 2.2.0** (0.0683); mean wall 166.03 s vs. 136.21 s, mean peak RSS 0.62 GB vs. 0.58 GB.
- **Protein MSA (2 suites; 0 bytes changed in MSA kernels vs. v1.5.0):** Unchanged to 4 decimals (all 60 live-control families identical): mean SP **0.8256** (+0.0639 vs. FAMSA 2.4.1), mean TC **0.7061** (+0.0825 vs. FAMSA 2.4.1), mean column-width expansion **3.18×** (tighter than FAMSA 2.4.1 at 4.81×).
- **Independent null calibration & disclosed trades:** Zero false-positive regressions across all 5 null classes: 20×32-taxon star polytomy is **1/580 (0.17%)**, and structureless DNA false splits drop 61.5× at N = 3,500 (**123 to 2/3,497**) and 42.25× at N = 5,000 (**169 to 4/4,997**), trading 4.7× / 5.2× higher null-run RSS on those two upgraded PathML sizes (paired legacy N = 5,001 DNA is 108/4,998 vs. 161/4,998 in v1.5.0). On the 4 mutually independent random-ancestor saturated clades control, false central 2v2 splits drop 7 to 3/18 while true 4-clade stems kept at 0.95 move from 41 to 21/63 (expected exact-boundary effect; connected long-stem 2×8 splits stay 96/96 at 1.000). On open SILVA N = 5,000 (M = 1,200), wall time moves from 117.56 s to 665.82 s on 8-core cloud containers (512.27 s on faster 8-core hardware) for +13,055.2 LL. Eight open heuristic constants remain tracked for future canonicalization (zero new algorithm cliffs added in v1.6.0).

### v1.7.0 Open Development Benchmark, Scale Tree, MSA, and Null Calibration

Measured in fresh 8-core Linux containers (`OMP_NUM_THREADS=8`; peak child RAM via `/proc/self/status` `VmHWM`; protein MSA suites on 1× H100 GPU with CUDA warmed up prior to timing). These 11 empirical matrices are the open development tier (sealed v1.7.0 evaluation pending; see the Independent Sealed Evaluation section above for v1.6.0 sealed results; the 94 × 270,580 matrix `prot_94` is omitted here).

Fixed-topology ML log-likelihoods use IQ-TREE 3.1.4 `-te` (`GTR+G4` empirical `+F` for DNA, `LG+G4` for protein; `+FO` rankings match across all matrices). RAxML-NG ran with matched empirical frequencies (`--model GTR+FC+G4` / `LG+FC+G4`, `--search1`, 8 threads). CLADON's `--c20` uses 20 empirical 3Di-state-conditioned amino-acid profiles (not Quang et al. 2008 C20).

#### Open Development Empirical Phylogenies (11 Matrices, 10 Unique — IQ-TREE 3.1.4 `-te` ML LL / Wall / RAM)

| Matrix | CLADON v1.6.0 (LL / wall / RAM) | CLADON v1.7.0 (LL / wall / RAM) | IQ-TREE3 `-fast` (wall) | FastTree 2 | VeryFastTree 8t | RAxML-NG `+FC+G4` (wall) | Col / RC RF |
|---|---:|---:|---:|---:|---:|---:|---:|
| dna 59 | -53,901.97 / 0.82 s / 0.110 GB | -53,901.97 / 0.80 s / 0.122 GB | -53,900.94 / 1.9 s | -53,941.85 | -53,928.04 | -53,901.63 / 2.6 s | 0 / 0 |
| dna 101 | -64,771.10 / 2.19 s / 0.106 GB | -64,771.10 / 1.64 s / 0.113 GB | -64,817.40 / 2.5 s | -64,915.53 | -64,975.62 | -64,772.39 / 9.2 s | 0 / 0 |
| dna 125 | -825,203.98 / 8.31 s / 0.275 GB | -825,203.98 / 13.09 s / 0.210 GB | -825,204.13 / 22.6 s | -825,588.57 | -826,244.94 | -825,203.98 / 78.3 s | 0 / 0 |
| dna 128 | -825,210.37 / 9.49 s / 0.278 GB | -825,210.37 / 12.16 s / 0.214 GB | -825,210.37 / 16.1 s | -825,594.78 | -826,251.32 | -825,210.37 / 74.4 s | 0 / 0 |
| dna 150 | -39,601.10 / 2.32 s / 0.113 GB | -39,601.10 / 2.13 s / 0.113 GB | -39,664.66 / 2.3 s | -39,758.74 | -39,759.03 | -39,601.43 / 11.5 s | 0 / 0 |
| dna 218 | -134,189.56 / 6.22 s / 0.138 GB | -134,189.56 / 6.16 s / 0.147 GB | -134,441.67 / 6.4 s | -134,467.75 | -134,673.94 | -134,202.84 / 35.3 s | 0 / 0 |
| dna 354 | -6,561.25 / 3.60 s / 0.131 GB | -6,561.25 / 2.49 s / 0.131 GB | -6,583.58 / 3.7 s | -6,591.72 | -6,584.32 | -6,562.70 / 11.9 s | 0 / 0 |
| dna 404 | -156,188.90 / 29.25 s / 0.241 GB | -156,188.90 / 34.76 s / 0.216 GB | -156,890.58 / 82.4 s | -157,701.11 | -157,588.32 | -156,132.08 / 148.4 s | 0 / 0 |
| dna 500 | -85,807.69 / 12.58 s / 0.187 GB | -85,807.69 / 10.89 s / 0.170 GB | -85,949.23 / 8.3 s | -85,941.71 | -85,945.22 | -85,779.85 / 58.5 s | 0 / 0 |
| dna 994 | -348,848.02 / 63.32 s / 0.299 GB | -348,848.02 / 46.14 s / 0.300 GB | -349,450.84 / 43.9 s | -349,397.28 | -349,633.00 | -348,852.16 / 305.7 s | 0 / 0 |
| prot 140 | -120,855.58 / 18.07 s / 0.237 GB | -120,855.58 / 15.27 s / 0.237 GB | -120,859.46 / 7.7 s | -120,860.66 | -120,890.89 | -120,850.62 / 51.6 s | 0 / n/a |

CLADON v1.7.0 matches v1.6.0 ML likelihood to 0.00 LL on all 11/11 open matrices; wall times above are unpaired cloud container runs (8/11 faster and 3/11 slower across container variance; same-host paired checks on `dna 125` and `dna 404` are 1.10–1.11x faster). It beats FastTree 2 and VeryFastTree on 11/11, beats IQ-TREE3 `-fast` on 8/11 and ties 2/11 (`dna 125`, `dna 128`), and beats RAxML-NG `+FC+G4` on 5/11 and ties 2/11.

#### Large-Scale Trees, 32-Taxon Regimes, Support Power, and Open MSA Suites (v1.6.0 vs. v1.7.0)

| Benchmark | CLADON v1.6.0 | CLADON v1.7.0 | Notes |
|---|---:|---:|---|
| SILVA 138.2 16S (N = 2,500, M = 1,200) | -407,141.64 / 105.91 s / 0.450 GB | -407,141.64 / 73.45 s / 0.541 GB | Same-container paired on `silva_138_2_ssu_n2500.fa`: 1.44x faster, exact LL parity, +1,350.6 LL vs. FastTreeMP (-408,492.23) |
| SILVA 138.2 16S wide (N = 2,500, M = 1,891) | -681,327.65 / 252.03 s / 0.501 GB | -681,327.65 / 183.36 s / 0.554 GB | Same-container paired: 1.37x faster (-69 s), exact LL parity, +1,936.2 vs. FastTreeMP (-683,263.82; serial FastTree -683,575.35) |
| SILVA 138.2 16S (N = 3,500, M = 1,200) | -571,446.51 / 182.28 s / 0.654 GB | -571,446.51 / 134.73 s / 0.633 GB | Same-container paired: 1.35x faster (-48 s), lower RAM, exact LL parity, +2,037.7 vs. FastTreeMP (-573,484.22) |
| SILVA 138.2 16S (N = 5,000, M = 1,200) | -769,645.62 / 563.24 s / 1.060 GB | -769,645.62 / 389.17 s / 1.032 GB | Same-container paired: 1.45x faster (-174 s, under 600 s), lower RAM, +3,117.0 vs. FastTreeMP (-772,762.64) |
| SILVA 138.2 16S (N = 6,000, M = 1,200) | -934,724.35 / 71.87 s / 1.094 GB | -907,003.70 / 668.74 s / 1.418 GB | Same-container paired: +27,720.7 LL vs. v1.6.0 legacy (+4,248.2 vs. FastTreeMP), trading 9.3x wall & 1.3x RAM |
| Simulated 1,000 taxa (nRF / wall / RAM) | 0.0893 / 36.27 s / 1.054 GB | 0.0893 / 32.17 s / 1.130 GB | Same-container paired: 1.13x faster with identical tree (FastTree2 0.0843) |
| Simulated 4,000 taxa DNA (3-seed nRF / wall / RAM) | 0.0630 / 74.78 s / 0.612 GB | 0.0630 / 54.29 s / 0.809 GB | Same-container paired: 1.38x faster across 3 seeds with identical RF (494 / 502 / 516) |
| Simulated 10,000 taxa (nRF / wall / RAM) | 0.0854 / 230.07 s / 0.591 GB | 0.0854 / 215.88 s / 0.591 GB | Same-container paired: faster (-14 s), identical tree and RAM (FastTree2 0.0851) |
| 32t short AA (20 reps nRF / s/tree) | 0.0983 / 0.34 s | 0.0983 / 0.29 s | Same-container alternating AB/BA (3 runs): exact nRF parity, 1.18x faster per tree |
| 32t deep AA (20 reps nRF / s/tree) | 0.0638 / 0.79 s | 0.0638 / 0.71 s | Same-container alternating AB/BA (3 runs): exact nRF parity, 1.12x faster per tree |
| 32t heterotachy AA (20 reps nRF / s/tree) | 0.0345 / 0.92 s | 0.0345 / 0.80 s | Same-container alternating AB/BA (3 runs): exact nRF parity, 1.15x faster per tree |
| 32t gapped AA (20 reps nRF / s/tree) | 0.0483 / 0.95 s | 0.0483 / 0.78 s | Same-container alternating AB/BA (3 runs): exact nRF parity, 1.21x faster per tree |
| 32t DNA GTR (20 reps nRF / s/tree) | 0.0552 / 0.10 s | 0.0552 / 0.09 s | Same-container alternating AB/BA (3 runs): exact nRF parity, 1.10x faster per tree |
| 50-tree sim32 support (TPR / FPR @ 0.95) | 0.5885 / 0.0000 | 0.5885 / 0.0000 | Exact parity with zero power loss |
| Balifam 1000 (56 families, SP / TC / exp) | 0.8922 / 0.6529 / 2.66x | 0.8922 / 0.6529 / 2.66x | Exact SP/TC/width parity (310.6 s per-fam sum) |
| Balifam 100 (59, SP / TC / exp / wall) | 0.8999 / 0.6524 / 2.27x / 622.5 s | 0.8999 / 0.6524 / 2.27x / 730.5 s | Exact SP/TC/width parity (unpaired H100 run; container variance) |
| Mattbench twilight (34, SP / TC / wall) | 0.4005 / 0.2738 / 3.69 s | 0.4005 / 0.2738 / 3.54 s | Exact SP/TC parity (unpaired H100 run) |
| Mattbench superfamily (225, SP / TC / wall) | 0.6966 / 0.4603 / 98.1 s | 0.6966 / 0.4603 / 96.6 s | Exact SP/TC parity (unpaired H100 run) |
| BAliBASE-DNA auto (141, SP / TC / ORFs) | 0.8956 / 0.7593 / 98 | 0.8956 / 0.7593 / 98 | Exact SP/TC/ORF parity |
| Rfam 20 ncRNA (SP / TC / exp / wall) | 0.8938 / 0.6721 / 1.0436x / 12.59 s | 0.8938 / 0.6721 / 1.0436x / 13.51 s | Exact SP/TC/width parity; DNA RC diff: 0 / 741,068 pairs |
| Human-chimp mitogenome (16.5 kb, wall / RAM) | 46.76 s / 0.327 GB | 38.61 s / 0.371 GB | Unchanged MSA path (unpaired run variance); DNA RC diff: 0 chars |
| Divergent indel protein (N = 270, 8.9% id, cpp_lite) | 0.2542 (90 cols) | 0.2542 (90 cols) | Unchanged scoring kernel; score carried over from v1.6.0 |

#### Null Calibration and Invariance Summary (v1.7.0)

| Null Class / Check | CLADON v1.6.0 | CLADON v1.7.0 | Details |
|---|---:|---:|---|
| Structureless tree (20x32t star, 5 seeds) | 1 / 580 (0.17%) | 1 / 580 (0.17%) | All 5 seeds 1/580; exact collapse parity: 1 kept |
| Saturated 4-clade independent ancestors (20x16t, false 2v2 / true 4-clade) | 3 / 18 / 21 / 63 | 3 / 18 / 21 / 63 | Exact parity on both false 2v2 and true 4-clade stems (96/96 long-stem & 15/15 outgroup stay 1.000) |
| Clonal 2x200-tip 40-synapomorphy stress | 1.0000 | 1.0000 | Retains unity stem support with 0 false >= 0.95 splits inside clonal clades |
| Paired structureless protein trees (P16 / P32 / P160 / P2048 / P2600) | 0/13, 0/29, 0/157, 15/2,045, 33/2,597 | 0/13, 0/29, 0/157, 0/2,045, 1/2,597 | Same-container paired: PathML admission cuts P2048 15 → 0/2,045 and P2600 33 → 1/2,597 (isolated wall/RAM trades below) |
| Isolated paired PathML null cost: P2048 / P2500 / P2600 (wall / VmHWM) | 26.65 s / 0.122 GB, 44.96 s / 0.207 GB, 40.89 s / 0.133 GB | 168.63 s / 1.397 GB, 375.40 s / 1.717 GB, 231.08 s / 1.754 GB | Separate fresh subprocess per item: trades 5.7–8.3x wall & 8–13x VmHWM for 11–32x lower FP (`P2048` 24→1, `P2500` 33→3, `P2600` 32→1) |
| Paired structureless trees (Prot 256 / Prot 2,500 / Prot 4,000) | 0/253, 33/2,497, 60/3,997 | 0/253, 3/2,497, 60/3,997 | Prot 2,500 drops 11x under PathML (33 → 3/2,497); legacy Prot 4,000 matches (60/3,997) |
| Paired structureless DNA trees (2,048 / 3,500 / 5,000 / 5,001 / 6,000 / 6,001) | 2/2,045, 4/3,497, 5/4,997, 120/4,998, 142/5,997, 146/5,998 | 2/2,045, 4/3,497, 5/4,997, 3/4,998, 10/5,997, 146/5,998 | Fresh paired draws: PathML cuts DNA 5,001 40x (120 → 3/4,998) and DNA 6,000 14.2x (142 → 10/5,997); legacy DNA 6,001 stays 146/5,998 |
| Isolated paired PathML null cost: DNA 5,001 / DNA 6,000 (wall / VmHWM) | 29.06 s / 0.225 GB, 38.29 s / 0.254 GB | 56.29 s / 1.010 GB, 93.32 s / 1.340 GB | Separate fresh subprocess per item: trades 1.9–2.4x wall & 4.5–5.3x VmHWM for 14–40x lower FP |
| Structureless i.i.d. DNA star (N=160/256, 5 draws each) | 0.00% / 0.08% (L=200) | 0.00% / 0.08% | L=200 & L=1,000 means across 20 draws: 0.00% / 0.00% / 0.08% / 0.08% (max 0.40%) |
| Finite-branch DNA star (5x32t) & exact hard polytomy (5x4x8t) | 0 / 145 / 0 / 125 | 0 / 145 / 0 / 125 | Exact bipartition truth: 20/20 planted clades kept, 0/125 unplanted (0/5 central 2v2) |
| Seed stability (real dna_59, 5 seeds) | 2 / 56 / 0.0357 / sd 0.0048 | 2 / 56 / 0.0357 / sd 0.0048 | Within B = 1,112 Monte Carlo SE (0.015) |
| Shuffle & reverse complement (emp / Rfam20 / mtDNA) | 0 / 0 / 0 | 0 / 0 / 0 | 11/11 empirical colRF=0, 10/10 DNA rcRF=0 (incl. balanced non-palindrome DNA), 0/741,068 Rfam20 DNA, 0 mtDNA |
| Role swap (20 unrelated protein pairs, fwd / rev) | 0 / 0 | 0 / 0 | Exact forward/reverse symmetry; unrelated CATH 4/100 (0 NaNs) |
| Paired structureless MSA (N=16 / 256 / 257 / P1,024 / D1,024) | 0 FP / 2.87x / 56.01x / 1.00x / 1.00x / 1.00x | 0 FP / 2.87x / 56.01x / 1.00x / 1.00x / 1.00x | Exact parity (N=32 3.41x, N=64 6.19x) |

### Structural protein and coding-DNA MSA (Internal Panel, v1.2.0)

![CLADON structural MSA benchmarks](figures/fig1_structural_msa_benchmarks.png)

| Suite (zero subsampling) | Clustal Omega 1.2.4 | MAFFT L-INS-i | MUSCLE 5.3 | CLADON v1.1.0 | **CLADON v1.2.0** | v1.2.0 homology recall |
|---|---:|---:|---:|---:|---:|---:|
| BAliBASE 3 RV11 (< 20% ID, n = 38) | 0.5901 / 0.3622 | 0.6492 / 0.4143 | 0.6854 / 0.4343 | 0.8006 / 0.5794 | **0.8012 / 0.5804** | 30 / 38 (v1.1.0: 36) |
| BAliBASE 3 full (n = 218, v1.1.0 ref) | 0.8416 / 0.5586 | 0.8671 / 0.5863 | 0.8703 / 0.5783 | 0.9045 / 0.6396 | — (not re-run) | — |
| HOMSTRAD (≥ 3 seqs, n = 402) | 0.8085 / 0.6936 | 0.8059 / 0.6856 | 0.8197 / 0.7000 | 0.8583 / 0.7476 | **0.8588 / 0.7478** | 364 / 402 (v1.1.0: 395) |
| Held-out SABRE (n = 423) | 0.5502 / 0.3547 | 0.5754 / 0.3749 | 0.6004 / 0.3978 | 0.7477 / 0.5735 | **0.7492 / 0.5769** | 252 / 423 (v1.1.0: 369) |
| Held-out OXBench (n = 395) | 0.8891 / 0.7999 | 0.8858 / 0.7928 | 0.8978 / 0.8110 | 0.9334 / 0.8659 | **0.9342 / 0.8657** | 374 / 395 (v1.1.0: 382) |
| BAliBASE-DNA (n = 141, default `auto`) | 0.7105 / 0.4796 | 0.7631 / 0.5581 | 0.7838 / 0.5719 | 0.8986 / 0.7648 | **0.9014 / 0.7683** | 125 / 141 (105 auto-ORF) |
| *BAliBASE-DNA explicit codon (v1.0.0 ref)* | — | — | — | 0.9375 / 0.8276 | — (not re-run) | — |
| *Pure-C++ fallback (`cpp_lite`) RV11 (v1.0.0 ref)* | — | — | 0.6854 / 0.4343 | 0.6261 / 0.3441 | — (not re-run) | — |
| *Synthetic `BB11005` (N = 2,000, no-null)* | — | 0.1500 (`--auto`) | FAMSA: 0.2060 | 0.2740 / 0.0000 (113.1 s) | **0.6814 / 0.2955** (56.9 s) | — |
| *Synthetic `BB11030` (N = 5,000, no-null)* | — | 0.2240 (`--auto`) | FAMSA: 0.1140 | 0.2890 / 0.0000 (187.2 s) | **0.8935 / 0.7536** (98.2 s) | — |

Scores are SP / TC. The two synthetic large-N rows expand the 14-sequence structural cores with 15–45% uniform substitution and a 25% chance of a 3-aa deletion; note that v1.2.0 yields 7,561 and 19,362 total columns respectively (over-gapping that SP does not penalize; see Limitations).

### Phylogenetic trees (Simulated Internal Panel, v1.2.0 — see Independent Open Benchmark above for empirical trees)

![CLADON phylogeny and nucleotide/codon benchmarks](figures/fig2_phylo_accuracy_speed.png)

*Figure 2 reflects v1.2.0 benchmarks; see the v1.7.0 table above for current likelihoods and runtimes.*

| Regime (32 taxa unless noted) | IQ-TREE 3.1.4 (nRF / s) | FastTree 2.2.0 (nRF / s) | CLADON v1.1.0 (nRF / s) | **CLADON v1.2.0 (nRF / s / model)** |
|---|---:|---:|---:|---|
| Dev `short_aa` (n = 20) | 0.0966 / 22.7 s | 0.1034 / 0.5 s | 0.0966 / 1.00 s | **0.0948** / 1.40 s (LG 19, Q.pfam 1) |
| Dev `deep_aa` (n = 20) | 0.0569 / 48.0 s | 0.0552 / 0.6 s | **0.0517** / 1.50 s | 0.0586 / 2.74 s (LG 20/20) |
| Dev `heterotachy_aa` (n = 20) | **0.0345** / 48.5 s | 0.0362 / 0.5 s | 0.0414 / 1.43 s | 0.0397 / 2.51 s (LG 20/20) |
| Dev `gapped_aa` (n = 20) | 0.0448 / 82.5 s | 0.0466 / 0.5 s | 0.0431 / 2.13 s | **0.0345** / 3.17 s (LG 20/20) |
| Dev `dna_gtr` (n = 20) | **0.0517** / 7.9 s | 0.0621 / 0.3 s | 0.0638 / 0.57 s | 0.0586 / 2.07 s (GTR 20/20) |
| Held-out `blind_deep_qpfam` (n = 10) | **0.0414** / 46.9 s | 0.0483 / 0.6 s | 0.0552 / 1.63 s | 0.0621 / 2.90 s (Q.pfam 10/10) |
| Held-out `blind_hetero_jtt` (n = 10) | **0.0172** / 47.0 s | 0.0241 / 0.5 s | 0.0310 / 1.55 s | 0.0207 / 2.24 s (JTT 10/10) |
| Held-out `blind_gapped_wag` (n = 10) | 0.0276 / 79.0 s | **0.0241** / 0.5 s | 0.0310 / 2.06 s | 0.0345 / 2.98 s (WAG 10/10) |
| Held-out `blind_dna_hky` (n = 10) | 0.0517 / 7.7 s | 0.0552 / 0.3 s | 0.0517 / 0.61 s | 0.0552 / 1.89 s (GTR 10/10) |
| **9-regime mean nRF** | **0.0469** | 0.0506 | 0.0517 | 0.0510 |
| Scale 1,000-taxon protein | — | **0.0843** / 13.0 s | 0.0893 / 26.7 s (0.447 GB) | 0.0893 / 21.3 s (0.479 GB) |
| Scale 10,000-taxon protein | — | **0.0851** / 154.0 s | 0.0915 / 120.1 s (1.118 GB) | 0.0892 / 111.8 s (0.583 GB) |

Comparator 32-taxon timings were single-threaded on CPU (retained from v1.1.0); CLADON uses multi-core OpenMP CPU (capped at ≤ 8 threads per site-pattern loop). Lower nRF is better.

### Homology-test calibration and production scaling

![CLADON homology controls, encoder ablation and scaling](figures/fig3_nulls_ablation_scale.png)

All null tests below use α = 0.01 with zero encoder re-encoding.

- **Standard i.i.d. nulls (N = 16):** 0/20 (0.0%) protein and 0/10 (0.0%) DNA (v1.1.0: 0/20 protein, 1/10 DNA).
- **Out-of-sample i.i.d. proteins (`cpp_lite`, L = 80–200):** 1/40 at N = 6, 0/20 at N = 16, 0/20 at N = 40, and 0/20 at N = 64 (pooled 1/100 = 1.0%; mean t from -0.05 to +0.65).
- **Out-of-sample i.i.d. proteins (`CladonESM35`, L = 80–200):** 1/20 at N = 6, 1/20 at N = 16, 0/20 at N = 40 (mean t = -0.16), and 0/20 at N = 64 (mean t = -0.10) (pooled 2/80 = 2.5%).
- **Out-of-sample i.i.d. DNA (L = 120–240):** 2/40 at N = 2, 0/40 at N = 16, and 0/20 at N = 40 (pooled 2/100 = 2.0%).
- **Natural protein vs reversed natural protein (N = 2, HOMSTRAD):** 1/60 (1.7%) on seed 202601 and 1/60 (1.7%) on fresh seed 202602 (v1.1.0 on seed 202601: 6/60 = 10.0%; v1.1.0 README: 1/60).
- **Unrelated natural HOMSTRAD sets (seed 202601 / fresh seed 202602):** 5/60 (8.3%) / 3/60 (5.0%) at N = 2 (v1.1.0 seed 202601: 8/60 = 13.3%; v1.1.0 README: 11/60 = 18.3%), 0/40 / 0/40 at N = 8, 0/40 / 1/40 (2.5%) at N = 16, and 3/20 (15.0%) / 2/20 (10.0%) at N = 40.

| Stress workload (subprocess peak RSS, pairwise `no-null`) | CLADON v1.0.1 | CLADON v1.1.0 | **CLADON v1.2.0** |
|---|---:|---:|---:|
| DNA 12,000 nt pair (8% sub) | 3.42 GB / 210.0 s | 0.116–0.136 GB / 5.6–10.9 s | **0.142 GB** / 17.1 s (no PyTorch) |
| Viral genome 30,000 nt pair (8% sub) | 21.6 GB/thread | 0.949 GB / 17.0 s | **0.172 GB** / 45.1 s (5.5× less RAM) |
| Protein 5,000 aa pair (`cpp_lite`) | 0.64 GB/thread / 65.0 s | 0.119 GB / 4.5 s | **0.120 GB** / 9.6 s |
| Skewed N = 20,000 Voronoi spanner (64 hubs) | 4.66 GB | 0.233 GB / 0.40 s | **0.200 GB** / 0.71 s |
| 10,000-taxon protein tree | ~27 GB / nRF 0.2037 | 1.118 GB / nRF 0.0915 | **0.583 GB** / nRF 0.0892 (1.92× less RAM) |

#### v1.2.4 paired long-pair & SIMD verification (same 32-core CPU host, 8 threads)

| Workload | CLADON v1.2.3 (3-run mean) | **CLADON v1.2.4** |
|---|---:|---:|
| Human vs chimp mitogenome (`NC_012920.1` vs `NC_001643.1`) | 0.303 GB / 29.83 s | **0.300 GB** / **28.73 s** |
| HIV-1-like 5'/3' LTR repeat pair (9.7 kb, 634-nt LTRs) | 0.144 GB / 8.50 s | 0.153 GB / **8.02 s** |
| DNA 12,000 nt pair (8% sub) | 0.175 GB / 10.52 s | **0.133 GB** / **9.89 s** |
| Viral genome 30,000 nt pair (8% sub) | 0.179 GB / 26.09 s | **0.168 GB** / **24.50 s** |
| Natural protein 5,000 aa pair (`cpp_lite`) | 0.149 GB / 6.89 s | 0.149 GB / **6.63 s** |
| AT-rich 16,000 nt 3'-del (75% AT, 382-nt del) | 0.2899 recall / 18.84 s / 0.538 GB | **1.0000** recall / 19.63 s / **0.173 GB** |
| 1,000-taxon protein tree (SIMD CTMC) | 0.0883 nRF / 22.8 s / 0.502 GB | 0.0883 nRF / **21.7 s** / 0.502 GB |

## Limitations

- **Homology recall tradeoff on remote proteins:** omitting the contextual embedding channel from the homology test restored nominal i.i.d. calibration at N = 40–64 on both encoders, but lowered recall on divergent twilight families (RV11 30/38 vs 36/38, HOMSTRAD 364/402 vs 395/402, SABRE 252/423 vs 369/423, OXBench 374/395 vs 382/395).
  On natural HOMSTRAD sets at N = 40, false calls remain 3/20 (seed 202601) and 2/20 (seed 202602), reflecting real-protein structural/fold similarity and residual block-boundary effects rather than i.i.d. drift (0/40 at N = 40).
- **Where tree incumbents lead and held-out split:** IQ-TREE 3.1.4 leads CLADON v1.2.0 on 7 of 9 32-taxon regimes (all except `short_aa` and `gapped_aa`, mean 0.0469 vs 0.0510), and FastTree 2.2.0 also has a slightly lower 9-regime mean (0.0506) and lower 1,000/10,000-taxon nRF (0.0843 vs 0.0893; 0.0851 vs 0.0892).
  Relative to v1.1.0, the 5 dev tree regimes improved (mean 0.0593 → 0.0572) while the 4 held-out regimes shifted slightly higher (0.0422 → 0.0431; `blind_deep_qpfam`, `blind_gapped_wag`, `blind_dna_hky`, and dev `deep_aa` rose slightly while `blind_hetero_jtt` improved 0.0310 → 0.0207).
- **Runtime regressions on small trees and long pairs:** 32-taxon trees are 1.4–2× slower than v1.1.0 (from wider SPR screening and GTR EM), and the 12k/30k/5k pairwise benchmarks ran slower on this host (17.1 s, 45.1 s, and 9.6 s vs 5.6–10.9 s, 17.0 s, and 4.5 s in v1.1.0).
- **Large-N over-gapping:** on the synthetic N = 2,000 and N = 5,000 expansions (substitutions and deletions only), v1.2.0 achieves high core SP/TC (0.6814 / 0.2955 and 0.8935 / 0.7536) but produces 7,561 and 19,362 total columns — over-gapping that SP does not penalize. FAMSA and MAFFT `--auto` remain much faster at N ≥ 2,000.
- **Pure-nucleotide, short-sequence and non-coding RNA limits:** explicit `alphabet="dna"` trails MUSCLE 5.3 on coding DNA (use `alphabet="auto"` or `"codon"`).
  Homology recall drops on very short inputs (< 25–40 aa or < 30 nt), sequences with fewer than 5 canonical residues or homopolymers return `homologous=False` (p = 1.0), and long pairs (> 4M cells) skip terminal trim, detrending, and the far scale in the null test. Non-coding RNA base-pairing and domain rearrangements are not modeled.
- **Pretrained encoder and fallback:** `CladonESM35` uses a pretrained language model; the pure-C++ fallback (`cpp_lite`) scores below MUSCLE 5.3 and MAFFT.

<details><summary>Runtime scaling paths (logged in <code>result.stats</code>)</summary>

| Component | Regime transition | Behavior |
|---|---|---|
| Embedding storage | total residues > 500,000 | Stores 480-dim embeddings in an automatically unlinked float16 memory-mapped temp file (`used_fp16_mmap = 1`; `q3` and `qp` stay FP32 in RAM). |
| Large-N MSA architecture | N ≤ 36 / ≤ 256 / > 256 | `complete` / `sparse_exact` progressive consistency / `plan7_medoid_hmm`: canonical full-length farthest-point medoid backbone (`K_core = 64`, core eligibility `len >= 0.65 * median`), Match-state classification (`occ >= 0.50` and `col_gamma >= 0.05`), Plan-7 position-specific Dirichlet transitions (`alpha0 = 1/sqrt(K_core)`), near-node CTMC profiles (`t_near` protein, `0.5 * t_near` DNA; KA beta fitted per family via `solve_ka_beta_from_sample`), and parallel 5-state projection + deterministic insert packing. |
| Pair-HMM DP | L1·L2 ≤ 2.5M / ≤ 4M / > 4M | Flat 5-state DP / checkpointed O(L·sqrt(L)) full DP / empirical-null spaced-seed anchor-envelope banded checkpointed DP doubling width until `boundary_mass ≤ 1e-3`. |
| Divergence scoring | L1·L2 ≤ 4M vs > 4M (all N) | Calibrated two-scale `logZ(t)` mixture with cached `(s_emb, s_pssm)` at every N vs single-bin anchor-banded Pair-HMM above 4M cells. |
| Profile-profile MEA (N ≤ 256) | M1·M2 > 4,000,000 | Banded O(M·W) MEA DP doubling width on band touch with lazy isotonic seriation and scale-invariant `cov = total_edge_w / min(sum_wA, sum_wB)` (`cov / (cov + 0.01)`, `need_prof_score = (cov < 0.01)`). |
| Phylogeny engine | `N <= 6,000`, `pml_mat_bytes <= 96 MiB`, `pml_work_bytes <= 1,536 MiB` vs larger | `pathml_g4_spr`: Boost-free PathML Gamma4 kernel using a tiled (`TILE = 16`, 8-thread reference) working-set proxy (`pml_work_bytes` is a formula proxy; measured `VmHWM` reaches ~1.0–2.6 GB at large N) and tiled BIC selection (never allocates legacy CLVs when PathML runs). Covers DNA up to N = 6,000 and protein up to ~2,790 (at 200 patterns under 1,536 MiB); excludes explicit `--c20` and gapped `--indel`. Larger matrices route before `eng.R` selection to FP32/CAT20 (protein) or Gamma2 + GTR EM (DNA) with local 1-hop dirty-edge NNI. |

</details>

<details><summary>Audited fixed internal constants</summary>

| Module | Constants and ranges | Role |
|---|---|---|
| Scoring and calibration | `w_seq=1.0`, `w_3di=1.0`, `w_emb=2.0`, `w_pssm=1.0`, `rho_3di=1.0`; EBA shift -0.5, variance floor 1e-6; CTMC mutual-information quadrature I(t)/H(pi) in {e^-1, e^-2}; 16-bin grid 0.12–3.12; log-evidence clamp [-16, 16]; Karlin-Altschul bracket [0.15, 4.50], diagonal exclusion 0.08; posterior prune 1e-3 (floor 5e-4); direct 3Di one-hot 0.99; EM channel cache cap 256 MB | Multi-channel log-odds, Karlin-Altschul scaling, and caching |
| Bi-affine gap EM & Plan-7 HMM | Initial (d1, e1, d2, e2) = (0.030, 0.68, 0.006, 0.94) protein / (0.012, 0.86, 0.002, 0.96) nucleotide; priors `PRIOR_M=50`, `PRIOR_G=10`; Plan-7 activation `N > 256`, `K_core = 64` (14-fam sweep: K=32 0.7848, K=64 0.8398, K=128 0.8371), core eligibility `0.65 * median`, Match thresholds `occ >= 0.50` and `col_gamma >= 0.05` (open cliffs), Dirichlet pseudocount `alpha0 = 1/sqrt(K_core)` (= 0.125), near-node CTMC `t_near` (protein) / `0.5 * t_near` (DNA, open cliff; KA beta fitted via `solve_ka_beta_from_sample` for all alphabets); coverage blend `cov / (cov + 0.01)` with `min(sum_wA, sum_wB)` & `cov < 0.01`; MEA gap penalty -1e-4 | Regularized gap adaptation and large-N Plan-7 Match-state projection |
| Homology and ORF tests | Nominal α = 0.01; null weights `(1, 1, 0, 1)` protein / `(1, 0, 0, 0)` nucleotide; protein pLM trim `min(10, max(0, (L - 15) / 4))`; 2D Legendre degree 3; B = 5 forward blocks; up to 32 SHA-256-ordered pairs; finite `NaN`/`Inf` guards; ORF test L ≥ 60 nt, ≥ 20 codons, ≥ 90% stop-free across all 6 frames | Orientation-preserving null calibration and automatic coding detection |
| PathML phylogeny & support | Admission `N <= 6,000`, `pml_mat_bytes <= 96 MiB`, tiled working-set proxy `pml_work_bytes <= 1,536 MiB` (`n_thr_est = 8`, binding ~2,790 protein at 200 patterns), 32 MiB `Quartets::collect` chunk, 32 MiB `SectorSweep` / 192 MiB outer-chunked `WaveTile` support schedule; L-BFGS history `m = 16`; Gamma4 4-term Cornish–Fisher quartile integral `alpha >= 1e3` (< 3e-10 vs. SciPy across `[1e-4, 1e8]`, smooth central-difference gradient across 1,000 and 10,000); Phase 0 BIC stop `0.5 * log(m)` per move (open cliff); Phase 1 <= 2 exact ML polish passes (`tol = max(1e-3, 1e-7 * abs(LL))`, flat across 1/2/4); 5-branch NNI screen `-2 * log(m)` (`N <= 1,000`); `I4` horizon `2.5 * log2(N)` (flat across 0.5x–2x); 4-arm-cut equilibrium-lifted 5-branch quartet max-minus-min RELL (`B = 1,112`, Vose-Alias for `M_eff <= 65,536`, Poisson/normal above; polytomy guard `length <= 2e-7` or `delta <= max(1e-4, resolution(LL))`, flat across 0.5x–2x); legacy convergence-stopping support Newton (<= 1e-6, max 16 iters); `--collapse-polytomies` default 0.95 | Path-conditional ML search, model fitting, and calibrated branch support |

</details>

## Citation

```bibtex
@software{tarashansky2026cladon,
  author  = {Tarashansky, Alexander},
  title   = {CLADON: Structure-Aware Multiple Sequence Alignment and Phylogenetic Tree Inference},
  year    = {2026},
  version = {1.7.0},
  url     = {https://github.com/openevidence/cladon},
  license = {MIT}
}
```

See also [CITATION.cff](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
