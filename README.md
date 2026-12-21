# CLADON

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/cladon/blob/main/paper/CLADON.pdf)

https://github.com/user-attachments/assets/4937bf23-dbb5-40a0-aa81-c444e52279b3

**Structure-aware multiple sequence alignment and maximum-likelihood phylogenetic tree inference with no dataset-specific tuning.**

*Current release: v1.4.0 (canonical LG/C20 tables, calibrated RELL range-aLRT support, exact column/strand symmetry, iterative O(N) Newick, and self-widening ML-SPR; v1.4.0 open tables appear below, while earlier internal panels, figure plates, and the paper PDF are retained from v1.2.0/v1.1.0).*

CLADON aligns protein, DNA, RNA and coding sequences and infers maximum-likelihood trees in one C++20/OpenMP engine, with optional PyTorch CUDA acceleration.

For proteins it combines amino-acid substitutions (LG), predicted 3Di structural states, evolutionary profiles and protein-language-model embeddings from a bundled 33.5M-parameter encoder (`CladonESM35`). A Pair-HMM, consistency diffusion and tree-guided refinement turn these signals into one alignment.

- **Twilight-zone alignment:** 0.8012 SP / 0.5804 TC on BAliBASE 3 RV11 (< 20% identity), 0.8588 / 0.7478 on HOMSTRAD, 0.7492 / 0.5769 on held-out SABRE, 0.9342 / 0.8657 on OXBench, and 0.8956 / 0.7593 on BAliBASE-DNA (`auto`, 6-frame ORF).
- **Large-N scaling:** associative hub-frame consistency lifts synthetic N = 2,000 `BB11005` core SP from 0.2740 to 0.6814 (TC 0.2955) and N = 5,000 `BB11030` from 0.2890 to 0.8935 (TC 0.7536) at roughly 2× the speed; lazy seriation cuts 30,000-nt viral genome peak RAM from 0.949 GB to 0.172 GB (5.5× less).
- **Large trees:** `sim_1000taxa` nRF improves to 0.0812 (ahead of FastTree2 0.0843 and VeryFastTree 0.0843) and `sim_10000taxa` to 0.0861 in 0.59 GB RAM; `v1.4.0` also improves all 11 open empirical matrices over `v1.2.4` (mean +806.5 LL; see [Known issues](#known-issues) and [Independent Sealed Evaluation](#independent-sealed-evaluation-v140-vs-v124-aggregate-only)).
- **Calibrated forward homology test:** reuses already-encoded forward residue-level features (zero extra encoder passes) with 2D Legendre positional detrending and canonical SHA-256-ordered pairing, yielding 1/100 (1.0%) false positives on out-of-sample i.i.d. random proteins with `cpp_lite` and 2/80 (2.5%) with `CladonESM35` at α = 0.01.
- **Direct 3Di input and incremental `--add`:** accepts experimental or AlphaFold Foldseek 3Di strings via `struct_3di` and adds new sequences onto existing alignments without altering existing column homology.
- **Order-invariant:** byte-identical alignments and Newick trees regardless of input FASTA order.


## Known issues

- **Large-N MSA column expansion (deferred to v1.5.0):** Balifam 1000 width stays 11.23× (tail collapses: `PF00687` 0.159 SP at 44.1×, `PF00079` 0.260 at 32.6×, `PF02868` 0.261 at 30.6×; `PF00078` shifted −0.1005 SP under the −0.0022 mean). N = 1,024 random proteins expand 122.46× while reporting `homologous = False` and `homology_status = "no_homology_detected"`.
- **Large-tree wall time and N > 2,000 path:** Self-widening ML-SPR (N <= 2,000) beats IQ-TREE3 `-fast` on 8/11 open matrices and ties 2, at 3×–17× longer runtime (`dna_994` 1314.5 s vs. 76.9 s in v1.2.4, 51.6 s IQ-fast, 45.0 s VeryFastTree). Above N = 2,000, DNA uses `Gamma2 + FP32 + 2-hop SPR` (SILVA N = 2,500: +886.5 LL vs. v1.2.4, trails FastTree2 −1,041.8 LL and VeryFastTree −700.8 LL).
- **Support power tradeoff at >= 0.95:** Calibrated max-minus-min RELL keeps 0.6324 of true splits on 50 simulated 32-taxon trees (vs. 0.8496 in v1.2.4 and 0.660 for IQ-TREE `-alrt`, at 0.0000 FPR); `--collapse-polytomies` at 0.95 drops ~23–31% of true splits on held-out sets.
- **6-frame short-ORF sensitivity:** Testing all 6 reading frames (union bound 6×) halves auto-ORF detection on short 360–450 nt coding families (`BAliBASE-DNA` `auto`: 98/141 vs. 105/141 ORFs, SP 0.8956 vs. 0.9014; use `alphabet="codon"` when coding strand is known).
- **Directional vs. strand-symmetric modes:** Proteins, 3Di, and RNA (`alphabet="rna"`) are directional by design. Unstranded DNA MSA (`alphabet="dna"`), 6-frame coding DNA (`alphabet="auto"`), and DNA trees (`infer_tree`) are exact under reverse complement (0/741,588 differing pairs on 20 Rfam DNA families, 0 chars on 16.5 kb mitogenomes, RF 0 on 10/10 empirical DNA trees).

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

## What's new in v1.4.0

- **Canonical LG and C20 substitution tables:** Fixed 6 drifted Le & Gascuel (2008) exchangeabilities (`C-M`, `I-P`, `K-P`, `L-P`, `M-P`, `L-S`) and regenerated `Q_lg` and all 20 empirical 3Di-conditioned `c20` matrices (`<= 5e-5` LL parity vs. `IQ-TREE 3.1.4 -blfix`), guarded by permanent SHA-256 tests.
- **Calibrated RELL range-aLRT branch support:** OpenMP pre-drawn bootstrap (`B = 1,112`; Vose-Alias multinomial for `M_eff <= 65,536`, Poisson/normal above; `~4.4 KB/pattern` RAM) cuts star-tree false splits from 217/580 (37.4%) to 18–21/580 (3.1–3.6%) and aligns `--collapse-polytomies` to 0.95 with 6-decimal formatting (`c_hac` retained at 1.0 for backwards compatibility).
- **Exact order and strand symmetry:** Full-input `detect_alphabet` (handles `X`-masked DNA without breaking peptides or order invariance), 6-frame coding ORF detection, exact canonical-strand DNA alignment and phylogeny, strict weak orders across all comparators, and missing-data default gaps (`--indel` opt-in).
- **Iterative `O(N)` Newick and deeper ML search:** Non-recursive Newick writer (safe on 2,500-tip combs under 512 KiB stack), Fitch-MP + BIONJ start selection, universal 2-hop `spr2_sweep`, self-widening lazy ML-SPR (`N <= 2,000`), `CAT20` full-tree refresh (`N > 2,000` proteins), and CTMC mutual-information quadrature (`I(t)/H(pi) = e^-1, e^-2`).

Full release notes: [CHANGELOG.md](CHANGELOG.md).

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


### Independent Sealed Evaluation (v1.4.0 vs. v1.2.4, Aggregate-Only)

Strictly aggregate results on 13 executed datasets (12 independent held-out + 1 large-N MSA size-scaling suite; measured on `cladon==1.4.0` vs. `cladon==1.2.4`; zero dataset identifiers listed):

- **Large empirical phylogenies (9 unseen alignments, fixed-topology IQ-TREE `-te` ML LL):** Under a lifted 11,500 s cap (all 9/9 completed; every baseline completed 9/9 under 600 s), CLADON v1.4.0 wins **9W / 0T / 0L** over v1.2.4 (mean **+4,358.52 LL**, median **+1,780.06 LL**, 95% CI [+1,533.83, +8,627.96]), moving from 0W / 0T / 9L to **5W / 0T / 4L** vs. FastTree 2.2.0 (median **+26.95 LL**, mean −1,135.41 LL, CI [−3,356.25, +446.19]) and **5W / 0T / 4L** vs. VeryFastTree 4.0.5 (median **+185.88 LL**, mean −923.69 LL, CI [−3,092.54, +650.79]). **Runtime tradeoff:** under the original strict 600 s per-tree cap, **4 of 9** v1.4.0 runs exceeded 600 s (5/9 completed vs. 9/9 for incumbents); same-host 24-thread total wall time is **12.30×** v1.2.4 (mean 918.54 s vs. 74.67 s, median delta +437.31 s; mean peak RSS 1.89 vs. 1.63 GB).
- **Large simulated trees (2 unseen alignments, both < 600 s):** Mean nRF improves **0.0821 → 0.0730** (−0.0091 vs. v1.2.4; FastTree 2.2.0 0.0683) at 1.87× wall time (150.77 vs. 80.47 s) and nearly identical peak RSS (0.583 vs. 0.577 GB).
- **Protein MSA (2 suites: 1 held-out structural, 1 large-N scaling):** SP stays at parity (**0.8087** vs. 0.8090 in v1.2.4; +0.0470 vs. FAMSA2, +0.0581 vs. MAFFT `--auto`, +0.0736 vs. ClustalO), TC 0.6565 vs. 0.6589, mean column expansion 13.61× vs. 13.61× (large-N width rebuild queued for v1.5.0).
- **Open null follow-up note:** On the independent evaluation draw, star-tree false splits drop from 217/580 to 7/580 (1.21%; 5-seed spread 7–10/580), and N = 2,048 drops to 3.52% (DNA) / 1.96% (protein). Two open follow-up items remain for v1.5.0: pure i.i.d. DNA (L = 200) showed 16/157 (10.19%) at N = 160 and 30/253 (11.86%) at N = 256 on single draws, and random N = 256 protein exceeded a 300 s timeout.

### v1.4.0 Open Development Benchmark, Scale Tree, MSA, and Null Calibration

Measured in fresh 8-core Linux containers (`OMP_NUM_THREADS=8`; peak child RAM via `/proc/self/status` `VmHWM`; protein MSA suites on 1× H100 GPU). These 11 empirical matrices are the open development tier (see the Independent Sealed Evaluation section above for v1.4.0 sealed results; the 94 × 270,580 matrix `prot_94` is omitted here).

Fixed-topology ML log-likelihoods use IQ-TREE 3.1.4 `-te` (`GTR+G4` empirical `+F` for DNA, `LG+G4` for protein). On `dna_101`, v1.2.4 ran with explicit `alphabet="dna"` for apples-to-apples comparison, while v1.4.0 auto-detects DNA under default `auto`.

CLADON's `--c20` option uses 20 empirical 3Di-state-conditioned amino-acid profiles (not Quang et al. 2008 C20). Branch supports use a Shimodaira–Hasegawa-style 3-NNI max-minus-min RELL contrast (B = 1,112 resamples; exact Vose-Alias multinomial for `M_eff <= 65,536`, Poisson/normal above; `~4.4 KB/pattern` RAM; `--collapse-polytomies` default 0.95).

#### Open Development Empirical Phylogenies (11 Matrices, 10 Unique — IQ-TREE 3.1.4 `-te` ML LL / Wall / RAM)

| Matrix | v1.2.4 LL / Wall | v1.4.0 LL / Wall / RAM | IQ-TREE3 fast LL / Wall | FastTree2 LL / Wall | VeryFastTree LL / Wall | CLADON Internal Best LL at IQ / FT Wall | Col / RC RF |
|---|---:|---:|---:|---:|---:|---:|---:|
| dna 59 | -53991.57 / 19.80 s | -53902.92 / 8.14 s / 0.21 GB | -53900.94 / 1.89 s | -53959.28 / 10.02 s | -53928.04 / 5.37 s | in setup / -53903.0 done | 0 / 0 |
| dna 101 | -64782.30 / 30.33 s | -64780.45 / 64.88 s / 0.20 GB | -64914.73 / 1.96 s | -64914.36 / 5.17 s | -64975.62 / 2.71 s | in setup / -64965.2 | 0 / 0 |
| dna 125 | -825211.24 / 106.21 s | -825204.12 / 79.31 s / 1.66 GB | -825204.13 / 13.27 s | -825660.01 / 91.56 s | -826244.94 / 42.06 s | in setup / -825257.9 done | 0 / 0 |
| dna 128 | -825216.22 / 159.16 s | -825210.63 / 111.37 s / 1.69 GB | -825210.52 / 25.67 s | -825666.25 / 103.57 s | -826251.32 / 44.69 s | in setup / -825530.8 | 0 / 0 |
| dna 150 | -39754.30 / 4.04 s | -39625.08 / 18.96 s / 0.19 GB | -39666.92 / 1.71 s | -39758.74 / 4.55 s | -39734.56 / 2.41 s | in setup / -39790.3 | 0 / 0 |
| dna 218 | -134625.78 / 13.43 s | -134265.68 / 54.30 s / 0.34 GB | -134404.88 / 4.51 s | -134529.22 / 12.31 s | -134673.94 / 5.52 s | in setup / -134778.9 | 0 / 0 |
| dna 354 | -6867.27 / 5.03 s | -6576.93 / 18.81 s / 0.16 GB | -6583.00 / 1.83 s | -6591.73 / 2.77 s | -6584.33 / 1.39 s | in setup / in setup | 0 / 0 |
| dna 404 | -161280.09 / 70.39 s | -156226.07 / 221.06 s / 1.94 GB | -156984.99 / 57.71 s | -157313.51 / 168.48 s | -157588.32 / 60.46 s | in setup / -156213.0 | 0 / 0 |
| dna 500 | -86090.88 / 21.16 s | -85813.83 / 92.28 s / 0.45 GB | -85918.48 / 7.14 s | -85943.42 / 19.14 s | -85945.60 / 8.26 s | in setup / in setup | 0 / 0 |
| dna 994 | -351538.37 / 76.87 s | -348908.33 / 1314.54 s / 2.28 GB | -349677.74 / 51.62 s | -349402.01 / 119.87 s | -349633.00 / 45.01 s | in setup / -350585.6 | 0 / 0 |
| prot 140 | -120895.47 / 6.79 s | -120868.37 / 78.58 s / 0.48 GB | -120874.49 / 7.93 s | -120861.94 / 10.70 s | -120890.89 / 3.47 s | in setup / -120767.1 | 0 / N/A |

Anytime columns report CLADON's monotone best internal `STAGE` LL reached by each incumbent's wall time (`in setup` if still inside starting-tree/model setup; `<LL> done` if already finished). Internal model LL can differ from IQ-TREE `-te` by a constant when BIC picks a non-LG protein matrix (e.g. `prot_140` −120,734 internal vs. −120,868 `-te` `LG+G4`).

#### Large-Scale Trees, 32-Taxon Regimes, Support Power, and Open MSA Suites (v1.2.4 vs. v1.4.0)

| Benchmark | v1.2.4 | v1.4.0 | Notes |
|---|---:|---:|---|
| Scale 1000 taxa tree nRF / Wall / RAM | 0.0883 / 26.6 s / 0.48 GB | 0.0812 / 76.0 s / 0.58 GB | Beats FastTree2 0.0843 and VeryFastTree 0.0843 |
| Scale 10000 taxa tree nRF / Wall / RAM | 0.0902 / 188.0 s / 0.58 GB | 0.0861 / 339.8 s / 0.59 GB | Beats VeryFastTree 0.0899; FastTree2 0.0851 |
| SILVA 138.2 2500 taxa LL / Wall / RAM | -410638.94 / 38.1 s / 0.69 GB | -409752.45 / 50.0 s / 0.50 GB | DNA `Gamma2 + FP32 + 2-hop SPR`: +886.5 LL & 27% less RAM vs. v1.2.4; trails FastTree2 −1,041.8 LL & VeryFastTree −700.8 LL (31.5 s) |
| 32t short AA nRF / Wall | 0.0983 / 1.33 s | 0.1000 / 1.37 s | 20 replicates |
| 32t deep AA nRF / Wall | 0.0621 / 2.59 s | 0.0569 / 2.40 s | 20 replicates |
| 32t heterotachy AA nRF / Wall | 0.0362 / 2.54 s | 0.0362 / 2.41 s | 20 replicates |
| 32t gapped AA nRF / Wall | 0.0362 / 2.87 s | 0.0466 / 2.99 s | Gaps as missing by default for column invariance; v1.4.0 `--indel` gives 0.0483 and drops `dna_59` by −1,134 LL (0.0362 was v1.2.4 order-dependent contiguous indels) |
| 32t DNA GTR nRF / Wall | 0.0603 / 1.04 s | 0.0534 / 0.79 s | 20 replicates |
| 50-tree sim32 support TPR / FPR at 0.95 | 0.8496 / 0.0230 | 0.6324 / 0.0000 | 1,363 true / 87 false splits; IQ-TREE `-alrt` 0.660 TPR (0.000 FPR); power cost vs. v1.2.4 trades for calibrated star null |
| Mattbench twilight 34 SP / TC / Wall | 0.4010 / 0.2743 / 3.41 s | 0.4005 / 0.2738 / 2.21 s | H100 GPU PLM |
| Mattbench superfamily 225 SP / TC / Wall | 0.6962 / 0.4594 / 91.84 s | 0.6966 / 0.4603 / 90.35 s | H100 GPU PLM |
| Balifam 100 59 SP / TC / ColExp / Wall | 0.8994 / 0.6533 / 2.26× / 618.1 s | 0.8993 / 0.6536 / 2.28× / 601.5 s | H100 GPU PLM |
| Balifam 1000 56 SP / TC / ColExp | 0.7940 / 0.4836 / 11.21× | 0.7918 / 0.4769 / 11.23× | H100 GPU PLM, all 56 families |
| BAliBASE-DNA auto 141 SP / TC / ORFs | 0.9014 / 0.7683 / 105 | 0.8956 / 0.7593 / 98 | 6-frame union bound drops 7 short 360–450 nt coding families |
| Rfam ncRNA 20 SP / TC / ColExp / Wall | 0.8954 / 0.6675 / 1.0489× / 13.82 s | 0.8938 / 0.6721 / 1.0448× / 13.99 s | DNA RC diff 0 of 741588 pairs |
| Human chimp mitogenome Wall / RAM | 46.52 s / 0.2781 GB | 45.87 s / 0.2828 GB | DNA RC diff 0 chars |

#### Null Calibration and Invariance Summary (v1.4.0)

| Null / Invariance Check | v1.2.4 | v1.4.0 |
|---|---:|---:|
| Star tree 20x32t support >= 0.95 false splits | 217 | 19 |
| Star tree 20x32t collapse polytomies kept splits | 437 | 19 |
| Structureless tree N 16 support >= 0.95 false splits | 3 | 0 |
| Structureless tree N 32 support >= 0.95 false splits | 12 | 0 |
| Structureless tree N 160 support >= 0.95 false splits | 31 | 7 |
| Structureless tree N 2048 support >= 0.95 false splits | 302 | 43 |
| Structureless MSA N 1024 column expansion | 105.00× | 122.46× |
| Real DNA 59 5-seed flip share / flips / mean SD | 0.0000 / 0 / 0.0000 | 0.0179 / 1 / 0.0040 |
| Role swap 20 unrelated pairs fwd / rev FP | 0 / 0 | 0 / 0 |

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

*Figure 2 reflects v1.2.0 benchmarks; see the v1.4.0 table above for current likelihoods and runtimes.*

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
| Homology spanner | N ≤ 36 / ≤ 1,000 / > 1,000 | `complete` / `sparse_exact` (k-NN ∪ MST ∪ hubs) / `megascale_voronoi` (recursive bounded-bucket Voronoi with cap max(64, ceil(sqrt(N))) and up to 64 top-level consensus hubs). |
| Pair-HMM DP | L1·L2 ≤ 2.5M / ≤ 4M / > 4M | Flat 5-state DP / checkpointed O(L·sqrt(L)) full DP / empirical-null spaced-seed anchor-envelope banded checkpointed DP doubling width until `boundary_mass ≤ 1e-3`. |
| Divergence scoring | L1·L2 ≤ 4M vs > 4M (all N) | Calibrated two-scale `logZ(t)` mixture with cached `(s_emb, s_pssm)` at every N vs single-bin anchor-banded Pair-HMM above 4M cells. |
| Guide tree and consistency | N ≤ 1,000 vs > 1,000; N ≤ 512 | UPGMA + direct sparse consistency vs iterative medoid bisection + associative 3-hop hub-frame consistency (≤ 64 hubs), with balanced guide-tree weights at all N. Split refinement runs for N ≤ 512 (≤ 160 splits). |
| Profile-profile MEA | M1·M2 > 4,000,000 | Banded O(M·W) MEA DP doubling width on band touch. Megascale merges band on weighted hub-column indices; otherwise isotonic seriation runs lazily on the first banded merge. |
| Phylogeny engine | N ≤ 128 / ≤ 1,200 / ≤ 2,000 / > 2,000 | BIONJ + Fitch-MP (N ≥ 16) + Gamma4 + self-stopping NNI + 2-hop SPR + self-widening lazy ML-SPR (≤ 2,000; BME-SPR at 128 < N ≤ 1,200; initial GTR EM at N ≤ 1,200; FP32 CLV guard > 2 GiB). Above N = 2,000 (72× runtime step at 2,000 → 2,001): landmark BIONJ + 2-hop SPR (cap 1,000) + CAT20 (protein non-C20, full-tree refresh round 5) or Gamma2 (DNA / C20) + FP32 CLVs. |

</details>

<details><summary>Audited fixed internal constants</summary>

| Module | Constants and ranges | Role |
|---|---|---|
| Scoring and calibration | `w_seq=1.0`, `w_3di=1.0`, `w_emb=2.0`, `w_pssm=1.0`, `rho_3di=1.0`; EBA shift -0.5, variance floor 1e-6; CTMC mutual-information quadrature I(t)/H(pi) in {e^-1, e^-2} across all alphabets; 16-bin grid 0.12–3.12; log-evidence clamp [-16, 16]; Karlin-Altschul bracket [0.15, 4.50], diagonal exclusion 0.08; posterior prune 1e-3 (floor 5e-4); edge weight 0.25 + 0.75·mean_max_p; direct 3Di one-hot 0.99; EM channel cache cap 256 MB; long-pair envelope spaced seeds w=8/span=10 DNA / w=4/span=5 AA, HSIZE=65,536, MAX_OCC=8, 32-diagonal bins, min 4 votes, Poisson Bonferroni α=1e-4/n_bins, colinear tile-chaining DP (tile_w=max(256, L1/256), cap 512) | Multi-channel log-odds, Karlin-Altschul scaling, and caching |
| Bi-affine gap EM | Initial (d1, e1, d2, e2) = (0.030, 0.68, 0.006, 0.94) protein / (0.012, 0.86, 0.002, 0.96) nucleotide; priors `PRIOR_M=50`, `PRIOR_G=10`; bounds d1 in [1e-4, 0.20], e1 in [0.10, 0.94], d2 in [1e-5, 0.08], e2 in [0.70, 0.99] with e2 ≥ e1 + 0.04; stop < 1e-3 (max 3 passes) | Regularized empirical-Bayes gap adaptation |
| Consistency, hub frame and `--add` | Self-consistency weight 2.0; 2 rounds (1 for N > 512); max 64 hubs (≤ 8 hub columns/profile column, 1e-3·max prune); 0.5/0.5 hub-vs-direct blend; hub-band `sigma_phi=8.0`; Huber 1.345 / Welsch 2.9846 damping 0.7 (lazy); coverage blend `cov / (cov + 0.01)`; MEA gap penalty -1e-4; `--add` penalties (-2.5, -0.35) protein / (-2.0, -0.30) nucleotide at t = 1.0 / 0.5 | Sparse consistency, megascale merges, and incremental alignment |
| Homology and ORF tests | Nominal α = 0.01; null weights `(1, 1, 0, 1)` protein / `(1, 0, 0, 0)` nucleotide; protein pLM trim `min(10, max(0, (L - 15) / 4))`; 2D non-constant Legendre degree 3; B = 5 forward blocks (119 non-identity permutations, early stop `n_ge ≥ 1` after min_k = 16 full / 4 long for N_unique < 8; up to 32 SHA-256-ordered disjoint pairs vs 4 fixed derangements for N_unique ≥ 8); exact zero-entropy homopolymer check; ORF test L ≥ 60 nt, ≥ 20 codons, ≥ 90% stop-free (0/1,200 false triggers verified in v1.1.0) | Orientation-preserving null calibration and automatic coding detection |
| Encoder and phylogeny | Window 1,022 aa, stride 768 aa; Gamma α in [0.15, 8.0] (7 initial / 5 post-search steps); CAT20 (20 rates, N > 2,000 protein non-C20, refresh round 5); Gamma2 (N > 2,000 DNA/C20); FP32 CLVs > 2 GiB; 4,096-pattern Fitch-MP cap; 64 canonical anchors; spectral α clamp [0.1, 100]; opt-in `--indel` μ in [0.005, 0.8]; GTR EM 4 initial + 3 post-search passes; BME-SPR 256/128 exact rational Gini columns; SPR screen -8.0, shell gain max(1.0, 2e-5·|LL|), empty-shell budget `rad_evals > 4,000`; RELL support `B = 1,112` (`TARGET_MC_SE = 0.015`, Vose-Alias multinomial for `M_eff <= 65,536`, Poisson/normal above, 6 Newton iters ≤ 2,000 / 2 above, `~4.4 KB/pattern` RAM), `--collapse-polytomies` default 0.95, `c_hac = 1.0` compat field | Windowed encoding, rate heterogeneity, model fitting, and branch support |

</details>

## Citation

```bibtex
@software{tarashansky2026cladon,
  author  = {Tarashansky, Alexander},
  title   = {CLADON: Structure-Aware Multiple Sequence Alignment and Phylogenetic Tree Inference},
  year    = {2026},
  version = {1.4.0},
  url     = {https://github.com/openevidence/cladon},
  license = {MIT}
}
```

See also [CITATION.cff](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
