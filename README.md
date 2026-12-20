# CLADON

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/cladon/blob/main/paper/CLADON.pdf)

https://github.com/user-attachments/assets/4937bf23-dbb5-40a0-aa81-c444e52279b3

**Structure-aware multiple sequence alignment and maximum-likelihood phylogenetic tree inference with no dataset-specific tuning.**

*Current release: v1.2.4 (empirical-null long-pair seeding and bit-exact SIMD CTMC kernels; paired v1.2.4 long-pair/SIMD verification is shown under Production scaling, while earlier full-suite tables, figures, and the paper PDF are retained from v1.2.0/v1.1.0).*

CLADON aligns protein, DNA, RNA and coding sequences and infers maximum-likelihood trees in one C++20/OpenMP engine, with optional PyTorch CUDA acceleration.

For proteins it combines amino-acid substitutions (LG), predicted 3Di structural states, evolutionary profiles and protein-language-model embeddings from a bundled 33.5M-parameter encoder (`CladonESM35`). A Pair-HMM, consistency diffusion and tree-guided refinement turn these signals into one alignment.

- **Twilight-zone alignment:** 0.8012 SP / 0.5804 TC on BAliBASE 3 RV11 (< 20% identity), 0.8588 / 0.7478 on HOMSTRAD, 0.7492 / 0.5769 on held-out SABRE, 0.9342 / 0.8657 on OXBench, and 0.9014 / 0.7683 on BAliBASE-DNA (`auto`).
- **Large-N scaling:** associative hub-frame consistency lifts synthetic N = 2,000 `BB11005` core SP from 0.2740 to 0.6814 (TC 0.2955) and N = 5,000 `BB11030` from 0.2890 to 0.8935 (TC 0.7536) at roughly 2× the speed; lazy seriation cuts 30,000-nt viral genome peak RAM from 0.949 GB to 0.172 GB (5.5× less).
- **Large trees:** spectral-inverse CTMC profile distances, BIC-before-BME selection, and stack-allocated CAT8 (R = 1) bring 10,000-taxon protein tree peak RAM from 1.118 GB to 0.583 GB (1.92× less) and nRF from 0.0915 to 0.0892 in 111.8 s on the internal benchmark (note: on unseen large empirical and simulated trees, CLADON 1.2.4 trails FastTree2 and VeryFastTree; see Known issues and Independent Sealed Evaluation below).
- **Calibrated forward homology test:** reuses already-encoded forward residue-level features (zero extra encoder passes) with 2D Legendre positional detrending and canonical SHA-256-ordered pairing, yielding 1/100 (1.0%) false positives on out-of-sample i.i.d. random proteins with `cpp_lite` and 2/80 (2.5%) with `CladonESM35` at α = 0.01.
- **Direct 3Di input and incremental `--add`:** accepts experimental or AlphaFold Foldseek 3Di strings via `struct_3di` and adds new sequences onto existing alignments without altering existing column homology.
- **Order-invariant:** byte-identical alignments and Newick trees regardless of input FASTA order.


## Known issues (measured on v1.2.3)

*(All numbers below were measured on `cladon==1.2.3`. Release `v1.2.4` changes only long-pair diagonal seeding for pairs with `L1 * L2 > 4,000,000` and bit-exact SIMD CTMC kernels; 0 of the 394 open MSA families reach that length threshold [max 854,582], so all open MSA suites, phylogenetic trees, branch supports, and null checks below are bit-identical in `v1.2.4`.)*

- **Star-tree branch-support overconfidence (`v1.2.3`, bit-identical in `v1.2.4`):** On 20 pure i.i.d. uniform 20-AA 32-taxon alignments (L = 200, 580 internal splits, zero true branching signal), CLADON assigns support >= 0.95 to **217 of 580 (37.4%)** pure-noise splits — 15.5× higher than IQ-TREE 3.1.4 `-alrt 1000` (14 of 580, **2.41%**). Even with `--collapse-polytomies`, CLADON retains 437 of 580 (75.3%) spurious resolved splits.
- **Column-order dependence in tree inference (`v1.2.3`, bit-identical in `v1.2.4`):** Shuffling alignment columns (n = 1; FastTree 2 gives exact RF = 0/112, nRF = 0.0000) changes trees under default indel-aware mode: on gappy `stamatak_dna_59` (6,951 sites, 44.24% gaps), breaking gap runs collapses the tree to **RF = 100/112 (nRF = 0.8929)** and drops log-likelihood by **−6,430.43 LL** (−53,991.57 to −60,422.01); on nearly gapless `prot_140` (1,104 sites, 0.58% gaps), RF = 18/274 (nRF = 0.0657). With **`--no-indel`**, the gap-run collapse is eliminated (and original `dna_59` LL improves by +84.27, from −53,991.57 to −53,907.30), but smaller column-order dependence persists: `dna_59` **RF = 8/112 (nRF = 0.0714)** and `prot_140` **RF = 20/274 (nRF = 0.0730)**. By contrast, sequence-order shuffle invariance is exact (15/15 PLM GPU alignments and 2/2 empirical trees byte-identical, nRF = 0.0).
- **Large-N (`N ~ 1,000`) MSA column inflation and tail collapses (`v1.2.3`):** On 1,000-sequence Pfam families (`Balifam 1000`, 56 families), column width inflates to **11.252×** reference columns (vs. ClustalO 2.477× and FAMSA2 3.155×; and 105.0× on N = 1,024 pure random proteins, though `homologous=False`), with severe tail collapses on 5 families (including `PF00687`, `PF00079`, `PF02868` at SP 0.23–0.28 and 30–44× column expansion).

- **Reverse-complement asymmetry (measured on v1.2.4):** Proteins, 3Di, and coding-ORF DNA are directional by design. On DNA phylogeny (*stamatak_dna_59*), default mode has RF 18 of 112 (|ΔLL| 98.37) under reverse complement, while `--no-indel` gives RF 0 of 112 (|ΔLL| 0.0245); on non-coding DNA MSA (*Rfam RF00016*, 18 sequences), 2,110 of 16,035 (13.16%) aligned residue pairs differ (Jaccard 0.8684; homology call unchanged).

- **Large-tree log-likelihood and topology deficit (measured on v1.2.4):** On 9 unseen large empirical phylogenies, CLADON 1.2.4 loses to **FastTree 2.2.0 on all 9 of 9** (mean −5,493.94 LL, median −2,941.95 LL) and to **VeryFastTree 4.0.5 on all 9 of 9** (mean −5,282.21 LL, median −2,856.01 LL; also slower than VeryFastTree on 9/9, median +24.87 s). On 2 unseen large-taxon simulated trees, it trails FastTree2 on both (0W/0T/2L, mean nRF 0.0821 vs. 0.0683, +0.0138) and trails VeryFastTree on the 1 tree where VeryFastTree finished (0W/0T/1L).

- **Bundled LG protein model exchangeabilities (v1.0.0–v1.2.4):** Six of the 190 amino-acid exchangeabilities in the bundled LG table (`CM`, `IP`, `KP`, `LP`, `MP`, `LS`, up to 43% off; inherited by the 20 C20 site profiles) differ from Le and Gascuel (2008), shifting fixed-branch log-likelihood by −10.87 on a 140-protein benchmark (WAG, JTT, and Q.pfam are unaffected). Fix queued for upcoming v1.4.0.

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
cladon tree aligned.fasta -o tree.nwk [--c20] [--collapse-polytomies] [--no-indel]
cladon run family.fasta --aln-out aligned.fasta --tree-out tree.nwk
```

CPU only is fine: weights ship in the package, and the optional encoder module and PyTorch are imported lazily only when `CladonESM35` runs, keeping DNA, RNA, tree, and `cpp_lite` processes free of PyTorch.

## What's new in v1.2.0

- **Calibrated divergence mixture and cached channels:** divergence-independent EBA embedding and PSSM matrices are cached once per edge (capped at 256 MB across EM edges), and two-scale Pair-HMM posteriors are weighted by Karlin-Altschul-scaled `logZ(t)`.
- **Associative hub-frame consistency:** for N > 1,000, up to 64 farthest-point Voronoi hubs are aligned into a consensus frame and every sequence projects associatively into it, with balanced guide-tree weights at all N and lazy isotonic seriation.
- **Phylogeny upgrades:** BIC selection now runs before BME-SPR, BME uses Gini-quantile-stratified informative columns with exact site-wise Euclidean distance and continuous-Gamma spectral CTMC inversion, Gamma uses Yang-mean rates, BIONJ initialization uses continuous-Gamma(α = 1) distances (dev LG recovery 57/80 → 79/80),
  DNA GTR uses Hobolth-Jensen spectral-integral EM with branch-length rescaling, indels use streaming O(M) run-length accumulation with pattern compression, rejected NNI swaps restore only the two local CLVs, and N > 2,000 protein trees use stack-allocated CAT8.
- **Orientation-preserving homology test:** evaluates gap-aware Pair-HMM `logZ` over B = 5 forward column-block permutations on residue-level channels (sequence, 3Di, PSSM; omitting the contextual embedding channel), using canonical SHA-256-ordered disjoint pairs.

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


### Independent Sealed Evaluation (measured on v1.2.4, Aggregate-Only)

Strictly aggregate results on 13 executed datasets (12 independent held-out + 1 large-N MSA size-scaling suite; measured on `cladon==1.2.4`; zero dataset identifiers listed):

- **Protein MSA (2 suites: 1 held-out structural + 1 large-N scaling):** Ahead on sum-of-pairs (SP) score against MAFFT 7.526 (`--auto`: **2 wins, 0 ties, 0 losses**, mean 0.8090 vs. 0.7506, +0.0583), Clustal Omega (**2W/0T/0L**, mean 0.8090 vs. 0.7351, +0.0738), and FAMSA2 2.4.1 (**1W/1T/0L**, mean 0.8090 vs. 0.7617, +0.0473; TC score 1W/0T/1L, 0.6589 vs. 0.6236). Column expansion remains much wider than incumbents (mean **13.61×** vs. ClustalO 2.96× and FAMSA2 4.81×; 0W/1T/1L against each).
- **Large empirical trees (9 unseen alignments, fixed-topology ML LL):** **0 wins, 0 ties, 9 losses** vs. FastTree 2.2.0 (mean delta **−5,493.94 LL**, median **−2,941.95 LL**; 95% CI −11,608.35 to −1,930.12) and **0 wins, 0 ties, 9 losses** vs. VeryFastTree 4.0.5 (mean delta **−5,282.21 LL**, median **−2,856.01 LL**; 95% CI −11,347.10 to −1,724.52). Multi-threaded CLADON is faster than single-threaded FastTree2 on 6/9 (median −5.22 s), and slower than VeryFastTree on 9/9 (median +24.87 s).
- **Large simulated trees (2 unseen alignments):** **0 wins, 0 ties, 2 losses** vs. FastTree 2.2.0 on nRF (mean 0.0821 vs. 0.0683, +0.0138; faster on 2/2, 66.7 s vs. 118.33 s), and **0 wins, 0 ties, 1 loss** vs. VeryFastTree on the 1 completed tree (single-row values withheld).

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
| Phylogeny engine | N ≤ 128 / ≤ 1,200 / ≤ 2,000 / > 2,000 | BIONJ + Gamma4 + NNI + SPR (≤ 128); BIONJ + BIC + spectral-inverse BME-SPR + Gamma4 + NNI (≤ 1,200); landmark BIONJ + 128-taxon BIC + spectral-inverse BME-SPR + Gamma4 (≤ 2,000) or CAT8 (R = 1, protein non-C20) / Gamma2 (DNA or C20) + FP32 internal CLVs (> 2,000). Initial GTR EM runs for N ≤ 1,200; post-search GTR EM runs for N ≤ 2,000. |

</details>

<details><summary>Audited fixed internal constants</summary>

| Module | Constants and ranges | Role |
|---|---|---|
| Scoring and calibration | `w_seq=1.0`, `w_3di=1.0`, `w_emb=2.0`, `w_pssm=1.0`, `rho_3di=1.0`; EBA shift -0.5, variance floor 1e-6; divergence scales (0.55, 1.90) protein / (0.30, 0.90) nucleotide; 16-bin grid 0.12–3.12; log-evidence clamp [-16, 16]; Karlin-Altschul bracket [0.15, 4.50], diagonal exclusion 0.08; posterior prune 1e-3 (floor 5e-4); edge weight 0.25 + 0.75·mean_max_p; direct 3Di one-hot 0.99; EM channel cache cap 256 MB; long-pair envelope spaced seeds w=8/span=10 DNA / w=4/span=5 AA, HSIZE=65,536, MAX_OCC=8, 32-diagonal bins, min 4 votes, Poisson Bonferroni α=1e-4/n_bins, colinear tile-chaining DP (tile_w=max(256, L1/256), cap 512) | Multi-channel log-odds, Karlin-Altschul scaling, and caching |
| Bi-affine gap EM | Initial (d1, e1, d2, e2) = (0.030, 0.68, 0.006, 0.94) protein / (0.012, 0.86, 0.002, 0.96) nucleotide; priors `PRIOR_M=50`, `PRIOR_G=10`; bounds d1 in [1e-4, 0.20], e1 in [0.10, 0.94], d2 in [1e-5, 0.08], e2 in [0.70, 0.99] with e2 ≥ e1 + 0.04; stop < 1e-3 (max 3 passes) | Regularized empirical-Bayes gap adaptation |
| Consistency, hub frame and `--add` | Self-consistency weight 2.0; 2 rounds (1 for N > 512); max 64 hubs (≤ 8 hub columns/profile column, 1e-3·max prune); 0.5/0.5 hub-vs-direct blend; hub-band `sigma_phi=8.0`; Huber 1.345 / Welsch 2.9846 damping 0.7 (lazy); coverage blend `cov / (cov + 0.01)`; MEA gap penalty -1e-4; `--add` penalties (-2.5, -0.35) protein / (-2.0, -0.30) nucleotide at t = 1.0 / 0.5 | Sparse consistency, megascale merges, and incremental alignment |
| Homology and ORF tests | Nominal α = 0.01; null weights `(1, 1, 0, 1)` protein / `(1, 0, 0, 0)` nucleotide; protein pLM trim `min(10, max(0, (L - 15) / 4))`; 2D non-constant Legendre degree 3; B = 5 forward blocks (119 non-identity permutations, early stop `n_ge ≥ 1` after min_k = 16 full / 4 long for N_unique < 8; up to 32 SHA-256-ordered disjoint pairs vs 4 fixed derangements for N_unique ≥ 8); exact zero-entropy homopolymer check; ORF test L ≥ 60 nt, ≥ 20 codons, ≥ 90% stop-free (0/1,200 false triggers verified in v1.1.0) | Orientation-preserving null calibration and automatic coding detection |
| Encoder and phylogeny | Window 1,022 aa, stride 768 aa; Gamma α in [0.15, 8.0] (7 steps; backbone [0.2, 6.0], 4 steps); CAT8 (8 Yang-mean rates, N > 2,000 protein non-C20); spectral α clamp [0.1, 100]; 1,024-point spectral table t in [1e-4, 15.0]; indel μ in [0.005, 0.8] (gap fraction [0.005, 0.50]); column weight floor 0.1 (HAC includes ≥ 0.1); GTR EM 4 initial + 3 post-search passes, prior `0.01·pi_i·pi_j`, exchangeability clamp [1e-3, 100]; BME-SPR 256/128 Gini-stratified columns, radius 10, prune 0.05; SPR screen -15.0; HAC AR(1) cap 0.92, lag 64, floor 0.05; `min_support_collapse=0.50` | Windowed encoding, rate heterogeneity, model fitting, and branch support |

</details>

## Citation

```bibtex
@software{tarashansky2026cladon,
  author  = {Tarashansky, Alexander},
  title   = {CLADON: Structure-Aware Multiple Sequence Alignment and Phylogenetic Tree Inference},
  year    = {2026},
  version = {1.2.4},
  url     = {https://github.com/openevidence/cladon},
  license = {MIT}
}
```

See also [CITATION.cff](CITATION.cff).

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence. See [LICENSE](LICENSE).
