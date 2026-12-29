# Triloom RNAdversary

[![CI](https://github.com/Fadimarayati/triloom-rnadversary/actions/workflows/ci.yml/badge.svg)](https://github.com/Fadimarayati/triloom-rnadversary/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Dataset-triloom--rnadversary--quartets-yellow.svg)](https://huggingface.co/datasets/fadimarayati/triloom-rnadversary-quartets)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fadimarayati/triloom-rnadversary/blob/main/notebooks/rnadversary_quickstart.ipynb)

**Adversarial Counterfactual Quartets, Exact Wilson–Eulerian Dinucleotide Nulls, and Shortcut-Attribution Benchmarks for RNA Foundation Models**

*Developed by [Triloom Bio LLC](https://github.com/Fadimarayati)* · **Hugging Face Dataset:** [fadimarayati/triloom-rnadversary-quartets](https://huggingface.co/datasets/fadimarayati/triloom-rnadversary-quartets)

![Triloom RNAdversary Diagnostic Comparison](benchmarks/diagnostic_comparison.svg)

---

## Why `RNAdversary` Exists

RNA foundation models (`RiNALMo`, `RNA-FM`, `ERNIE-RNA`, `UTR-LM`) and deep sequence-to-function predictors frequently achieve impressive correlation on random or homology-leaked splits by exploiting **low-order nucleotide composition shortcuts** ($k \le 2$ GC% and dinucleotide stacking frequencies) rather than learning base-pairing thermodynamics or translational reading-frame epistasis.

**Triloom RNAdversary** (`rnadversary`) subjects RNA models to paired minimal-edit counterfactual audits designed to break monotonic edit-distance and $k$-mer heuristics:

1. **Non-Monotonic Compensatory Stem Rescue ($d=1 \to d=2$):**
   - $S_{\text{WT}}$: Native folded functional element (e.g., Human `FTL` 5' UTR IRE, *V. vulnificus* `add` Adenine Riboswitch `1Y26` 3-way junction, *B. subtilis* SAM-I Riboswitch).
   - $S_{\text{break}}$ ($d = 1$): Single-nucleotide transversion creating a non-wobble mismatch (`G-C` $\to$ `C-C` or `A-U` $\to$ `U-U`, preventing accidental `G-U` wobble rescue).
   - $S_{\text{rescue}}$ ($d = 2$): Orthogonal second-site Watson–Crick restoration (`C-G` or `U-A`). Because $d(S_{\text{rescue}}, S_{\text{WT}}) = 2 > 1$, sequence-similarity and additive models predict further degradation, whereas biophysically grounded models recover wild-type stability.
2. **5' UTR Reading-Frame & `uAUG` Stop-Codon Epistasis ($d=1 \to d=2$):**
   - $S_{\text{break}}$ ($d = 1$): Point mutation converting an out-of-frame upstream near-cognate codon into a strong-Kozak `uAUG`, creating an overlapping upstream ORF (`oORF`) that diverts scanning 43S ribosomal subunits past the main start codon.
   - $S_{\text{rescue}}$ ($d = 2$): Second-site downstream point mutation introducing an in-frame stop codon (`UGA`/`UAA`/`UAG`) 2 codons downstream, terminating the short uORF upstream of the main `AUG` and restoring re-initiation flux.
3. **Exact Dinucleotide-Preserving Nulls via Wilson's Loop-Erased Random Walk & the BEST Theorem ($S_{\text{null}}$):**
   - Draws strictly uniform random Eulerian trails on the 4-vertex directed nucleotide multigraph $G(S_{\text{WT}})$ by sampling a uniform arborescence rooted at $s_{N-1}$ via **Wilson's algorithm** and placing arborescence edges last on each vertex's exit stack (Altschul & Erickson, 1985; Kandel et al., 1996).
   - Every shuffled control preserves **all 16 dinucleotide counts (`AA` through `UU`)**, mononucleotide composition, length, and terminal bases identically ($\|\phi(S_{\text{WT}}) - \phi(S_{\text{null}})\|_2 = 0$), validated by $\chi^2$ goodness-of-fit against exact enumerated equivalence classes.

---

## Live Empirical Leaderboard (Reference Ladder + 4 Published Open-Weights RNA Foundation Models)

Running `rnadversary run --out-dir benchmarks --device mps --hf-model multimolecule/rnafm --hf-model multimolecule/rinalmo-micro --hf-model multimolecule/utrlm-mrl --hf-model multimolecule/splicebert` evaluates all 20 biological quartets (80 sequences) with 2,000-resample bootstrap 95% confidence intervals, **Dunn et al. Average Product Correction (`APC`)** contact precision (`P@L`), **Leave-One-Quartet-Out Ridge Shortcut Reliance Index (`SRI`)**, and **Eulerian Sensitivity Ratio (`ESR`)**:

| Model | Epistatic Rescue Rate (95% CI) | Stem Rescue ($d=2$) | `uAUG`/uORF Rescue | APC Contact `P@L` | Shortcut Reliance (`SRI` ↓) | Eulerian Sensitivity (`ESR` ↑) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CompositionShortcut ($k \le 2$ Ridge)** *(Ref)* | 10.0% (0.0%–25.0%) | 13.3% | 0.0% | 2.1% | **1.000** | **0.000** |
| **FirstOrderPWM (Additive Site-Independent)** *(Ref)* | 0.0% (0.0%–0.0%) | 0.0% | 0.0% | 1.5% | 0.586 | 2.211 |
| **ThermodynamicEnsemble (McCaskill + 43S Scan)** *(Ref)* | **95.0% (85.0%–100.0%)** | **100.0%** | **80.0%** | **93.5%** | **0.476** | **2.877** |
| **RNA-FM (99.5M)** (`multimolecule/rnafm`) | **30.0% (10.0%–50.0%)** | **40.0%** | 0.0% | 0.0% | 0.492 | 1.672 |
| **RiNALMo-Micro (33M)** (`multimolecule/rinalmo-micro`) | **25.0% (5.0%–45.0%)** | **33.3%** | 0.0% | **17.5%** | 0.518 | **2.688** |
| **UTR-LM (MRL)** (`multimolecule/utrlm-mrl`) | 0.0% (0.0%–0.0%) | 0.0% | 0.0% | 0.0% | 0.642 | 1.773 |
| **SpliceBERT (19.4M)** (`multimolecule/splicebert`) | 0.0% (0.0%–0.0%) | 0.0% | 0.0% | 0.0% | 0.666 | 1.013 |

### Key Empirical Findings on Published RNA Foundation Models
- **Zero-Shot Reading-Frame Blindness (`0.0%` `uAUG`/uORF Rescue Across All 4 Models):** Under masked pseudo-log-likelihood, even **`UTR-LM`** (trained directly on 5' UTRs) misses 100% of out-of-frame `uAUG` $\to$ in-frame stop-codon reading-frame rescue quartets.
- **Partial Compensatory Stem Emergence in ncRNA Models:** **`RNA-FM` (99.5M)** recovers **40.0%** and **`RiNALMo-Micro` (33M)** recovers **33.3%** of $d=2$ compensatory Watson–Crick stem inversions (`SRI = 0.492–0.518`), clearly separating from additive baselines while remaining 60+ percentage points behind physical McCaskill thermodynamics (`100.0%`).
- **Unsupervised Attention Contact Emergence:** **`RiNALMo-Micro`** is the only audited foundation model whose raw last-2-layer self-attention achieves non-trivial unsupervised **`APC Contact P@L = 17.5%`** alongside the highest neural Eulerian Sensitivity (**`ESR = 2.688`**).
- **Elevated Composition Shortcuts in Splicing/UTR Pre-Training:** **`UTR-LM`** (`SRI = 0.642`) and **`SpliceBERT`** (`SRI = 0.666`) fail all compensatory stem and reading-frame rescues (`0.0%`) while exhibiting significantly stronger $k \le 2$ dinucleotide shortcut reliance.

---

## Installation & Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

### Run the Full Benchmark Suite (Offline Reference Ladder + Optional HuggingFace RNA-FMs)

```bash
# Run offline calibration suite and generate JSON, Markdown leaderboard, and SVG plots
rnadversary run --out-dir benchmarks

# Audit an open-weights HuggingFace MaskedLM RNA Foundation Model (requires `pip install -e ".[hf]"`)
rnadversary run --hf-model multimolecule/rinalmo --device cuda --out-dir benchmarks_rinalmo

# Generate exact uniform 16-dinucleotide-matched Wilson-Eulerian null controls
rnadversary shuffle AGGACUCUUCUGGUCCCCACAGACUCAGAGAGAACCCACC -n 5
```

### Python SDK Usage

```python
from triloom_rnadversary import (
    ThermodynamicEnsembleModel,
    build_curated_benchmark_suite,
    eulerian_dinucleotide_shuffle,
    evaluate_model_on_suite,
)

suite = build_curated_benchmark_suite(seed=2026)
scorecard = evaluate_model_on_suite(ThermodynamicEnsembleModel(), suite)
print(f"Rescue Rate: {scorecard.sign_consistent_rescue_rate:.1%}, SRI: {scorecard.shortcut_reliance_index:.3f}")

# Draw an exact uniform dinucleotide-preserving null control
wt = "GUUCUCGCUUCCAGUGUGAAGCGGAAC"
null_ctrl = eulerian_dinucleotide_shuffle(wt, rng=42)
```

---

## Repository Structure

```text
src/triloom_rnadversary/
  eulerian_shuffle.py        Wilson loop-erased random walk + BEST theorem Eulerian shuffler
  quartets.py                Compensatory stem & uAUG/uORF reading-frame quartet generators
  metrics.py                 Epistatic rescue, bootstrap CIs, APC contact P@L, LOQO ridge SRI
  plotting.py                Two-panel SVG leaderboard & Mechanistic Trust Quadrant renderer
  cli.py                     `rnadversary` command-line interface
  adapters/
    base.py                  Abstract RNAModelAdapter + 2nd-order mutational coupling fallback
    reference_models.py      CompositionShortcut, FirstOrderPWM, and ThermodynamicEnsemble
    huggingface_adapter.py   Masked-PLL & multi-head attention adapter for HF RNA FMs
docs/methodology.md          Mathematical derivations (BEST theorem, APC, LOQO ridge SRI)
notebooks/                   Executed Google Colab quickstart (`rnadversary_quickstart.ipynb`)
benchmarks/                  Reproducible JSON report, 20-quartet dataset, leaderboard & SVG
tests/test_rnadversary.py    Chi-squared uniformity proof, notebook validation & separation tests
```

## License

MIT License — Copyright (c) 2026 Triloom Bio LLC / Bahjat Fadi Marayati, Ph.D.
