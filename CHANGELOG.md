# Changelog

All notable changes to **Triloom RNAdversary** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.2] - 2026-12-29

### Added
- Added live-executed Google Colab quickstart notebook at `notebooks/rnadversary_quickstart.ipynb` covering exact Wilson–Eulerian 16-dinucleotide null generation, 20-quartet invariant verification, 3-model diagnostic calibration ladder execution, and Hugging Face Dataset / RNA-FM auditing snippets.
- Added `Open in Colab` badge to `README.md` and synchronized the Hugging Face Dataset Card (`fadimarayati/triloom-rnadversary-quartets`) and curated Triloom Bio HF Collection.
- Added automated notebook schema & executed-output validation tests in `tests/test_rnadversary.py`.

## [0.2.1] - 2026-12-16

### Added
- Live empirical evaluations across 4 published open-weights RNA foundation models on Apple Silicon MPS: `RNA-FM (99.5M)`, `RiNALMo-Micro (33M)`, `UTR-LM (MRL)`, and `SpliceBERT (19.4M)`.
- MultiMolecule architecture support (`RnaTokenizer`, `attn_implementation="eager"` attention extraction, and explicit `attention_mask` handling) in `HuggingFaceRNAAdapter`.
- Multi-row wrapped SVG legend and scatter label de-overlapping in `plotting.py` for 7+ model comparisons.
- Official Hugging Face multi-config Parquet dataset release ([`fadimarayati/triloom-rnadversary-quartets`](https://huggingface.co/datasets/fadimarayati/triloom-rnadversary-quartets)).
- `CITATION.cff`, `CHANGELOG.md`, and live CI/HF Hub README badges.

## [0.2.0] - 2026-12-16

### Added
- Initial public release of **Triloom RNAdversary** (`rnadversary` CLI and Python SDK).
- Exact uniform 16-dinucleotide-preserving null generator via Wilson's loop-erased random walk & the BEST theorem (`eulerian_shuffle.py`), verified by $\chi^2$ goodness-of-fit tests.
- 20 curated biological counterfactual quartets (80 sequences) covering compensatory stem rescues (`FTL` IRE, `1Y26` Adenine Riboswitch, `SAM-I` Riboswitch) and 5' UTR `uAUG`/uORF reading-frame epistasis (`quartets.py`).
- Orthogonal diagnostic scorecard (`metrics.py`): 2,000-resample bootstrap CIs on Epistatic Rescue, Dunn et al. APC Contact `P@L`, Leave-One-Quartet-Out Ridge Shortcut Reliance Index (`SRI`), and Eulerian Sensitivity Ratio (`ESR`).
- Offline 3-model calibration ladder (`CompositionShortcut`, `FirstOrderPWM`, `ThermodynamicEnsemble`), SVG renderer, and GitHub Actions CI.
