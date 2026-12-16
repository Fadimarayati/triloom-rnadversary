# Mathematical Methodology — Triloom RNAdversary

## 1. Exact Dinucleotide-Preserving Nulls via Wilson's Algorithm & BEST Theorem

Naive mononucleotide shuffling alters nearest-neighbor stacking frequencies (`CG`, `GC`, `UA`, `UU`),
allowing sequence predictors to distinguish native RNAs from controls purely via 2-mer composition.
Following Altschul & Erickson (1985) and Kandel et al. (1996), an RNA sequence $s = s_0 \dots s_{N-1}$
defines a 4-vertex directed multigraph $G(s)$ with edge multiplicities $C_{u,v} = \sum_{t=0}^{N-2} \mathbb{I}[s_t = u, s_{t+1} = v]$.

Every sequence $s'$ sharing the exact 16 dinucleotide counts and endpoints $(s_0, s_{N-1})$ corresponds
bijectively (up to edge-label multiplicity) to an Eulerian trail from $s_0$ to $s_{N-1}$. By the
**BEST (de Bruijn–van Aardenne-Ehrenfest–Smith–Tutte) Theorem**, sampling uniformly across all
Eulerian trails reduces to:
1. Sampling a **uniform directed arborescence $\mathcal{T}$ rooted at $s_{N-1}$** via **Wilson's Loop-Erased Random Walk** weighted by $C_{u,v}$,
2. Placing the unique tree edge $(u \to \mathcal{T}(u))$ at the **bottom** of vertex $u$'s outgoing edge stack while uniformly permuting the remaining $\text{outdeg}(u) - 1$ edges on top.

Consequently, every composition vector $\phi(s') \in \mathbb{R}^{21}$ (`4` mono + `16` di + length) satisfies
$\|\phi(s') - \phi(s)\|_2 = 0$ identically, guaranteeing that any $k \le 2$ composition shortcut model
exhibits **Eulerian Sensitivity Ratio $\text{ESR} = 0$**.

## 2. Non-Monotonic Hamming Epistasis Quartets ($d=1$ Break vs. $d=2$ Rescue)

Sequence-homology and additive motif models implicitly assume monotonic degradation with edit distance
$d(s, s_{\text{WT}})$. `RNAdversary` constructs paired counterfactual perturbations that invert this
monotonicity:
- **Compensatory Stem Rescue:** Converts Watson–Crick pair $(i, j)$ (e.g., `G-C`) to a non-wobble mismatch
  (`C-C` at $d=1$, avoiding accidental `G-U` wobble stabilization), then introduces the second-site
  partner transversion (`C-G` at $d=2$).
- **Translational `uAUG` / Reading-Frame Epistasis:** Creates an out-of-frame upstream `AUG` in strong
  Kozak context ($d=1$, diverting scanning 43S subunits into an overlapping oORF), then introduces a
  second-site mutation 2 codons downstream ($d=2$) creating an in-frame stop (`UGA`/`UAA`/`UAG`) that
  terminates the uORF upstream of the main `AUG` and restores re-initiation flux.

## 3. Average Product Correction (APC) & Shortcut Reliance Index (SRI)

- **APC Contact Precision (`P@L`):** Applies symmetric background subtraction
  $C^{\text{APC}}_{i,j} = C_{i,j} - (\bar{C}_{i\cdot}\bar{C}_{\cdot j})/\bar{C}_{\cdot\cdot}$ (Dunn et al., 2008)
  to multi-head self-attention or *in silico* double-mutant epistasis coupling matrices before scoring
  long-range ($|i - j| \ge 4$) secondary-structure contacts.
- **Shortcut Reliance Index (`SRI`):** Fits Leave-One-Quartet-Out cross-validated $L_2$ ridge regression
  from exact 21-D composition features $\phi(s)$ to the model's own predictions $\hat{y}(s)$, isolating
  the fraction of model variance attributable solely to $k \le 2$ nucleotide composition.
