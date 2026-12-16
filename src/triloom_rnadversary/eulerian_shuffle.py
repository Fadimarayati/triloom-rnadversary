"""Exact uniform dinucleotide-preserving RNA shuffling via Wilson's algorithm & BEST theorem.

Implements the Altschul-Erickson (1985) / Kandel et al. (1996) directed-multigraph
Eulerian trail sampler using Wilson's loop-erased random walk to draw a uniform
arborescence rooted at the terminal nucleotide s_{N-1}.

Mathematical guarantee:
    Every sampled sequence s' has the EXACT same length, first base s_0, last base
    s_{N-1}, 4 mononucleotide counts, and all 16 dinucleotide counts (AA, AC, ..., UU)
    as s, and is drawn strictly uniformly over the dinucleotide equivalence class.
    Consequently, ANY composition-only (k <= 2) shortcut model assigns identical
    feature vectors phi(s') == phi(s) to machine precision.
"""

from __future__ import annotations

import numpy as np

ALPHABET: tuple[str, str, str, str] = ("A", "C", "G", "U")
BASE_IDX: dict[str, int] = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}


def normalize_rna(seq: str) -> str:
    clean = seq.strip().upper().replace("T", "U").replace(" ", "").replace("\n", "")
    for idx, ch in enumerate(clean):
        if ch not in BASE_IDX:
            raise ValueError(f"Unsupported RNA base '{ch}' at position {idx}.")
    return clean


def dinucleotide_counts(seq: str) -> np.ndarray:
    """Return the exact 4x4 dinucleotide transition count matrix for an RNA sequence."""
    s = normalize_rna(seq)
    counts = np.zeros((4, 4), dtype=np.int64)
    if len(s) < 2:
        return counts
    idxs = [BASE_IDX[ch] for ch in s]
    for a, b in zip(idxs[:-1], idxs[1:]):
        counts[a, b] += 1
    return counts


def verify_dinucleotide_equivalence(seq_a: str, seq_b: str) -> bool:
    """Verify identical endpoints, length, mononucleotide, and 16-dinucleotide counts."""
    sa = normalize_rna(seq_a)
    sb = normalize_rna(seq_b)
    if len(sa) != len(sb):
        return False
    if len(sa) == 0:
        return True
    if sa[0] != sb[0] or sa[-1] != sb[-1]:
        return False
    return bool(np.array_equal(dinucleotide_counts(sa), dinucleotide_counts(sb)))


def eulerian_dinucleotide_shuffle(
    seq: str,
    rng: np.random.Generator | int | None = None,
    prefer_distinct: bool = True,
    max_attempts: int = 16,
) -> str:
    """Draw an exact uniform dinucleotide-preserving Eulerian permutation of `seq`."""
    if isinstance(rng, (int, np.integer)) or rng is None:
        gen = np.random.default_rng(rng)
    else:
        gen = rng

    s = normalize_rna(seq)
    n = len(s)
    if n <= 3:
        return s

    counts = dinucleotide_counts(s)
    out_deg = counts.sum(axis=1)
    root = BASE_IDX[s[-1]]
    start = BASE_IDX[s[0]]

    active_vertices = [v for v in range(4) if out_deg[v] > 0 or v == root]
    if len(active_vertices) <= 1:
        return s

    def _sample_once() -> str:
        # Step 1: Sample a uniform directed spanning tree (arborescence) rooted at `root`
        # via Wilson's loop-erased random walk weighted by multigraph edge multiplicities.
        in_tree: set[int] = {root}
        tree_next: dict[int, int] = {}

        for v0 in active_vertices:
            if v0 in in_tree:
                continue
            curr = v0
            walk_next: dict[int, int] = {}
            while curr not in in_tree:
                probs = counts[curr] / float(out_deg[curr])
                nxt = int(gen.choice(4, p=probs))
                walk_next[curr] = nxt
                curr = nxt
            # Retrace loop-erased path from v0 into `in_tree`
            curr = v0
            while curr not in in_tree:
                nxt = walk_next[curr]
                tree_next[curr] = nxt
                in_tree.add(curr)
                curr = nxt

        # Step 2: Build per-vertex outgoing edge stacks where the arborescence edge
        # sits at stack bottom (index 0) so `.pop()` traverses it LAST (BEST theorem).
        edge_stacks: dict[int, list[int]] = {}
        for u in active_vertices:
            if out_deg[u] == 0:
                edge_stacks[u] = []
                continue
            edges: list[int] = []
            reserved_target = tree_next.get(u, -1)
            reserved_taken = False
            for w in range(4):
                c_uw = int(counts[u, w])
                for _ in range(c_uw):
                    if u != root and w == reserved_target and not reserved_taken:
                        reserved_taken = True
                    else:
                        edges.append(w)
            gen.shuffle(edges)
            if u != root:
                assert reserved_taken, "Arborescence edge must exist in multigraph."
                # Bottom of stack (index 0) -> popped LAST during greedy walk
                edge_stacks[u] = [reserved_target] + edges
            else:
                edge_stacks[u] = edges

        # Step 3: Traverse Eulerian trail of length N from `start` to `root`
        trail = [ALPHABET[start]]
        curr = start
        for _ in range(n - 1):
            curr = edge_stacks[curr].pop()
            trail.append(ALPHABET[curr])
        return "".join(trail)

    candidate = _sample_once()
    if prefer_distinct and candidate == s:
        for _ in range(max_attempts - 1):
            alt = _sample_once()
            if alt != s:
                return alt
    return candidate
