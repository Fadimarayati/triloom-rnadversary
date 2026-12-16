"""Abstract adapter protocol for scoring RNA sequences and pairwise coupling maps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
import numpy as np

from ..eulerian_shuffle import ALPHABET, normalize_rna

if TYPE_CHECKING:
    from ..quartets import CounterfactualQuartet


class RNAModelAdapter(ABC):
    """Base interface for evaluating RNA Foundation Models and sequence predictors."""

    name: str = "RNAModelAdapter"

    @abstractmethod
    def score_sequence(self, seq: str, quartet: CounterfactualQuartet | None = None) -> float:
        """Return a scalar functional fitness / log-likelihood score (higher = more WT-like)."""

    def score_sequences(
        self,
        sequences: list[str],
        quartet: CounterfactualQuartet | None = None,
    ) -> list[float]:
        return [float(self.score_sequence(s, quartet=quartet)) for s in sequences]

    def predict_coupling_matrix(self, seq: str) -> np.ndarray:
        """Return an (N, N) pairwise interaction matrix.

        Subclasses wrapping transformer encoders may override this with multi-head
        self-attention maps; by default, computes the exact second-order in-silico
        mutational epistasis coupling matrix:
            C[i, j] = |f(S) - f(S_i) - f(S_j) + f(S_{i,j})|
        """
        s = normalize_rna(seq)
        n = len(s)
        f0 = self.score_sequence(s)

        # Pick deterministic transversion base at each position: A<->U, G<->C
        flip = {"A": "U", "U": "A", "G": "C", "C": "G"}
        singles = np.zeros(n, dtype=np.float64)
        s_list = list(s)
        for i in range(n):
            orig = s_list[i]
            s_list[i] = flip[orig]
            singles[i] = self.score_sequence("".join(s_list))
            s_list[i] = orig

        coup = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            orig_i = s_list[i]
            s_list[i] = flip[orig_i]
            for j in range(i + 4, n):
                orig_j = s_list[j]
                s_list[j] = flip[orig_j]
                f_ij = self.score_sequence("".join(s_list))
                s_list[j] = orig_j
                ep = abs(f0 - singles[i] - singles[j] + f_ij)
                coup[i, j] = ep
                coup[j, i] = ep
            s_list[i] = orig_i
        return coup
