"""Lazy-loaded HuggingFace / PyTorch adapter for open-weights RNA Foundation Models.

Supports masked language models — including `multimolecule/rnafm`, `multimolecule/rinalmo-micro`,
`multimolecule/utrlm-mrl`, `multimolecule/splicebert`, and standard `transformers` `AutoModelForMaskedLM`
checkpoints — via exact per-token masked pseudo-log-likelihood (PLL) scoring and symmetrized
multi-head self-attention contact extraction (with automatic fallback to 2nd-order mutational coupling).
"""

from __future__ import annotations

from typing import Any
import numpy as np

from .base import RNAModelAdapter
from ..eulerian_shuffle import normalize_rna
from ..quartets import CounterfactualQuartet


_PRETTY_NAMES = {
    "multimolecule/rnafm": "RNA-FM (99.5M)",
    "multimolecule/rinalmo-micro": "RiNALMo-Micro (33M)",
    "multimolecule/rinalmo-mega": "RiNALMo-Mega (150M)",
    "multimolecule/rinalmo-giga": "RiNALMo-Giga (650M)",
    "multimolecule/utrlm-mrl": "UTR-LM (MRL)",
    "multimolecule/utrlm-te_el": "UTR-LM (TE/EL)",
    "multimolecule/splicebert": "SpliceBERT (19.4M)",
}


class HuggingFaceRNAAdapter(RNAModelAdapter):
    """Evaluate any HuggingFace / MultiMolecule MaskedLM RNA foundation model on RNAdversary quartets."""

    def __init__(self, model_id: str, device: str = "cpu") -> None:
        try:
            import torch
            from transformers import AutoModelForMaskedLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFace adapter requires PyTorch and Transformers: "
                "`pip install 'triloom-rnadversary[hf]'`."
            ) from exc

        # Register MultiMolecule architectures (RNA-FM, RiNALMo, UTR-LM, SpliceBERT) if installed
        mm_mod = None
        if model_id.startswith("multimolecule/"):
            try:
                import multimolecule as mm_mod  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    f"Loading `{model_id}` requires `pip install multimolecule`."
                ) from exc

        self._torch = torch
        self.model_id = model_id
        self.name = _PRETTY_NAMES.get(model_id, f"HF:{model_id}")
        self.device = device

        if mm_mod is not None and hasattr(mm_mod, "RnaTokenizer"):
            self.tokenizer = mm_mod.RnaTokenizer.from_pretrained(model_id)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

        # Request eager attention when supported so `output_attentions=True` returns full matrices
        try:
            self.model = AutoModelForMaskedLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                attn_implementation="eager",
            ).to(device)
        except Exception:
            self.model = AutoModelForMaskedLM.from_pretrained(
                model_id,
                trust_remote_code=True,
            ).to(device)
        self.model.eval()

    def score_sequence(self, seq: str, quartet: CounterfactualQuartet | None = None) -> float:
        """Compute mean per-token masked pseudo-log-likelihood (PLL)."""
        torch = self._torch
        s = normalize_rna(seq)
        encoded = self.tokenizer(s, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        seq_len = input_ids.shape[1]
        mask_id = self.tokenizer.mask_token_id
        if mask_id is None:
            raise ValueError(f"Tokenizer for {self.model_id} does not define a mask_token_id.")

        # Batch all single-position masks across interior nucleotide tokens (1 .. seq_len - 2)
        positions = list(range(1, max(2, seq_len - 1)))
        batch = input_ids.repeat(len(positions), 1)
        target_tokens: list[int] = []
        for b_idx, pos in enumerate(positions):
            target_tokens.append(int(input_ids[0, pos].item()))
            batch[b_idx, pos] = mask_id

        attn_mask = torch.ones_like(batch)
        with torch.no_grad():
            logits = self.model(input_ids=batch, attention_mask=attn_mask).logits  # (B, L, V)
            log_probs = torch.log_softmax(logits, dim=-1)

        token_ll = [
            float(log_probs[b_idx, pos, tok].item())
            for b_idx, (pos, tok) in enumerate(zip(positions, target_tokens))
        ]
        return float(np.mean(token_ll))

    def predict_coupling_matrix(self, seq: str) -> np.ndarray:
        """Average symmetrized last-2-layer attention heads across nucleotide tokens."""
        torch = self._torch
        s = normalize_rna(seq)
        n = len(s)
        encoded = {k: v.to(self.device) for k, v in self.tokenizer(s, return_tensors="pt").items()}
        with torch.no_grad():
            out: Any = self.model(**encoded, output_attentions=True)

        attns = getattr(out, "attentions", None)
        if not attns or attns[-1] is None:
            return super().predict_coupling_matrix(seq)

        attn_layers = [a for a in attns[-2:] if a is not None]
        mean_attn = (
            torch.stack([a[0].float().mean(dim=0) for a in attn_layers], dim=0)
            .mean(dim=0)
            .cpu()
            .numpy()
        )
        if mean_attn.shape[0] == n + 2:
            mean_attn = mean_attn[1 : n + 1, 1 : n + 1]
        else:
            mean_attn = mean_attn[:n, :n]
        return 0.5 * (mean_attn + mean_attn.T)
