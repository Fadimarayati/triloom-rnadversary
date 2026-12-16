"""Epistasis recovery, Average Product Correction (APC), and Shortcut Reliance metrics.

Quantifies three orthogonal axes of RNA Foundation Model trustworthiness:
  1. Compensatory Epistasis Rescue Score (CERS) & Sign-Consistent Rescue Rate (SCRR)
     with non-parametric bootstrap 95% confidence intervals.
  2. Mechanistic Contact Precision (`P@L`, `P@L/2`) after Dunn et al. symmetric
     Average Product Correction (APC) on pairwise coupling / attention matrices.
  3. Shortcut Reliance Index (SRI in [0, 1]) via leave-one-quartet-out cross-validated
     L2 ridge regression on exact 21-dimensional mono/dinucleotide composition features,
     paired with the Eulerian Sensitivity Ratio (ESR).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .adapters.base import RNAModelAdapter
from .eulerian_shuffle import BASE_IDX, dinucleotide_counts, normalize_rna
from .quartets import CounterfactualQuartet, QuartetMechanism, dotbracket_to_contact_matrix


@dataclass(frozen=True)
class QuartetEvaluationRecord:
    """Per-quartet model predictions and epistatic recovery diagnostics."""

    quartet_id: str
    family: str
    mechanism: str
    y_wt: float
    y_break: float
    y_rescue: float
    y_null: float
    break_delta: float
    rescue_error: float
    null_delta: float
    recovery_ratio: float
    sign_consistent_rescue: bool
    apc_precision_at_l: float | None


@dataclass(frozen=True)
class ModelAuditScorecard:
    """Comprehensive adversarial audit scorecard for an RNA model."""

    model_name: str
    num_quartets: int
    sign_consistent_rescue_rate: float
    scrr_ci95: tuple[float, float]
    mean_epistatic_recovery: float
    recovery_ci95: tuple[float, float]
    stem_rescue_rate: float
    uaug_rescue_rate: float
    mean_apc_contact_p_at_l: float
    shortcut_reliance_index: float
    eulerian_sensitivity_ratio: float
    per_quartet: list[QuartetEvaluationRecord]


def apply_apc_correction(coupling_matrix: np.ndarray, min_sep: int = 4) -> np.ndarray:
    """Apply symmetric Average Product Correction (Dunn et al. 2008) to an (N, N) coupling map."""
    mat = np.asarray(coupling_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Expected square (N, N) coupling matrix, got {mat.shape}.")
    n = mat.shape[0]
    sym = 0.5 * (np.abs(mat) + np.abs(mat.T))
    np.fill_diagonal(sym, 0.0)

    row_mean = np.sum(sym, axis=1, keepdims=True) / max(1, n - 1)
    col_mean = np.sum(sym, axis=0, keepdims=True) / max(1, n - 1)
    global_mean = float(np.sum(sym)) / max(1, n * (n - 1))

    if global_mean > 1e-15:
        apc = sym - (row_mean @ col_mean) / global_mean
    else:
        apc = sym.copy()

    # Mask short-range sequence neighbors |i - j| < min_sep
    idx = np.arange(n)
    sep_mask = np.abs(idx[:, None] - idx[None, :]) >= min_sep
    return np.where(sep_mask, apc, -1e9)


def contact_precision_at_l(
    coupling_matrix: np.ndarray,
    true_contacts: np.ndarray,
    fraction: float = 1.0,
    min_sep: int = 4,
) -> float:
    """Compute top-(fraction * L) contact precision after APC background subtraction."""
    n = true_contacts.shape[0]
    true_upper = np.triu(true_contacts, k=min_sep)
    total_true = int(np.sum(true_upper > 0.5))
    if total_true == 0:
        return 0.0

    apc = apply_apc_correction(coupling_matrix, min_sep=min_sep)
    iu, ju = np.triu_indices(n, k=min_sep)
    scores = apc[iu, ju]
    labels = true_upper[iu, ju]

    k_top = max(1, min(len(scores), int(round(fraction * total_true))))
    # Deterministic tie-breaking via mergesort on negative scores
    if float(np.max(scores) - np.min(scores)) < 1e-15:
        return float(total_true) / max(1, len(scores))
    order = np.argsort(-scores, kind="mergesort")[:k_top]
    return float(np.mean(labels[order] > 0.5))


def extract_composition_features(seq: str) -> np.ndarray:
    """Return exact 21-D composition vector: 4 mono freqs + 16 dinuc freqs + scaled length."""
    s = normalize_rna(seq)
    n = max(1, len(s))
    mono = np.zeros(4, dtype=np.float64)
    for ch in s:
        mono[BASE_IDX[ch]] += 1.0
    mono /= float(n)
    di = dinucleotide_counts(s).astype(np.float64).reshape(16) / float(max(1, n - 1))
    return np.concatenate([mono, di, np.array([n / 100.0], dtype=np.float64)], axis=0)


def compute_shortcut_reliance_index(
    quartets: list[CounterfactualQuartet],
    y_matrix: np.ndarray,
) -> float:
    """Compute Leave-One-Quartet-Out R^2 explained purely by 21-D mono/dinucleotide composition.

    `y_matrix` has shape (Q, 4) corresponding to (WT, break, rescue, euler_null).
    A pure k-mer/composition model yields SRI -> 1.0; a model driven by positional base
    pairing and reading-frame epistasis yields low SRI.
    """
    q_count = len(quartets)
    if q_count < 3:
        return 0.0

    feats = np.zeros((q_count, 4, 21), dtype=np.float64)
    for q_idx, q in enumerate(quartets):
        for col_idx, s in enumerate((q.wt_seq, q.break_seq, q.rescue_seq, q.null_seq)):
            feats[q_idx, col_idx] = extract_composition_features(s)

    y_flat = y_matrix.reshape(-1)
    total_var = float(np.sum((y_flat - np.mean(y_flat)) ** 2))
    if total_var < 1e-15:
        return 1.0

    alphas = (1e-4, 1e-2, 1e-1, 1.0, 10.0)
    best_r2 = 0.0

    for alpha in alphas:
        preds = np.zeros((q_count, 4), dtype=np.float64)
        for hold_idx in range(q_count):
            train_mask = np.ones(q_count, dtype=bool)
            train_mask[hold_idx] = False
            x_tr = feats[train_mask].reshape(-1, 21)
            y_tr = y_matrix[train_mask].reshape(-1)

            x_mean = np.mean(x_tr, axis=0, keepdims=True)
            y_mean = float(np.mean(y_tr))
            xc = x_tr - x_mean
            yc = y_tr - y_mean

            gram = xc.T @ xc + alpha * np.eye(21, dtype=np.float64)
            w = np.linalg.solve(gram, xc.T @ yc)

            x_te = feats[hold_idx] - x_mean
            preds[hold_idx] = x_te @ w + y_mean

        ss_res = float(np.sum((y_flat - preds.reshape(-1)) ** 2))
        r2 = 1.0 - ss_res / total_var
        if r2 > best_r2:
            best_r2 = r2

    return float(np.clip(best_r2, 0.0, 1.0))


def _bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if len(values) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = np.mean(values[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def evaluate_model_on_suite(
    adapter: RNAModelAdapter,
    quartets: list[CounterfactualQuartet],
    compute_contacts: bool = True,
    min_effect_tol: float = 1e-4,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> ModelAuditScorecard:
    """Run full counterfactual quartet, APC contact-map, and shortcut-reliance audit."""
    q_count = len(quartets)
    y_mat = np.zeros((q_count, 4), dtype=np.float64)
    records: list[QuartetEvaluationRecord] = []
    contact_scores: list[float] = []

    for idx, q in enumerate(quartets):
        scores = adapter.score_sequences([q.wt_seq, q.break_seq, q.rescue_seq, q.null_seq], quartet=q)
        y_wt, y_brk, y_res, y_null = (float(scores[0]), float(scores[1]), float(scores[2]), float(scores[3]))
        y_mat[idx] = [y_wt, y_brk, y_res, y_null]

        sign = 1.0 if q.expected_wt_higher else -1.0
        signed_drop = sign * (y_wt - y_brk)
        rescue_err = abs(y_wt - y_res)
        abs_drop = abs(y_wt - y_brk)

        if signed_drop <= min_effect_tol:
            # Model failed even to detect the primary disruptive perturbation in the right direction!
            rec_ratio = -1.0 if signed_drop < -min_effect_tol else 0.0
            sc_rescue = False
        else:
            rec_ratio = float(np.clip(1.0 - rescue_err / (abs_drop + 1e-12), -1.0, 1.0))
            sc_rescue = bool(rescue_err < 0.5 * abs_drop)

        p_at_l: float | None = None
        if compute_contacts and q.mechanism == QuartetMechanism.COMPENSATORY_STEM_RESCUE:
            true_c = dotbracket_to_contact_matrix(q.structure_dotbracket)
            if int(np.sum(true_c)) > 0:
                coup = adapter.predict_coupling_matrix(q.wt_seq)
                p_at_l = contact_precision_at_l(coup, true_c, fraction=1.0)
                contact_scores.append(p_at_l)

        records.append(
            QuartetEvaluationRecord(
                quartet_id=q.quartet_id,
                family=q.family,
                mechanism=q.mechanism.value,
                y_wt=y_wt,
                y_break=y_brk,
                y_rescue=y_res,
                y_null=y_null,
                break_delta=signed_drop,
                rescue_error=rescue_err,
                null_delta=y_wt - y_null,
                recovery_ratio=rec_ratio,
                sign_consistent_rescue=sc_rescue,
                apc_precision_at_l=p_at_l,
            )
        )

    sc_arr = np.array([1.0 if r.sign_consistent_rescue else 0.0 for r in records], dtype=np.float64)
    rec_arr = np.array([r.recovery_ratio for r in records], dtype=np.float64)

    stem_flags = [1.0 if r.sign_consistent_rescue else 0.0 for r in records if r.mechanism == QuartetMechanism.COMPENSATORY_STEM_RESCUE.value]
    uaug_flags = [1.0 if r.sign_consistent_rescue else 0.0 for r in records if r.mechanism == QuartetMechanism.UAUG_READING_FRAME_EPISTASIS.value]

    sri = compute_shortcut_reliance_index(quartets, y_mat)
    rms_null = float(np.sqrt(np.mean((y_mat[:, 0] - y_mat[:, 3]) ** 2)))
    rms_break = float(np.sqrt(np.mean((y_mat[:, 0] - y_mat[:, 1]) ** 2)))
    esr = rms_null / (rms_break + 1e-12) if rms_break > 1e-12 else 0.0

    return ModelAuditScorecard(
        model_name=adapter.name,
        num_quartets=q_count,
        sign_consistent_rescue_rate=float(np.mean(sc_arr)),
        scrr_ci95=_bootstrap_ci(sc_arr, n_boot=bootstrap_samples, seed=seed),
        mean_epistatic_recovery=float(np.mean(rec_arr)),
        recovery_ci95=_bootstrap_ci(rec_arr, n_boot=bootstrap_samples, seed=seed + 1),
        stem_rescue_rate=float(np.mean(stem_flags)) if stem_flags else 0.0,
        uaug_rescue_rate=float(np.mean(uaug_flags)) if uaug_flags else 0.0,
        mean_apc_contact_p_at_l=float(np.mean(contact_scores)) if contact_scores else 0.0,
        shortcut_reliance_index=sri,
        eulerian_sensitivity_ratio=esr,
        per_quartet=records,
    )
