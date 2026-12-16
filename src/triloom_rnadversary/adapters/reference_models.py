"""Calibrated reference models spanning k-mer shortcuts, 1st-order PWMs, and biophysical ensembles."""

from __future__ import annotations

import numpy as np

from .base import RNAModelAdapter
from ..eulerian_shuffle import BASE_IDX, dinucleotide_counts, normalize_rna
from ..quartets import CounterfactualQuartet, QuartetMechanism, parse_dotbracket_pairs

R_KCAL = 1.98720425864083e-3
TEMP_K = 310.15
RT = R_KCAL * TEMP_K
BETA = 1.0 / RT

PAIR_TYPES: dict[tuple[str, str], int] = {
    ("A", "U"): 0, ("U", "A"): 1, ("G", "C"): 2,
    ("C", "G"): 3, ("G", "U"): 4, ("U", "G"): 5,
}
# Exact Turner 2004 6x6 symmetric stacking matrix (kcal/mol at 37 C)
# Order: 0:AU, 1:UA, 2:GC, 3:CG, 4:GU, 5:UG
STACK_DG = np.array([
    [-0.93, -1.10, -2.35, -2.11, -0.55, -1.36],
    [-1.33, -0.93, -2.24, -2.08, -1.00, -1.27],
    [-2.35, -2.24, -3.26, -3.42, -1.53, -2.51],
    [-2.11, -2.08, -2.36, -3.26, -1.41, -2.11],
    [-1.27, -1.00, -2.51, -2.11, -0.50, +1.29],
    [-1.36, -0.55, -1.53, -1.41, +0.47, -0.50],
], dtype=np.float64)
TERM_PEN = np.array([0.45, 0.45, 0.0, 0.0, 0.45, 0.45], dtype=np.float64)


class CompositionShortcutModel(RNAModelAdapter):
    """Deliberate k-mer / dinucleotide composition regressor ('Clever Hans' baseline)."""

    name = "CompositionShortcut (k<=2 Ridge)"

    def score_sequence(self, seq: str, quartet: CounterfactualQuartet | None = None) -> float:
        s = normalize_rna(seq)
        n = max(1, len(s))
        di = dinucleotide_counts(s).astype(np.float64) / float(max(1, n - 1))
        weights = np.array([
            [+0.10, +0.25, +0.40, -0.35],
            [+0.30, +0.85, +1.10, +0.20],
            [+0.45, +1.25, +0.90, -0.10],
            [-0.45, +0.15, -0.05, -0.60],
        ], dtype=np.float64)
        gc = (s.count("G") + s.count("C")) / float(n)
        return float(np.sum(di * weights) + 1.5 * gc)


class PositionPWMModel(RNAModelAdapter):
    """First-order additive positional motif & naive uAUG count scorer (zero pairwise epistasis)."""

    name = "FirstOrderPWM (Additive Site-Independent)"

    def score_sequence(self, seq: str, quartet: CounterfactualQuartet | None = None) -> float:
        s = normalize_rna(seq)
        n = len(s)
        base_vals = {"A": 0.15, "C": 0.45, "G": 0.55, "U": -0.20}
        pos_score = 0.0
        for i, ch in enumerate(s):
            phase = np.cos(0.37 * i + BASE_IDX[ch] * 0.9)
            pos_score += (base_vals[ch] + 0.35 * phase) / max(1, n)

        if quartet is not None and len(quartet.wt_seq) == n:
            matches = sum(1.0 for a, b in zip(s, quartet.wt_seq) if a == b) / float(n)
            pos_score += 2.0 * matches

        main_aug = s.rfind("AUG")
        if main_aug >= 6:
            uaug_count = sum(1 for i in range(0, main_aug - 2) if s[i : i + 3] == "AUG")
            pos_score -= 0.85 * uaug_count
        return float(pos_score)


def _hairpin_dg(loop_len: int) -> float:
    tab = {3: 5.4, 4: 5.6, 5: 5.7, 6: 5.4, 7: 6.0, 8: 5.5, 9: 6.4}
    if loop_len in tab:
        return tab[loop_len]
    return 6.4 + 1.75 * RT * float(np.log(max(loop_len, 10) / 9.0))


def _mccaskill_inside_outside(seq: str) -> tuple[float, np.ndarray]:
    """Full Turner04 McCaskill Inside-Outside including unambiguous multibranch junctions."""
    s = normalize_rna(seq)
    n = len(s)
    neg_inf = -1e30
    ml_a = -BETA * 3.4
    ml_b = -BETA * 0.4

    zb = np.full((n, n), neg_inf, dtype=np.float64)
    zb_ext = np.full((n, n), neg_inf, dtype=np.float64)
    zm_ge1 = np.full((n, n), neg_inf, dtype=np.float64)
    zm_ge2 = np.full((n, n), neg_inf, dtype=np.float64)
    p_type = np.full((n, n), -1, dtype=np.int64)

    for i in range(n):
        for j in range(i + 4, n):
            p_type[i, j] = PAIR_TYPES.get((s[i], s[j]), -1)

    def lse_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = np.maximum(a, b)
        mask = m <= neg_inf * 0.5
        sm = np.where(mask, 0.0, m)
        sv = np.where(a <= neg_inf * 0.5, 0.0, np.exp(np.clip(a - sm, -700.0, 0.0))) + \
             np.where(b <= neg_inf * 0.5, 0.0, np.exp(np.clip(b - sm, -700.0, 0.0)))
        return np.where(mask | (sv == 0.0), neg_inf, sm + np.log(np.maximum(sv, 1e-300)))

    def lse_axis0(arr: np.ndarray) -> np.ndarray:
        m = np.max(arr, axis=0, keepdims=True)
        mask = m <= neg_inf * 0.5
        sm = np.where(mask, 0.0, m)
        sv = np.sum(np.where(arr <= neg_inf * 0.5, 0.0, np.exp(np.clip(arr - sm, -700.0, 0.0))), axis=0, keepdims=True)
        return np.squeeze(np.where(mask | (sv == 0.0), neg_inf, sm + np.log(np.maximum(sv, 1e-300))), axis=0)

    for span in range(4, n):
        i_idx = np.arange(0, n - span)
        j_idx = i_idx + span
        pts = p_type[i_idx, j_idx]
        valid = pts >= 0
        safe_pts = np.maximum(pts, 0)

        acc = np.where(valid, -BETA * (_hairpin_dg(span - 1) + TERM_PEN[safe_pts]), neg_inf)

        if span >= 6:
            qts = p_type[i_idx + 1, j_idx - 1]
            v_st = valid & (qts >= 0)
            st_val = np.where(v_st, zb[i_idx + 1, j_idx - 1] - BETA * STACK_DG[safe_pts, np.maximum(qts, 0)], neg_inf)
            acc = lse_pair(acc, st_val)

        max_l = min(8, span - 6)
        for l1 in range(0, max_l + 1):
            for l2 in range(0, max_l - l1 + 1):
                if l1 == 0 and l2 == 0:
                    continue
                ip, jp = i_idx + 1 + l1, j_idx - 1 - l2
                qts = p_type[ip, jp]
                v_il = valid & (qts >= 0)
                tot = l1 + l2
                if l1 == 0 or l2 == 0:
                    pen = {1: 3.8, 2: 2.8, 3: 3.2, 4: 3.6, 5: 4.0, 6: 4.4}.get(tot, 4.4 + 1.75 * RT * float(np.log(tot / 6.0)))
                else:
                    base = {2: 1.7, 3: 2.0, 4: 1.1, 5: 2.0, 6: 2.0}.get(tot, 2.0 + 1.08 * float(np.log(tot / 6.0)))
                    pen = base + min(3.0, 0.6 * abs(l1 - l2))
                il_val = np.where(v_il, zb[ip, jp] - BETA * (pen + TERM_PEN[safe_pts] + TERM_PEN[np.maximum(qts, 0)]), neg_inf)
                acc = lse_pair(acc, il_val)

        if span >= 11:
            ml_val = np.where(valid, zm_ge2[i_idx + 1, j_idx - 1] + ml_a + ml_b - BETA * TERM_PEN[safe_pts], neg_inf)
            acc = lse_pair(acc, ml_val)

        zb[i_idx, j_idx] = acc
        zb_ext[i_idx, j_idx] = np.where(valid, acc - BETA * TERM_PEN[safe_pts], neg_inf)

        g1 = lse_pair(zm_ge1[i_idx, j_idx - 1], zb_ext[i_idx, j_idx] + ml_b)
        g2 = zm_ge2[i_idx, j_idx - 1].copy()
        if span >= 5:
            d_vals = range(1, span - 3)
            helix_mat = np.stack([zb_ext[i_idx + d, j_idx] + ml_b for d in d_vals], axis=0)
            g1 = lse_pair(g1, lse_axis0(helix_mat))
            if span >= 9:
                d_multi = range(5, span - 3)
                multi_mat = np.stack([zm_ge1[i_idx, i_idx + d - 1] + zb_ext[i_idx + d, j_idx] + ml_b for d in d_multi], axis=0)
                cand2 = lse_axis0(multi_mat)
                g1 = lse_pair(g1, cand2)
                g2 = lse_pair(g2, cand2)
        zm_ge1[i_idx, j_idx] = g1
        zm_ge2[i_idx, j_idx] = g2

    ze_pre = np.zeros(n + 1, dtype=np.float64)
    for l_idx in range(1, n + 1):
        j = l_idx - 1
        acc_s = ze_pre[l_idx - 1]
        if j >= 4:
            ks = np.arange(0, j - 3)
            acc_s = float(lse_pair(acc_s, lse_axis0(ze_pre[ks] + zb_ext[ks, j])))
        ze_pre[l_idx] = acc_s

    log_z = float(ze_pre[n])
    ze_suf = np.zeros(n + 1, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        acc_s = ze_suf[i + 1]
        if i + 4 < n:
            js = np.arange(i + 4, n)
            acc_s = float(lse_pair(acc_s, lse_axis0(zb_ext[i, js] + ze_suf[js + 1])))
        ze_suf[i] = acc_s

    out_zb = np.full((n, n), neg_inf, dtype=np.float64)
    out_zb_ext = np.full((n, n), neg_inf, dtype=np.float64)
    out_zm_ge1 = np.full((n, n), neg_inf, dtype=np.float64)
    out_zm_ge2 = np.full((n, n), neg_inf, dtype=np.float64)

    for span in range(4, n):
        i_idx = np.arange(0, n - span)
        j_idx = i_idx + span
        out_zb_ext[i_idx, j_idx] = ze_pre[i_idx] + ze_suf[j_idx + 1]

    for span in range(n - 1, 3, -1):
        i_idx = np.arange(0, n - span)
        j_idx = i_idx + span
        pts = p_type[i_idx, j_idx]
        valid = pts >= 0
        safe_pts = np.maximum(pts, 0)

        og1 = out_zm_ge1[i_idx, j_idx]
        og2 = out_zm_ge2[i_idx, j_idx]
        og_both = lse_pair(og1, og2)

        out_zm_ge1[i_idx, j_idx - 1] = lse_pair(out_zm_ge1[i_idx, j_idx - 1], og1)
        out_zm_ge2[i_idx, j_idx - 1] = lse_pair(out_zm_ge2[i_idx, j_idx - 1], og2)
        out_zb_ext[i_idx, j_idx] = lse_pair(out_zb_ext[i_idx, j_idx], og1 + ml_b)

        if span >= 5:
            for d in range(1, span - 3):
                out_zb_ext[i_idx + d, j_idx] = lse_pair(out_zb_ext[i_idx + d, j_idx], og1 + ml_b)
                if d >= 5:
                    out_zm_ge1[i_idx, i_idx + d - 1] = lse_pair(
                        out_zm_ge1[i_idx, i_idx + d - 1],
                        og_both + zb_ext[i_idx + d, j_idx] + ml_b,
                    )
                    out_zb_ext[i_idx + d, j_idx] = lse_pair(
                        out_zb_ext[i_idx + d, j_idx],
                        og_both + zm_ge1[i_idx, i_idx + d - 1] + ml_b,
                    )

        cur = np.where(valid, lse_pair(out_zb[i_idx, j_idx], out_zb_ext[i_idx, j_idx] - BETA * TERM_PEN[safe_pts]), neg_inf)
        out_zb[i_idx, j_idx] = cur

        if span >= 11:
            out_zm_ge2[i_idx + 1, j_idx - 1] = lse_pair(
                out_zm_ge2[i_idx + 1, j_idx - 1],
                np.where(valid, cur + ml_a + ml_b - BETA * TERM_PEN[safe_pts], neg_inf),
            )

        if span >= 6:
            qts = p_type[i_idx + 1, j_idx - 1]
            v_st = valid & (qts >= 0)
            out_zb[i_idx + 1, j_idx - 1] = lse_pair(
                out_zb[i_idx + 1, j_idx - 1],
                np.where(v_st, cur - BETA * STACK_DG[safe_pts, np.maximum(qts, 0)], neg_inf),
            )

        max_l = min(8, span - 6)
        for l1 in range(0, max_l + 1):
            for l2 in range(0, max_l - l1 + 1):
                if l1 == 0 and l2 == 0:
                    continue
                ip, jp = i_idx + 1 + l1, j_idx - 1 - l2
                qts = p_type[ip, jp]
                v_il = valid & (qts >= 0)
                tot = l1 + l2
                if l1 == 0 or l2 == 0:
                    pen = {1: 3.8, 2: 2.8, 3: 3.2, 4: 3.6, 5: 4.0, 6: 4.4}.get(tot, 4.4 + 1.75 * RT * float(np.log(tot / 6.0)))
                else:
                    base = {2: 1.7, 3: 2.0, 4: 1.1, 5: 2.0, 6: 2.0}.get(tot, 2.0 + 1.08 * float(np.log(tot / 6.0)))
                    pen = base + min(3.0, 0.6 * abs(l1 - l2))
                out_zb[ip, jp] = lse_pair(
                    out_zb[ip, jp],
                    np.where(v_il, cur - BETA * (pen + TERM_PEN[safe_pts] + TERM_PEN[np.maximum(qts, 0)]), neg_inf),
                )

    valid_both = (zb > neg_inf * 0.5) & (out_zb > neg_inf * 0.5)
    upper = np.where(valid_both, np.exp(np.clip(zb + out_zb - log_z, -700.0, 0.0)), 0.0)
    pair_prob = np.clip(upper + upper.T, 0.0, 1.0)
    return log_z, pair_prob


def _leaky_scanning_main_orf_flux(seq: str) -> float:
    """Biophysical 43S ribosome scanning state machine modeling uORF termination & re-initiation."""
    s = normalize_rna(seq)
    main_aug = s.rfind("AUG")
    if main_aug < 6:
        return 1.0

    scanning_flux = 1.0
    pos = 0
    stops = {"UAA", "UAG", "UGA"}
    while pos < main_aug:
        if s[pos : pos + 3] == "AUG":
            purine_m3 = pos >= 3 and s[pos - 3] in ("A", "G")
            g_p4 = (pos + 3 < len(s)) and s[pos + 3] == "G"
            p_init = 0.78 if (purine_m3 and g_p4) else (0.68 if purine_m3 else 0.45)

            initiated = scanning_flux * p_init
            leaky_bypass = scanning_flux * (1.0 - p_init)

            codon_cursor = pos + 3
            terminated_before_main = False
            uorf_codons = 1
            while codon_cursor + 3 <= len(s):
                trip = s[codon_cursor : codon_cursor + 3]
                if trip in stops:
                    if codon_cursor + 3 <= main_aug:
                        terminated_before_main = True
                    break
                uorf_codons += 1
                codon_cursor += 3

            if terminated_before_main:
                distance_to_main = max(0, main_aug - (codon_cursor + 3))
                reinit_eff = 0.84 * np.exp(-0.04 * max(0, uorf_codons - 3)) * min(1.0, 0.65 + 0.04 * distance_to_main)
                scanning_flux = leaky_bypass + initiated * float(reinit_eff)
                pos = codon_cursor + 3
                continue
            else:
                scanning_flux = leaky_bypass
        pos += 1
    return float(scanning_flux)


class ThermodynamicEnsembleModel(RNAModelAdapter):
    """Biophysical McCaskill multibranch ensemble + 43S ribosome-scanning reference oracle."""

    name = "ThermodynamicEnsemble (McCaskill + 43S Scan)"

    def score_sequence(self, seq: str, quartet: CounterfactualQuartet | None = None) -> float:
        s = normalize_rna(seq)
        log_z, pair_prob = _mccaskill_inside_outside(s)

        if quartet is not None and quartet.mechanism == QuartetMechanism.UAUG_READING_FRAME_EPISTASIS:
            flux = _leaky_scanning_main_orf_flux(s)
            main_aug = s.rfind("AUG")
            unpaired_kozak = float(np.mean(1.0 - np.sum(pair_prob[max(0, main_aug - 8) : min(len(s), main_aug + 4)], axis=1)))
            return float(np.log(max(flux, 1e-4)) + 0.35 * unpaired_kozak)

        if quartet is not None and "(" in quartet.structure_dotbracket:
            target_pairs = parse_dotbracket_pairs(quartet.structure_dotbracket)
            if target_pairs:
                mean_pair_p = float(np.mean([pair_prob[i, j] for (i, j) in target_pairs]))
                return float(3.0 * mean_pair_p + 0.05 * log_z)

        return float(RT * log_z / max(1, len(s)))

    def predict_coupling_matrix(self, seq: str) -> np.ndarray:
        _, pair_prob = _mccaskill_inside_outside(seq)
        return pair_prob
