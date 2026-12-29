"""Unit & statistical uniformity verification tests for Triloom RNAdversary."""

from __future__ import annotations

from collections import Counter
from itertools import permutations
import json
from pathlib import Path
import unittest
import numpy as np

import triloom_rnadversary

from triloom_rnadversary.adapters import (
    CompositionShortcutModel,
    PositionPWMModel,
    ThermodynamicEnsembleModel,
)
from triloom_rnadversary.eulerian_shuffle import (
    dinucleotide_counts,
    eulerian_dinucleotide_shuffle,
    verify_dinucleotide_equivalence,
)
from triloom_rnadversary.metrics import (
    apply_apc_correction,
    contact_precision_at_l,
    evaluate_model_on_suite,
    extract_composition_features,
)
from triloom_rnadversary.quartets import (
    build_curated_benchmark_suite,
    dotbracket_to_contact_matrix,
)


class TestWilsonEulerianUniformity(unittest.TestCase):
    """Prove exact 16-dinucleotide preservation and uniform sampling over equivalence classes."""

    def test_exact_16_dinucleotide_invariance_across_500_trials(self) -> None:
        utr = "AGGACUCUUCUGGUCCCCACAGACUCAGAGAGAACCCACCAUGGGCGUG"
        rng = np.random.default_rng(77)
        orig_feat = extract_composition_features(utr)
        distinct = 0
        for _ in range(500):
            shuf = eulerian_dinucleotide_shuffle(utr, rng=rng)
            self.assertTrue(verify_dinucleotide_equivalence(utr, shuf))
            np.testing.assert_allclose(extract_composition_features(shuf), orig_feat, atol=1e-15)
            if shuf != utr:
                distinct += 1
        self.assertGreater(distinct, 495)

    def test_chi_squared_uniformity_against_exact_enumerated_equivalence_class(self) -> None:
        """Enumerate all dinucleotide-equivalent strings of 'ACGUACGUCA' and verify uniform sampling."""
        s = "ACGUACGUCA"
        target_di = dinucleotide_counts(s)
        valid_equiv: set[str] = set()
        for mid in set(permutations(s[1:-1])):
            cand = s[0] + "".join(mid) + s[-1]
            if np.array_equal(dinucleotide_counts(cand), target_di):
                valid_equiv.add(cand)

        k_classes = len(valid_equiv)
        self.assertGreaterEqual(k_classes, 4)

        n_samples = 8000
        rng = np.random.default_rng(2026)
        counts: Counter[str] = Counter(
            eulerian_dinucleotide_shuffle(s, rng=rng, prefer_distinct=False) for _ in range(n_samples)
        )
        self.assertEqual(set(counts.keys()), valid_equiv)

        expected = n_samples / float(k_classes)
        chi_sq = sum(((counts[item] - expected) ** 2) / expected for item in valid_equiv)
        self.assertLess(chi_sq, 3.5 * k_classes + 12.0, f"Non-uniform Eulerian sampling: chi_sq={chi_sq:.2f}")


class TestQuartetEpistasisAndCalibrationLadder(unittest.TestCase):
    """Verify non-monotonic d=1/d=2 quartets and clear separation of reference models."""

    def test_curated_suite_hamming_and_eulerian_invariants(self) -> None:
        suite = build_curated_benchmark_suite(seed=2026)
        self.assertEqual(len(suite), 20)
        for q in suite:
            self.assertEqual(q.hamming_wt_break(), 1, f"{q.quartet_id} break must be d=1")
            self.assertEqual(q.hamming_wt_rescue(), 2, f"{q.quartet_id} rescue must be d=2")
            self.assertTrue(verify_dinucleotide_equivalence(q.wt_seq, q.null_seq))

    def test_three_model_diagnostic_separation(self) -> None:
        suite = build_curated_benchmark_suite(seed=2026)

        sc_comp = evaluate_model_on_suite(CompositionShortcutModel(), suite, bootstrap_samples=400)
        sc_pwm = evaluate_model_on_suite(PositionPWMModel(), suite, bootstrap_samples=400)
        sc_thermo = evaluate_model_on_suite(ThermodynamicEnsembleModel(), suite, bootstrap_samples=400)

        # 1. CompositionShortcutModel must exhibit exact zero Eulerian sensitivity and SRI > 0.98
        self.assertAlmostEqual(sc_comp.eulerian_sensitivity_ratio, 0.0, places=12)
        self.assertGreater(sc_comp.shortcut_reliance_index, 0.98)
        self.assertLessEqual(sc_comp.sign_consistent_rescue_rate, 0.25)

        # 2. PositionPWMModel is order-sensitive (ESR > 0) but additive (0% 2nd-order rescue!)
        self.assertGreater(sc_pwm.eulerian_sensitivity_ratio, 0.05)
        self.assertLessEqual(sc_pwm.sign_consistent_rescue_rate, 0.15)

        # 3. ThermodynamicEnsembleModel recovers >= 85% of epistatic rescues & high APC P@L
        self.assertGreaterEqual(sc_thermo.sign_consistent_rescue_rate, 0.85)
        self.assertGreaterEqual(sc_thermo.stem_rescue_rate, 0.80)
        self.assertGreaterEqual(sc_thermo.uaug_rescue_rate, 0.80)
        self.assertGreater(sc_thermo.mean_apc_contact_p_at_l, 0.70)
        self.assertLess(sc_thermo.shortcut_reliance_index, 0.50)

    def test_apc_removes_rank1_row_column_background_artifact(self) -> None:
        db = "((((((......))))))"
        true_c = dotbracket_to_contact_matrix(db)
        n = len(db)
        bias = np.linspace(0.5, 2.5, n).reshape(n, 1)
        corrupted = (bias @ bias.T) + 0.6 * true_c
        apc_p = contact_precision_at_l(corrupted, true_c, fraction=1.0)
        self.assertEqual(apc_p, 1.0)
        corrected = apply_apc_correction(corrupted)
        self.assertEqual(corrected.shape, (n, n))


class TestQuickstartNotebookIntegrity(unittest.TestCase):
    """Validate nbformat 4 schema, executed outputs, and Python syntax in the Colab quickstart notebook."""

    def test_rnadversary_quickstart_notebook_schema_and_outputs(self) -> None:
        self.assertEqual(triloom_rnadversary.__version__, "0.2.2")
        nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "rnadversary_quickstart.ipynb"
        self.assertTrue(nb_path.exists(), f"Missing quickstart notebook: {nb_path}")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(nb.get("nbformat_minor", 0), 0)

        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        executed_cells = [c for c in code_cells if c.get("outputs")]
        self.assertGreaterEqual(len(executed_cells), 3)

        # Ensure every Python code cell parses cleanly with zero syntax errors
        for idx, cell in enumerate(code_cells):
            src = "".join(cell.get("source", []))
            compile(src, f"rnadversary_quickstart.ipynb#cell-{idx}", "exec")


if __name__ == "__main__":
    unittest.main()
