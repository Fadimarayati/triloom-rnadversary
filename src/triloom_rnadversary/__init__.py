"""Triloom RNAdversary: Adversarial counterfactual & shortcut-attribution suite for RNA FMs.

Developed by Triloom Bio LLC. Evaluates whether RNA foundation models and sequence-to-function
predictors learn genuine base-pairing physics and translational reading-frame epistasis or
rely on k-mer / dinucleotide composition shortcuts.
"""

from .eulerian_shuffle import (
    dinucleotide_counts,
    eulerian_dinucleotide_shuffle,
    verify_dinucleotide_equivalence,
)
from .quartets import (
    CounterfactualQuartet,
    QuartetMechanism,
    build_curated_benchmark_suite,
    generate_compensatory_stem_quartets,
    generate_uaug_epistasis_quartets,
)
from .metrics import (
    ModelAuditScorecard,
    apply_apc_correction,
    contact_precision_at_l,
    evaluate_model_on_suite,
)
from .adapters import (
    RNAModelAdapter,
    CompositionShortcutModel,
    PositionPWMModel,
    ThermodynamicEnsembleModel,
    HuggingFaceRNAAdapter,
)

__version__ = "0.2.0"

__all__ = [
    "dinucleotide_counts",
    "eulerian_dinucleotide_shuffle",
    "verify_dinucleotide_equivalence",
    "CounterfactualQuartet",
    "QuartetMechanism",
    "build_curated_benchmark_suite",
    "generate_compensatory_stem_quartets",
    "generate_uaug_epistasis_quartets",
    "ModelAuditScorecard",
    "apply_apc_correction",
    "contact_precision_at_l",
    "evaluate_model_on_suite",
    "RNAModelAdapter",
    "CompositionShortcutModel",
    "PositionPWMModel",
    "ThermodynamicEnsembleModel",
    "HuggingFaceRNAAdapter",
]
