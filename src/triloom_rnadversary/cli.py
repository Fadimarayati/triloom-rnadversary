"""Command-line interface for Triloom RNAdversary (`rnadversary`)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .adapters import (
    CompositionShortcutModel,
    HuggingFaceRNAAdapter,
    PositionPWMModel,
    RNAModelAdapter,
    ThermodynamicEnsembleModel,
)
from .eulerian_shuffle import eulerian_dinucleotide_shuffle, dinucleotide_counts
from .metrics import ModelAuditScorecard, evaluate_model_on_suite
from .plotting import render_benchmark_svg
from .quartets import build_curated_benchmark_suite


def _format_markdown_leaderboard(scorecards: list[ModelAuditScorecard]) -> str:
    lines = [
        "# Triloom RNAdversary — Benchmark Leaderboard",
        "",
        "| Model | Epistatic Rescue Rate (95% CI) | Stem Rescue | uAUG/uORF Rescue | APC Contact P@L | Shortcut Reliance (SRI) | Eulerian Sensitivity (ESR) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for sc in scorecards:
        ci_lo, ci_hi = sc.scrr_ci95
        lines.append(
            f"| **{sc.model_name}** | "
            f"{sc.sign_consistent_rescue_rate:.1%} ({ci_lo:.1%}–{ci_hi:.1%}) | "
            f"{sc.stem_rescue_rate:.1%} | "
            f"{sc.uaug_rescue_rate:.1%} | "
            f"{sc.mean_apc_contact_p_at_l:.1%} | "
            f"{sc.shortcut_reliance_index:.3f} | "
            f"{sc.eulerian_sensitivity_ratio:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = build_curated_benchmark_suite(seed=args.seed)
    models: list[RNAModelAdapter] = [
        CompositionShortcutModel(),
        PositionPWMModel(),
        ThermodynamicEnsembleModel(),
    ]
    for hf_id in args.hf_model or []:
        models.append(HuggingFaceRNAAdapter(model_id=hf_id, device=args.device))

    scorecards = [
        evaluate_model_on_suite(m, suite, compute_contacts=not args.skip_contacts, seed=args.seed)
        for m in models
    ]

    md_text = _format_markdown_leaderboard(scorecards)
    md_path = out_dir / "latest_leaderboard.md"
    json_path = out_dir / "latest_report.json"
    svg_path = out_dir / "diagnostic_comparison.svg"
    suite_path = out_dir / "curated_quartets.json"

    md_path.write_text(md_text, encoding="utf-8")
    svg_path.write_text(render_benchmark_svg(scorecards), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "tool": "Triloom RNAdversary",
                "version": "0.2.0",
                "num_quartets": len(suite),
                "scorecards": [asdict(sc) for sc in scorecards],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    suite_path.write_text(json.dumps([asdict(q) for q in suite], indent=2), encoding="utf-8")

    print(md_text)
    print(f"Wrote Markdown leaderboard: {md_path}")
    print(f"Wrote JSON audit report:    {json_path}")
    print(f"Wrote SVG diagnostic chart: {svg_path}")
    return 0


def _cmd_shuffle(args: argparse.Namespace) -> int:
    orig_di = dinucleotide_counts(args.sequence).tolist()
    samples = [eulerian_dinucleotide_shuffle(args.sequence, rng=args.seed + k) for k in range(args.count)]
    print(
        json.dumps(
            {
                "input": args.sequence,
                "dinucleotide_matrix_4x4": orig_di,
                "eulerian_shuffles": samples,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rnadversary",
        description="Triloom RNAdversary: Adversarial counterfactual & shortcut-attribution harness for RNA FMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Execute counterfactual quartet & shortcut-attribution benchmark.")
    p_run.add_argument("--out-dir", default="benchmarks", help="Output directory for JSON/Markdown/SVG reports.")
    p_run.add_argument("--hf-model", action="append", help="Optional HuggingFace MaskedLM ID (e.g. multimolecule/rinalmo).")
    p_run.add_argument("--device", default="cpu", help="Torch device when evaluating HuggingFace models.")
    p_run.add_argument("--skip-contacts", action="store_true", help="Skip O(N^2) contact coupling map evaluation.")
    p_run.add_argument("--seed", type=int, default=2026, help="Deterministic random seed.")
    p_run.set_defaults(func=_cmd_run)

    p_shuf = sub.add_parser("shuffle", help="Generate exact Wilson-Eulerian dinucleotide-matched RNA null controls.")
    p_shuf.add_argument("sequence", help="Input RNA nucleotide string.")
    p_shuf.add_argument("-n", "--count", type=int, default=5, help="Number of independent uniform shuffles.")
    p_shuf.add_argument("--seed", type=int, default=42, help="Random seed.")
    p_shuf.set_defaults(func=_cmd_shuffle)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
