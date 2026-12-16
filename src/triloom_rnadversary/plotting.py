"""Dependency-free SVG diagnostic figure renderer for Triloom RNAdversary."""

from __future__ import annotations

from html import escape

from .metrics import ModelAuditScorecard


def render_benchmark_svg(
    scorecards: list[ModelAuditScorecard],
    title: str = "Triloom RNAdversary: Epistasis Rescue vs. Composition Shortcut Reliance",
) -> str:
    """Render a two-panel SVG comparing Epistatic Rescue, APC Contact P@L, and Shortcut Reliance."""
    width, height = 920, 400
    colors = ["#d9534f", "#e67e22", "#0f9d58", "#1b6ca8", "#8e44ad"]

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        "  <style>",
        '    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #17202a; }',
        "    .title { font-size: 16px; font-weight: 700; }",
        "    .sub { font-size: 12px; fill: #566573; }",
        "    .ax-lbl { font-size: 11px; fill: #34495e; font-weight: 600; }",
        "    .tick { font-size: 10px; fill: #5d6d7e; }",
        "    .grid { stroke: #eaecee; stroke-width: 1; stroke-dasharray: 3 3; }",
        "    .axis { stroke: #2c3e50; stroke-width: 1.25; fill: none; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="10"/>',
        f'  <text class="title" x="28" y="28">{escape(title)}</text>',
        '  <text class="sub" x="28" y="46">20 biological counterfactual quartets (d=1 disruption, d=2 epistatic rescue, exact Wilson-Eulerian dinucleotide null)</text>',
    ]

    # Panel A (left): Grouped horizontal/vertical bars across 4 metrics per model
    pa_x0, pa_y0, pa_w, pa_h = 66, 76, 430, 250
    metrics_meta = [
        ("Sign-Consistent Rescue", lambda s: s.sign_consistent_rescue_rate),
        ("Stem Rescue (d=2)", lambda s: s.stem_rescue_rate),
        ("uAUG/uORF Rescue", lambda s: s.uaug_rescue_rate),
        ("APC Contact P@L", lambda s: s.mean_apc_contact_p_at_l),
    ]

    for k in range(5):
        frac = k / 4.0
        gy = pa_y0 + pa_h - frac * pa_h
        lines.append(f'  <line class="grid" x1="{pa_x0}" y1="{gy:.1f}" x2="{pa_x0 + pa_w}" y2="{gy:.1f}"/>')
        lines.append(f'  <text class="tick" x="{pa_x0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{int(round(frac * 100))}%</text>')

    lines.append(f'  <polyline class="axis" points="{pa_x0},{pa_y0} {pa_x0},{pa_y0 + pa_h} {pa_x0 + pa_w},{pa_y0 + pa_h}"/>')

    group_w = pa_w / len(metrics_meta)
    bar_w = min(22.0, (group_w - 22.0) / max(1, len(scorecards)))
    for g_idx, (m_lbl, getter) in enumerate(metrics_meta):
        gx_center = pa_x0 + (g_idx + 0.5) * group_w
        start_x = gx_center - 0.5 * len(scorecards) * bar_w
        for m_i, sc in enumerate(scorecards):
            val = max(0.0, min(1.0, float(getter(sc))))
            bh = max(2.0, val * pa_h)
            bx = start_x + m_i * bar_w
            by = pa_y0 + pa_h - bh
            col = colors[m_i % len(colors)]
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
        lines.append(f'  <text class="tick" x="{gx_center:.1f}" y="{pa_y0 + pa_h + 18}" text-anchor="middle">{escape(m_lbl)}</text>')

    # Panel B (right): 2D Trust Quadrant — X: Shortcut Reliance Index (lower is better), Y: Rescue Rate (higher is better)
    pb_x0, pb_y0, pb_w, pb_h = 564, 76, 316, 250
    # Highlight green "Mechanistic Trust Zone" (SRI < 0.4, Rescue > 0.6)
    lines.append(f'  <rect x="{pb_x0}" y="{pb_y0}" width="{pb_w * 0.42:.1f}" height="{pb_h * 0.42:.1f}" fill="#e8f8f5" rx="4"/>')
    lines.append(f'  <text class="tick" x="{pb_x0 + 8}" y="{pb_y0 + 16}" fill="#0e6251" font-weight="700">Mechanistic Zone</text>')

    for k in range(5):
        frac = k / 4.0
        gy = pb_y0 + pb_h - frac * pb_h
        gx = pb_x0 + frac * pb_w
        lines.append(f'  <line class="grid" x1="{pb_x0}" y1="{gy:.1f}" x2="{pb_x0 + pb_w}" y2="{gy:.1f}"/>')
        lines.append(f'  <text class="tick" x="{pb_x0 - 8}" y="{gy + 3:.1f}" text-anchor="end">{frac:.2f}</text>')
        lines.append(f'  <text class="tick" x="{gx:.1f}" y="{pb_y0 + pb_h + 18}" text-anchor="middle">{frac:.2f}</text>')

    lines.append(f'  <polyline class="axis" points="{pb_x0},{pb_y0} {pb_x0},{pb_y0 + pb_h} {pb_x0 + pb_w},{pb_y0 + pb_h}"/>')
    lines.append(f'  <text class="ax-lbl" x="{pb_x0 + pb_w / 2:.1f}" y="{pb_y0 + pb_h + 38}" text-anchor="middle">Shortcut Reliance Index SRI (k-mer R² → Clever Hans)</text>')
    lines.append(f'  <text class="ax-lbl" transform="translate({pb_x0 - 38},{pb_y0 + pb_h / 2:.1f}) rotate(-90)" text-anchor="middle">Epistatic Rescue Rate</text>')

    for m_i, sc in enumerate(scorecards):
        cx = pb_x0 + sc.shortcut_reliance_index * pb_w
        cy = pb_y0 + pb_h - sc.sign_consistent_rescue_rate * pb_h
        col = colors[m_i % len(colors)]
        lines.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{col}" stroke="#ffffff" stroke-width="1.8"/>')
        short_name = sc.model_name.split(" ")[0]
        anchor = "end" if sc.shortcut_reliance_index > 0.7 else "start"
        dx = -10 if anchor == "end" else 10
        lines.append(f'  <text class="tick" x="{cx + dx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}" font-weight="600">{escape(short_name)}</text>')

    # Legend along bottom
    for m_i, sc in enumerate(scorecards):
        lx = 66 + m_i * 275
        col = colors[m_i % len(colors)]
        lines.append(f'  <rect x="{lx}" y="370" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'  <text class="tick" x="{lx + 18}" y="380">{escape(sc.model_name)}</text>')

    lines.append("</svg>")
    return "\n".join(lines)
