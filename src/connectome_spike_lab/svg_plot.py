"""Pure-stdlib SVG spike raster and membrane voltage trace plotters."""

from __future__ import annotations

from xml.sax.saxutils import escape

from connectome_spike_lab.simulator import SimulationResult


PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#0f766e",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#0284c7",
    "#059669",
    "#be185d",
)


def _group_color_map(result: SimulationResult) -> dict[str, str]:
    groups: list[str] = []
    for nid in result.neuron_ids:
        grp = result.neuron_groups.get(nid, "default")
        if grp not in groups:
            groups.append(grp)
    return {grp: PALETTE[i % len(PALETTE)] for i, grp in enumerate(groups)}


def render_spike_raster_svg(
    result: SimulationResult,
    *,
    title: str | None = None,
    width: int = 920,
    height: int | None = None,
) -> str:
    """Render a publication-clean SVG spike raster plot with group color coding."""
    n_neurons = max(1, len(result.neuron_ids))
    margin_left = 128
    margin_right = 150
    margin_top = 52
    margin_bottom = 48
    row_h = max(10, min(18, int(420 / n_neurons)))
    plot_h = max(160, n_neurons * row_h)
    svg_h = height if height is not None else (margin_top + plot_h + margin_bottom)
    plot_w = max(240, width - margin_left - margin_right)
    duration = max(result.duration_ms, 1e-6)
    colors = _group_color_map(result)
    heading = escape(title or f"Spike Raster — {result.connectome_name}")

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{svg_h}" '
        f'viewBox="0 0 {width} {svg_h}" role="img" aria-label="{heading}">',
        "  <style>",
        "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #1e293b; }",
        "    .title { font-size: 15px; font-weight: 600; }",
        "    .subtitle { font-size: 11px; fill: #475569; }",
        "    .axis { stroke: #334155; stroke-width: 1.2; }",
        "    .grid { stroke: #e2e8f0; stroke-width: 0.8; }",
        "    .tick { font-size: 10px; fill: #475569; }",
        "    .label { font-size: 9.5px; fill: #334155; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{svg_h}" fill="#ffffff"/>',
        f'  <text x="{margin_left}" y="24" class="title">{heading}</text>',
        (
            f'  <text x="{margin_left}" y="40" class="subtitle">'
            f"Duration: {result.duration_ms:g} ms | dt: {result.dt_ms:g} ms | "
            f"Neurons: {len(result.neuron_ids)} | Spikes: {result.total_spikes}</text>"
        ),
        f'  <rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    # Vertical time grid and X-axis ticks.
    n_ticks = 5
    for idx in range(n_ticks + 1):
        frac = idx / n_ticks
        x = margin_left + frac * plot_w
        t_val = frac * duration
        parts.append(
            f'  <line x1="{x:.2f}" y1="{margin_top}" x2="{x:.2f}" y2="{margin_top + plot_h}" class="grid"/>'
        )
        parts.append(
            f'  <text x="{x:.2f}" y="{margin_top + plot_h + 18}" text-anchor="middle" class="tick">{t_val:.0f}</text>'
        )

    parts.append(
        f'  <text x="{margin_left + plot_w / 2:.2f}" y="{margin_top + plot_h + 36}" '
        'text-anchor="middle" class="subtitle">Time (ms)</text>'
    )

    # Group separators and spike tick marks.
    prev_group: str | None = None
    step_y = plot_h / n_neurons
    tick_half = max(2.2, min(5.5, step_y * 0.36))
    for row_idx, nid in enumerate(result.neuron_ids):
        grp = result.neuron_groups.get(nid, "default")
        color = colors[grp]
        y_center = margin_top + (row_idx + 0.5) * step_y

        if prev_group is not None and grp != prev_group:
            y_sep = margin_top + row_idx * step_y
            parts.append(
                f'  <line x1="{margin_left}" y1="{y_sep:.2f}" x2="{margin_left + plot_w}" '
                f'y2="{y_sep:.2f}" stroke="#cbd5e1" stroke-dasharray="3,3" stroke-width="0.9"/>'
            )
        prev_group = grp

        if n_neurons <= 40 or row_idx % 2 == 0:
            parts.append(
                f'  <text x="{margin_left - 8}" y="{y_center + 3:.2f}" text-anchor="end" '
                f'class="label">{escape(nid)}</text>'
            )

        for t_ms in result.spike_times.get(nid, []):
            x = margin_left + (t_ms / duration) * plot_w
            parts.append(
                f'  <line x1="{x:.2f}" y1="{y_center - tick_half:.2f}" '
                f'x2="{x:.2f}" y2="{y_center + tick_half:.2f}" '
                f'stroke="{color}" stroke-width="1.6" stroke-linecap="round"/>'
            )

    # Legend on the right margin.
    legend_x = margin_left + plot_w + 18
    parts.append(f'  <text x="{legend_x}" y="{margin_top + 10}" class="subtitle">Groups</text>')
    for i, (grp, color) in enumerate(colors.items()):
        ly = margin_top + 26 + i * 18
        parts.append(
            f'  <rect x="{legend_x}" y="{ly - 9}" width="10" height="10" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'  <text x="{legend_x + 16}" y="{ly}" class="label">{escape(grp)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_membrane_trace_svg(
    result: SimulationResult,
    *,
    neuron_ids: list[str] | None = None,
    title: str | None = None,
    width: int = 920,
    height: int = 340,
) -> str:
    """Render an SVG multi-trace membrane potential plot (mV vs ms)."""
    if not result.voltage_traces or not result.time_axis:
        raise ValueError("SimulationResult has no recorded voltage traces (set record_voltage=True)")

    if neuron_ids is None:
        selected = list(result.neuron_ids[:5])
    else:
        missing = [nid for nid in neuron_ids if nid not in result.voltage_traces]
        if missing:
            raise ValueError(f"Unknown neuron_ids for trace plot: {missing}")
        selected = list(neuron_ids)
    if not selected:
        raise ValueError("At least one neuron_id must be selected for membrane trace plot")

    margin_left = 70
    margin_right = 155
    margin_top = 48
    margin_bottom = 48
    plot_w = max(240, width - margin_left - margin_right)
    plot_h = max(140, height - margin_top - margin_bottom)

    all_v = [v for nid in selected for v in result.voltage_traces[nid]]
    v_min = min(all_v) - 2.0
    v_max = max(all_v) + 2.0
    if v_max - v_min < 1e-6:
        v_max = v_min + 10.0

    duration = max(result.duration_ms, 1e-6)
    heading = escape(title or f"Membrane Voltage Traces — {result.connectome_name}")

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{heading}">',
        "  <style>",
        "    text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; fill: #1e293b; }",
        "    .title { font-size: 15px; font-weight: 600; }",
        "    .subtitle { font-size: 11px; fill: #475569; }",
        "    .grid { stroke: #e2e8f0; stroke-width: 0.8; }",
        "    .tick { font-size: 10px; fill: #475569; }",
        "    .label { font-size: 10px; fill: #334155; }",
        "  </style>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="{margin_left}" y="24" class="title">{heading}</text>',
        f'  <rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
    ]

    for i in range(5):
        frac = i / 4
        y = margin_top + plot_h - frac * plot_h
        val = v_min + frac * (v_max - v_min)
        parts.append(
            f'  <line x1="{margin_left}" y1="{y:.2f}" x2="{margin_left + plot_w}" y2="{y:.2f}" class="grid"/>'
        )
        parts.append(
            f'  <text x="{margin_left - 8}" y="{y + 3:.2f}" text-anchor="end" class="tick">{val:.0f}</text>'
        )

    for i in range(6):
        frac = i / 5
        x = margin_left + frac * plot_w
        t_val = frac * duration
        parts.append(
            f'  <line x1="{x:.2f}" y1="{margin_top}" x2="{x:.2f}" y2="{margin_top + plot_h}" class="grid"/>'
        )
        parts.append(
            f'  <text x="{x:.2f}" y="{margin_top + plot_h + 18}" text-anchor="middle" class="tick">{t_val:.0f}</text>'
        )

    parts.append(
        f'  <text x="{margin_left + plot_w / 2:.2f}" y="{height - 10}" text-anchor="middle" '
        'class="subtitle">Time (ms)</text>'
    )
    parts.append(
        f'  <text x="18" y="{margin_top + plot_h / 2:.2f}" text-anchor="middle" class="subtitle" '
        f'transform="rotate(-90 18 {margin_top + plot_h / 2:.2f})">Membrane Potential (mV)</text>'
    )

    legend_x = margin_left + plot_w + 16
    for idx, nid in enumerate(selected):
        color = PALETTE[idx % len(PALETTE)]
        trace = result.voltage_traces[nid]
        pts = " ".join(
            f"{margin_left + (t / duration) * plot_w:.2f},"
            f"{margin_top + plot_h - ((v - v_min) / (v_max - v_min)) * plot_h:.2f}"
            for t, v in zip(result.time_axis, trace)
        )
        parts.append(
            f'  <polyline fill="none" stroke="{color}" stroke-width="1.4" points="{pts}"/>'
        )
        ly = margin_top + 18 + idx * 18
        parts.append(
            f'  <line x1="{legend_x}" y1="{ly - 3}" x2="{legend_x + 14}" y2="{ly - 3}" '
            f'stroke="{color}" stroke-width="2.2"/>'
        )
        parts.append(
            f'  <text x="{legend_x + 20}" y="{ly}" class="label">{escape(nid)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"
