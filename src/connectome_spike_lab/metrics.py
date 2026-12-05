"""Neural activity metrics and Markdown/JSON report rendering."""

from __future__ import annotations

import json
import math
from typing import Any

from connectome_spike_lab.simulator import SimulationResult


def compute_firing_rates(result: SimulationResult) -> dict[str, float]:
    """Compute per-neuron firing rate in Hz."""
    duration_sec = result.duration_ms / 1000.0
    if duration_sec <= 0.0:
        raise ValueError("Simulation duration_ms must be > 0")
    return {
        nid: round(len(result.spike_times.get(nid, [])) / duration_sec, 4)
        for nid in result.neuron_ids
    }


def compute_group_firing_rates(result: SimulationResult) -> dict[str, dict[str, float | int]]:
    """Aggregate spike counts, mean firing rate (Hz), and active neuron counts by group."""
    rates = compute_firing_rates(result)
    grouped: dict[str, list[str]] = {}
    for nid in result.neuron_ids:
        grp = result.neuron_groups.get(nid, "unknown")
        grouped.setdefault(grp, []).append(nid)

    summary: dict[str, dict[str, float | int]] = {}
    for grp, ids in grouped.items():
        spikes = sum(len(result.spike_times.get(nid, [])) for nid in ids)
        active = sum(1 for nid in ids if len(result.spike_times.get(nid, [])) > 0)
        mean_hz = sum(rates[nid] for nid in ids) / len(ids) if ids else 0.0
        summary[grp] = {
            "neuron_count": len(ids),
            "active_neurons": active,
            "total_spikes": spikes,
            "mean_rate_hz": round(mean_hz, 4),
        }
    return summary


def compute_population_sparsity(rates: list[float]) -> dict[str, float]:
    """Compute active fraction and Treves-Rolls (1991) population sparseness in [0, 1]."""
    n = len(rates)
    if n == 0:
        return {"active_fraction": 0.0, "treves_rolls_sparsity": 1.0}
    active_fraction = sum(1 for r in rates if r > 0.0) / n
    mean_r = sum(rates) / n
    mean_r2 = sum(r * r for r in rates) / n
    if mean_r2 <= 1e-12:
        treves_rolls = 1.0
    else:
        treves_rolls = max(0.0, min(1.0, 1.0 - (mean_r * mean_r) / mean_r2))
    return {
        "active_fraction": round(active_fraction, 4),
        "treves_rolls_sparsity": round(treves_rolls, 4),
    }


def compute_isi_cv(spike_times: dict[str, list[float]]) -> dict[str, Any]:
    """Compute inter-spike interval coefficient of variation (CV = std / mean)."""
    per_neuron: dict[str, float | None] = {}
    valid_cvs: list[float] = []
    for nid, times in spike_times.items():
        if len(times) < 3:
            per_neuron[nid] = None
            continue
        isis = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        mean_isi = sum(isis) / len(isis)
        if mean_isi <= 1e-12:
            per_neuron[nid] = 0.0
            valid_cvs.append(0.0)
            continue
        variance = sum((x - mean_isi) ** 2 for x in isis) / len(isis)
        cv = math.sqrt(variance) / mean_isi
        cv_rounded = round(cv, 4)
        per_neuron[nid] = cv_rounded
        valid_cvs.append(cv_rounded)

    mean_cv = round(sum(valid_cvs) / len(valid_cvs), 4) if valid_cvs else None
    return {"per_neuron": per_neuron, "mean_isi_cv": mean_cv}


def compute_synchrony_index(result: SimulationResult, bin_ms: float = 5.0) -> float:
    """Compute mean pairwise zero-lag Pearson correlation of binned spike trains."""
    if bin_ms <= 0.0 or not math.isfinite(bin_ms):
        raise ValueError(f"bin_ms must be finite and > 0, got {bin_ms}")
    n_bins = max(1, int(math.ceil(result.duration_ms / bin_ms)))

    active_vectors: list[list[float]] = []
    for nid in result.neuron_ids:
        times = result.spike_times.get(nid, [])
        if not times:
            continue
        vec = [0.0] * n_bins
        for t in times:
            idx = min(n_bins - 1, max(0, int(t // bin_ms)))
            vec[idx] += 1.0
        mean_v = sum(vec) / n_bins
        centered = [x - mean_v for x in vec]
        norm = math.sqrt(sum(x * x for x in centered))
        if norm > 1e-12:
            active_vectors.append([x / norm for x in centered])

    m = len(active_vectors)
    if m < 2:
        return 0.0

    corr_sum = 0.0
    pairs = 0
    for i in range(m):
        vi = active_vectors[i]
        for j in range(i + 1, m):
            vj = active_vectors[j]
            corr_sum += sum(a * b for a, b in zip(vi, vj))
            pairs += 1
    return round(corr_sum / pairs, 4) if pairs else 0.0


def compute_directional_selectivity(
    preferred_response: float | int,
    null_response: float | int,
) -> float:
    """Compute Directional Selectivity Index (R_pref - R_null) / (R_pref + R_null)."""
    pref = float(preferred_response)
    null = float(null_response)
    denom = pref + null
    if denom <= 1e-12:
        return 0.0
    return round((pref - null) / denom, 4)


def analyze_simulation(
    result: SimulationResult,
    *,
    sparsity_group: str | None = None,
    preferred_group: str | None = None,
    null_group: str | None = None,
    synchrony_bin_ms: float = 5.0,
) -> dict[str, Any]:
    """Run full metric analysis on a SimulationResult."""
    rates = compute_firing_rates(result)
    groups = compute_group_firing_rates(result)
    isi = compute_isi_cv(result.spike_times)
    sync = compute_synchrony_index(result, bin_ms=synchrony_bin_ms)

    pop_sparsity = compute_population_sparsity(list(rates.values()))
    analysis: dict[str, Any] = {
        "connectome_name": result.connectome_name,
        "duration_ms": result.duration_ms,
        "dt_ms": result.dt_ms,
        "seed": result.seed,
        "neuron_count": len(result.neuron_ids),
        "total_spikes": result.total_spikes,
        "mean_firing_rate_hz": round(sum(rates.values()) / len(rates), 4) if rates else 0.0,
        "population_sparsity": pop_sparsity,
        "mean_isi_cv": isi["mean_isi_cv"],
        "synchrony_index": sync,
        "groups": groups,
        "firing_rates_hz": rates,
    }

    target_sparse_group = sparsity_group
    if target_sparse_group is None and "KC" in groups:
        target_sparse_group = "KC"
    if target_sparse_group and target_sparse_group in groups:
        grp_rates = [
            rates[nid]
            for nid in result.neuron_ids
            if result.neuron_groups.get(nid) == target_sparse_group
        ]
        analysis["group_sparsity"] = {
            "group": target_sparse_group,
            **compute_population_sparsity(grp_rates),
        }

    pref_grp = preferred_group or ("T4_R" if "T4_R" in groups and "T4_L" in groups else None)
    null_grp = null_group or ("T4_L" if "T4_R" in groups and "T4_L" in groups else None)
    if pref_grp and null_grp and pref_grp in groups and null_grp in groups:
        pref_spikes = int(groups[pref_grp]["total_spikes"])
        null_spikes = int(groups[null_grp]["total_spikes"])
        analysis["directional_selectivity"] = {
            "preferred_group": pref_grp,
            "null_group": null_grp,
            "preferred_spikes": pref_spikes,
            "null_spikes": null_spikes,
            "dsi": compute_directional_selectivity(pref_spikes, null_spikes),
        }

    return analysis


def render_json_report(analysis: dict[str, Any], indent: int = 2) -> str:
    """Serialize analysis metrics to formatted JSON."""
    return json.dumps(analysis, indent=indent) + "\n"


def render_markdown_report(analysis: dict[str, Any]) -> str:
    """Render a concise Markdown summary report from simulation analysis."""
    lines = [
        f"# Simulation Report: `{analysis['connectome_name']}`",
        "",
        "## Overview",
        f"- **Duration:** {analysis['duration_ms']} ms (`dt = {analysis['dt_ms']} ms`, `seed = {analysis['seed']}`)",
        f"- **Neurons:** {analysis['neuron_count']} | **Total Spikes:** {analysis['total_spikes']}",
        f"- **Mean Firing Rate:** {analysis['mean_firing_rate_hz']} Hz",
        (
            f"- **Population Sparsity:** active fraction = "
            f"{analysis['population_sparsity']['active_fraction']}, "
            f"Treves-Rolls = {analysis['population_sparsity']['treves_rolls_sparsity']}"
        ),
        f"- **Mean ISI CV:** {analysis['mean_isi_cv']} | **Synchrony Index:** {analysis['synchrony_index']}",
    ]

    if "group_sparsity" in analysis:
        gs = analysis["group_sparsity"]
        lines.append(
            f"- **{gs['group']} Sparsity:** active fraction = {gs['active_fraction']}, "
            f"Treves-Rolls = {gs['treves_rolls_sparsity']}"
        )
    if "directional_selectivity" in analysis:
        ds = analysis["directional_selectivity"]
        lines.append(
            f"- **Directional Selectivity ({ds['preferred_group']} vs {ds['null_group']}):** "
            f"DSI = {ds['dsi']} ({ds['preferred_spikes']} vs {ds['null_spikes']} spikes)"
        )

    lines.extend([
        "",
        "## Group Activity",
        "| Group | Neurons | Active | Total Spikes | Mean Rate (Hz) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for grp, stats in analysis["groups"].items():
        lines.append(
            f"| {grp} | {stats['neuron_count']} | {stats['active_neurons']} | "
            f"{stats['total_spikes']} | {stats['mean_rate_hz']} |"
        )
    lines.append("")
    return "\n".join(lines)
