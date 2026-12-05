"""Tests for metrics, SVG XML validity, and CLI subcommands."""

from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from connectome_spike_lab.cli import main as cli_main
from connectome_spike_lab.metrics import (
    analyze_simulation,
    compute_directional_selectivity,
    compute_population_sparsity,
    render_markdown_report,
)
from connectome_spike_lab.presets import load_preset
from connectome_spike_lab.simulator import SimulationConfig, SpikingSimulator
from connectome_spike_lab.svg_plot import render_membrane_trace_svg, render_spike_raster_svg


def test_metrics_edge_cases_and_formulas() -> None:
    assert compute_directional_selectivity(10, 0) == 1.0
    assert compute_directional_selectivity(0, 10) == -1.0
    assert compute_directional_selectivity(5, 5) == 0.0
    assert compute_directional_selectivity(0, 0) == 0.0

    uniform = compute_population_sparsity([10.0, 10.0, 10.0, 10.0])
    assert uniform["active_fraction"] == 1.0
    assert uniform["treves_rolls_sparsity"] == 0.0

    sparse = compute_population_sparsity([20.0, 0.0, 0.0, 0.0])
    assert sparse["active_fraction"] == 0.25
    assert sparse["treves_rolls_sparsity"] == 0.75


def test_svg_raster_and_trace_are_valid_xml() -> None:
    conn, stim = load_preset("olfactory", seed=42)
    res = SpikingSimulator(conn).run(
        SimulationConfig(duration_ms=150.0, dt_ms=0.5, seed=42, record_voltage=True),
        stim,
    )

    raster_xml = render_spike_raster_svg(res, title="Olfactory <Test & Check>")
    root_raster = ET.fromstring(raster_xml)
    assert root_raster.tag.endswith("svg")
    lines = root_raster.findall(".//{http://www.w3.org/2000/svg}line")
    assert len(lines) > 20

    trace_xml = render_membrane_trace_svg(res, neuron_ids=["ORN_0", "PN_0", "KC_00", "APL_0"])
    root_trace = ET.fromstring(trace_xml)
    assert root_trace.tag.endswith("svg")
    polylines = root_trace.findall(".//{http://www.w3.org/2000/svg}polyline")
    assert len(polylines) == 4

    with pytest.raises(ValueError, match="Unknown neuron_ids"):
        render_membrane_trace_svg(res, neuron_ids=["DOES_NOT_EXIST"])


def test_markdown_report_contains_key_sections() -> None:
    conn, stim = load_preset("optomotor", direction="right")
    res = SpikingSimulator(conn).run(SimulationConfig(duration_ms=160.0, dt_ms=0.5), stim)
    md = render_markdown_report(analyze_simulation(res))
    assert "# Simulation Report: `optomotor_motion_detector`" in md
    assert "Directional Selectivity" in md
    assert "| Group | Neurons | Active | Total Spikes | Mean Rate (Hz) |" in md


def test_cli_list_validate_and_simulate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["list"]) == 0
    out_list = capsys.readouterr().out
    assert "olfactory" in out_list and "optomotor" in out_list

    example_json = Path(__file__).resolve().parent.parent / "examples" / "olfactory_circuit.json"
    assert cli_main(["validate", str(example_json)]) == 0
    assert "VALID connectome" in capsys.readouterr().out

    bad_json = tmp_path / "bad.json"
    bad_json.write_text(
        json.dumps({"name": "bad", "neurons": [{"neuron_id": "A", "group": "G"}], "synapses": [{"pre": "A", "post": "NOPE", "weight": 1.0, "delay_steps": 1}]}),
        encoding="utf-8",
    )
    assert cli_main(["validate", str(bad_json)]) == 1
    assert "Validation failed" in capsys.readouterr().err

    svg_out = tmp_path / "raster.svg"
    trace_out = tmp_path / "trace.svg"
    json_out = tmp_path / "metrics.json"
    report_out = tmp_path / "summary.md"

    rc = cli_main([
        "simulate",
        "--preset",
        "olfactory",
        "--duration-ms",
        "120",
        "--dt-ms",
        "0.5",
        "--seed",
        "42",
        "--svg",
        str(svg_out),
        "--trace-svg",
        str(trace_out),
        "--json-out",
        str(json_out),
        "--report",
        str(report_out),
    ])
    assert rc == 0
    assert ET.fromstring(svg_out.read_text(encoding="utf-8")).tag.endswith("svg")
    assert ET.fromstring(trace_out.read_text(encoding="utf-8")).tag.endswith("svg")
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed["connectome_name"] == "olfactory_mushroom_body"
    assert parsed["total_spikes"] > 0
    assert report_out.is_file()
