"""Command-line interface for connectome-spike-lab."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from connectome_spike_lab.connectome import MicroConnectome
from connectome_spike_lab.metrics import (
    analyze_simulation,
    render_json_report,
    render_markdown_report,
)
from connectome_spike_lab.presets import list_presets, load_preset
from connectome_spike_lab.simulator import SimulationConfig, SpikingSimulator
from connectome_spike_lab.svg_plot import render_membrane_trace_svg, render_spike_raster_svg


def _cmd_list() -> int:
    print("Available Drosophila microcircuit presets:")
    for info in list_presets():
        print(f"  - {info.key:<10} {info.title}")
        print(f"               {info.summary}")
    return 0


def _cmd_validate(path_str: str) -> int:
    path = Path(path_str)
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1
    try:
        connectome = MicroConnectome.from_json(path)
    except ValueError as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 1

    summary = connectome.summary()
    print(
        f"VALID connectome '{summary['name']}': "
        f"{summary['neuron_count']} neurons, {summary['synapse_count']} synapses "
        f"({summary['excitatory_synapses']} exc / {summary['inhibitory_synapses']} inh)"
    )
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    try:
        connectome, stimuli = load_preset(
            args.preset,
            seed=args.seed,
            direction=args.direction,
        )
        config = SimulationConfig(
            duration_ms=args.duration_ms,
            dt_ms=args.dt_ms,
            seed=args.seed,
            record_voltage=bool(args.trace_svg),
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    simulator = SpikingSimulator(connectome)
    result = simulator.run(config=config, stimuli=stimuli)
    analysis = analyze_simulation(result)

    if args.svg:
        svg_path = Path(args.svg)
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(render_spike_raster_svg(result), encoding="utf-8")

    if args.trace_svg:
        trace_path = Path(args.trace_svg)
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(render_membrane_trace_svg(result), encoding="utf-8")

    if args.json_out:
        json_path = Path(args.json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(render_json_report(analysis), encoding="utf-8")

    report_md = render_markdown_report(analysis)
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")

    print(report_md, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="connectome-lab",
        description="Deterministic Drosophila micro-connectome spiking simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List built-in microcircuit presets.")

    sim = sub.add_parser("simulate", help="Run a preset microcircuit simulation.")
    sim.add_argument(
        "--preset",
        required=True,
        choices=["olfactory", "optomotor"],
        help="Microcircuit preset to simulate.",
    )
    sim.add_argument(
        "--direction",
        default="right",
        choices=["right", "left"],
        help="Moving bar wave direction for the optomotor preset (default: right).",
    )
    sim.add_argument("--duration-ms", type=float, default=200.0, help="Simulation duration in ms.")
    sim.add_argument("--dt-ms", type=float, default=0.5, help="Integration time step in ms.")
    sim.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    sim.add_argument("--svg", type=str, default=None, help="Output path for SVG spike raster plot.")
    sim.add_argument("--trace-svg", type=str, default=None, help="Output path for SVG voltage traces.")
    sim.add_argument("--json-out", type=str, default=None, help="Output path for JSON metrics report.")
    sim.add_argument("--report", type=str, default=None, help="Output path for Markdown summary report.")

    val = sub.add_parser("validate", help="Validate a JSON micro-connectome file.")
    val.add_argument("connectome_json", help="Path to connectome JSON file.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list()
    if args.command == "validate":
        return _cmd_validate(args.connectome_json)
    if args.command == "simulate":
        return _cmd_simulate(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
