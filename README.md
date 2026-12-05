# connectome-spike-lab

A lightweight, deterministic spiking neural network and micro-connectome simulator inspired by *Drosophila* sensorimotor circuits, featuring pure-stdlib SVG raster/trace plotting and CLI analysis.

## Highlights

- **Zero Runtime Dependencies:** Built strictly on the Python 3.10+ standard library (`math`, `random`, `json`, `argparse`, `xml`). No NumPy, SciPy, Matplotlib, or compiled extensions required.
- **Canonical *Drosophila* Microcircuit Presets:**
  - **`olfactory` (Mushroom Body):** `ORN -> PN -> KC <-> APL -> MBON` sparse-coding architecture demonstrating global GABAergic feedback inhibition (APL) and Kenyon Cell population sparseness.
  - **`optomotor` (Optic Lobe EMD):** `L1 -> Tm3 (fast) / Mi1 (delayed) -> T4_R / T4_L -> LPTC` elementary motion detector combining Hassenstein-Reichardt preferred-direction coincidence with Barlow-Levick null-direction suppression.
- **Validated Spiking Neuron Models:**
  - **Leaky Integrate-and-Fire (LIF):** Exact exponential membrane decay with hard refractory-period enforcement.
  - **Izhikevich 2D Quadratic Model:** Two-half-step integration with canonical `regular_spiking`, `fast_spiking`, and `chattering` presets.
- **Strict Graph Validation:** Rejects unknown presynaptic/postsynaptic neuron IDs, duplicate IDs, non-finite weights (`NaN`/`Inf`), invalid delays (`delay_steps < 1`), and invalid membrane parameters (`v_thresh <= v_reset`, `tau_m <= 0`, `dt_ms <= 0`).
- **Publication-Clean Pure-SVG Plotting:** Generates well-formed XML spike raster plots and multi-neuron membrane potential traces with group color coding.

## Installation

```bash
pip install -e ".[dev]"
```

## CLI Quickstart

```bash
# List available Drosophila microcircuit presets
connectome-lab list

# Validate a connectome JSON specification
connectome-lab validate examples/olfactory_circuit.json

# Simulate the olfactory mushroom body and export SVG raster, traces, JSON, and Markdown
connectome-lab simulate \
  --preset olfactory \
  --duration-ms 200 \
  --dt-ms 0.5 \
  --seed 42 \
  --svg olfactory_raster.svg \
  --trace-svg olfactory_traces.svg \
  --json-out olfactory_metrics.json \
  --report olfactory_summary.md

# Simulate the optomotor motion detector with a rightward or leftward moving bar
connectome-lab simulate --preset optomotor --direction right --duration-ms 200 --svg optomotor_right.svg
connectome-lab simulate --preset optomotor --direction left  --duration-ms 200 --svg optomotor_left.svg
```

## Python API Example

```python
from pathlib import Path
from connectome_spike_lab import (
    SimulationConfig,
    SpikingSimulator,
    analyze_simulation,
    build_olfactory_mushroom_body,
    olfactory_default_stimuli,
    render_membrane_trace_svg,
    render_spike_raster_svg,
)

connectome = build_olfactory_mushroom_body(apl_weight=-6.0, seed=42)
simulator = SpikingSimulator(connectome)
result = simulator.run(
    config=SimulationConfig(duration_ms=200.0, dt_ms=0.5, seed=42, record_voltage=True),
    stimuli=olfactory_default_stimuli(),
)

analysis = analyze_simulation(result)
print("Total spikes:", analysis["total_spikes"])
print("KC sparsity (Treves-Rolls):", analysis["group_sparsity"]["treves_rolls_sparsity"])

Path("raster.svg").write_text(render_spike_raster_svg(result), encoding="utf-8")
Path("traces.svg").write_text(
    render_membrane_trace_svg(result, neuron_ids=["ORN_0", "PN_0", "KC_00", "APL_0"]),
    encoding="utf-8",
)
```

## Metrics Reported

- **Per-Neuron & Per-Group Firing Rates (Hz)**
- **Population Sparsity:** Active neuron fraction and Treves-Rolls (1991) sparseness index
- **ISI CV:** Inter-spike interval coefficient of variation
- **Synchrony Index:** Mean pairwise zero-lag Pearson correlation of binned spike trains
- **Directional Selectivity Index (DSI):** `(R_pref - R_null) / (R_pref + R_null)` for motion-selective T4 populations

## Testing

```bash
pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).
