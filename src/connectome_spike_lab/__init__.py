"""connectome-spike-lab: Deterministic Drosophila spiking microcircuit simulator."""

from connectome_spike_lab.connectome import MicroConnectome, NeuronSpec, SynapseSpec
from connectome_spike_lab.metrics import (
    analyze_simulation,
    compute_directional_selectivity,
    compute_firing_rates,
    compute_group_firing_rates,
    compute_isi_cv,
    compute_population_sparsity,
    compute_synchrony_index,
    render_json_report,
    render_markdown_report,
)
from connectome_spike_lab.neurons import (
    IZHIKEVICH_CHATTERING,
    IZHIKEVICH_FAST_SPIKING,
    IZHIKEVICH_REGULAR_SPIKING,
    IzhikevichParams,
    IzhikevichState,
    LIFParams,
    LIFState,
    izhikevich_preset,
    step_izhikevich,
    step_lif,
)
from connectome_spike_lab.presets import (
    PRESET_CATALOG,
    build_olfactory_mushroom_body,
    build_optomotor_motion_detector,
    list_presets,
    load_preset,
    olfactory_default_stimuli,
    optomotor_wave_stimuli,
)
from connectome_spike_lab.simulator import (
    BackgroundNoiseConfig,
    PulseTrainStimulus,
    SimulationConfig,
    SimulationResult,
    SpikingSimulator,
    StepStimulus,
    TravelingWaveStimulus,
)
from connectome_spike_lab.svg_plot import render_membrane_trace_svg, render_spike_raster_svg

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BackgroundNoiseConfig",
    "IZHIKEVICH_CHATTERING",
    "IZHIKEVICH_FAST_SPIKING",
    "IZHIKEVICH_REGULAR_SPIKING",
    "IzhikevichParams",
    "IzhikevichState",
    "LIFParams",
    "LIFState",
    "MicroConnectome",
    "NeuronSpec",
    "PRESET_CATALOG",
    "PulseTrainStimulus",
    "SimulationConfig",
    "SimulationResult",
    "SpikingSimulator",
    "StepStimulus",
    "SynapseSpec",
    "TravelingWaveStimulus",
    "analyze_simulation",
    "build_olfactory_mushroom_body",
    "build_optomotor_motion_detector",
    "compute_directional_selectivity",
    "compute_firing_rates",
    "compute_group_firing_rates",
    "compute_isi_cv",
    "compute_population_sparsity",
    "compute_synchrony_index",
    "izhikevich_preset",
    "list_presets",
    "load_preset",
    "olfactory_default_stimuli",
    "optomotor_wave_stimuli",
    "render_json_report",
    "render_markdown_report",
    "render_membrane_trace_svg",
    "render_spike_raster_svg",
    "step_izhikevich",
    "step_lif",
]
