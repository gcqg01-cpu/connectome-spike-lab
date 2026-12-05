"""Discrete-time spiking network simulator with synaptic delay queues."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any

from connectome_spike_lab.connectome import MicroConnectome, SynapseSpec
from connectome_spike_lab.neurons import (
    IzhikevichParams,
    IzhikevichState,
    LIFParams,
    LIFState,
    NeuronState,
    init_izhikevich_state,
    init_lif_state,
    step_izhikevich,
    step_lif,
    validate_dt,
)


@dataclass(frozen=True)
class StepStimulus:
    """Constant external current injected into target neurons during [start_ms, end_ms)."""

    targets: tuple[str, ...]
    start_ms: float
    end_ms: float
    amplitude: float

    def current_at(self, neuron_id: str, time_ms: float) -> float:
        if neuron_id in self.targets and self.start_ms <= time_ms < self.end_ms:
            return self.amplitude
        return 0.0


@dataclass(frozen=True)
class PulseTrainStimulus:
    """Repeated square current pulses injected into target neurons."""

    targets: tuple[str, ...]
    start_ms: float
    pulse_width_ms: float
    period_ms: float
    count: int
    amplitude: float

    def current_at(self, neuron_id: str, time_ms: float) -> float:
        if neuron_id not in self.targets or time_ms < self.start_ms:
            return 0.0
        elapsed = time_ms - self.start_ms
        idx = int(elapsed // self.period_ms)
        if idx >= self.count:
            return 0.0
        in_period = elapsed - idx * self.period_ms
        return self.amplitude if in_period < self.pulse_width_ms else 0.0


@dataclass(frozen=True)
class TravelingWaveStimulus:
    """Moving bar wave sweeping sequentially across ordered target neurons."""

    ordered_targets: tuple[str, ...]
    start_ms: float
    step_delay_ms: float
    pulse_width_ms: float
    amplitude: float
    repeats: int = 1
    repeat_interval_ms: float = 60.0

    def current_at(self, neuron_id: str, time_ms: float) -> float:
        try:
            col = self.ordered_targets.index(neuron_id)
        except ValueError:
            return 0.0
        for rep in range(self.repeats):
            onset = self.start_ms + rep * self.repeat_interval_ms + col * self.step_delay_ms
            if onset <= time_ms < onset + self.pulse_width_ms:
                return self.amplitude
        return 0.0


Stimulus = StepStimulus | PulseTrainStimulus | TravelingWaveStimulus


@dataclass(frozen=True)
class BackgroundNoiseConfig:
    """Deterministic seeded Poisson-like background synaptic drive."""

    rate_hz: float = 0.0
    amplitude: float = 0.0
    targets: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.rate_hz) or self.rate_hz < 0.0:
            raise ValueError(f"noise rate_hz must be finite and >= 0, got {self.rate_hz}")
        if not math.isfinite(self.amplitude):
            raise ValueError(f"noise amplitude must be finite, got {self.amplitude}")


@dataclass(frozen=True)
class SimulationConfig:
    """Configuration for a deterministic discrete-time simulation run."""

    duration_ms: float = 200.0
    dt_ms: float = 0.5
    seed: int = 42
    tau_syn_ms: float = 4.0
    record_voltage: bool = True
    noise: BackgroundNoiseConfig | None = None

    def __post_init__(self) -> None:
        validate_dt(self.dt_ms)
        if not math.isfinite(self.duration_ms) or self.duration_ms <= 0.0:
            raise ValueError(f"duration_ms must be finite and > 0, got {self.duration_ms}")
        if not math.isfinite(self.tau_syn_ms) or self.tau_syn_ms <= 0.0:
            raise ValueError(f"tau_syn_ms must be finite and > 0, got {self.tau_syn_ms}")


@dataclass(frozen=True)
class SimulationResult:
    """Recorded output of a spiking network simulation."""

    connectome_name: str
    duration_ms: float
    dt_ms: float
    seed: int
    neuron_ids: tuple[str, ...]
    neuron_groups: dict[str, str]
    spike_times: dict[str, list[float]]
    voltage_traces: dict[str, list[float]] = field(default_factory=dict)
    time_axis: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_spikes(self) -> int:
        return sum(len(times) for times in self.spike_times.values())


class SpikingSimulator:
    """Deterministic simulator for MicroConnectome circuits."""

    def __init__(self, connectome: MicroConnectome) -> None:
        self.connectome = connectome
        self._outgoing: dict[str, list[SynapseSpec]] = {
            n.neuron_id: [] for n in connectome.neurons
        }
        for syn in connectome.synapses:
            self._outgoing[syn.pre].append(syn)

    def run(
        self,
        config: SimulationConfig | None = None,
        stimuli: list[Stimulus] | None = None,
    ) -> SimulationResult:
        cfg = config or SimulationConfig()
        stim_list = list(stimuli or [])
        rng = random.Random(cfg.seed)

        n_steps = int(round(cfg.duration_ms / cfg.dt_ms))
        if n_steps <= 0:
            raise ValueError("Simulation must have at least 1 time step")

        syn_decay = math.exp(-cfg.dt_ms / cfg.tau_syn_ms)
        noise = cfg.noise
        noise_prob = (noise.rate_hz * cfg.dt_ms / 1000.0) if noise and noise.rate_hz > 0 else 0.0
        noise_targets = (
            set(noise.targets)
            if noise and noise.targets is not None
            else set(self.connectome.neuron_ids)
        )

        states: dict[str, NeuronState] = {}
        for spec in self.connectome.neurons:
            if spec.model == "lif":
                assert isinstance(spec.params, LIFParams)
                states[spec.neuron_id] = init_lif_state(spec.params)
            else:
                assert isinstance(spec.params, IzhikevichParams)
                states[spec.neuron_id] = init_izhikevich_state(spec.params)

        syn_currents: dict[str, float] = {n.neuron_id: 0.0 for n in self.connectome.neurons}
        delay_queue: dict[int, list[tuple[str, float]]] = {}
        spike_times: dict[str, list[float]] = {n.neuron_id: [] for n in self.connectome.neurons}
        voltage_traces: dict[str, list[float]] = (
            {n.neuron_id: [] for n in self.connectome.neurons} if cfg.record_voltage else {}
        )
        time_axis: list[float] = []

        for step_idx in range(n_steps):
            time_ms = round(step_idx * cfg.dt_ms, 9)
            time_axis.append(time_ms)

            # Decay synaptic currents and deliver delayed synaptic events due at this step.
            for nid in syn_currents:
                syn_currents[nid] *= syn_decay
            arrivals = delay_queue.pop(step_idx, None)
            if arrivals:
                for post_id, weight in arrivals:
                    syn_currents[post_id] += weight

            fired_this_step: list[str] = []
            for spec in self.connectome.neurons:
                nid = spec.neuron_id
                i_ext = sum(stim.current_at(nid, time_ms) for stim in stim_list)
                if noise and noise_prob > 0.0 and nid in noise_targets:
                    if rng.random() < noise_prob:
                        i_ext += noise.amplitude
                i_total = syn_currents[nid] + i_ext

                if spec.model == "lif":
                    assert isinstance(spec.params, LIFParams)
                    state_lif = states[nid]
                    assert isinstance(state_lif, LIFState)
                    next_state, spiked = step_lif(state_lif, spec.params, i_total, cfg.dt_ms)
                    states[nid] = next_state
                    v_record = spec.params.v_thresh if spiked else next_state.v
                else:
                    assert isinstance(spec.params, IzhikevichParams)
                    state_izh = states[nid]
                    assert isinstance(state_izh, IzhikevichState)
                    next_state, spiked = step_izhikevich(state_izh, spec.params, i_total, cfg.dt_ms)
                    states[nid] = next_state
                    v_record = spec.params.v_peak if spiked else next_state.v

                if cfg.record_voltage:
                    voltage_traces[nid].append(round(v_record, 4))
                if spiked:
                    spike_times[nid].append(time_ms)
                    fired_this_step.append(nid)

            for pre_id in fired_this_step:
                for syn in self._outgoing[pre_id]:
                    target_step = step_idx + syn.delay_steps
                    if target_step < n_steps:
                        delay_queue.setdefault(target_step, []).append((syn.post, syn.weight))

        return SimulationResult(
            connectome_name=self.connectome.name,
            duration_ms=cfg.duration_ms,
            dt_ms=cfg.dt_ms,
            seed=cfg.seed,
            neuron_ids=tuple(self.connectome.neuron_ids),
            neuron_groups={n.neuron_id: n.group for n in self.connectome.neurons},
            spike_times=spike_times,
            voltage_traces=voltage_traces,
            time_axis=time_axis,
            metadata=dict(self.connectome.metadata),
        )
