"""Tests for Drosophila microcircuit presets and deterministic SpikingSimulator."""

from __future__ import annotations

import pytest

from connectome_spike_lab.connectome import MicroConnectome, NeuronSpec, SynapseSpec
from connectome_spike_lab.metrics import analyze_simulation
from connectome_spike_lab.neurons import IZHIKEVICH_REGULAR_SPIKING, LIFParams
from connectome_spike_lab.presets import (
    build_olfactory_mushroom_body,
    build_optomotor_motion_detector,
    olfactory_default_stimuli,
    optomotor_wave_stimuli,
)
from connectome_spike_lab.simulator import (
    BackgroundNoiseConfig,
    PulseTrainStimulus,
    SimulationConfig,
    SpikingSimulator,
    StepStimulus,
)


def test_olfactory_apl_inhibitory_feedback_strictly_reduces_kc_spikes() -> None:
    """Inhibitory feedback invariant: stronger APL inhibition reduces KC spikes & raises sparsity."""
    cfg = SimulationConfig(duration_ms=200.0, dt_ms=0.5, seed=42, record_voltage=False)
    stim = olfactory_default_stimuli()

    kc_spikes_by_weight: list[int] = []
    tr_sparsity_by_weight: list[float] = []
    for weight in (0.0, -2.0, -6.0, -14.0):
        conn = build_olfactory_mushroom_body(apl_weight=weight, seed=42)
        res = SpikingSimulator(conn).run(cfg, stim)
        analysis = analyze_simulation(res)
        kc_spikes_by_weight.append(int(analysis["groups"]["KC"]["total_spikes"]))
        tr_sparsity_by_weight.append(float(analysis["group_sparsity"]["treves_rolls_sparsity"]))

    assert kc_spikes_by_weight[0] > kc_spikes_by_weight[1] > kc_spikes_by_weight[2] > kc_spikes_by_weight[3] > 0
    assert tr_sparsity_by_weight[2] > tr_sparsity_by_weight[0]


def test_optomotor_directional_selectivity_right_vs_left() -> None:
    """Preferred-direction moving bar evokes strongly higher T4/LPTC response than null direction."""
    conn = build_optomotor_motion_detector()
    cfg = SimulationConfig(duration_ms=200.0, dt_ms=0.5, seed=42, record_voltage=False)

    res_right = SpikingSimulator(conn).run(cfg, optomotor_wave_stimuli(direction="right"))
    an_right = analyze_simulation(res_right)
    ds_right = an_right["directional_selectivity"]
    assert ds_right["preferred_spikes"] > ds_right["null_spikes"]
    assert ds_right["dsi"] > 0.8
    assert len(res_right.spike_times["LPTC_Right"]) > len(res_right.spike_times["LPTC_Left"])

    res_left = SpikingSimulator(conn).run(cfg, optomotor_wave_stimuli(direction="left"))
    an_left = analyze_simulation(res_left)
    ds_left = an_left["directional_selectivity"]
    assert ds_left["null_spikes"] > ds_left["preferred_spikes"]
    assert ds_left["dsi"] < -0.8
    assert len(res_left.spike_times["LPTC_Left"]) > len(res_left.spike_times["LPTC_Right"])


def test_deterministic_reproducibility_with_background_noise() -> None:
    """Identical seeds yield bit-identical spike trains, voltage traces, and metrics."""
    conn = build_olfactory_mushroom_body(seed=11)
    stim = olfactory_default_stimuli()
    cfg_a = SimulationConfig(
        duration_ms=140.0,
        dt_ms=0.5,
        seed=1234,
        record_voltage=True,
        noise=BackgroundNoiseConfig(rate_hz=80.0, amplitude=2.2),
    )
    cfg_b = SimulationConfig(
        duration_ms=140.0,
        dt_ms=0.5,
        seed=1234,
        record_voltage=True,
        noise=BackgroundNoiseConfig(rate_hz=80.0, amplitude=2.2),
    )
    cfg_other = SimulationConfig(
        duration_ms=140.0,
        dt_ms=0.5,
        seed=9999,
        record_voltage=True,
        noise=BackgroundNoiseConfig(rate_hz=80.0, amplitude=2.2),
    )

    res_a = SpikingSimulator(conn).run(cfg_a, stim)
    res_b = SpikingSimulator(conn).run(cfg_b, stim)
    res_other = SpikingSimulator(conn).run(cfg_other, stim)

    assert res_a.spike_times == res_b.spike_times
    assert res_a.voltage_traces == res_b.voltage_traces
    assert analyze_simulation(res_a) == analyze_simulation(res_b)
    assert res_a.spike_times != res_other.spike_times


def test_izhikevich_synaptic_delay_network() -> None:
    """Verify Izhikevich neurons work seamlessly inside MicroConnectome with conduction delays."""
    n_pre = NeuronSpec("PRE", "INPUT", "izhikevich", IZHIKEVICH_REGULAR_SPIKING)
    n_post = NeuronSpec("POST", "OUTPUT", "lif", LIFParams(tau_m=10.0, v_thresh=-55.0))
    conn = MicroConnectome(
        name="izh_to_lif",
        description="Mixed Izhikevich-to-LIF delayed synapse",
        neurons=(n_pre, n_post),
        synapses=(SynapseSpec("PRE", "POST", weight=12.0, delay_steps=6),),
    )
    cfg = SimulationConfig(duration_ms=100.0, dt_ms=0.5, seed=1, record_voltage=True)
    stim = [StepStimulus(targets=("PRE",), start_ms=5.0, end_ms=90.0, amplitude=14.0)]
    res = SpikingSimulator(conn).run(cfg, stim)

    assert len(res.spike_times["PRE"]) >= 2
    assert len(res.spike_times["POST"]) >= 1
    # First POST spike must arrive strictly after PRE spike + delay_steps * dt_ms (3.0 ms).
    assert res.spike_times["POST"][0] >= res.spike_times["PRE"][0] + 3.0 - 1e-9


def test_pulse_train_and_invalid_sim_config() -> None:
    n0 = NeuronSpec("N0", "G", "lif", LIFParams())
    conn = MicroConnectome("single", "desc", (n0,), ())
    stim = [PulseTrainStimulus(targets=("N0",), start_ms=10.0, pulse_width_ms=10.0, period_ms=25.0, count=3, amplitude=4.0)]
    res = SpikingSimulator(conn).run(SimulationConfig(duration_ms=100.0, dt_ms=0.5), stim)
    assert len(res.spike_times["N0"]) >= 3

    with pytest.raises(ValueError):
        SimulationConfig(duration_ms=0.0)
    with pytest.raises(ValueError):
        SimulationConfig(dt_ms=-0.2)
    with pytest.raises(ValueError):
        BackgroundNoiseConfig(rate_hz=-5.0)
