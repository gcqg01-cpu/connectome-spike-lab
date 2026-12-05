"""Tests for LIF and Izhikevich spiking neuron dynamics and invariants."""

from __future__ import annotations

import math

import pytest

from connectome_spike_lab.neurons import (
    IZHIKEVICH_CHATTERING,
    IZHIKEVICH_FAST_SPIKING,
    IZHIKEVICH_REGULAR_SPIKING,
    IzhikevichParams,
    LIFParams,
    init_izhikevich_state,
    init_lif_state,
    izhikevich_preset,
    step_izhikevich,
    step_lif,
    validate_dt,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau_m": 0.0},
        {"tau_m": -5.0},
        {"tau_m": float("nan")},
        {"r_m": 0.0},
        {"r_m": -1.0},
        {"v_thresh": -70.0, "v_reset": -70.0},
        {"v_thresh": -75.0, "v_reset": -70.0},
        {"v_rest": -50.0, "v_thresh": -55.0},
        {"refractory_ms": -0.1},
        {"v_rest": float("inf")},
    ],
)
def test_lif_invalid_params_raise_value_error(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        LIFParams(**kwargs)


@pytest.mark.parametrize("bad_dt", [0.0, -0.5, float("nan"), float("inf")])
def test_invalid_dt_raises_value_error(bad_dt: float) -> None:
    with pytest.raises(ValueError):
        validate_dt(bad_dt)
    params = LIFParams()
    state = init_lif_state(params)
    with pytest.raises(ValueError):
        step_lif(state, params, 5.0, bad_dt)


@pytest.mark.parametrize("refractory_ms,dt_ms", [(2.0, 0.5), (3.3, 0.5), (5.0, 0.25)])
def test_lif_refractory_period_invariant_under_extreme_current(
    refractory_ms: float,
    dt_ms: float,
) -> None:
    """Negative counter-test: extreme current must never violate refractory_ms."""
    params = LIFParams(refractory_ms=refractory_ms)
    state = init_lif_state(params)
    spike_times: list[float] = []
    n_steps = int(100.0 / dt_ms)

    for step in range(n_steps):
        t_ms = step * dt_ms
        state, spiked = step_lif(state, params, i_total=1e4, dt_ms=dt_ms)
        if spiked:
            spike_times.append(t_ms)

    assert len(spike_times) >= 5
    for prev_t, next_t in zip(spike_times, spike_times[1:]):
        isi = next_t - prev_t
        assert isi >= refractory_ms - 1e-9, f"ISI {isi} violated refractory {refractory_ms}"


def test_lif_subthreshold_does_not_fire() -> None:
    params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-55.0, tau_m=15.0, r_m=10.0)
    state = init_lif_state(params)
    for _ in range(200):
        state, spiked = step_lif(state, params, i_total=1.0, dt_ms=0.5)
        assert not spiked
    assert math.isclose(state.v, -60.0, abs_tol=0.1)


def test_izhikevich_presets_and_refractory_guard() -> None:
    assert izhikevich_preset("regular_spiking") == IZHIKEVICH_REGULAR_SPIKING
    assert izhikevich_preset("fast_spiking") == IZHIKEVICH_FAST_SPIKING
    assert izhikevich_preset("chattering") == IZHIKEVICH_CHATTERING

    with pytest.raises(ValueError):
        izhikevich_preset("nonexistent_model")

    with pytest.raises(ValueError):
        IzhikevichParams(c=-50.0, v_peak=-60.0)
    with pytest.raises(ValueError):
        IzhikevichParams(refractory_ms=-1.0)

    params = IzhikevichParams(a=0.1, b=0.2, c=-65.0, d=2.0, refractory_ms=4.0)
    state = init_izhikevich_state(params)
    spikes: list[float] = []
    for step in range(400):
        t_ms = step * 0.5
        state, spiked = step_izhikevich(state, params, i_total=500.0, dt_ms=0.5)
        if spiked:
            spikes.append(t_ms)

    assert len(spikes) >= 5
    for prev_t, next_t in zip(spikes, spikes[1:]):
        assert (next_t - prev_t) >= 4.0 - 1e-9
