"""Tests for MicroConnectome validation and JSON serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from connectome_spike_lab.connectome import MicroConnectome, NeuronSpec, SynapseSpec
from connectome_spike_lab.neurons import IZHIKEVICH_FAST_SPIKING, LIFParams
from connectome_spike_lab.presets import build_olfactory_mushroom_body


def test_connectome_json_roundtrip(tmp_path: Path) -> None:
    original = build_olfactory_mushroom_body(seed=7)
    out_file = tmp_path / "circuit.json"
    original.to_json(out_file)
    loaded = MicroConnectome.from_json(out_file)

    assert loaded.name == original.name
    assert len(loaded.neurons) == len(original.neurons)
    assert len(loaded.synapses) == len(original.synapses)
    assert loaded.neuron_ids == original.neuron_ids
    assert loaded.summary() == original.summary()


def test_connectome_rejects_unknown_pre_and_post_ids() -> None:
    n0 = NeuronSpec("N0", "G0", "lif", LIFParams())
    with pytest.raises(ValueError, match="unknown pre"):
        MicroConnectome("bad", "desc", (n0,), (SynapseSpec("MISSING", "N0", 1.0, 1),))
    with pytest.raises(ValueError, match="unknown post"):
        MicroConnectome("bad", "desc", (n0,), (SynapseSpec("N0", "MISSING", 1.0, 1),))


def test_connectome_rejects_duplicate_neuron_ids() -> None:
    n0 = NeuronSpec("N0", "G0", "lif", LIFParams())
    n1 = NeuronSpec("N0", "G1", "lif", LIFParams())
    with pytest.raises(ValueError, match="Duplicate neuron_id"):
        MicroConnectome("dup", "desc", (n0, n1), ())


@pytest.mark.parametrize("bad_delay", [0, -1, -5, True, 1.5])
def test_synapse_rejects_invalid_delay_steps(bad_delay: object) -> None:
    with pytest.raises(ValueError):
        SynapseSpec("A", "B", weight=1.0, delay_steps=bad_delay)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf"), float("-inf"), True])
def test_synapse_rejects_non_finite_weight(bad_weight: object) -> None:
    with pytest.raises(ValueError):
        SynapseSpec("A", "B", weight=bad_weight, delay_steps=1)  # type: ignore[arg-type]


def test_neuron_spec_rejects_mismatched_model_and_params() -> None:
    with pytest.raises(ValueError):
        NeuronSpec("N0", "G0", model="lif", params=IZHIKEVICH_FAST_SPIKING)
    with pytest.raises(ValueError):
        NeuronSpec("N0", "G0", model="izhikevich", params=LIFParams())
    with pytest.raises(ValueError):
        NeuronSpec("N0", "G0", model="hodgkin_huxley", params=LIFParams())


def test_example_olfactory_json_is_valid() -> None:
    example_path = Path(__file__).resolve().parent.parent / "examples" / "olfactory_circuit.json"
    loaded = MicroConnectome.from_json(example_path)
    assert loaded.name == "olfactory_mushroom_body"
    assert len(loaded.neurons) == 35
    assert loaded.summary()["inhibitory_synapses"] == 20
