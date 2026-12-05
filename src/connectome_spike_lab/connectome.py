"""Micro-connectome graph specification and strict JSON serialization."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from connectome_spike_lab.neurons import IzhikevichParams, LIFParams, NeuronParams


VALID_MODELS = frozenset({"lif", "izhikevich"})


@dataclass(frozen=True)
class NeuronSpec:
    """Definition of a single neuron node in a micro-connectome."""

    neuron_id: str
    group: str
    model: str = "lif"
    params: NeuronParams = field(default_factory=LIFParams)
    role: str = "excitatory"
    position: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if not isinstance(self.neuron_id, str) or not self.neuron_id.strip():
            raise ValueError("neuron_id must be a non-empty string")
        if not isinstance(self.group, str) or not self.group.strip():
            raise ValueError(f"group for '{self.neuron_id}' must be a non-empty string")
        if self.model not in VALID_MODELS:
            raise ValueError(
                f"Unsupported neuron model '{self.model}' for '{self.neuron_id}'. "
                f"Expected one of {sorted(VALID_MODELS)}"
            )
        if self.model == "lif" and not isinstance(self.params, LIFParams):
            raise ValueError(f"Neuron '{self.neuron_id}' with model='lif' requires LIFParams")
        if self.model == "izhikevich" and not isinstance(self.params, IzhikevichParams):
            raise ValueError(
                f"Neuron '{self.neuron_id}' with model='izhikevich' requires IzhikevichParams"
            )
        if len(self.position) != 2 or not all(
            isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c)
            for c in self.position
        ):
            raise ValueError(f"Invalid position {self.position} for neuron '{self.neuron_id}'")

    def to_dict(self) -> dict[str, Any]:
        return {
            "neuron_id": self.neuron_id,
            "group": self.group,
            "model": self.model,
            "params": self.params.to_dict(),
            "role": self.role,
            "position": [float(self.position[0]), float(self.position[1])],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NeuronSpec:
        if "neuron_id" not in data or "group" not in data:
            raise ValueError("NeuronSpec requires 'neuron_id' and 'group'")
        model = str(data.get("model", "lif")).strip().lower()
        raw_params = data.get("params", {})
        if not isinstance(raw_params, dict):
            raise ValueError("NeuronSpec 'params' must be a JSON object")
        params: NeuronParams
        if model == "lif":
            params = LIFParams.from_dict(raw_params)
        elif model == "izhikevich":
            params = IzhikevichParams.from_dict(raw_params)
        else:
            raise ValueError(f"Unsupported neuron model '{model}'")
        pos_raw = data.get("position", [0.0, 0.0])
        if not isinstance(pos_raw, (list, tuple)) or len(pos_raw) != 2:
            raise ValueError(f"Neuron '{data['neuron_id']}' position must be a 2-element list")
        return cls(
            neuron_id=str(data["neuron_id"]),
            group=str(data["group"]),
            model=model,
            params=params,
            role=str(data.get("role", "excitatory")),
            position=(float(pos_raw[0]), float(pos_raw[1])),
        )


@dataclass(frozen=True)
class SynapseSpec:
    """Directed chemical synapse with signed weight and discrete conduction delay."""

    pre: str
    post: str
    weight: float
    delay_steps: int = 1
    neurotransmitter: str = "ACh"

    def __post_init__(self) -> None:
        if not isinstance(self.pre, str) or not self.pre.strip():
            raise ValueError("Synapse 'pre' neuron ID must be a non-empty string")
        if not isinstance(self.post, str) or not self.post.strip():
            raise ValueError("Synapse 'post' neuron ID must be a non-empty string")
        if isinstance(self.weight, bool) or not isinstance(self.weight, (int, float)):
            raise ValueError(f"Synapse weight must be a real number, got {type(self.weight).__name__}")
        if not math.isfinite(float(self.weight)):
            raise ValueError(f"Synapse weight ({self.pre}->{self.post}) must be finite, got {self.weight}")
        if isinstance(self.delay_steps, bool) or not isinstance(self.delay_steps, int):
            raise ValueError(f"delay_steps must be an integer, got {self.delay_steps!r}")
        if self.delay_steps < 1:
            raise ValueError(
                f"delay_steps ({self.pre}->{self.post}) must be >= 1, got {self.delay_steps}"
            )

    @property
    def is_inhibitory(self) -> bool:
        return self.weight < 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pre": self.pre,
            "post": self.post,
            "weight": float(self.weight),
            "delay_steps": self.delay_steps,
            "neurotransmitter": self.neurotransmitter,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SynapseSpec:
        for required in ("pre", "post", "weight"):
            if required not in data:
                raise ValueError(f"SynapseSpec missing required field '{required}'")
        return cls(
            pre=str(data["pre"]),
            post=str(data["post"]),
            weight=data["weight"],
            delay_steps=data.get("delay_steps", 1),
            neurotransmitter=str(data.get("neurotransmitter", "ACh")),
        )


@dataclass(frozen=True)
class MicroConnectome:
    """Validated directed graph of spiking neurons and delayed synapses."""

    name: str
    description: str
    neurons: tuple[NeuronSpec, ...]
    synapses: tuple[SynapseSpec, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Connectome name must be a non-empty string")
        if not self.neurons:
            raise ValueError("Connectome must contain at least one neuron")

        seen_ids: set[str] = set()
        for neuron in self.neurons:
            if neuron.neuron_id in seen_ids:
                raise ValueError(f"Duplicate neuron_id detected: '{neuron.neuron_id}'")
            seen_ids.add(neuron.neuron_id)

        for syn in self.synapses:
            if syn.pre not in seen_ids:
                raise ValueError(f"Synapse references unknown pre neuron_id: '{syn.pre}'")
            if syn.post not in seen_ids:
                raise ValueError(f"Synapse references unknown post neuron_id: '{syn.post}'")

    @property
    def neuron_ids(self) -> list[str]:
        return [n.neuron_id for n in self.neurons]

    def neuron_map(self) -> dict[str, NeuronSpec]:
        return {n.neuron_id: n for n in self.neurons}

    def groups(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for neuron in self.neurons:
            grouped.setdefault(neuron.group, []).append(neuron.neuron_id)
        return grouped

    def outgoing_synapses(self, neuron_id: str) -> list[SynapseSpec]:
        return [s for s in self.synapses if s.pre == neuron_id]

    def incoming_synapses(self, neuron_id: str) -> list[SynapseSpec]:
        return [s for s in self.synapses if s.post == neuron_id]

    def summary(self) -> dict[str, Any]:
        exc = sum(1 for s in self.synapses if s.weight > 0.0)
        inh = sum(1 for s in self.synapses if s.weight < 0.0)
        return {
            "name": self.name,
            "neuron_count": len(self.neurons),
            "synapse_count": len(self.synapses),
            "excitatory_synapses": exc,
            "inhibitory_synapses": inh,
            "groups": {g: len(ids) for g, ids in self.groups().items()},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "metadata": dict(self.metadata),
            "neurons": [n.to_dict() for n in self.neurons],
            "synapses": [s.to_dict() for s in self.synapses],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MicroConnectome:
        if not isinstance(data, dict):
            raise ValueError("Connectome JSON root must be an object")
        raw_neurons = data.get("neurons")
        raw_synapses = data.get("synapses", [])
        if not isinstance(raw_neurons, list):
            raise ValueError("Connectome 'neurons' must be a list")
        if not isinstance(raw_synapses, list):
            raise ValueError("Connectome 'synapses' must be a list")
        neurons = tuple(NeuronSpec.from_dict(item) for item in raw_neurons)
        synapses = tuple(SynapseSpec.from_dict(item) for item in raw_synapses)
        metadata = data.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Connectome 'metadata' must be a JSON object")
        return cls(
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            neurons=neurons,
            synapses=synapses,
            metadata=metadata,
        )

    def to_json(self, path: str | Path, indent: int = 2) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=indent) + "\n", encoding="utf-8")
        return target

    @classmethod
    def from_json(cls, path: str | Path) -> MicroConnectome:
        source = Path(path)
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in '{source}': {exc}") from exc
        return cls.from_dict(payload)
