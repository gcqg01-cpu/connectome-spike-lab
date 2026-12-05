"""Canonical Drosophila-inspired sensorimotor microcircuit presets."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from connectome_spike_lab.connectome import MicroConnectome, NeuronSpec, SynapseSpec
from connectome_spike_lab.neurons import LIFParams
from connectome_spike_lab.simulator import (
    StepStimulus,
    Stimulus,
    TravelingWaveStimulus,
)


@dataclass(frozen=True)
class PresetInfo:
    """Metadata describing a built-in Drosophila microcircuit preset."""

    key: str
    title: str
    summary: str
    default_duration_ms: float


PRESET_CATALOG: dict[str, PresetInfo] = {
    "olfactory": PresetInfo(
        key="olfactory",
        title="Olfactory Mushroom Body (ORN -> PN -> KC + APL -> MBON)",
        summary="Sparse odor coding via divergent PN->KC expansion and global APL feedback inhibition.",
        default_duration_ms=200.0,
    ),
    "optomotor": PresetInfo(
        key="optomotor",
        title="Optomotor Motion Detector (L1 -> Mi1/Tm3 -> T4 -> LPTC)",
        summary="Direction-selective elementary motion detector with delayed Mi1 and fast Tm3 arms.",
        default_duration_ms=200.0,
    ),
}


def build_olfactory_mushroom_body(
    apl_weight: float = -6.0,
    kc_count: int = 20,
    seed: int = 42,
) -> MicroConnectome:
    """Build a Drosophila olfactory mushroom body sparse-coding microcircuit.

    Circuit motif:
      ORN (6) -> PN (6) -> KC (20) <-> APL (global GABAergic inhibition) -> MBON (2).
    """
    if apl_weight > 0.0:
        raise ValueError(f"apl_weight must be <= 0.0 (inhibitory), got {apl_weight}")
    if kc_count < 6:
        raise ValueError(f"kc_count must be >= 6, got {kc_count}")

    rng = random.Random(seed)
    neurons: list[NeuronSpec] = []
    synapses: list[SynapseSpec] = []

    orn_params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-55.0, tau_m=12.0, r_m=10.0, refractory_ms=2.0)
    pn_params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-55.0, tau_m=12.0, r_m=10.0, refractory_ms=2.0)
    kc_params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-53.0, tau_m=15.0, r_m=10.0, refractory_ms=2.5)
    apl_params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-57.0, tau_m=6.0, r_m=10.0, refractory_ms=1.5)
    mbon_params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-55.0, tau_m=14.0, r_m=10.0, refractory_ms=2.0)

    n_channels = 6
    for i in range(n_channels):
        neurons.append(NeuronSpec(f"ORN_{i}", "ORN", "lif", orn_params, "excitatory", (0.0, float(i))))
    for i in range(n_channels):
        neurons.append(NeuronSpec(f"PN_{i}", "PN", "lif", pn_params, "excitatory", (1.0, float(i))))
        synapses.append(SynapseSpec(f"ORN_{i}", f"PN_{i}", weight=9.5, delay_steps=1, neurotransmitter="ACh"))

    # Divergent PN -> KC wiring: each KC samples 3 distinct PNs with mild weight diversity.
    pn_indices = list(range(n_channels))
    for k in range(kc_count):
        kc_id = f"KC_{k:02d}"
        neurons.append(NeuronSpec(kc_id, "KC", "lif", kc_params, "excitatory", (2.0, float(k) * 0.3)))
        if k < 4:
            # Dedicated odor-aligned KCs ensure reliable sparse responders for channels (0, 1, 2).
            chosen = [0, 1, 2]
        elif k < 10:
            # Partial overlap KCs (2 of 3 active channels) modulated strongly by APL inhibition.
            chosen = [k % 3, (k + 1) % 3, 3 + (k % 3)]
        else:
            chosen = sorted(rng.sample(pn_indices, 3))
        for pn_idx in chosen:
            w = round(4.6 + rng.uniform(-0.35, 0.55), 3)
            synapses.append(SynapseSpec(f"PN_{pn_idx}", kc_id, weight=w, delay_steps=2, neurotransmitter="ACh"))

    neurons.append(NeuronSpec("APL_0", "APL", "lif", apl_params, "inhibitory", (2.5, -1.0)))
    for k in range(kc_count):
        kc_id = f"KC_{k:02d}"
        synapses.append(SynapseSpec(kc_id, "APL_0", weight=2.4, delay_steps=1, neurotransmitter="ACh"))
        if apl_weight < 0.0:
            synapses.append(SynapseSpec("APL_0", kc_id, weight=apl_weight, delay_steps=1, neurotransmitter="GABA"))

    neurons.append(NeuronSpec("MBON_approach", "MBON", "lif", mbon_params, "excitatory", (3.5, 1.0)))
    neurons.append(NeuronSpec("MBON_avoid", "MBON", "lif", mbon_params, "excitatory", (3.5, 4.0)))
    half = kc_count // 2
    for k in range(kc_count):
        target = "MBON_approach" if k < half else "MBON_avoid"
        synapses.append(SynapseSpec(f"KC_{k:02d}", target, weight=5.5, delay_steps=1, neurotransmitter="ACh"))

    return MicroConnectome(
        name="olfactory_mushroom_body",
        description=PRESET_CATALOG["olfactory"].summary,
        neurons=tuple(neurons),
        synapses=tuple(synapses),
        metadata={"preset": "olfactory", "apl_weight": apl_weight, "kc_count": kc_count},
    )


def olfactory_default_stimuli(
    odor_channels: tuple[int, ...] = (0, 1, 2),
    start_ms: float = 15.0,
    end_ms: float = 185.0,
    amplitude: float = 3.4,
) -> list[Stimulus]:
    """Default multi-channel odor presentation targeting selected ORNs."""
    targets = tuple(f"ORN_{ch}" for ch in odor_channels)
    return [StepStimulus(targets=targets, start_ms=start_ms, end_ms=end_ms, amplitude=amplitude)]


def build_optomotor_motion_detector(
    n_columns: int = 6,
    mi1_delay_steps: int = 12,
) -> MicroConnectome:
    """Build a Drosophila optic-lobe elementary motion detector (EMD).

    Circuit motif across spatial columns i = 0..n_columns-1:
      L1_i -> Tm3_i (fast, delay=1) and Mi1_i (delayed, delay=mi1_delay_steps)
      T4_R_i detects rightward motion (Mi1_i + Tm3_{i+1} coincidence, inhibited by Mi1_{i+1})
      T4_L_i detects leftward motion (Mi1_{i+1} + Tm3_i coincidence, inhibited by Mi1_i)
      LPTC_Right / LPTC_Left integrate directional T4 populations.
    """
    if n_columns < 3:
        raise ValueError(f"n_columns must be >= 3, got {n_columns}")
    if mi1_delay_steps < 2:
        raise ValueError(f"mi1_delay_steps must be >= 2, got {mi1_delay_steps}")

    neurons: list[NeuronSpec] = []
    synapses: list[SynapseSpec] = []

    relay_params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-55.0, tau_m=8.0, r_m=10.0, refractory_ms=2.0)
    t4_params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-48.0, tau_m=5.5, r_m=10.0, refractory_ms=2.5)
    lptc_params = LIFParams(v_rest=-70.0, v_reset=-70.0, v_thresh=-55.0, tau_m=12.0, r_m=10.0, refractory_ms=2.0)

    for i in range(n_columns):
        neurons.append(NeuronSpec(f"L1_{i}", "L1", "lif", relay_params, "excitatory", (0.0, float(i))))
        neurons.append(NeuronSpec(f"Tm3_{i}", "Tm3", "lif", relay_params, "excitatory", (1.0, float(i))))
        neurons.append(NeuronSpec(f"Mi1_{i}", "Mi1", "lif", relay_params, "excitatory", (1.0, float(i) + 0.35)))
        synapses.append(SynapseSpec(f"L1_{i}", f"Tm3_{i}", weight=8.5, delay_steps=1, neurotransmitter="ACh"))
        synapses.append(SynapseSpec(f"L1_{i}", f"Mi1_{i}", weight=8.5, delay_steps=mi1_delay_steps, neurotransmitter="ACh"))

    for i in range(n_columns - 1):
        t4_r = f"T4_R_{i}"
        t4_l = f"T4_L_{i}"
        neurons.append(NeuronSpec(t4_r, "T4_R", "lif", t4_params, "excitatory", (2.0, float(i))))
        neurons.append(NeuronSpec(t4_l, "T4_L", "lif", t4_params, "excitatory", (2.0, float(i) + 0.4)))

        # Rightward detector: delayed left (Mi1_i) + fast right (Tm3_{i+1}), null-suppressed by Mi1_{i+1}.
        synapses.append(SynapseSpec(f"Mi1_{i}", t4_r, weight=4.8, delay_steps=1, neurotransmitter="ACh"))
        synapses.append(SynapseSpec(f"Tm3_{i + 1}", t4_r, weight=4.8, delay_steps=1, neurotransmitter="ACh"))
        synapses.append(SynapseSpec(f"Mi1_{i + 1}", t4_r, weight=-6.5, delay_steps=1, neurotransmitter="GABA"))

        # Leftward detector: mirror wiring.
        synapses.append(SynapseSpec(f"Mi1_{i + 1}", t4_l, weight=4.8, delay_steps=1, neurotransmitter="ACh"))
        synapses.append(SynapseSpec(f"Tm3_{i}", t4_l, weight=4.8, delay_steps=1, neurotransmitter="ACh"))
        synapses.append(SynapseSpec(f"Mi1_{i}", t4_l, weight=-6.5, delay_steps=1, neurotransmitter="GABA"))

    neurons.append(NeuronSpec("LPTC_Right", "LPTC", "lif", lptc_params, "excitatory", (3.0, 1.0)))
    neurons.append(NeuronSpec("LPTC_Left", "LPTC", "lif", lptc_params, "excitatory", (3.0, 3.5)))
    for i in range(n_columns - 1):
        synapses.append(SynapseSpec(f"T4_R_{i}", "LPTC_Right", weight=8.5, delay_steps=1, neurotransmitter="ACh"))
        synapses.append(SynapseSpec(f"T4_L_{i}", "LPTC_Left", weight=8.5, delay_steps=1, neurotransmitter="ACh"))

    return MicroConnectome(
        name="optomotor_motion_detector",
        description=PRESET_CATALOG["optomotor"].summary,
        neurons=tuple(neurons),
        synapses=tuple(synapses),
        metadata={
            "preset": "optomotor",
            "n_columns": n_columns,
            "mi1_delay_steps": mi1_delay_steps,
        },
    )


def optomotor_wave_stimuli(
    direction: str = "right",
    n_columns: int = 6,
    start_ms: float = 15.0,
    step_delay_ms: float = 6.0,
    pulse_width_ms: float = 7.0,
    amplitude: float = 4.6,
    repeats: int = 3,
    repeat_interval_ms: float = 55.0,
) -> list[Stimulus]:
    """Generate a moving bar wave sweeping rightward (0->N-1) or leftward (N-1->0)."""
    key = direction.strip().lower()
    if key == "right":
        ordered = tuple(f"L1_{i}" for i in range(n_columns))
    elif key == "left":
        ordered = tuple(f"L1_{i}" for i in range(n_columns - 1, -1, -1))
    else:
        raise ValueError(f"direction must be 'right' or 'left', got '{direction}'")
    return [
        TravelingWaveStimulus(
            ordered_targets=ordered,
            start_ms=start_ms,
            step_delay_ms=step_delay_ms,
            pulse_width_ms=pulse_width_ms,
            amplitude=amplitude,
            repeats=repeats,
            repeat_interval_ms=repeat_interval_ms,
        )
    ]


def list_presets() -> list[PresetInfo]:
    return [PRESET_CATALOG[k] for k in sorted(PRESET_CATALOG)]


def load_preset(
    name: str,
    *,
    seed: int = 42,
    direction: str = "right",
    **kwargs: Any,
) -> tuple[MicroConnectome, list[Stimulus]]:
    """Build a preset connectome together with its default stimulus protocol."""
    key = name.strip().lower()
    if key == "olfactory":
        connectome = build_olfactory_mushroom_body(seed=seed, **kwargs)
        return connectome, olfactory_default_stimuli()
    if key == "optomotor":
        connectome = build_optomotor_motion_detector(**kwargs)
        n_cols = int(connectome.metadata.get("n_columns", 6))
        return connectome, optomotor_wave_stimuli(direction=direction, n_columns=n_cols)
    valid = ", ".join(sorted(PRESET_CATALOG))
    raise ValueError(f"Unknown preset '{name}'. Available presets: {valid}")
