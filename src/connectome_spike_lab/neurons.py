"""Spiking neuron dynamics: Leaky Integrate-and-Fire (LIF) and Izhikevich models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


def _require_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value}")
    return val


def validate_dt(dt_ms: float) -> float:
    """Validate integration time step in milliseconds."""
    dt = _require_finite("dt_ms", dt_ms)
    if dt <= 0.0:
        raise ValueError(f"dt_ms must be > 0, got {dt}")
    return dt


@dataclass(frozen=True)
class LIFParams:
    """Parameters for a Leaky Integrate-and-Fire (LIF) neuron."""

    v_rest: float = -70.0
    v_reset: float = -70.0
    v_thresh: float = -55.0
    tau_m: float = 15.0
    r_m: float = 10.0
    refractory_ms: float = 2.0

    def __post_init__(self) -> None:
        v_rest = _require_finite("v_rest", self.v_rest)
        v_reset = _require_finite("v_reset", self.v_reset)
        v_thresh = _require_finite("v_thresh", self.v_thresh)
        tau_m = _require_finite("tau_m", self.tau_m)
        r_m = _require_finite("r_m", self.r_m)
        refractory_ms = _require_finite("refractory_ms", self.refractory_ms)

        if tau_m <= 0.0:
            raise ValueError(f"tau_m must be > 0, got {tau_m}")
        if r_m <= 0.0:
            raise ValueError(f"r_m must be > 0, got {r_m}")
        if v_thresh <= v_reset:
            raise ValueError(
                f"v_thresh ({v_thresh}) must be strictly greater than v_reset ({v_reset})"
            )
        if v_rest >= v_thresh:
            raise ValueError(
                f"v_rest ({v_rest}) must be strictly less than v_thresh ({v_thresh})"
            )
        if refractory_ms < 0.0:
            raise ValueError(f"refractory_ms must be >= 0, got {refractory_ms}")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LIFParams:
        return cls(
            v_rest=float(data.get("v_rest", -70.0)),
            v_reset=float(data.get("v_reset", -70.0)),
            v_thresh=float(data.get("v_thresh", -55.0)),
            tau_m=float(data.get("tau_m", 15.0)),
            r_m=float(data.get("r_m", 10.0)),
            refractory_ms=float(data.get("refractory_ms", 2.0)),
        )


@dataclass
class LIFState:
    """Dynamic membrane state of a LIF neuron."""

    v: float
    refractory_remaining_ms: float = 0.0


def init_lif_state(params: LIFParams) -> LIFState:
    return LIFState(v=params.v_rest, refractory_remaining_ms=0.0)


def step_lif(
    state: LIFState,
    params: LIFParams,
    i_total: float,
    dt_ms: float,
) -> tuple[LIFState, bool]:
    """Advance a LIF neuron by dt_ms using exact exponential membrane decay.

    Enforces a hard refractory interval: once a spike occurs, no subsequent spike
    can fire until at least ``params.refractory_ms`` has elapsed.
    """
    dt = validate_dt(dt_ms)
    current = _require_finite("i_total", i_total)

    if state.refractory_remaining_ms > 1e-12:
        rem = state.refractory_remaining_ms - dt
        if rem > 1e-12:
            return LIFState(v=params.v_reset, refractory_remaining_ms=rem), False
        # Refractory period finishes exactly at this step; resume integration now.
        state_v = params.v_reset
    else:
        state_v = state.v

    decay = math.exp(-dt / params.tau_m)
    v_inf = params.v_rest + params.r_m * current
    v_next = v_inf + (state_v - v_inf) * decay

    if v_next >= params.v_thresh:
        return LIFState(v=params.v_reset, refractory_remaining_ms=params.refractory_ms), True
    return LIFState(v=v_next, refractory_remaining_ms=0.0), False


@dataclass(frozen=True)
class IzhikevichParams:
    """Parameters for the 2D quadratic Izhikevich spiking neuron model."""

    a: float = 0.02
    b: float = 0.2
    c: float = -65.0
    d: float = 8.0
    v_peak: float = 30.0
    refractory_ms: float = 0.0

    def __post_init__(self) -> None:
        _require_finite("a", self.a)
        _require_finite("b", self.b)
        c = _require_finite("c", self.c)
        _require_finite("d", self.d)
        v_peak = _require_finite("v_peak", self.v_peak)
        refractory_ms = _require_finite("refractory_ms", self.refractory_ms)

        if v_peak <= c:
            raise ValueError(f"v_peak ({v_peak}) must be > c ({c})")
        if refractory_ms < 0.0:
            raise ValueError(f"refractory_ms must be >= 0, got {refractory_ms}")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IzhikevichParams:
        return cls(
            a=float(data.get("a", 0.02)),
            b=float(data.get("b", 0.2)),
            c=float(data.get("c", -65.0)),
            d=float(data.get("d", 8.0)),
            v_peak=float(data.get("v_peak", 30.0)),
            refractory_ms=float(data.get("refractory_ms", 0.0)),
        )


IZHIKEVICH_REGULAR_SPIKING = IzhikevichParams(a=0.02, b=0.2, c=-65.0, d=8.0)
IZHIKEVICH_FAST_SPIKING = IzhikevichParams(a=0.1, b=0.2, c=-65.0, d=2.0)
IZHIKEVICH_CHATTERING = IzhikevichParams(a=0.02, b=0.2, c=-50.0, d=2.0)

_IZHIKEVICH_PRESETS: dict[str, IzhikevichParams] = {
    "regular_spiking": IZHIKEVICH_REGULAR_SPIKING,
    "fast_spiking": IZHIKEVICH_FAST_SPIKING,
    "chattering": IZHIKEVICH_CHATTERING,
}


def izhikevich_preset(name: str) -> IzhikevichParams:
    """Return a canonical Izhikevich neuron preset by name."""
    key = name.strip().lower()
    if key not in _IZHIKEVICH_PRESETS:
        valid = ", ".join(sorted(_IZHIKEVICH_PRESETS))
        raise ValueError(f"Unknown Izhikevich preset '{name}'. Valid presets: {valid}")
    return _IZHIKEVICH_PRESETS[key]


@dataclass
class IzhikevichState:
    """Dynamic membrane and recovery state of an Izhikevich neuron."""

    v: float
    u: float
    refractory_remaining_ms: float = 0.0


def init_izhikevich_state(params: IzhikevichParams) -> IzhikevichState:
    v0 = params.c
    return IzhikevichState(v=v0, u=params.b * v0, refractory_remaining_ms=0.0)


def step_izhikevich(
    state: IzhikevichState,
    params: IzhikevichParams,
    i_total: float,
    dt_ms: float,
) -> tuple[IzhikevichState, bool]:
    """Advance an Izhikevich neuron using two half-steps for numerical stability."""
    dt = validate_dt(dt_ms)
    current = _require_finite("i_total", i_total)

    if state.refractory_remaining_ms > 1e-12:
        rem = state.refractory_remaining_ms - dt
        if rem > 1e-12:
            return (
                IzhikevichState(
                    v=params.c,
                    u=state.u,
                    refractory_remaining_ms=rem,
                ),
                False,
            )
        v = params.c
    else:
        v = state.v

    u = state.u
    half_dt = 0.5 * dt
    spiked = False
    for _ in range(2):
        dv = 0.04 * v * v + 5.0 * v + 140.0 - u + current
        v = v + half_dt * dv
        if v >= params.v_peak:
            spiked = True
            break
    du = params.a * (params.b * v - u)
    u = u + dt * du

    if spiked or v >= params.v_peak:
        return (
            IzhikevichState(
                v=params.c,
                u=u + params.d,
                refractory_remaining_ms=params.refractory_ms,
            ),
            True,
        )
    return IzhikevichState(v=v, u=u, refractory_remaining_ms=0.0), False


NeuronParams = LIFParams | IzhikevichParams
NeuronState = LIFState | IzhikevichState
