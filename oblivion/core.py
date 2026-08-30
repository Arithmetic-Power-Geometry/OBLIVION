from __future__ import annotations
from dataclasses import dataclass, field
from typing import Iterable, Hashable

@dataclass(frozen=True)
class CostAudit:
    """SHC-inspired operational cost audit.

    E: encoding/materialization cost
    R: realizability cost
    S: separation/certification cost
    T: transformation/retirement cost
    active: downstream active-compute cost
    """
    E: float = 0.0
    R: float = 0.0
    S: float = 0.0
    T: float = 0.0
    active: float = 0.0

    @property
    def total(self) -> float:
        return self.E + self.R + self.S + self.T + self.active

@dataclass
class ObligationState:
    """Live semantic obligations carried by OBLIVION."""
    obligations: set[Hashable] = field(default_factory=set)
    step: int = 0

    def update(self, births: Iterable[Hashable] = (), discharges: Iterable[Hashable] = ()) -> "ObligationState":
        nxt = set(self.obligations)
        nxt.update(births)
        nxt.difference_update(discharges)
        return ObligationState(nxt, self.step + 1)


def net_retirement_gain(keep_future_cost: float, verify_cost: float, transform_cost: float) -> float:
    """Positive values indicate that a sound retirement is computationally worthwhile."""
    return float(keep_future_cost - verify_cost - transform_cost)


def should_retire(*, certificate_valid: bool, keep_future_cost: float, verify_cost: float, transform_cost: float) -> bool:
    """Verified Net Discharge rule."""
    return bool(certificate_valid and net_retirement_gain(keep_future_cost, verify_cost, transform_cost) > 0)


def attention_mac_proxy(n: int, d_model: int = 24, d_ff: int = 48) -> int:
    """One-layer Transformer encoder MAC proxy used in the executed pilot.

    Includes Q/K/V/output projections, pairwise attention products, and two FFN projections.
    The caller should include the query/classification token in n if appropriate.
    """
    if n < 1:
        raise ValueError("n must be positive")
    return int(4*n*d_model*d_model + 2*n*n*d_model + 2*n*d_model*d_ff)


def relative_encoder_compute(full_tokens: int, active_tokens: int, *, gate_macs: float = 0.0,
                             d_model: int = 24, d_ff: int = 48) -> float:
    if active_tokens < 1 or active_tokens > full_tokens:
        raise ValueError("active_tokens must satisfy 1 <= active_tokens <= full_tokens")
    base = attention_mac_proxy(full_tokens, d_model, d_ff)
    reduced = attention_mac_proxy(active_tokens, d_model, d_ff) + gate_macs
    return float(reduced/base)


def pairwise_proxy(full_units: int, active_units: int) -> float:
    if full_units <= 0 or active_units < 0 or active_units > full_units:
        raise ValueError("invalid unit counts")
    return float((active_units/full_units)**2)
