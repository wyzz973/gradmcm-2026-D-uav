"""运输无人机航段时间与能耗（口径 §3.2–3.6）。

L_g(q)   = L0 − (L0 − LF)(q/Q)^{3/2}
E_hor(q) = E_use · d / L_g(q)
E_up(q)  = (m0 + q)·g·h⁺ / (η↑ · 3.6e6)        （kWh）
t        = h⁺/v↑ + d/v_c + h⁻/v↓
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ..domain.entities import Constants, DroneType
from .arcs import Arc

_Q_EPS = 1e-9


def equiv_range_m(dt: DroneType, q: float) -> float:
    if q < -_Q_EPS or q > dt.max_payload_kg + _Q_EPS:
        raise ValueError(f"{dt.type_id} 载荷 {q} 超出 [0, {dt.max_payload_kg}]")
    q = min(max(q, 0.0), dt.max_payload_kg)
    return dt.range_empty_m - (dt.range_empty_m - dt.range_full_m) * (q / dt.max_payload_kg) ** 1.5


@dataclass(frozen=True)
class ArcEnergy:
    e_hor_kwh: float
    e_up_kwh: float

    @property
    def total_kwh(self) -> float:
        return self.e_hor_kwh + self.e_up_kwh


@dataclass(frozen=True)
class ArcTime:
    t_climb_s: float
    t_cruise_s: float
    t_descent_s: float

    @property
    def total_s(self) -> float:
        return self.t_climb_s + self.t_cruise_s + self.t_descent_s


def arc_energy(dt: DroneType, arc: Arc, q: float, const: Constants) -> ArcEnergy:
    e_hor = dt.energy_kwh * arc.d_m / equiv_range_m(dt, q)
    e_up = (dt.empty_mass_kg + q) * const.g * arc.climb_m / (dt.eta_climb * const.kwh_in_joule)
    return ArcEnergy(e_hor, e_up)


def arc_time(dt: DroneType, arc: Arc) -> ArcTime:
    return ArcTime(arc.climb_m / dt.v_climb_ms, arc.d_m / dt.v_cruise_ms, arc.descent_m / dt.v_descent_ms)


def d_arc_energy_dq(dt: DroneType, arc: Arc, q: float, const: Constants) -> float:
    """dE/dq（kWh/kg），用于弹性分析。"""
    L = equiv_range_m(dt, q)
    dL = -(dt.range_empty_m - dt.range_full_m) * 1.5 * math.sqrt(max(q, 0.0)) / dt.max_payload_kg ** 1.5
    return -dt.energy_kwh * arc.d_m * dL / L**2 + const.g * arc.climb_m / (dt.eta_climb * const.kwh_in_joule)


def direct_trip_energy(dt: DroneType, out: Arc, back: Arc, q: float, const: Constants) -> float:
    """单点往返能耗：去程载荷 q、回程空载。"""
    return arc_energy(dt, out, q, const).total_kwh + arc_energy(dt, back, 0.0, const).total_kwh


def max_safe_payload(dt: DroneType, out: Arc, back: Arc, const: Constants, rho: float | None = None,
                     tol: float = 1e-10) -> float:
    """单点往返最大安全载荷 q*（口径 §3.6）；空载也不可行时返回 NaN。"""
    rho = dt.return_soc_min if rho is None else rho
    cap = (1.0 - rho) * dt.energy_kwh
    if direct_trip_energy(dt, out, back, 0.0, const) > cap:
        return float("nan")
    if direct_trip_energy(dt, out, back, dt.max_payload_kg, const) <= cap:
        return float(dt.max_payload_kg)
    lo, hi = 0.0, float(dt.max_payload_kg)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if direct_trip_energy(dt, out, back, mid, const) <= cap:
            lo = mid
        else:
            hi = mid
    return lo


def critical_rho(dt: DroneType, out: Arc, back: Arc, q: float, const: Constants) -> float:
    """载荷 q 单点往返恰好可行时的返航余量：ρ_c = 1 − E(q)/E_use（ρ ≤ ρ_c 即可行）。"""
    return 1.0 - direct_trip_energy(dt, out, back, q, const) / dt.energy_kwh
