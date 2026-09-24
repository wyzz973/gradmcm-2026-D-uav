"""问题一 B 组（1.1 最大安全载荷）绘图用的计算，与 uavr 内核同一口径（计算口径 v1.1）。

- 真实航段（15 个服务区）的能耗构成直接调用 uavr.physics.energy.arc_energy；
- 距离、爬升扫描用同一公式的向量化写法（参考地形）：
      E_trip(q) = E·d/L(q) + (m0+q)·g·h_out/(η↑·3.6e6) + E·d/L0 + m0·g·h_back/(η↑·3.6e6)
      L(q) = L0 − (L0 − LF)(q/Q)^1.5，可行条件 E_trip ≤ (1 − ρ)·E
  参考地形：回程爬升 h_back = max(h_out − Δz, 0)，Δz 取 15 个服务区作业高度相对 O01 高出值的中位数
  （航段往返走同一路径、同一巡航海拔，故 h_out − h_back 恰为两端作业高度之差）。
"""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from common import io
from q1 import data as D


@cache
def _params(t: str):
    r = D.types().loc[t]
    c = io.scenario().const
    return (float(r.energy_kwh), float(r.empty_mass_kg), float(r.max_payload_kg), float(r.range_empty_m),
            float(r.range_full_m), float(r.eta_climb), float(r.return_soc_min), c.g, c.kwh_in_joule)


@cache
def ref_dz() -> float:
    """Δz：服务区作业高度相对 O01 的高出值（= 去程爬升 − 回程爬升）的中位数，m。"""
    a = D.out_arcs()
    return float(np.median(a.z_to_m - a.z_from_m))


def back_climb(h_out):
    return np.maximum(np.asarray(h_out, float) - ref_dz(), 0.0)


def trip_parts(t: str, d_km, h_out, h_back, q):
    """往返能耗四分量（kWh）：去程水平、去程爬升、回程水平、回程爬升。参数可广播。"""
    E, m0, Q, L0, LF, eta, _, g, J = _params(t)
    d = np.asarray(d_km, float) * 1000.0
    q = np.asarray(q, float)
    L = L0 - (L0 - LF) * (q / Q) ** 1.5
    return (E * d / L, (m0 + q) * g * np.asarray(h_out, float) / (eta * J), E * d / L0,
            m0 * g * np.asarray(h_back, float) / (eta * J))


def trip_frac(t: str, d_km, h_out, h_back, q):
    """往返能耗占电池能量的比例。"""
    E = _params(t)[0]
    return sum(trip_parts(t, d_km, h_out, h_back, q)) / E


def qstar(t: str, d_km, h_out, h_back=None, rho: float | None = None):
    """最大安全载荷 q*（kg，向量化二分）；空载也不可行处为 NaN。"""
    E, _, Q, *_rest = _params(t)
    rho = _params(t)[6] if rho is None else rho
    h_back = back_climb(h_out) if h_back is None else h_back
    d = np.broadcast_to(np.asarray(d_km, float), np.broadcast(np.asarray(d_km), np.asarray(h_out)).shape)
    cap = 1.0 - rho
    lo, hi = np.zeros(d.shape), np.full(d.shape, Q)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ok = trip_frac(t, d, h_out, h_back, mid) <= cap
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    full = trip_frac(t, d, h_out, h_back, np.full(d.shape, Q)) <= cap
    empty_ok = trip_frac(t, d, h_out, h_back, np.zeros(d.shape)) <= cap
    return np.where(empty_ok, np.where(full, Q, lo), np.nan)


def area_parts(t: str, q: float | None = None) -> pd.DataFrame:
    """15 个服务区真实往返（去程载 q、回程空载）的能耗四分量，直接调用 uavr 内核。q 缺省为满载 Q。"""
    from uavr.physics.energy import arc_energy

    scn = io.scenario()
    arcs = io.arcs()
    dt = scn.drone_types[t]
    q = float(dt.max_payload_kg) if q is None else q
    rows = []
    for a in scn.area_ids:
        out = arc_energy(dt, arcs[("O01", a)], q, scn.const)
        back = arc_energy(dt, arcs[(a, "O01")], 0.0, scn.const)
        rows.append({"area": a, "d_km": arcs[("O01", a)].d_m / 1000, "out_hor": out.e_hor_kwh, "out_up": out.e_up_kwh,
                     "back_hor": back.e_hor_kwh, "back_up": back.e_up_kwh})
    df = pd.DataFrame(rows).set_index("area")
    df["total"] = df[["out_hor", "out_up", "back_hor", "back_up"]].sum(axis=1)
    df["E"] = float(dt.energy_kwh)
    return df


@cache
def demand_kg() -> pd.Series:
    return D.boxes().groupby("area_id").weight_kg.sum()
