"""问题一绘图用的派生数据：只读 results/q1 与 uavr 内核，按需计算并缓存到 cache/。

所有函数返回普通 Python/NumPy/pandas 对象；耗时的计算（网格场、风向扫描、参数扰动）结果缓存到
cache/q1_*.npz 或 .pkl，缓存键含输入参数，删除 cache/ 后自动重建。
"""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from common import io

TYPES = ["A", "B", "C"]
KINDS = ["MED", "WAT", "FOD", "HYG"]
KIND_CN = {"MED": "医疗", "WAT": "饮用水", "FOD": "食品", "HYG": "卫生用品"}
FLEET_CN = {"mixed": "混合（推荐）", "only_A": "只用 A 型", "only_B": "只用 B 型", "only_C": "只用 C 型"}


# ---------------------------------------------------------------------------
# 基础表
# ---------------------------------------------------------------------------
@cache
def types() -> pd.DataFrame:
    return io.processed("drone_types.csv").set_index("type_id")


@cache
def nodes() -> pd.DataFrame:
    return io.processed("nodes.csv").set_index("node_id")


@cache
def boxes() -> pd.DataFrame:
    return io.processed("boxes.csv").set_index("box_id")


@cache
def out_arcs() -> pd.DataFrame:
    a = io.q1_table("q1_arcs.csv")
    return a[a.i == "O01"].set_index("j")


@cache
def areas_by_distance() -> list[str]:
    return out_arcs().sort_values("d_m").index.tolist()


# ---------------------------------------------------------------------------
# 航线剖面
# ---------------------------------------------------------------------------
@cache
def profiles() -> dict[str, dict]:
    """O01→Si 的地形剖面（经过像元的进出距离与 DEM 值）与飞行剖面参数。"""
    from uavr.physics.arcs import arc_profile, get_arc_paths, get_arcs

    scn = io.scenario()
    arcs, paths = get_arcs(scn), get_arc_paths(scn)
    out = {}
    for a in scn.area_ids:
        arc = arcs[("O01", a)]
        prof = arc_profile(scn, arc, paths[("O01", a)])
        prof = prof[prof.s_out_m > prof.s_in_m]          # 去掉零长度角点像元（只影响巡航海拔的保守计入）
        k = int(np.argmax(prof.dem_m.values))
        out[a] = {"s_in": prof.s_in_m.values / 1000, "s_out": prof.s_out_m.values / 1000, "z": prof.dem_m.values,
                  "d_km": arc.d_m / 1000, "H": arc.cruise_alt_m, "z0": arc.z_from_m, "z1": arc.z_to_m,
                  "ctrl_km": arc.ctrl_t * arc.d_m / 1000, "ctrl_z": arc.max_dem_m,
                  "climb": arc.climb_m, "descent": arc.descent_m, "kmax": k}
    return out


# ---------------------------------------------------------------------------
# 距离 × 爬升可行包线（C 型，参考地形：服务区与 O01 同高程）
# ---------------------------------------------------------------------------
def _type_params(t: str):
    r = types().loc[t]
    return (r.energy_kwh, r.empty_mass_kg, r.max_payload_kg, r.range_empty_m, r.range_full_m, r.eta_climb,
            (1 - r.return_soc_min) * r.energy_kwh)


def _trip_energy(t: str, d_km, climb_m, q, back_offset_m: float = 30.0):
    """参考地形下往返能耗 / 可用能量上限（去程载 q，回程空载；回程爬升 = 去程爬升 − back_offset_m）。"""
    E, m0, Q, L0, LF, eta, cap = _type_params(t)
    d = np.asarray(d_km, float) * 1000.0
    h = np.asarray(climb_m, float)
    hb = np.maximum(h - back_offset_m, 0.0)
    L = L0 - (L0 - LF) * (np.asarray(q, float) / Q) ** 1.5
    e = E * d / L + (m0 + q) * 9.81 * h / (eta * 3.6e6) + E * d / L0 + m0 * 9.81 * hb / (eta * 3.6e6)
    return e / cap


def payload_field_dh(t: str, d_km: np.ndarray, climb_m: np.ndarray, back_offset_m: float = 30.0):
    """返回 (最大安全载荷, 空载能耗余量比)。回程爬升 = 去程爬升 − back_offset_m（同高程参考地形）。"""
    Q = types().loc[t, "max_payload_kg"]
    d = np.asarray(d_km, float)
    lo, hi = np.zeros_like(d), np.full_like(d, Q)
    for _ in range(50):
        mid = (lo + hi) / 2
        ok = _trip_energy(t, d, climb_m, mid, back_offset_m) <= 1
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    q = np.where(full_load_margin(t, d, climb_m, back_offset_m) <= 0, Q, lo)
    margin = _trip_energy(t, d, climb_m, np.zeros_like(d), back_offset_m) - 1
    return np.where(margin <= 0, q, np.nan), margin


def full_load_margin(t: str, d_km, climb_m, back_offset_m: float = 30.0):
    """满载往返的能耗余量比（≤ 0 可满载）。它是光滑函数，画“满载边界”时用它的 0 等值线，
    不用截断在 Q 处的最大安全载荷场（后者在平台边缘按网格插值，会出现锯齿）。"""
    Q = types().loc[t, "max_payload_kg"]
    return _trip_energy(t, d_km, climb_m, np.full_like(np.asarray(d_km, float), Q), back_offset_m) - 1


# ---------------------------------------------------------------------------
# 组批方案
# ---------------------------------------------------------------------------
@cache
def plan_rows(plan_id: str = "mixed_lex") -> pd.DataFrame:
    """逐架次的物资构成、质量、体积、最大安全载荷与最大载重。"""
    main = io.q1_table(f"q1_plan_{plan_id}.csv")
    qs = io.q1_table("q1_qstar.csv").set_index(["area_id", "type_id"])
    bx = boxes()
    rows = []
    for r in main.itertuples():
        ids = r.box_ids.split(",")
        w = bx.loc[ids].groupby("kind").weight_kg.sum()
        n = bx.loc[ids].groupby("kind").size()
        rows.append({"sortie": r.sortie_id, "area": r.areas, "type": r.type_id, "weight": r.weight_kg,
                     "volume": r.volume_m3, "soc_end": r.soc_end, "energy": r.energy_kwh,
                     "q_star": qs.loc[(r.areas, r.type_id), "q_star_kg"], "Q": types().loc[r.type_id, "max_payload_kg"],
                     "V": types().loc[r.type_id, "max_volume_m3"], "first": bool(bx.loc[ids].is_first.any()),
                     **{f"w_{k}": float(w.get(k, 0.0)) for k in KINDS}, **{f"n_{k}": int(n.get(k, 0)) for k in KINDS}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 返航余量阶梯
# ---------------------------------------------------------------------------
@cache
def rho_steps() -> pd.DataFrame:
    return io.q1_table("q1_rho_steps.csv")


def step_value(fleet: str, rho: float) -> float:
    st = rho_steps()
    sub = st[(st.fleet == fleet) & st.feasible]
    for r in sub.itertuples():
        if r.rho_lo - 1e-12 <= rho <= r.rho_hi + 1e-12:
            return float(r.sorties)
    return float("nan")
