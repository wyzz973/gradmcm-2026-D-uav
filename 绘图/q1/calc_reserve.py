"""问题一 E 组（返航余量）需要新增的计算：抗风极坐标包线、参数 ±10% 扰动重解。结果缓存到 cache/q1_reserve_*。

两项都是题目规则之外的外延分析：
- 抗风：稳定风、空速不变、航迹沿直线，地速由风三角给出，水平段能耗按"空中时间"放大，爬升能耗不变
  （与 uavr.solvers.q1.parametric.wind_trip_energy 同一口径，θ = 0°/90°/180° 时与其三种模式一致）；
- 参数扰动：逐个参数乘以 (1 ± 10%)，其余保持数据值，用与正式流程相同的装载模式枚举 + 字典序整数规划重解。
缓存键含参数与结果文件的修改时间，结果或参数变化后自动重算；删除 cache/ 也会重算。
"""
from __future__ import annotations

import math
import pickle
from dataclasses import replace

import numpy as np
import pandas as pd

import config as C
from common import io


def _cached(name: str, key: dict, compute):
    path = C.CACHE / f"q1_reserve_{name}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            obj = pickle.load(f)          # 本地自产缓存
        if obj.get("key") == key:
            return obj["value"]
    value = compute()
    C.CACHE.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"key": key, "value": value}, f)
    return value


def _mtime(name: str) -> float:
    return (C.RESULTS["q1"] / name).stat().st_mtime


# ---------------------------------------------------------------------------
# 抗风极坐标包线
# ---------------------------------------------------------------------------
def wind_factor(w, theta, v):
    """风速 w、风向 θ（相对去程航迹：0° = 去程正逆风）下，去程与回程的"空中时间放大系数" v / 地速。"""
    s, c = np.sin(theta), np.cos(theta)
    root = np.sqrt(np.maximum(v * v - (w * s) ** 2, 1e-12))
    return v / np.maximum(root - w * c, 1e-12), v / np.maximum(root + w * c, 1e-12)


def _max_wind(e_out, e_back, e_up, v, cap, theta, n_scan=2000):
    """满足 E(w, θ) ≤ cap 的最大稳定风速：自 0 起扫描到首次越限，再二分（同 parametric._max_w）。"""
    def energy(w):
        fo, fb = wind_factor(w, theta, v)
        return e_out * fo + e_back * fb + e_up

    ws = np.linspace(0.0, v * 0.999, n_scan)
    ok = energy(ws) <= cap
    if not ok[0]:
        return 0.0
    if ok.all():
        return float(ws[-1])
    k = int(np.argmax(~ok))
    lo, hi = ws[k - 1], ws[k]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if energy(mid) <= cap else (lo, mid)
    return float(lo)


def wind_envelope(step_deg: float = 1.0) -> pd.DataFrame:
    """最优方案各架次的抗风包线：每个风向 θ（0–360°，步长 step_deg）下可承受的最大稳定风速。"""
    key = {"step": step_deg, "plan": _mtime("q1_plan_mixed_lex.csv"), "v": 2}

    def compute():
        from uavr.physics.energy import arc_energy

        scn, arcs = io.scenario(), io.arcs()
        plan = io.q1_table("q1_plan_mixed_lex.csv")
        thetas = np.arange(0.0, 360.0, step_deg)
        rows = []
        for r in plan.itertuples():
            dt = scn.drone_types[r.type_id]
            out, back = arcs[(scn.depot_id, r.areas)], arcs[(r.areas, scn.depot_id)]
            eo, eb = arc_energy(dt, out, r.weight_kg, scn.const), arc_energy(dt, back, 0.0, scn.const)
            cap = (1 - dt.return_soc_min) * dt.energy_kwh
            for th in thetas:
                w = _max_wind(eo.e_hor_kwh, eb.e_hor_kwh, eo.e_up_kwh + eb.e_up_kwh, dt.v_cruise_ms, cap,
                              math.radians(th))
                rows.append({"sortie_id": r.sortie_id, "area_id": r.areas, "type_id": r.type_id,
                             "theta_deg": th, "w_max_ms": w})
        return pd.DataFrame(rows)

    return _cached(f"wind_step{step_deg:g}", key, compute)


# ---------------------------------------------------------------------------
# 参数 ±10% 扰动重解（龙卷风图）
# ---------------------------------------------------------------------------
# (键, 中文名, 作用对象)；作用对象 "drone:<字段>" 表示三种机型同时缩放，"const:<字段>" 为口径常数，"rho" 为返航余量
PARAMS = [
    ("rho", "返航安全余量 ρ", "rho"),
    ("eta", "爬升效率 η", "drone:eta_climb"),
    ("L0", "空载等效航程 L₀", "drone:range_empty_m"),
    ("LF", "满载等效航程 L_F", "drone:range_full_m"),
    ("m0", "空载质量 m₀", "drone:empty_mass_kg"),
    ("clear", "巡航净空 50 m", "const:cruise_clearance_m"),
]


def _solve_variant(target: str, factor: float) -> dict:
    from uavr.physics.arcs import get_arcs
    from uavr.solvers.q1 import pattern_ilp as PI
    from uavr.solvers.q1.model import build_instance

    scn = io.scenario()
    base_rho = scn.drone_types["A"].return_soc_min
    rho, arcs = None, io.arcs()
    if target == "rho":
        rho = base_rho * factor
    elif target.startswith("drone:"):
        f = target.split(":")[1]
        scn = replace(scn, drone_types={g: replace(dt, **{f: getattr(dt, f) * factor})
                                        for g, dt in scn.drone_types.items()})
    elif target.startswith("const:"):
        f = target.split(":")[1]
        scn = replace(scn, const=replace(scn.const, **{f: getattr(scn.const, f) * factor}))
        arcs = get_arcs(scn)
    inst = build_instance(scn, arcs, rho=rho)
    try:
        pl = PI.solve_lex(inst, ("sorties", "energy", "time"), ("A", "B", "C"))
    except (ValueError, RuntimeError) as e:          # 某区无可行模式
        return {"feasible": False, "sorties": np.nan, "energy_kwh": np.nan, "time_h": np.nan, "mix": str(e)}
    return {"feasible": True, "sorties": pl.sorties, "energy_kwh": pl.energy, "time_h": pl.time / 3600,
            "mix": ",".join(f"{g}{k}" for g, k in pl.type_mix().items())}


def tornado(fracs=(0.10, 0.20)) -> pd.DataFrame:
    """逐个参数乘以 (1 ∓ f) 重解最优方案口径（混合机队、架次→能耗→时间），f 取 fracs 中各值；另含基准行。"""
    fracs = tuple(float(f) for f in fracs)
    key = {"fracs": fracs, "params": [p[2] for p in PARAMS], "data": _mtime("q1_plan_mixed_lex.csv"), "v": 2}

    def compute():
        rows = [{"param": "base", "label": "基准", "frac": 0.0, "factor": 1.0, **_solve_variant("rho", 1.0)}]
        for k, lab, target in PARAMS:
            for f in fracs:
                for fac in (1 - f, 1 + f):
                    rows.append({"param": k, "label": lab, "frac": f, "factor": fac, **_solve_variant(target, fac)})
        return pd.DataFrame(rows)

    return _cached("tornado_" + "_".join(f"{f:g}" for f in fracs), key, compute)
