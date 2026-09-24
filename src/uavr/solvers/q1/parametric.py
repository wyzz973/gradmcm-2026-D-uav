"""思路 5：返航安全余量 ρ 的精确参数分析 + 鲁棒解释。

断点定理：模式 p（机型 g、载重 w）在 ρ ≤ ρ_c(g,w) = 1 − E_rt(g,w)/E_use 时可行。可行模式集只在 {ρ_c} 处变化，
故最优方案是 ρ 的分段常数函数。对区间 (c_k, c_{k+1}]，可行集 = {p : ρ_c(p) ≥ c_{k+1}}。
加速：ρ 增大时可行集只减不增；若当前最优方案用到的模式仍全部可行，它仍然字典序最优，无需重解。

鲁棒解释：
- 能耗相对偏差 δ（实际 = (1+δ)·名义）等价于余量 ρ_eff = 1 − (1−ρ)/(1+δ)；方案的鲁棒半径 δ* = min_p (1−ρ)E/E_p − 1。
- 机会约束（情景）：E ~ N(E_nom, (cv·E_nom)²)，P(E ≤ (1−ρ)E_use) ≥ 1−α ⟺ ρ_eff = 1 − (1−ρ)/(1 + z_{1−α}·cv)。
- 抗风（模型外延）：空速不变、地速 = v ∓ w，水平能耗按 v/(v∓w) 放大；求使返航余量仍满足的最大稳定风速。
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import norm

from ...domain.solution import Solution
from ...io.schema import KIND_ORDER
from ...physics.energy import d_arc_energy_dq, direct_trip_energy, max_safe_payload
from .model import OBJECTIVES, Pattern, Q1Instance, make_pattern

FLEETS = {"mixed": ("A", "B", "C"), "only_A": ("A",), "only_B": ("B",), "only_C": ("C",)}
_TOL = 1e-12


# ---------------------------------------------------------------------------
# 模式全集（不含能量约束）与临界余量
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UPattern:
    pattern: Pattern
    rho_c: float          # 该模式可行的最大 ρ


def universe(inst: Q1Instance, area: str, types: Sequence[str]) -> list[UPattern]:
    scn = inst.scn
    out = []
    for g in types:
        dt = scn.drone_types[g]
        for counts in itertools.product(*[range(n + 1) for n in inst.demand[area]]):
            if sum(counts) == 0:
                continue
            w = sum(n * inst.unit_w[k] for n, k in zip(counts, KIND_ORDER, strict=True))
            v = sum(n * inst.unit_v[k] for n, k in zip(counts, KIND_ORDER, strict=True))
            if w > dt.max_payload_kg + 1e-9 or v > dt.max_volume_m3 + 1e-9:
                continue
            p = make_pattern(scn, inst.arcs, area, g, counts, inst.unit_w, inst.unit_v)
            out.append(UPattern(p, 1.0 - p.energy_kwh / dt.energy_kwh))
    return out


def _lex(pats: list[Pattern], demand, order=OBJECTIVES):
    if not pats:
        return None
    A = np.array([p.counts for p in pats], float).T
    cons = [LinearConstraint(A, np.array(demand, float), np.array(demand, float))]
    res = None
    for obj in order:
        c = np.array([p.cost(obj) for p in pats])
        res = milp(c=c, constraints=cons, integrality=np.ones(len(pats)), bounds=Bounds(0, np.inf))
        if not res.success:
            return None
        cons.append(LinearConstraint(c[None, :], -np.inf, res.fun + max(1e-7, abs(res.fun) * 1e-9)))
    x = np.round(res.x).astype(int)
    return [(pats[k], int(x[k])) for k in np.nonzero(x)[0]]


def area_rho_path(inst: Q1Instance, area: str, types: Sequence[str], rho_max: float) -> list[dict]:
    """单区在 [0, rho_max] 上的分段最优方案：[{lo, hi, feasible, items}]。"""
    U = universe(inst, area, types)
    cs = sorted({u.rho_c for u in U if 0.0 < u.rho_c <= rho_max})
    reps = cs + [rho_max] if (not cs or cs[-1] < rho_max) else cs
    pieces, lo, cur = [], 0.0, None
    for hi in reps:
        feas = [u.pattern for u in U if u.rho_c >= hi - _TOL]
        need = cur is None or any(p not in feas for p, _ in cur)
        if need:
            cur = _lex(feas, inst.demand[area])
        pieces.append({"lo": lo, "hi": hi, "feasible": cur is not None, "items": cur})
        lo = hi
        if cur is None:          # 可行集只减不增，此后一直不可行
            if hi < rho_max:
                pieces.append({"lo": hi, "hi": rho_max, "feasible": False, "items": None})
            break
    return pieces


def _totals(items) -> tuple[int, float, float, dict]:
    s = sum(k for _, k in items)
    e = sum(p.energy_kwh * k for p, k in items)
    t = sum(p.duration_s * k for p, k in items)
    mix: dict[str, int] = {}
    for p, k in items:
        mix[p.type_id] = mix.get(p.type_id, 0) + k
    return s, e, t, mix


def rho_steps(inst: Q1Instance, rho_max: float = 0.40) -> tuple[pd.DataFrame, pd.DataFrame]:
    """四种机队的全局 ρ 阶梯（合并相同方案的相邻区间）与逐区分段明细。"""
    steps, detail = [], []
    for fleet, types in FLEETS.items():
        paths = {a: area_rho_path(inst, a, types, rho_max) for a in inst.scn.area_ids}
        for a, pcs in paths.items():
            for pc in pcs:
                s, e, t, mix = _totals(pc["items"]) if pc["feasible"] else (np.nan, np.nan, np.nan, {})
                detail.append({"fleet": fleet, "area_id": a, "rho_lo": pc["lo"], "rho_hi": pc["hi"],
                               "feasible": pc["feasible"], "sorties": s, "energy_kwh": e, "time_s": t,
                               "mix": ",".join(f"{g}{k}" for g, k in sorted(mix.items()))})
        bps = sorted({pc["hi"] for pcs in paths.values() for pc in pcs})
        rows, lo = [], 0.0
        for hi in bps:
            tot_s, tot_e, tot_t, mix, ok = 0, 0.0, 0.0, {}, True
            for pcs in paths.values():
                pc = next(p for p in pcs if p["hi"] >= hi - _TOL)
                if not pc["feasible"]:
                    ok = False
                    break
                s, e, t, m = _totals(pc["items"])
                tot_s, tot_e, tot_t = tot_s + s, tot_e + e, tot_t + t
                for g, k in m.items():
                    mix[g] = mix.get(g, 0) + k
            rows.append({"fleet": fleet, "rho_lo": lo, "rho_hi": hi, "feasible": ok,
                         "sorties": tot_s if ok else np.nan, "energy_kwh": tot_e if ok else np.nan,
                         "time_s": tot_t if ok else np.nan,
                         "mix": ",".join(f"{g}{k}" for g, k in sorted(mix.items())) if ok else ""})
            lo = hi
        # 合并相邻相同区间
        merged = []
        for r in rows:
            if merged and merged[-1]["feasible"] == r["feasible"] and (
                    (not r["feasible"]) or (merged[-1]["sorties"] == r["sorties"]
                                            and abs(merged[-1]["energy_kwh"] - r["energy_kwh"]) < 1e-9
                                            and abs(merged[-1]["time_s"] - r["time_s"]) < 1e-6)):
                merged[-1]["rho_hi"] = r["rho_hi"]
            else:
                merged.append(dict(r))
        steps += merged
    return pd.DataFrame(steps), pd.DataFrame(detail)


def step_value(steps: pd.DataFrame, fleet: str, rho: float) -> pd.Series:
    sub = steps[steps.fleet == fleet]
    hit = sub[(sub.rho_lo < rho + _TOL) & (rho <= sub.rho_hi + _TOL)]
    if rho <= 0:
        hit = sub.iloc[:1]
    return hit.iloc[0]


# ---------------------------------------------------------------------------
# 最大安全载荷曲线、临界余量、弹性
# ---------------------------------------------------------------------------
def qstar_rho_curve(inst: Q1Instance, rhos: np.ndarray) -> pd.DataFrame:
    scn, arcs = inst.scn, inst.arcs
    rows = []
    for a in scn.area_ids:
        out, back = arcs[(scn.depot_id, a)], arcs[(a, scn.depot_id)]
        for g in ("A", "B", "C"):
            dt = scn.drone_types[g]
            for r in rhos:
                rows.append({"rho": float(r), "area_id": a, "type_id": g,
                             "q_star_kg": max_safe_payload(dt, out, back, scn.const, float(r))})
    return pd.DataFrame(rows)


def critical_table(inst: Q1Instance) -> pd.DataFrame:
    scn, arcs = inst.scn, inst.arcs
    rows = []
    for a in scn.area_ids:
        out, back = arcs[(scn.depot_id, a)], arcs[(a, scn.depot_id)]
        for g in ("A", "B", "C"):
            dt = scn.drone_types[g]
            U = universe(inst, a, (g,))
            wmax = max(u.pattern.weight_kg for u in U)
            rc = {q: 1.0 - direct_trip_energy(dt, out, back, q, scn.const) / dt.energy_kwh
                  for q in (dt.max_payload_kg, 14.0, 0.0, wmax)}
            rows.append({"area_id": a, "type_id": g, "rho_full": rc[dt.max_payload_kg], "rho_14kg": rc[14.0],
                         "rho_empty": rc[0.0], "realizable_max_kg": wmax, "rho_realizable_max": rc[wmax]})
    return pd.DataFrame(rows)


def elasticity_table(inst: Q1Instance) -> pd.DataFrame:
    """ρ=当前值处 dq*/dρ（kg/百分点）：E_out(q*) + E_back = (1−ρ)E ⇒ dq*/dρ = −E / E_out'(q*)。"""
    scn, arcs = inst.scn, inst.arcs
    rows = []
    for a in scn.area_ids:
        out = arcs[(scn.depot_id, a)]
        for g in ("A", "B", "C"):
            dt = scn.drone_types[g]
            qs = inst.qstar[(a, g)]
            capped = qs >= dt.max_payload_kg - 1e-9
            el = 0.0 if capped else -dt.energy_kwh / d_arc_energy_dq(dt, out, qs, scn.const) / 100.0
            rows.append({"area_id": a, "type_id": g, "q_star_kg": qs, "capped_by_Q": capped,
                         "dq_drho_kg_per_pct": el})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 鲁棒解释：δ、机会约束、风
# ---------------------------------------------------------------------------
def plan_radius(sol: Solution, inst: Q1Instance) -> tuple[float, str]:
    best = (math.inf, "")
    for s in sol.sorties:
        dt = inst.scn.drone_types[s.type_id]
        r = (1 - inst.rho) * dt.energy_kwh / s.energy_kwh - 1
        if r < best[0]:
            best = (r, s.sortie_id)
    return best


def robust_delta(sol: Solution, inst: Q1Instance, steps: pd.DataFrame, deltas: Sequence[float]) -> pd.DataFrame:
    rad, _ = plan_radius(sol, inst)
    rows = []
    for d in [0.0, *deltas]:
        rho_eff = 1 - (1 - inst.rho) / (1 + d)
        sv = step_value(steps, "mixed", rho_eff)
        rows.append({"delta": d, "rho_eff": rho_eff, "plan_feasible": d <= rad + 1e-12,
                     "feasible": bool(sv.feasible), "sorties": sv.sorties, "energy_kwh": sv.energy_kwh})
    return pd.DataFrame(rows)


def robust_chance(inst: Q1Instance, steps: pd.DataFrame, sol: Solution, cvs, alphas) -> pd.DataFrame:
    rad, _ = plan_radius(sol, inst)
    rows = []
    for cv in cvs:
        for al in alphas:
            z = float(norm.ppf(1 - al))
            d = z * cv
            rho_eff = 1 - (1 - inst.rho) / (1 + d)
            sv = step_value(steps, "mixed", rho_eff)
            rows.append({"cv": cv, "alpha": al, "z": z, "equiv_delta": d, "rho_eff": rho_eff,
                         "plan_feasible": d <= rad + 1e-12, "feasible": bool(sv.feasible),
                         "sorties": sv.sorties, "energy_kwh": sv.energy_kwh})
    return pd.DataFrame(rows)


def _max_w(f, cap, v, increasing_from_zero=True) -> float:
    """f(w) 在 [0, v) 上凸；返回满足 f(w) ≤ cap 的最大 w。"""
    ws = np.linspace(0, v * 0.999, 4000)
    vals = np.array([f(w) for w in ws])
    ok = vals <= cap
    if not ok[0]:
        return 0.0
    if ok.all():
        return float(ws[-1])
    k = int(np.argmax(~ok))       # 第一个不满足的位置
    lo, hi = ws[k - 1], ws[k]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) <= cap else (lo, mid)
    return float(lo)


def wind_trip_energy(w: float, e_out: float, e_back: float, e_up: float, v: float, mode: str) -> float:
    """稳定风速 w 下的往返能耗：head_out（去程逆风、回程顺风）/ head_back（反之）/ cross（侧风）。"""
    if mode == "head_out":
        return e_out * v / (v - w) + e_back * v / (v + w) + e_up
    if mode == "head_back":
        return e_out * v / (v + w) + e_back * v / (v - w) + e_up
    return (e_out + e_back) * v / math.sqrt(v * v - w * w) + e_up


def robust_wind(sol: Solution, inst: Q1Instance, beaufort: dict[str, float]) -> pd.DataFrame:
    from functools import partial

    rows = []
    levels = sorted(beaufort.items(), key=lambda kv: kv[1])
    for s in sol.sorties:
        dt = inst.scn.drone_types[s.type_id]
        v = dt.v_cruise_ms
        cap = (1 - inst.rho) * dt.energy_kwh
        out, back = s.legs[0], s.legs[1]
        base = {"e_out": out.e_hor_kwh, "e_back": back.e_hor_kwh, "e_up": out.e_up_kwh + back.e_up_kwh, "v": v}
        wa, wb, wc = (_max_w(partial(wind_trip_energy, **base, mode=m), cap, v)
                      for m in ("head_out", "head_back", "cross"))
        wmax = min(wa, wb, wc)
        lvl = "<" + levels[0][0]
        for name, lo in levels:
            if wmax >= lo:
                lvl = name
        rows.append({"sortie_id": s.sortie_id, "area_id": s.stops[0].area_id, "type_id": s.type_id,
                     "weight_kg": s.weight_kg, "energy_kwh": s.energy_kwh, "soc_end_pct": 100 * s.soc_end,
                     "w_head_out_ms": wa, "w_head_back_ms": wb, "w_cross_ms": wc, "w_max_ms": wmax, "beaufort": lvl})
    return pd.DataFrame(rows)
