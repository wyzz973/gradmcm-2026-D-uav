"""问题一交叉验证：思路 1（模式 ILP）、2（标签 DP）、3（紧凑 MILP）、4（规则启发式）同题对比。

输出（由 pipeline 落盘到 results/q1/）：
  q1_xval_area.csv      逐区 × 方法：架次、能耗、时间、耗时、是否与思路 1 一致
  q1_xval_summary.csv   逐方法汇总：总架次、能耗、时间、耗时、能耗差距、是否全部一致
  q1_xval_orders.csv    其他目标顺序与单机型配置下，思路 1/2/3 的逐区一致性
  q1_pareto_dp.csv      思路 2 求得的逐区三目标 Pareto 集
  q1_pareto_compare.csv 思路 1（ε-约束）与思路 2（标签 DP）的逐区 Pareto 集是否相同
"""
from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pandas as pd

from . import pattern_ilp as P
from .compact_milp import solve_area_compact
from .heuristic import STAGES, solve_heuristic_area
from .label_dp import area_pareto_dp, solve_area_lex_dp
from .model import OBJECTIVES, AreaPlan, Plan, Q1Instance

EXACT = ("ilp_pattern", "label_dp", "compact_milp")
METHODS = EXACT + STAGES
_TOL_E = 1e-6
_TOL_T = 1e-6


def _matches(ap: AreaPlan, ref: AreaPlan) -> bool:
    return (ap.sorties == ref.sorties and abs(ap.energy - ref.energy) < _TOL_E and abs(ap.time - ref.time) < _TOL_T)


def _row(method: str, area: str, ap: AreaPlan, runtime: float, ref: AreaPlan) -> dict:
    return {"method": method, "area_id": area, "sorties": ap.sorties, "energy_kwh": ap.energy, "time_s": ap.time,
            "runtime_s": runtime, "matches_ilp": _matches(ap, ref),
            "patterns": "; ".join(f"{p.label()}×{k}" for p, k in ap.items)}


def _timed(fn, *args, **kwargs):
    t = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t


def _exact_solvers(inst: Q1Instance, area: str, order: Sequence[str], types: Sequence[str] | None):
    ilp, t1 = _timed(P.solve_area_lex, inst, area, order, types)
    dp, t2 = _timed(solve_area_lex_dp, inst, area, order, types)
    (cm, info), t3 = _timed(solve_area_compact, inst, area, order, types)
    return {"ilp_pattern": (ilp, t1), "label_dp": (dp, t2), "compact_milp": (cm, t3)}, info


def run_cross_validation(inst: Q1Instance, plans: dict[str, Plan], fronts: dict[str, list[P.ParetoPoint]]
                         ) -> dict[str, pd.DataFrame]:
    ref_plan = plans["mixed_lex"]
    rows = []
    for a in inst.scn.area_ids:
        ref = ref_plan.areas[a]
        res, _ = _exact_solvers(inst, a, OBJECTIVES, None)
        for m in EXACT:
            ap, t = res[m]
            rows.append(_row(m, a, ap, t, ref))
        hp, ht = solve_heuristic_area(inst, a)
        for s in STAGES:
            rows.append(_row(s, a, hp[s], ht[s], ref))
    area_df = pd.DataFrame(rows)

    ref_e = ref_plan.energy
    summ = []
    for m in METHODS:
        sub = area_df[area_df.method == m]
        summ.append({"method": m, "sorties": int(sub.sorties.sum()), "energy_kwh": sub.energy_kwh.sum(),
                     "time_s": sub.time_s.sum(), "time_h": sub.time_s.sum() / 3600, "runtime_s": sub.runtime_s.sum(),
                     "energy_gap_pct": 100 * (sub.energy_kwh.sum() - ref_e) / ref_e,
                     "all_areas_match": bool(sub.matches_ilp.all())})
    summary_df = pd.DataFrame(summ)

    # 其他目标顺序与单机型配置：三种精确方法逐区一致性
    configs = [(("energy", "sorties", "time"), None, "mixed_energy"),
               (("time", "sorties", "energy"), None, "mixed_time"),
               (OBJECTIVES, ("A",), "only_A"), (OBJECTIVES, ("B",), "only_B"), (OBJECTIVES, ("C",), "only_C")]
    orows = []
    for order, types, pid in configs:
        for a in inst.scn.area_ids:
            res, info = _exact_solvers(inst, a, order, types)
            ref = plans[pid].areas[a] if pid in plans else res["ilp_pattern"][0]
            ilp = res["ilp_pattern"][0]
            orows.append({"config": pid, "area_id": a, "sorties": ilp.sorties, "energy_kwh": ilp.energy,
                          "time_s": ilp.time,
                          "dp_match": _matches(res["label_dp"][0], ilp),
                          "compact_match": _matches(res["compact_milp"][0], ilp),
                          "plan_match": _matches(ilp, ref),
                          "runtime_ilp_s": res["ilp_pattern"][1], "runtime_dp_s": res["label_dp"][1],
                          "runtime_compact_s": res["compact_milp"][1]})
    orders_df = pd.DataFrame(orows)

    # Pareto：标签 DP vs ε-约束
    prow, crow = [], []
    for a in inst.scn.area_ids:
        dp_pts = area_pareto_dp(inst, a)
        for p in dp_pts:
            prow.append({"area_id": a, "sorties": p.sorties, "energy_kwh": p.energy, "time_s": p.time,
                         "patterns": "; ".join(f"{q.label()}×{k}" for q, k in p.plan.items)})
        il = sorted(q.vec() for q in fronts[a])
        dv = sorted(q.vec() for q in dp_pts)
        same = len(il) == len(dv) and all(np.allclose(x, y, atol=1e-6) for x, y in zip(il, dv, strict=True))
        crow.append({"area_id": a, "n_points_ilp": len(il), "n_points_dp": len(dv), "identical": same})
    return {"q1_xval_area.csv": area_df, "q1_xval_summary.csv": summary_df, "q1_xval_orders.csv": orders_df,
            "q1_pareto_dp.csv": pd.DataFrame(prow), "q1_pareto_compare.csv": pd.DataFrame(crow)}
