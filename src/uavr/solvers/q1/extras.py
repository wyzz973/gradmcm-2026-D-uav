"""问题一的扩展分析：交叉验证（思路 2/3/4）、返航余量参数分析与鲁棒性（思路 5）、资源占用（思路 6）。"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import occupancy as O
from . import parametric as PR
from .assign import plan_to_solution
from .model import Plan, Q1Instance


def run_all(inst: Q1Instance, plans: dict[str, Plan], fronts: dict, cfg: dict, timings: dict) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}

    # 思路 2/3/4：交叉验证
    try:
        from .xval import run_cross_validation
    except ImportError:
        run_cross_validation = None
    if run_cross_validation is not None:
        tt = time.perf_counter()
        tables.update(run_cross_validation(inst, plans, fronts))
        timings["xval_s"] = time.perf_counter() - tt

    # 思路 5：返航余量
    rs = cfg["rho_scan"]
    tt = time.perf_counter()
    steps, detail = PR.rho_steps(inst, rho_max=rs["max"])
    timings["rho_steps_s"] = time.perf_counter() - tt
    tables["q1_rho_steps.csv"] = steps
    tables["q1_rho_steps_by_area.csv"] = detail
    tables["q1_qstar_rho_curve.csv"] = PR.qstar_rho_curve(inst, np.round(np.arange(0.0, 0.4501, 0.0025), 6))
    tables["q1_rho_critical.csv"] = PR.critical_table(inst)
    tables["q1_elasticity.csv"] = PR.elasticity_table(inst)

    sol_main = plan_to_solution(inst, plans["mixed_lex"])
    rb = cfg["robustness"]
    tables["q1_robust_delta.csv"] = PR.robust_delta(sol_main, inst, steps, rb["delta"])
    tables["q1_robust_chance.csv"] = PR.robust_chance(inst, steps, sol_main, rb["chance_cv"], rb["chance_alpha"])
    tables["q1_robust_wind.csv"] = PR.robust_wind(sol_main, inst, rb["beaufort_ms"])
    rad, who = PR.plan_radius(sol_main, inst)
    tables["q1_robust_radius.csv"] = pd.DataFrame([{"plan_id": "mixed_lex", "delta_star": rad, "binding_sortie": who,
                                                    "rho_break": 1 - (1 - inst.rho) / (1 + rad)}])

    # 思路 6：资源占用
    sols = {pid: plan_to_solution(inst, pl) for pid, pl in plans.items()}
    tables["q1_occupancy.csv"] = O.occupancy_table(sols)
    tables["q1_energy_time_rate.csv"] = O.energy_to_time_rate(inst)
    tables["q1_occupancy_s008.csv"] = O.area_alternatives(fronts["S008"])

    # 口径稳健性："累计作业时间"改按纯飞行时间计
    tables["q1_robust_timedef.csv"] = time_definition_check(inst)
    return tables


def time_definition_check(inst: Q1Instance) -> pd.DataFrame:
    """把架次时间改为纯飞行时间（去程 + 回程，不含准备、装载、交接），重算字典序方案与全局 Pareto。"""
    from dataclasses import replace

    from ...physics.energy import arc_time
    from . import pattern_ilp as P

    scn = inst.scn
    alt = replace(inst, patterns={})
    for a, pats in inst.patterns.items():
        out, back = inst.arcs[(scn.depot_id, a)], inst.arcs[(a, scn.depot_id)]
        alt.patterns[a] = [replace(p, duration_s=arc_time(scn.drone_types[p.type_id], out).total_s
                                   + arc_time(scn.drone_types[p.type_id], back).total_s) for p in pats]
    rows = []
    for label, src in (("往返时间（含准备、装载、交接）", inst), ("纯飞行时间", alt)):
        for order in (("sorties", "energy", "time"), ("energy", "sorties", "time"), ("time", "sorties", "energy")):
            pl = P.solve_lex(src, order)
            rows.append({"time_definition": label, "kind": "lex:" + "→".join(order), "sorties": pl.sorties,
                         "energy_kwh": pl.energy, "time_h": pl.time / 3600,
                         "mix": ",".join(f"{g}{k}" for g, k in pl.type_mix().items())})
        fronts = {a: P.area_pareto(src, a) for a in scn.area_ids}
        for g in P.global_pareto(fronts):
            rows.append({"time_definition": label, "kind": "pareto", "sorties": g["sorties"],
                         "energy_kwh": g["energy_kwh"], "time_h": g["time_s"] / 3600, "mix": ""})
    return pd.DataFrame(rows)
