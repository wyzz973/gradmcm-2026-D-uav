"""问题一总流程：1.1 最大安全载荷 → 1.2/1.3 组批与多目标 → 交叉验证 → 1.4 返航余量分析 → 落盘。

输出目录 results/q1/（每次运行同时在 experiments/q1/<run_id>/ 留存配置快照与摘要）。
文件清单见 docs/04_数据结构.md。
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from ...config import get_paths, load_config
from ...domain.solution import Solution
from ...io.dataset import load_scenario
from ...io.schema import KIND_ORDER
from ...physics.arcs import arcs_frame, get_arcs
from ...physics.energy import critical_rho, direct_trip_energy
from . import pattern_ilp as P
from .assign import plan_to_solution
from .model import OBJECTIVES, Plan, Q1Instance, build_instance

PLAN_SPECS = [
    # plan_id, 目标顺序, 机型, 说明
    ("mixed_lex", ("sorties", "energy", "time"), ("A", "B", "C"), "混合机型，字典序：架次→能耗→时间（推荐方案）"),
    ("mixed_energy", ("energy", "sorties", "time"), ("A", "B", "C"), "混合机型，能耗优先"),
    ("mixed_time", ("time", "sorties", "energy"), ("A", "B", "C"), "混合机型，时间优先"),
    ("only_A", ("sorties", "energy", "time"), ("A",), "只用 A 型"),
    ("only_B", ("sorties", "energy", "time"), ("B",), "只用 B 型"),
    ("only_C", ("sorties", "energy", "time"), ("C",), "只用 C 型"),
]


def _out_dir() -> Path:
    d = get_paths().results / "q1"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(_out_dir() / name, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 1.1 最大安全载荷
# ---------------------------------------------------------------------------
def qstar_table(inst: Q1Instance) -> pd.DataFrame:
    scn, arcs = inst.scn, inst.arcs
    rows = []
    for a in scn.area_ids:
        out, back = arcs[(scn.depot_id, a)], arcs[(a, scn.depot_id)]
        for g in inst.types:
            dt = scn.drone_types[g]
            qs = inst.qstar[(a, g)]
            pats = [p for p in inst.patterns[a] if p.type_id == g]
            best = max(pats, key=lambda p: (p.weight_kg, -p.volume_m3)) if pats else None
            e_full = direct_trip_energy(dt, out, back, dt.max_payload_kg, scn.const)
            rows.append({
                "area_id": a, "type_id": g, "d_out_m": out.d_m, "cruise_alt_m": out.cruise_alt_m,
                "climb_out_m": out.climb_m, "descent_out_m": out.descent_m,
                "q_star_kg": qs, "q_star_is_Q": bool(qs >= dt.max_payload_kg - 1e-9),
                "limit": "最大载货质量" if qs >= dt.max_payload_kg - 1e-9 else "返航能量",
                "realizable_max_kg": best.weight_kg if best else 0.0,
                "realizable_pattern": best.label() if best else "",
                "realizable_volume_m3": best.volume_m3 if best else 0.0,
                "e_empty_kwh": direct_trip_energy(dt, out, back, 0.0, scn.const),
                "e_full_kwh": e_full, "soc_full_pct": 100 * (1 - e_full / dt.energy_kwh),
                "rho_crit_full": critical_rho(dt, out, back, dt.max_payload_kg, scn.const),
                "rho_crit_14kg": critical_rho(dt, out, back, 14.0, scn.const),
                "rho_crit_empty": critical_rho(dt, out, back, 0.0, scn.const),
            })
    return pd.DataFrame(rows)


def patterns_table(inst: Q1Instance) -> pd.DataFrame:
    rows = []
    for a, pats in inst.patterns.items():
        for p in pats:
            rows.append({"area_id": a, "type_id": p.type_id, "label": p.label(),
                         **{f"n_{k}": n for k, n in zip(KIND_ORDER, p.counts, strict=True)},
                         "n_boxes": p.n_boxes, "weight_kg": p.weight_kg, "volume_m3": p.volume_m3,
                         "energy_kwh": p.energy_kwh, "duration_s": p.duration_s, "soc_end_pct": 100 * p.soc_end,
                         "charge_s": p.charge_s})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1.2 / 1.3 组批与多目标
# ---------------------------------------------------------------------------
def solve_plans(inst: Q1Instance) -> dict[str, Plan]:
    return {pid: P.solve_lex(inst, order, types, pid, desc) for pid, order, types, desc in PLAN_SPECS}


def plan_area_table(plans: dict[str, Plan]) -> pd.DataFrame:
    rows = []
    for pid, pl in plans.items():
        for a, ap in pl.areas.items():
            rows.append({"plan_id": pid, "area_id": a, "sorties": ap.sorties, "energy_kwh": ap.energy,
                         "time_s": ap.time, "mix": ",".join(f"{g}{k}" for g, k in sorted(ap.type_mix().items())),
                         "patterns": "; ".join(f"{p.label()}×{k}" for p, k in ap.items)})
    return pd.DataFrame(rows)


def pareto_tables(inst: Q1Instance) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    fronts = {a: P.area_pareto(inst, a) for a in inst.scn.area_ids}
    rows = [{"method": "ilp_epsilon", "area_id": a, "sorties": p.sorties, "energy_kwh": p.energy, "time_s": p.time,
             "patterns": "; ".join(f"{q.label()}×{k}" for q, k in p.plan.items)}
            for a, pts in fronts.items() for p in pts]
    glob = P.global_pareto(fronts)
    grows = [{"sorties": g["sorties"], "energy_kwh": g["energy_kwh"], "time_s": g["time_s"],
              "time_h": g["time_s"] / 3600,
              "differs_from_min_sorties": ",".join(a for a, p in g["choice"].items() if p is not fronts[a][0])}
             for g in glob]
    return pd.DataFrame(rows), pd.DataFrame(grows), fronts


def lp_certificate(inst: Q1Instance, plan: Plan) -> pd.DataFrame:
    rows = []
    for a in inst.scn.area_ids:
        lp = P.lp_bound_sorties(inst, a)
        rows.append({"area_id": a, "lp_bound": lp, "lp_ceil": math.ceil(lp - 1e-9), "ip_opt": plan.areas[a].sorties})
    df = pd.DataFrame(rows)
    df["tight"] = df.lp_ceil == df.ip_opt
    return df


# ---------------------------------------------------------------------------
# 总入口
# ---------------------------------------------------------------------------
def run(rho: float | None = None, extras: bool = True) -> dict:
    t0 = time.perf_counter()
    cfg = load_config("q1")
    scn = load_scenario()
    arcs = get_arcs(scn)
    inst = build_instance(scn, arcs, rho=rho if rho is not None else cfg.get("rho"))
    timings = {}

    tt = time.perf_counter()
    q_tab = qstar_table(inst)
    pat_tab = patterns_table(inst)
    timings["qstar_patterns_s"] = time.perf_counter() - tt

    tt = time.perf_counter()
    plans = solve_plans(inst)
    timings["plans_s"] = time.perf_counter() - tt
    summary = pd.DataFrame([pl.summary() for pl in plans.values()])

    tt = time.perf_counter()
    par_area, par_glob, fronts = pareto_tables(inst)
    timings["pareto_s"] = time.perf_counter() - tt
    lpc = lp_certificate(inst, plans["mixed_lex"])

    meta = {"conventions_version": cfg["conventions_version"], "rho": inst.rho,
            "created": datetime.now().isoformat(timespec="seconds"), "solver": "scipy.optimize.milp (HiGHS)"}
    solutions: dict[str, Solution] = {pid: plan_to_solution(inst, pl, meta) for pid, pl in plans.items()}

    out = {"inst": inst, "plans": plans, "solutions": solutions, "fronts": fronts,
           "tables": {"q1_qstar.csv": q_tab, "q1_patterns.csv": pat_tab, "q1_plans_summary.csv": summary,
                      "q1_plans_by_area.csv": plan_area_table(plans), "q1_pareto_area.csv": par_area,
                      "q1_pareto_global.csv": par_glob, "q1_lp_certificate.csv": lpc,
                      "q1_arcs.csv": arcs_frame(arcs)}}

    if extras:
        from . import extras as X  # 交叉验证、返航余量分析、资源占用（见 extras.py）

        out["tables"].update(X.run_all(inst, plans, fronts, cfg, timings))

    # 落盘
    for name, df in out["tables"].items():
        _csv(df, name)
    for pid, sol in solutions.items():
        sol.to_json(_out_dir() / f"q1_solution_{pid}.json")
        _csv(sol.sorties_frame(), f"q1_plan_{pid}.csv")
    timings["total_s"] = time.perf_counter() - t0
    key = {
        "rho": inst.rho, "n_patterns": int(len(pat_tab)),
        "main": plans["mixed_lex"].summary(),
        "plans": {pid: pl.summary() for pid, pl in plans.items()},
        "pareto_global": par_glob.drop(columns=["differs_from_min_sorties"]).to_dict("records"),
        "lp_bound_sum": float(lpc.lp_bound.sum()), "lp_ceil_sum": int(lpc.lp_ceil.sum()),
        "timings_s": timings, "meta": meta,
    }
    (_out_dir() / "q1_summary.json").write_text(json.dumps(key, ensure_ascii=False, indent=1, default=float),
                                                 encoding="utf-8")
    out["summary"] = key
    return out


def objectives_of(plan: Plan) -> tuple[float, float, float]:
    return plan.objectives()


__all__ = ["run", "OBJECTIVES"]
