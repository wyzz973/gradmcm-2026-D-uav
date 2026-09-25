"""问题二主流程：ALNS（思路三）↔ 候选池 CP-SAT（思路二）迭代匹配启发式，外加权衡分析与存档。

1. 多种子 ALNS 各自独立求解，记录最好解与"被接受过的解"中出现的全部架次模板；
2. 候选池 = 全部单点模板 ∪ ALNS 档案模板；CP-SAT 在池内按字典序（完成时间 → 能耗 → 架次，准时约束下）精确重组；
3. 以 CP-SAT 解为起点再跑 ALNS 扩充候选池，再次 CP-SAT，直到不再改进（迭代记录存档）；
4. 权衡分析（ε-约束，均在候选池内精确求解）：完成时间—能耗前沿、最少能耗 / 最少架次 / 最早送达三个单目标方案，
   以及放开"准时"约束后的完成时间，量化及时性的代价；
5. 资源弹性：某机型无人机或电池 ±1 后在同一候选池上重解；
6. 生成完整方案（资源编号、逐箱送达、时间线），导出与存档；方案分析（资源使用、送达进度、与问题一对照）
   与"完成时间 ≤ 本方案"条件下的能耗、架次下界由 analyze()、final_bounds() 从存档结果生成。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from ...config import get_paths
from ...domain.solution import Solution
from ...io.dataset import load_scenario
from ...physics.arcs import get_arcs
from .alns import ALNS, ALNSConfig, specs_to_tpls
from .cpsat import ENERGY_SCALE, solve_cpsat
from .model import Q2Instance, Template, build_instance
from .pool import single_stop
from .schedule import Metrics, decode, metrics
from .solution import build_solution, left_shift, templates_of

# 资源弹性的情形：(机型, "drones" | "batt", 变化量)
SENS_CASES = [("A", "drones", -1), ("A", "drones", 1), ("B", "drones", -1), ("B", "drones", 1),
              ("C", "drones", -1), ("C", "drones", 1), ("A", "batt", -1), ("A", "batt", 1),
              ("B", "batt", -1), ("B", "batt", 1), ("C", "batt", -1), ("C", "batt", 1)]


def out_dir() -> Path:
    d = get_paths().results / "q2"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _mrow(m: Metrics, **extra) -> dict:
    return {**extra, "hard_viol_s": m.hard_viol_s, "tardiness": round(m.tardiness, 3),
            "makespan_s": round(m.makespan_s, 1), "energy_kwh": round(m.energy_kwh, 4), "sorties": m.sorties,
            "wmean_delivery_s": round(m.wmean_delivery_s, 1),
            **{f"n_{g}": v["sorties"] for g, v in m.by_type.items()}}


def specs_from_chosen(chosen: list[tuple[Template, float]]) -> list[list]:
    return [[t.type_id, list(t.route), [list(ld) for ld in t.loads]] for t, _ in chosen]


def run_alns_batch(inst: Q2Instance, seeds, iters: int, init=None, time_limit_s: float = 120.0, log=print):
    best, archive, rows = None, {}, []
    for sd in seeds:
        al = ALNS(inst, ALNSConfig(iters=iters, seed=sd, time_limit_s=time_limit_s))
        res = al.run(init)
        archive.update(al.archive)
        for t in specs_to_tpls(inst, res.specs):
            archive[t.key()] = t
        rows.append(_mrow(res.metrics, seed=sd, runtime_s=round(res.runtime_s, 1), start="given" if init else "construct"))
        log(f"  ALNS seed {sd}: 完成 {res.metrics.makespan_s:.0f} s，能耗 {res.metrics.energy_kwh:.2f} kWh，"
            f"{res.metrics.sorties} 架次，延误 {res.metrics.tardiness:.1f}（{res.runtime_s:.0f} s）")
        if best is None or res.metrics.key() < best.metrics.key():
            best = res
    return best, archive, rows


def chosen_metrics(inst: Q2Instance, chosen) -> tuple[list, Metrics]:
    sch = left_shift(inst, chosen)
    return sch, metrics(inst, sch)


def load_price_and_branch(inst: Q2Instance) -> list[tuple[Template, float]] | None:
    """读取思路一（列生成 + 价格与分支）给出的方案（results/q2/bounds/price_and_branch_best_schedule.csv）。"""
    f = get_paths().results / "q2" / "bounds" / "price_and_branch_best_schedule.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, encoding="utf-8-sig")
    out = []
    for r in df.itertuples():
        route = [inst.area_index(a) for a in str(r.route).split(",")]
        loads = [[int(v) for v in part.split(",")] for part in str(r.loads).split(";")]
        out.append((inst.evaluate(r.type_id, route, loads), float(r.start_s)))
    return out


def matheuristic(inst: Q2Instance, rounds: int = 3, seeds0=range(8), iters0: int = 3000, seeds_r=range(100, 104),
                 iters_r: int = 2000, cp_limits=(180, 90, 45), log=print) -> dict:
    t0 = time.perf_counter()
    base = single_stop(inst)
    log("第 0 轮：多种子 ALNS（从构造解出发）")
    best_alns, archive, alns_rows = run_alns_batch(inst, seeds0, iters0, log=log)
    tpls = specs_to_tpls(inst, best_alns.specs)
    sch0 = decode(inst, tpls, best_alns.order)
    incumbent = [(x.tpl, x.start_s) for x in sch0]
    inc_sch, inc_m = chosen_metrics(inst, incumbent)
    hist = [{"round": 0, "method": "ALNS 多种子最好", "pool": None, **_mrow(inc_m)}]
    pool = dict(base)
    pool.update(archive)
    pb = load_price_and_branch(inst)
    if pb:
        pb_sch, pb_m = chosen_metrics(inst, pb)
        hist.append({"round": 0, "method": "列生成 + 价格与分支", "pool": None, **_mrow(pb_m)})
        for t, _ in pb:
            pool[t.key()] = t
        log(f"  价格与分支方案：完成 {pb_m.makespan_s:.0f} s，能耗 {pb_m.energy_kwh:.2f} kWh，{pb_m.sorties} 架次")
        if pb_m.key() < inc_m.key():
            incumbent, inc_sch, inc_m = [(x.tpl, x.start_s) for x in pb_sch], pb_sch, pb_m
    cp_rows = []
    for r in range(1, rounds + 1):
        log(f"第 {r} 轮：CP-SAT 重组（候选池 {len(pool)} 个模板）")
        res = solve_cpsat(inst, list(pool.values()), hint=incumbent, time_limits=cp_limits, seed=r)
        cp_rows.append({"round": r, "pool": len(pool), "intervals": res.n_intervals, "runtime_s": round(res.runtime_s, 1),
                        "status": json.dumps(res.status, ensure_ascii=False)})
        if not res.ok:
            log("  CP-SAT 未得到可行解，停止迭代")
            break
        sch, m = chosen_metrics(inst, res.chosen)
        hist.append({"round": r, "method": "CP-SAT 重组", "pool": len(pool), **_mrow(m)})
        log(f"  CP-SAT：完成 {m.makespan_s:.0f} s，能耗 {m.energy_kwh:.2f} kWh，{m.sorties} 架次（{res.runtime_s:.0f} s）")
        improved = m.key() < inc_m.key()
        if improved:
            incumbent, inc_sch, inc_m = [(x.tpl, x.start_s) for x in sch], sch, m
        if r == rounds:
            break
        log(f"第 {r} 轮：以当前最好解为起点的 ALNS 扩充候选池")
        b2, arch2, rows2 = run_alns_batch(inst, [s + 10 * r for s in seeds_r], iters_r,
                                          init=specs_from_chosen(incumbent), log=log)
        alns_rows += [{**x, "round": r} for x in rows2]
        n_before = len(pool)
        pool.update(arch2)
        if b2.metrics.key() < inc_m.key():
            tp2 = specs_to_tpls(inst, b2.specs)
            s2 = decode(inst, tp2, b2.order)
            incumbent = [(x.tpl, x.start_s) for x in s2]
            inc_sch, inc_m = chosen_metrics(inst, incumbent)
            hist.append({"round": r, "method": "ALNS（从 CP-SAT 解出发）", "pool": len(pool), **_mrow(inc_m)})
        if len(pool) == n_before and not improved:
            log("  候选池不再扩充且未改进，停止迭代")
            break
    return {"incumbent": incumbent, "schedule": inc_sch, "metrics": inc_m, "pool": pool, "history": hist,
            "alns_runs": alns_rows, "cp_runs": cp_rows, "runtime_s": time.perf_counter() - t0,
            "best_alns": best_alns}


def tradeoffs(inst: Q2Instance, pool: dict, incumbent, main_m: Metrics, step: int = 300, n_steps: int = 8,
              limits=(90, 60), log=print) -> dict:
    """ε-约束权衡分析（候选池内）。"""
    plist = list(pool.values())
    rows = []

    def rec(tag, res, extra=None):
        if not res.ok:
            rows.append({"case": tag, **(extra or {}), "status": "infeasible"})
            return None
        _, m = chosen_metrics(inst, res.chosen)
        rows.append({"case": tag, **(extra or {}), **_mrow(m), "status": res.status[-1]["status"]})
        return m

    # 1) 完成时间上限 → 最少能耗（准时）：完成时间—能耗前沿
    base_c = int(round(main_m.makespan_s))
    for j in range(n_steps + 1):
        cap = base_c + j * step
        log(f"  前沿：完成时间 ≤ {cap} s → 最少能耗")
        res = solve_cpsat(inst, plist, hint=incumbent, stages=("energy", "sorties"), time_limits=limits,
                          caps={"makespan": cap})
        rec("makespan_cap→min_energy", res, {"cap_makespan_s": cap})
    # 2) 三个单目标方案（准时）
    for tag, stages in (("min_energy", ("energy", "makespan", "sorties")),
                        ("min_sorties", ("sorties", "energy", "makespan")),
                        ("min_wdelivery", ("wdelivery", "makespan", "energy"))):
        log(f"  单目标：{tag}")
        res = solve_cpsat(inst, plist, hint=incumbent, stages=stages, time_limits=(limits[0],) + (limits[1],) * 2)
        rec(tag, res)
    # 3) 放开准时约束：最短完成时间（量化及时性的代价）
    log("  放开准时约束：最短完成时间")
    res = solve_cpsat(inst, plist, hint=incumbent, on_time=False, stages=("makespan", "tardiness", "energy"),
                      time_limits=(limits[0], limits[1], limits[1]))
    rec("relax_on_time→min_makespan", res)
    return {"table": pd.DataFrame(rows)}


def run(quick: bool = False, log=print) -> dict:
    t0 = time.perf_counter()
    scn = load_scenario()
    arcs = get_arcs(scn)
    inst = build_instance(scn, arcs)
    od = out_dir()
    if quick:
        mh = matheuristic(inst, rounds=2, seeds0=range(3), iters0=800, seeds_r=range(100, 102), iters_r=600,
                          cp_limits=(60, 30, 20), log=log)
    else:
        mh = matheuristic(inst, log=log)
    main_m: Metrics = mh["metrics"]
    sol = build_solution(inst, mh["schedule"], "main", "问题二方案：字典序（硬约束 → 加权延误 → 完成时间 → 能耗 → 架次）",
                         meta={"method": "ALNS ↔ CP-SAT 迭代匹配启发式", "runtime_s": round(mh["runtime_s"], 1),
                               "pool_size": len(mh["pool"])})
    sol.to_json(od / "q2_solution_main.json")
    # 最好 ALNS 单独存档（交叉验证用）
    ba = mh["best_alns"]
    tp = specs_to_tpls(inst, ba.specs)
    sol_alns = build_solution(inst, decode(inst, tp, ba.order), "alns", "ALNS 多种子最好解（思路三单独运行）")
    sol_alns.to_json(od / "q2_solution_alns.json")
    pd.DataFrame(mh["history"]).to_csv(od / "q2_matheuristic_history.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mh["alns_runs"]).to_csv(od / "q2_alns_runs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mh["cp_runs"]).to_csv(od / "q2_cpsat_runs.csv", index=False, encoding="utf-8-sig")
    pool_df = pd.DataFrame([{"type_id": t.type_id, "route": "-".join(inst.areas[a] for a in t.route),
                             "loads": json.dumps(t.loads), "n_stops": t.n_stops, "weight_kg": t.weight_kg,
                             "energy_kwh": t.energy_kwh, "duration_s": t.duration_s} for t in mh["pool"].values()])
    pool_df.to_csv(od / "q2_pool.csv", index=False, encoding="utf-8-sig")
    log("权衡分析（ε-约束）")
    to = tradeoffs(inst, mh["pool"], mh["incumbent"], main_m, n_steps=4 if quick else 8,
                   limits=(40, 20) if quick else (90, 60), log=log)
    to["table"].to_csv(od / "q2_tradeoffs.csv", index=False, encoding="utf-8-sig")
    if not quick:
        log("资源弹性（无人机、电池 ±1）")
        sensitivity(inst, list(mh["pool"].values()), mh["incumbent"], log=log)
    summary = {"main": _mrow(main_m), "pool_size": len(mh["pool"]), "runtime_s": round(time.perf_counter() - t0, 1),
               "energy_scale": ENERGY_SCALE}
    (od / "q2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float),
                                        encoding="utf-8")
    return {"inst": inst, "solution": sol, "alns_solution": sol_alns, "summary": summary, "tradeoffs": to,
            "matheuristic": mh}


def load_saved(inst: Q2Instance) -> tuple[dict, list[tuple[Template, float]]]:
    """读回存档的候选池（q2_pool.csv）与正式方案（模板 + 开始时刻）。"""
    d = out_dir()
    pool = {}
    for r in pd.read_csv(d / "q2_pool.csv", encoding="utf-8-sig").itertuples():
        t = inst.evaluate(r.type_id, [inst.area_index(a) for a in r.route.split("-")], json.loads(r.loads))
        pool[t.key()] = t
    main = templates_of(inst, Solution.from_json(d / "q2_solution_main.json"))
    for t, _ in main:
        pool.setdefault(t.key(), t)
    return pool, main


def sensitivity(inst: Q2Instance, pool: list[Template], incumbent, limits=(120, 60), log=print) -> pd.DataFrame:
    """资源弹性：无人机或电池 ±1 后在同一候选池上重解（完成时间 → 能耗），写 q2_resource_sensitivity.csv。"""
    from .analysis import resource_sensitivity
    df = resource_sensitivity(inst, pool, incumbent, SENS_CASES, limits=limits, log=log)
    df.to_csv(out_dir() / "q2_resource_sensitivity.csv", index=False, encoding="utf-8-sig")
    return df


def analyze(inst: Q2Instance | None = None) -> dict:
    """由正式方案生成分析表：逐无人机与逐电池使用、按时刻的送达进度、机型构成、问题一方案在问题二条件下的表现。"""
    from .analysis import delivery_progress, q1_baseline, resource_usage, type_mix
    d = out_dir()
    if inst is None:
        scn = load_scenario()
        inst = build_instance(scn, get_arcs(scn))
    sol = Solution.from_json(d / "q2_solution_main.json")
    du, bu = resource_usage(sol)
    du.to_csv(d / "q2_drone_usage.csv", index=False, encoding="utf-8-sig")
    bu.to_csv(d / "q2_battery_usage.csv", index=False, encoding="utf-8-sig")
    delivery_progress(sol, inst.scn).to_csv(d / "q2_delivery_progress.csv", index=False, encoding="utf-8-sig")
    type_mix(sol).to_csv(d / "q2_type_mix.csv", index=False, encoding="utf-8-sig")
    q1b = {k: (float(v) if hasattr(v, "__float__") else v) for k, v in q1_baseline(inst).items() if k != "schedule"}
    pd.DataFrame([q1b]).to_csv(d / "q2_q1_baseline.csv", index=False, encoding="utf-8-sig")
    return {"q1_baseline": q1b}


def final_bounds(inst: Q2Instance, makespan_s: float) -> dict:
    """在"零延误且完成时间 ≤ 本方案"条件下，用全模板列生成求能耗与架次的 LP 下界（bounds/lexi_bounds_at_final.json）。"""
    from . import bounds as B
    cg = B.CG(inst, B.build_pool(inst))
    out = {}
    for name in ("energy", "sorties"):
        r = cg.solve(B.LPSpec(f"lexi_{name}_at_final", name, True, makespan_s))
        out[name] = {"status": r.status, "lp": r.objective, "iterations": r.n_iter, "columns": r.n_cols}
    out["makespan_cap_s"] = makespan_s
    f = out_dir() / "bounds" / "lexi_bounds_at_final.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out
