"""问题三主流程：三种方法交叉验证 + 权衡分析 + 方案生成与校验。

方法
- M1 序贯法（思路一）：固定问题二方案的架次集合（无站可覆盖的多点架次按站拆成单点），只重排运输时刻并配中继，
  在该架次集合上精确求解；它回答"先按问题二规划运输、再补通信"会付出多少代价。
- M2 一体化 CP-SAT（思路二）：在问题二的候选池（通信可覆盖的模板）上联合选择架次、排运输、选站排中继，
  字典序：加权延误 → 联合完成时间 → 总能耗 → 总架次；以 M1 为热启动。
- M3 交替法（思路三的协商迭代版）：固定中继计划优化运输（可重选架次）↔ 固定运输优化中继，直至不再改进；
  以 M1 为起点，独立于 M2，用于交叉验证 M2 的结果。
权衡分析：中继架次上限、联合完成时间上限下的最少能耗、放开准时约束的最短完成时间。
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from ...config import get_paths
from ...domain.solution import Solution
from ...io.dataset import load_scenario
from ...physics.arcs import get_arcs
from ..q2.model import Q2Instance, Template, build_instance
from ..q2.solution import templates_of
from .cpsat import JointResult, solve_joint
from .model import Q3Instance, build_q3_instance
from .solution import build_q3_solution


def out_dir() -> Path:
    d = get_paths().results / "q3"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_q2(inst: Q2Instance) -> tuple[list[tuple[Template, float]], dict]:
    d = get_paths().results / "q2"
    main = templates_of(inst, Solution.from_json(d / "q2_solution_main.json"))
    pdf = pd.read_csv(d / "q2_pool.csv", encoding="utf-8-sig")
    pool = {}
    for r in pdf.itertuples():
        route = [inst.area_index(a) for a in r.route.split("-")]
        t = inst.evaluate(r.type_id, route, json.loads(r.loads))
        pool[t.key()] = t
    for t, _ in main:
        pool[t.key()] = t
    return main, pool


def fixed_from(q3: Q3Instance, chosen: list[tuple[Template, float]]) -> tuple[list[tuple[Template, int]], list[str]]:
    inst = q3.q2
    cnt: Counter = Counter()
    split = []
    for t, _ in chosen:
        if q3.feasible(t):
            cnt[t.key()] += 1
        else:
            split.append(f"{t.type_id}:{'-'.join(inst.areas[a] for a in t.route)}")
            for a, ld in zip(t.route, t.loads, strict=True):
                cnt[inst.evaluate(t.type_id, (a,), (ld,)).key()] += 1
    return [(inst.evaluate(*k), n) for k, n in cnt.items()], split


def key_of(sol: Solution) -> tuple:
    m = sol.metrics
    return (round(m["hard_viol_s"], 6), round(m["tardiness"], 3), round(m["makespan_s"], 3),
            round(m["energy_kwh"], 6), m["sorties"])


def row_of(sol: Solution, **extra) -> dict:
    m = sol.metrics
    return {**extra, "hard_viol_s": m["hard_viol_s"], "tardiness": round(m["tardiness"], 3),
            "makespan_s": round(m["makespan_s"], 1), "transport_makespan_s": round(m["transport_makespan_s"], 1),
            "energy_kwh": round(m["energy_kwh"], 4), "transport_energy_kwh": round(m["transport_energy_kwh"], 4),
            "relay_energy_kwh": round(m["relay_energy_kwh"], 4), "sorties": m["sorties"],
            "transport_sorties": m["transport_sorties"], "relay_sorties": m["relay_sorties"],
            "wmean_delivery_s": round(m["wmean_delivery_s"], 1),
            "relay_plan": " | ".join(f"{r.station_id}[{r.link_ready_s:.0f}-{r.service_end_s:.0f}]" for r in sol.relays),
            **{f"n_{g}": v["sorties"] for g, v in m["by_type"].items()}}


def alternate(q3: Q3Instance, pool: list[Template], init: JointResult, rounds: int = 4, limits=(120, 60, 30),
              log=print) -> tuple[JointResult, list[dict]]:
    cur = init
    cur_sol = build_q3_solution(q3, cur, "alt", "")
    hist = [{"iter": 0, "step": "起点（M1）", **row_of(cur_sol)}]
    for it in range(1, rounds + 1):
        improved = False
        log(f"  交替第 {it} 轮：固定中继 → 优化运输")
        r_t = solve_joint(q3, pool, fix_relays=cur.relays, hint={"transport": cur.chosen, "relays": cur.relays},
                          time_limits=limits, seed=it)
        if r_t.ok:
            s_t = build_q3_solution(q3, r_t, "alt", "")
            hist.append({"iter": it, "step": "运输步", **row_of(s_t)})
            if key_of(s_t) < key_of(cur_sol):
                cur, cur_sol, improved = r_t, s_t, True
        log(f"  交替第 {it} 轮：固定运输 → 优化中继")
        fixed, _ = fixed_from(q3, cur.chosen)
        r_r = solve_joint(q3, [], fixed=fixed, fix_starts=cur.chosen, hint={"transport": cur.chosen, "relays": cur.relays},
                          time_limits=limits, seed=it)
        if r_r.ok:
            s_r = build_q3_solution(q3, r_r, "alt", "")
            hist.append({"iter": it, "step": "中继步", **row_of(s_r)})
            if key_of(s_r) < key_of(cur_sol):
                cur, cur_sol, improved = r_r, s_r, True
        if not improved:
            break
    return cur, hist


def tradeoffs(q3: Q3Instance, pool: list[Template], best: JointResult, best_sol: Solution, limits=(120, 60, 30),
              log=print) -> pd.DataFrame:
    rows = []
    hint = {"transport": best.chosen, "relays": best.relays}

    def rec(tag, res, extra):
        if res.ok:
            s = build_q3_solution(q3, res, tag, "")
            rows.append({"case": tag, **extra, **row_of(s), "status": res.status[-1]["status"]})
        else:
            rows.append({"case": tag, **extra, "status": (res.status[-1]["status"] if res.status else "infeasible")})

    for cap in (2, 3, 4, 5):
        log(f"  中继架次 ≤ {cap}")
        res = solve_joint(q3, pool, hint=hint, caps={"relay_sorties": cap}, time_limits=limits)
        rec("relay_cap", res, {"cap_relay_sorties": cap})
    base = int(round(best_sol.metrics["makespan_s"]))
    for j in range(0, 5):
        cap = base + 300 * j
        log(f"  联合完成时间 ≤ {cap} s → 最少能耗")
        res = solve_joint(q3, pool, hint=hint, caps={"makespan": cap}, stages=("energy", "sorties"),
                          time_limits=limits[1:])
        rec("makespan_cap→min_energy", res, {"cap_makespan_s": cap})
    log("  放开准时约束：最短联合完成时间")
    res = solve_joint(q3, pool, hint=hint, on_time=False, stages=("makespan", "tardiness", "energy"), time_limits=limits)
    rec("relax_on_time→min_makespan", res, {})
    return pd.DataFrame(rows)


def run(limits=(300, 120, 60), do_tradeoffs: bool = True, log=print) -> dict:
    t0 = time.perf_counter()
    scn = load_scenario()
    inst = build_instance(scn, get_arcs(scn))
    q3 = build_q3_instance(inst)
    od = out_dir()
    main2, pool_d = load_q2(inst)
    pool = [t for t in pool_d.values() if q3.feasible(t)]
    log(f"问题二方案 {len(main2)} 架次；候选池 {len(pool_d)} 个模板，其中通信可覆盖 {len(pool)} 个")
    methods = []
    # M1
    fixed, split = fixed_from(q3, main2)
    log("M1 序贯法：固定问题二架次，重排时刻 + 配中继")
    r1 = solve_joint(q3, [], fixed=fixed, time_limits=(120, 60, 30))
    s1 = build_q3_solution(q3, r1, "seq", "问题三 M1 序贯法：固定问题二架次集合，重排时刻并配置中继",
                           meta={"method": "序贯法", "split_sorties": split, "status": r1.status})
    s1.to_json(od / "q3_solution_seq.json")
    methods.append({"method": "M1 序贯法", "runtime_s": round(r1.runtime_s, 1), **row_of(s1)})
    log(f"  M1：联合完成 {s1.metrics['makespan_s']:.0f} s，能耗 {s1.metrics['energy_kwh']:.2f} kWh，"
        f"{s1.metrics['sorties']} 架次（中继 {s1.metrics['relay_sorties']}）")
    # M2
    log("M2 一体化 CP-SAT")
    r2 = solve_joint(q3, pool, hint={"transport": r1.chosen, "relays": r1.relays}, time_limits=limits)
    s2 = build_q3_solution(q3, r2, "joint", "问题三 M2 一体化 CP-SAT", meta={"method": "一体化 CP-SAT", "status": r2.status})
    s2.to_json(od / "q3_solution_joint.json")
    methods.append({"method": "M2 一体化 CP-SAT", "runtime_s": round(r2.runtime_s, 1), **row_of(s2)})
    log(f"  M2：联合完成 {s2.metrics['makespan_s']:.0f} s，能耗 {s2.metrics['energy_kwh']:.2f} kWh，"
        f"{s2.metrics['sorties']} 架次（中继 {s2.metrics['relay_sorties']}）")
    # M3
    log("M3 交替法（从 M1 出发）")
    r3, hist3 = alternate(q3, pool, r1, log=log)
    s3 = build_q3_solution(q3, r3, "alt", "问题三 M3 交替法（固定中继优化运输 ↔ 固定运输优化中继）",
                           meta={"method": "交替法"})
    s3.to_json(od / "q3_solution_alt.json")
    methods.append({"method": "M3 交替法", "runtime_s": None, **row_of(s3)})
    pd.DataFrame(hist3).to_csv(od / "q3_alternate_history.csv", index=False, encoding="utf-8-sig")
    # 取最好者作为正式方案；再以最好者热启动做一次一体化精修
    cands = [(key_of(s), r, s) for r, s in ((r1, s1), (r2, s2), (r3, s3))]
    cands.sort(key=lambda z: z[0])
    best_r, best_s = cands[0][1], cands[0][2]
    log("以当前最好解热启动，一体化精修")
    r4 = solve_joint(q3, pool, hint={"transport": best_r.chosen, "relays": best_r.relays}, time_limits=limits, seed=7)
    if r4.ok:
        s4 = build_q3_solution(q3, r4, "joint_refine", "")
        methods.append({"method": "精修（一体化，最好解热启动）", "runtime_s": round(r4.runtime_s, 1), **row_of(s4)})
        if key_of(s4) < key_of(best_s):
            best_r, best_s = r4, s4
    main = build_q3_solution(q3, best_r, "main", "问题三方案：运输与中继联合调度（字典序：加权延误 → 联合完成时间 → 总能耗 → 总架次）",
                             meta={"method": "三种方法中字典序最好者", "runtime_s": None})
    main.to_json(od / "q3_solution_main.json")
    pd.DataFrame(methods).to_csv(od / "q3_methods.csv", index=False, encoding="utf-8-sig")
    main.relays_frame().to_csv(od / "q3_relays.csv", index=False, encoding="utf-8-sig")
    main.comm_frame().to_csv(od / "q3_comm.csv", index=False, encoding="utf-8-sig")
    main.sorties_frame().to_csv(od / "q3_transport.csv", index=False, encoding="utf-8-sig")
    main.deliveries_frame().to_csv(od / "q3_deliveries.csv", index=False, encoding="utf-8-sig")
    to = None
    if do_tradeoffs:
        log("权衡分析")
        to = tradeoffs(q3, pool, best_r, main, log=log)
        to.to_csv(od / "q3_tradeoffs.csv", index=False, encoding="utf-8-sig")
    summary = {"main": row_of(main), "methods": methods, "pool_feasible": len(pool), "pool_total": len(pool_d),
               "runtime_s": round(time.perf_counter() - t0, 1)}
    (od / "q3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return {"q3": q3, "solution": main, "methods": methods, "tradeoffs": to, "summary": summary}
