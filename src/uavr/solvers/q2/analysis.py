"""问题二的分析：跨问对照、资源使用、按时间的送达进度。"""
from __future__ import annotations

import pandas as pd

from ...config import get_paths
from ...domain.solution import Solution
from ...io.schema import KIND_ORDER
from .model import Q2Instance
from .schedule import decode, improve_order, rule_order


def q1_baseline(inst: Q2Instance) -> dict:
    """把问题一的单点往返方案（18 架次）放进问题二的实体机队、电池与时限中排程，看它还是否可行、要多久。"""
    q1 = Solution.from_json(get_paths().results / "q1" / "q1_solution_mixed_lex.json")
    tpls = []
    for s in q1.sorties:
        st = s.stops[0]
        ld = [0, 0, 0, 0]
        for b in st.box_ids:
            ld[KIND_ORDER.index(inst.scn.boxes[b].kind)] += 1
        tpls.append(inst.evaluate(s.type_id, (inst.area_index(st.area_id),), (ld,)))
    order = rule_order(inst, tpls)
    order, m = improve_order(inst, tpls, order, passes=3)
    return {"sorties": m.sorties, "energy_kwh": m.energy_kwh, "makespan_s": m.makespan_s,
            "tardiness": m.tardiness, "hard_viol_s": m.hard_viol_s, "on_time_boxes": m.on_time_boxes,
            "wmean_delivery_s": m.wmean_delivery_s, "max_late_s": m.max_late_s,
            "schedule": decode(inst, tpls, order)}


def resource_usage(sol: Solution, horizon_s: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """逐无人机、逐电池的使用情况；电池含"返回后充电"时段。"""
    horizon_s = horizon_s or max(s.return_s for s in sol.sorties)
    drows, brows = [], []
    by_d, by_b = {}, {}
    for s in sol.sorties:
        by_d.setdefault(s.drone_id, []).append(s)
        by_b.setdefault(s.battery_id, []).append(s)
    for d, lst in sorted(by_d.items()):
        busy = sum(x.duration_s for x in lst)
        drows.append({"drone_id": d, "type_id": lst[0].type_id, "sorties": len(lst),
                      "sortie_ids": ",".join(x.sortie_id for x in sorted(lst, key=lambda z: z.start_s)),
                      "busy_s": round(busy, 1), "last_return_s": round(max(x.return_s for x in lst), 1),
                      "utilization": round(busy / horizon_s, 4)})
    for b, lst in sorted(by_b.items()):
        lst = sorted(lst, key=lambda z: z.start_s)
        use = sum(x.duration_s for x in lst)
        chg = sum(x.charge_s for x in lst)
        gaps = [round(lst[i + 1].start_s - (lst[i].return_s + lst[i].charge_s), 1) for i in range(len(lst) - 1)]
        brows.append({"battery_id": b, "type_id": lst[0].type_id, "uses": len(lst),
                      "sortie_ids": ",".join(x.sortie_id for x in lst), "in_use_s": round(use, 1),
                      "charging_s": round(chg, 1), "min_soc_end": round(min(x.soc_end for x in lst), 4),
                      "idle_after_full_s": ",".join(str(g) for g in gaps)})
    return pd.DataFrame(drows), pd.DataFrame(brows)


def delivery_progress(sol: Solution, scn, marks=(1800, 3600, 5400, 7200, 10800)) -> pd.DataFrame:
    """按时刻累计送达的箱数与质量（全部 / 硬时限箱 / 期望时间 ≤ 3600 s 的箱）。"""
    rows = []
    dl = [(st.done_s, b) for s in sol.sorties for st in s.stops for b in st.box_ids]
    for t in marks:
        got = [scn.boxes[b] for tt, b in dl if tt <= t]
        rows.append({"t_s": t, "boxes": len(got), "weight_kg": sum(b.weight_kg for b in got),
                     "hard_boxes": sum(b.hard_deadline_s is not None for b in got),
                     "exp_le_3600_boxes": sum(b.expected_s <= 3600 for b in got)})
    return pd.DataFrame(rows)


def type_mix(sol: Solution) -> pd.DataFrame:
    rows = []
    for g in sorted({s.type_id for s in sol.sorties}):
        xs = [s for s in sol.sorties if s.type_id == g]
        rows.append({"type_id": g, "sorties": len(xs), "multi_stop": sum(len(s.stops) > 1 for s in xs),
                     "boxes": sum(s.n_boxes for s in xs), "weight_kg": round(sum(s.weight_kg for s in xs), 1),
                     "energy_kwh": round(sum(s.energy_kwh for s in xs), 4),
                     "mean_soc_end": round(sum(s.soc_end for s in xs) / len(xs), 4)})
    return pd.DataFrame(rows)


def resource_sensitivity(inst: Q2Instance, pool: list, incumbent, cases: list[tuple[str, str, int]],
                         limits=(120, 60), log=print) -> pd.DataFrame:
    """资源弹性：某机型无人机数或电池数 ±Δ 后，在同一候选池上重解（完成时间 → 能耗，准时约束下）。

    cases：[(机型, "drones"|"batt", 变化量)]。候选池与热启动不变；热启动在资源减少时可能不可行，由求解器修复。
    """
    import dataclasses

    from .cpsat import solve_cpsat
    from .schedule import metrics
    from .solution import left_shift

    rows = []
    for g, what, delta in cases:
        p = inst.tp[g]
        new_p = dataclasses.replace(p, n_drones=p.n_drones + delta) if what == "drones" else \
            dataclasses.replace(p, n_batt=p.n_batt + delta)
        inst2 = dataclasses.replace(inst, tp={**inst.tp, g: new_p})
        log(f"  资源弹性：{g} 型{'无人机' if what == 'drones' else '电池'} {delta:+d}")
        res = solve_cpsat(inst2, pool, hint=incumbent, stages=("makespan", "energy"), time_limits=limits)
        row = {"type_id": g, "resource": "无人机" if what == "drones" else "电池", "delta": delta,
               "count": new_p.n_drones if what == "drones" else new_p.n_batt,
               "status": res.status[-1]["status"] if res.status else "build_failed"}
        if res.ok:
            m = metrics(inst2, left_shift(inst2, res.chosen))
            row.update({"makespan_s": round(m.makespan_s, 1), "energy_kwh": round(m.energy_kwh, 4),
                        "sorties": m.sorties, "tardiness": m.tardiness, "hard_viol_s": m.hard_viol_s,
                        "cp_makespan_bound": res.status[0].get("bound")})
        rows.append(row)
    return pd.DataFrame(rows)
