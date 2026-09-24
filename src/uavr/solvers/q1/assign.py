"""把装载模式落实为具体箱号与架次（"首批包"规则，思路 6）。

问题一没有时间维度，同区同类货箱可以互换，箱号分配不影响任何指标；
这里按应急优先把各区架次排序，并让首批医疗 + 首批饮用水尽量同在第 1 架次，
使结果可直接作为问题二的初始方案。
"""
from __future__ import annotations

import math

from ...domain.entities import Box
from ...domain.solution import Solution
from ...io.schema import KIND_ORDER
from ...physics.sortie import evaluate_sortie
from .model import AreaPlan, Pattern, Plan, Q1Instance


def _box_urgency(b: Box) -> tuple:
    hd = b.hard_deadline_s if b.hard_deadline_s is not None else math.inf
    return (not b.is_first, hd, b.expected_s, -b.priority, b.seq)


def _sortie_urgency(p: Pattern) -> tuple:
    n_med, n_wat, _, _ = p.counts
    both = n_med > 0 and n_wat > 0
    return (not both, -n_med, -n_wat, -p.weight_kg, p.type_id)


def expand_area(inst: Q1Instance, ap: AreaPlan) -> list[tuple[Pattern, list[str]]]:
    """把区内 (模式, 次数) 展开为逐架次，并分配箱号。"""
    sorties: list[Pattern] = []
    for p, k in ap.items:
        sorties += [p] * k
    sorties.sort(key=_sortie_urgency)
    queues = {k: sorted([b for b in inst.scn.boxes_by_area[ap.area_id] if b.kind == k], key=_box_urgency)
              for k in KIND_ORDER}
    out = []
    for p in sorties:
        ids: list[str] = []
        for kind, n in zip(KIND_ORDER, p.counts, strict=True):
            ids += [queues[kind].pop(0).box_id for _ in range(n)]
        out.append((p, ids))
    assert all(not q for q in queues.values()), f"{ap.area_id} 箱号未分配完"
    return out


def plan_to_solution(inst: Q1Instance, plan: Plan, meta: dict | None = None) -> Solution:
    sorties = []
    for a in inst.scn.area_ids:
        for k, (p, ids) in enumerate(expand_area(inst, plan.areas[a]), start=1):
            s = evaluate_sortie(inst.scn, inst.arcs, p.type_id, [(a, ids)], start_s=0.0,
                                sortie_id=f"Q1-{a}-{k:02d}", tags={"pattern": p.label()})
            if abs(s.energy_kwh - p.energy_kwh) > 1e-9 or abs(s.duration_s - p.duration_s) > 1e-6:
                raise AssertionError(f"{s.sortie_id} 架次评估与模式不一致")
            if not s.is_feasible:
                raise AssertionError(f"{s.sortie_id} 不可行：{s.feasible}")
            sorties.append(s)
    metrics = {"sorties": plan.sorties, "energy_kwh": plan.energy, "time_s": plan.time,
               "type_mix": plan.type_mix(), "rho": inst.rho}
    return Solution("Q1", plan.plan_id, plan.description, sorties, metrics, dict(meta or {}))
