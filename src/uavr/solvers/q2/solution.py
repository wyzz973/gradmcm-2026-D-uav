"""问题二：由"模板 + 开始时刻"生成完整方案（具体无人机、电池、货箱编号与时间线）。

1. 资源编号：按开始时刻排序，同型内对无人机区间 [s, s+D] 与电池区间 [s, s+D+R] 分别做 best-fit 区间着色。
   调度满足"同时占用数 ≤ 数量"，区间图着色必然成功（所需颜色数 = 最大重叠数）。
2. 货箱编号：对每个 (服务区, 物资类)，把该类货箱按"硬截止时间升序、序号升序"排队，依次分给按交付时刻升序排列的交付，
   即硬时限箱总由最早到达的交付承担（交换论证：任何其他分配都不会更早满足硬时限，也不改变延误）。
3. 用 physics.sortie.evaluate_sortie 生成每个架次的完整时间线（与问题一同一内核），编号 Q2-T001… 按开始时刻排序。
"""
from __future__ import annotations

from ...domain.solution import Solution, Sortie
from ...io.schema import KIND_ORDER
from ...physics.sortie import evaluate_sortie
from .model import KINDS, Q2Instance, Template
from .schedule import Scheduled, decode, metrics


def left_shift(inst: Q2Instance, chosen: list[tuple[Template, float]]) -> list[Scheduled]:
    """按给定开始时刻的先后顺序做列表调度：得到不晚于原开始时刻的"左移"调度（资源编号为同型内序号）。"""
    tpls = [t for t, _ in chosen]
    order = sorted(range(len(chosen)), key=lambda i: (chosen[i][1], i))
    return decode(inst, tpls, order)


def assign_boxes(inst: Q2Instance, sch: list[Scheduled]) -> list[list[tuple[str, list[str]]]]:
    scn = inst.scn
    queues = {}
    for a, area in enumerate(inst.areas):
        for k, kind in enumerate(KINDS):
            bs = [b for b in scn.boxes_by_area[area] if b.kind == kind]
            bs.sort(key=lambda b: (b.hard_deadline_s if b.hard_deadline_s is not None else float("inf"), b.seq))
            queues[(a, k)] = [b.box_id for b in bs]
    events = []
    for i, x in enumerate(sch):
        for j, (a, ld, dn) in enumerate(zip(x.tpl.route, x.tpl.loads, x.tpl.done_s, strict=True)):
            for k, n in enumerate(ld):
                if n:
                    events.append((x.start_s + dn, i, j, a, k, n))
    events.sort()
    stops: list[list[tuple[str, list[str]]]] = [[(inst.areas[a], []) for a in x.tpl.route] for x in sch]
    for _, i, j, a, k, n in events:
        q = queues[(a, k)]
        stops[i][j][1].extend(q[:n])
        del q[:n]
    assert all(not q for q in queues.values()), "货箱分配后仍有剩余"
    return stops


def build_solution(inst: Q2Instance, sch: list[Scheduled], plan_id: str, description: str,
                   prefix: str = "Q2-T", meta: dict | None = None) -> Solution:
    scn = inst.scn
    boxes = assign_boxes(inst, sch)
    drones = {g: [d.drone_id for d in scn.drones if d.type_id == g] for g in inst.tp}
    batts = {g: [b.battery_id for b in scn.batteries if b.type_id == g] for g in inst.tp}
    order = sorted(range(len(sch)), key=lambda i: (sch[i].start_s, sch[i].tpl.type_id, i))
    sorties: list[Sortie] = []
    for n, i in enumerate(order, start=1):
        x = sch[i]
        s = evaluate_sortie(scn, inst.arcs, x.tpl.type_id, boxes[i], start_s=x.start_s,
                            sortie_id=f"{prefix}{n:03d}", drone_id=drones[x.tpl.type_id][x.drone],
                            battery_id=batts[x.tpl.type_id][x.battery])
        sorties.append(s)
    m = metrics(inst, sch)
    return Solution("Q2", plan_id, description, sorties, metrics=m.as_dict(), meta=dict(meta or {}))


def templates_of(inst: Q2Instance, sol: Solution) -> list[tuple[Template, float]]:
    """把已保存的方案还原成"模板 + 开始时刻"（资源弹性、问题三热启动等复用）。"""
    out = []
    for s in sol.sorties:
        route = [inst.area_index(st.area_id) for st in s.stops]
        loads = []
        for st in s.stops:
            ld = [0, 0, 0, 0]
            for b in st.box_ids:
                ld[KIND_ORDER.index(inst.scn.boxes[b].kind)] += 1
            loads.append(ld)
        out.append((inst.evaluate(s.type_id, route, loads), s.start_s))
    return out
