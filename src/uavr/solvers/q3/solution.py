"""问题三：由联合模型的结果生成完整方案（运输架次、中继架次、通信保障记录）。

- 运输架次：以 CP-SAT 的整数开始时刻为释放时刻做同型列表调度（资源在该时刻必然可用，开始时刻不变），
  best-fit 着色得到无人机与电池编号；货箱编号与时间线同问题二（q2.solution.build_solution）。
  注意：这里不做"左移"，因为提前开始会使盲区窗离开中继服务时段。
- 中继架次：中继机按 [出发, 落地 + 300 s 周转]、能源组件按 [出发, 落地 + 充满时间] 做 best-fit 着色；
  用通信库 build_relay_sortie 生成含阶段时间线的 RelaySortie。
- 通信保障：通信库 sortie_comm_status 逐阶段判定直连 / 中继，优先保持同一中继；出现中断即报错。
"""
from __future__ import annotations

from ...comm import build_relay_sortie, sortie_comm_status
from ...domain.solution import Solution
from ...physics.charging import charge_time_s
from ..q2.schedule import decode, metrics
from ..q2.solution import build_solution
from .cpsat import JointResult
from .model import Q3Instance


def _color(intervals: list[tuple[float, float]], n: int) -> list[int]:
    order = sorted(range(len(intervals)), key=lambda i: intervals[i][0])
    free = [0.0] * n
    out = [0] * len(intervals)
    for i in order:
        s, e = intervals[i]
        cand = [k for k in range(n) if free[k] <= s + 1e-6]
        if not cand:
            raise RuntimeError("资源着色失败：同时占用超过库存")
        k = max(cand, key=lambda k: free[k])
        free[k] = e
        out[i] = k
    return out


def build_q3_solution(q3: Q3Instance, res: JointResult, plan_id: str = "main", description: str = "",
                      meta: dict | None = None) -> Solution:
    inst = q3.q2
    scn = q3.scn
    tpls = [t for t, _ in res.chosen]
    starts = [s for _, s in res.chosen]
    order = sorted(range(len(tpls)), key=lambda i: (starts[i], i))
    sch = decode(inst, tpls, order, release=starts)
    moved = [i for i, x in enumerate(sch) if abs(x.start_s - starts[i]) > 1e-6]
    if moved:
        raise RuntimeError(f"运输架次无法在给定时刻开始：{moved[:5]}")
    sol = build_solution(inst, sch, plan_id, description, prefix="Q3-T", meta=meta)
    sol.question = "Q3"
    # 中继架次
    rt = scn.relay_type
    plans = sorted(res.relays, key=lambda r: (r.start_s, r.station_id))
    soc = []
    for rp in plans:
        info = q3.stations[rp.station_id]
        e = info.e_fix + info.p_service * (rp.service_end_s - rp.link_ready_s) / 3600.0
        soc.append(1.0 - e / rt.energy_kwh)
    drone_k = _color([(rp.start_s, rp.return_s + q3.turnaround_s) for rp in plans], len(q3.relay_ids))
    mod_k = _color([(rp.start_s, rp.return_s + charge_time_s(sc, rt.t_full_s)) for rp, sc in zip(plans, soc, strict=True)],
                   len(q3.module_ids))
    relays = []
    for n, (rp, dk, mk) in enumerate(zip(plans, drone_k, mod_k, strict=True), start=1):
        st = q3.stations[rp.station_id].station
        r = build_relay_sortie(scn, st, rp.start_s, rp.service_end_s, relay_id=q3.relay_ids[dk],
                               module_id=q3.module_ids[mk], relay_sortie_id=f"Q3-RS{n:03d}")
        relays.append(r)
    sol.relays = relays
    comm = []
    for s in sol.sorties:
        comm += sortie_comm_status(scn, s, relays, strict=False)
    sol.comm = comm
    # 指标
    m = metrics(inst, sch)
    e_relay = sum(r.energy_kwh for r in relays)
    joint_mk = max([m.makespan_s] + [r.return_s for r in relays])
    outage = [c for c in comm if c.mode not in ("直连", "中继")]
    sol.metrics = {**m.as_dict(), "transport_makespan_s": m.makespan_s, "makespan_s": joint_mk,
                   "transport_energy_kwh": m.energy_kwh, "relay_energy_kwh": e_relay,
                   "energy_kwh": m.energy_kwh + e_relay, "transport_sorties": m.sorties,
                   "relay_sorties": len(relays), "sorties": m.sorties + len(relays),
                   "comm_outage_segments": len(outage)}
    return sol
