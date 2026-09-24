"""问题二的调度解码器与指标。

给定一组架次模板和处理顺序，按机型分池做列表调度（serial schedule generation）：
- 各机型的无人机、电池互不通用，因此调度按机型完全解耦；
- 架次开始时刻 = max(该型最早空闲无人机, 该型最早充满电池, 释放时刻)；无人机占用 [s, s+D]，
  电池占用 [s, s+D+R]（R 为返回 SOC 对应的充电时间，口径 §4.2）；
- 资源选择用 best-fit：在开始时刻已空闲的无人机（电池）中选最晚空闲的一个，保留更早空闲的资源给后续架次。
  对同型等价资源，按开始顺序的列表调度可以生成全部"左移"调度，正则目标（延误、完成时间）的最优解在其中。

指标（口径见 docs/design/Q2-Q4_接口约定.md 第 3 节）：
hard_viol_s（硬时限超出秒数之和，可行解为 0）、tardiness（加权延误，优先系数·秒）、makespan、energy、sorties。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import INF, NK, Q2Instance, Template


@dataclass
class Scheduled:
    tpl: Template
    start_s: float
    drone: int          # 该机型内的序号（0 起）
    battery: int

    @property
    def end_s(self) -> float:
        return self.start_s + self.tpl.duration_s

    @property
    def ready_s(self) -> float:
        return self.start_s + self.tpl.duration_s + self.tpl.charge_s


@dataclass
class Metrics:
    hard_viol_s: float
    tardiness: float
    makespan_s: float
    energy_kwh: float
    sorties: int
    on_time_boxes: int = 0
    wmean_delivery_s: float = 0.0
    max_late_s: float = 0.0
    hard_slack_min_s: float = INF
    by_type: dict = field(default_factory=dict)

    def key(self) -> tuple:
        """字典序：硬约束 → 加权延误 → 完成时间 → 能耗 → 架次。"""
        return (round(self.hard_viol_s, 6), round(self.tardiness, 6), round(self.makespan_s, 6),
                round(self.energy_kwh, 9), self.sorties)

    def scalar(self, w=(1e9, 1.0, 1e-3, 1e-2, 1e-1)) -> float:
        return (w[0] * self.hard_viol_s + w[1] * self.tardiness + w[2] * self.makespan_s
                + w[3] * self.energy_kwh + w[4] * self.sorties)

    def as_dict(self) -> dict:
        return {"hard_viol_s": self.hard_viol_s, "tardiness": self.tardiness, "makespan_s": self.makespan_s,
                "energy_kwh": self.energy_kwh, "sorties": self.sorties, "on_time_boxes": self.on_time_boxes,
                "wmean_delivery_s": self.wmean_delivery_s, "max_late_s": self.max_late_s,
                "hard_slack_min_s": self.hard_slack_min_s, "by_type": self.by_type}


def decode(inst: Q2Instance, tpls: list[Template], order: list[int] | None = None,
           release: list[float] | None = None) -> list[Scheduled]:
    """列表调度：按 order 依次给每个架次安排最早可行开始时刻与具体资源（同型内序号）。"""
    order = list(range(len(tpls))) if order is None else order
    free = {g: [0.0] * p.n_drones for g, p in inst.tp.items()}
    ready = {g: [0.0] * p.n_batt for g, p in inst.tp.items()}
    out: list[Scheduled | None] = [None] * len(tpls)
    for i in order:
        tp = tpls[i]
        fd, rb = free[tp.type_id], ready[tp.type_id]
        s = max(min(fd), min(rb), release[i] if release else 0.0)
        d = max((k for k in range(len(fd)) if fd[k] <= s + 1e-9), key=lambda k: fd[k])
        b = max((k for k in range(len(rb)) if rb[k] <= s + 1e-9), key=lambda k: rb[k])
        fd[d] = s + tp.duration_s
        rb[b] = s + tp.duration_s + tp.charge_s
        out[i] = Scheduled(tp, s, d, b)
    return out  # type: ignore[return-value]


def deliveries(inst: Q2Instance, sch: list[Scheduled]) -> dict[tuple[int, int], list[tuple[float, int]]]:
    """(服务区, 物资类) → [(交付完成时刻, 箱数)]，按时刻排序。"""
    dv: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for x in sch:
        for a, ld, dn in zip(x.tpl.route, x.tpl.loads, x.tpl.done_s, strict=True):
            for k, n in enumerate(ld):
                if n:
                    dv.setdefault((a, k), []).append((x.start_s + dn, n))
    for v in dv.values():
        v.sort()
    return dv


def metrics(inst: Q2Instance, sch: list[Scheduled]) -> Metrics:
    dv = deliveries(inst, sch)
    viol, tard, on_time, wsum, wt, max_late = 0.0, 0.0, 0, 0.0, 0.0, 0.0
    slack_min = INF
    for (a, k), lst in dv.items():
        h, dl, ex, w = inst.hard_n[a, k], inst.hard_d[a, k], inst.exp_t[a, k], inst.prio[a, k]
        # 硬时限：最早的 h 箱由最早的交付承担
        need = h
        for t, n in lst:
            if need <= 0:
                break
            take = min(n, need)
            viol += take * max(0.0, t - dl)
            slack_min = min(slack_min, dl - t)
            need -= take
        for t, n in lst:
            late = t - ex
            if late > 1e-9:
                tard += n * w * late
                max_late = max(max_late, late)
            else:
                on_time += n
            wsum += n * w * t
            wt += n * w
    # 未送达的箱（需求覆盖不足）按巨大违约计
    for a in range(inst.n_area):
        for k in range(NK):
            got = sum(n for _, n in dv.get((a, k), []))
            if got != inst.demand[a, k]:
                viol += 1e6 * abs(int(inst.demand[a, k]) - got)
    by_type = {}
    for g in inst.tp:
        xs = [x for x in sch if x.tpl.type_id == g]
        by_type[g] = {"sorties": len(xs), "energy_kwh": float(sum(x.tpl.energy_kwh for x in xs)),
                      "last_return_s": float(max((x.end_s for x in xs), default=0.0)),
                      "busy_s": float(sum(x.tpl.duration_s for x in xs))}
    return Metrics(viol, tard, float(max((x.end_s for x in sch), default=0.0)),
                   float(sum(x.tpl.energy_kwh for x in sch)), len(sch), on_time,
                   wt and wsum / wt, max_late, slack_min, by_type)


# ---------------------------------------------------------------------- 顺序
def urgency(inst: Q2Instance, tpl: Template) -> float:
    """最晚无延误开始时刻（LST）：各站所载类别中 min(硬截止, 期望) − 交付偏移 的最小值。"""
    best = INF
    for a, ld, dn in zip(tpl.route, tpl.loads, tpl.done_s, strict=True):
        for k, n in enumerate(ld):
            if n:
                due = min(inst.exp_t[a, k], inst.hard_d[a, k] if inst.hard_n[a, k] else INF)
                best = min(best, due - dn)
    return best


def hard_urgency(inst: Q2Instance, tpl: Template) -> float:
    best = INF
    for a, ld, dn in zip(tpl.route, tpl.loads, tpl.done_s, strict=True):
        for k, n in enumerate(ld):
            if n and inst.hard_n[a, k]:
                best = min(best, inst.hard_d[a, k] - dn)
    return best


def rule_order(inst: Q2Instance, tpls: list[Template]) -> list[int]:
    """硬时限紧迫度优先，其次按 LST，再按"单位时长的权重"（WSPT 思想）。"""
    def key(i):
        t = tpls[i]
        w = sum(inst.prio[a, k] * n for a, ld in zip(t.route, t.loads, strict=True) for k, n in enumerate(ld))
        return (hard_urgency(inst, t), urgency(inst, t), -w / t.duration_s)
    return sorted(range(len(tpls)), key=key)


def improve_order(inst: Q2Instance, tpls: list[Template], order: list[int], passes: int = 2,
                  objective=None) -> tuple[list[int], Metrics]:
    """同机型内的相邻交换与插入局部搜索（不同机型互不影响，只在同型架次之间调整）。"""
    obj = objective or (lambda m: m.key())
    best = order[:]
    best_m = metrics(inst, decode(inst, tpls, best))
    best_k = obj(best_m)
    n = len(best)
    for _ in range(passes):
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                if tpls[best[i]].type_id != tpls[best[j]].type_id:
                    continue
                cand = best[:]
                cand[i], cand[j] = cand[j], cand[i]
                m = metrics(inst, decode(inst, tpls, cand))
                k = obj(m)
                if k < best_k:
                    best, best_m, best_k, improved = cand, m, k, True
        if not improved:
            break
    return best, best_m


def schedule_best(inst: Q2Instance, tpls: list[Template], passes: int = 2) -> tuple[list[int], list[Scheduled], Metrics]:
    order = rule_order(inst, tpls)
    order, m = improve_order(inst, tpls, order, passes)
    return order, decode(inst, tpls, order), m


def occupancy_peak(intervals: list[tuple[float, float]]) -> int:
    ev = sorted([(a, 1) for a, _ in intervals] + [(b, -1) for _, b in intervals], key=lambda x: (x[0], x[1]))
    cur = peak = 0
    for _, d in ev:
        cur += d
        peak = max(peak, cur)
    return peak


def demand_ok(inst: Q2Instance, tpls: list[Template]) -> bool:
    got = np.zeros_like(inst.demand)
    for t in tpls:
        for a, ld in zip(t.route, t.loads, strict=True):
            got[a] += np.asarray(ld)
    return bool((got == inst.demand).all())
