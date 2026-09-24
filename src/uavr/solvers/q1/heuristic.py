"""思路 4：应急规则构造启发式（1.2 的基线，模拟调度员手工组批）。

三个阶段（逐区独立）：
  heur_ffd  急件优先 + 重量降序排箱，用该区 q* 最大的机型做"重量 + 体积"二维 First-Fit-Decreasing；
  heur_swap 每个架次换成"能装下且往返能耗最低"的机型（平局比往返时间）；
  heur_ls   局部搜索：合并（两架次并一）、重定位（移一箱）、交换（两架次互换不同类的各一箱），
            按（架次数, 能耗, 时间）字典序做首次改进，直到无改进。
可行性一律查问题一实例的可行装载模式表（质量、体积、返航能量都已校核），与精确方法口径完全一致。
"""
from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence

from ...io.schema import KIND_ORDER
from .model import AreaPlan, Pattern, Plan, Q1Instance

STAGES = ("heur_ffd", "heur_swap", "heur_ls")
_EPS_E = 1e-9
_EPS_T = 1e-6


class _Lookup:
    """(机型, 箱数向量) → 可行模式；以及给定箱数向量的最优机型。"""

    def __init__(self, inst: Q1Instance, area: str, types: Sequence[str]):
        self.types = tuple(types)
        self.table: dict[tuple[str, tuple[int, ...]], Pattern] = {
            (p.type_id, p.counts): p for p in inst.area_patterns(area, types)}
        self._best: dict[tuple[int, ...], Pattern | None] = {}

    def get(self, g: str, counts: Sequence[int]) -> Pattern | None:
        return self.table.get((g, tuple(counts)))

    def best(self, counts: Sequence[int]) -> Pattern | None:
        c = tuple(counts)
        if c not in self._best:
            cands = [p for g in self.types if (p := self.table.get((g, c))) is not None]
            self._best[c] = min(cands, key=lambda p: (p.energy_kwh, p.duration_s)) if cands else None
        return self._best[c]


def _cost(pats: Sequence[Pattern]) -> tuple[int, float, float]:
    return len(pats), sum(p.energy_kwh for p in pats), sum(p.duration_s for p in pats)


def _better(a: tuple[int, float, float], b: tuple[int, float, float]) -> bool:
    if a[0] != b[0]:
        return a[0] < b[0]
    if abs(a[1] - b[1]) > _EPS_E:
        return a[1] < b[1]
    return a[2] < b[2] - _EPS_T


def _ffd(inst: Q1Instance, area: str, lk: _Lookup) -> list[Pattern]:
    boxes = sorted(inst.scn.boxes_by_area[area],
                   key=lambda b: (not (b.is_first or b.is_medical), -b.weight_kg, KIND_ORDER.index(b.kind), b.seq))

    def q(g):
        v = inst.qstar[(area, g)]
        return -1.0 if (v is None or math.isnan(v)) else v

    g0 = max(lk.types, key=lambda g: (q(g), inst.scn.drone_types[g].max_volume_m3,
                                      inst.scn.drone_types[g].max_payload_kg))
    bins: list[list[int]] = []
    for b in boxes:
        k = KIND_ORDER.index(b.kind)
        placed = False
        for c in bins:
            c[k] += 1
            if lk.get(g0, c) is not None:
                placed = True
                break
            c[k] -= 1
        if not placed:
            c = [0, 0, 0, 0]
            c[k] = 1
            bins.append(c)
    out = []
    for c in bins:
        p = lk.get(g0, c) or lk.best(c)
        if p is None:
            raise RuntimeError(f"{area} 启发式：箱数向量 {c} 无可行机型")
        out.append(p)
    return out


def _swap(pats: list[Pattern], lk: _Lookup) -> list[Pattern]:
    return [lk.best(p.counts) for p in pats]


def _local_search(pats: list[Pattern], lk: _Lookup, max_iter: int = 10_000) -> list[Pattern]:
    cur = [list(p.counts) for p in pats]
    cur_p = list(pats)
    cost = _cost(cur_p)
    for _ in range(max_iter):
        improved = False
        n = len(cur)
        # 1) 合并
        for i in range(n):
            for j in range(i + 1, n):
                m = [a + b for a, b in zip(cur[i], cur[j], strict=True)]
                p = lk.best(m)
                if p is None:
                    continue
                new_p = [x for t, x in enumerate(cur_p) if t not in (i, j)] + [p]
                if _better(_cost(new_p), cost):
                    cur = [x for t, x in enumerate(cur) if t not in (i, j)] + [m]
                    cur_p, cost, improved = new_p, _cost(new_p), True
                    break
            if improved:
                break
        if improved:
            continue
        # 2) 重定位一箱
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                for k in range(4):
                    if cur[i][k] == 0:
                        continue
                    ci, cj = list(cur[i]), list(cur[j])
                    ci[k] -= 1
                    cj[k] += 1
                    pj = lk.best(cj)
                    if pj is None:
                        continue
                    if sum(ci) == 0:
                        new_c = [c for t, c in enumerate(cur) if t not in (i, j)] + [cj]
                        new_p = [x for t, x in enumerate(cur_p) if t not in (i, j)] + [pj]
                    else:
                        pi = lk.best(ci)
                        if pi is None:
                            continue
                        new_c = [ci if t == i else cj if t == j else c for t, c in enumerate(cur)]
                        new_p = [pi if t == i else pj if t == j else x for t, x in enumerate(cur_p)]
                    if _better(_cost(new_p), cost):
                        cur, cur_p, cost, improved = new_c, new_p, _cost(new_p), True
                        break
                if improved:
                    break
            if improved:
                break
        if improved:
            continue
        # 3) 交换不同类的各一箱
        for i in range(n):
            for j in range(i + 1, n):
                for k1 in range(4):
                    if cur[i][k1] == 0:
                        continue
                    for k2 in range(4):
                        if k2 == k1 or cur[j][k2] == 0:
                            continue
                        ci, cj = list(cur[i]), list(cur[j])
                        ci[k1] -= 1
                        ci[k2] += 1
                        cj[k2] -= 1
                        cj[k1] += 1
                        pi, pj = lk.best(ci), lk.best(cj)
                        if pi is None or pj is None:
                            continue
                        new_p = [pi if t == i else pj if t == j else x for t, x in enumerate(cur_p)]
                        if _better(_cost(new_p), cost):
                            cur = [ci if t == i else cj if t == j else c for t, c in enumerate(cur)]
                            cur_p, cost, improved = new_p, _cost(new_p), True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return cur_p


def _as_area_plan(area: str, pats: Sequence[Pattern]) -> AreaPlan:
    return AreaPlan(area, list(Counter(pats).items()))


def solve_heuristic_area(inst: Q1Instance, area: str, types: Sequence[str] | None = None
                         ) -> tuple[dict[str, AreaPlan], dict[str, float]]:
    """返回三个阶段的区内方案，以及各阶段累计耗时（s）。"""
    lk = _Lookup(inst, area, tuple(types or inst.types))
    t0 = time.perf_counter()
    p1 = _ffd(inst, area, lk)
    t1 = time.perf_counter()
    p2 = _swap(p1, lk)
    t2 = time.perf_counter()
    p3 = _local_search(p2, lk)
    t3 = time.perf_counter()
    plans = {"heur_ffd": _as_area_plan(area, p1), "heur_swap": _as_area_plan(area, p2),
             "heur_ls": _as_area_plan(area, p3)}
    times = {"heur_ffd": t1 - t0, "heur_swap": t2 - t0, "heur_ls": t3 - t0}
    return plans, times


def solve_heuristic(inst: Q1Instance, types: Sequence[str] | None = None) -> dict[str, Plan]:
    desc = {"heur_ffd": "应急规则：急件重货优先 + 最大机型二维 FFD",
            "heur_swap": "应急规则 + 逐架次换成最省电的可行机型",
            "heur_ls": "应急规则 + 换型 + 合并/重定位/交换局部搜索"}
    per_area = {a: solve_heuristic_area(inst, a, types)[0] for a in inst.scn.area_ids}
    return {s: Plan(s, desc[s], {a: per_area[a][s] for a in inst.scn.area_ids}) for s in STAGES}
