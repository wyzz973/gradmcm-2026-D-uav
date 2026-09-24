"""候选架次池：CP-SAT（思路二）与迭代匹配启发式共用。

组成：
1. 全部单点模板：每型、每区、各类箱数的一切可行组合（即问题一的装载模式）；
2. 多点组合模板：每站的装载取该区的"典型装载"——整区需求、首批急救包（硬时限箱）、急救包以外的其余部分、
   单箱、以及历次解中出现过的装载——对 2 站（全部有序对）与 3 站（B、C 型，限定相邻服务区）组合后保留可行者；
3. 历次 ALNS / CP-SAT 解中出现过的全部模板。
多点模板要求"合并有收益"：往返时长小于各站单独直飞的时长之和（否则被单点模板支配）。
"""
from __future__ import annotations

import itertools

import numpy as np

from .model import NK, Q2Instance, Template


def single_stop(inst: Q2Instance) -> dict[tuple, Template]:
    out = {}
    for g in inst.types:
        for a in range(inst.n_area):
            ranges = [range(int(inst.demand[a, k]) + 1) for k in range(NK)]
            for c in itertools.product(*ranges):
                if sum(c) == 0:
                    continue
                t = inst.evaluate(g, (a,), (c,))
                if t.feasible:
                    out[t.key()] = t
    return out


def typical_loads(inst: Q2Instance, a: int, extra: set[tuple[int, ...]] | None = None) -> set[tuple[int, ...]]:
    d = tuple(int(x) for x in inst.demand[a])
    hard = tuple(int(x) for x in inst.hard_n[a])
    rest = tuple(dd - hh for dd, hh in zip(d, hard, strict=True))
    opts = {d, hard, rest}
    for k in range(NK):
        if d[k]:
            one = [0] * NK
            one[k] = 1
            opts.add(tuple(one))
    if d[2] and sum(hard):                       # 急救包 + 1 箱食品
        opts.add(tuple(h + (1 if k == 2 else 0) for k, h in enumerate(hard)))
    if d[1] >= 2:
        opts.add((0, 2, 0, 0))
    if extra:
        opts |= {e for e in extra if all(0 <= x <= dd for x, dd in zip(e, d, strict=True))}
    return {o for o in opts if sum(o) > 0}


def multi_stop(inst: Q2Instance, extra_loads: dict[int, set] | None = None, max_stops: int = 3,
               near_km: float = 6.0, types3: tuple[str, ...] = ("B", "C")) -> dict[tuple, Template]:
    out = {}
    n = inst.n_area
    loads = {a: typical_loads(inst, a, (extra_loads or {}).get(a)) for a in range(n)}
    solo: dict[tuple, float] = {}

    def solo_d(g, a, ld):
        key = (g, a, ld)
        if key not in solo:
            t = inst.evaluate(g, (a,), (ld,))
            solo[key] = t.duration_s if t.feasible else np.inf
        return solo[key]

    dkm = inst.dist[1:, 1:] / 1000.0
    for g in inst.types:
        for a, b in itertools.permutations(range(n), 2):
            for la in loads[a]:
                for lb in loads[b]:
                    t = inst.evaluate(g, (a, b), (la, lb))
                    if t.feasible and t.duration_s < solo_d(g, a, la) + solo_d(g, b, lb):
                        out[t.key()] = t
        if max_stops >= 3 and g in types3:
            for a, b, c in itertools.permutations(range(n), 3):
                if dkm[a, b] > near_km or dkm[b, c] > near_km:
                    continue
                for la in loads[a]:
                    for lb in loads[b]:
                        for lc in loads[c]:
                            t = inst.evaluate(g, (a, b, c), (la, lb, lc))
                            if t.feasible and t.duration_s < (solo_d(g, a, la) + solo_d(g, b, lb)
                                                              + solo_d(g, c, lc)):
                                out[t.key()] = t
    return out


def loads_from(tpls) -> dict[int, set]:
    out: dict[int, set] = {}
    for t in tpls:
        for a, ld in zip(t.route, t.loads, strict=True):
            out.setdefault(a, set()).add(tuple(ld))
    return out
