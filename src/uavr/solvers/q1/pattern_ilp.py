"""思路 1：装载模式 + 集合划分整数规划（HiGHS）。

每区独立求解：变量 x_p ∈ Z₊ 为模式 p 的使用架次数；约束 Σ_p counts_p·x_p = demand（每箱恰好一次）。
- 字典序：依次最小化给定目标，并把已优化目标固定在最优值（加极小容差）；
- ε-约束：固定架次数 K，在能耗上逐步收紧 ε，枚举 (能耗, 时间) 非支配点 → 每区精确三目标 Pareto 集；
- 全局 Pareto：各区目标可加、相互独立，全局前沿 = 各区前沿的 Minkowski 和再做非支配过滤；
- 线性松弛下界：每区架次数 LP 最优值向上取整之和，作为与求解器无关的最优性证书。
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .model import OBJECTIVES, AreaPlan, Pattern, Plan, Q1Instance

_REL = 1e-9     # 固定已优化目标时的相对容差
_ABS = 1e-7


@dataclass
class ParetoPoint:
    area_id: str
    sorties: int
    energy: float
    time: float
    plan: AreaPlan | None = None

    def vec(self) -> tuple[float, float, float]:
        return float(self.sorties), self.energy, self.time


def _cost(pats: Sequence[Pattern], obj: str) -> np.ndarray:
    return np.array([p.cost(obj) for p in pats], float)


def _solve(pats: Sequence[Pattern], demand: Sequence[int], c: np.ndarray, extra: list[LinearConstraint],
           integral: bool = True):
    A = np.array([p.counts for p in pats], float).T
    cons = [LinearConstraint(A, np.array(demand, float), np.array(demand, float)), *extra]
    return milp(c=c, constraints=cons, integrality=np.ones(len(pats)) if integral else np.zeros(len(pats)),
                bounds=Bounds(0, np.inf), options={"disp": False})


def solve_area_lex(inst: Q1Instance, area: str, order: Sequence[str] = OBJECTIVES,
                   types: Sequence[str] | None = None, extra: list[LinearConstraint] | None = None) -> AreaPlan:
    pats = inst.area_patterns(area, types)
    if not pats:
        raise ValueError(f"{area} 在机型 {types} 下没有可行装载模式")
    cons = list(extra or [])
    res = None
    for obj in order:
        c = _cost(pats, obj)
        res = _solve(pats, inst.demand[area], c, cons)
        if not res.success:
            raise RuntimeError(f"{area} 目标 {obj} 求解失败：{res.message}")
        cons.append(LinearConstraint(c[None, :], -np.inf, res.fun + max(_ABS, abs(res.fun) * _REL)))
    x = np.round(res.x).astype(int)
    return AreaPlan(area, [(pats[k], int(x[k])) for k in np.nonzero(x)[0]])


def solve_lex(inst: Q1Instance, order: Sequence[str] = OBJECTIVES, types: Sequence[str] | None = None,
              plan_id: str = "", description: str = "") -> Plan:
    areas = {a: solve_area_lex(inst, a, order, types) for a in inst.scn.area_ids}
    for a, ap in areas.items():
        assert ap.covers(inst.demand[a]), a
    return Plan(plan_id or "lex_" + "_".join(order), description, areas)


def lp_bound_sorties(inst: Q1Instance, area: str, types: Sequence[str] | None = None) -> float:
    pats = inst.area_patterns(area, types)
    res = _solve(pats, inst.demand[area], np.ones(len(pats)), [], integral=False)
    return float(res.fun)


def area_pareto(inst: Q1Instance, area: str, types: Sequence[str] | None = None,
                delta: float = 1e-6) -> list[ParetoPoint]:
    """每区三目标（架次, 能耗, 时间）精确非支配集：对每个架次数 K 做能耗 ε-约束。"""
    pats = inst.area_patterns(area, types)
    one, ce, ct = np.ones(len(pats)), _cost(pats, "energy"), _cost(pats, "time")
    k_min = int(round(solve_area_lex(inst, area, ("sorties",), types).sorties))
    n_boxes = int(sum(inst.demand[area]))
    front: list[ParetoPoint] = []
    for K in range(k_min, n_boxes + 1):
        fixK = LinearConstraint(one[None, :], K, K)
        r_e = _solve(pats, inst.demand[area], ce, [fixK])
        if not r_e.success:
            continue
        r_t = _solve(pats, inst.demand[area], ct, [fixK])
        e_K, t_K = r_e.fun, r_t.fun
        if any(p.sorties < K and p.energy <= e_K + _ABS and p.time <= t_K + _ABS for p in front):
            continue  # 该 K 下所有点都被更少架次的点支配
        eps = np.inf
        while True:
            cons = [fixK] + ([LinearConstraint(ce[None, :], -np.inf, eps)] if np.isfinite(eps) else [])
            r1 = _solve(pats, inst.demand[area], ct, cons)
            if not r1.success:
                break
            cons2 = cons + [LinearConstraint(ct[None, :], -np.inf, r1.fun + max(_ABS, r1.fun * _REL))]
            r2 = _solve(pats, inst.demand[area], ce, cons2)
            x = np.round(r2.x).astype(int)
            ap = AreaPlan(area, [(pats[k], int(x[k])) for k in np.nonzero(x)[0]])
            front.append(ParetoPoint(area, K, ap.energy, ap.time, ap))
            if ap.energy <= e_K + _ABS:
                break
            eps = ap.energy - delta
    return nondominated(front)


def nondominated(points: list[ParetoPoint], tol: float = 1e-7) -> list[ParetoPoint]:
    out = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            qa, pa = q.vec(), p.vec()
            if all(qa[i] <= pa[i] + tol for i in range(3)) and any(qa[i] < pa[i] - tol for i in range(3)):
                dominated = True
                break
        if not dominated and not any(np.allclose(o.vec(), p.vec(), atol=tol) for o in out):
            out.append(p)
    return sorted(out, key=lambda p: p.vec())


def global_pareto(fronts: dict[str, list[ParetoPoint]]) -> list[dict]:
    """各区前沿的 Minkowski 和 + 非支配过滤；返回点及其各区选择。"""
    acc = [((0.0, 0.0, 0.0), {})]
    for a, pts in fronts.items():
        nxt = []
        for (v, choice) in acc:
            for p in pts:
                nxt.append(((v[0] + p.sorties, v[1] + p.energy, v[2] + p.time), {**choice, a: p}))
        pp = [ParetoPoint("ALL", int(v[0]), v[1], v[2]) for v, _ in nxt]
        keep = nondominated(pp)
        keep_v = [k.vec() for k in keep]
        acc = [(v, c) for v, c in nxt if any(np.allclose(v, kv, atol=1e-7) for kv in keep_v)]
        # 去重
        seen, uniq = [], []
        for v, c in acc:
            if not any(np.allclose(v, s, atol=1e-7) for s in seen):
                seen.append(v)
                uniq.append((v, c))
        acc = uniq
    return [{"sorties": int(v[0]), "energy_kwh": v[1], "time_s": v[2], "choice": c} for v, c in acc]


def timed(fn, *args, **kwargs):
    t = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t
