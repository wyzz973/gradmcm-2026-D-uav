"""思路 2：多重集状态的多目标标签动态规划（不依赖 MILP 求解器，用于交叉验证）。

状态 s = 剩余各类箱数 (n_MED, n_WAT, n_FOD, n_HYG)。递推：
    F(0) = {(0, 0, 0)}
    F(s) = ND{ c(p) + ℓ : p 可行装载模式, p ≤ s, p 含"剩余中编号最小的非空类别", ℓ ∈ F(s − p) }
其中 c(p) = (1, 能耗, 时长)，ND 为三目标非支配过滤。
对称破除：任一可行组批中必有架次含编号最小的非空类别，令它作为"下一架次"不损失完备性，
从而避免同一组批的不同排列被重复枚举。每个标签记录 (模式, 子状态, 子标签) 以回溯出组批方案。
"""
from __future__ import annotations

import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from .model import OBJECTIVES, AreaPlan, Pattern, Q1Instance
from .pattern_ilp import ParetoPoint

_EPS_E = 1e-9      # 能耗（kWh）比较容差
_EPS_T = 1e-6      # 时间（s）比较容差


@dataclass(frozen=True)
class Label:
    sorties: int
    energy: float
    time: float
    pattern: Pattern | None        # 本状态下选的架次模式（终止状态为 None）
    child: tuple[int, ...] | None  # 子状态
    child_idx: int                 # 子状态标签序号

    def vec(self) -> tuple[float, float, float]:
        return float(self.sorties), self.energy, self.time


def _dominates(a: Label, b: Label) -> bool:
    """a 支配 b：各目标不劣且至少一项严格更好。"""
    le = a.sorties <= b.sorties and a.energy <= b.energy + _EPS_E and a.time <= b.time + _EPS_T
    lt = a.sorties < b.sorties or a.energy < b.energy - _EPS_E or a.time < b.time - _EPS_T
    return le and lt


def _same(a: Label, b: Label) -> bool:
    return a.sorties == b.sorties and abs(a.energy - b.energy) <= _EPS_E and abs(a.time - b.time) <= _EPS_T


def _nd_filter(labels: list[Label]) -> list[Label]:
    labels = sorted(labels, key=lambda lb: (lb.sorties, lb.energy, lb.time))
    out: list[Label] = []
    for lb in labels:
        if any(_dominates(o, lb) or _same(o, lb) for o in out):
            continue
        out = [o for o in out if not _dominates(lb, o)]
        out.append(lb)
    return out


class _AreaDP:
    def __init__(self, inst: Q1Instance, area: str, types: Sequence[str] | None):
        self.pats = inst.area_patterns(area, types)
        self.demand = tuple(inst.demand[area])
        self.memo: dict[tuple[int, ...], list[Label]] = {}

    def solve(self, s: tuple[int, ...]) -> list[Label]:
        if s in self.memo:
            return self.memo[s]
        if sum(s) == 0:
            res = [Label(0, 0.0, 0.0, None, None, -1)]
            self.memo[s] = res
            return res
        k0 = next(i for i, n in enumerate(s) if n > 0)
        cand: list[Label] = []
        for p in self.pats:
            c = p.counts
            if c[k0] == 0 or any(c[i] > s[i] for i in range(4)):
                continue
            child = tuple(s[i] - c[i] for i in range(4))
            for j, lb in enumerate(self.solve(child)):
                cand.append(Label(lb.sorties + 1, lb.energy + p.energy_kwh, lb.time + p.duration_s, p, child, j))
        res = _nd_filter(cand)
        self.memo[s] = res
        return res

    def plan_of(self, lb: Label) -> AreaPlan:
        pats: list[Pattern] = []
        cur = lb
        while cur.pattern is not None:
            pats.append(cur.pattern)
            cur = self.memo[cur.child][cur.child_idx]
        cnt = Counter(pats)
        area = pats[0].area_id if pats else ""
        return AreaPlan(area, [(p, k) for p, k in cnt.items()])


def _run(inst: Q1Instance, area: str, types: Sequence[str] | None) -> tuple[_AreaDP, list[Label]]:
    dp = _AreaDP(inst, area, types)
    if not dp.pats:
        raise ValueError(f"{area} 在机型 {types} 下没有可行装载模式")
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10_000))
    try:
        root = dp.solve(dp.demand)
    finally:
        sys.setrecursionlimit(old)
    if not root:
        raise RuntimeError(f"{area} 标签 DP 无可行组批")
    return dp, root


def area_pareto_dp(inst: Q1Instance, area: str, types: Sequence[str] | None = None) -> list[ParetoPoint]:
    """每区三目标（架次, 能耗, 时间）精确非支配集，并回溯出对应组批方案。"""
    dp, root = _run(inst, area, types)
    pts = []
    for lb in root:
        ap = dp.plan_of(lb)
        ap.area_id = area
        pts.append(ParetoPoint(area, lb.sorties, lb.energy, lb.time, ap))
    return sorted(pts, key=lambda p: p.vec())


def solve_area_lex_dp(inst: Q1Instance, area: str, order: Sequence[str] = OBJECTIVES,
                      types: Sequence[str] | None = None) -> AreaPlan:
    """在非支配标签中按字典序取最优（字典序最优必为 Pareto 最优，故一定在标签集中）。"""
    dp, root = _run(inst, area, types)
    tol = {"sorties": 0.5, "energy": _EPS_E, "time": _EPS_T}
    idx = {"sorties": 0, "energy": 1, "time": 2}
    cand = list(root)
    for obj in order:
        best = min(lb.vec()[idx[obj]] for lb in cand)
        cand = [lb for lb in cand if lb.vec()[idx[obj]] <= best + tol[obj]]
    ap = dp.plan_of(cand[0])
    ap.area_id = area
    return ap
