"""思路二：分区与资源一体化整数规划（交叉验证枚举结果），以及扩展 (b) 最小共享机动池。

一体化 MILP（scipy.optimize.milp / HiGHS）：
  变量 x_ik（超节点 i 入组 k）、y_sk（组 k 需要中继架次 s）、N_kr（组 k 的 r 类需求，整数）、
       g_r（r 类缺口）、W_max（最大组工作量份额）
  约束 Σ_k x_ik = 1；Σ_i x_ik ≥ 1；限制增长对称破除；
       运输类：N_kr ≥ Σ_i o_ir(τ)·x_ik   ∀ 事件时刻 τ；
       中继类：y_sk ≥ x_ik（i 引用 s），N_kr ≥ Σ_s b_sr(τ)·y_sk；
       g_r ≥ Σ_k N_kr − 库存_r；W_max ≥ W_k/W(N)；W_k ≥ β·W(N)/K（均衡门槛）
  目标按字典序分三次求解：缺口 → 资源总量 → 最大工作量份额（与枚举法的 "main" 规则相同）。

最小共享机动池（给定划分，逐类资源）：允许 m_r 个单位跨组调配、其余单位专属各组，
求在库存内完成全部任务所需的最小 m_r。任务到单位的区间指派用小型 MILP 精确求解：
  a_ju 任务 j 由单位 u 执行；u 为某组专属单位或机动池单位；每个单位在任一事件时刻至多执行 1 个任务。
  中继类的一个中继架次若被多组引用：由机动单位执行时只飞一次；由专属单位执行时每个引用组各需一份。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .data import EPS_S, RELAY_RES, RES, TRANSPORT_RES
from .enumerate import weights
from .subsets import SubsetTables


@dataclass
class MilpResult:
    k: int
    status: str
    masks: list[int]
    f_gap: float
    f_tot: float
    f_bal: float
    need: np.ndarray
    runtime_s: float
    stage_values: list[float]


class _Builder:
    def __init__(self, nv: int):
        self.nv = nv
        self.rows: list[dict[int, float]] = []
        self.lb: list[float] = []
        self.ub: list[float] = []

    def add(self, coefs: dict[int, float], lo: float, hi: float) -> None:
        self.rows.append(coefs)
        self.lb.append(lo)
        self.ub.append(hi)

    def constraint(self) -> LinearConstraint:
        A = lil_matrix((len(self.rows), self.nv))
        for r, coefs in enumerate(self.rows):
            for j, v in coefs.items():
                A[r, j] += v
        return LinearConstraint(A.tocsr(), np.array(self.lb), np.array(self.ub))


def solve_partition_milp(tb: SubsetTables, k: int, beta: float = 0.5, wkind: str = "unit",
                         workload: str = "busy_h", time_limit: float = 120.0) -> MilpResult:
    t0 = time.perf_counter()
    n, m = tb.n, len(tb.relay_ids)
    R = len(RES)
    ix = lambda i, kk: i * k + kk  # noqa: E731
    iy = lambda s, kk: n * k + s * k + kk  # noqa: E731
    iN = lambda kk, r: n * k + m * k + kk * R + r  # noqa: E731
    ig = lambda r: n * k + m * k + k * R + r  # noqa: E731
    iW = n * k + m * k + k * R + R
    nv = iW + 1
    B = _Builder(nv)
    c = weights(tb, wkind)
    w = tb.node_wl[workload]
    Wn = float(w.sum()) if w.sum() > 0 else 1.0

    for i in range(n):
        B.add({ix(i, kk): 1.0 for kk in range(k)}, 1, 1)
    for kk in range(k):
        B.add({ix(i, kk): 1.0 for i in range(n)}, 1, np.inf)
    # 限制增长：超节点 i 只能进入组 ≤ i；进入组 kk ≥ 1 须有更小编号的超节点在组 kk−1
    lo_b, hi_b = np.zeros(nv), np.full(nv, np.inf)
    hi_b[:n * k + m * k] = 1.0
    for i in range(n):
        for kk in range(k):
            if kk > i:
                hi_b[ix(i, kk)] = 0.0
            elif kk >= 1 and i >= 1:
                cf = {ix(i, kk): 1.0}
                for j in range(i):
                    cf[ix(j, kk - 1)] = cf.get(ix(j, kk - 1), 0.0) - 1.0
                B.add(cf, -np.inf, 0.0)
    for ri, res in enumerate(RES):
        occ = tb.occ[res]
        for e in range(len(tb.events[res])):
            if res in TRANSPORT_RES:
                col = occ[:, e]
                nz = np.flatnonzero(col)
                if not len(nz):
                    continue
                for kk in range(k):
                    cf = {iN(kk, ri): 1.0}
                    for i in nz:
                        cf[ix(int(i), kk)] = -float(col[i])
                    B.add(cf, 0.0, np.inf)
            else:
                col = occ[:, e]
                nz = np.flatnonzero(col)
                if not len(nz):
                    continue
                for kk in range(k):
                    cf = {iN(kk, ri): 1.0}
                    for s in nz:
                        cf[iy(int(s), kk)] = -float(col[s])
                    B.add(cf, 0.0, np.inf)
    rid = {x: j for j, x in enumerate(tb.relay_ids)}
    for i in range(n):
        for x in tb.node_refs[i]:
            for kk in range(k):
                B.add({iy(rid[x], kk): 1.0, ix(i, kk): -1.0}, 0.0, np.inf)
    for ri in range(R):
        cf = {ig(ri): 1.0}
        for kk in range(k):
            cf[iN(kk, ri)] = -1.0
        B.add(cf, -float(tb.stock[ri]), np.inf)
    for kk in range(k):
        cf = {iW: 1.0}
        for i in range(n):
            cf[ix(i, kk)] = -w[i] / Wn
        B.add(cf, 0.0, np.inf)
        if beta > 0:
            B.add({ix(i, kk): w[i] / Wn for i in range(n)}, beta / k - 1e-9, np.inf)

    integrality = np.zeros(nv)
    integrality[:n * k + m * k + k * R] = 1
    cons = [B.constraint()]
    obj_gap = np.zeros(nv)
    obj_tot = np.zeros(nv)
    obj_bal = np.zeros(nv)
    for ri in range(R):
        obj_gap[ig(ri)] = c[ri]
        for kk in range(k):
            obj_tot[iN(kk, ri)] = c[ri]
    obj_bal[iW] = 1.0
    stage_vals = []
    res = None
    for obj, tol in ((obj_gap, 1e-6), (obj_tot, 1e-6), (obj_bal, 1e-9)):
        res = milp(c=obj, constraints=cons, integrality=integrality, bounds=Bounds(lo_b, hi_b),
                   options={"disp": False, "time_limit": time_limit})
        if res.x is None:
            return MilpResult(k, f"infeasible: {res.message}", [], np.nan, np.nan, np.nan, np.zeros(R),
                              time.perf_counter() - t0, stage_vals)
        stage_vals.append(float(res.fun))
        cons.append(LinearConstraint(obj[None, :], -np.inf, res.fun + tol))
    x = res.x
    masks = []
    for kk in range(k):
        mm = 0
        for i in range(n):
            if x[ix(i, kk)] > 0.5:
                mm |= 1 << i
        masks.append(mm)
    need = tb.req[np.array(masks)].sum(axis=0)
    gap = np.maximum(need - tb.stock, 0)
    shares = tb.wl[workload][np.array(masks)] / float(tb.wl[workload][tb.full])
    return MilpResult(k, "optimal", masks, float(gap @ c), float(need @ c), float(shares.max()), need,
                      time.perf_counter() - t0, stage_vals)


# ---------------------------------------------------------------------------
# 扩展 (b)：最小共享机动池
# ---------------------------------------------------------------------------
@dataclass
class PoolResult:
    res: str
    pool: int                  # 最小机动池规模 m_r
    dedicated: list[int]       # 各组专属单位数 d_kr
    total: int
    stock: int
    status: str


def min_shared_pool(tb: SubsetTables, masks: list[int], res: str, time_limit: float = 60.0) -> PoolResult:
    """给定划分与资源类，求库存内完成全部任务所需的最小机动池规模。"""
    inst = tb.inst
    ri = RES.index(res)
    stock = int(tb.stock[ri])
    k = len(masks)
    # 任务：(区间, 引用组集合)
    if res in TRANSPORT_RES:
        items = []
        for kk, mm in enumerate(masks):
            for i in range(tb.n):
                if mm >> i & 1:
                    for t in tb.node_tasks[i]:
                        task = inst.transport[t]
                        if task.type_id == res[1]:
                            items.append((inst.interval(task, res), (kk,)))
    else:
        rel = inst.relay_by_id()
        groups_of: dict[str, set[int]] = {}
        for kk, mm in enumerate(masks):
            for x in tb.relay_mask_ids(int(tb.refmask[mm])):
                groups_of.setdefault(x, set()).add(kk)
        items = [(inst.interval(rel[x], res), tuple(sorted(g))) for x, g in groups_of.items()]
    if not items:
        return PoolResult(res, 0, [0] * k, 0, stock, "empty")
    starts = np.unique([s for (s, _), _ in items])
    cover = [[j for j, ((s, e), _) in enumerate(items) if s <= t + EPS_S and t < e - EPS_S] for t in starts]
    # 候选单位：机动池 stock 个；每组专属 stock 个（上界）
    units = [("pool", None, u) for u in range(stock)] + [("ded", kk, u) for kk in range(k) for u in range(stock)]
    U = len(units)
    J = len(items)
    # 变量：a[j,u]（任务 j 由单位 u 执行，专属单位只可执行本组任务）、p[j]（任务 j 由机动池执行）、use[u]
    va = {}
    for j, (_, gs) in enumerate(items):
        for u, (kind, kk, _) in enumerate(units):
            if kind == "pool" or kk in gs:
                va[(j, u)] = len(va)
    nv = len(va) + J + U
    ip = lambda j: len(va) + j  # noqa: E731
    iu = lambda u: len(va) + J + u  # noqa: E731
    B = _Builder(nv)
    for j, (_, gs) in enumerate(items):
        # 机动池执行一次
        B.add({**{va[(j, u)]: 1.0 for u, (kind, _, _) in enumerate(units) if kind == "pool"}, ip(j): -1.0}, 0, 0)
        # 各引用组：若不由机动池执行，则由本组专属单位执行一份
        for kk in gs:
            B.add({**{va[(j, u)]: 1.0 for u, (kind, k2, _) in enumerate(units) if kind == "ded" and k2 == kk},
                   ip(j): 1.0}, 1, 1)
    for u in range(U):
        for cov in cover:
            cf = {va[(j, u)]: 1.0 for j in cov if (j, u) in va}
            if cf:
                cf[iu(u)] = -1.0
                B.add(cf, -np.inf, 0.0)
    B.add({iu(u): 1.0 for u in range(U)}, 0, stock)
    # 对称破除：同组（或机动池）内单位按编号依次启用
    for u in range(U - 1):
        if units[u][:2] == units[u + 1][:2]:
            B.add({iu(u): 1.0, iu(u + 1): -1.0}, 0, np.inf)
    obj = np.zeros(nv)
    for u, (kind, _, _) in enumerate(units):
        obj[iu(u)] = 1.0 if kind == "pool" else 1e-3        # 先少用机动池，其次少用专属单位
    lo, hi = np.zeros(nv), np.ones(nv)
    r = milp(c=obj, constraints=[B.constraint()], integrality=np.ones(nv), bounds=Bounds(lo, hi),
             options={"disp": False, "time_limit": time_limit})
    if r.x is None:
        return PoolResult(res, -1, [], -1, stock, f"infeasible: {r.message}")
    use = np.round(r.x[len(va) + J:]).astype(int)
    pool = int(sum(use[u] for u, (kind, _, _) in enumerate(units) if kind == "pool"))
    ded = [int(sum(use[u] for u, (kind, k2, _) in enumerate(units) if kind == "ded" and k2 == kk)) for kk in range(k)]
    return PoolResult(res, pool, ded, pool + sum(ded), stock, "optimal")


def pool_table(tb: SubsetTables, masks: list[int]) -> list[PoolResult]:
    """对划分中存在缺口的资源类求最小机动池；无缺口的类记 pool = 0。"""
    need = tb.req[np.array(masks)].sum(axis=0)
    out = []
    for ri, res in enumerate(RES):
        if need[ri] <= tb.stock[ri]:
            out.append(PoolResult(res, 0, [int(tb.req[mm, ri]) for mm in masks], int(need[ri]),
                                  int(tb.stock[ri]), "no_gap"))
        else:
            out.append(min_shared_pool(tb, masks, res))
    return out


__all__ = ["MilpResult", "PoolResult", "solve_partition_milp", "min_shared_pool", "pool_table", "RELAY_RES"]
