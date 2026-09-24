"""思路一（主方法）：精确枚举全部划分，求精确 Pareto 前沿并按规则选方案。

划分以超节点位掩码表示，按"限制增长"规范化消除组号对称：第 1 组含编号最小的超节点，
第 k 组含前 k−1 组之外编号最小的超节点。K 组划分数等于第二类 Stirling 数 S(n, K)。

目标（均越小越好）：
- f_gap  缺口  Σ_r c_r·max(0, Σ_k v_r(G_k) − 库存_r)
- f_tot  资源总量  Σ_r c_r·Σ_k v_r(G_k)
- f_bal  最大组工作量份额  max_k W(G_k)/W(N)
均衡门槛：每组工作量 ≥ β·W(N)/K（β = 0 即不设门槛）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import RES
from .subsets import SubsetTables, popcount

WEIGHTS = {"unit": "按件数（每类单位权重 1）", "stock": "按库存归一化（权重 1/库存）"}


def weights(tb: SubsetTables, kind: str = "unit") -> np.ndarray:
    if kind == "unit":
        return np.ones(len(RES))
    if kind == "stock":
        return 1.0 / np.maximum(tb.stock.astype(float), 1.0)
    raise KeyError(kind)


def _submasks(r: int, n: int, exclude_full: bool) -> np.ndarray:
    bits = [j for j in range(n) if r >> j & 1]
    t = len(bits)
    x = np.arange((1 << t) - (1 if exclude_full else 0), dtype=np.int64)
    out = np.zeros_like(x)
    for j, b in enumerate(bits):
        out |= ((x >> j) & 1) << b
    return out


def _partitions_of(rest: int, k: int, n: int) -> np.ndarray:
    """把位掩码 rest 规范划分为 k 个非空组，返回 (P, k)。"""
    if k == 1:
        return np.array([[rest]], dtype=np.int64) if rest else np.zeros((0, 1), dtype=np.int64)
    low = rest & -rest
    r2 = rest ^ low
    if k == 2:
        if r2 == 0:
            return np.zeros((0, 2), dtype=np.int64)
        g = low | _submasks(r2, n, exclude_full=True)
        return np.stack([g, rest ^ g], axis=1)
    out = []
    for sub in _submasks(r2, n, exclude_full=True):
        g = low | int(sub)
        tail = _partitions_of(rest ^ g, k - 1, n)
        if len(tail):
            out.append(np.concatenate([np.full((len(tail), 1), g, dtype=np.int64), tail], axis=1))
    return np.concatenate(out) if out else np.zeros((0, k), dtype=np.int64)


def stirling2(n: int, k: int) -> int:
    s = [[0] * (k + 1) for _ in range(n + 1)]
    s[0][0] = 1
    for i in range(1, n + 1):
        for j in range(1, min(i, k) + 1):
            s[i][j] = j * s[i - 1][j] + s[i - 1][j - 1]
    return s[n][k]


def enumerate_partitions(n: int, k: int) -> np.ndarray:
    if k > n:
        return np.zeros((0, k), dtype=np.int64)
    return _partitions_of((1 << n) - 1, k, n)


@dataclass
class Evaluated:
    k: int
    masks: np.ndarray        # (P, K)
    need: np.ndarray         # (P, 8) Σ_k v_r(G_k)
    gap_vec: np.ndarray      # (P, 8)
    f_gap: np.ndarray
    f_tot: np.ndarray
    f_bal: np.ndarray        # 最大组工作量份额
    min_share: np.ndarray    # 最小组工作量份额
    shares: np.ndarray       # (P, K)
    redundancy: np.ndarray   # (P, 8) Σ_k v(G_k) − v(N)
    f_red_w: np.ndarray      # 按库存归一化的冗余和（并列时的次级规则）
    compact: np.ndarray      # 组内服务区两两距离之和（km，并列时的次级规则：地理上更紧凑）


def _pair_distance_table(tb: SubsetTables) -> np.ndarray:
    """子集内全部服务区两两距离之和（km）。"""
    xy = tb.inst.area_xy
    n = tb.n
    cent = [np.array([xy[a] for a in g]) for g in tb.nodes]
    # 超节点之间的服务区距离之和、超节点内部距离之和
    inner = np.array([sum(np.hypot(*(p - q)) for i, p in enumerate(c) for q in c[i + 1:]) for c in cent]) / 1000
    cross = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                cross[i, j] = sum(np.hypot(*(p - q)) for p in cent[i] for q in cent[j]) / 1000
    tab = np.zeros(1 << n)
    for b in range(n):
        lo = 1 << b
        m = np.arange(lo)
        # 新加入超节点 b：加上它的内部距离与它到已有超节点的距离
        add = inner[b] + sum(cross[b, j] * ((m >> j) & 1) for j in range(b))
        tab[lo:2 * lo] = tab[:lo] + add
    return tab


def evaluate(tb: SubsetTables, masks: np.ndarray, wkind: str = "unit", workload: str = "busy_h") -> Evaluated:
    c = weights(tb, wkind)
    need = tb.req[masks].sum(axis=1).astype(np.int64)                  # (P, 8)
    stock = tb.stock[None, :]
    gap_vec = np.maximum(need - stock, 0)
    red = need - tb.joint[None, :].astype(np.int64)
    W = tb.wl[workload][masks]                                          # (P, K)
    Wn = float(tb.wl[workload][tb.full])
    shares = W / Wn if Wn > 0 else np.full(W.shape, 1.0 / masks.shape[1])
    cs = weights(tb, "stock")
    comp = _pair_distance_table(tb)[masks].sum(axis=1)
    return Evaluated(masks.shape[1], masks, need, gap_vec, gap_vec @ c, need @ c, shares.max(axis=1),
                     shares.min(axis=1), shares, red, red @ cs, comp)


def pareto_mask(F: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """F (P, d) 越小越好，返回非支配点的布尔掩码（同值点都保留）。"""
    P = len(F)
    keep = np.ones(P, dtype=bool)
    order = np.lexsort(F.T[::-1])
    Fs = F[order]
    for idx in range(P):
        if not keep[order[idx]]:
            continue
        f = Fs[idx]
        dom = np.all(Fs <= f + tol, axis=1) & np.any(Fs < f - tol, axis=1)
        if dom.any():
            keep[order[idx]] = False
    return keep


def pareto_front(ev: Evaluated, beta: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """三目标 (f_gap, f_tot, f_bal) 的精确 Pareto 前沿。

    返回 (前沿目标值 (Q, 3)、每个前沿点上目标值完全相同的划分数、代表划分下标)。
    f_gap、f_tot 只有少数离散取值：同一 (f_gap, f_tot) 下只有 f_bal 最小者可能非支配，
    因此先按 (f_gap, f_tot) 分组取最小 f_bal，再对这些候选点做非支配筛选。
    """
    idx_ok = np.flatnonzero(ev.min_share >= beta / ev.k - 1e-12)
    if not len(idx_ok):
        return np.zeros((0, 3)), np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    g = np.round(ev.f_gap[idx_ok], 9)
    t = np.round(ev.f_tot[idx_ok], 9)
    b = np.round(ev.f_bal[idx_ok], 9)
    key = np.stack([g, t], axis=1)
    ukey, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    bmin = np.full(len(ukey), np.inf)
    np.minimum.at(bmin, inv, b)
    cand = np.column_stack([ukey, bmin])
    keep = pareto_mask(cand)
    front = cand[keep]
    cnt = np.zeros(len(front), dtype=np.int64)
    rep = np.full(len(front), -1, dtype=np.int64)
    for q, (gg, tt, bb) in enumerate(front):
        sel = np.flatnonzero((g == gg) & (t == tt) & (np.abs(b - bb) <= 1e-9))
        cnt[q] = len(sel)
        cands = idx_ok[sel]
        order = np.lexsort((ev.masks[cands, 0], ev.compact[cands], ev.f_red_w[cands]))
        rep[q] = cands[order[0]]
    order = np.lexsort((front[:, 2], front[:, 1], front[:, 0]))
    return front[order], cnt[order], rep[order]


RULES = {
    "main": "均衡门槛 β 下按 缺口 → 资源总量 → 最大工作量份额 字典序",
    "min_resource": "不设均衡门槛，按 缺口 → 资源总量 → 最大工作量份额 字典序（资源最省）",
    "most_balanced": "按 最大工作量份额 → 缺口 → 资源总量 字典序（最均衡）",
}


def select(ev: Evaluated, rule: str = "main", beta: float = 0.5) -> int:
    """按规则选出一个划分，返回下标；无可行划分时返回 −1。并列时依次比较：
    按库存归一化的冗余和、组内服务区两两距离之和（地理紧凑）、第一组掩码（确定性）。"""
    b = beta if rule == "main" else 0.0
    ok = np.flatnonzero(ev.min_share >= b / ev.k - 1e-12)
    if not len(ok):
        return -1
    bal = np.round(ev.f_bal[ok], 9)
    if rule == "most_balanced":
        keys = (ev.masks[ok, 0], ev.compact[ok], ev.f_red_w[ok], ev.f_tot[ok], ev.f_gap[ok], bal)
    else:
        keys = (ev.masks[ok, 0], ev.compact[ok], ev.f_red_w[ok], bal, ev.f_tot[ok], ev.f_gap[ok])
    return int(ok[np.lexsort(keys)[0]])


def group_counts_ok(tb: SubsetTables, masks: np.ndarray) -> np.ndarray:
    """必要条件：每类资源"用到它的组数 ≤ 库存"。返回 (P, 8) 用到的组数。"""
    used = (tb.req[masks] > 0).sum(axis=1)
    return used


def describe(tb: SubsetTables, masks_row: np.ndarray) -> list[list[str]]:
    return [tb.areas_of(int(m)) for m in masks_row]


def n_partitions(tb: SubsetTables, k: int) -> int:
    return stirling2(tb.n, k)


def popcounts(masks: np.ndarray) -> np.ndarray:
    return popcount(masks)
