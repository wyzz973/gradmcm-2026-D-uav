"""思路三：资源协同增益图 + 谱聚类 + 精确评价的局部搜索（可解释启发式，可扩展到大规模）。

协同增益（两个超节点放在同一组能省多少资源）：
    s_ij = Σ_r c_r [ v_r({i}) + v_r({j}) − v_r({i, j}) ] ≥ 0
时间上互补（同一架飞机或同一块电池可先后使用）或引用同一中继架次的超节点，增益大。
在协同图上做归一化谱聚类得到初始 K 组，再以精确目标（子集表查表）做"单点迁移 + 两点交换"局部搜索，
接受准则为字典序（均衡门槛违约量 → 缺口 → 资源总量 → 最大工作量份额）。
另给两个对照起点：按服务区坐标的地理 K-Means、随机划分。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .enumerate import weights
from .subsets import SubsetTables


def synergy_matrix(tb: SubsetTables, wkind: str = "stock") -> np.ndarray:
    c = weights(tb, wkind)
    n = tb.n
    single = np.array([tb.req[1 << i] @ c for i in range(n)])
    S = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            S[i, j] = S[j, i] = single[i] + single[j] - tb.req[(1 << i) | (1 << j)] @ c
    return S


def _kmeans(X: np.ndarray, k: int, rng: np.random.Generator, restarts: int = 20, iters: int = 100) -> np.ndarray:
    best, best_cost = None, np.inf
    for _ in range(restarts):
        cent = X[rng.choice(len(X), k, replace=False)]
        lab = np.zeros(len(X), dtype=int)
        for _ in range(iters):
            d = ((X[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
            new = d.argmin(1)
            for kk in range(k):
                if not (new == kk).any():
                    new[d[:, kk].argmin()] = kk
            if (new == lab).all():
                break
            lab = new
            cent = np.array([X[lab == kk].mean(0) for kk in range(k)])
        cost = ((X - cent[lab]) ** 2).sum()
        if cost < best_cost:
            best, best_cost = lab.copy(), cost
    return best


def spectral_labels(S: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    n = len(S)
    W = S + 1e-6 * (np.ones((n, n)) - np.eye(n))          # 保证连通
    d = W.sum(1)
    Dm = np.diag(1 / np.sqrt(d))
    L = np.eye(n) - Dm @ W @ Dm
    _, vec = np.linalg.eigh(L)
    U = vec[:, :k]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    return _kmeans(U, k, np.random.default_rng(seed))


def geographic_labels(tb: SubsetTables, k: int, seed: int = 0) -> np.ndarray:
    xy = np.array([np.mean([tb.inst.area_xy[a] for a in g], axis=0) for g in tb.nodes]) / 1000.0
    return _kmeans(xy, k, np.random.default_rng(seed))


def labels_to_masks(lab: np.ndarray, k: int) -> list[int]:
    masks = [0] * k
    for i, g in enumerate(lab):
        masks[g] |= 1 << i
    return masks


def canonical(masks: list[int]) -> list[int]:
    ms = [m for m in masks if m]
    return sorted(ms, key=lambda m: (m & -m))


@dataclass
class LSResult:
    start: str
    masks: list[int]
    key: tuple
    moves: int
    runtime_s: float


def objective_key(tb: SubsetTables, masks: list[int], beta: float, c: np.ndarray, workload: str) -> tuple:
    k = len(masks)
    if any(m == 0 for m in masks):
        return (np.inf,)
    arr = np.array(masks)
    need = tb.req[arr].sum(axis=0)
    gap = np.maximum(need - tb.stock, 0) @ c
    tot = need @ c
    shares = tb.wl[workload][arr] / float(tb.wl[workload][tb.full])
    viol = max(0.0, beta / k - shares.min())
    return (round(viol, 12), round(float(gap), 9), round(float(tot), 9), round(float(shares.max()), 9))


def local_search(tb: SubsetTables, masks: list[int], beta: float = 0.5, wkind: str = "unit",
                 workload: str = "busy_h", start: str = "", max_rounds: int = 200) -> LSResult:
    t0 = time.perf_counter()
    c = weights(tb, wkind)
    k = len(masks)
    cur = list(masks)
    best = objective_key(tb, cur, beta, c, workload)
    moves = 0
    for _ in range(max_rounds):
        improved = False
        # 单点迁移
        for i in range(tb.n):
            src = next(g for g in range(k) if cur[g] >> i & 1)
            for dst in range(k):
                if dst == src:
                    continue
                cand = list(cur)
                cand[src] &= ~(1 << i)
                cand[dst] |= 1 << i
                key = objective_key(tb, cand, beta, c, workload)
                if key < best:
                    cur, best, improved = cand, key, True
                    moves += 1
                    break
            if improved:
                break
        if improved:
            continue
        # 两点交换
        for i in range(tb.n):
            gi = next(g for g in range(k) if cur[g] >> i & 1)
            for j in range(i + 1, tb.n):
                gj = next(g for g in range(k) if cur[g] >> j & 1)
                if gi == gj:
                    continue
                cand = list(cur)
                cand[gi] = (cand[gi] & ~(1 << i)) | (1 << j)
                cand[gj] = (cand[gj] & ~(1 << j)) | (1 << i)
                key = objective_key(tb, cand, beta, c, workload)
                if key < best:
                    cur, best, improved = cand, key, True
                    moves += 1
                    break
            if improved:
                break
        if not improved:
            break
    return LSResult(start, canonical(cur), best, moves, time.perf_counter() - t0)


def iterated_local_search(tb: SubsetTables, masks: list[int], beta: float = 0.5, wkind: str = "unit",
                          workload: str = "busy_h", start: str = "", iters: int = 60, kick: int = 2,
                          seed: int = 0) -> LSResult:
    """迭代局部搜索（ILS）：局部最优后随机迁移 kick 个超节点再下降，只接受更优（字典序）的解。"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    k = len(masks)
    best = local_search(tb, masks, beta, wkind, workload, start)
    cur, moves = list(best.masks), best.moves
    for _ in range(iters):
        cand = list(cur)
        for _ in range(kick):
            i = int(rng.integers(tb.n))
            src = next(g for g in range(k) if cand[g] >> i & 1)
            dst = int(rng.integers(k - 1))
            dst += dst >= src
            cand[src] &= ~(1 << i)
            cand[dst] |= 1 << i
        if any(m == 0 for m in cand):
            continue
        r = local_search(tb, cand, beta, wkind, workload, start)
        moves += r.moves
        if r.key < best.key:
            best, cur = r, list(r.masks)
    return LSResult(start, best.masks, best.key, moves, time.perf_counter() - t0)


def run_heuristics(tb: SubsetTables, k: int, beta: float = 0.5, wkind: str = "unit", workload: str = "busy_h",
                   n_random: int = 30, seed: int = 0, ils_iters: int = 60) -> list[LSResult]:
    """谱聚类、地理 K-Means、随机起点：各自报告起点、局部搜索（LS）与迭代局部搜索（ILS）的结果。"""
    rng = np.random.default_rng(seed)
    c = weights(tb, wkind)
    out: list[LSResult] = []
    S = synergy_matrix(tb)
    for name, lab in (("谱聚类", spectral_labels(S, k, seed)), ("地理K-Means", geographic_labels(tb, k, seed))):
        m0 = labels_to_masks(lab, k)
        if any(x == 0 for x in m0):
            continue
        t0 = time.perf_counter()
        out.append(LSResult(name + "（起点）", canonical(m0), objective_key(tb, m0, beta, c, workload), 0,
                            time.perf_counter() - t0))
        out.append(local_search(tb, m0, beta, wkind, workload, name + "+局部搜索"))
        out.append(iterated_local_search(tb, m0, beta, wkind, workload, name + "+迭代局部搜索", ils_iters,
                                         seed=seed))
    for r in range(n_random):
        lab = rng.integers(0, k, tb.n)
        lab[rng.choice(tb.n, k, replace=False)] = np.arange(k)
        m0 = labels_to_masks(lab, k)
        out.append(local_search(tb, m0, beta, wkind, workload, f"随机{r:02d}+局部搜索"))
        out.append(iterated_local_search(tb, m0, beta, wkind, workload, f"随机{r:02d}+迭代局部搜索", ils_iters,
                                         seed=seed + r + 1))
    return out
