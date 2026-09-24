"""思路五：缺口原因——精确 Shapley 归因、组超额、"峰值错位 + 共享复制"分解与必要条件检验。

记 v_r(S) 为超节点集合 S 独立执行所需的 r 类单位数，N 为全体。对划分 P = {G_1,…,G_K}：

    冗余_r = Σ_k v_r(G_k) − v_r(N)
           = [Σ_k max_τ o_k(τ) − max_τ Σ_k o_k(τ)]  峰值错位（各组峰值不在同一时刻，≥ 0）
           + [max_τ Σ_k o_k(τ) − max_τ o_N(τ)]      共享复制（一个中继架次被多组引用而被复制，运输类恒为 0）
    缺口_r = max(0, Σ_k v_r(G_k) − 库存_r) = max(0, 冗余_r − 富余_r)，富余_r = 库存_r − v_r(N) ≥ 0

Shapley 值 φ_i 把联合需求 v(N) 精确分摊到各超节点（Σ_i φ_i = v(N)）；
组超额 e_k = v(G_k) − Σ_{i∈G_k} φ_i，满足 Σ_k e_k = 冗余，把冗余分摊到各组。
必要条件：每个用到 r 类资源的组至少要 1 个单位，因此"用到的组数 ≤ 库存"是零缺口的必要条件。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .data import RES, RES_CN, RES_UNIT, TRANSPORT_RES
from .subsets import SubsetTables, popcount


def shapley(tb: SubsetTables) -> np.ndarray:
    """精确 Shapley 值，(n, 8)。"""
    n = tb.n
    full = np.arange(1 << n, dtype=np.int64)
    size = popcount(full)
    w = np.array([math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n) if s < n else 0.0
                  for s in range(n + 1)])
    phi = np.zeros((n, len(RES)))
    for i in range(n):
        S = full[(full >> i & 1) == 0]
        marg = tb.req[S | (1 << i)] - tb.req[S]
        phi[i] = (w[size[S]][:, None] * marg).sum(axis=0)
    return phi


def decompose(tb: SubsetTables, masks: list[int]) -> pd.DataFrame:
    """逐类资源：分组需求、联合需求、冗余 = 峰值错位 + 共享复制、富余、缺口，以及必要条件。"""
    rows = []
    joint = tb.joint
    for ri, res in enumerate(RES):
        profs = [tb.profile(m, res) for m in masks]
        sum_peaks = int(sum(p.max() if len(p) else 0 for p in profs))
        peak_of_sum = int(np.sum(profs, axis=0).max()) if len(tb.events[res]) else 0
        vN = int(joint[ri])
        need = int(sum(tb.req[m, ri] for m in masks))
        assert need == sum_peaks, (res, need, sum_peaks)
        stock = int(tb.stock[ri])
        used_groups = int(sum(tb.req[m, ri] > 0 for m in masks))
        red = need - vN
        mis = sum_peaks - peak_of_sum
        dup = peak_of_sum - vN
        if res in TRANSPORT_RES:
            assert dup == 0, (res, dup)
        rows.append({
            "res": res, "res_cn": RES_CN[res], "unit": RES_UNIT[res],
            "group_need": [int(tb.req[m, ri]) for m in masks], "need_sum": need, "joint_need": vN,
            "redundancy": red, "peak_misalignment": mis, "sharing_duplication": dup,
            "stock": stock, "surplus": stock - vN, "gap": max(0, need - stock),
            "gap_identity_ok": max(0, need - stock) == max(0, red - (stock - vN)),
            "used_groups": used_groups, "necessary_ok": used_groups <= stock,
        })
    return pd.DataFrame(rows)


def cause_text(row: pd.Series) -> str:
    """把一类资源的缺口原因写成一句话。"""
    if row.gap <= 0:
        return ""
    parts = []
    if row.peak_misalignment > 0:
        parts.append(f"峰值错位 {row.peak_misalignment} {row.unit}")
    if row.sharing_duplication > 0:
        parts.append(f"共享复制 {row.sharing_duplication} {row.unit}")
    s = (f"{row.res_cn}缺 {row.gap} {row.unit}：分组后需求 {row.need_sum}（联合 {row.joint_need}），"
         f"冗余 {row.redundancy}（{'、'.join(parts) if parts else '无'}），库存富余仅 {row.surplus}")
    if not row.necessary_ok:
        s += f"；且有 {row.used_groups} 个组都要用到该类资源，超过库存 {row.stock}，整数不可分必然缺口"
    return s


def group_excess(tb: SubsetTables, masks: list[int], phi: np.ndarray) -> pd.DataFrame:
    rows = []
    for kk, m in enumerate(masks):
        members = [i for i in range(tb.n) if m >> i & 1]
        e = tb.req[m] - phi[members].sum(axis=0)
        rows.append({"group": kk + 1, "areas": ",".join(tb.areas_of(m)),
                     **{f"excess_{r}": float(e[ri]) for ri, r in enumerate(RES)}})
    return pd.DataFrame(rows)


def identity_checks(tb: SubsetTables, masks: list[int], phi: np.ndarray, dec: pd.DataFrame,
                    exc: pd.DataFrame) -> dict[str, bool]:
    red = dec.set_index("res").redundancy
    return {
        "shapley_efficiency": bool(np.allclose(phi.sum(axis=0), tb.joint, atol=1e-9)),
        "excess_equals_redundancy": bool(all(abs(exc[f"excess_{r}"].sum() - red[r]) < 1e-9 for r in RES)),
        "redundancy_decomposition": bool((dec.redundancy == dec.peak_misalignment + dec.sharing_duplication).all()),
        "gap_identity": bool(dec.gap_identity_ok.all()),
        "transport_no_duplication": bool((dec.set_index("res").loc[list(TRANSPORT_RES), "sharing_duplication"]
                                          == 0).all()),
        "k1_zero_redundancy": bool((tb.req[tb.full] - tb.joint == 0).all()),
        "subadditive_pairs": bool(_subadditive(tb)),
    }


def _subadditive(tb: SubsetTables, samples: int = 2000, seed: int = 0) -> bool:
    rng = np.random.default_rng(seed)
    full = tb.full
    for _ in range(samples):
        a = int(rng.integers(0, full + 1))
        b = int(rng.integers(0, full + 1)) & ~a
        if (tb.req[a | b] > tb.req[a] + tb.req[b]).any():
            return False
    return True
