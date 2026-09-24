"""D 组（1.3 三目标权衡）用到的新增计算：只读 results/q1 与 uavr 内核，结果缓存到 cache/q1_tradeoff_*.csv。

- area_k_curves：每区"恰好 k 个架次"时的最小能耗与最小时间（ILP，k 从最少架次数起逐个加）；
- eps_scan：全局架次上限 K 下的最小总能耗与最小累计时间（各区曲线上做分组背包 DP，精确）；
- split_cost：同机型把载荷 q 的一个架次拆成两个架次的额外能耗与额外时间（连续载荷，逐区逐机型）；
- weight_partition：三目标加权和在归一化权重单纯形上的最优解划分（解析，两个 Pareto 点之间是一条直线）。
"""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from common import io

_VERSION = "v3"


def _cached(name: str, builder) -> pd.DataFrame:
    """表格结果按 CSV 缓存；键含结果版本（q1_summary 的生成时间），结果重算后自动失效。"""
    key = io.cache_key(name, _VERSION, io.q1_summary()["meta"]["created"])
    p = io.cache_path(f"q1_tradeoff_{name}_{key}.csv")
    if p.exists():
        return pd.read_csv(p, keep_default_na=False)
    out = builder()
    out.to_csv(p, index=False)
    return out


@cache
def instance():
    from uavr.solvers.q1.model import build_instance

    return build_instance(io.scenario(), io.arcs(), rho=io.q1_summary()["rho"])


# ---------------------------------------------------------------------------
# 每区 k 架次曲线与全局 ε-约束扫描
# ---------------------------------------------------------------------------
def _area_k_curves(extra: int = 80) -> pd.DataFrame:
    """k 从最少架次数一直算到该区箱数（每箱单独一个架次），全局 K ≤ 80 的扫描因此是精确的。"""
    from scipy.optimize import LinearConstraint

    from uavr.solvers.q1 import pattern_ilp as PI

    inst = instance()
    rows = []
    for a in inst.scn.area_ids:
        pats = inst.area_patterns(a)
        one, ce, ct = np.ones(len(pats)), PI._cost(pats, "energy"), PI._cost(pats, "time")
        k_min = PI.solve_area_lex(inst, a, ("sorties",)).sorties
        for k in range(k_min, min(k_min + extra, int(sum(inst.demand[a]))) + 1):
            fix = [LinearConstraint(one[None, :], k, k)]
            re_, rt_ = PI._solve(pats, inst.demand[a], ce, fix), PI._solve(pats, inst.demand[a], ct, fix)
            if not (re_.success and rt_.success):
                continue
            # 能耗最优解中时间最短者（字典序：能耗 → 时间），给出"按能耗选方案时付出的时间"
            lex = fix + [LinearConstraint(ce[None, :], -np.inf, re_.fun + max(1e-7, 1e-9 * re_.fun))]
            rl = PI._solve(pats, inst.demand[a], ct, lex)
            rows.append({"area_id": a, "k": k, "k_min": k_min, "e_min": float(re_.fun), "t_min": float(rt_.fun),
                         "t_at_emin": float(rl.fun)})
    return pd.DataFrame(rows)


def area_k_curves() -> pd.DataFrame:
    return _cached("area_k", _area_k_curves)


def _eps_scan(k_max: int = 80) -> pd.DataFrame:
    """min Σ_a f_a(k_a) s.t. Σ_a k_a ≤ K（f = 能耗或时间），分组背包 DP；逐区曲线取"≤ k"的下包络。"""
    cur = area_k_curves()
    areas = list(dict.fromkeys(cur.area_id))
    k_lo = int(cur.groupby("area_id").k_min.first().sum())
    out = {}
    for col in ("e_min", "t_min"):
        best = {0: (0.0, {})}
        for a in areas:
            sub = cur[cur.area_id == a].sort_values("k")
            ks, vals = sub.k.to_numpy(), sub[col].to_numpy()
            nxt = {}
            for K0, (v0, ch0) in best.items():
                for k, v in zip(ks, vals, strict=True):
                    K1 = K0 + int(k)
                    if K1 > k_max:
                        continue
                    if K1 not in nxt or v0 + v < nxt[K1][0] - 1e-12:
                        nxt[K1] = (v0 + v, {**ch0, a: int(k)})
            best = nxt
        # 架次上限 K：取所有 ≤ K 的最小值
        vals, run, run_ch = {}, np.inf, {}
        for K in range(k_lo, k_max + 1):
            if K in best and best[K][0] < run - 1e-12:
                run, run_ch = best[K]
            vals[K] = (run, dict(run_ch))
        out[col] = vals
    k_min_area = cur.groupby("area_id").k_min.first().to_dict()
    t_lex = cur.set_index(["area_id", "k"]).t_at_emin
    rows = []
    for K in range(k_lo, k_max + 1):
        e, ch_e = out["e_min"][K]
        t, _ = out["t_min"][K]
        rows.append({"K": K, "e_min": e, "t_min": t, "t_at_emin": float(sum(t_lex[(a, k)] for a, k in ch_e.items())),
                     "sorties_used": int(sum(ch_e.values())),
                     "extra_areas": ",".join(a for a, k in ch_e.items() if k > k_min_area[a])})
    return pd.DataFrame(rows)


def eps_scan() -> pd.DataFrame:
    return _cached("eps", _eps_scan)


# ---------------------------------------------------------------------------
# 同型拆分代价
# ---------------------------------------------------------------------------
def _split_cost(nq: int = 41, nsplit: int = 21) -> pd.DataFrame:
    from uavr.physics.energy import direct_trip_energy
    from uavr.solvers.q1.model import direct_trip_duration

    inst = instance()
    scn, arcs = inst.scn, inst.arcs
    rows = []
    for g in ("A", "B", "C"):
        dt = scn.drone_types[g]
        for a in scn.area_ids:
            out, back = arcs[(scn.depot_id, a)], arcs[(a, scn.depot_id)]
            qmax = min(dt.max_payload_kg, inst.qstar[(a, g)])
            if not np.isfinite(qmax) or qmax <= 0:
                continue

            def e(q, dt=dt, out=out, back=back):
                return direct_trip_energy(dt, out, back, q, scn.const)

            t_extra = direct_trip_duration(dt, out, back, 0)      # 多一个架次：准备 + 交接底数 + 往返飞行
            for q in np.linspace(0, qmax, nq):
                q1s = np.linspace(0, q / 2, nsplit)
                costs = [e(q1) + e(q - q1) - e(q) for q1 in q1s]
                j = int(np.argmin(costs))
                rows.append({"type_id": g, "area_id": a, "q": float(q), "qmax": float(qmax),
                             "split_kwh": float(costs[j]), "q1_best": float(q1s[j]), "e_one": float(e(q)),
                             "t_extra_s": float(t_extra)})
    return pd.DataFrame(rows)


def split_cost() -> pd.DataFrame:
    return _cached("split", _split_cost)


# ---------------------------------------------------------------------------
# 权重空间划分（两个 Pareto 点：P1 最优方案 18 架次、P2 能耗最低方案 19 架次）
# ---------------------------------------------------------------------------
def pareto_points() -> pd.DataFrame:
    g = io.q1_table("q1_pareto_global.csv").sort_values("sorties").reset_index(drop=True)
    return g[["sorties", "energy_kwh", "time_s"]].astype(float)


def weight_partition(scale: np.ndarray) -> dict:
    """归一化 f̃_i = f_i / scale_i 下 P2 优于 P1 的条件 Σ w_i·c_i < 0（c = (f(P2) − f(P1)) / scale）。

    返回系数 c（架次、能耗、时间顺序）、P2 区域在单纯形两条边上的能耗权重端点与所占面积比例。
    """
    pts = pareto_points().to_numpy()
    c = (pts[1] - pts[0]) / np.asarray(scale, float)
    cs, ce, ct = c
    # 边 w_T = 0：w_E·|ce| = cs·(1 − w_E)；边 w_s = 0：w_E·|ce| = ct·(1 − w_E)
    e_on_s = cs / (cs - ce)
    e_on_t = ct / (ct - ce)
    area = (1 - e_on_s) * (1 - e_on_t)            # P2 区域（顶点三角形）占单纯形面积的比例
    return {"c": c, "wE_edge_sT0": float(e_on_s), "wE_edge_s0": float(e_on_t), "p2_area_frac": float(area)}
