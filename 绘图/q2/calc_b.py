"""问题二 D–F 组（权衡、资源弹性、算法与验证，Q2-20 ~ Q2-34）的新增计算与数据整理。

只读 results/q2、data/processed 与 uavr 内核，不改求解代码；耗时的结果缓存到 cache/q2_*（文件名带版本号）。

- alns_traces：按正式运行的配置（ALNSConfig(iters=3000, seed=0..7, time_limit_s=120)，从构造解出发）重跑 8 个种子，
  用子类包装记录逐次迭代的所选算子、当时的算子权重、试探解目标与时刻（src 里的 ALNS 只每 25 次迭代存一次目标，
  也不记时刻）。算法本身一行不改：包装只在算子调用前后记账，随机数序列与正式运行相同，
  因此最终结果与 results/q2/q2_alns_runs.csv 逐项一致（Q2-32 的 stats 中核对）。
- templates：全部 ≤ 3 站可行模板（158 万个）的时长、能耗、站数（Q2-29、Q2-30）。
- frontier_points：合并各来源的零延误可行解，给出完成时间—能耗平面的非支配阶梯（Q2-20 ~ Q2-23）。
"""
from __future__ import annotations

import functools
import json
import pickle
import time
from functools import cache

import numpy as np
import pandas as pd

import config as C
from common import io
from q2 import data as D

VERSION = "v1"
SEEDS = tuple(range(8))
ALNS_KW = dict(iters=3000, time_limit_s=120.0)          # 与 pipeline.matheuristic 第 0 轮相同
DESTROY = ["d_random", "d_area", "d_worst", "d_sortie", "d_type"]
REPAIR = ["r_greedy", "r_regret"]
DESTROY_CN = {"d_random": "随机移除", "d_area": "按服务区移除", "d_worst": "按延误贡献移除",
              "d_sortie": "拆散架次", "d_type": "按机型拆散"}
REPAIR_CN = {"r_greedy": "贪心插入", "r_regret": "regret-2 插入"}


# ---------------------------------------------------------------------------
# 缓存
# ---------------------------------------------------------------------------
def _cached(name: str, key: dict, compute):
    """本地自产缓存（只含 dict / list / 数值 / numpy 数组），键不符或文件缺失时重算。"""
    path = C.CACHE / f"q2_{name}_{VERSION}.pkl"
    if path.exists():
        obj = io.load_pickle(path)
        if obj.get("key") == key:
            return obj["value"]
    value = compute()
    C.CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"key": key, "value": value}, f)
    tmp.replace(path)
    return value


def _mtime(name: str) -> float:
    return round((C.RESULTS["q2"] / name).stat().st_mtime, 3)


@cache
def instance():
    from uavr.solvers.q2.model import build_instance

    return build_instance(io.scenario(), io.arcs())


# ---------------------------------------------------------------------------
# ALNS 逐次迭代轨迹
# ---------------------------------------------------------------------------
def _trace_class():
    from uavr.solvers.q2.alns import ALNS

    class TraceALNS(ALNS):
        """只记账、不改算法：移除算子被调用即一次迭代开始；修复正常返回后的下一次 _full 就是主循环对试探解的评估。"""

        def __init__(self, inst, cfg):
            super().__init__(inst, cfg)
            self.rec = {"t_start": [], "di": [], "ri": [], "dw": [], "rw": [], "f": [], "t_eval": []}
            self._it = 0
            self._pending = None
            self._t0 = time.perf_counter()
            self.destroy_ops = [self._wrap_destroy(i, op) for i, op in enumerate(self.destroy_ops)]
            self.repair_ops = [self._wrap_repair(i, op) for i, op in enumerate(self.repair_ops)]
            self.f0 = (np.nan, np.nan)

        def _wrap_destroy(self, i, op):
            @functools.wraps(op)
            def w(specs, q):
                self._it += 1
                r = self.rec
                r["t_start"].append(time.perf_counter() - self._t0)
                r["di"].append(i)
                r["ri"].append(-1)
                r["dw"].append(list(self.dw))
                r["rw"].append(list(self.rw))
                r["f"].append(np.nan)
                r["t_eval"].append(np.nan)
                return op(specs, q)
            return w

        def _wrap_repair(self, i, op):
            @functools.wraps(op)
            def w(specs, units):
                self.rec["ri"][-1] = i
                out = op(specs, units)
                self._pending = self._it            # 修复正常返回：下一次 _full 是主循环的评估
                return out
            return w

        def construct(self):
            specs = super().construct()
            self._pending = 0                       # 构造解的评估（第 0 次迭代）
            return specs

        def _full(self, specs):
            out = super()._full(specs)
            if self._pending is not None:
                it, self._pending = self._pending, None
                t = time.perf_counter() - self._t0
                if it == 0:
                    self.f0 = (out[0], t)
                else:
                    self.rec["f"][it - 1] = out[0]
                    self.rec["t_eval"][it - 1] = t
            return out

        def run(self, init=None):
            self._t0 = time.perf_counter()
            return super().run(init)

    return TraceALNS


def _run_traces() -> dict:
    from uavr.solvers.q2.alns import ALNSConfig

    inst = instance()
    TraceALNS = _trace_class()
    out = {}
    for sd in SEEDS:
        al = TraceALNS(inst, ALNSConfig(seed=sd, **ALNS_KW))
        res = al.run(None)
        r, m = al.rec, res.metrics
        out[sd] = {
            "t_start": np.asarray(r["t_start"]), "t_eval": np.asarray(r["t_eval"]), "f": np.asarray(r["f"]),
            "di": np.asarray(r["di"], dtype=np.int8), "ri": np.asarray(r["ri"], dtype=np.int8),
            "dw": np.asarray(r["dw"]), "rw": np.asarray(r["rw"]),
            "f0": float(al.f0[0]), "t0": float(al.f0[1]),
            "hist": np.asarray(res.history, dtype=float),
            "final": {"makespan_s": float(m.makespan_s), "energy_kwh": float(m.energy_kwh), "sorties": int(m.sorties),
                      "tardiness": float(m.tardiness), "hard_viol_s": float(m.hard_viol_s),
                      "scalar": float(al.F(m)), "runtime_s": float(res.runtime_s),
                      "n_archive": len(al.archive)},
            "op_weights": {"destroy": [float(v) for v in res.op_stats["destroy_weights"].values()],
                           "repair": [float(v) for v in res.op_stats["repair_weights"].values()]},
        }
        print(f"[q2] ALNS 种子 {sd}：完成 {m.makespan_s:.1f} s，{res.runtime_s:.1f} s，迭代 {len(r['di'])} 次")
    return out


def alns_traces() -> dict:
    """{种子: 轨迹}（首次约 3 min）。目标为 ALNS 的加权标量：可行且零延误时 ≈ 完成时间 + 0.01·能耗 + 0.001·架次。"""
    key = {"seeds": list(SEEDS), **ALNS_KW, "src": _src_stamp()}
    return _cached("alns_trace", key, _run_traces)


def _src_stamp() -> str:
    """求解代码的指纹：alns / schedule / model 变化后轨迹自动重算。"""
    from pathlib import Path

    import uavr.solvers.q2 as pkg

    root = Path(pkg.__file__).parent
    return io.cache_key(*[(root / f).read_text(encoding="utf-8") for f in ("alns.py", "schedule.py", "model.py")])


def best_so_far(tr: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(迭代 0..N, 评估时刻, 截至该迭代的最好目标)。修复失败的迭代沿用上一时刻的值。"""
    f = np.concatenate([[tr["f0"]], tr["f"]])
    t = np.concatenate([[tr["t0"]], np.where(np.isfinite(tr["t_eval"]), tr["t_eval"], tr["t_start"])])
    it = np.arange(len(f))
    fb = np.fmin.accumulate(np.where(np.isfinite(f), f, np.inf))
    return it, t, fb


# ---------------------------------------------------------------------------
# 全部模板（Q2-29、Q2-30）
# ---------------------------------------------------------------------------
@cache
def templates() -> dict[str, pd.DataFrame]:
    """{机型: DataFrame(duration_s, energy_kwh, n_stops, weight_kg)}，全部 ≤ 3 站可行模板（约 1 s）。"""
    from uavr.solvers.q2 import enum as E

    sets = E.all_templates(instance())
    return {g: pd.DataFrame({"duration_s": s.duration, "energy_kwh": s.energy, "n_stops": s.n_stops.astype(int),
                             "weight_kg": s.weight}) for g, s in sets.items()}


# ---------------------------------------------------------------------------
# 权衡：合并各来源的可行解（Q2-20 ~ Q2-23）
# ---------------------------------------------------------------------------
def feasible_points() -> pd.DataFrame:
    """全部零延误、硬时限满足的可行方案（完成时间、能耗、架次、机型构成、来源）。

    来源：本文方案；ε-约束各点（完成时间上限 → 最少能耗）；三个单目标方案；价格与分支的两个可行方案；
    ALNS 最好解（多种子）。排程后出现延误的价格与分支变体、放开准时约束的方案不计入（不满足准时要求）。
    """
    rows = []
    s = io.result_json("q2", "q2_summary.json")["main"]
    rows.append(dict(src="ours", label="本文方案", makespan_s=s["makespan_s"], energy_kwh=s["energy_kwh"],
                     sorties=s["sorties"], n_A=s["n_A"], n_B=s["n_B"], n_C=s["n_C"],
                     wmean_delivery_s=s["wmean_delivery_s"], tardiness=s["tardiness"]))
    to = D.table("q2_tradeoffs.csv")
    ok = to[(to.status != "infeasible") & (to.tardiness.fillna(1) <= 1e-9) & (to.hard_viol_s.fillna(1) <= 1e-9)]
    names = {"min_energy": "最少能耗", "min_sorties": "最少架次", "min_wdelivery": "最早送达"}
    for r in ok.itertuples():
        if r.case.startswith("makespan_cap"):
            src, lab = "eps", f"完成时间 ≤ {r.cap_makespan_s:.0f} s"
        else:
            src, lab = r.case, names.get(r.case, r.case)
        rows.append(dict(src=src, label=lab, cap_s=r.cap_makespan_s, makespan_s=r.makespan_s, energy_kwh=r.energy_kwh,
                         sorties=r.sorties, n_A=r.n_A, n_B=r.n_B, n_C=r.n_C, wmean_delivery_s=r.wmean_delivery_s,
                         tardiness=r.tardiness))
    pb = D.table("bounds/price_and_branch.csv")
    pb = pb[pb.feasible_schedule.astype(bool) & (pb.tardiness.fillna(1) <= 1e-9) & (pb.hard_viol_s.fillna(1) <= 1e-9)]
    sch = D.table("bounds/price_and_branch_best_schedule.csv").type_id.value_counts()
    for r in pb.itertuples():
        mix = {f"n_{g}": float(sch.get(g, 0)) for g in D.TYPES} if r.variant == "pb_makespan" else {}
        if r.variant == "pb_energy_cap100":
            pm = pb_energy_mix()
            mix = {f"n_{g}": float(pm[f"n_{g}"]) for g in D.TYPES} if pm["matches_record"] else {}
        rows.append(dict(src="pb_" + r.objective, label=f"价格与分支（{'完成时间' if r.objective == 'makespan' else '能耗'}）",
                         makespan_s=r.makespan_s, energy_kwh=r.energy_kwh, sorties=r.sorties,
                         wmean_delivery_s=r.wmean_delivery_s, tardiness=r.tardiness, **mix))
    mh = D.table("q2_matheuristic_history.csv")
    for r in mh.itertuples():
        if r.method.startswith("ALNS") and r.tardiness <= 1e-9:
            rows.append(dict(src="alns", label="ALNS", makespan_s=r.makespan_s, energy_kwh=r.energy_kwh,
                             sorties=r.sorties, n_A=r.n_A, n_B=r.n_B, n_C=r.n_C,
                             wmean_delivery_s=r.wmean_delivery_s, tardiness=r.tardiness))
        elif r.method.startswith("CP-SAT") and r.round < mh["round"].max():
            rows.append(dict(src="cpsat_round", label=f"CP-SAT 第 {r.round} 轮", makespan_s=r.makespan_s,
                             energy_kwh=r.energy_kwh, sorties=r.sorties, n_A=r.n_A, n_B=r.n_B, n_C=r.n_C,
                             wmean_delivery_s=r.wmean_delivery_s, tardiness=r.tardiness))
    df = pd.DataFrame(rows)
    df["dominated"] = [bool(((df.makespan_s <= m + 1e-9) & (df.energy_kwh <= e + 1e-9)
                             & ((df.makespan_s < m - 1e-9) | (df.energy_kwh < e - 1e-9))).any())
                       for m, e in zip(df.makespan_s, df.energy_kwh, strict=True)]
    return df


def nondominated(df: pd.DataFrame) -> pd.DataFrame:
    """完成时间—能耗非支配点（按完成时间升序）；完全重合的点只留一个（优先本文方案）。"""
    nd = df[~df.dominated].copy()
    nd["_pri"] = (nd.src != "ours").astype(int)
    nd = nd.sort_values(["makespan_s", "_pri"]).drop_duplicates(["makespan_s", "energy_kwh"])
    return nd.drop(columns="_pri").reset_index(drop=True)


PLANS = [("ours", "本文方案"), ("min_wdelivery", "最早送达"), ("min_sorties", "最少架次"), ("min_energy", "最少能耗"),
         ("relax_on_time→min_makespan", "放开准时约束"), ("q1", "问题一方案")]


def plan_table() -> pd.DataFrame:
    """收益表（Q2-22、Q2-23）：本文方案、三个单目标方案、放开准时约束的最短完成时间方案、问题一方案（在问题二条件下执行）。"""
    s = io.result_json("q2", "q2_summary.json")["main"]
    to = D.table("q2_tradeoffs.csv").set_index("case")
    q1 = D.table("q2_q1_baseline.csv").iloc[0]
    rows = []
    for key, name in PLANS:
        if key == "ours":
            r = dict(makespan_s=s["makespan_s"], energy_kwh=s["energy_kwh"], sorties=s["sorties"],
                     wmean_delivery_s=s["wmean_delivery_s"], tardiness=s["tardiness"], hard_viol_s=s["hard_viol_s"])
        elif key == "q1":
            r = dict(makespan_s=q1.makespan_s, energy_kwh=q1.energy_kwh, sorties=q1.sorties,
                     wmean_delivery_s=q1.wmean_delivery_s, tardiness=q1.tardiness, hard_viol_s=q1.hard_viol_s)
        else:
            t = to.loc[key]
            r = dict(makespan_s=t.makespan_s, energy_kwh=t.energy_kwh, sorties=t.sorties,
                     wmean_delivery_s=t.wmean_delivery_s, tardiness=t.tardiness, hard_viol_s=t.hard_viol_s)
        rows.append({"key": key, "name": name, **{k: float(v) for k, v in r.items()}})
    return pd.DataFrame(rows)


def energy_lb_points() -> pd.DataFrame:
    """零延误下"完成时间 ≤ C̄"时的能耗 LP 下界（列生成，全部 158 万个模板）：上限扫描 10 点 + 本文方案处 1 点。

    有效用法：完成时间为 m 的任何零延误方案都满足"完成时间 ≤ C̄"（C̄ ≥ m），能耗 ≥ LB(C̄)；
    因此对 m ∈ (C̄_{i−1}, C̄_i] 取 LB(C̄_i)，得到一条保守的下界阶梯（相邻两点之间不做插值）。
    """
    sc = D.table("bounds/cap_scan_lb.csv")
    rows = [{"cap_s": float(r.c_cap_s), "lb_kwh": float(r.energy_lb), "src": "scan"} for r in sc.itertuples()]
    lx = io.result_json("q2", "bounds/lexi_bounds_at_final.json")
    rows.append({"cap_s": float(lx["makespan_cap_s"]), "lb_kwh": float(lx["energy"]["lp"]), "src": "final"})
    return pd.DataFrame(rows).sort_values("cap_s").reset_index(drop=True)


def lp_value(bound: str) -> float:
    return float(D.table("bounds/lp_bounds.csv").set_index("bound").loc[bound, "lp_value"])


def lb_staircase(x_max: float) -> tuple[np.ndarray, np.ndarray]:
    """能耗下界阶梯的折线顶点（自完成时间下界起，到 x_max 止）；最后一段取不限完成时间的能耗 LP 下界。"""
    pts = energy_lb_points()
    m_lb = lp_value("c_makespan")
    e_inf = lp_value("b_energy")
    xs, ys = [m_lb], [float(pts.lb_kwh.iloc[0])]
    for i in range(len(pts)):
        c = float(pts.cap_s.iloc[i])
        if c >= x_max:
            break
        nxt = float(pts.lb_kwh.iloc[i + 1]) if i + 1 < len(pts) else e_inf
        xs += [c, c]
        ys += [ys[-1], nxt]
    xs.append(x_max)
    ys.append(ys[-1])
    return np.asarray(xs), np.asarray(ys)


def front_staircase(nd: pd.DataFrame, x_max: float) -> tuple[np.ndarray, np.ndarray]:
    """非支配点的"可达阶梯"（给定完成时间上限下已知的最少能耗）：水平到下一点的完成时间，再垂直下降。"""
    xs, ys = [], []
    for i, r in enumerate(nd.itertuples()):
        if r.makespan_s >= x_max:
            break
        if i:
            xs.append(r.makespan_s)
            ys.append(ys[-1])
        xs.append(r.makespan_s)
        ys.append(r.energy_kwh)
    xs.append(x_max)
    ys.append(ys[-1])
    return np.asarray(xs), np.asarray(ys)


def _run_pb_energy() -> dict:
    """按 bounds.run_bounds 的同一流程重建价格与分支的列池（各零延误 LP 的列 + 三个 LP 中每型约化成本最小的 800 列），
    再求 pb_energy_cap100（min 能耗 | 完成时间 ≤ 6238 s）的整数组批并排程。只用来补记该方案的机型构成。"""
    from uavr.solvers.q2 import bounds as B

    inst = instance()
    pool = B.build_pool(inst)
    cg = B.CG(inst, pool)
    specs = [B.LPSpec("c0_makespan_ontime", "makespan", zero_tardy=True),
             B.LPSpec("b0_energy_ontime_cap", "energy", zero_tardy=True, c_cap=6238.0),
             B.LPSpec("a0_sorties_ontime_cap", "sorties", zero_tardy=True, c_cap=6238.0)]
    caps = D.table("bounds/cap_scan_lb.csv").c_cap_s.tolist()
    specs += [B.LPSpec(f"scan_{o}_{int(c)}", o, zero_tardy=True, c_cap=float(c)) for c in caps
              for o in ("energy", "sorties")]
    lps = {sp.name: cg.solve(sp) for sp in specs}
    parts = [lp.cols for lp in lps.values() if lp.status == "optimal"]
    for name in ("c0_makespan_ontime", "b0_energy_ontime_cap", "a0_sorties_ontime_cap"):
        lp = lps[name]
        el_idx = np.nonzero(cg.eligible(lp.spec))[0]
        rc = cg.reduced_costs(lp.spec, lp.y_eq, lp.y_ub, el_idx)
        for i in range(len(pool.types)):
            sel = np.nonzero(pool.tcode[el_idx] == i)[0]
            k = min(800, len(sel))
            parts.append(el_idx[sel[np.argpartition(rc[sel], k - 1)[:k]]])
    union = np.unique(np.concatenate(parts))
    r = B.price_and_branch(cg, union, B.LPSpec("pb_energy_cap100", "energy", zero_tardy=True, c_cap=6238.0),
                           time_limit=60.0)
    sch = r.get("_schedule") or []
    mix = {g: sum(1 for x in sch if x.tpl.type_id == g) for g in inst.types}
    return {"n_cols": int(len(union)), "makespan_s": float(r.get("makespan_s", np.nan)),
            "energy_kwh": float(r.get("energy_kwh", np.nan)), "sorties": int(r.get("sorties", 0)),
            "tardiness": float(r.get("tardiness", np.nan)), **{f"n_{g}": int(v) for g, v in mix.items()}}


def pb_energy_mix() -> dict:
    """价格与分支能耗方案（6526.1 s、62.92 kWh）的机型构成；重建结果须与 bounds/price_and_branch.csv 一致才采用。"""
    key = {"pb": _mtime("bounds/price_and_branch.csv"), "src": _src_stamp()}
    out = _cached("pb_energy_mix", key, _run_pb_energy)
    ref = D.table("bounds/price_and_branch.csv").set_index("variant").loc["pb_energy_cap100"]
    out = dict(out)
    out["matches_record"] = bool(abs(out["makespan_s"] - ref.makespan_s) < 1e-6
                                 and abs(out["energy_kwh"] - ref.energy_kwh) < 1e-9
                                 and out["sorties"] == int(ref.sorties) and out["n_cols"] == int(ref.n_cols))
    return out


def cpsat_stages() -> pd.DataFrame:
    """q2_cpsat_runs.csv 的分阶段状态展开为长表：round、pool、stage、status、objective、bound、wall_s。"""
    rows = []
    for r in D.table("q2_cpsat_runs.csv").itertuples():
        for st in json.loads(r.status):
            rows.append({"round": r.round, "pool": r.pool, **st})
    return pd.DataFrame(rows)
