"""F 组（方法验证）的新增计算：扩展实例集上六种方法的逐实例结果，缓存到 cache/q1_validation_*.pkl。

扩展实例集（每个"实例"= 一个服务区的组批子问题，各区相互独立）：
- base    ρ = 20%，混合机队 A/B/C，原始需求（15 个，即正式结果 results/q1/q1_xval_area.csv 的实例）；
- rho     ρ ∈ {10, 15, 25, 30}%，混合机队，原始需求（60 个）：可行模式集随余量变化；
- scale   ρ = 20%，混合机队，各区需求按箱复制 ×2、×3（30 个）：多架次、装箱组合更难；
- fleet   ρ = 20%，只用 A / B / C 单一机型，原始需求（45 个）：去掉选型，只考装箱。
每个实例运行三种精确方法（模式 ILP、标签 DP、紧凑 MILP，字典序 架次→能耗→时间）与启发式三个阶段
（FFD、FFD+换型、FFD+换型+局部搜索），记录三目标、耗时与规模特征。计算口径与 uavr 内核完全相同。
"""
from __future__ import annotations

import copy
import dataclasses
import pickle
import time

import pandas as pd

import config as C
from common import io

VERSION = "v1"
EXACT = ("ilp_pattern", "label_dp", "compact_milp")
HEUR = ("heur_ffd", "heur_swap", "heur_ls")
METHODS = EXACT + HEUR
FAMILIES = [("base", 0.20, 1, None), *[("rho", r, 1, None) for r in (0.10, 0.15, 0.25, 0.30)],
            ("scale", 0.20, 2, None), ("scale", 0.20, 3, None),
            *[("fleet", 0.20, 1, (t,)) for t in ("A", "B", "C")]]


def _scaled(scn, k: int):
    """各区货箱按箱复制 k 份（箱号加后缀），其余场景不变。"""
    if k == 1:
        return scn
    s2 = copy.copy(scn)
    s2.boxes_by_area = {a: [dataclasses.replace(b, box_id=f"{b.box_id}#{r}", seq=b.seq + 1000 * r)
                            for r in range(k) for b in scn.boxes_by_area[a]] for a in scn.area_ids}
    s2.boxes = {b.box_id: b for bl in s2.boxes_by_area.values() for b in bl}
    return s2


def _exact(inst, a, types) -> dict[str, tuple]:
    """三种精确方法逐个求解；某方法报错时记为失败（不影响其他方法），返回 {方法: (方案或 None, 耗时, 信息)}。"""
    from uavr.solvers.q1.compact_milp import solve_area_compact
    from uavr.solvers.q1.label_dp import solve_area_lex_dp
    from uavr.solvers.q1.model import OBJECTIVES
    from uavr.solvers.q1.pattern_ilp import solve_area_lex

    def compact():
        ap, info = solve_area_compact(inst, a, OBJECTIVES, types)
        retry = [s["objective"] for s in info["stages"] if s.get("presolve_off_retry")]
        return ap, (f"presolve_off_retry: {','.join(retry)}" if retry else "")

    fns = {"ilp_pattern": lambda: (solve_area_lex(inst, a, OBJECTIVES, types), ""),
           "label_dp": lambda: (solve_area_lex_dp(inst, a, OBJECTIVES, types), ""),
           "compact_milp": compact}
    out = {}
    for m, fn in fns.items():
        t = time.perf_counter()
        try:
            ap, msg = fn()
        except Exception as e:                  # noqa: BLE001  记录失败原因（如数值容差导致的不可行）
            ap, msg = None, f"{type(e).__name__}: {e}"
        out[m] = (ap, time.perf_counter() - t, msg)
    return out


def _run_family(family: str, rho: float, k: int, types) -> list[dict]:
    from uavr.solvers.q1.heuristic import solve_heuristic_area
    from uavr.solvers.q1.model import build_instance

    scn = _scaled(io.scenario(), k)
    inst = build_instance(scn, io.arcs(), rho=rho)
    rows = []
    for a in scn.area_ids:
        pats = inst.area_patterns(a, types)
        if not pats:
            continue
        base = {"family": family, "rho": rho, "scale": k, "fleet": "".join(types or inst.types), "area_id": a,
                "n_boxes": int(sum(inst.demand[a])), "demand_kg": float(sum(b.weight_kg for b in scn.boxes_by_area[a])),
                "n_patterns": len(pats)}
        for m, (ap, t, msg) in _exact(inst, a, types).items():
            rows.append({**base, "method": m, "ok": ap is not None, "message": msg,
                         "sorties": ap.sorties if ap else float("nan"), "energy_kwh": ap.energy if ap else float("nan"),
                         "time_s": ap.time if ap else float("nan"), "runtime_s": t})
        hp, ht = solve_heuristic_area(inst, a, types)
        for m in HEUR:
            rows.append({**base, "method": m, "ok": True, "message": "", "sorties": hp[m].sorties,
                         "energy_kwh": hp[m].energy, "time_s": hp[m].time, "runtime_s": ht[m]})
    return rows


def instances() -> pd.DataFrame:
    """扩展实例集上全部方法的逐实例结果（有缓存）。另加列：相对同实例精确最优的比较。"""
    cache = C.CACHE / f"q1_validation_instances_{VERSION}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    rows = []
    t0 = time.perf_counter()
    for fam in FAMILIES:
        rows += _run_family(*fam)
    df = pd.DataFrame(rows)
    df["instance"] = (df.family + "|" + df.rho.map(lambda r: f"{r:.2f}") + "|x" + df.scale.astype(str) + "|"
                      + df.fleet + "|" + df.area_id)
    # 参照解：三种精确方法中成功者的字典序最优（正常情况下三者完全相同）
    ok = df[df.method.isin(EXACT) & df.ok].sort_values(["instance", "sorties", "energy_kwh", "time_s"])
    ref = ok.drop_duplicates("instance").set_index("instance")
    df["opt_sorties"] = df.instance.map(ref.sorties)
    df["opt_energy"] = df.instance.map(ref.energy_kwh)
    df["opt_time"] = df.instance.map(ref.time_s)
    df["extra_sorties"] = df.sorties - df.opt_sorties
    df["energy_ratio"] = df.energy_kwh / df.opt_energy
    df["same_as_opt"] = (df.ok & (df.extra_sorties == 0) & ((df.energy_kwh - df.opt_energy).abs() < 1e-6)
                         & ((df.time_s - df.opt_time).abs() < 1e-6))
    df.attrs["compute_s"] = time.perf_counter() - t0
    C.CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(df))
    return df


def lp_bounds() -> pd.DataFrame:
    """四种机队（混合、只用 A/B/C）在 ρ = 20% 下逐区的架次数线性松弛下界、向上取整与整数最优（有缓存）。"""
    import math

    from uavr.solvers.q1.model import build_instance
    from uavr.solvers.q1.pattern_ilp import lp_bound_sorties, solve_area_lex

    cache = C.CACHE / f"q1_validation_lp_{VERSION}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    scn = io.scenario()
    inst = build_instance(scn, io.arcs(), rho=0.20)
    rows = []
    for types in (None, ("A",), ("B",), ("C",)):
        for a in scn.area_ids:
            lp = lp_bound_sorties(inst, a, types)
            ip = solve_area_lex(inst, a, types=types).sorties
            rows.append({"fleet": "".join(types or inst.types), "area_id": a, "lp_bound": lp,
                         "lp_ceil": math.ceil(lp - 1e-9), "ip_opt": ip})
    df = pd.DataFrame(rows)
    df["tight"] = df.lp_ceil == df.ip_opt
    C.CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(df))
    return df


if __name__ == "__main__":
    d = instances()
    print(d.groupby("method")[["ok", "same_as_opt"]].mean(), d.attrs.get("compute_s"))
    print(d[~d.ok][["instance", "method", "message"]].to_string())
