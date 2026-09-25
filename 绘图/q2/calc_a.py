"""问题二 Q2-01 ~ Q2-19 的派生计算：航线几何、时—距轨迹、多点架次拆分评估、关键链、机时分解、电池 SOC 时间线。

只读 q2.data、results/q2 与 uavr 内核，不改任何结果；拆分评估调用内核 evaluate_sortie，结果缓存到
cache/q2_split_v1.csv（缓存键含方案文件的修改时间，方案重算后自动失效）。时间单位一律为秒。
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import pandas as pd

import config as C
from common import io
from q2 import data as D

KM_LAT = 110.574                      # 1° 纬度 ≈ 110.574 km
KM_LON = 111.320                      # 赤道处 1° 经度 ≈ 111.320 km（乘 cos φ）
TOL = 1e-6                            # 判定"紧前约束恰好取等"的时间容差（s）


# ---------------------------------------------------------------------------
# 局部平面坐标（以 O01 为原点的等距圆柱投影，研究区内误差 < 0.1%）
# ---------------------------------------------------------------------------
@cache
def _origin() -> tuple[float, float, float]:
    o = D.nodes().loc["O01"]
    return float(o.lon), float(o.lat), math.cos(math.radians(float(o.lat)))


def to_km(lon, lat):
    lon0, lat0, c = _origin()
    return (np.asarray(lon, float) - lon0) * KM_LON * c, (np.asarray(lat, float) - lat0) * KM_LAT


def to_lonlat(x_km, y_km):
    lon0, lat0, c = _origin()
    return lon0 + np.asarray(x_km, float) / (KM_LON * c), lat0 + np.asarray(y_km, float) / KM_LAT


@cache
def area_dist_km() -> pd.Series:
    """各服务区到 O01 的水平距离（km，与时—距图轨迹同一投影）。"""
    nd = D.nodes()
    x, y = to_km(nd.lon, nd.lat)
    return pd.Series(np.hypot(x, y), index=nd.index).drop("O01")


def sortie_short(sid: str) -> str:
    """Q2-T004 → T004。"""
    return sid.split("-")[-1]


# ---------------------------------------------------------------------------
# 航段表（Q2-01）
# ---------------------------------------------------------------------------
@cache
def legs() -> pd.DataFrame:
    """逐航段：sortie_id、type_id、k（第几段）、frm、to、payload_kg（该段起飞时的载荷）、d_km、n_legs、multi、start_s。"""
    rows = []
    for s in D.solution().sorties:
        for k, lg in enumerate(s.legs):
            rows.append({"sortie_id": s.sortie_id, "type_id": s.type_id, "k": k, "frm": lg.frm, "to": lg.to,
                         "payload_kg": float(lg.payload_kg), "d_km": lg.d_m / 1000, "n_legs": len(s.legs),
                         "multi": len(s.stops) > 1, "start_s": float(s.start_s)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 时—距轨迹（Q2-02）
# ---------------------------------------------------------------------------
def marey_track(sortie, n: int = 48) -> tuple[np.ndarray, np.ndarray]:
    """架次离 O01 的水平距离随时刻的变化（起飞 → 返回）。巡航段按经纬度线性插值后求距离，
    爬升、下降、交接段水平位置不变。返回 (t, d_km)。"""
    ts, ds = [], []
    for p in sortie.phases:
        if p.kind in ("prep", "load"):
            continue
        if p.kind == "cruise":
            u = np.linspace(0.0, 1.0, n)
            x, y = to_km(p.lon0 + (p.lon1 - p.lon0) * u, p.lat0 + (p.lat1 - p.lat0) * u)
            ts += list(p.t0_s + (p.t1_s - p.t0_s) * u)
            ds += list(np.hypot(x, y))
        else:
            x, y = to_km([p.lon0, p.lon1], [p.lat0, p.lat1])
            ts += [p.t0_s, p.t1_s]
            ds += list(np.hypot(x, y))
    ts, ds = np.asarray(ts), np.asarray(ds)
    pos = np.flatnonzero(ds > 1e-6)                 # 去掉 O01 处的竖直爬升与下降（水平距离恒为 0）
    i0, i1 = max(pos[0] - 1, 0), min(pos[-1] + 1, len(ds) - 1)
    return ts[i0:i1 + 1], ds[i0:i1 + 1]


# ---------------------------------------------------------------------------
# 多点架次拆成单点（Q2-03）
# ---------------------------------------------------------------------------
def _sol_mtime() -> str:
    return str((C.RESULTS["q2"] / "q2_solution_main.json").stat().st_mtime_ns)


@cache
def split_eval() -> pd.DataFrame:
    """每个多点架次与"同机型、同货箱、每站单独一个单点架次"的对比（内核 evaluate_sortie 重算）。

    列：sortie_id、type_id、route、n_stops、d_km（合并航程）与 split_d_km；
    合并与拆分的 能耗 energy / 无人机占用 drone_s（往返时间）/ 电池占用 battery_s（往返 + 充满）/ 架次 sorties /
    末站交付耗时 last_done_s（自架次开始到最后一站交接结束）。
    """
    key = io.cache_key("q2_split", _sol_mtime())
    f = io.cache_path(f"q2_split_v1_{key}.csv")
    if f.exists():
        return pd.read_csv(f)
    from uavr.physics.sortie import evaluate_sortie

    scn, arcs = io.scenario(), io.arcs()
    rows = []
    for s in D.solution().sorties:
        if len(s.stops) < 2:
            continue
        parts = [evaluate_sortie(scn, arcs, s.type_id, [(st.area_id, st.box_ids)], start_s=0.0) for st in s.stops]
        rows.append({
            "sortie_id": s.sortie_id, "type_id": s.type_id, "route": "→".join(st.area_id for st in s.stops),
            "n_stops": len(s.stops), "start_s": float(s.start_s),
            "d_km": sum(lg.d_m for lg in s.legs) / 1000,
            "split_d_km": sum(lg.d_m for p in parts for lg in p.legs) / 1000,
            "energy": float(s.energy_kwh), "split_energy": float(sum(p.energy_kwh for p in parts)),
            "drone_s": float(s.duration_s), "split_drone_s": float(sum(p.duration_s for p in parts)),
            "battery_s": float(s.duration_s + s.charge_s),
            "split_battery_s": float(sum(p.duration_s + p.charge_s for p in parts)),
            "sorties": 1, "split_sorties": len(parts),
            "last_done_s": float(s.stops[-1].done_s - s.start_s),
            "split_last_done_s": float(parts[-1].stops[0].done_s - parts[-1].start_s),
            "soc_end": float(s.soc_end), "split_soc_end_min": float(min(p.soc_end for p in parts)),
            "split_feasible": all(p.is_feasible for p in parts),
        })
    out = pd.DataFrame(rows)
    out.to_csv(f, index=False)
    return out


# ---------------------------------------------------------------------------
# 资源前驱与关键链（Q2-11）
# ---------------------------------------------------------------------------
@cache
def precedence() -> tuple[pd.DataFrame, pd.DataFrame]:
    """由方案构造"无人机—电池"前驱图并求最早 / 最迟开始与总浮动时间。

    判定规则（机型、无人机、电池的分配与先后次序固定，只看开始时刻）：
    - 无人机前驱：同一无人机上的前一架次 i，约束 s_j ≥ s_i + D_i（D 为往返时间）；
    - 电池前驱：同一电池上的前一架次 i，约束 s_j ≥ s_i + D_i + R_i（R 为充满时间，"充满后再用"）；
    - 最早开始 ES 按前驱正推，最迟开始 LS 以完成时间为终点反推，总浮动 TF = LS − ES；
    - 一条约束"取等"（实际开始 − 前驱约束时刻 ≤ 1e-6 s）即为紧约束；TF = 0 的架次沿紧约束相连即关键链。

    返回 (nodes, edges)：nodes 以 sortie_id 为索引，含 ES、EF、LS、LF、TF、critical；
    edges 含 pred、succ、kind（drone / battery）、release_s（前驱放行时刻）、gap_s（实际开始 − 放行时刻）、critical。
    """
    s = D.sorties().set_index("sortie_id")
    edges = []
    for sid, r in s.iterrows():
        for col, kind, end in (("drone_id", "drone", "return_s"), ("battery_id", "battery", "ready_s")):
            prev = s[(s[col] == r[col]) & (s.start_s < r.start_s - TOL)]
            if len(prev):
                q = prev.start_s.idxmax()
                edges.append({"pred": q, "succ": sid, "kind": kind, "res": r[col], "release_s": float(prev.loc[q, end]),
                              "lag_s": float(prev.loc[q, end] - prev.loc[q, "start_s"]),
                              "gap_s": float(r.start_s - prev.loc[q, end])})
    e = pd.DataFrame(edges)
    order = s.sort_values("start_s").index
    es = {}
    for sid in order:
        cand = [es[p.pred] + p.lag_s for p in e[e.succ == sid].itertuples()]
        es[sid] = max([0.0] + cand)
    dur = s.duration_s
    mk = max(es[k] + dur[k] for k in order)
    ls = {}
    for sid in order[::-1]:
        cand = [ls[p.succ] - p.lag_s for p in e[e.pred == sid].itertuples()]
        ls[sid] = min([mk - dur[sid]] + cand)
    nodes = pd.DataFrame({"ES": pd.Series(es), "LS": pd.Series(ls)}).loc[s.index]
    nodes["EF"] = nodes.ES + dur
    nodes["LF"] = nodes.LS + dur
    nodes["TF"] = (nodes.LS - nodes.ES).clip(lower=0.0)
    nodes["start_s"] = s.start_s
    nodes["shift_s"] = s.start_s - nodes.ES                    # 实际开始晚于最早开始的量（本方案全为 0，即左对齐）
    nodes["critical"] = nodes.TF < 1e-3
    crit = set(nodes.index[nodes.critical])
    e["tight"] = e.gap_s.abs() < TOL
    e["critical"] = e.tight & e.pred.isin(crit) & e.succ.isin(crit)
    return nodes, e


def critical_chain() -> list[str]:
    """关键链上的架次（按开始时刻）。"""
    nodes, _ = precedence()
    return nodes[nodes.critical].sort_values("ES").index.tolist()


# ---------------------------------------------------------------------------
# 机时分解（Q2-12）
# ---------------------------------------------------------------------------
def _battery_free(type_id: str, t: np.ndarray) -> np.ndarray:
    """t 时刻该型满电且空闲的电池数（占用区间 [开始, 充满)）。"""
    s = D.sorties()
    x = s[s.type_id == type_id]
    busy = ((x.start_s.values[None, :] <= t[:, None]) & (t[:, None] < x.ready_s.values[None, :])).sum(1)
    return int(D.types().loc[type_id, "n_batteries"]) - busy


@cache
def drone_breakdown() -> pd.DataFrame:
    """每架无人机在 [0, 完成时间] 内的时间构成（s）：准备 prep、装载 load、交接 hand、飞行 fly（爬升 + 巡航 + 下降）、
    等电池 wait（两架次之间、该型没有满电空闲电池的时段）、空闲 idle（其余，含最后返回之后到完成时间）。
    等电池按电池事件（开始、充满）精确分段计算：相邻事件之间满电空闲电池数不变。"""
    s = D.sorties()
    f = D.phases_frame()
    mk = float(s.return_s.max())
    rows = []
    for d, g in s.groupby("drone_id"):
        t_id = g.type_id.iloc[0]
        ph = f[f.drone_id == d]
        rec = {"drone_id": d, "type_id": t_id, "sorties": len(g), "makespan_s": mk,
               "last_return_s": float(g.return_s.max())}
        for grp in D.PHASE_ORDER:
            x = ph[ph.group == grp]
            rec[grp] = float((x.t1_s - x.t0_s).sum())
        x = s[s.type_id == t_id]
        events = np.unique(np.r_[x.start_s.values, x.ready_s.values])
        wait, prev = 0.0, 0.0
        for r in g.sort_values("start_s").itertuples():
            a, b = prev, r.start_s
            if b - a > TOL:
                cuts = np.unique(np.r_[a, events[(events > a) & (events < b)], b])
                mids = (cuts[:-1] + cuts[1:]) / 2
                free = _battery_free(t_id, mids)
                wait += float(np.diff(cuts)[free <= 0].sum())
            prev = r.return_s
        busy = sum(rec[k] for k in D.PHASE_ORDER)
        rec["wait"] = wait
        rec["idle"] = max(0.0, mk - busy - wait)
        rec["busy"] = busy
        rec["utilization"] = busy / mk
        rows.append(rec)
    return pd.DataFrame(rows).set_index("drone_id")


# ---------------------------------------------------------------------------
# 电池 SOC 时间线（Q2-08、Q2-09）
# ---------------------------------------------------------------------------
def charge_soc(t, t_ret: float, soc_end: float, t_full: float) -> np.ndarray:
    """两阶段充电（口径 §4.1，与 uavr.physics.charging.charge_time_s 一致）：SOC < 90% 时按
    0.9 / (0.65 T_full) 的速率线性上升，90% → 100% 用 0.35 T_full。"""
    t = np.asarray(t, float) - t_ret
    r1, r2 = 0.9 / (0.65 * t_full), 0.1 / (0.35 * t_full)
    if soc_end < 0.9:
        t90 = (0.9 - soc_end) / r1
        soc = np.where(t < t90, soc_end + r1 * t, 0.9 + r2 * (t - t90))
    else:
        soc = soc_end + r2 * t
    return np.clip(soc, 0.0, 1.0)


def flight_soc(sortie) -> tuple[np.ndarray, np.ndarray]:
    """架次内的 SOC 折线（阶段端点）：(t, soc)。"""
    t = [sortie.phases[0].t0_s] + [p.t1_s for p in sortie.phases]
    soc = [sortie.phases[0].soc0] + [p.soc1 for p in sortie.phases]
    return np.asarray(t), np.asarray(soc)


@cache
def battery_uses() -> pd.DataFrame:
    """逐次使用：battery_id、type_id、sortie_id、drone_id、start_s、return_s、ready_s、soc_end、charge_s、idle_before_s。"""
    s = D.sorties().sort_values(["battery_id", "start_s"])
    s = s[["battery_id", "type_id", "sortie_id", "drone_id", "start_s", "return_s", "ready_s", "soc_end", "charge_s"]]
    s = s.copy()
    s["idle_before_s"] = s.start_s - s.groupby("battery_id").ready_s.shift(1)
    return s.reset_index(drop=True)


def soc_series(battery_id: str, t: np.ndarray) -> np.ndarray:
    """某块电池在时刻 t 的 SOC（飞行段取阶段折线插值，充电段按两阶段模型，其余为满电）。"""
    sol = {x.sortie_id: x for x in D.solution().sorties}
    ty = D.types()
    out = np.ones_like(np.asarray(t, float))
    for r in battery_uses()[lambda x: x.battery_id == battery_id].itertuples():
        m = (t >= r.start_s) & (t <= r.return_s)
        ft, fs = flight_soc(sol[r.sortie_id])
        out[m] = np.interp(t[m], ft, fs)
        m = (t > r.return_s) & (t < r.ready_s)
        out[m] = charge_soc(t[m], r.return_s, r.soc_end, float(ty.loc[r.type_id, "t_full_s"]))
    return out


# ---------------------------------------------------------------------------
# 逐站交付（Q2-01、Q2-02、Q2-06）
# ---------------------------------------------------------------------------
@cache
def stops() -> pd.DataFrame:
    """逐站：sortie_id、type_id、drone_id、k（第几站）、area_id、n_boxes、weight_kg、arrive_s、done_s。"""
    rows = []
    for s in D.solution().sorties:
        for k, st in enumerate(s.stops):
            rows.append({"sortie_id": s.sortie_id, "type_id": s.type_id, "drone_id": s.drone_id, "k": k,
                         "n_stops": len(s.stops), "area_id": st.area_id, "n_boxes": st.n_boxes,
                         "weight_kg": float(st.weight_kg), "arrive_s": float(st.arrive_s), "done_s": float(st.done_s)})
    return pd.DataFrame(rows)


def merged_phases(sortie) -> list[tuple[str, float, float]]:
    """把相邻同组阶段（爬升—巡航—下降归为飞行）合并：[(group, t0, t1), ...]。"""
    out = []
    for p in sortie.phases:
        g = D.PHASE_GROUP[p.kind]
        if out and out[-1][0] == g and abs(out[-1][2] - p.t0_s) < TOL:
            out[-1] = (g, out[-1][1], p.t1_s)
        else:
            out.append((g, p.t0_s, p.t1_s))
    return out


# ---------------------------------------------------------------------------
# 航线地形剖面（Q2-05）
# ---------------------------------------------------------------------------
@cache
def leg_profile(i: str, j: str) -> dict:
    """航段 i→j 经过像元的进出距离（km）与 DEM（m）。"""
    from uavr.physics.arcs import arc_profile, get_arc_paths

    scn = io.scenario()
    arc = io.arcs()[(i, j)]
    prof = arc_profile(scn, arc, get_arc_paths(scn)[(i, j)])
    prof = prof[prof.s_out_m > prof.s_in_m]
    return {"s_in": prof.s_in_m.values / 1000, "s_out": prof.s_out_m.values / 1000, "z": prof.dem_m.values,
            "d_km": arc.d_m / 1000, "H": arc.cruise_alt_m}


def terrain_vs_time(sortie) -> tuple[np.ndarray, np.ndarray]:
    """把沿线地形映射到架次时间轴（s）：巡航段按匀速换算水平位置；其余阶段取所在节点的地面海拔。"""
    nd = D.nodes()
    ts, zs = [], []
    for p in sortie.phases:
        if p.kind == "cruise":
            prof = leg_profile(p.node_from, p.node_to)
            edges = np.r_[prof["s_in"], prof["s_out"][-1]]
            t = p.t0_s + edges / prof["d_km"] * (p.t1_s - p.t0_s)
            z = np.r_[prof["z"], prof["z"][-1]]
            ts += list(np.repeat(t, 2)[1:])
            zs += list(np.repeat(z, 2)[:-1])
        else:
            node = p.node_to if p.kind in ("descent", "handover") else p.node_from
            ground = float(nd.loc[node, "elev_m"])
            ts += [p.t0_s, p.t1_s]
            zs += [ground, ground]
    return np.asarray(ts), np.asarray(zs)
