"""问题三绘图 b 组（Q3-17 ~ Q3-36）专用的派生数据：只读 results/q2、results/q3 与 uavr 内核。

- 覆盖组（盲区窗）：同一运输架次内由同一中继架次连续保障的时段，与模型的"覆盖组整段保障"一一对应；
- 位置插值：阶段内位置按线性插值（与求解、校验同一口径）；水平距离用 pyproj 测地线（同独立校验器）；
- Q3-T020 对三站与直连的逐时刻链路余量（Q3-27）：视距与距离用独立校验器的实现，缓存到 cache/。
时间单位一律为秒，距离为米（出图时再换算）。
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import pandas as pd

from common import io
from q3 import data as D

KINDS = ("climb", "cruise", "descent", "handover")
T020_CACHE = "q3b_t020_margins_v1.csv.gz"


# ---------------------------------------------------------------------------
# 通信保障记录的派生
# ---------------------------------------------------------------------------
def comm_of(plan: str = "main") -> pd.DataFrame:
    """任一方案的通信保障记录（同 D.comm() 的列）。main 直接用 D.comm()。"""
    if plan == "main":
        return D.comm()
    sol = D.solution(plan)
    st = {r.relay_sortie_id: r.station_id for r in sol.relays}
    c = sol.comm_frame()
    c["mode_key"] = [("direct" if m == "直连" else st[r]) for m, r in zip(c["mode"], c.relay_sortie_id, strict=True)]
    inv = {v: k for k, v in D.PHASE_KIND_CN.items()}
    c["kind"] = c.phase.str.split(" ").str[-1].map(inv)
    c["dur_s"] = c.t1_s - c.t0_s
    return c


@cache
def relay_runs(plan: str = "main") -> pd.DataFrame:
    """覆盖组：每个运输架次内由同一中继架次连续保障的时段 [t0, t1]，并附左右松弛
    （盲区开始 − 建链完成、值守结束 − 盲区结束）。"""
    c = comm_of(plan).sort_values(["sortie_id", "t0_s"])
    sol = D.solution(plan)
    rel = {r.relay_sortie_id: r for r in sol.relays}
    out, cur = [], None
    for sid, g in c.groupby("sortie_id", sort=True):
        cur = None
        for x in g.itertuples():
            if x.mode_key == "direct":
                if cur:
                    out.append(cur)
                cur = None
                continue
            if cur and cur["relay_sortie_id"] == x.relay_sortie_id and abs(cur["t1_s"] - x.t0_s) < 1e-6:
                cur["t1_s"] = x.t1_s
                cur["n_seg"] += 1
            else:
                if cur:
                    out.append(cur)
                cur = {"sortie_id": sid, "relay_sortie_id": x.relay_sortie_id, "station": x.mode_key,
                       "t0_s": x.t0_s, "t1_s": x.t1_s, "n_seg": 1}
        if cur:
            out.append(cur)
    df = pd.DataFrame(out)
    df["slack_left_s"] = [x.t0_s - rel[x.relay_sortie_id].link_ready_s for x in df.itertuples()]
    df["slack_right_s"] = [rel[x.relay_sortie_id].service_end_s - x.t1_s for x in df.itertuples()]
    return df


def switches(plan: str = "main") -> pd.DataFrame:
    """途中切换：同一架次相邻两个覆盖组首尾相接且中继不同。返回 sortie_id、t_s、from、to。"""
    runs = relay_runs(plan)
    rows = []
    for sid, g in runs.sort_values("t0_s").groupby("sortie_id"):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            if abs(g.t0_s[i] - g.t1_s[i - 1]) < 1e-6 and g.relay_sortie_id[i] != g.relay_sortie_id[i - 1]:
                rows.append({"sortie_id": sid, "t_s": g.t0_s[i], "from": g.station[i - 1], "to": g.station[i]})
    return pd.DataFrame(rows, columns=["sortie_id", "t_s", "from", "to"])


def concurrency(plan: str = "main") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """各中继架次（按站）同时保障的运输架次数：阶梯函数的 (时刻, 取值)，取值在该时刻起保持。"""
    runs = relay_runs(plan)
    out = {}
    for st, g in runs.groupby("station"):
        ev = sorted([(t, 1) for t in g.t0_s] + [(t, -1) for t in g.t1_s], key=lambda e: (e[0], e[1]))
        t, v, n = [0.0], [0], 0
        for tt, d in ev:
            n += d
            if abs(tt - t[-1]) < 1e-9:
                v[-1] = n
            else:
                t.append(tt)
                v.append(n)
        out[st] = (np.asarray(t), np.asarray(v))
    return out


def airborne(plan: str = "main") -> tuple[np.ndarray, np.ndarray]:
    """在飞的运输架次数（起飞 → 返回）阶梯函数。"""
    sol = D.solution(plan)
    ev = sorted([(s.takeoff_s, 1) for s in sol.sorties] + [(s.return_s, -1) for s in sol.sorties],
                key=lambda e: (e[0], e[1]))
    t, v, n = [0.0], [0], 0
    for tt, d in ev:
        n += d
        if abs(tt - t[-1]) < 1e-9:
            v[-1] = n
        else:
            t.append(tt)
            v.append(n)
    return np.asarray(t), np.asarray(v)


def segment_area(phase: str) -> str:
    """保障记录所属服务区："A→B 阶段"记到 B（B 为 O01 时记到 A）；"S 投送"记到 S。"""
    head = phase.split(" ")[0]
    if "→" not in head:
        return head
    a, b = head.split("→")
    return a if b == "O01" else b


# ---------------------------------------------------------------------------
# 位置与距离
# ---------------------------------------------------------------------------
@cache
def _geod():
    from pyproj import Geod
    return Geod(ellps="WGS84")


@cache
def o01() -> tuple[float, float, float]:
    """O01（= G01 地面站位置）经纬度与地面高程。"""
    scn = io.scenario()
    return scn.depot.lon, scn.depot.lat, scn.depot.elev_m


def hdist_m(lon, lat, lon0: float | None = None, lat0: float | None = None) -> np.ndarray:
    """到 (lon0, lat0)（默认 O01）的水平测地线距离（m）。"""
    if lon0 is None:
        lon0, lat0, _ = o01()
    lon, lat = np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float))
    return np.asarray(_geod().inv(np.full_like(lon, lon0), np.full_like(lat, lat0), lon, lat)[2])


def position(ph, t) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """阶段内线性插值的位置（lon, lat, alt），t 可为数组。"""
    t = np.asarray(t, float)
    u = np.zeros_like(t) if ph.t1_s <= ph.t0_s else np.clip((t - ph.t0_s) / (ph.t1_s - ph.t0_s), 0, 1)
    return (ph.lon0 + u * (ph.lon1 - ph.lon0), ph.lat0 + u * (ph.lat1 - ph.lat0), ph.alt0_m + u * (ph.alt1_m - ph.alt0_m))


def track(sortie, t0: float, t1: float, step_s: float = 2.0) -> pd.DataFrame:
    """架次在 [t0, t1] 内的轨迹采样（含阶段端点）：t、lon、lat、alt、d_m（到 O01 水平距离）。"""
    rows = []
    for ph in sortie.phases:
        a, b = max(ph.t0_s, t0), min(ph.t1_s, t1)
        if b < a - 1e-9:
            continue
        ts = np.unique(np.r_[a, np.arange(math.ceil(a / step_s) * step_s, b, step_s), b])
        lo, la, al = position(ph, ts)
        rows.append(pd.DataFrame({"t": ts, "lon": lo, "lat": la, "alt": al}))
    df = pd.concat(rows, ignore_index=True).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    df["d_m"] = hdist_m(df.lon.values, df.lat.values)
    return df


@cache
def station_dist_m() -> dict[str, float]:
    """三站悬停点到 O01（G01）的水平距离（m）。"""
    st = D.stations()
    return {s: float(hdist_m(st.loc[s, "lon"], st.loc[s, "lat"])[0]) for s in st.index}


@cache
def link_limits_m() -> dict[str, tuple[float, float]]:
    """三类链路 (视距最远, 遮挡最远) 距离（m），由独立校验器按附录 3 重算。"""
    from uavr.checker.q3_comm import link_limits
    return link_limits(io.scenario())


# ---------------------------------------------------------------------------
# 沿航迹的地形（Q3-23）
# ---------------------------------------------------------------------------
@cache
def _arc_profile(i: str, j: str):
    from uavr.physics.arcs import arc_profile, get_arc_paths, get_arcs
    scn = io.scenario()
    arcs, paths = get_arcs(scn), get_arc_paths(scn)
    if (i, j) in arcs:
        arc, path, rev = arcs[(i, j)], paths[(i, j)], False
    else:
        arc, path, rev = arcs[(j, i)], paths[(j, i)], True
    prof = arc_profile(scn, arc, path)
    prof = prof[prof.s_out_m > prof.s_in_m]
    return prof.s_in_m.values, prof.s_out_m.values, prof.dem_m.values, arc.d_m, rev


@cache
def node_elev() -> dict[str, float]:
    """节点地面高程（nodes.csv 的 elev_m，m）。"""
    nd = io.processed("nodes.csv").set_index("node_id")
    return nd.elev_m.astype(float).to_dict()


def terrain_vs_time(sortie) -> tuple[np.ndarray, np.ndarray]:
    """沿航迹的地形映射到时刻：巡航段按匀速把像元进出距离换算为时刻，其余阶段取所在节点的地面高程。"""
    ev = node_elev()
    ts, zs = [], []
    for ph in sortie.phases:
        if ph.kind in ("prep", "load"):
            continue
        if ph.kind == "cruise":
            s_in, s_out, z, d, rev = _arc_profile(ph.node_from, ph.node_to)
            edges = np.r_[s_in, s_out[-1]] / d
            frac = 1 - edges if rev else edges
            t = ph.t0_s + frac * (ph.t1_s - ph.t0_s)
            zz = np.r_[z, z[-1]]
            order = np.argsort(t)
            t, zz = t[order], zz[order] if not rev else np.r_[z[0], z][order]
            ts += list(np.repeat(t, 2)[1:])
            zs += list(np.repeat(zz, 2)[:-1])
        else:
            node = ph.node_to if ph.kind == "descent" else ph.node_from
            ts += [ph.t0_s, ph.t1_s]
            zs += [ev[node], ev[node]]
    return np.asarray(ts), np.asarray(zs)


# ---------------------------------------------------------------------------
# Q3-T020 对各站、直连的逐时刻链路余量（Q3-27）
# ---------------------------------------------------------------------------
def sortie_margins(sortie_id: str = "Q3-T020", step_s: float = 0.5) -> pd.DataFrame:
    """指定架次四个通信阶段内每 step_s 秒：直连余量，以及三站各自能提供的两跳余量（接入与回传取小）。

    与 calc_margins 同一链路模型（自由空间损耗，遮挡另加 10 dB；允许损耗两方向取小），视距用独立校验器实现；
    三站按悬停点计算，不考虑值守时段（值守时段另在图上标出）。缓存到 cache/。"""
    f = io.cache_path(T020_CACHE.replace("t020", sortie_id.split("-")[-1].lower()))
    if f.exists():
        return pd.read_csv(f)
    from q3 import calc_margins as M
    from uavr.checker.q3_comm import _d3, los_clear

    scn = io.scenario()
    allow = M.allowed_db()
    G = (scn.depot.lon, scn.depot.lat, scn.depot.elev_m + scn.comm.gateway_agl_m)
    st = D.stations()
    S = {s: (st.loc[s, "lon"], st.loc[s, "lat"], st.loc[s, "hover_alt_m"]) for s in st.index}
    bh = {}
    for s, R in S.items():
        d = _d3(R, G)
        bh[s] = allow["backhaul"] - M._loss_db(scn, d, not los_clear(scn.dem, R, G))
    sol = D.solution("main")
    so = next(x for x in sol.sorties if x.sortie_id == sortie_id)
    rows = []
    for ph in so.phases:
        if ph.kind not in KINDS or ph.t1_s - ph.t0_s <= 1e-9:
            continue
        for t in np.arange(ph.t0_s, ph.t1_s, step_s).tolist() + [ph.t1_s]:
            lo, la, al = (float(v) for v in position(ph, t))
            p = (lo, la, al)
            d = _d3(G, p)
            row = {"t_s": round(t, 3), "kind": ph.kind, "alt_m": al,
                   "m_direct_db": allow["direct"] - M._loss_db(scn, d, not los_clear(scn.dem, G, p))}
            for s, R in S.items():
                da = _d3(R, p)
                ma = allow["access"] - M._loss_db(scn, da, not los_clear(scn.dem, R, p))
                row[f"m_access_{s}_db"] = ma
                row[f"m_{s}_db"] = min(ma, bh[s])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


# ---------------------------------------------------------------------------
# 问题二、三对照
# ---------------------------------------------------------------------------
def q2_summary() -> dict:
    return io.result_json("q2", "q2_summary.json")["main"]


def q3_summary() -> dict:
    return io.result_json("q3", "q3_summary.json")["main"]


def pareto(df: pd.DataFrame, x: str = "makespan_s", y: str = "energy_kwh") -> pd.DataFrame:
    """二维非支配点（都越小越好），按 x 升序。"""
    d = df.sort_values([x, y]).reset_index(drop=True)
    keep, best = [], np.inf
    for i, r in d.iterrows():
        if r[y] < best - 1e-9:
            keep.append(i)
            best = r[y]
    return d.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 场景参数
# ---------------------------------------------------------------------------
def module_ids() -> list[str]:
    """能源组件编号（energy_modules.csv）。"""
    return [m.module_id for m in io.scenario().modules]


def turnaround_s() -> float:
    """中继机周转时间（s）。"""
    return float(io.scenario().relay_type.turnaround_s)


def relay_energy_cap_kwh() -> tuple[float, float]:
    """(中继单架次可用能量上限 = (1 − 返航余量) × 电量, 电量)，kWh。"""
    rt = io.scenario().relay_type
    return float((1 - rt.return_soc_min) * rt.energy_kwh), float(rt.energy_kwh)
