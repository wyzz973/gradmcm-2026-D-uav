"""问题三 A 组（Q3-01 ~ Q3-16）的新增计算，结果缓存到 cache/q3_a_*_v1.*（删除后自动重建）。

口径与求解用的通信预处理完全相同（docs/design/Q3_通信预处理.md）：
- 视距：DEM（含植被的 DSM）平顶柱模型；最低可见海拔 MVA 用 uavr.comm.los.mva_batch（向量化网格线交点法，
  在平顶柱语义下是精确值）。目标海拔 ≥ MVA 即与观测点通视。
- 链路：自由空间损耗 FSPL(D) = 32.45 + 20 lg f + 20 lg D(km)，遮挡时另加 10 dB；损耗 ≤ 门限即可用
  （直连 122 dB、接入 116 dB、回传 126 dB），等价于"视距时 D ≤ D_los、遮挡时 D ≤ D_obs"。
- 栅格场：研究区 DEM 全分辨率像元中心（730 × 855，约 30 m），逐像元精确计算，不做降采样。
  飞行高度取问题一的"所需巡航海拔场" H(p)（q1/calc_scene.cruise_field：O01→p 直线所经像元的最高 DEM + 50 m），
  即 p 作为目的地时直达航线的巡航海拔；与 15 条真实航线的巡航海拔相差 ≤ 0.08 m。
- 选址：盲区采样点、候选站网格与覆盖判定调用 uavr.comm.stations 的同名函数（blind_sample_points、grid_cells、
  coverage_matrix、access_status），与 scripts/q3_comm_prepare.py 的做法一致，只是结果另存一份供绘图。
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import pandas as pd
from pyproj import Geod

import config as C
from common import geo, io
from q3 import data as D

VERSION = "v1"
_GEOD = Geod(ellps="WGS84")
SIDS = ["W", "E", "N"]


def _cache(name: str, ext: str):
    """cache/q3_a_<name>_v1<ext>（名字里不要带小数点，版本号在扩展名之前）。"""
    return io.cache_path(f"q3_a_{name}_{VERSION}{ext}")


# ---------------------------------------------------------------------------
# 基础：场景、链路门限、观测点
# ---------------------------------------------------------------------------
@cache
def specs() -> dict:
    """三类链路：门限 L（dB）、视距与遮挡时的最远三维距离（m）。"""
    from uavr.comm.link import link_specs
    return {k: {"L": v.l_max_db, "d_los": v.d_los_m, "d_obs": v.d_obs_m} for k, v in link_specs(io.scenario()).items()}


def fspl0() -> float:
    """1 km 处的自由空间损耗 32.45 + 20 lg f（dB）。"""
    return 32.45 + 20 * math.log10(io.scenario().comm.freq_mhz)


def loss_db(d_m, blocked):
    """路径损耗（dB）：自由空间损耗 + 遮挡 10 dB。"""
    scn = io.scenario()
    return fspl0() + 20 * np.log10(np.maximum(np.asarray(d_m, float), 1.0) / 1000) + scn.comm.l_obs_db * np.asarray(
        blocked, float)


@cache
def gateway() -> tuple[float, float, float]:
    """G01：与 O01 同址，天线海拔 = O01 地面高程 + 天线离地高度。"""
    scn = io.scenario()
    return scn.depot.lon, scn.depot.lat, scn.depot.elev_m + scn.comm.gateway_agl_m


@cache
def observers() -> dict[str, tuple[float, float, float]]:
    st = D.stations()
    out = {"G01": gateway()}
    for s in SIDS:
        out[s] = (float(st.loc[s, "lon"]), float(st.loc[s, "lat"]), float(st.loc[s, "hover_alt_m"]))
    return out


@cache
def need_relay() -> list[str]:
    return list(D.comm_json("station_selection.json")["areas_need_relay"])


# ---------------------------------------------------------------------------
# 栅格场（研究区全分辨率）
# ---------------------------------------------------------------------------
@cache
def grid() -> dict:
    """研究区像元中心的经纬度、地面高程、所需巡航海拔 H(p)、到 G01 的水平距离与乡界内掩码。"""
    from matplotlib.path import Path as MPath

    from q1 import calc_scene as Q1S
    cf = Q1S.cruise_field()
    lon, lat = cf["lon"], cf["lat"]
    g = gateway()
    dh = _GEOD.inv(np.full(lon.size, g[0]), np.full(lon.size, g[1]), lon.ravel(), lat.ravel())[2].reshape(lon.shape)
    inside = MPath(geo.boundary_xy()).contains_points(np.c_[lon.ravel(), lat.ravel()]).reshape(lon.shape)
    return {"lon": lon, "lat": lat, "z": cf["z"].astype(float), "H": cf["H"].astype(float),
            "extent": tuple(float(v) for v in cf["extent"]), "dh_g01": dh, "inside": inside}


def mva_field(key: str) -> np.ndarray:
    """观测点 key（G01 / W / E / N）到研究区每个像元中心的最低可见海拔（m）。"""
    f = _cache(f"mva_{key}", ".npz")
    if f.exists():
        return np.load(f)["mva"]
    from uavr.comm.los import mva_batch
    gd = grid()
    m = mva_batch(io.scenario().dem, observers()[key], gd["lon"], gd["lat"], chunk=2048).astype(np.float32)
    np.savez_compressed(f, mva=m)
    return m


@cache
def direct_field() -> dict:
    """G01 直连：所需离地高度（视距）与按 H(p) 飞行时的直连余量。"""
    gd = grid()
    g = gateway()
    mva = mva_field("G01").astype(float)
    need_agl = np.clip(mva - gd["z"], 0.0, None)
    d3 = np.hypot(gd["dh_g01"], gd["H"] - g[2])
    blocked = gd["H"] < mva
    margin = specs()["direct"]["L"] - loss_db(d3, blocked)
    return {"mva": mva, "need_agl": need_agl, "d3": d3, "blocked": blocked, "margin": margin}


@cache
def access_field(sid: str) -> dict:
    """站 sid 的接入覆盖（运输机按 H(p) 飞行）：是否视距、三维距离、接入余量、是否可用。"""
    gd = grid()
    o = observers()[sid]
    mva = mva_field(sid).astype(float)
    dh = _GEOD.inv(np.full(gd["lon"].size, o[0]), np.full(gd["lon"].size, o[1]), gd["lon"].ravel(),
                   gd["lat"].ravel())[2].reshape(gd["lon"].shape)
    d3 = np.hypot(dh, gd["H"] - o[2])
    vis = gd["H"] >= mva
    margin = specs()["access"]["L"] - loss_db(d3, ~vis)
    return {"vis": vis, "d3": d3, "margin": margin, "ok": margin >= 0}


def field_at(arr: np.ndarray, lon: float, lat: float) -> float:
    """栅格场在某经纬度处的双线性插值（像元中心网格）。"""
    from scipy.interpolate import RegularGridInterpolator
    gd = grid()
    lats = gd["lat"][:, 0][::-1]
    lons = gd["lon"][0]
    f = RegularGridInterpolator((lats, lons), arr[::-1], bounds_error=False, fill_value=np.nan)
    return float(f([[lat, lon]])[0])


# ---------------------------------------------------------------------------
# 与真实航线的精确结果核对
# ---------------------------------------------------------------------------
@cache
def field_check() -> dict:
    """栅格场与精确结果核对：服务区处 MVA（插值 vs direct_nodes.csv），以及沿 12 条直达航线按场判出的
    盲区起点（航线海拔取真实巡航海拔、MVA 取场插值）与 direct_arcs.csv 精确起点之差。"""
    from scipy.interpolate import RegularGridInterpolator
    gd = grid()
    g = gateway()
    mva = mva_field("G01").astype(float)
    lats, lons = gd["lat"][:, 0][::-1], gd["lon"][0]
    interp = RegularGridInterpolator((lats, lons), mva[::-1], bounds_error=False, fill_value=np.nan)
    nodes = D.comm_table("direct_nodes.csv").set_index("node")
    arcs = D.comm_table("direct_arcs.csv")
    cru = arcs[(arcs.i == "O01") & (arcs.phase == "cruise")].set_index("j")
    nd = geo.nodes_table()
    o = nd.loc["O01"]
    mva_diff, start_diff = {}, {}
    dl = specs()["direct"]
    for a in nodes.index[1:]:
        mva_diff[a] = round(float(interp([[nd.loc[a, "lat"], nd.loc[a, "lon"]]])[0] - nodes.loc[a, "mva_g01_m"]), 2)
        r = cru.loc[a]
        if r.n_blind == 0:
            continue
        s = np.arange(0.0, r.d_m, 1.0)
        u = s / r.d_m
        lo = o.lon + u * (nd.loc[a, "lon"] - o.lon)
        la = o.lat + u * (nd.loc[a, "lat"] - o.lat)
        H = float(r.cruise_alt_m)
        m = interp(np.c_[la, lo])
        d3 = np.hypot(s, H - g[2])
        ok = np.where(H >= m, d3 <= dl["d_los"], d3 <= dl["d_obs"])
        bad = np.nonzero(~ok & (s > 100))[0]
        if len(bad):
            start_diff[a] = round(float(s[bad[0]] - r.first_blind), 1)
    return {"mva_node_interp_minus_exact_m": mva_diff, "blind_start_field_minus_exact_m": start_diff}


# ---------------------------------------------------------------------------
# G01 地平线
# ---------------------------------------------------------------------------
def horizon(step_deg: float = 0.1, R: float | None = None) -> dict:
    """G01 各方位的地形地平线仰角（° ，平顶柱模型下精确）。

    做法：沿方位 φ 在水平距离 R（默认直连视距极限 12.51 km）处放一个目标，MVA 用 mva_batch 精确求出；
    由 MVA 公式，(MVA − z_G) / R = max_c (h_c − z_G) / r_in,c，恰为 R 以内地形的地平线仰角的正切。
    另用 1.5 m 步长的射线采样给出决定地平线的遮挡像元距离（只用于说明）。
    """
    R = R or specs()["direct"]["d_los"]
    f = _cache(f"horizon_step{step_deg * 10:.0f}_R{R:.0f}", ".npz")
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files}
    from uavr.comm.los import mva_batch
    scn = io.scenario()
    dem = scn.dem
    g = gateway()
    az = np.arange(0.0, 360.0, step_deg)
    lon_t, lat_t, _ = _GEOD.fwd(np.full(az.size, g[0]), np.full(az.size, g[1]), az, np.full(az.size, R))
    mva = mva_batch(dem, g, lon_t, lat_t)
    ang = np.degrees(np.arctan2(mva - g[2], R))
    # 遮挡像元距离（射线采样，1.5 m 步长）
    co, ro = (g[0] - dem.x0) / dem.px, (dem.y0 - g[1]) / dem.px
    kx = dem.px * 111320 * math.cos(math.radians(g[1]))
    ky = dem.px * 110574
    s = np.arange(1.5, R, 1.5)
    dist = np.zeros(az.size)
    th = np.radians(az)
    for k0 in range(0, az.size, 200):
        a = th[k0:k0 + 200, None]
        cc = np.floor(co + s[None, :] * np.sin(a) / kx).astype(int)
        rr = np.floor(ro - s[None, :] * np.cos(a) / ky).astype(int)
        ok = (cc >= 0) & (cc < dem.shape[1]) & (rr >= 0) & (rr < dem.shape[0]) & ~(
            (cc == int(co)) & (rr == int(ro)))
        h = np.where(ok, dem.z[np.clip(rr, 0, dem.shape[0] - 1), np.clip(cc, 0, dem.shape[1] - 1)], -1e9)
        i = np.argmax(np.arctan2(h - g[2], s[None, :]), axis=1)
        dist[k0:k0 + 200] = s[i]
    out = {"az": az, "angle": ang, "dist": dist, "R": np.array(R)}
    np.savez_compressed(f, **out)
    return out


@cache
def area_angles() -> pd.DataFrame:
    """各服务区相对 G01 的方位、距离、所需仰角（该距离以内的地平线）与运输机实际仰角（巡航、投送高度）。"""
    g = gateway()
    nodes = D.comm_table("direct_nodes.csv").set_index("node")
    arcs = D.comm_table("direct_arcs.csv")
    cru = arcs[(arcs.i == "O01") & (arcs.phase == "cruise")].set_index("j")
    nd = geo.nodes_table()
    rows = []
    for a in nodes.index[1:]:
        az, _, _ = _GEOD.inv(g[0], g[1], nd.loc[a, "lon"], nd.loc[a, "lat"])
        d = float(nodes.loc[a, "dh_g01_m"])
        H = float(cru.loc[a, "cruise_alt_m"])
        zop = float(nodes.loc[a, "op_alt_m"])
        mva = float(nodes.loc[a, "mva_g01_m"])
        rows.append({"area": a, "az": az % 360, "d_m": d, "mva_m": mva, "H_m": H, "op_m": zop,
                     "need_deg": math.degrees(math.atan2(mva - g[2], d)),
                     "cruise_deg": math.degrees(math.atan2(H - g[2], d)),
                     "op_deg": math.degrees(math.atan2(zop - g[2], d)),
                     "need_relay": a in need_relay()})
    return pd.DataFrame(rows).set_index("area")


# ---------------------------------------------------------------------------
# 航线通信剖面
# ---------------------------------------------------------------------------
@cache
def route_profile(area: str, step: float = 2.0) -> dict:
    """O01→area 直达航线：沿线地形（经过像元）、巡航线上的 G01 最低可见海拔 MVA(s)、直连状态与遮挡像元。

    G01 与 O01 同址，G01 到航线上任一点的视线与航线在同一竖直平面内，所以剖面图上的视线是精确的。
    """
    from uavr.comm.los import mva_batch, mva_exact
    from uavr.physics.arcs import arc_profile, get_arc_paths, get_arcs
    scn = io.scenario()
    arc = get_arcs(scn)[("O01", area)]
    prof = arc_profile(scn, arc, get_arc_paths(scn)[("O01", area)])
    prof = prof[prof.s_out_m > prof.s_in_m]
    o, n = scn.depot, scn.nodes[area]
    g = gateway()
    s = np.append(np.arange(step, arc.d_m, step), arc.d_m)
    u = s / arc.d_m
    lon = o.lon + u * (n.lon - o.lon)
    lat = o.lat + u * (n.lat - o.lat)
    mva = mva_batch(scn.dem, g, lon, lat)
    H = arc.cruise_alt_m
    d3 = np.hypot(s, H - g[2])
    sp = specs()["direct"]
    vis = H >= mva
    ok = np.where(vis, d3 <= sp["d_los"], d3 <= sp["d_obs"])
    arcs = D.comm_table("direct_arcs.csv")
    row = arcs[(arcs.i == "O01") & (arcs.j == area) & (arcs.phase == "cruise")].iloc[0]
    import json
    blind = json.loads(row.blind)

    def grazing(sp):
        """视线 G01→(sp, H) 上高出视线最多的像元（平顶柱：比较像元两端视线高度的较小者）。"""
        zs = g[2] + (H - g[2]) * (prof.s_in_m.values / sp)
        ze = g[2] + (H - g[2]) * (prof.s_out_m.values / sp)
        keep = (prof.s_in_m.values > 1e-6) & (prof.s_out_m.values < sp - 1e-6)
        exc = np.where(keep, prof.dem_m.values - np.minimum(zs, ze), -np.inf)
        k = int(np.argmax(exc))
        return {"s_m": float(0.5 * (prof.s_in_m.values[k] + prof.s_out_m.values[k])), "z_m": float(prof.dem_m.values[k]),
                "s_in_m": float(prof.s_in_m.values[k]), "excess_m": float(exc[k])}

    # 视距丢失点（第一段视距区间的终点）与该点视线擦过的山体；盲区起点处的遮挡情况
    lost = np.nonzero(~vis)[0]
    s_lost = float(s[lost[0] - 1]) if len(lost) and lost[0] > 0 else None
    crit = None
    if blind and s_lost is not None:
        sb = blind[0][0]
        pb = (o.lon + sb / arc.d_m * (n.lon - o.lon), o.lat + sb / arc.d_m * (n.lat - o.lat))
        mvab = mva_exact(scn.dem, g, pb)
        crit = {"s_lost_m": s_lost, "graze": grazing(s_lost), "s_blind_m": float(sb), "mva_at_blind_m": float(mvab),
                "los_at_blind": bool(H >= mvab), "block_at_blind": grazing(sb)}
    # 巡航盲区所需的最低可见海拔（剖面上 MVA 曲线）
    return {"area": area, "d_m": arc.d_m, "H": H, "z0": arc.z_from_m, "z1": arc.z_to_m,
            "s_in": prof.s_in_m.values, "s_out": prof.s_out_m.values, "z": prof.dem_m.values,
            "s": s, "mva": mva, "vis": vis, "ok": ok, "d3": d3, "blind": blind, "crit": crit,
            "node_mva": float(D.comm_table("direct_nodes.csv").set_index("node").loc[area, "mva_g01_m"])}


@cache
def station_intervals(area: str) -> dict:
    """O01→area 各阶段上 W / E / N 接入可用的区间（通信库 comm_library.json，回传均可用）。"""
    lib = library()
    out = {}
    for sid in SIDS:
        out[sid] = {k: lib.available(sid, "O01", area, k) for k in ("cruise", "descent", "handover")}
    out["G01"] = {k: lib.available("G01", "O01", area, k) for k in ("cruise", "descent", "handover")}
    return out


# ---------------------------------------------------------------------------
# 选址：盲区采样点与候选站
# ---------------------------------------------------------------------------
@cache
def library():
    from uavr.comm.library import CommLibrary
    return CommLibrary.from_json(io.scenario(), C.RESULTS["q3comm"] / "comm_library.json")


def blind_points() -> pd.DataFrame:
    """盲区采样点（直达 radial 3 325 个、服务区之间 inter 30 961 个）及三站能否服务（cov_W/E/N）与可服务站数 n_cov。"""
    f = _cache("blind_points", ".csv.gz")
    if f.exists():
        return pd.read_csv(f)
    from uavr.comm.stations import access_status, backhaul, blind_sample_points, station_from_info
    scn = io.scenario()
    lib = library()
    pts = blind_sample_points(lib)
    for sid in SIDS:
        st = station_from_info(lib.station_info[sid], sid)
        ok = backhaul(scn, st)["backhaul_ok"]
        pts[f"cov_{sid}"] = access_status(scn, st, pts.lon, pts.lat, pts.z) if ok else False
    pts["n_cov"] = pts[[f"cov_{s}" for s in SIDS]].sum(axis=1)
    pts.to_csv(f, index=False)
    return pts


def _screen_cells():
    """候选站网格（与 q3_comm_prepare.screen 相同：直达盲区点外扩 0.064° × 0.058°，每 3 个像元一个站）。"""
    from uavr.comm.stations import grid_cells
    pts = blind_points()
    rad = pts[pts.group == "radial"]
    lon_rng = (rad.lon.min() - 0.064, rad.lon.max() + 0.064)
    lat_rng = (rad.lat.min() - 0.058, rad.lat.max() + 0.058)
    return grid_cells(io.scenario(), lon_rng, lat_rng, 3), lon_rng, lat_rng


def candidates(workers: int = 8) -> dict:
    """候选站（66 868 个）：经纬度、回传是否可用、可服务的直达盲区点数；覆盖矩阵（按位压缩）。"""
    f = _cache("candidates", ".npz")
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files}
    from uavr.comm.stations import coverage_matrix
    scn = io.scenario()
    cells, _, _ = _screen_cells()
    pts = blind_points()
    rad = pts[pts.group == "radial"].reset_index(drop=True)
    info, cov = coverage_matrix(scn, cells, rad[["lon", "lat", "z"]].to_numpy(), agl=300.0, workers=workers)
    out = {"lon": info.lon.to_numpy(), "lat": info.lat.to_numpy(), "row": info.row.to_numpy(),
           "col": info.col.to_numpy(), "ground": info.ground_m.to_numpy(), "backhaul_ok": info.backhaul_ok.to_numpy(),
           "backhaul_visible": info.backhaul_visible.to_numpy(), "n_cov": cov.sum(axis=1).astype(np.int32),
           "packed": np.packbits(cov, axis=1), "n_pts": np.array(cov.shape[1])}
    np.savez_compressed(f, **out)
    return out


def _unpack(c: dict) -> np.ndarray:
    return np.unpackbits(c["packed"], axis=1)[:, :int(c["n_pts"])].astype(bool)


def set_cover() -> dict:
    """在回传可用的候选站上：点级精确集合覆盖（HiGHS MILP）、经典贪心的选站顺序与逐步增量，
    以及 k = 1、2 站时的最大覆盖点数（精确：去重后两两枚举）。"""
    f = _cache("set_cover", ".npz")
    if f.exists():
        d = np.load(f)
        return {k: d[k] for k in d.files}
    from uavr.comm.stations import set_cover_greedy, set_cover_milp
    c = candidates()
    cov_all = _unpack(c)
    ok = np.nonzero(c["backhaul_ok"])[0]
    cov = cov_all[ok]
    milp = set_cover_milp(cov)
    greedy = set_cover_greedy(cov)
    left = cov.any(axis=0).copy()
    gains = []
    for k in greedy:
        gains.append(int((cov[k] & left).sum()))
        left &= ~cov[k]
    # 最大覆盖（k = 1、2）：先去掉覆盖集合相同的站，再用矩阵乘法分块两两枚举 |A∪B| = |A| + |B| − |A∩B|
    uniq, inv = np.unique(np.packbits(cov, axis=1), axis=0, return_inverse=True)
    U = np.unpackbits(uniq, axis=1)[:, :cov.shape[1]].astype(np.float32)
    cnt = U.sum(axis=1)
    best1 = int(cnt.max())
    best2, pair = 0, (0, 0)
    for i0 in range(0, len(U), 1024):
        blk = U[i0:i0 + 1024]
        uni = cnt[i0:i0 + 1024, None] + cnt[None, :] - blk @ U.T
        k = int(np.argmax(uni))
        i, j = divmod(k, len(U))
        if uni[i, j] > best2:
            best2, pair = int(round(float(uni[i, j]))), (i0 + i, j)
    inv = inv.ravel()
    rep = {int(u): int(np.nonzero(inv == u)[0][0]) for u in pair}
    # 本文三站 W、E、N 在同一批点上的覆盖（按增量从大到小排序）
    pts = blind_points()
    rad = pts[pts.group == "radial"].reset_index(drop=True)
    sel = {s: rad[f"cov_{s}"].to_numpy(bool) for s in SIDS}
    order, cur = [], np.zeros(len(rad), bool)
    sel_gain = []
    for _ in SIDS:
        s = max((x for x in SIDS if x not in order), key=lambda x: int((sel[x] & ~cur).sum()))
        sel_gain.append(int((sel[s] & ~cur).sum()))
        cur |= sel[s]
        order.append(s)
    out = {"n_points": np.array(cov.shape[1]), "n_candidates": np.array(len(c["lon"])), "n_backhaul_ok": np.array(len(ok)),
           "milp_chosen": ok[np.array(milp["chosen"], int)], "milp_n": np.array(milp["n_stations"]),
           "milp_status": np.array(milp["status"]), "greedy": ok[np.array(greedy, int)], "greedy_gain": np.array(gains),
           "maxcov": np.array([best1, best2, int(cov.any(axis=0).sum())]),
           "pair": ok[np.array([rep[pair[0]], rep[pair[1]]], int)], "n_unique_sets": np.array(len(U)),
           "sel_order": np.array(order), "sel_gain": np.array(sel_gain)}
    np.savez_compressed(f, **out)
    return out


def area_masks() -> np.ndarray:
    """每个候选站"整区覆盖"的需中继服务区位掩码（该区全部直达盲区采样点都能覆盖；位序同 need_relay()）。"""
    c = candidates()
    cov = _unpack(c)
    rad = blind_points().query("group == 'radial'").reset_index(drop=True)
    m = np.zeros(len(c["lon"]), dtype=np.int64)
    for k, a in enumerate(need_relay()):
        idx = np.nonzero(rad.area.to_numpy() == a)[0]
        m |= (cov[:, idx].all(axis=1).astype(np.int64) << k)
    return m


def e_alternatives() -> dict:
    """E 站的回传为非视距：统计与 E 站整区覆盖同一组服务区的候选站中视距回传的个数，以及能视距回传且整区覆盖
    E 站独占区（S010、S012、S014）的候选站个数、最大回传余量与它们整区覆盖的服务区组合。"""
    c = candidates()
    need = need_relay()
    masks = area_masks()
    st = D.stations()
    e = int(np.argmin(np.hypot(c["lon"] - st.loc["E", "lon"], c["lat"] - st.loc["E", "lat"])))
    ok, los = c["backhaul_ok"], c["backhaul_visible"]
    same = ok & (masks == masks[e])
    e3 = sum(1 << need.index(a) for a in ("S010", "S012", "S014"))
    alt = np.nonzero(ok & los & ((masks & e3) == e3))[0]
    g = gateway()
    dh = _GEOD.inv(np.full(len(alt), g[0]), np.full(len(alt), g[1]), c["lon"][alt], c["lat"][alt])[2]
    d3 = np.hypot(dh, c["ground"][alt] + 300.0 - g[2])
    mg = 20 * np.log10(specs()["backhaul"]["d_los"] / d3)
    from collections import Counter
    sets = Counter("、".join(need[k] for k in range(len(need)) if (masks[i] >> k) & 1) for i in alt)
    sm = np.nonzero(same)[0]
    dhs = _GEOD.inv(np.full(len(sm), g[0]), np.full(len(sm), g[1]), c["lon"][sm], c["lat"][sm])[2]
    d3s = np.hypot(dhs, c["ground"][sm] + 300.0 - g[2])
    lim = np.where(los[sm], specs()["backhaul"]["d_los"], specs()["backhaul"]["d_obs"])
    mgs = 20 * np.log10(lim / d3s)
    me = float(mgs[list(sm).index(e)])
    return {"e_mask_areas": [need[k] for k in range(len(need)) if (masks[e] >> k) & 1],
            "same_mask_margin_db": [round(float(mgs.min()), 2), round(float(mgs.max()), 2)],
            "e_margin_rank_in_same_mask": int((mgs > me).sum()) + 1,
            "n_same_mask": int(same.sum()), "n_same_mask_los": int((same & los).sum()),
            "n_los_cover_E_unique": int(len(alt)), "max_margin_db_los_cover_E_unique": round(float(mg.max()), 2),
            "area_sets_of_los_alternatives": dict(sets)}


def coarse_backhaul_300() -> dict:
    """粗网格（每 10 个像元）离地 300 m 时回传可用的候选站数（与 sensitivity_agl.csv 其余高度同一网格，便于比较）。"""
    f = _cache("coarse_backhaul_300", ".npz")
    if f.exists():
        d = np.load(f)
        return {k: d[k].item() for k in d.files}
    from uavr.comm.stations import backhaul, grid_cells, station_at_cell
    scn = io.scenario()
    _, lon_rng, lat_rng = _screen_cells()
    cells = grid_cells(scn, lon_rng, lat_rng, 10)
    ok = sum(bool(backhaul(scn, station_at_cell(scn, r, c, 300.0))["backhaul_ok"]) for r, c in cells)
    out = {"n_candidates": len(cells), "backhaul_ok": int(ok)}
    np.savez_compressed(f, **{k: np.array(v) for k, v in out.items()})
    return out


if __name__ == "__main__":
    import time
    t = time.perf_counter()
    for k in ("G01", *SIDS):
        mva_field(k)
        print(k, round(time.perf_counter() - t, 1))
    print(field_check())
    h = horizon()
    print("horizon", h["angle"].min(), h["angle"].max(), round(time.perf_counter() - t, 1))
    p = blind_points()
    print(p.groupby("group").n_cov.value_counts().sort_index())
    c = candidates()
    print("cand", len(c["lon"]), int(c["backhaul_ok"].sum()), round(time.perf_counter() - t, 1))
    sc = set_cover()
    print({k: v for k, v in sc.items()}, round(time.perf_counter() - t, 1))
    print(coarse_backhaul_300())
