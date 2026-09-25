"""A 组地图用的栅格场（新增计算，结果缓存到 cache/q1_scene_*.npz）。

1. 所需巡航海拔场 H(p)：把研究区内每个像元当作假想目的地，H = O01→p 直线经过像元的最高 DEM + 50 m。
   做法：在连续像元坐标中从 O01 发出 K 条射线，每条按 0.25 像元步长取样、取经过像元（floor）高程的
   前缀最大值；目的像元取与其方位最近的射线在同一距离处的前缀最大值，并计入目的像元本身。
   与内核的 Amanatides–Woo 精确穿越相比，只可能漏掉"擦角"像元；用 15 条真实航线核对差值（写入 stats）。
2. 最大安全载荷场 q*(p)：用 1 的 H(p)，去程爬升 H − 127.7 m（O01 作业高度），回程爬升 H − DEM(p)，
   水平距离为 WGS84 测地线长度，能耗公式与 uavr.physics.energy.direct_trip_energy 相同。
"""
from __future__ import annotations

import numpy as np
from pyproj import Geod

import config as C
from common import geo, io
from q1 import data as D

_GEOD = Geod(ellps="WGS84")


def _crop_window(extent):
    dem = io.scenario().dem
    lo0, lo1, la0, la1 = extent
    (r0, c0), (r1, c1) = dem.cell_of(lo0, la1), dem.cell_of(lo1, la0)
    r0, c0 = max(int(r0), 0), max(int(c0), 0)
    r1, c1 = min(int(r1) + 1, dem.shape[0]), min(int(c1) + 1, dem.shape[1])
    return r0, r1, c0, c1


def _ray_prefix_max(z, cs, rs, K, step, smax):
    """从 (cs, rs) 发出 K 条射线，返回 (K, M) 的前缀最大高程（射线出界后保持不变）。"""
    nr, nc = z.shape
    s = np.arange(0.0, smax + step, step)
    th = np.arange(K) * (2 * np.pi / K)
    out = np.empty((K, len(s)), np.float32)
    for k0 in range(0, K, 512):
        t = th[k0:k0 + 512, None]
        cc = np.floor(cs + s[None, :] * np.cos(t)).astype(np.int64)
        rr = np.floor(rs + s[None, :] * np.sin(t)).astype(np.int64)
        ok = (cc >= 0) & (cc < nc) & (rr >= 0) & (rr < nr)
        v = np.where(ok, z[np.clip(rr, 0, nr - 1), np.clip(cc, 0, nc - 1)], -np.inf)
        out[k0:k0 + 512] = np.maximum.accumulate(v, axis=1)
    return out, s, th


def cruise_field(K: int = 8192, step: float = 0.25):
    """所需巡航海拔场。返回 dict：H、z、lon、lat（像元中心，二维）、extent（像元边缘）、check（15 条航线核对）。"""
    ext = geo.study_extent()
    f = C.CACHE / f"q1_scene_cruise_K{K}_s{step}.npz"
    if f.exists():
        d = dict(np.load(f))
        return {k: (v.item() if v.ndim == 0 else v) for k, v in d.items()}
    scn = io.scenario()
    dem = scn.dem
    clear = scn.const.cruise_clearance_m
    o = D.nodes().loc["O01"]
    co, ro = dem.frac_index(o.lon, o.lat)
    r0, r1, c0, c1 = _crop_window(ext)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    rc, cc = rows + 0.5, cols + 0.5                         # 目的像元中心（连续像元坐标）
    dist = np.hypot(cc - co, rc - ro)
    smax = float(dist.max()) + 2
    pref, s, _ = _ray_prefix_max(dem.z.astype(np.float32), float(co), float(ro), K, step, smax)
    ang = np.mod(np.arctan2(rc - ro, cc - co), 2 * np.pi)
    k = np.rint(ang / (2 * np.pi / K)).astype(np.int64) % K
    m = np.minimum(np.floor(dist / step).astype(np.int64), len(s) - 1)
    zc = dem.z[r0:r1, c0:c1]
    hmax = np.maximum(pref[k, m], zc)
    H = hmax + clear
    lon, lat = dem.cell_center(rows, cols)
    # 15 条真实航线核对：射线法（按节点实际坐标）与内核精确穿越的最高 DEM 之差
    arcs = D.out_arcs()
    diffs = {}
    for a in arcs.index:
        n = D.nodes().loc[a]
        cn, rn = dem.frac_index(n.lon, n.lat)
        L = float(np.hypot(cn - co, rn - ro))
        ss = np.arange(0.0, L, 0.05)
        cc_ = np.floor(co + ss * (cn - co) / L).astype(int)
        rr_ = np.floor(ro + ss * (rn - ro) / L).astype(int)
        zz = max(float(dem.z[rr_, cc_].max()), float(dem.z[int(np.floor(rn)), int(np.floor(cn))]))
        diffs[a] = round(float(arcs.loc[a, "max_dem_m"]) - zz, 3)
    out = {"H": H.astype(np.float32), "z": zc.astype(np.float32), "lon": lon, "lat": lat,
           "extent": np.array([dem.x0 + c0 * dem.px, dem.x0 + c1 * dem.px, dem.y0 - r1 * dem.px,
                               dem.y0 - r0 * dem.px]),
           "check_areas": np.array(list(diffs)), "check_diff_m": np.array(list(diffs.values()))}
    C.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def distance_field():
    """O01 到各像元中心的 WGS84 测地线水平距离（m）。"""
    f = C.CACHE / "q1_scene_dist.npz"
    if f.exists():
        return np.load(f)["d"]
    cf = cruise_field()
    o = D.nodes().loc["O01"]
    lon, lat = cf["lon"], cf["lat"]
    _, _, d = _GEOD.inv(np.full(lon.size, o.lon), np.full(lon.size, o.lat), lon.ravel(), lat.ravel())
    d = d.reshape(lon.shape).astype(np.float32)
    np.savez_compressed(f, d=d)
    return d


def payload_field(t: str, rho: float | None = None):
    """最大安全载荷场 q*(p)（kg）；空载也不能往返的像元为 NaN。返回 (q, 空载能耗余量比)。"""
    r = D.types().loc[t]
    rho = float(r.return_soc_min) if rho is None else rho
    f = C.CACHE / f"q1_scene_payload_{t}_{rho:.4f}.npz"
    if f.exists():
        z = np.load(f)
        return z["q"], z["margin"]
    scn = io.scenario()
    g, kj = scn.const.g, scn.const.kwh_in_joule
    cf = cruise_field()
    d = distance_field().astype(float)
    z0 = float(D.nodes().loc["O01", "op_alt_m"])
    h_out = np.maximum(cf["H"] - z0, 0.0)
    h_back = np.maximum(cf["H"] - cf["z"], 0.0)
    E, m0, Q, L0, LF, eta = (r.energy_kwh, r.empty_mass_kg, r.max_payload_kg, r.range_empty_m, r.range_full_m,
                             r.eta_climb)
    cap = (1 - rho) * E

    def energy(q):
        L = L0 - (L0 - LF) * (q / Q) ** 1.5
        return E * d / L + (m0 + q) * g * h_out / (eta * kj) + E * d / L0 + m0 * g * h_back / (eta * kj)

    lo, hi = np.zeros_like(d), np.full_like(d, Q)
    for _ in range(40):
        mid = (lo + hi) / 2
        ok = energy(mid) <= cap
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    q = np.where(energy(np.full_like(d, Q)) <= cap, Q, lo)
    margin = energy(np.zeros_like(d)) / cap - 1
    q = np.where(margin <= 0, q, np.nan).astype(np.float32)
    np.savez_compressed(f, q=q, margin=margin.astype(np.float32))
    return q, margin
