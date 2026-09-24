"""中继候选站、回传判定、覆盖计算、选站（集合覆盖），以及中继架次的时间与能耗模型（口径 §5）。

候选站取 DEM 像元中心；悬停海拔 z_h = 像元 DEM + AGL（默认 300 m，口径上限）。
一个站可以"覆盖"某个直连盲区点，当且仅当：回传（站↔G01）可用，且接入（站↔运输机）在该点可用。
选站：在盲区采样点上求最少站数的集合覆盖（HiGHS MILP），并用贪心法对照；站数相同的解按
服务区之间航段的覆盖率、到站时间等次级准则挑选。
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..domain.entities import Scenario
from ..domain.solution import Phase, RelaySortie
from ..geo.traverse import traverse
from ..physics.charging import charge_time_s
from .library import Observer, complement, vertical_available
from .link import gateway, horizontal_m, link_specs, ok_from, scenario
from .los import mva_batch, mva_exact


@dataclass(frozen=True)
class Station:
    station_id: str
    lon: float
    lat: float
    ground_m: float            # 悬停点像元 DEM
    agl_m: float
    row: int
    col: int

    @property
    def hover_alt_m(self) -> float:
        return self.ground_m + self.agl_m

    def observer(self) -> Observer:
        return Observer(self.station_id, self.lon, self.lat, self.hover_alt_m, "access")

    def as_dict(self) -> dict:
        return {"station_id": self.station_id, "lon": self.lon, "lat": self.lat, "ground_m": self.ground_m,
                "agl_m": self.agl_m, "hover_alt_m": self.hover_alt_m, "row": self.row, "col": self.col}


def station_at_cell(scn: Scenario, row: int, col: int, agl: float = 300.0, station_id: str | None = None) -> Station:
    lon, lat = scn.dem.cell_center(row, col)
    sid = station_id or f"ST_{row}_{col}"
    return Station(sid, float(lon), float(lat), float(scn.dem.z[row, col]), float(agl), int(row), int(col))


def station_from_info(info: dict, station_id: str | None = None) -> Station:
    """由通信库 station_info 中的一项还原 Station。"""
    return Station(station_id or info["station_id"], float(info["lon"]), float(info["lat"]), float(info["ground_m"]),
                   float(info["agl_m"]), int(info["row"]), int(info["col"]))


def station_at(scn: Scenario, lon: float, lat: float, agl: float = 300.0, station_id: str | None = None) -> Station:
    """任意经纬度处的站（地面取所在像元 DEM）。"""
    r, c = scn.dem.cell_of(lon, lat)
    sid = station_id or f"ST_{int(r)}_{int(c)}"
    return Station(sid, float(lon), float(lat), float(scn.dem.z[r, c]), float(agl), int(r), int(c))


# ---------------------------------------------------------------------------
# 回传
# ---------------------------------------------------------------------------
def backhaul(scn: Scenario, st: Station) -> dict:
    """站 ↔ G01 回传链路：是否视距、三维距离、是否可用。"""
    g = gateway(scn)
    mva = mva_exact(scn.dem, g, (st.lon, st.lat))
    visible = st.hover_alt_m >= mva
    dh = float(horizontal_m(g[0], g[1], st.lon, st.lat))
    d3 = math.hypot(dh, st.hover_alt_m - g[2])
    ok = bool(ok_from(visible, d3, link_specs(scn)["backhaul"]))
    return {"backhaul_visible": bool(visible), "backhaul_d_m": d3, "backhaul_ok": ok, "backhaul_mva_m": mva}


# ---------------------------------------------------------------------------
# 批量覆盖（相同水平位置去重后求 MVA）
# ---------------------------------------------------------------------------
def access_status(scn: Scenario, st: Station, lon, lat, z, max_d: float | None = None) -> np.ndarray:
    """站对一批三维点（lon, lat, z）的接入链路是否可用（不含回传）。"""
    lon, lat, z = (np.asarray(v, float) for v in (lon, lat, z))
    spec = link_specs(scn)["access"]
    dh = horizontal_m(st.lon, st.lat, lon, lat)
    out = np.zeros(lon.shape, bool)
    lim = max_d if max_d is not None else spec.d_los_m
    near = dh <= lim
    if not near.any():
        return out
    ll = np.stack([lon[near], lat[near]], axis=1)
    uk, inv = np.unique(ll, axis=0, return_inverse=True)
    inv = inv.ravel()
    mva_u = mva_batch(scn.dem, (st.lon, st.lat, st.hover_alt_m), uk[:, 0], uk[:, 1])
    mva = mva_u[inv]
    zz = z[near]
    d3 = np.hypot(dh[near], zz - st.hover_alt_m)
    out[near] = ok_from(zz >= mva, d3, spec)
    return out


def _cover_worker(args):
    cells, agl, pts = args
    scn = scenario()
    res = []
    for r, c in cells:
        st = station_at_cell(scn, int(r), int(c), agl)
        bh = backhaul(scn, st)
        cov = access_status(scn, st, pts[:, 0], pts[:, 1], pts[:, 2]) if bh["backhaul_ok"] else np.zeros(len(pts), bool)
        res.append((st.as_dict() | bh, np.packbits(cov)))
    return res


def coverage_matrix(scn: Scenario, cells: list[tuple[int, int]], pts: np.ndarray, agl: float = 300.0,
                    workers: int = 8, chunk: int = 24) -> tuple[pd.DataFrame, np.ndarray]:
    """候选站（像元列表）× 点 的覆盖矩阵（回传不可用的站整行为 False）。返回 (站表, bool 矩阵)。"""
    jobs = [(cells[k:k + chunk], agl, pts) for k in range(0, len(cells), chunk)]
    rows, packed = [], []
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(_cover_worker, jobs):
                for info, pk in part:
                    rows.append(info)
                    packed.append(pk)
    else:
        for job in jobs:
            for info, pk in _cover_worker(job):
                rows.append(info)
                packed.append(pk)
    n = len(pts)
    mat = np.array([np.unpackbits(p)[:n].astype(bool) for p in packed]) if packed else np.zeros((0, n), bool)
    return pd.DataFrame(rows), mat


def grid_cells(scn: Scenario, lon_rng, lat_rng, step: int) -> list[tuple[int, int]]:
    dem = scn.dem
    (r0, c0), (r1, c1) = dem.cell_of(lon_rng[0], lat_rng[1]), dem.cell_of(lon_rng[1], lat_rng[0])
    nr, nc = dem.z.shape
    r0, c0 = max(int(r0), 0), max(int(c0), 0)
    r1, c1 = min(int(r1), nr - 1), min(int(c1), nc - 1)
    return [(r, c) for r in range(r0, r1 + 1, step) for c in range(c0, c1 + 1, step)]


# ---------------------------------------------------------------------------
# 盲区采样点（选站用）
# ---------------------------------------------------------------------------
def _grid(a: float, b: float, step: float) -> np.ndarray:
    n = max(int(math.ceil((b - a) / step)), 1)
    return np.linspace(a, b, n + 1)


def blind_sample_points(lib, step_h: float = 10.0, step_v: float = 2.0) -> pd.DataFrame:
    """直连盲区的采样点。group：radial = O01↔服务区航段（含服务区上方竖直段与投送点），
    inter = 服务区之间的巡航线，以及服务区上方高于直达巡航海拔的竖直段。"""
    scn, arcs = lib.scn, lib.arcs
    rows = []
    areas = scn.area_ids
    top_inter = {a: max(arcs[(a, b)].cruise_alt_m for b in areas if b != a) for a in areas}
    for a in areas:
        nd = scn.nodes[a]
        H_r = arcs[("O01", a)].cruise_alt_m
        for x0, x1 in lib.direct_blind("O01", a, "cruise"):
            for s in _grid(x0, x1, step_h):
                u = s / arcs[("O01", a)].d_m
                o = scn.depot
                rows.append(("radial", f"O01|{a}", "cruise", s, o.lon + u * (nd.lon - o.lon), o.lat + u * (nd.lat - o.lat),
                             H_r, a))
        for z0, z1 in lib.direct_blind("O01", a, "descent"):
            for z in _grid(z0, z1, step_v):
                rows.append(("radial", a, "vertical", z, nd.lon, nd.lat, z, a))
        if lib.direct_blind("O01", a, "handover"):
            rows.append(("radial", a, "handover", nd.op_alt_m, nd.lon, nd.lat, nd.op_alt_m, a))
        hi = top_inter[a]
        if hi > H_r:
            lib_g = lib.g01
            av = vertical_available(lib_g.node_mva[a], lib_g.node_dh[a], lib_g.obs.alt_m, lib.specs["direct"], H_r, hi)
            for z0, z1 in complement(av, H_r, hi, 1e-6):
                for z in _grid(z0, z1, step_v):
                    rows.append(("inter", a, "vertical", z, nd.lon, nd.lat, z, a))
    for i, a in enumerate(areas):
        for b in areas[i + 1:]:
            key = f"{a}|{b}" if a < b else f"{b}|{a}"
            p, q = key.split("|")
            arc = arcs[(p, q)]
            np_, nq = scn.nodes[p], scn.nodes[q]
            for x0, x1 in lib.direct_blind(p, q, "cruise"):
                for s in _grid(x0, x1, step_h):
                    u = s / arc.d_m
                    rows.append(("inter", key, "cruise", s, np_.lon + u * (nq.lon - np_.lon), np_.lat + u * (nq.lat - np_.lat),
                                 arc.cruise_alt_m, ""))
    return pd.DataFrame(rows, columns=["group", "where", "phase", "param", "lon", "lat", "z", "area"])


# ---------------------------------------------------------------------------
# 集合覆盖
# ---------------------------------------------------------------------------
def set_cover_milp(cover: np.ndarray, time_limit: float = 120.0) -> dict:
    """最少站数集合覆盖（行 = 站，列 = 点）。无法被任何站覆盖的点不参与约束，另行报告。"""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix

    coverable = cover.any(axis=0)
    A = csr_matrix(cover[:, coverable].T.astype(float))
    n = cover.shape[0]
    res = milp(c=np.ones(n), constraints=[LinearConstraint(A, 1.0, np.inf)], integrality=np.ones(n),
               bounds=Bounds(0, 1), options={"time_limit": time_limit, "disp": False})
    chosen = [] if res.x is None else [int(i) for i in np.nonzero(res.x > 0.5)[0]]
    return {"status": int(res.status), "message": str(res.message), "chosen": chosen,
            "n_stations": len(chosen), "uncoverable_points": int((~coverable).sum()),
            "lp_bound": None}


def set_cover_greedy(cover: np.ndarray) -> list[int]:
    """经典贪心：每次选能新覆盖最多点的站。"""
    left = cover.any(axis=0).copy()
    chosen = []
    while left.any():
        gain = (cover & left).sum(axis=1)
        k = int(np.argmax(gain))
        if gain[k] == 0:
            break
        chosen.append(k)
        left &= ~cover[k]
    return chosen


def feasible_pairs(cover: np.ndarray) -> np.ndarray:
    """覆盖全部可覆盖点的站对 (i, j)，i < j（矩阵乘法：两站都不覆盖的点数为 0）。"""
    need = cover.any(axis=0)
    miss = (~cover[:, need]).astype(np.float32)
    m = miss @ miss.T
    i, j = np.nonzero(np.triu(m == 0, k=1))
    return np.stack([i, j], axis=1)


# ---------------------------------------------------------------------------
# 中继架次模型（口径 §5）
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RelayProfile:
    station_id: str
    d_m: float                 # O01 到站的水平距离
    path_max_dem_m: float
    cruise_alt_m: float        # H_r = max(路径最大 DEM + 50, z_h)
    hover_alt_m: float
    t_prep_s: float
    t_climb_out_s: float
    t_cruise_s: float          # 单程
    t_descent_out_s: float     # 到站后由 H_r 下降到 z_h
    t_link_s: float
    t_ready_s: float           # 开始 → 建链完成
    t_climb_back_s: float
    t_descent_back_s: float
    t_back_s: float            # 服务结束 → 落地
    e_cruise_kwh: float        # 往返巡航
    e_climb_kwh: float         # 往返爬升附加
    e_link_kwh: float
    e_fix_kwh: float           # 固定能耗（不含服务）
    p_service_kw: float
    max_service_s: float       # 能量约束下的最长服务时长

    def energy(self, service_s: float) -> float:
        return self.e_fix_kwh + self.p_service_kw * service_s / 3600.0


def relay_profile(scn: Scenario, st: Station) -> RelayProfile:
    rt = scn.relay_type
    o = scn.depot
    g, J = scn.const.g, scn.const.kwh_in_joule
    path = traverse(scn.dem, o.lon, o.lat, st.lon, st.lat)
    zmax = float(path.values(scn.dem).max())
    H = max(zmax + scn.const.cruise_clearance_m, st.hover_alt_m)
    d = float(horizontal_m(o.lon, o.lat, st.lon, st.lat))
    z0 = o.op_alt_m
    t_cl1 = (H - z0) / rt.v_climb_ms
    t_cr = d / rt.v_cruise_ms
    t_de1 = (H - st.hover_alt_m) / rt.v_descent_ms
    t_ready = rt.prep_s + t_cl1 + t_cr + t_de1 + rt.link_setup_s
    t_cl2 = (H - st.hover_alt_m) / rt.v_climb_ms
    t_de2 = (H - z0) / rt.v_descent_ms
    t_back = t_cl2 + t_cr + t_de2
    e_cr = rt.p_cruise_kw * 2 * t_cr / 3600.0
    e_cl = rt.takeoff_mass_kg * g * ((H - z0) + (H - st.hover_alt_m)) / (rt.eta_climb * J)
    e_link = rt.p_service_kw * rt.link_setup_s / 3600.0
    e_fix = e_cr + e_cl + e_link
    max_srv = max(rt.energy_avail_kwh - e_fix, 0.0) * 3600.0 / rt.p_service_kw
    return RelayProfile(st.station_id, d, zmax, H, st.hover_alt_m, rt.prep_s, t_cl1, t_cr, t_de1, rt.link_setup_s,
                        t_ready, t_cl2, t_de2, t_back, e_cr, e_cl, e_link, e_fix, rt.p_service_kw, max_srv)


def build_relay_sortie(scn: Scenario, st: Station, start_s: float, service_end_s: float, relay_id: str | None = None,
                       module_id: str | None = None, relay_sortie_id: str = "", tags: dict | None = None,
                       prof: RelayProfile | None = None) -> RelaySortie:
    """生成中继架次（含阶段时间线）。服务时段为 [建链完成, service_end_s]。"""
    rt = scn.relay_type
    prof = prof or relay_profile(scn, st)
    o = scn.depot
    E = rt.energy_kwh
    phases: list[Phase] = []
    used = 0.0

    def ph(kind, t0, t1, a, b, p0, p1, e):
        nonlocal used
        soc0 = 1.0 - used / E
        used += e
        phases.append(Phase(kind, t0, t1, a, b, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], 0.0, e, soc0, 1.0 - used / E))

    g, J = scn.const.g, scn.const.kwh_in_joule
    m = rt.takeoff_mass_kg
    H, zh, z0 = prof.cruise_alt_m, prof.hover_alt_m, o.op_alt_m
    P_o0, P_oH = (o.lon, o.lat, z0), (o.lon, o.lat, H)
    P_sH, P_sh = (st.lon, st.lat, H), (st.lon, st.lat, zh)
    sid = st.station_id
    t = start_s
    ph("prep", t, t + prof.t_prep_s, "O01", "O01", P_o0, P_o0, 0.0)
    t += prof.t_prep_s
    takeoff = t
    ph("climb", t, t + prof.t_climb_out_s, "O01", sid, P_o0, P_oH, m * g * (H - z0) / (rt.eta_climb * J))
    t += prof.t_climb_out_s
    ph("cruise", t, t + prof.t_cruise_s, "O01", sid, P_oH, P_sH, rt.p_cruise_kw * prof.t_cruise_s / 3600.0)
    t += prof.t_cruise_s
    ph("descent", t, t + prof.t_descent_out_s, "O01", sid, P_sH, P_sh, 0.0)
    t += prof.t_descent_out_s
    arrive = t
    ph("link", t, t + prof.t_link_s, sid, sid, P_sh, P_sh, rt.p_service_kw * prof.t_link_s / 3600.0)
    t += prof.t_link_s
    ready = t
    srv = max(service_end_s - ready, 0.0)
    ph("service", t, t + srv, sid, sid, P_sh, P_sh, rt.p_service_kw * srv / 3600.0)
    t += srv
    ph("climb", t, t + prof.t_climb_back_s, sid, "O01", P_sh, P_sH, m * g * (H - zh) / (rt.eta_climb * J))
    t += prof.t_climb_back_s
    ph("cruise", t, t + prof.t_cruise_s, sid, "O01", P_sH, P_oH, rt.p_cruise_kw * prof.t_cruise_s / 3600.0)
    t += prof.t_cruise_s
    ph("descent", t, t + prof.t_descent_back_s, sid, "O01", P_oH, P_o0, 0.0)
    t += prof.t_descent_back_s
    energy = used
    soc = 1.0 - energy / E
    bh = backhaul(scn, st)
    feasible = {
        "energy": energy <= rt.energy_avail_kwh + 1e-9,
        "hover_agl": st.ground_m < zh <= st.ground_m + rt.max_hover_agl_m + 1e-9,
        "in_dem": bool(scn.dem.contains(st.lon, st.lat)),
        "backhaul": bh["backhaul_ok"],
        "service_nonneg": service_end_s >= ready - 1e-9,
    }
    return RelaySortie(relay_sortie_id, relay_id, module_id, sid, st.lon, st.lat, st.ground_m, zh, H, start_s,
                       takeoff, arrive, ready, ready + srv, t, energy, soc, charge_time_s(soc, rt.t_full_s), phases,
                       feasible, dict(tags or {}))


# ---------------------------------------------------------------------------
# 读取已选站点（接口约定 §2）
# ---------------------------------------------------------------------------
def _lib(lib):
    if lib is not None:
        return lib
    from .windows import get_library
    return get_library()


def candidate_stations(lib=None) -> pd.DataFrame:
    """通信库中的全部站（入选 + 备选）及其回传、时间与能耗参数。全网格候选的筛选结果见 data/interim/q3comm/。"""
    lib = _lib(lib)
    return pd.DataFrame([{"station_id": k, **v} for k, v in lib.station_info.items()])


def select_stations(lib=None) -> list[Station]:
    """选站结果（入选站，按 W、E、N 顺序）。"""
    lib = _lib(lib)
    return [station_from_info(v, k) for k, v in lib.station_info.items() if v.get("selected")]
