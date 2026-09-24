"""校验器用的"参考实现"：按 docs/01_计算口径.md 独立重写的最小计算内核。

刻意不复用 uavr.geo.traverse / uavr.physics：像元穿越改用"网格线交点排序"算法，能耗与时间公式直接展开，
用来与主程序的结果交叉核对（两套实现结果一致，才说明公式和代码都没有写错）。
只依赖原始数据的读取结果（data/processed 与 DEM）。
"""
from __future__ import annotations

import math

import numpy as np
from pyproj import Geod

_G = Geod(ellps="WGS84")


def cells_by_gridlines(dem, lon0, lat0, lon1, lat1, eps=1e-12) -> set[tuple[int, int]]:
    """线段经过的像元：求出与所有竖直/水平网格线的交点参数，排序后取相邻交点中点所在像元；角点处补两侧像元。"""
    c0, r0 = (lon0 - dem.x0) / dem.px, (dem.y0 - lat0) / dem.px
    c1, r1 = (lon1 - dem.x0) / dem.px, (dem.y0 - lat1) / dem.px
    ts = [0.0, 1.0]
    tc, tr = [], []
    if c1 != c0:
        for k in range(math.floor(min(c0, c1)) + 1, math.floor(max(c0, c1)) + 1):
            tc.append((k - c0) / (c1 - c0))
    if r1 != r0:
        for k in range(math.floor(min(r0, r1)) + 1, math.floor(max(r0, r1)) + 1):
            tr.append((k - r0) / (r1 - r0))
    ts = sorted(set(ts + tc + tr))
    cells = set()
    for a, b in zip(ts[:-1], ts[1:], strict=True):
        if b - a <= eps:
            continue
        m = 0.5 * (a + b)
        cells.add((math.floor(r0 + m * (r1 - r0)), math.floor(c0 + m * (c1 - c0))))
    # 角点：同时穿过竖直与水平网格线
    for t in tc:
        if any(abs(t - u) <= eps for u in tr):
            c, r = c0 + t * (c1 - c0), r0 + t * (r1 - r0)
            ci, ri = round(c), round(r)
            for dr in (-1, 0):
                for dc in (-1, 0):
                    cells.add((ri + dr, ci + dc))
    cells.add((math.floor(r0), math.floor(c0)))
    cells.add((math.floor(r1), math.floor(c1)))
    return cells


def arc_geometry(dem, ni, nj, clearance=50.0):
    cells = cells_by_gridlines(dem, ni["lon"], ni["lat"], nj["lon"], nj["lat"])
    zmax = max(dem.z[r, c] for r, c in cells)
    H = zmax + clearance
    d = _G.inv(ni["lon"], ni["lat"], nj["lon"], nj["lat"])[2]
    return {"d": d, "H": H, "up": H - ni["op_alt"], "down": H - nj["op_alt"]}


def leg_energy(t, geo, q, g=9.81):
    L = t["L0"] - (t["L0"] - t["LF"]) * (q / t["Q"]) ** 1.5
    return t["E"] * geo["d"] / L + (t["m0"] + q) * g * geo["up"] / (t["eta"] * 3.6e6)


def leg_time(t, geo):
    return geo["up"] / t["vup"] + geo["d"] / t["vc"] + geo["down"] / t["vdn"]


def charge_time(soc, tfull):
    return tfull * (0.65 * (0.9 - soc) / 0.9 + 0.35) if soc < 0.9 else tfull * 0.35 * (1 - soc) / 0.1


def type_dict(row) -> dict:
    return {"m0": row.empty_mass_kg, "Q": row.max_payload_kg, "V": row.max_volume_m3, "vc": row.v_cruise_ms,
            "L0": row.range_empty_m, "LF": row.range_full_m, "E": row.energy_kwh, "rho": row.return_soc_min,
            "prep": row.prep_s, "load": row.load_per_box_s, "hb": row.handover_base_s, "hx": row.handover_per_box_s,
            "vup": row.v_climb_ms, "vdn": row.v_descent_ms, "eta": row.eta_climb, "tfull": row.t_full_s}


def sortie_metrics(t: dict, route_geo: list[dict], stop_loads: list[tuple[float, int]]) -> dict:
    """route_geo：依次各航段几何；stop_loads：各站 (交付质量, 交付箱数)。"""
    total_w = sum(w for w, _ in stop_loads)
    n = sum(k for _, k in stop_loads)
    q, E, T = total_w, 0.0, t["prep"] + t["load"] * n
    for k, geo in enumerate(route_geo):
        E += leg_energy(t, geo, q)
        T += leg_time(t, geo)
        if k < len(stop_loads):
            w, nk = stop_loads[k]
            T += t["hb"] + t["hx"] * nk
            q -= w
    soc = 1 - E / t["E"]
    return {"energy": E, "duration": T, "soc": soc, "charge": charge_time(soc, t["tfull"]), "weight": total_w, "n": n}


def as_node_dict(nodes_df) -> dict:
    return {r.node_id: {"lon": r.lon, "lat": r.lat, "op_alt": r.op_alt_m} for r in nodes_df.itertuples()}


def arc_table(dem, nodes: dict) -> dict:
    return {(i, j): arc_geometry(dem, nodes[i], nodes[j]) for i in nodes for j in nodes if i != j}


def np_close(a, b, tol):
    return bool(np.isclose(a, b, atol=tol, rtol=0))
