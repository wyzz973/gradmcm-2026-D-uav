"""三维组 B：问题二时空立方体（3D-03）。"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D

from common import geo
from common import plot as P
from q2 import data as D2
from q3 import calc_b as B
from scene3d import core as K

W_PX = 1890
KT = 1.25                                       # 竖轴：每 1000 s 对应的长度（km 单位）
T_TOP = 6000.0
TYPES = ["A", "B", "C"]
VEIL = 0.30                                     # 底图淡化程度


def _flat_map(fr, step: int = 2):
    """平面底图（z = 0）：二维同款淡雅分层设色 × 晕渲（烘焙进颜色，不再受三维光照影响），沿乡界裁切。"""
    import pyvista as pv
    lon, lat, z = K.dem_grid(step)
    lat0 = float(np.mean(lat))
    dx = abs(lon[0, 1] - lon[0, 0]) * 111320 * math.cos(math.radians(lat0))
    dy = abs(lat[1, 0] - lat[0, 0]) * 110574
    shade = LightSource(azdeg=315, altdeg=40).hillshade(z, vert_exag=4.0, dx=dx, dy=dy)
    rgb = geo.HYPSO(np.clip((z - geo.ELEV_RANGE[0]) / np.ptp(geo.ELEV_RANGE), 0, 1))[..., :3]
    rgb = np.clip(rgb * (0.60 + 0.46 * shade[..., None] ** 1.15), 0, 1)
    rgb = K.paint(rgb, K.water_mask(step), geo.WATER_FILL, 0.9)
    rgb = 1 - (1 - rgb) * (1 - VEIL)                                  # 淡白罩：底图退后，航迹在前
    Pm = fr.xyz(lon, lat, np.zeros_like(z))
    g = pv.StructuredGrid(Pm[..., 0], Pm[..., 1], Pm[..., 2])
    g.point_data["rgb"] = np.c_[[rgb[..., k].ravel(order="F") for k in range(3)]].T
    g.point_data["sd"] = K._signed_distance(fr, lon, lat, "boundary").ravel(order="F")
    surf = g.extract_surface(algorithm="dataset_surface").triangulate()
    surf = surf.clip_scalar(scalars="sd", invert=False, value=0.0).extract_surface(algorithm="dataset_surface")
    rim = surf.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False,
                                     non_manifold_edges=False)
    return surf, rim


def t3d_03():
    """问题二时空立方体：底面为乡域平面地图，竖轴为时刻（0–6000 s）。每个架次从 O01 起飞后的水平位置随时间上升，
    画成一条三维曲线（去程斜线 → 在服务区上空投送时竖直 → 返程斜线），颜色 = 机型；灰色竖线为各服务区的时间轴，
    O01 的深色竖轴上架次首尾相接。起飞前的准备、装载与返回后的充电不画。"""
    fr = K.frame()
    pal = K.theme.use("q2")
    sol = D2.solution("main")
    s_tab = D2.sorties().set_index("sortie_id")
    nd = geo.nodes_table()
    areas = nd[nd.index.str.startswith("S")]
    surf, rim = _flat_map(fr)
    pl = K.plotter(W_PX, 1500, ssao=None)
    pl.add_mesh(surf, scalars="rgb", rgb=True, ambient=1.0, diffuse=0.0, specular=0.0)
    pl.add_mesh(rim.tube(radius=0.02, n_sides=8), color=geo.BOUNDARY, ambient=0.6, diffuse=0.3)
    zt = T_TOP / 1000 * KT
    for p in K.clip_to(K.rivers(fr, lift_m=0.0), fr):
        q = p.copy()
        q[:, 2] = 0.005
        K.tube(pl, q, 0.018, geo.WATER_LINE, ambient=0.8, diffuse=0.2)
    # 服务区时间轴（淡灰）与 O01 时间轴（深色）
    tops = {}
    for a, r in areas.iterrows():
        x, y = fr.xyz(r.lon, r.lat, 0)[:2]
        K.tube(pl, [(x, y, 0.0), (x, y, zt)], 0.008, "#B8B1A6", ambient=0.7, diffuse=0.3)
        K.sphere(pl, (x, y, 0.0), 0.07, "white", ambient=0.7)
        tops[a] = (x, y, zt)
    K.tube(pl, [(0, 0, 0), (0, 0, zt)], 0.022, geo.HUB_DARK, ambient=0.5)
    K.sphere(pl, (0, 0, 0), 0.11, geo.HUB_DARK, ambient=0.4)
    n_by_type = {t: 0 for t in TYPES}
    for so in sol.sorties:
        t_id = s_tab.loc[so.sortie_id, "type_id"]
        tk = B.track(so, so.takeoff_s, so.return_s, step_s=4.0)
        Pq = fr.xyz(tk.lon.values, tk.lat.values, 0.0)
        Pq[:, 2] = tk.t.values / 1000 * KT
        K.tube(pl, Pq, 0.030, pal.line[t_id], ambient=0.5, diffuse=0.6)
        n_by_type[t_id] += 1
    # 时间环：以 O01 为圆心、每 1000 s 一圈的水平圆环（平行投影下任何方位的航迹都能就近对照），
    # 在圆柱的右侧轮廓线上标刻度
    R = float(np.hypot(*fr.xyz(areas.lon, areas.lat, 0)[:, :2].T).max()) + 0.8
    ticks = np.arange(0, T_TOP + 1, 1000)
    phi = np.linspace(0, 2 * np.pi, 361)
    for tt in ticks:
        zz = tt / 1000 * KT
        K.tube(pl, np.c_[R * np.cos(phi), R * np.sin(phi), np.full_like(phi, zz)], 0.009, "#CFC8BE", ambient=0.85,
               diffuse=0.15)
    b = surf.bounds
    K.set_camera(pl, (0.6, 0.5 * (b[2] + b[3]) - 0.5, zt * 0.47), azim=-28, elev=20, scale=8.4)
    # 右侧轮廓：各圈在图像上最靠右的点（平行投影下同一方位角）
    cam = pl.camera
    view = np.asarray(cam.focal_point) - np.asarray(cam.position)
    right = np.cross(view, (0, 0, 1))
    right = right / np.linalg.norm(right)
    ang = math.atan2(right[1], right[0])
    xr, yr = R * math.cos(ang), R * math.sin(ang)
    K.tube(pl, [(xr, yr, 0), (xr, yr, zt)], 0.011, "#A39B90", ambient=0.7, diffuse=0.3)
    shot = K.render(pl, keep=(30, 0, 0, 80))
    fig, ax, pal = K.canvas(shot, "q2")
    for tt in ticks:
        K.label(ax, shot, (xr, yr, tt / 1000 * KT), f"{tt:.0f}", dx=4, dy=0, ha="left", va="center", fontsize=7,
                halo=False)
    K.label(ax, shot, (xr, yr, zt), "时刻 / s", dx=0, dy=9, ha="center", va="bottom", fontsize=7.5, halo=False)
    for a, p in tops.items():
        K.label(ax, shot, p, a, dx=0, dy=3, ha="center", va="bottom", fontsize=6.5)
    K.label(ax, shot, (0, 0, zt), "O01", dx=0, dy=3, ha="center", va="bottom", fontsize=7.5)
    hs = [Line2D([], [], color=pal.line[t], lw=2.2, label=f"{t} 型机架次") for t in TYPES]
    hs += [Line2D([], [], color="#B8B1A6", lw=1.0, label="服务区时间轴"),
           Line2D([], [], color=geo.HUB_DARK, lw=1.8, label="O01 时间轴")]
    ax.legend(handles=hs, loc="upper left", ncol=1, fontsize=7.5, frameon=False, bbox_to_anchor=(0.0, 1.0))
    K.north_arrow(ax, shot, at_frac=(0.95, 0.10))
    s = D2.sorties()
    stats = {"t_scale_km_per_1000s": KT, "makespan_s": round(float(s.return_s.max()), 1), "n_sorties": int(len(s)),
             "n_by_type": n_by_type}
    P.save(fig, "3d", "3D-03_问题二时空立方体", stats=stats)


FIGS = [("3D-03", t3d_03)]
