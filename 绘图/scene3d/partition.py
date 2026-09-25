"""三维组 D：问题四分组三维图（3D-05）。"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path

from common import geo
from common import plot as P
from q4 import calc_a as CA
from q4 import data as D4
from q4 import draw_a as DA
from scene3d import core as K

W_PX = 1890
TINT = {1: 0.26, 2: 0.24, 3: 0.19}             # 片区铺色强度（三色明度、彩度不同，按观感拉平；淡铺不抢地形）
HK = 1.0                                       # 圆柱高度：每 1 h 忙碌时长对应的长度（km 单位）


def _drape(fr, ring, lift_m: float = 12.0, ds_km: float = 0.03):
    """经纬度折线 → 贴地三维折线（地面以上 lift_m）。"""
    xy = K.densify(fr.xyz(ring[:, 0], ring[:, 1], 0.0)[:, :2], ds_km)
    lo, la = xy[:, 0] / fr.kx + fr.lon0, xy[:, 1] / fr.ky + fr.lat0
    return fr.xyz(lo, la, K.ground(lo, la) + lift_m)


def t3d_05(k: int = 3):
    """问题四分组三维图（K = 3 本文方案）：地形块上按组淡色铺服务区的 Voronoi 片区（示意），组界白线贴地；
    每个超节点（同一架次访问的服务区合并而成）立一根圆柱，柱高 = 该超节点的运输机忙碌时长（h），颜色 = 组；
    同一架次访问的服务区之间贴地连线；中继站悬停点按使用该站的组并排小球。"""
    import pyvista as pv
    fr = K.frame()
    pal = K.theme.use("q4")
    gof = D4.group_of_area(k)
    lon, lat, z = K.dem_grid()
    rgb = K.hypso_rgb(z)
    pts = np.c_[lon.ravel(), lat.ravel()]
    for a, ring in CA.voronoi_cells().items():
        g = gof[a]
        m = Path(ring).contains_points(pts).reshape(lon.shape)
        rgb = K.paint(rgb, m, DA.gfill(pal, g), TINT[g])
    blk = K.terrain_block(rgb)
    pl = K.plotter(W_PX, 1300)
    K.add_block(pl, blk)
    for parts in CA.group_regions(k):
        for ring in parts:
            K.tube(pl, _drape(fr, ring), 0.022, "white", ambient=0.9, diffuse=0.1)
    xy = CA.area_xy()
    for a, b in CA.sortie_links():
        seg = np.array([[xy.loc[a, "lon"], xy.loc[a, "lat"]], [xy.loc[b, "lon"], xy.loc[b, "lat"]]])
        K.tube(pl, _drape(fr, seg, lift_m=25.0), 0.034, DA.gline(pal, gof[a]), ambient=0.55)
    for a, r in xy.iterrows():
        K.sphere(pl, fr.xyz(r.lon, r.lat, float(K.ground(r.lon, r.lat)) + 25), 0.10, DA.gfill(pal, gof[a]),
                 ambient=0.55)
    # 超节点圆柱
    sn = D4.table("q4_supernodes.csv")
    cols = {}
    for r in sn.itertuples():
        mem = r.areas.split(",")
        lo, la = float(xy.loc[mem, "lon"].mean()), float(xy.loc[mem, "lat"].mean())
        g = gof[mem[0]]
        base = fr.xyz(lo, la, float(K.ground(lo, la)))
        h = float(r.wl_busy_h) * HK
        cyl = pv.Cylinder(center=base + np.array([0, 0, h / 2]), direction=(0, 0, 1), radius=0.20, height=h,
                          resolution=48, capping=True)
        pl.add_mesh(cyl, color=DA.gfill(pal, g), ambient=0.5, diffuse=0.6, specular=0.1, smooth_shading=True)
        pl.add_mesh(pv.Circle(radius=0.20, resolution=48).translate(base + np.array([0, 0, h + 0.001])),
                    color=DA.gline(pal, g), ambient=0.8, diffuse=0.2)
        cols[r.node] = (base + np.array([0, 0, h]), float(r.wl_busy_h), mem)
    # 中继站：悬停点按使用组并排小球（东西向排开），竖直虚线落到地面
    st = geo.stations()
    sg = CA.station_groups(k)
    hov = {}
    for sid, r in st.iterrows():
        p = fr.xyz(r.lon, r.lat, r.hover_alt_m)
        K.dashed(pl, np.vstack([fr.xyz(r.lon, r.lat, r.ground_m), p]), 0.010, "#6B645B", dash=0.07, gap=0.05)
        gs = sg[sid]
        for i, g in enumerate(gs):
            K.sphere(pl, p + np.array([(i - (len(gs) - 1) / 2) * 0.25, 0, 0]), 0.12, DA.gfill(pal, g), ambient=0.55)
        hov[sid] = p
    o = geo.nodes_table().loc["O01"]
    go = float(K.ground(o.lon, o.lat))
    h0, h1 = fr.xyz(o.lon, o.lat, go), fr.xyz(o.lon, o.lat, go + 260)
    K.tube(pl, np.vstack([h0, h1]), 0.016, geo.HUB_DARK)
    K.sphere(pl, h1, 0.11, geo.HUB_DARK, ambient=0.35)
    c = blk.surface.center
    K.set_camera(pl, (c[0] + 0.3, c[1] + 0.8, 0.6), azim=-16, elev=38, scale=7.6)
    shot = K.render(pl, keep=(60, 0, 0, 0))
    fig, ax, pal = K.canvas(shot, "q4")
    col_off = {"S014": (6, 2, "left"), "S001": (-5, 3, "right")}      # 与相邻服务区的标签错开
    for top, hrs, mem in cols.values():
        dx, dy, ha = col_off.get(mem[0], (0, 3, "center"))
        K.label(ax, shot, top, f"{hrs:.2f} h", dx=dx, dy=dy, ha=ha, va="bottom", fontsize=6.8)
    area_off = {"S004": (-6, -3, "right"), "S007": (-6, -3, "right"), "S010": (-6, -3, "right")}
    for a, r in xy.iterrows():
        dx, dy, ha = area_off.get(a, (4, -3, "left"))
        K.label(ax, shot, fr.xyz(r.lon, r.lat, float(K.ground(r.lon, r.lat)) + 25), a, dx=dx, dy=dy, ha=ha,
                va="top", fontsize=6.5)
    st_off = {"W": (-14, 4, "right"), "E": (14, 2, "left"), "N": (10, 3, "left")}
    for sid, p in hov.items():
        dx, dy, ha = st_off[sid]
        K.label(ax, shot, p, f"{sid} 站", dx=dx, dy=dy, ha=ha, fontsize=7.5)
    K.label(ax, shot, h1, "O01", dx=6, dy=2, fontsize=7.5)
    share = CA.shares(k)
    hs = [Patch(fc=DA.gfill(pal, g), ec=DA.gline(pal, g), lw=0.8,
                label=f"{DA.gname(g)}　工作量份额 {DA.fmt_share(share[g - 1])}") for g in range(1, k + 1)]
    hs += [Line2D([], [], color="#6B6B6B", lw=1.8, label="同一架次访问的服务区"),
           Line2D([], [], ls="", marker="o", ms=5, mfc="#B9B2A8", mec="#8C857C", mew=0.5,
                  label="中继站悬停点（按使用组并排）"),
           Line2D([], [], color="white", lw=0, label="柱高：超节点的运输机忙碌时长")]
    ax.legend(handles=hs, loc="upper left", ncol=1, fontsize=7.5, frameon=False, bbox_to_anchor=(0.0, 1.0),
              handlelength=1.6)
    K.north_arrow(ax, shot, at_frac=(0.95, 0.86))
    K.ve_note(ax)
    stats = {"k": k, "groups": D4.groups(k), "shares": [round(s, 4) for s in share],
             "busy_h": {int(n): round(v[1], 3) for n, v in cols.items()}, "stations_used": sg,
             "column_scale_km_per_h": HK, "vertical_exaggeration": K.VE}
    P.save(fig, "3d", "3D-05_问题四分组三维图", stats=stats)


FIGS = [("3D-05", t3d_05)]
