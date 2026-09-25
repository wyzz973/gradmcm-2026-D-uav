"""三维组 A：研究区地形块总览（3D-01）。"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from common import geo
from common import plot as P
from scene3d import core as K

W_PX = 1890                                    # 160 mm @ 300 dpi


def _pins(fr, nodes, lift_m: float = 160.0):
    """服务区：竖直细杆（地面 → 地面 + lift）+ 顶端白球；返回 {编号: 顶端世界坐标}。"""
    tops = {}
    for a, r in nodes.iterrows():
        g = float(K.ground(r.lon, r.lat))
        tops[a] = (fr.xyz(r.lon, r.lat, g), fr.xyz(r.lon, r.lat, g + lift_m))
    return tops


def t3d_01():
    """研究区三维地形块：淡雅分层设色 + 方向光晕渲 + 环境光遮蔽，沿乡界裁切；主要河流、水面贴地；
    O01 / G01 与 15 个服务区用竖杆标出（杆顶位置 = 地面以上 160 m，只为醒目，不代表高度）。"""
    fr = K.frame()
    rgb = K.hypso_rgb(K.dem_grid()[2])
    rgb = K.paint(rgb, K.water_mask(), geo.WATER_FILL, 0.9)
    blk = K.terrain_block(rgb)
    pl = K.plotter(W_PX, 1300)
    K.add_block(pl, blk)
    for p in K.clip_to(K.rivers(fr), fr):
        K.tube(pl, p, 0.018, geo.WATER_LINE, ambient=0.6, diffuse=0.4)
    nd = geo.nodes_table()
    areas = nd[nd.index.str.startswith("S")]
    tops = _pins(fr, areas)
    for g0, g1 in tops.values():
        K.tube(pl, np.vstack([g0, g1]), 0.012, "#6B645B")
        K.sphere(pl, g1, 0.085, "white", ambient=0.65)
    o = nd.loc["O01"]
    go = float(K.ground(o.lon, o.lat))
    h0, h1 = fr.xyz(o.lon, o.lat, go), fr.xyz(o.lon, o.lat, go + 260)
    K.tube(pl, np.vstack([h0, h1]), 0.016, geo.HUB_DARK)
    K.sphere(pl, h1, 0.12, geo.HUB_DARK, ambient=0.35)
    c = blk.surface.center
    K.set_camera(pl, (c[0] + 0.3, c[1] + 0.8, 0.2), azim=-16, elev=38, scale=7.4)
    shot = K.render(pl, keep=(40, 0, 0, 0))
    fig, ax, pal = K.canvas(shot, "q1")
    for a in areas.index:
        K.label(ax, shot, tops[a][1], a, dx=4, dy=2, fontsize=7)
    K.label(ax, shot, h1, "O01 / G01", dx=6, dy=2, fontsize=7.5)
    hs = [Line2D([], [], color=geo.WATER_LINE, lw=1.2, label="河流"),
          Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec="#6B645B", mew=0.6, label="服务区"),
          Line2D([], [], ls="", marker="o", ms=5, mfc=geo.HUB_DARK, mec=geo.HUB_DARK, label="O01 / G01")]
    ax.legend(handles=hs, loc="upper left", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.0, 1.0))
    # 高程色条（平坦处受光后的颜色）
    cax = fig.add_axes([0.06, 0.10, 0.20, 0.018])
    cb = fig.colorbar(K.elevation_mappable(), cax=cax, orientation="horizontal", ticks=[100, 300, 500, 700])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7, pad=2)
    cb.set_label("海拔 / m", fontsize=7.5, labelpad=2)
    K.north_arrow(ax, shot, at_frac=(0.95, 0.86))
    K.ve_note(ax)
    stats = {"vertical_exaggeration": K.VE, "light": {"azimuth": K.LIGHT_AZ, "elevation": K.LIGHT_EL},
             "n_areas": int(len(areas))}
    P.save(fig, "3d", "3D-01_研究区三维地形", stats=stats)



def t3d_02():
    """问题一航线三维帘幕：15 条 O01→服务区直达航线。帘幕下缘 = 沿线地面，上缘 = 该航线巡航海拔，
    颜色 = 巡航海拔（与 Q1-01、Q1-07 同一色图）；两端竖线 = O01 爬升、服务区下降。地形块按航线外接矩形裁切。"""
    from matplotlib.cm import ScalarMappable

    from q1 import data as D1
    from q1.scene import _route_cmap
    fr = K.frame()
    pal = K.theme.use("q1")
    cmap, norm = _route_cmap(pal)
    nd = geo.nodes_table()
    o = nd.loc["O01"]
    cut = K.extent_of(nd.lon, nd.lat, pad_km=1.0)
    blk = K.terrain_block(cut=cut)
    pl = K.plotter(W_PX, 1250, peel=True)
    K.add_block(pl, blk)
    prof = D1.profiles()
    ends = {}
    Hmax = 0.0
    for a in D1.areas_by_distance()[::-1]:
        p, s = prof[a], nd.loc[a]
        u = np.linspace(0, 1, max(int(p["d_km"] / 0.03), 2))
        lo, la = o.lon + u * (s.lon - o.lon), o.lat + u * (s.lat - o.lat)
        gz = K.ground(lo, la)
        H = float(p["H"])
        Hmax = max(Hmax, H)
        col = cmap(norm(H))[:3]
        K.curtain(pl, fr.xyz(lo, la, gz + 2.0), fr.xyz(lo, la, np.full_like(u, H)), col, opacity=0.50)
        K.tube(pl, fr.xyz(lo, la, np.full_like(u, H)), 0.020, K.darker(col, 0.85))
        top, bot = fr.xyz(s.lon, s.lat, H), fr.xyz(s.lon, s.lat, float(p["z1"]))
        K.tube(pl, np.vstack([bot, top]), 0.010, K.darker(col, 0.85))
        K.sphere(pl, bot, 0.065, "white", ambient=0.65)
        ends[a] = top
    K.tube(pl, np.vstack([fr.xyz(o.lon, o.lat, float(o.op_alt_m)), fr.xyz(o.lon, o.lat, Hmax)]), 0.014, geo.HUB_DARK)
    hub = fr.xyz(o.lon, o.lat, float(o.op_alt_m))
    K.sphere(pl, hub, 0.10, geo.HUB_DARK, ambient=0.35)
    c = blk.surface.center
    K.set_camera(pl, (c[0] + 0.2, c[1] + 0.6, 0.4), azim=-22, elev=33, scale=5.4)
    shot = K.render(pl, keep=(10, 0, 0, 0))
    fig, ax, pal = K.canvas(shot, "q1")
    for a, P_ in ends.items():
        K.label(ax, shot, P_, a, dx=0, dy=4, ha="center", fontsize=7)
    K.label(ax, shot, hub, "O01", dx=-6, dy=-4, ha="right", va="top", fontsize=7.5)
    cax = fig.add_axes([0.03, 0.86, 0.19, 0.02])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      ticks=[250, 350, 450, 550])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7, pad=2)
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("巡航海拔 / m", fontsize=7.5, labelpad=3)
    K.north_arrow(ax, shot, at_frac=(0.95, 0.86))
    K.ve_note(ax)
    stats = {"vertical_exaggeration": K.VE, "cut_extent": [round(v, 4) for v in cut],
             "H_range_m": [round(min(p["H"] for p in prof.values()), 1), round(Hmax, 1)]}
    P.save(fig, "3d", "3D-02_问题一航线三维帘幕", stats=stats)


FIGS = [("3D-01", t3d_01), ("3D-02", t3d_02)]
