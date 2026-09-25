"""三维组 C：问题三中继通信三维图（3D-04）。"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from common import geo
from common import plot as P
from q3 import calc_b as B
from q3 import data as D
from scene3d import core as K

W_PX = 1890
STATIONS = ["W", "E", "N"]
LANE = {"W": -0.035, "E": 0.0, "N": 0.035}     # 中继段的横向错开量（km）


def _gateway_xyz(fr):
    from q3 import calc_a as A
    g = A.gateway()
    return fr.xyz(g[0], g[1], g[2])


def _station_marks(pl, fr, pal, g_xyz, r: float = 0.13):
    """中继站：悬停点球、竖直虚线落到地面、回传链路（视距实线、非视距虚线）。返回 {站: 悬停点世界坐标}。"""
    st = D.stations()
    out = {}
    for sid, r_ in st.iterrows():
        p = fr.xyz(r_.lon, r_.lat, r_.hover_alt_m)
        g0 = fr.xyz(r_.lon, r_.lat, r_.ground_m)
        K.dashed(pl, np.vstack([g0, p]), 0.010, pal.line[sid], dash=0.07, gap=0.05)
        seg = np.vstack([p, g_xyz])
        if bool(r_.backhaul_visible):
            K.tube(pl, seg, 0.016, pal.line[sid])
        else:
            K.dashed(pl, seg, 0.016, pal.line[sid], dash=0.22, gap=0.14)
        K.sphere(pl, p, r, pal.fill[sid], ambient=0.55)
        out[sid] = p
    return out


def _mast(pl, fr, g_xyz, color=geo.HUB_DARK):
    """G01 天线：从地面到天线高度的细杆 + 顶端小球。"""
    o = geo.nodes_table().loc["O01"]
    base = fr.xyz(o.lon, o.lat, float(K.ground(o.lon, o.lat)))
    top = np.asarray(g_xyz, float) + np.array([0, 0, 0.10])        # 天线杆画得略高，醒目
    K.tube(pl, np.vstack([base, top]), 0.016, color)
    K.sphere(pl, g_xyz, 0.075, color, ambient=0.35)
    return top


def t3d_04():
    """问题三中继通信三维图：25 个运输架次的实际三维航迹（爬升、巡航、下降、投送），按保障方式着色——
    细深灰 = 与 G01 直连，粗彩色 = 由该站中继；三个中继站按悬停海拔画出，竖直虚线落到地面，
    回传链路连到 G01（视距实线、非视距虚线）。地形块按全部节点外接矩形裁切。"""
    fr = K.frame()
    pal = K.theme.use("q3")
    sol = D.solution("main")
    comm = D.comm()
    st = D.stations()
    nd = geo.nodes_table()
    cut = K.extent_of(np.r_[nd.lon, st.lon], np.r_[nd.lat, st.lat], pad_km=1.0)
    blk = K.terrain_block(cut=cut)
    pl = K.plotter(W_PX, 1250)
    K.add_block(pl, blk)
    by_id = {x.sortie_id: x for x in sol.sorties}
    n_rel = {s: 0.0 for s in STATIONS}
    for sid, g in comm.groupby("sortie_id"):
        so = by_id[sid]
        tk = B.track(so, so.takeoff_s, so.return_s, step_s=3.0)
        P3 = fr.xyz(tk.lon.values, tk.lat.values, tk.alt.values)
        K.tube(pl, P3, 0.011, "#5E574E", ambient=0.5)
        for c in g.itertuples():
            if c.mode_key == "direct":
                continue
            m = (tk.t.values >= c.t0_s - 1e-6) & (tk.t.values <= c.t1_s + 1e-6)
            if m.sum() >= 2:                # 同一航段由不同站中继时，按站横向错开，避免管线重合闪烁
                K.tube(pl, K.offset_xy(P3[m], LANE[c.mode_key]), 0.030, pal.fill[c.mode_key], ambient=0.55)
                n_rel[c.mode_key] += c.dur_s
    areas = nd[nd.index.str.startswith("S")]
    for _, r in areas.iterrows():
        K.sphere(pl, fr.xyz(r.lon, r.lat, r.op_alt_m), 0.06, "white", ambient=0.65)
    g_xyz = _gateway_xyz(fr)
    hov = _station_marks(pl, fr, pal, g_xyz)
    top = _mast(pl, fr, g_xyz)
    c = blk.surface.center
    K.set_camera(pl, (c[0] + 0.2, c[1] + 0.5, 0.5), azim=-22, elev=34, scale=5.6)
    shot = K.render(pl, keep=(40, 0, 0, 0))
    fig, ax, pal = K.canvas(shot, "q3")
    for sid, p in hov.items():
        K.label(ax, shot, p, pal.extra["station_cn"][sid], dx=7, dy=3, fontsize=7.5, color=pal.line[sid])
    K.label(ax, shot, top, "G01", dx=-6, dy=2, ha="right", fontsize=7.5)
    for a, r in areas.iterrows():
        K.label(ax, shot, fr.xyz(r.lon, r.lat, r.op_alt_m), a, dx=3, dy=-3, va="top", fontsize=6.5)
    hs = [Line2D([], [], color="#5E574E", lw=0.8, label="直连")]
    hs += [Line2D([], [], color=pal.fill[s], lw=2.6, label=D.MODE_CN[s]) for s in STATIONS]
    hs += [Line2D([], [], color="#6B6B6B", lw=1.0, label="回传（视距）"),
           Line2D([], [], color="#6B6B6B", lw=1.0, ls=(0, (3, 2)), label="回传（非视距）"),
           Line2D([], [], ls="", marker="o", ms=6, mfc="#B9B2A8", mec="#8C857C", mew=0.5, label="中继悬停点"),
           Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="#6B645B", mew=0.6, label="服务区")]
    ax.legend(handles=hs, loc="upper left", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.0, 1.0),
              columnspacing=1.2, handlelength=1.8)
    K.north_arrow(ax, shot, at_frac=(0.95, 0.86))
    K.ve_note(ax)
    stats = {"vertical_exaggeration": K.VE, "n_sorties": int(comm.sortie_id.nunique()),
             "relay_s_by_station": {k: round(v, 1) for k, v in n_rel.items()},
             "backhaul_visible": {s: bool(st.loc[s, "backhaul_visible"]) for s in STATIONS}}
    P.save(fig, "3d", "3D-04_问题三中继通信三维图", stats=stats)



FIGS = [("3D-04", t3d_04)]
