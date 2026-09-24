"""问题一 A 组：场景与地形（Q1-01 ~ Q1-07）。"""
from __future__ import annotations

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from common import geo, io
from common import plot as P
from q1 import data as D

# 服务区标签的偏移（经纬度），避免与航线、相邻点重叠；由看图逐个调定
LABEL_OFFSET = {
    "S001": (0.004, -0.0045), "S002": (0.004, 0.003), "S003": (-0.004, 0.004), "S004": (0.004, 0.003),
    "S005": (-0.0045, 0.0035), "S006": (-0.004, -0.005), "S007": (-0.0045, -0.005), "S008": (-0.004, 0.004),
    "S009": (0.0045, -0.0035), "S010": (0.0045, -0.0035), "S011": (-0.0035, -0.0045), "S012": (0.004, 0.003),
    "S013": (0.0045, 0.003), "S014": (0.0045, -0.004), "S015": (-0.0045, 0.004),
}


def q1_01():
    """研究区分层设色晕渲地形 + 推荐方案直达航线（线色 = 巡航海拔，线宽 = 架次数）；右侧上下两条色条。"""
    fig, ax, pal = P.figure("q1", (160, 132))
    ext = geo.basemap(ax)
    nd = D.nodes()
    arcs = D.out_arcs()
    plan = io.q1_table("q1_plan_mixed_lex.csv").groupby("areas").size()
    o = nd.loc["O01"]
    cmap = LinearSegmentedColormap.from_list("route", pal.seq[95:])
    norm = Normalize(vmin=250, vmax=600)
    for a in D.areas_by_distance()[::-1]:
        s = nd.loc[a]
        k = int(plan.get(a, 0))
        lw = 1.3 if k == 1 else 2.6
        ax.plot([o.lon, s.lon], [o.lat, s.lat], color="white", lw=lw + 1.4, solid_capstyle="round", zorder=5)
        ax.plot([o.lon, s.lon], [o.lat, s.lat], color=cmap(norm(arcs.loc[a, "cruise_alt_m"])), lw=lw,
                solid_capstyle="round", zorder=5.1)
        ax.plot(arcs.loc[a, "ctrl_lon"], arcs.loc[a, "ctrl_lat"], ls="", marker="^", ms=4.2, mfc="#4A443C",
                mec="white", mew=0.5, zorder=5.3)
    w = D.boxes().groupby("area_id").weight_kg.sum()
    for a in nd.index[1:]:
        s = nd.loc[a]
        ms = 3.2 + 0.055 * w[a]
        ax.plot(s.lon, s.lat, ls="", marker="o", ms=ms, mfc="white", mec="#2F2F2F", mew=0.9, zorder=6)
        dx, dy = LABEL_OFFSET[a]
        ax.text(s.lon + dx, s.lat + dy, a, fontsize=7.5, ha="left" if dx > 0 else "right", va="center",
                zorder=7, path_effects=geo.HALO)
    ax.plot(o.lon, o.lat, ls="", marker="*", ms=13, mfc=pal.fill["ours"], mec="#3A3A3A", mew=0.7, zorder=7)
    ax.text(o.lon + 0.004, o.lat - 0.005, "O01 调度中心 / G01", fontsize=7.5, ha="left", va="top", zorder=7,
            path_effects=geo.HALO)
    geo.lonlat_ticks(ax, step=0.05)
    ax.tick_params(labelsize=7.5)
    geo.scale_bar(ax, km=4, loc=(0.795, 0.035))
    geo.north_arrow(ax, loc=(0.955, 0.86))
    handles = [
        Line2D([], [], ls="", marker="*", ms=10, mfc=pal.fill["ours"], mec="#3A3A3A", mew=0.7, label="调度中心 O01"),
        Line2D([], [], ls="", marker="o", ms=3.2 + 0.055 * 25, mfc="white", mec="#2F2F2F", mew=0.9,
               label="服务区（面积表示需求）"),
        Line2D([], [], ls="", marker="^", ms=4.2, mfc="#4A443C", mec="white", mew=0.5, label="航线最高地形像元"),
        Line2D([], [], color=cmap(0.6), lw=1.3, label="推荐方案 1 架次"),
        Line2D([], [], color=cmap(0.6), lw=2.6, label="推荐方案 2 架次"),
        Line2D([], [], color=geo.BOUNDARY, lw=1.0, label="镇龙乡边界"),
        Line2D([], [], color=geo.WATER_LINE, lw=0.8, label="河流"),
        Line2D([], [], color=geo.ROAD_MAJOR, lw=0.75, label="主要道路"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7, borderpad=0.45, labelspacing=0.36, handlelength=1.8,
              framealpha=0.92)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    geo.side_colorbars(fig, ax, [(sm, [250, 350, 450, 550], "航线巡航海拔 / m"),
                                 (geo.elevation_mappable(), [100, 300, 500, 700], "地面高程 / m")],
                       top=0.94, bottom=0.06, gap=0.12)
    stats = {"extent": [round(v, 4) for v in ext], "cruise_alt_range_m": [float(arcs.cruise_alt_m.min()),
             float(arcs.cruise_alt_m.max())], "d_range_km": [float(arcs.d_m.min() / 1000), float(arcs.d_m.max() / 1000)],
             "two_sortie_areas": [a for a, k in plan.items() if k == 2]}
    P.save(fig, "q1", "Q1-01_研究区地形与航线图", stats=stats)


def q1_02():
    """15 条 O01→Si 航线的地形与飞行剖面，按距离由近到远自上而下排列。

    各行用同一竖直比例与同一 100 m 基准，行高随该航线的巡航海拔自适应，行与行互不重叠，高低可直接比较。
    """
    fig, ax, pal = P.figure("q1", (160, 176))
    prof = D.profiles()
    order = D.areas_by_distance()                  # 近 → 远，自上而下
    zref, s, gap, head = 100.0, 1 / 330.0, 0.16, 0.10
    xmax = max(p["d_km"] for p in prof.values())
    xr = xmax + 0.45                               # 右侧数字列的位置
    base, cur = {}, 0.0
    for a in order[::-1]:                          # 自下而上累加行高
        base[a] = cur
        cur += (prof[a]["H"] - zref) * s + head + gap
    for i, a in enumerate(order):
        p, b = prof[a], base[a]
        top = b + (p["H"] - zref) * s + head
        if i % 2 == 0:
            ax.axhspan(b - gap / 2, top + gap / 2, color="#F7F5F2", lw=0, zorder=0.5)
        xs = np.c_[p["s_in"], p["s_out"]].ravel()
        y = b + (np.repeat(p["z"], 2) - zref) * s
        ax.fill_between(xs, b, y, color="#E5DFD7", lw=0, zorder=2)
        ax.plot(xs, y, color="#9A9186", lw=0.45, zorder=2.1)
        fx = [0, 0, p["d_km"], p["d_km"]]
        fy = [b + (p["z0"] - zref) * s, b + (p["H"] - zref) * s, b + (p["H"] - zref) * s, b + (p["z1"] - zref) * s]
        ax.plot(fx, fy, color="#5B544C", lw=0.8, zorder=2.3, solid_joinstyle="miter")
        ax.plot(p["ctrl_km"], b + (p["ctrl_z"] - zref) * s, ls="", marker="^", ms=3.4, mfc="#4A443C",
                mec="white", mew=0.4, zorder=2.4)
        ax.text(-0.12, b + 0.04, a, ha="right", va="bottom", fontsize=7.5)
        ax.text(xr, b + 0.04, f"{p['H']:.0f}", ha="right", va="bottom", fontsize=7, color="#3A3A3A")
        ax.text(xr + 0.72, b + 0.04, f"{p['climb']:.0f}", ha="right", va="bottom", fontsize=7, color="#3A3A3A")
    top = cur - gap + 0.12
    ax.text(xr, top, "巡航海拔\n/ m", ha="right", va="bottom", fontsize=7, linespacing=1.1)
    ax.text(xr + 0.72, top, "爬升\n/ m", ha="right", va="bottom", fontsize=7, linespacing=1.1)
    # 竖直比例尺
    x0, y0 = xr + 1.05, 0.05
    ax.plot([x0, x0], [y0, y0 + 200 * s], color="#333333", lw=0.8)
    for yy in (y0, y0 + 200 * s):
        ax.plot([x0 - 0.05, x0 + 0.05], [yy, yy], color="#333333", lw=0.8)
    ax.text(x0 + 0.1, y0 + 100 * s, "200 m", ha="left", va="center", fontsize=7)
    ax.set_xlim(-0.95, x0 + 0.75)
    ax.set_ylim(-gap / 2 - 0.02, top + 0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, xmax)
    ax.set_xlabel("距 O01 的水平距离 / km")
    ax.set_xticks(np.arange(0, 9, 1))
    handles = [Line2D([], [], color="#9A9186", lw=0.6, label="沿线 DEM（经过像元）"),
               Line2D([], [], color="#5B544C", lw=0.8, label="飞行剖面：爬升—巡航—下降"),
               Line2D([], [], ls="", marker="^", ms=4, mfc="#4A443C", mec="white", label="航线最高地形像元")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True)
    stats = {a: {"d_km": round(prof[a]["d_km"], 3), "H_m": round(prof[a]["H"], 1), "climb_m": round(prof[a]["climb"], 1)}
             for a in order}
    P.save(fig, "q1", "Q1-02_航线地形剖面图", stats=stats)


FIGS = [("Q1-01", q1_01), ("Q1-02", q1_02)]
