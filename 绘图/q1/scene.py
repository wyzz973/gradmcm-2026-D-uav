"""问题一 A 组：场景与地形（Q1-01 ~ Q1-07）。"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path

from common import geo, io
from common import plot as P
from q1 import calc_scene as CS
from q1 import data as D
from style import theme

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


# ---------------------------------------------------------------------------
# 公用小件
# ---------------------------------------------------------------------------
def _route_cmap(pal):
    """Q1-01 的航线色图（巡航海拔 250–600 m）；爬升 = 巡航海拔 − O01 作业高度，同一条航线在各图中颜色一致。"""
    return LinearSegmentedColormap.from_list("route", pal.seq[95:]), Normalize(vmin=250, vmax=600)


def _fade_outside(ax, extent, alpha=0.55, zorder=1.4):
    """乡界外叠白色半透明层（数据栅格画在底图之上时，用它把界外同样淡化）。"""
    lo0, lo1, la0, la1 = extent
    outer = [(lo0, la0), (lo1, la0), (lo1, la1), (lo0, la1), (lo0, la0)]
    inner = geo.boundary_xy()[::-1]
    path = Path(np.vstack([outer, inner]), [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY]
                + [Path.MOVETO] + [Path.LINETO] * (len(inner) - 2) + [Path.CLOSEPOLY])
    ax.add_patch(PathPatch(path, fc="white", ec="none", alpha=alpha, zorder=zorder))


def _relief(z, extent, vert_exag=4.0):
    lat0 = 0.5 * (extent[2] + extent[3])
    px = io.scenario().dem.px
    ls = LightSource(azdeg=315, altdeg=40)
    return ls.hillshade(z, vert_exag=vert_exag, dx=px * 111320 * math.cos(math.radians(lat0)), dy=px * 110574)


def _areas_and_depot(ax, pal, labels=True, ms=4.6, fc="white", zorder=6, lim_c=None):
    nd = D.nodes()
    for a in nd.index[1:]:
        s = nd.loc[a]
        lim = lim_c is not None and a in lim_c
        ax.plot(s.lon, s.lat, ls="", marker="o", ms=ms, mfc=pal.fill["C"] if lim else fc,
                mec=pal.line["C"] if lim else "#2F2F2F", mew=0.8, zorder=zorder)
        if labels:
            dx, dy = LABEL_OFFSET[a]
            ax.text(s.lon + dx * 0.8, s.lat + dy * 0.8, a, fontsize=7, ha="left" if dx > 0 else "right",
                    va="center", zorder=zorder + 1, path_effects=geo.HALO)
    o = nd.loc["O01"]
    ax.plot(o.lon, o.lat, ls="", marker="*", ms=12, mfc=pal.fill["ours"], mec="#3A3A3A", mew=0.7, zorder=zorder + 1)


def _lim_c():
    qs = io.q1_table("q1_qstar.csv")
    return set(qs[(qs.type_id == "C") & ~qs.q_star_is_Q].area_id)


# ---------------------------------------------------------------------------
# Q1-03 ~ Q1-07
# ---------------------------------------------------------------------------
def q1_03():
    """极坐标航线概览：方位 = 角度，水平距离 = 半径，点面积 = 需求质量，颜色 = 爬升高度（与 Q1-01 线色同一映射）。"""
    fig, ax, pal = P.figure("q1", (112, 106), projection="polar")
    nd = D.nodes().iloc[1:]
    arcs = D.out_arcs()
    w = D.boxes().groupby("area_id").weight_kg.sum()
    z0 = float(D.nodes().loc["O01", "op_alt_m"])
    cmap, norm_h = _route_cmap(pal)
    norm = Normalize(norm_h.vmin - z0, norm_h.vmax - z0)
    lim_c = _lim_c()
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    th = np.radians(nd.bearing_o01_deg.values)
    r = nd.dist_o01_m.values / 1000
    climb = arcs.loc[nd.index, "climb_m"].values
    size = 8 + 0.95 * w.loc[nd.index].values
    for ti, ri, ci in zip(th, r, climb, strict=True):
        ax.plot([ti, ti], [0, ri], color=cmap(norm(ci)), lw=1.0, zorder=2, solid_capstyle="butt")
    lim = np.array([a in lim_c for a in nd.index])
    ax.scatter(th[lim], r[lim], s=size[lim] * 2.4, fc="none", ec=pal.line["C"], lw=0.9, zorder=3)
    sc = ax.scatter(th, r, s=size, c=climb, cmap=cmap, norm=norm, ec="#2F2F2F", lw=0.6, zorder=4)
    # 标签：默认沿径向向外；与其他航线同方位的几个点改放在侧面（屏幕坐标偏移，单位 pt）
    side = {"S001": 80.0, "S009": 100.0, "S007": 210.0, "S011": 290.0, "S006": 270.0, "S014": 90.0}   # 屏幕方位角
    for a, ti, ri, si in zip(nd.index, th, r, size, strict=True):
        rad = 0.5 * si ** 0.5 * (1.55 if a in lim_c else 1.0) + 2.5          # 点（含外圈）半径 + 间隙，pt
        az = math.radians(side.get(a, math.degrees(ti)))
        ux, uy = math.sin(az), math.cos(az)
        ha = "left" if ux > 0.35 else ("right" if ux < -0.35 else "center")
        va = "bottom" if uy > 0.35 else ("top" if uy < -0.35 else "center")
        ax.annotate(a, (ti, ri), xytext=(rad * ux, rad * uy), textcoords="offset points", fontsize=7, ha=ha,
                    va=va, zorder=5, path_effects=geo.HALO)
    ax.plot(0, 0, ls="", marker="*", ms=11, mfc=pal.fill["ours"], mec="#3A3A3A", mew=0.7, zorder=6)
    ax.set_rlim(0, 9.4)
    ax.set_rticks([2, 4, 6, 8])
    ax.set_yticklabels([f"{v} km" for v in (2, 4, 6, 8)], fontsize=7, color="#6B6B6B")
    ax.set_rlabel_position(202)
    ax.set_thetagrids(range(0, 360, 45), labels=["北", "东北", "东", "东南", "南", "西南", "西", "西北"], fontsize=8)
    ax.grid(color=pal.grid, lw=0.5)
    ax.spines["polar"].set_color("#BDBDBD")
    ax.spines["polar"].set_linewidth(0.6)
    cb = P.colorbar(fig, sc, ax, ticks=[150, 250, 350, 450], label="去程爬升高度 / m", shrink=0.55, pad=0.06)
    cb.ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], ls="", marker="o", ms=(8 + 0.95 * v) ** 0.5, mfc="#D9D9D9", mec="#2F2F2F", mew=0.6,
                      label=(f"需求 {v} kg" if v == 25 else f"{v} kg")) for v in (25, 75, 150)]
    handles += [Line2D([], [], ls="", marker="o", ms=10, mfc="none", mec=pal.line["C"], mew=0.9,
                       label="C 型受能量限制"),
                Line2D([], [], ls="", marker="*", ms=9, mfc=pal.fill["ours"], mec="#3A3A3A", mew=0.7, label="调度中心 O01")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=5, center=True, fontsize=7,
                 pad=0.14, handlelength=2.0, handletextpad=0.4, columnspacing=1.0)
    stats = {"bearing_deg": nd.bearing_o01_deg.round(1).to_dict(), "d_km": (nd.dist_o01_m / 1000).round(3).to_dict(),
             "climb_m": arcs.loc[nd.index, "climb_m"].round(1).to_dict(), "demand_kg": w.loc[nd.index].to_dict(),
             "limited_C": sorted(lim_c),
             "sector_NNE_0_30deg": nd[(nd.bearing_o01_deg < 30) | (nd.bearing_o01_deg > 330)].index.tolist()}
    P.save(fig, "q1", "Q1-03_极坐标航线概览", stats=stats)


def q1_04():
    """所需巡航海拔场：每个像元作为假想目的地时，O01→该像元直线的最高 DEM + 50 m（与晕渲相乘）。"""
    fig, ax, pal = P.figure("q1", (160, 132))
    cf = CS.cruise_field()
    ext = geo.study_extent()
    H, z = cf["H"], cf["z"]
    cmap = LinearSegmentedColormap.from_list("need", pal.seq[20:])
    norm = Normalize(250, 650)
    shade = _relief(z, cf["extent"])
    rgb = np.clip(cmap(norm(H))[..., :3] * (0.74 + 0.32 * shade[..., None] ** 1.15), 0, 1)
    im = ax.imshow(rgb, extent=tuple(cf["extent"]), origin="upper", interpolation="bilinear", zorder=0,
                   rasterized=True)
    im.set_gid("basemap")                     # 图例放在乡界外的淡化角落，不算遮挡数据
    _fade_outside(ax, cf["extent"], alpha=0.55)
    geo.draw_water(ax, zorder=1.5)
    geo.draw_boundary(ax)
    nd = D.nodes()
    o = nd.loc["O01"]
    for a in nd.index[1:]:
        s = nd.loc[a]
        ax.plot([o.lon, s.lon], [o.lat, s.lat], color="#2F2F2F", lw=0.6, alpha=0.75, zorder=5)
    _areas_and_depot(ax, pal, labels=True, ms=4.2)
    geo.geo_aspect(ax, ext)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    geo.lonlat_ticks(ax, step=0.05)
    ax.tick_params(labelsize=7.5)
    geo.scale_bar(ax, km=4, loc=(0.795, 0.035))
    geo.north_arrow(ax, loc=(0.955, 0.86))
    sm = ScalarMappable(norm=norm, cmap=cmap)
    P.colorbar(fig, sm, ax, ticks=[250, 350, 450, 550, 650], label="所需巡航海拔 / m", shrink=0.62,
               extend="both")
    handles = [Line2D([], [], ls="", marker="*", ms=10, mfc=pal.fill["ours"], mec="#3A3A3A", mew=0.7, label="调度中心 O01"),
               Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="#2F2F2F", mew=0.8, label="服务区"),
               Line2D([], [], color="#2F2F2F", lw=0.6, label="直达航线")]
    ax.legend(handles=handles, loc="upper left", fontsize=7, borderpad=0.45, labelspacing=0.36, handlelength=1.8,
              framealpha=0.92)
    inside = _inside_mask(cf)
    Hin = H[inside]
    dem = io.scenario().dem
    arcs = D.out_arcs()
    at_nodes = {}
    for a in arcs.index:
        n = nd.loc[a]
        rr = int((cf["extent"][3] - n.lat) / dem.px)
        cc = int((n.lon - cf["extent"][0]) / dem.px)
        at_nodes[a] = round(float(H[rr, cc] - arcs.loc[a, "cruise_alt_m"]), 2)
    stats = {"H_inside_m": [round(float(Hin.min()), 1), round(float(np.median(Hin)), 1), round(float(Hin.max()), 1)],
             "share_inside_above_500m": round(float((Hin > 500).mean()), 3),
             "share_inside_below_400m": round(float((Hin < 400).mean()), 3),
             "ray_vs_kernel_maxdem_diff_m": dict(zip(cf["check_areas"].tolist(), cf["check_diff_m"].tolist(),
                                                     strict=True)),
             "field_at_node_pixel_minus_arc_H_m": at_nodes, "rays": 8192, "step_px": 0.25}
    P.save(fig, "q1", "Q1-04_所需巡航海拔场", stats=stats)


def _inside_mask(cf):
    from matplotlib.path import Path as MPath
    b = MPath(geo.boundary_xy())
    pts = np.c_[cf["lon"].ravel(), cf["lat"].ravel()]
    return b.contains_points(pts).reshape(cf["lon"].shape)


def q1_05():
    """可达载荷地图：C 型最大安全载荷场（载荷缺口填色）+ 三型满载边界 + 一箱饮用水可达边界。"""
    fig, ax, pal = P.figure("q1", (160, 146))
    ext = geo.basemap(ax, tint="warm", roads=False, settlements=False, fade_outside=0)
    cf = CS.cruise_field()
    lon, lat = cf["lon"], cf["lat"]
    qC, mC = CS.payload_field("C")
    deficit = np.where(np.isfinite(qC), 80 - qC, np.nan)
    cmap = LinearSegmentedColormap.from_list("warm", pal.extra["seq_warm"])
    cf_ = ax.contourf(lon, lat, np.where(deficit > 0.05, deficit, np.nan), levels=np.linspace(0, 80, 41), cmap=cmap,
                      alpha=0.82, zorder=1)
    cf_.set_rasterized(True)
    ax.contourf(lon, lat, mC, levels=[0, 50], colors=[pal.fill["infeasible"]], alpha=0.9, zorder=1.05)
    ax.contourf(lon, lat, mC, levels=[0, 50], colors="none", hatches=["////"], zorder=1.06)
    ax.contour(lon, lat, mC, levels=[0], colors="#3F3F3F", linewidths=0.8, zorder=1.3)
    water = D.boxes().query("kind == 'WAT'").weight_kg.iloc[0]
    ax.contour(lon, lat, np.nan_to_num(qC, nan=0.0), levels=[water], colors="#3F3F3F", linewidths=0.8,
               linestyles=[(0, (1.2, 1.3))], zorder=1.3)
    cs = ax.contour(lon, lat, np.nan_to_num(qC, nan=0.0), levels=[40, 60], colors="#6B645C", linewidths=0.5,
                    linestyles=[(0, (4, 3))], zorder=1.25)
    ax.clabel(cs, fmt=lambda v: f"{v:.0f} kg", fontsize=6.3, inline=True, inline_spacing=1.5)
    styles = {"A": (0, (1.2, 1.4)), "B": (0, (5, 2)), "C": "-"}
    reach = {}
    for t in D.TYPES:
        qt, _ = CS.payload_field(t)
        Q = float(D.types().loc[t, "max_payload_kg"])
        ax.contour(lon, lat, np.nan_to_num(qt, nan=0.0), levels=[Q - 1e-3], colors=[pal.line[t]], linewidths=1.2,
                   linestyles=[styles[t]], zorder=1.4)
        reach[t] = qt
    _fade_outside(ax, cf["extent"], alpha=0.55, zorder=1.45)
    geo.draw_water(ax, zorder=1.5)
    geo.draw_boundary(ax)
    lim_c = _lim_c()
    _areas_and_depot(ax, pal, labels=True, ms=4.6, lim_c=lim_c)
    geo.geo_aspect(ax, ext)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    geo.lonlat_ticks(ax, step=0.05)
    ax.tick_params(labelsize=7.5)
    geo.scale_bar(ax, km=4, loc=(0.795, 0.035))
    geo.north_arrow(ax, loc=(0.955, 0.86))
    P.colorbar(fig, cf_, ax, ticks=[0, 20, 40, 60, 80], label="C 型载荷缺口 / kg", shrink=0.62)
    handles = [Line2D([], [], color=pal.line[t], lw=1.2, ls=styles[t], label=f"{t} 型满载边界") for t in D.TYPES]
    handles += [Line2D([], [], color="#6B645C", lw=0.6, ls=(0, (4, 3)), label="C 型载荷等值线"),
                Line2D([], [], color="#3F3F3F", lw=0.8, ls=(0, (1.2, 1.3)), label=f"C 型一箱饮用水（{water:.0f} kg）边界"),
                Line2D([], [], color="#3F3F3F", lw=0.8, label="C 型空载可达边界"),
                Patch(fc=pal.fill["infeasible"], ec=pal.line["infeasible"], hatch="////", lw=0.4, label="空载也无法往返"),
                Line2D([], [], ls="", marker="o", ms=4.6, mfc=pal.fill["C"], mec=pal.line["C"], label="服务区（C 型受能量限制）"),
                Line2D([], [], ls="", marker="*", ms=9, mfc=pal.fill["ours"], mec="#3A3A3A", mew=0.7, label="调度中心 O01")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True, fontsize=7,
                 handlelength=2.0, columnspacing=1.2)
    inside = _inside_mask(cf)
    qi = qC[inside]
    share = lambda m: round(float(m.mean()), 3)  # noqa: E731
    stats = {"inside_share_C_full": share(np.nan_to_num(qi, nan=-1) >= 80 - 1e-3),
             "inside_share_C_limited": share(np.isfinite(qi) & (qi < 80 - 1e-3)),
             "inside_share_C_one_water_box": share(np.nan_to_num(qi, nan=-1) >= water),
             "inside_share_C_unreachable": share(~np.isfinite(qi)),
             "inside_share_full": {t: share(np.nan_to_num(reach[t][inside], nan=-1) >=
                                            float(D.types().loc[t, "max_payload_kg"]) - 1e-3) for t in D.TYPES},
             "water_box_kg": float(water), "limited_C": sorted(lim_c)}
    P.save(fig, "q1", "Q1-05_可达载荷地图", stats=stats)


def q1_06():
    """字形地图：服务区密集区放大，每区一个迷你华夫格（一格一箱，颜色 = 物资），格块中心即服务区位置。"""
    ext = (109.150, 109.302, 22.990, 23.094)
    fig, ax, pal = P.figure("q1", (160, 118))
    geo.basemap(ax, extent=ext, tint="hypso", fade_outside=0.55, settlements=False)
    nd = D.nodes()
    bx = D.boxes()
    lat0 = 0.5 * (ext[2] + ext[3])
    kx, ky = 1 / (111.32 * math.cos(math.radians(lat0))), 1 / 110.57       # km → 度
    cell, gap = 0.19, 0.045                                                 # 格边长、间隙（km）
    o = nd.loc["O01"]
    for a in nd.index[1:]:
        s = nd.loc[a]
        ax.plot([o.lon, s.lon], [o.lat, s.lat], color="#8C8478", lw=0.5, alpha=0.8, zorder=3)
    for a in nd.index[1:]:
        s = nd.loc[a]
        kinds = [k for k in D.KINDS for _ in range(int((bx.area_id.eq(a) & bx.kind.eq(k)).sum()))]
        n = len(kinds)
        ncol = 5 if n > 12 else (4 if n > 6 else 3)
        nrow = math.ceil(n / ncol)
        W = ncol * cell + (ncol - 1) * gap
        Hh = nrow * cell + (nrow - 1) * gap
        pad = 0.07
        x0 = s.lon - (W / 2) * kx
        y0 = s.lat + (Hh / 2) * ky
        ax.add_patch(FancyBboxPatch((x0 - pad * kx, y0 - (Hh + pad) * ky), (W + 2 * pad) * kx, (Hh + 2 * pad) * ky,
                                    boxstyle="round,pad=0,rounding_size=0.0006", fc="white", ec="#8C8478", lw=0.4,
                                    alpha=0.95, zorder=5))
        for i, k in enumerate(kinds):
            rr, cc = divmod(i, ncol)
            ax.add_patch(Rectangle((x0 + cc * (cell + gap) * kx, y0 - (rr * (cell + gap) + cell) * ky), cell * kx,
                                   cell * ky, fc=pal.fill[k], ec=pal.line[k], lw=0.35, zorder=6))
        ax.text(s.lon, y0 + (pad + 0.06) * ky, a, ha="center", va="bottom", fontsize=7, zorder=7,
                path_effects=geo.HALO)
    ax.plot(o.lon, o.lat, ls="", marker="*", ms=12, mfc=pal.fill["ours"], mec="#3A3A3A", mew=0.7, zorder=7)
    ax.text(o.lon + 0.003, o.lat - 0.0035, "O01", fontsize=7, ha="left", va="top", zorder=7, path_effects=geo.HALO)
    geo.lonlat_ticks(ax, step=0.05)
    ax.tick_params(labelsize=7.5)
    geo.scale_bar(ax, km=2, loc=(0.80, 0.045))
    geo.north_arrow(ax, loc=(0.955, 0.84))
    handles = [Patch(fc=pal.fill[k], ec=pal.line[k], lw=0.4, label=D.KIND_CN[k]) for k in D.KINDS]
    P.legend_top(ax, handles=handles, labels=[f"{h.get_label()}" for h in handles], ncol=4, center=True, fontsize=7.5,
                 title="一格 = 一箱", title_fontsize=7.5, handlelength=1.2, columnspacing=1.4)
    cnt = bx.groupby(["area_id", "kind"]).size().unstack(fill_value=0)
    stats = {"boxes_per_area": bx.groupby("area_id").size().to_dict(),
             "kind_totals": bx.groupby("kind").size().to_dict(),
             "areas_without_HYG": cnt.index[cnt.get("HYG", 0) == 0].tolist()}
    P.save(fig, "q1", "Q1-06_需求字形地图", stats=stats)


def q1_07():
    """三维帘幕图：DEM 曲面上沿每条航线立竖直帘幕，下缘为沿线地形、上缘为巡航海拔（竖直夸大 3 倍）。"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    pal = theme.use("q1")
    fig = plt.figure(figsize=(160 * P.MM, 80 * P.MM))
    ax = fig.add_axes([-0.07, -0.30, 1.0, 1.70], projection="3d", computed_zorder=False)   # 裁去三维框上下的空白
    nd = D.nodes()
    o = nd.loc["O01"]
    ext = (109.150, 109.305, 22.985, 23.100)
    z, zext = geo.dem_crop(ext)
    step = 3
    z = z[::step, ::step].astype(float)
    ny, nx = z.shape
    lons = np.linspace(zext[0], zext[1], nx)
    lats = np.linspace(zext[3], zext[2], ny)
    kx, ky = 111.32 * math.cos(math.radians(o.lat)), 110.57
    X, Y = np.meshgrid((lons - o.lon) * kx, (lats - o.lat) * ky)
    shade = LightSource(azdeg=315, altdeg=40).hillshade(z, vert_exag=3.0, dx=step * 30.0, dy=step * 30.0)
    tint = geo.HYPSO(np.clip((z - geo.ELEV_RANGE[0]) / (geo.ELEV_RANGE[1] - geo.ELEV_RANGE[0]), 0, 1))[..., :3]
    rgb = np.clip(tint * (0.60 + 0.46 * shade[..., None] ** 1.15), 0, 1)
    surf = ax.plot_surface(X, Y, z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
                           zorder=1)
    surf.set_rasterized(True)
    cmap, norm = _route_cmap(pal)
    prof = D.profiles()
    arcs = D.out_arcs()
    for a in D.areas_by_distance()[::-1]:
        p = prof[a]
        s = nd.loc[a]
        ux, uy = (s.lon - o.lon) * kx / p["d_km"], (s.lat - o.lat) * ky / p["d_km"]
        xs = np.c_[p["s_in"], p["s_out"]].ravel()
        zs = np.repeat(p["z"], 2)
        top = np.full_like(xs, p["H"])
        verts = [list(zip(xs * ux, xs * uy, zs, strict=True)) + list(zip(xs[::-1] * ux, xs[::-1] * uy, top[::-1],
                                                                          strict=True))]
        col = cmap(norm(arcs.loc[a, "cruise_alt_m"]))
        ax.add_collection3d(Poly3DCollection(verts, fc=(*col[:3], 0.55), ec="none", zorder=3))
        ax.plot([0, xs[-1] * ux], [0, xs[-1] * uy], [p["H"], p["H"]], color=col, lw=1.0, zorder=4)
        ax.plot([0, 0], [0, 0], [p["z0"], p["H"]], color=col, lw=0.6, zorder=4)
        ax.plot([xs[-1] * ux] * 2, [xs[-1] * uy] * 2, [p["z1"], p["H"]], color=col, lw=0.6, zorder=4)
        ax.scatter([xs[-1] * ux], [xs[-1] * uy], [p["z1"]], s=10, c="white", edgecolors="#2F2F2F", linewidths=0.6,
                   depthshade=False, zorder=5)
        dxl = 0.9 if a == "S014" else 0.0                                   # S014 标签右移，避开 S010 的点
        ax.text(xs[-1] * ux + dxl, xs[-1] * uy, p["H"] + 45, a, fontsize=6.3, ha="center", va="bottom", zorder=6)
    ax.scatter([0], [0], [o.op_alt_m], s=70, marker="*", c=pal.fill["ours"], edgecolors="#3A3A3A", linewidths=0.6,
               depthshade=False, zorder=6)
    elev, azim, vex = 32, -60, 3.0
    ax.set_box_aspect((np.ptp(X), np.ptp(Y), vex * np.ptp(z) / 1000), zoom=1.0)
    ax.view_init(elev=elev, azim=azim)
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.line.set_color("#9A9A9A")
        axis.line.set_linewidth(0.5)
    ax.zaxis.line.set_linewidth(0)                  # 竖直方向夸大 3 倍，不画海拔轴，高度由帘幕颜色读出
    ax.set_zticks([])
    ax.tick_params(labelsize=6.5, pad=-1)
    ax.set_xticks([-8, -4, 0, 4, 8])
    ax.set_yticks([-2, 2, 6, 10])
    ax.set_xlabel("东西向 / km", fontsize=7.5, labelpad=2)
    ax.set_ylabel("南北向 / km", fontsize=7.5, labelpad=2)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.905, 0.20, 0.016, 0.58])
    cb = fig.colorbar(sm, cax=cax, ticks=[250, 350, 450, 550])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=7)
    cb.set_label("帘幕颜色：巡航海拔 / m", fontsize=7.5)
    stats = {"vertical_exaggeration": vex, "view": {"elev": elev, "azim": azim},
             "H_range_m": [float(arcs.cruise_alt_m.min()), float(arcs.cruise_alt_m.max())]}
    P.save(fig, "q1", "Q1-07_三维航线帘幕图", stats=stats, tight=False)


FIGS = [("Q1-01", q1_01), ("Q1-02", q1_02), ("Q1-03", q1_03), ("Q1-04", q1_04), ("Q1-05", q1_05),
        ("Q1-06", q1_06), ("Q1-07", q1_07)]
