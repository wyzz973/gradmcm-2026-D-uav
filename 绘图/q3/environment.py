"""问题三 A 组：通信环境（地形、视距、链路），Q3-01 ~ Q3-08。

链路按附录 3 的自由空间损耗计算，遮挡时加 10 dB；视距用 DEM（含植被的 DSM）平顶柱模型判定，偏保守。
没有实测信号数据，图中的覆盖与余量都是按链路预算模型计算的结果。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import geo
from common import plot as P
from q3 import calc_a as A
from q3 import draw_a as DA

MAP_SIZE = (160, 132)
Q301_AREA_OFF = {"S006": (0.0035, 0.0042)}      # Q3-01 的服务区标签偏移（S006 旁等值线密集）


# ---------------------------------------------------------------------------
# Q3-01 G01 最低可见高度场
# ---------------------------------------------------------------------------
def q3_01():
    """颜色 = 与 G01 保持视距所需的最低离地高度（MVA − 地面），100 / 200 / 300 m 等值线；3.96 km 圈为遮挡时直连的距离上限。"""
    from scipy.ndimage import gaussian_filter

    fig, ax, pal = P.figure("q3", MAP_SIZE)
    gd = A.grid()
    f = A.direct_field()
    ext = geo.study_extent()
    # 色图上限收在 600 m（其上统一为最深色），让 0–300 m（中继悬停上限以内）承担主要的颜色变化；
    # 远处高于 600 m 的扇形"阴影"（山脊背后所需高度随距离线性增大，边界是过 G01 的射线）因此不再显出条纹。
    cmap = LinearSegmentedColormap.from_list("warm", pal.extra["seq_warm"][:150])
    vmax = 600.0
    norm = Normalize(0, vmax)
    shade = DA.relief(gd["z"], gd["extent"])
    rgb = DA.shaded_rgb(cmap(norm(f["need_agl"])), shade)
    im = ax.imshow(rgb, extent=gd["extent"], origin="upper", interpolation="bilinear", zorder=0, rasterized=True)
    im.set_gid("basemap")
    DA.fade_outside(ax, gd["extent"], alpha=0.55)
    geo.draw_water(ax, zorder=1.5)
    geo.draw_boundary(ax)
    # 等值线只为易读，在 2 像元高斯平滑后的场上绘制（颜色仍为逐像元精确值）
    sm_f = gaussian_filter(f["need_agl"], 2.0)
    styles = {100: ("#5E574E", 0.5, (0, (1, 1.2))), 200: ("#4A443C", 0.6, (0, (3.5, 1.8))), 300: ("#2A2622", 0.95, "-")}
    for lv, (c, lw, ls) in styles.items():
        ax.contour(gd["lon"], gd["lat"], sm_f, levels=[lv], colors=[c], linewidths=[lw], linestyles=[ls], zorder=2)
    g = A.gateway()
    d_obs = A.specs()["direct"]["d_obs"]
    lo, la = DA.circle_lonlat(g[0], g[1], d_obs)
    ax.plot(lo, la, color="#1F1F1F", lw=1.0, ls=(0, (4, 1.6, 1, 1.6)), zorder=4)
    DA.areas(ax, ms=4.6, offsets=Q301_AREA_OFF)
    DA.hub(ax, label="G01")
    DA.finish_map(ax, ext)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    P.colorbar(fig, sm, ax, ticks=[0, 100, 200, 300, 400, 500, 600], label="与 G01 通视所需的离地高度 / m",
               shrink=0.62, extend="max")
    handles = [DA.h_hub(label="网关 G01"), DA.h_need(), DA.h_direct()]
    handles += [Line2D([], [], color=c, lw=lw, ls=ls, label=f"{lv} m 等值线" + ("（悬停上限）" if lv == 300 else ""))
                for lv, (c, lw, ls) in styles.items()]
    handles += [Line2D([], [], color="#1F1F1F", lw=1.0, ls=(0, (4, 1.6, 1, 1.6)),
                       label=f"遮挡时直连上限 {d_obs / 1000:.2f} km")]
    DA.map_legend(ax, handles, loc="upper left")
    ins = gd["inside"]
    na = f["need_agl"][ins]
    ang = A.area_angles()
    stats = {"need_agl_inside_m": {"p10": round(float(np.percentile(na, 10)), 1),
                                   "median": round(float(np.median(na)), 1),
                                   "p90": round(float(np.percentile(na, 90)), 1), "max": round(float(na.max()), 1)},
             "share_inside_le_100m": round(float((na <= 100).mean()), 3),
             "share_inside_le_300m": round(float((na <= 300).mean()), 3),
             "share_inside_gt_300m": round(float((na > 300).mean()), 3),
             "area_mva_minus_cruise_m": (ang.mva_m - ang.H_m).round(1).to_dict(),
             "area_need_agl_at_node_m": {a: round(float(A.field_at(f["need_agl"], *geo.nodes_table().loc[a, ["lon", "lat"]])), 1)
                                         for a in ang.index},
             "d_obs_direct_km": round(d_obs / 1000, 3), "grid": "全分辨率 730×855 像元中心", **A.field_check()}
    P.save(fig, "q3", "Q3-01_G01最低可见高度场", stats=stats)


# ---------------------------------------------------------------------------
# Q3-02 直连余量地图
# ---------------------------------------------------------------------------
def _blind_tails():
    """12 条直达航线巡航段的盲区尾段 [s0, s1]（m）与航线长度。"""
    import json
    a = A.D.comm_table("direct_arcs.csv")
    cru = a[(a.i == "O01") & (a.phase == "cruise")].set_index("j")
    return {j: (json.loads(r.blind), float(r.d_m)) for j, r in cru.iterrows()}


def q3_02():
    """颜色 = 直连余量（122 dB − 路径损耗），运输机高度取所需巡航海拔场 H(p)；粗线 = 0 dB 等值线，航线尾段 = 盲区。"""
    from matplotlib.colors import TwoSlopeNorm
    from scipy.ndimage import gaussian_filter

    fig, ax, pal = P.figure("q3", MAP_SIZE)
    gd = A.grid()
    f = A.direct_field()
    ext = geo.study_extent()
    cmap = pal.cmap_div().reversed()                      # 余量为负（盲区）偏暖、为正偏冷
    norm = TwoSlopeNorm(vmin=-20.0, vcenter=0.0, vmax=20.0)     # 对称 ±20 dB：负余量（−11 dB 以内）只占色图浅段
    shade = DA.relief(gd["z"], gd["extent"])
    rgb = DA.shaded_rgb(cmap(norm(np.clip(f["margin"], -20, 20))), shade)
    im = ax.imshow(rgb, extent=gd["extent"], origin="upper", interpolation="bilinear", zorder=0, rasterized=True)
    im.set_gid("basemap")
    DA.fade_outside(ax, gd["extent"], alpha=0.55)
    geo.draw_water(ax, zorder=1.5)
    geo.draw_boundary(ax)
    ax.contour(gd["lon"], gd["lat"], gaussian_filter(f["margin"], 1.0), levels=[0.0], colors=["#2A2622"],
               linewidths=[1.0], zorder=2)
    nd = geo.nodes_table()
    o = nd.loc["O01"]
    tail_c = pal.extra["seq_warm"][-1]
    for a, (bl, d) in _blind_tails().items():
        s = nd.loc[a]
        ax.plot([o.lon, s.lon], [o.lat, s.lat], color="#2F2F2F", lw=0.7, alpha=0.85, zorder=5, solid_capstyle="round")
        for x0, x1 in bl:
            u0, u1 = x0 / d, x1 / d
            xs = [o.lon + u0 * (s.lon - o.lon), o.lon + u1 * (s.lon - o.lon)]
            ys = [o.lat + u0 * (s.lat - o.lat), o.lat + u1 * (s.lat - o.lat)]
            ax.plot(xs, ys, color="white", lw=3.4, zorder=5.2, solid_capstyle="butt")
            ax.plot(xs, ys, color=tail_c, lw=2.1, zorder=5.3, solid_capstyle="butt")
    DA.areas(ax, ms=4.6, offsets={"S006": (-0.0035, 0.0042)})
    DA.hub(ax, label="G01")
    DA.finish_map(ax, ext)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = P.colorbar(fig, sm, ax, ticks=[-20, -10, 0, 10, 20], label="直连余量 / dB", shrink=0.62, extend="max")
    cb.ax.set_yticklabels(["−20", "−10", "0", "10", "20"])
    handles = [DA.h_hub(label="网关 G01"), DA.h_need(), DA.h_direct(),
               Line2D([], [], color="#2F2F2F", lw=0.7, label="直达航线（直连段）"),
               Line2D([], [], color=tail_c, lw=2.1, label="航线盲区尾段"),
               Line2D([], [], color="#2A2622", lw=1.0, label="0 dB 等值线")]
    DA.map_legend(ax, handles, loc="upper left")
    ins = gd["inside"]
    m = f["margin"][ins]
    d_obs = A.specs()["direct"]["d_obs"]
    near = gd["dh_g01"][ins] <= d_obs
    # 核对：服务区上空（巡航海拔）场值与精确公式之差
    ang = A.area_angles()
    exact, fld = {}, {}
    for a, r in ang.iterrows():
        d3 = float(np.hypot(r.d_m, r.H_m - A.gateway()[2]))
        exact[a] = float(A.specs()["direct"]["L"] - A.loss_db(d3, r.H_m < r.mva_m))
        fld[a] = A.field_at(f["margin"], *nd.loc[a, ["lon", "lat"]])
    tails = {a: round(bl[0][0] / 1000, 3) for a, (bl, _) in _blind_tails().items() if bl}
    stats = {"altitude": "所需巡航海拔场 H(p)（问题一 Q1-04 同一场）",
             "share_inside_margin_ge0": round(float((m >= 0).mean()), 3),
             "share_inside_los_at_H": round(float((~f["blocked"][ins]).mean()), 3),
             "share_inside_margin_ge0_beyond_d_obs": round(float((m[~near] >= 0).mean()), 3),
             "margin_inside_db": [round(float(m.min()), 2), round(float(np.median(m)), 2), round(float(m.max()), 2)],
             "tail_start_km": tails,
             "node_margin_field_minus_exact_db_max": round(max(abs(fld[a] - exact[a]) for a in exact), 3),
             "node_margin_exact_db": {a: round(v, 2) for a, v in exact.items()}}
    P.save(fig, "q3", "Q3-02_直连余量地图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-03 G01 地平线极坐标图
# ---------------------------------------------------------------------------
# 服务区标签的方位（°）：同方位的几个区略微错开
_HZ_LABEL_AZ = {"S001": 26.0, "S009": 36.0, "S002": 16.0, "S003": 294.0, "S007": 304.5, "S004": 6.5, "S005": 357.0,
                "S008": 347.5, "S011": 337.5}


def q3_03():
    """天空视图：边缘为仰角 0°、向内增大；外圈填充为地形遮挡（颜色 = 决定地平线的山体距 G01 的距离）；
    点 = 运输机在服务区上空巡航时相对 G01 的仰角，细线连到该方位的地平线（通视所需仰角）。"""
    from matplotlib.colors import LogNorm

    fig, ax, pal = P.figure("q3", (107, 104), projection="polar")
    h = A.horizon()
    ang = A.area_angles()
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    rmax = 13.0
    th = np.radians(h["az"])
    width = np.radians(h["az"][1] - h["az"][0])
    from scipy.ndimage import median_filter
    far = LinearSegmentedColormap.from_list("far", ["#8F8579", "#B0A69A", "#D2CBC2", "#E8E5E0", "#F5F4F2"])
    dnorm = LogNorm(0.1, 5.0)
    dist_s = median_filter(h["dist"] / 1000, size=9, mode="wrap")     # 只为着色平滑（±0.4°）
    ax.bar(th, h["angle"], width=width * 1.02, bottom=0.0, color=far(dnorm(np.clip(dist_s, 0.1, 5.0))),
           edgecolor="none", align="center", zorder=1, rasterized=True)
    thc = np.r_[th, th[:1]]
    ax.plot(thc, np.r_[h["angle"], h["angle"][:1]], color="#3F3A34", lw=0.55, zorder=2)
    ax.set_rlim(rmax, 0.0)                      # 边缘为 0°，向内仰角增大（站在 G01 仰望的天空视图）
    ax.set_rticks([3, 6, 9, 12])
    ax.set_yticklabels(["3°", "6°", "9°", ""], fontsize=6.8, color="#5B5B5B")
    ax.set_rlabel_position(200)
    ax.set_thetagrids(range(0, 360, 45), labels=[""] * 8)
    ax.grid(color="#D7D7D7", lw=0.45)
    ax.spines["polar"].set_color("#8C8C8C")
    ax.spines["polar"].set_linewidth(0.6)
    need = A.need_relay()
    for a, r in ang.iterrows():
        t = np.radians(r.az)
        ax.plot([t, t], [r.cruise_deg, r.need_deg], color="#2F2F2F", lw=0.7, zorder=4, solid_capstyle="butt")
        ax.plot(t, r.need_deg, ls="", marker="o", ms=2.0, mfc="#2F2F2F", mec="none", zorder=4.2)
        ax.plot(t, r.cruise_deg, ls="", marker="o", ms=4.6, mfc=DA.NEED_FC if a in need else "white",
                mec="#2F2F2F" if a in need else "#2F2F2F", mew=0.8, zorder=5)
        la = np.radians(_HZ_LABEL_AZ.get(a, r.az))
        ax.text(la, -0.75, a, fontsize=6.8, ha="center", va="center", rotation=0, zorder=6)
    ax.text(0.0, -2.0, "N", fontsize=8, ha="center", va="center")
    sm = ScalarMappable(norm=dnorm, cmap=far)
    cb = P.colorbar(fig, sm, ax, ticks=[0.1, 0.2, 0.5, 1, 2, 5], label="遮挡山体到 G01 的距离 / km", shrink=0.55,
                    pad=0.10)
    cb.ax.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5"])
    cb.ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], ls="", marker="o", ms=4.6, mfc=DA.NEED_FC, mec="#2F2F2F", mew=0.8,
                      label="巡航仰角（需中继区）"),
               Line2D([], [], ls="", marker="o", ms=4.6, mfc="white", mec="#2F2F2F", mew=0.8, label="巡航仰角（直连区）"),
               Line2D([], [], color="#2F2F2F", lw=0.7, marker="o", ms=2.0, markevery=[1], label="到通视所需仰角"),
               Line2D([], [], color="#3F3A34", lw=0.55, label="地平线")]
    P.legend_top(ax, handles=handles, labels=[hh.get_label() for hh in handles], ncol=2, center=True, fontsize=7,
                 pad=0.09, handlelength=1.8, columnspacing=1.2)
    d = h["dist"] / 1000
    stats = {"horizon_deg": [round(float(h["angle"].min()), 2), round(float(np.median(h["angle"])), 2),
                             round(float(h["angle"].max()), 2)],
             "horizon_range_km": round(float(h["R"]) / 1000, 2),
             "obstacle_dist_km_median": round(float(np.median(d)), 3),
             "share_az_obstacle_within_0.5km": round(float((d < 0.5).mean()), 3),
             "share_az_obstacle_within_1km": round(float((d < 1.0).mean()), 3),
             "areas": {a: {"az": round(r.az, 1), "cruise_deg": round(r.cruise_deg, 2), "need_deg": round(r.need_deg, 2),
                           "deficit_deg": round(r.need_deg - r.cruise_deg, 2), "mva_minus_H_m": round(r.mva_m - r.H_m, 1)}
                       for a, r in ang.iterrows()}}
    P.save(fig, "q3", "Q3-03_G01地平线极坐标图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-04 直达航段盲区条带
# ---------------------------------------------------------------------------
def _direct_blind_table():
    """15 条直达航段：巡航长度、巡航盲区尾段起点与长度、下降段盲区高度、投送点是否盲区。"""
    import json
    a = A.D.comm_table("direct_arcs.csv")
    a = a[a.i == "O01"]
    rows = []
    for j, g in a.groupby("j"):
        g = g.set_index("phase")
        bl = json.loads(g.loc["cruise", "blind"])
        rows.append({"area": j, "d_m": float(g.loc["cruise", "d_m"]), "H": float(g.loc["cruise", "cruise_alt_m"]),
                     "n_tail": len(bl), "s0": bl[0][0] if bl else np.nan,
                     "tail_m": float(g.loc["cruise", "blind_len"]), "desc_m": float(g.loc["descent", "blind_len"]),
                     "desc_total_m": float(g.loc["descent", "hi"] - g.loc["descent", "lo"]),
                     "handover_blind": bool(g.loc["handover", "n_blind"] > 0)})
    t = pd.DataFrame(rows).set_index("area")
    t["share"] = t.tail_m / t.d_m
    return t


def q3_04():
    """一行一条直达航段（按巡航盲区长度排序）：浅色 = 直连段，斜线色块 = 盲区尾段；右栏为服务区上空下降段的盲区高度。"""
    t = _direct_blind_table().sort_values(["tail_m", "d_m"], ascending=[True, True])
    fig, (ax, bx), pal = P.subplots("q3", (160, 88), 1, 2, sharey=True, gridspec_kw={"width_ratios": [5.0, 1.05]})
    y = np.arange(len(t), dtype=float)
    hh = 0.56
    tail_fc, tail_ec = pal.extra["seq_warm"][55], pal.extra["seq_warm"][215]
    d_obs = A.specs()["direct"]["d_obs"] / 1000
    for yi, (_a, r) in zip(y, t.iterrows(), strict=True):
        d = r.d_m / 1000
        ax.add_patch(Rectangle((0, yi - hh / 2), d, hh, fc=pal.fill["direct"], ec="#B8B0A5", lw=0.4, zorder=2))
        if r.n_tail:
            s0 = r.s0 / 1000
            ax.add_patch(Rectangle((s0, yi - hh / 2), d - s0, hh, fc=tail_fc, ec=tail_ec, lw=0.6, hatch="//////",
                                   hatchcolor=tail_ec, zorder=3))
            ax.text(d + 0.09, yi, f"{100 * r.share:.0f}%", ha="left", va="center", fontsize=7, color="#5B544C")
            bx.add_patch(Rectangle((0, yi - hh / 2), r.desc_m, hh, fc=tail_fc, ec=tail_ec, lw=0.6, hatch="//////",
                                   hatchcolor=tail_ec, zorder=3))
    ax.axvline(d_obs, color="#2A2622", lw=0.8, ls=(0, (4, 1.6, 1, 1.6)), zorder=4)
    top = t.iloc[-1]
    ax.text(top.d_m / 1000 + 0.09, len(t) - 0.5, "占航程", ha="left", va="bottom", fontsize=7, color="#5B544C")
    ax.set_xlim(0, 9.0)
    ax.set_ylim(-0.6, len(t) - 0.4)
    ax.set_yticks(y, t.index)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(0, 9, 1))
    ax.spines["bottom"].set_bounds(0, 8)
    ax.set_xlabel("距 O01 的水平距离 / km")
    bx.set_xlim(0, 260)
    bx.set_xticks([0, 100, 200])
    bx.spines["bottom"].set_bounds(0, 200)
    bx.set_xlabel("下降段盲区 / m")
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0)
    P.light_grid(bx, axis="x")
    handles = [Rectangle((0, 0), 1, 1, fc=pal.fill["direct"], ec="#B8B0A5", lw=0.4),
               Rectangle((0, 0), 1, 1, fc=tail_fc, ec=tail_ec, lw=0.6, hatch="//////", hatchcolor=tail_ec),
               Line2D([], [], color="#2A2622", lw=0.8, ls=(0, (4, 1.6, 1, 1.6)))]
    labels = ["直连段", "盲区（需中继）", f"遮挡时直连上限 {d_obs:.2f} km"]
    P.legend_fig(fig, handles, labels, ncol=3, fontsize=7.5)
    need = t[t.n_tail > 0]
    stats = {"n_need": int(len(need)), "direct_only": t.index[t.n_tail == 0].tolist(),
             "single_tail_all": bool((need.n_tail == 1).all()),
             "tail_start_km": need.s0.div(1000).round(3).to_dict(),
             "tail_m": need.tail_m.round(1).to_dict(), "tail_share": need.share.round(3).to_dict(),
             "tail_m_range": [round(float(need.tail_m.min()), 1), round(float(need.tail_m.max()), 1)],
             "tail_share_range": [round(float(need.share.min()), 3), round(float(need.share.max()), 3)],
             "descent_blind_m": need.desc_m.round(1).to_dict(),
             "tail_plus_descent_m_range": [round(float((need.tail_m + need.desc_m).min()), 1),
                                           round(float((need.tail_m + need.desc_m).max()), 1)],
             "handover_blind_all_need": bool(need.handover_blind.all()), "d_obs_km": round(d_obs, 3)}
    P.save(fig, "q3", "Q3-04_直达航段盲区条带", stats=stats)


# ---------------------------------------------------------------------------
# Q3-05 航段通信剖面
# ---------------------------------------------------------------------------
def _route_profile_fig(area: str, name: str):
    """O01→area 的竖直剖面：沿线地形、飞行剖面（按直连状态分段）、G01 最低可见海拔、临界视线与第一菲涅尔区、
    三站可服务的区段（沿航迹的细色带）。G01 与 O01 同址，视线与航线在同一竖直平面内。"""
    fig, ax, pal = P.figure("q3", (160, 84))
    rp = A.route_profile(area)
    si = A.station_intervals(area)
    g = A.gateway()
    sp = A.specs()["direct"]
    km = 1 / 1000
    d, H, z1 = rp["d_m"] * km, rp["H"], rp["z1"]
    top = max(H, rp["node_mva"]) + 45
    # 盲区浅底
    bl = rp["blind"]
    if bl:
        ax.axvspan(bl[0][0] * km, d, color=pal.fill["band"], lw=0, zorder=0.2)
    # 地形（经过像元的阶梯）
    xs = np.c_[rp["s_in"], rp["s_out"]].ravel() * km
    zz = np.repeat(rp["z"], 2)
    ax.fill_between(xs, 90, zz, color="#E3DDD5", lw=0, zorder=1)
    ax.plot(xs, zz, color="#9A9186", lw=0.45, zorder=1.1)
    # G01 最低可见海拔（沿巡航线）
    # 离 G01 150 m 以内的 MVA 受紧邻像元影响剧烈跳动，剖面上不画（只影响显示）
    mva = np.where((rp["mva"] > -1e8) & (rp["s"] >= 150), rp["mva"], np.nan)
    ax.plot(rp["s"] * km, np.clip(mva, None, top + 200), color="#5B544C", lw=0.8, ls=(0, (3.2, 1.6)), zorder=2.5)
    # 临界视线与第一菲涅尔区（只作余隙参考）
    crit = rp["crit"]
    lam = 299.792458 / A.io.scenario().comm.freq_mhz               # 波长（m）
    if crit:
        sc = crit["s_lost_m"]
        xx = np.linspace(0, sc, 400)
        line = g[2] + (H - g[2]) * xx / sc
        r1 = np.sqrt(lam * xx * (sc - xx) / sc)
        ax.fill_between(xx * km, line - r1, line + r1, color=pal.fill["peri"], alpha=0.55, lw=0, zorder=2.2)
        ax.plot(xx * km, line, color=pal.line["peri"], lw=0.8, zorder=2.6)
        gz = crit["graze"]
        ax.plot(gz["s_m"] * km, gz["z_m"], ls="", marker="^", ms=5.0, mfc="#4A443C", mec="white", mew=0.6, zorder=3)
    # 飞行剖面：按直连状态分段（视距直连 / 遮挡但距离内直连 / 盲区）
    s = rp["s"] * km
    state = np.where(rp["vis"] & rp["ok"], 0, np.where(rp["ok"], 1, 2))
    ink, tail = "#2F2F2F", pal.extra["seq_warm"][215]
    ax.plot([0, 0], [A.io.scenario().depot.op_alt_m, H], color=ink, lw=1.2, zorder=4, solid_capstyle="butt")
    for k, (c, lw, ls) in {0: (ink, 1.2, "-"), 1: (ink, 1.2, (0, (2.2, 1.4))), 2: (tail, 2.2, "-")}.items():
        yv = np.where(state == k, H, np.nan)
        ax.plot(s, yv, color=c, lw=lw, ls=ls, zorder=4, solid_capstyle="butt")
    ax.plot([d, d], [z1, H], color=tail, lw=2.2, zorder=4, solid_capstyle="butt")
    ax.plot(d, z1, ls="", marker="o", ms=4.6, mfc=DA.NEED_FC, mec=DA.AREA_EC, mew=0.8, zorder=5)
    ax.plot(0, g[2], ls="", marker="*", ms=9, mfc=geo.HUB_DARK, mec="white", mew=0.6, zorder=5)
    ax.annotate("G01", (0, g[2]), xytext=(1.5, 11), textcoords="offset points", fontsize=7.5, ha="left",
                va="bottom", path_effects=geo.HALO, zorder=6)
    ax.text(d, H + 9, area, fontsize=7.5, ha="center", va="bottom", path_effects=geo.HALO, zorder=6)
    # 三站可服务区段：巡航线下方、下降线右侧的细色带
    off_h = {"W": 9, "E": 17, "N": 25}
    off_v = {"W": 0.07, "E": 0.13, "N": 0.19}
    for sid in A.SIDS:
        for x0, x1 in si[sid]["cruise"]:
            ax.plot([x0 * km, x1 * km], [H - off_h[sid]] * 2, color=pal.line[sid], lw=2.0, zorder=3.5,
                    solid_capstyle="butt")
        for z0, z1_ in si[sid]["descent"]:
            ax.plot([d + off_v[sid]] * 2, [z0, z1_], color=pal.line[sid], lw=2.0, zorder=3.5, solid_capstyle="butt")
        if si[sid]["handover"]:
            ax.plot(d + off_v[sid], z1, ls="", marker="s", ms=2.6, mfc=pal.line[sid], mec="none", zorder=3.6)
    d_cut = np.sqrt(max(sp["d_obs"] ** 2 - (H - g[2]) ** 2, 0)) * km
    ax.plot([d_cut, d_cut], [H - 34, H + 14], color="#2A2622", lw=0.8, ls=(0, (4, 1.6, 1, 1.6)), zorder=4.5)
    ax.set_xlim(-0.15, d + 0.35)
    ax.set_ylim(90, top)
    ax.spines["bottom"].set_bounds(0, np.floor(d))
    ax.set_xticks(np.arange(0, np.floor(d) + 1, 1))
    ax.set_xlabel("距 O01 的水平距离 / km")
    ax.set_ylabel("海拔 / m")
    handles = [Line2D([], [], color=ink, lw=1.2, label="视距直连"),
               Line2D([], [], color=ink, lw=1.2, ls=(0, (2.2, 1.4)), label="遮挡直连"),
               Line2D([], [], color=tail, lw=2.2, label="盲区"),
               Line2D([], [], color="#5B544C", lw=0.8, ls=(0, (3.2, 1.6)), label="G01 最低可见海拔"),
               Line2D([], [], color=pal.line["peri"], lw=0.8, label="视距临界视线"),
               Rectangle((0, 0), 1, 1, fc=pal.fill["peri"], alpha=0.55, lw=0, label="第一菲涅尔区（参考）"),
               Line2D([], [], ls="", marker="^", ms=5.0, mfc="#4A443C", mec="white", mew=0.6, label="遮挡山体"),
               Line2D([], [], color="#2A2622", lw=0.8, ls=(0, (4, 1.6, 1, 1.6)), label="遮挡时直连上限"),
               Rectangle((0, 0), 1, 1, fc="#E3DDD5", ec="#9A9186", lw=0.45, label="沿线地形"),
               *[Line2D([], [], color=pal.line[sid], lw=2.0, label=f"{sid} 站可服务") for sid in A.SIDS]]
    if not (state == 1).any():                     # 该航线没有"遮挡但距离内直连"的区段
        handles = [h for h in handles if h.get_label() != "遮挡直连"]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True, fontsize=7,
                 handlelength=1.9, columnspacing=1.1)
    gz = crit["graze"] if crit else None
    stats = {"area": area, "d_km": round(d, 3), "cruise_alt_m": round(H, 1), "handover_alt_m": z1,
             "node_mva_m": round(rp["node_mva"], 1), "blind_tail_km": [round(bl[0][0] * km, 3), round(d, 3)] if bl else None,
             "los_lost_km": round(crit["s_lost_m"] * km, 3) if crit else None,
             "grazing_ridge": {"s_km": round(gz["s_m"] * km, 3), "z_m": round(gz["z_m"], 1)} if gz else None,
             "d_obs_cut_km": round(d_cut, 3),
             "fresnel_r1_max_m": round(float(np.sqrt(lam * crit["s_lost_m"] / 4)), 1) if crit else None,
             "stations": {sid: {k: [[round(x, 1), round(y, 1)] for x, y in v] for k, v in si[sid].items()} for sid in A.SIDS}}
    P.save(fig, "q3", name, stats=stats)


def q3_05a():
    _route_profile_fig("S004", "Q3-05a_航段通信剖面_S004")


def q3_05b():
    _route_profile_fig("S002", "Q3-05b_航段通信剖面_S002")


# ---------------------------------------------------------------------------
# Q3-06 链路门限图
# ---------------------------------------------------------------------------
LINK_CN = {"direct": "直连", "access": "接入", "backhaul": "回传"}


def link_colors(pal) -> dict:
    """三类链路的颜色（本组图只在链路图里用，不与站点色、机型色同框）。"""
    return {"direct": pal.line["direct"], "access": pal.line["peri"], "backhaul": pal.line["alt"]}


def q3_06():
    """路径损耗—距离（对数横轴）：视距为自由空间损耗，遮挡时 +10 dB；三条门限与两条损耗线的交点即各链路最远距离。"""
    fig, ax, pal = P.figure("q3", (107, 80))
    sp = A.specs()
    col = link_colors(pal)
    D = np.logspace(np.log10(0.5), np.log10(30), 400)
    los = A.loss_db(D * 1000, False)
    obs = A.loss_db(D * 1000, True)
    ax.plot(D, los, color="#2F2F2F", lw=1.1, zorder=3, label="视距：自由空间损耗")
    ax.plot(D, obs, color="#2F2F2F", lw=1.1, ls=(0, (4, 2)), zorder=3, label="遮挡：再加 10 dB")
    for k in ("backhaul", "direct", "access"):
        L = sp[k]["L"]
        ax.axhline(L, color=col[k], lw=0.9, zorder=2)
        ax.text(31.5, L, f"{LINK_CN[k]} {L:.0f} dB", color=col[k], fontsize=7.5, ha="left", va="center")
        for dd, filled in ((sp[k]["d_los"], False), (sp[k]["d_obs"], True)):
            x = dd / 1000
            ax.plot([x, x], [88, L], color=col[k], lw=0.6, ls=(0, (1, 1.4)), zorder=1.5)
            ax.plot(x, L, ls="", marker="o", ms=4.6, mfc=col[k] if filled else "white", mec=col[k], mew=1.0,
                    zorder=4)
    # 最远距离标注（接入视距与回传遮挡恰好都是 6.27 km，合写一个）
    lab = {}
    for k in ("direct", "access", "backhaul"):
        for tag in ("d_los", "d_obs"):
            lab.setdefault(round(sp[k][tag] / 1000, 2), []).append((k, tag))
    for x, ks in lab.items():
        L = min(sp[kk]["L"] for kk, _ in ks)
        up = all(kk == "backhaul" for kk, _ in ks)          # 最上面一条门限的标注放在点上方，避免压到下面的门限线
        ax.annotate(f"{x:.2f}", (x, L), xytext=(0, 7 if up else -9), textcoords="offset points", ha="center",
                    va="bottom" if up else "top", fontsize=7, color="#3A3A3A", path_effects=geo.HALO, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(0.5, 30)
    ax.set_ylim(88, 134)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 30], ["0.5", "1", "2", "5", "10", "20", "30"])
    ax.minorticks_off()
    ax.set_xlabel("三维距离 / km")
    ax.set_ylabel("路径损耗 / dB")
    P.light_grid(ax, axis="both")
    handles = [Line2D([], [], color="#2F2F2F", lw=1.1, label="视距：自由空间损耗"),
               Line2D([], [], color="#2F2F2F", lw=1.1, ls=(0, (4, 2)), label="遮挡：再加 10 dB"),
               Line2D([], [], ls="", marker="o", ms=4.6, mfc="white", mec="#5B5B5B", mew=1.0, label="视距最远距离"),
               Line2D([], [], ls="", marker="o", ms=4.6, mfc="#5B5B5B", mec="#5B5B5B", mew=1.0, label="遮挡最远距离")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=2, center=True, fontsize=7.5)
    stats = {k: {"L_db": sp[k]["L"], "d_los_km": round(sp[k]["d_los"] / 1000, 3), "d_obs_km": round(sp[k]["d_obs"] / 1000, 3)}
             for k in sp}
    stats["fspl_1km_db"] = round(A.fspl0(), 2)
    P.save(fig, "q3", "Q3-06_链路门限图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-07 链路预算瀑布图
# ---------------------------------------------------------------------------
def _worst_samples() -> dict:
    """70 107 个校验采样点中各链路余量最小的时刻（直连只看实际用直连的点，接入与回传只看用中继的点）。"""
    from q3 import calc_margins as M
    m = M.margins()
    d = m[m.mode_key == "direct"]
    r = m[m.mode_key.isin(A.SIDS)]
    out = {}
    for k, df, col, dc, lc in (("direct", d, "m_direct_db", "d_direct_m", "los_direct"),
                               ("access", r, "m_access_db", "d_access_m", "los_access"),
                               ("backhaul", r, "m_backhaul_db", "d_backhaul_m", "los_backhaul")):
        x = df.loc[df[col].idxmin()]
        out[k] = {"sortie": x.sortie_id, "t_s": float(x.t_s), "kind": x.kind, "mode": x.mode_key,
                  "d_m": float(x[dc]), "los": bool(x[lc]), "margin_db": float(x[col])}
    return out


def q3_07():
    """直连、接入、回传各取最不利时刻的链路预算：自左向右累加 常数项 → 频率项 → 距离项 → 遮挡 10 dB，
    条的右端即总损耗，竖虚线为门限，二者之差为余量（横向的瀑布累加条）。"""
    import math
    fig, ax, pal = P.figure("q3", (160, 62))
    ws = _worst_samples()
    sp = A.specs()
    f = A.io.scenario().comm.freq_mhz
    comp = [("常数项", "#ECE9E4", "#B8B0A5"), ("频率项 20 lg f", "#D6CFC6", "#A39A8E"),
            ("距离项 20 lg D", pal.fill["peri"], pal.line["peri"]),
            ("遮挡附加 10 dB", pal.extra["seq_warm"][70], pal.extra["seq_warm"][215])]
    hh = 0.56
    keys = ("direct", "access", "backhaul")
    ylab = []
    for row, k in enumerate(keys):
        y = len(keys) - 1 - row
        s_ = ws[k]
        parts = [32.45, 20 * math.log10(f), 20 * math.log10(s_["d_m"] / 1000), 0.0 if s_["los"] else 10.0]
        cur = 0.0
        for i, v in enumerate(parts):
            if v <= 0:
                continue
            ax.add_patch(Rectangle((cur, y - hh / 2), v, hh, fc=comp[i][1], ec=comp[i][2], lw=0.5, zorder=3))
            ax.text(cur + v / 2, y, f"{v:.2f}" if i == 0 else f"+{v:.2f}" if i < 3 else "+10", ha="center",
                    va="center", fontsize=7, color="#2F2F2F", zorder=4)
            cur += v
        L = sp[k]["L"]
        ax.plot([L, L], [y - 0.42, y + 0.42], color="#1F1F1F", lw=1.0, ls=(0, (3, 1.6)), zorder=5)
        ax.text(L + 0.8, y + 0.12, f"门限 {L:.0f} dB", ha="left", va="bottom", fontsize=7, color="#1F1F1F")
        ax.text(L + 0.8, y - 0.12, f"余量 {DA.fmt_db(s_['margin_db'])} dB", ha="left", va="top", fontsize=7,
                color="#1F1F1F")
        ylab.append((y, f"{LINK_CN[k]}（{s_['d_m'] / 1000:.2f} km，{'视距' if s_['los'] else '遮挡'}）"))
    ax.set_yticks([y for y, _ in ylab], [t for _, t in ylab])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 146)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.set_xticks(np.arange(0, 141, 20))
    ax.spines["bottom"].set_bounds(0, 140)
    ax.set_xlabel("路径损耗 / dB")
    P.light_grid(ax, axis="x")
    handles = [Rectangle((0, 0), 1, 1, fc=fc, ec=ec, lw=0.5) for _, fc, ec in comp]
    handles.append(Line2D([], [], color="#1F1F1F", lw=1.0, ls=(0, (3, 1.6))))
    labels = [c[0] for c in comp] + ["门限"]
    P.legend_top(ax, handles=handles, labels=labels, ncol=5, center=True, fontsize=7.5, handlelength=1.4,
                 columnspacing=1.2)
    stats = {k: {**v, "margin_db": round(v["margin_db"], 5), "d_m": round(v["d_m"], 1),
                 "distance_term_db": round(20 * math.log10(v["d_m"] / 1000), 3)} for k, v in ws.items()}
    stats["freq_term_db"] = round(20 * math.log10(f), 3)
    P.save(fig, "q3", "Q3-07_链路预算瀑布图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-08 服务区间航段盲区矩阵
# ---------------------------------------------------------------------------
def q3_08():
    """下三角：服务区之间航段的巡航段盲区占比（往返共用一条巡航线，矩阵对称，只画一半）；
    服务区按相对 O01 的方位自西经北向东排列；暖灰 = 全程直连，粗框 = 三站也覆盖不到的缺口（S003↔S007）。"""
    a = A.D.comm_table("direct_arcs.csv")
    ia = a[(a.i != "O01") & (a.j != "O01") & (a.phase == "cruise")].copy()
    ia["frac"] = ia.blind_len / ia.d_m
    nd = geo.nodes_table()
    areas = sorted(set(ia.i))
    order = sorted(areas, key=lambda x: (nd.loc[x, "bearing_o01_deg"] - 180) % 360)
    M = ia.pivot(index="i", columns="j", values="frac").loc[order, order].to_numpy()
    gaps = A.D.comm_table("inter_area_gaps.csv")
    n = len(order)
    fig, ax, pal = P.figure("q3", (107, 100))
    cmap = LinearSegmentedColormap.from_list("w", pal.extra["seq_warm"][25:])
    norm = Normalize(0, 1)
    for i in range(n):
        for j in range(i):
            v = M[i, j]
            fc = pal.fill["direct"] if v <= 1e-9 else cmap(norm(v))
            ax.add_patch(Rectangle((j - 0.5, n - 1 - i - 0.5), 1, 1, fc=fc, ec="white", lw=0.8, zorder=2))
    for r in gaps.itertuples():
        p, q = r.arc.split("→")
        i, j = max(order.index(p), order.index(q)), min(order.index(p), order.index(q))
        ax.add_patch(Rectangle((j - 0.5 + 0.06, n - 1 - i - 0.5 + 0.06), 0.88, 0.88, fc="none", ec="#1F1F1F", lw=1.3,
                               zorder=4))
        gi, gj, glen = i, j, float(r.uncovered_len)
    ax.annotate(f"S003↔S007 覆盖缺口 {glen:.1f} m", (gj + 0.45, n - 1 - gi), xytext=(gj + 1.25, n - 1 - gi),
                fontsize=7, ha="left", va="center", arrowprops=dict(arrowstyle="-", color="#1F1F1F", lw=0.6,
                                                                    shrinkA=1, shrinkB=0), zorder=5)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_aspect("equal")
    ax.set_xticks(range(n - 1), order[:-1], rotation=90)
    ax.set_yticks(range(n - 1), [order[n - 1 - k] for k in range(n - 1)])
    ax.tick_params(length=0, labelsize=7.5)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xlim(-0.5, n - 1.5)
    ax.set_ylim(-0.5, n - 1.5)
    cax = ax.inset_axes([0.60, 0.60, 0.035, 0.36])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[0, 0.25, 0.5, 0.75, 1.0])
    cb.outline.set_visible(False)
    cb.ax.set_yticklabels(["0", "25", "50", "75", "100"])
    cb.ax.tick_params(length=0, pad=1.5, labelsize=7.5)
    cb.set_label("巡航段盲区占比 / %", fontsize=8)
    lg = [Rectangle((0, 0), 1, 1, fc=pal.fill["direct"], ec="white", lw=0.8),
          Rectangle((0, 0), 1, 1, fc="none", ec="#1F1F1F", lw=1.3)]
    ax.legend(lg, ["全程直连", "三站覆盖缺口"], loc="upper right", bbox_to_anchor=(1.0, 0.56), fontsize=7.5,
              handlelength=1.2, handleheight=1.0, borderpad=0.3, frameon=False)
    tri = M[np.tril_indices(n, -1)]
    stats = {"order_by_bearing": order, "n_pairs": int(len(tri)), "pairs_with_blind": int((tri > 1e-9).sum()),
             "pairs_full_blind": int((tri >= 1 - 1e-9).sum()), "pairs_no_blind": int((tri <= 1e-9).sum()),
             "directed_arcs_with_cruise_blind": int((ia.n_blind > 0).sum()),
             "blind_frac_median": round(float(np.median(tri)), 3),
             "no_blind_pairs": [f"{order[i]}–{order[j]}" for i in range(n) for j in range(i) if M[i, j] <= 1e-9],
             "gap": {"pair": "S003–S007", "uncovered_m": round(glen, 2)}}
    P.save(fig, "q3", "Q3-08_服务区间航段盲区矩阵", stats=stats)


FIGS = [("Q3-01", q3_01), ("Q3-02", q3_02), ("Q3-03", q3_03), ("Q3-04", q3_04), ("Q3-05", q3_05a), ("Q3-05", q3_05b),
        ("Q3-06", q3_06), ("Q3-07", q3_07), ("Q3-08", q3_08)]
