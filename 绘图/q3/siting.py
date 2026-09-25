"""问题三 B 组：中继选址，Q3-09 ~ Q3-16。

中继站 W、E、N 悬停离地 300 m；点级集合覆盖 MILP 证明至少 3 站，贪心法要 5 站。
覆盖与余量均按链路预算模型计算（自由空间损耗，遮挡加 10 dB；视距用含植被的 DSM 平顶柱模型判定）。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import geo
from common import plot as P
from q3 import calc_a as A
from q3 import draw_a as DA

MAP_SIZE = (160, 132)
SIDS = A.SIDS
# 含中继站的地图：站点与服务区标签的偏移（经纬度），避开 E 站—S013、W 站—S015 的拥挤
STATION_OFF = {"W": (0.0045, 0.0012), "E": (0.0048, 0.0004), "N": (0.0042, 0.0038)}
AREA_OFF = {"S013": (0.0030, -0.0056), "S008": (0.0036, 0.0034)}


def _tails():
    a = A.D.comm_table("direct_arcs.csv")
    cru = a[(a.i == "O01") & (a.phase == "cruise")].set_index("j")
    return {j: (json.loads(r.blind), float(r.d_m)) for j, r in cru.iterrows()}


def draw_tails(ax, color, lw=1.6, zorder=5.2):
    nd = geo.nodes_table()
    o = nd.loc["O01"]
    for a, (bl, d) in _tails().items():
        s = nd.loc[a]
        for x0, x1 in bl:
            u0, u1 = x0 / d, x1 / d
            xs = [o.lon + u0 * (s.lon - o.lon), o.lon + u1 * (s.lon - o.lon)]
            ys = [o.lat + u0 * (s.lat - o.lat), o.lat + u1 * (s.lat - o.lat)]
            ax.plot(xs, ys, color="white", lw=lw + 1.3, zorder=zorder, solid_capstyle="butt")
            ax.plot(xs, ys, color=color, lw=lw, zorder=zorder + 0.05, solid_capstyle="butt")


# ---------------------------------------------------------------------------
# Q3-09 中继站覆盖地图
# ---------------------------------------------------------------------------
def q3_09():
    """W、E、N 三站的接入覆盖范围（运输机按所需巡航海拔 H(p) 飞行，回传均可用）用站点色半透明面与轮廓；
    G01—站点回传线（视距实线、非视距虚线）；灰虚线为直连可用范围；深珊瑚为直达航线的盲区尾段。"""
    from scipy.ndimage import gaussian_filter

    fig, ax, pal = P.figure("q3", (160, 152))                 # 上方图例三行，加高使地图撑满通栏
    ext = geo.basemap(ax, tint="warm", roads=False, settlements=False)
    gd = A.grid()
    for sid in SIDS:
        ok = gaussian_filter(A.access_field(sid)["ok"].astype(float), 1.2)      # 只为轮廓平滑（约 36 m）
        ax.contourf(gd["lon"], gd["lat"], ok, levels=[0.5, 2], colors=[pal.fill[sid]], alpha=0.30, zorder=1.6)
        ax.contour(gd["lon"], gd["lat"], ok, levels=[0.5], colors=[pal.line[sid]], linewidths=[1.0], zorder=1.7)
    dm = gaussian_filter((A.direct_field()["margin"] >= 0).astype(float), 1.2)
    ax.contour(gd["lon"], gd["lat"], dm, levels=[0.5], colors=["#3A3632"], linewidths=[0.9],
               linestyles=[(0, (3.5, 1.8))], zorder=1.8)
    DA.fade_outside(ax, gd["extent"], alpha=0.45, zorder=1.9)
    st = A.D.stations()
    g = A.gateway()
    for sid, r in st.iterrows():
        ax.plot([g[0], r.lon], [g[1], r.lat], color=pal.line[sid], lw=1.3, zorder=4,
                ls="-" if r.backhaul_visible else (0, (4, 2)), solid_capstyle="round")
    tail_c = pal.extra["seq_warm"][-1]
    draw_tails(ax, tail_c)
    DA.areas(ax, ms=4.6, offsets=AREA_OFF)
    geo.draw_stations(ax, offsets=STATION_OFF)
    DA.hub(ax, label="G01")
    DA.finish_map(ax, ext)
    handles = [DA.h_hub(label="网关 G01"),
               *[Patch(fc=pal.fill[s], ec=pal.line[s], alpha=0.55, lw=1.0, label=f"{s} 站接入覆盖") for s in SIDS],
               DA.h_need(), DA.h_direct(),
               Line2D([], [], ls="", marker="v", ms=7, mfc="#BDBDBD", mec="#5B5B5B", mew=0.9, label="中继悬停点"),
               Line2D([], [], color="#5B5B5B", lw=1.3, label="回传（视距）"),
               Line2D([], [], color="#5B5B5B", lw=1.3, ls=(0, (4, 2)), label="回传（非视距）"),
               Line2D([], [], color=tail_c, lw=1.6, label="航线盲区尾段"),
               Line2D([], [], color="#3A3632", lw=0.9, ls=(0, (3.5, 1.8)), label="直连可用范围")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True, fontsize=7.5,
                 handlelength=1.8, columnspacing=1.2)
    ins = gd["inside"]
    cov = {s: A.access_field(s)["ok"] for s in SIDS}
    any_relay = cov["W"] | cov["E"] | cov["N"]
    direct = A.direct_field()["margin"] >= 0
    rp = pd.read_csv(A.C.RESULTS["q3comm"] / "relay_profiles.csv", encoding="utf-8-sig").set_index("station_id")
    stats = {"stations": {s: {"lon": round(float(st.loc[s, "lon"]), 5), "lat": round(float(st.loc[s, "lat"]), 5),
                              "ground_m": round(float(st.loc[s, "ground_m"]), 1),
                              "hover_alt_m": round(float(st.loc[s, "hover_alt_m"]), 1),
                              "d_O01_km": round(float(rp.loc[s, "d_m"]) / 1000, 2),
                              "backhaul_visible": bool(st.loc[s, "backhaul_visible"]),
                              "backhaul_d_km": round(float(st.loc[s, "backhaul_d_m"]) / 1000, 2),
                              "share_inside_access_ok": round(float(cov[s][ins].mean()), 3)} for s in SIDS},
             "share_inside_direct_or_relay": round(float((direct | any_relay)[ins].mean()), 3),
             "share_inside_relay_any": round(float(any_relay[ins].mean()), 3),
             "full_cover_areas": A.D.comm_json("station_selection.json")["full_cover_areas"],
             "altitude": "所需巡航海拔场 H(p)，轮廓按 1.2 像元高斯平滑后绘制"}
    P.save(fig, "q3", "Q3-09_中继站覆盖地图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-10 累积覆盖计数图
# ---------------------------------------------------------------------------
COMBOS = ["W", "E", "N", "WN", "EN", "WEN"]          # 实际出现的组合（W 与 E 两站单独重叠的点为 0）


def combo_colors(pal) -> dict:
    """可服务站组合的颜色：单站 = 站点色，两站 = 两站色的平均，三站 = 浅灰蓝（冗余最高，视觉上退后）。"""
    c = {s: pal.line[s] for s in SIDS}
    c["WN"] = pal.combo(["W", "N"], kind="line")
    c["EN"] = pal.combo(["E", "N"], kind="line")
    c["WE"] = pal.combo(["W", "E"], kind="line")
    c["WEN"] = "#B7C3D6"
    return c


COMBO_CN = {"W": "仅 W 站", "E": "仅 E 站", "N": "仅 N 站", "WN": "W、N 两站", "EN": "E、N 两站", "WE": "W、E 两站",
            "WEN": "三站均可"}


def _combo(p: pd.DataFrame) -> pd.Series:
    return (p.cov_W.map({True: "W", False: ""}) + p.cov_E.map({True: "E", False: ""}) +
            p.cov_N.map({True: "N", False: ""}))


def _switches():
    """途中切换中继的时刻与位置（相邻两段保障记录的中继站不同）；位置按该时刻所在飞行阶段线性插值。"""
    c = A.D.comm().sort_values(["sortie_id", "t0_s"])
    sorties = {x.sortie_id: x for x in A.D.solution("main").sorties}
    out = []
    for sid, g in c.groupby("sortie_id"):
        k = g.mode_key.tolist()
        for i in range(1, len(k)):
            if k[i - 1] in SIDS and k[i] in SIDS and k[i] != k[i - 1]:
                t = float(g.iloc[i].t0_s)
                ph = next(x for x in sorties[sid].phases if x.t0_s - 1e-6 <= t <= x.t1_s + 1e-6 and x.t1_s > x.t0_s)
                u = (t - ph.t0_s) / (ph.t1_s - ph.t0_s)
                out.append({"sortie": sid, "t_s": round(t, 2), "from": k[i - 1], "to": k[i], "phase": g.iloc[i].phase,
                            "lon": ph.lon0 + u * (ph.lon1 - ph.lon0), "lat": ph.lat0 + u * (ph.lat1 - ph.lat0),
                            "alt_m": round(ph.alt0_m + u * (ph.alt1_m - ph.alt0_m), 2)})
    return out


def _gap_point():
    """S003↔S007 巡航线上三站都覆盖不到的小段（通信库精确区间）。"""
    from uavr.comm.library import complement, merge
    lib = A.library()
    bl = lib.direct_blind("S003", "S007", "cruise")
    un = merge([x for s in SIDS for x in lib.available(s, "S003", "S007", "cruise")])
    gap = [g for b0, b1 in bl for g in complement(un, b0, b1, 1e-6)]
    nd = geo.nodes_table()
    a, b = nd.loc["S003"], nd.loc["S007"]
    d = A.io.arcs()[("S003", "S007")].d_m
    u = 0.5 * (gap[0][0] + gap[0][1]) / d
    return {"s_m": gap[0], "len_m": gap[0][1] - gap[0][0], "lon": a.lon + u * (b.lon - a.lon),
            "lat": a.lat + u * (b.lat - a.lat)}


def q3_10():
    """盲区采样点按"能服务它的中继站组合"着色：单站为站点色、两站为两站色的平均、三站为浅灰蓝；
    粗线 = 直达航线盲区尾段，细线 = 服务区之间航段的盲区；服务区点色 = 投送点的可服务站组合。"""
    from matplotlib.collections import LineCollection

    fig, ax, pal = P.figure("q3", (160, 124))
    ext = (109.155, 109.300, 22.992, 23.092)
    geo.basemap(ax, extent=ext, tint="warm", roads=False, settlements=False, fade_outside=0.35)
    ax.add_patch(Rectangle((ext[0], ext[2]), ext[1] - ext[0], ext[3] - ext[2], fc="white", ec="none", alpha=0.42,
                           zorder=1.95))                                     # 放大后晕渲纹理偏重，统一罩一层白
    col = combo_colors(pal)
    p = A.blind_points()
    p["combo"] = _combo(p)
    for group, lw, case in (("inter", 0.9, 0.0), ("radial", 2.3, 3.5)):
        sub = p[(p.group == group) & (p.phase == "cruise")]
        segs, cols = [], []
        for _, g in sub.groupby("where"):
            g = g.sort_values("param")
            xy = g[["lon", "lat"]].to_numpy()
            gap_ok = np.diff(g.param.to_numpy()) <= 10.5              # 同一盲区段内相邻采样点（10 m）才相连
            for k in np.nonzero(gap_ok)[0]:
                segs.append(xy[k:k + 2])
                cols.append(col[g.combo.iloc[k]])
        if case:
            ax.add_collection(LineCollection(segs, colors="white", linewidths=case, zorder=4.8, capstyle="butt"))
        ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, zorder=5 if case else 4.5,
                                         capstyle="round" if not case else "butt"))
    # 服务区：点色 = 投送点的可服务站组合；全程直连的区空心
    ho = p[(p.group == "radial") & (p.phase == "handover")].set_index("area").combo
    face = {a: col[c] for a, c in ho.items()}
    nd = geo.nodes_table()
    for a in [x for x in nd.index if x.startswith("S")]:
        face.setdefault(a, "white")
    geo.draw_areas(ax, face=face, edge="#2F2F2F", ms=5.2, offsets={**AREA_OFF, "S009": (0.0035, -0.0038)},
                   fontsize=7.5, zorder=6, mew=0.8)
    geo.draw_stations(ax, offsets=STATION_OFF, ms=8.0)
    DA.hub(ax, label="G01")
    sw = _switches()
    for s_ in sw:
        vertical = s_["phase"].endswith("下降") or s_["phase"].endswith("爬升")
        if vertical:        # 服务区上空竖直段的切换：与服务区同一水平位置，画成围住服务区点的菱形框
            ax.plot(s_["lon"], s_["lat"], ls="", marker="D", ms=9.5, mfc="white", mec="#1F1F1F", mew=1.0, zorder=5.9)
        else:
            ax.plot(s_["lon"], s_["lat"], ls="", marker="D", ms=5.0, mfc="white", mec="#1F1F1F", mew=1.0, zorder=7.8)
    gp = _gap_point()
    ax.plot(gp["lon"], gp["lat"], ls="", marker="X", ms=6.5, mfc="#1F1F1F", mec="white", mew=0.6, zorder=7.8)
    DA.finish_map(ax, ext, scale_km=2, scale_loc=(0.045, 0.04), north_loc=(0.955, 0.84))
    handles = [Line2D([], [], color=col[c], lw=2.3, label=COMBO_CN[c]) for c in COMBOS]
    handles += [Line2D([], [], ls="", marker="D", ms=5.0, mfc="white", mec="#1F1F1F", mew=1.0, label="途中 W→N 切换"),
                Line2D([], [], ls="", marker="X", ms=6.5, mfc="#1F1F1F", mec="white", mew=0.6,
                       label=f"覆盖缺口 {gp['len_m']:.1f} m")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True, fontsize=7.5,
                 handlelength=1.8, columnspacing=1.3)
    cnt = p.groupby(["group", "combo"]).size().unstack(0).fillna(0).astype(int)
    stats = {"combo_counts": cnt.to_dict(), "n_points": p.group.value_counts().to_dict(),
             "n_cov_counts": p.groupby("group").n_cov.value_counts().sort_index().unstack(0).fillna(0).astype(int).to_dict(),
             "handover_combo": ho.to_dict(), "switches": sw, "gap": {k: (list(v) if isinstance(v, tuple) else v)
                                                                   for k, v in gp.items()}}
    P.save(fig, "q3", "Q3-10_盲区点可服务站组合图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-11 站—服务区覆盖矩阵
# ---------------------------------------------------------------------------
def area_order() -> list[str]:
    """服务区按相对 O01 的方位自西经北向东排列（与 Q3-08 相同）。"""
    nd = geo.nodes_table()
    areas = [a for a in nd.index if a.startswith("S")]
    return sorted(areas, key=lambda x: (nd.loc[x, "bearing_o01_deg"] - 180) % 360)


def q3_11():
    """行 = W、E、N，列 = 15 个服务区（方位序）；格色 = 该站对直达航段盲区（巡航 + 下降）的覆盖比例，
    白点 = 整区覆盖（含投送点），站点色粗框 = 唯一整区覆盖；暖灰列 = 全程直连；右栏 = 各站整区覆盖的区数，
    上栏 = 各区能被几个站整区覆盖。"""
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cov = A.D.comm_table("station_area_cover.csv").set_index("station_id").loc[SIDS]
    need = A.need_relay()
    order = area_order()
    n = len(order)
    fig, axs, pal = P.subplots("q3", (160, 74), 2, 2, gridspec_kw={"height_ratios": [1.0, 2.3],
                                                                   "width_ratios": [6.0, 1.0]})
    top, corner, ax, bx = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
    corner.set_axis_off()
    # 覆盖比例用中性暖灰顺序色，让"唯一整区覆盖"的站点色粗框跳出来
    cmap = LinearSegmentedColormap.from_list("g", ["#FAF8F6", "#EAE5DE", "#D7CFC5", "#BFB4A6", "#A89C8D"])
    norm = Normalize(0, 1)
    full = {s: [a for a in need if bool(cov.loc[s, f"{a}_full"])] for s in SIDS}
    n_full_area = {a: sum(a in full[s] for s in SIDS) for a in need}
    for i, s in enumerate(SIDS):
        y = len(SIDS) - 1 - i
        for j, a in enumerate(order):
            if a not in need:
                continue
            v = float(cov.loc[s, a])
            ax.add_patch(Rectangle((j - 0.5, y - 0.5), 1, 1, fc=cmap(norm(v)), ec="white", lw=1.2, zorder=1))
            if a in full[s]:
                ax.plot(j, y, ls="", marker="o", ms=4.2, mfc="white", mec="#2F2F2F", mew=0.6, zorder=3)
                if n_full_area[a] == 1:
                    ax.add_patch(Rectangle((j - 0.43, y - 0.43), 0.86, 0.86, fc="none", ec=pal.line[s], lw=1.8,
                                           zorder=2))
            elif v > 0.005:
                rgb = np.array(cmap(norm(v))[:3])
                dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.5
                ax.text(j, y, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.8,
                        color="white" if dark else "#2F2F2F", zorder=3)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.5, len(SIDS) - 0.5)
    ax.set_xticks(range(n), order, rotation=90)
    ax.set_yticks(range(len(SIDS)), [f"{s} 站" for s in SIDS[::-1]])
    for lab, s in zip(ax.get_yticklabels(), SIDS[::-1], strict=True):
        lab.set_color(pal.line[s])
    ax.tick_params(length=0, labelsize=7.5)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    # 右栏：各站整区覆盖的区数
    y = np.arange(len(SIDS))[::-1]
    bx.barh(y, [len(full[s]) for s in SIDS], height=0.56, color=[pal.fill[s] for s in SIDS],
            edgecolor=[pal.line[s] for s in SIDS], lw=0.6, zorder=2)
    for yi, s in zip(y, SIDS, strict=True):
        bx.text(len(full[s]) + 0.25, yi, str(len(full[s])), ha="left", va="center", fontsize=7.5)
    bx.set_ylim(-0.5, len(SIDS) - 0.5)
    bx.set_xlim(0, 9)
    bx.set_yticks([])
    bx.set_xticks([0, 4, 8])
    bx.spines["left"].set_visible(False)
    bx.set_xlabel("整区覆盖区数", fontsize=8)
    P.light_grid(bx, axis="x")
    # 上栏：各区能被几个站整区覆盖
    k = [n_full_area.get(a, 0) for a in order]
    top.bar(range(n), k, width=0.56, color=["#CFC8BE" if a in need else "none" for a in order], edgecolor="none",
            zorder=2)
    for j, a in enumerate(order):
        if a not in need:
            top.text(j, 0.15, "直连", ha="center", va="bottom", fontsize=6.8, color="#867E6F")
    top.set_xlim(-0.5, n - 0.5)
    top.set_ylim(0, 3.3)
    top.set_yticks([0, 1, 2, 3])
    top.set_ylabel("覆盖站数", fontsize=8)
    top.set_xticks([])
    top.spines["bottom"].set_visible(False)
    P.light_grid(top, axis="y")
    cax = corner.inset_axes([0.08, 0.30, 0.84, 0.16])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.set_xticklabels(["0", "50", "100"])
    cb.ax.tick_params(length=0, pad=1.5, labelsize=7)
    cb.set_label("盲区覆盖比例 / %", fontsize=7.5, labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    handles = [Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="#2F2F2F", mew=0.6),
               Rectangle((0, 0), 1, 1, fc="none", ec="#5B5B5B", lw=1.8)]
    P.legend_fig(fig, handles, ["整区覆盖（含投送点）", "唯一整区覆盖（框色 = 站）"], ncol=2, fontsize=7.5)
    unique = {s: [a for a in full[s] if n_full_area[a] == 1] for s in SIDS}
    stats = {"full_cover": full, "unique_full_cover": unique, "n_full": {s: len(full[s]) for s in SIDS},
             "n_stations_full_per_area": n_full_area,
             "partial": {s: {a: round(float(cov.loc[s, a]), 4) for a in need if a not in full[s] and cov.loc[s, a] > 0}
                         for s in SIDS}, "order": order}
    P.save(fig, "q3", "Q3-11_站服务区覆盖矩阵", stats=stats)


# ---------------------------------------------------------------------------
# Q3-12 集合覆盖 UpSet 图
# ---------------------------------------------------------------------------
def q3_12():
    """手写 UpSet：点阵 = 站点组合（实心 = 含该站），上方柱 = 恰好只被该组合覆盖的直达盲区采样点数，
    左侧横条 = 各站能覆盖的点数。单站独占的柱用站点色，多站共享的柱用中性灰。"""
    p = A.blind_points()
    p = p[p.group == "radial"].copy()
    p["combo"] = _combo(p)
    n_all = len(p)
    combos = [c for c in ["W", "E", "N", "WE", "WN", "EN", "WEN"] if (p.combo == c).any()]
    cnt = p.combo.value_counts()
    fig, axs, pal = P.subplots("q3", (107, 86), 2, 2, gridspec_kw={"height_ratios": [2.4, 1.0],
                                                                   "width_ratios": [1.05, 3.0]})
    corner, top, left, mat = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
    corner.set_axis_off()
    x = np.arange(len(combos))
    grey_fc, grey_ec = "#CFC8BE", "#9A9186"
    fcs = [pal.fill[c] if len(c) == 1 else grey_fc for c in combos]
    ecs = [pal.line[c] if len(c) == 1 else grey_ec for c in combos]
    top.bar(x, [cnt[c] for c in combos], width=0.62, color=fcs, edgecolor=ecs, lw=0.7, zorder=2)
    for xi, c in zip(x, combos, strict=True):
        top.text(xi, cnt[c] + 25, DA.fmt_int(cnt[c]), ha="center", va="bottom", fontsize=7.2)
    top.set_xlim(-0.6, len(combos) - 0.4)
    top.set_ylim(0, 1250)
    top.set_yticks([0, 400, 800, 1200])
    top.set_ylabel("只被该组合覆盖的点数", fontsize=8)
    top.set_xticks([])
    top.spines["bottom"].set_visible(False)
    P.light_grid(top, axis="y")
    # 点阵
    rows = {s: len(SIDS) - 1 - i for i, s in enumerate(SIDS)}
    for i in range(len(SIDS)):
        if i % 2 == 0:
            mat.axhspan(i - 0.5, i + 0.5, color="#F5F3F0", lw=0, zorder=0)
    for xi, c in zip(x, combos, strict=True):
        ys = [rows[s] for s in SIDS if s in c]
        if len(ys) > 1:
            mat.plot([xi, xi], [min(ys), max(ys)], color="#4A443C", lw=1.4, zorder=2)
        for s in SIDS:
            on = s in c
            mat.plot(xi, rows[s], ls="", marker="o", ms=7.2 if on else 6.0, mfc=pal.fill[s] if on else "#E4E0DA",
                     mec=pal.line[s] if on else "none", mew=1.0, zorder=3)
    mat.set_xlim(-0.6, len(combos) - 0.4)
    mat.set_ylim(-0.5, len(SIDS) - 0.5)
    mat.set_yticks([rows[s] for s in SIDS], [f"{s} 站" for s in SIDS])
    for lab, s in zip(mat.get_yticklabels(), SIDS, strict=True):
        lab.set_color(pal.line[s])
    mat.set_xticks([])
    mat.tick_params(length=0, labelsize=8)
    for sp_ in mat.spines.values():
        sp_.set_visible(False)
    # 左侧：各站覆盖的点数（向左画）
    tot = {s: int(p[f"cov_{s}"].sum()) for s in SIDS}
    left.barh([rows[s] for s in SIDS], [tot[s] for s in SIDS], height=0.5, color=[pal.fill[s] for s in SIDS],
              edgecolor=[pal.line[s] for s in SIDS], lw=0.7, zorder=2)
    left.set_xlim(3400, 0)
    left.set_ylim(-0.5, len(SIDS) - 0.5)
    left.set_xticks([3000, 1500, 0])
    left.set_yticks([])
    left.spines["left"].set_visible(False)
    left.spines["right"].set_visible(True)
    left.set_xlabel("各站可覆盖点数", fontsize=8)
    left.tick_params(axis="x", labelsize=7.5)
    for s in SIDS:
        left.text(tot[s] + 60, rows[s], DA.fmt_int(tot[s]), ha="right", va="center", fontsize=7)
    handles = [Patch(fc=pal.fill[s], ec=pal.line[s], lw=0.7) for s in SIDS] + [Patch(fc=grey_fc, ec=grey_ec, lw=0.7)]
    P.legend_fig(fig, handles, ["仅 W 站", "仅 E 站", "仅 N 站", "多站共享"], ncol=4, fontsize=7.5, handlelength=1.2)
    inter = A.blind_points()
    inter = inter[inter.group == "inter"].copy()
    inter["combo"] = _combo(inter)
    stats = {"n_points": n_all, "combo_counts": {c: int(cnt[c]) for c in combos},
             "combo_share": {c: round(float(cnt[c] / n_all), 3) for c in combos},
             "absent_combos": [c for c in ["WE"] if c not in combos], "station_total": tot,
             "exclusive_total": int(sum(cnt[c] for c in combos if len(c) == 1)),
             "inter_combo_counts": inter.combo.value_counts().to_dict(), "n_inter": int(len(inter))}
    P.save(fig, "q3", "Q3-12_集合覆盖UpSet图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-13 贪心与精确的增量覆盖曲线
# ---------------------------------------------------------------------------
def q3_13():
    """横轴 = 选用站数，纵轴 = 仍未覆盖的直达盲区采样点数（对称对数刻度，0 在底部）。
    贪心：每步选新增覆盖最多的候选站；k 站最大覆盖：精确枚举；本文三站按增量排序（N → W → E）。"""
    sc = A.set_cover()
    n = int(sc["n_points"])
    fig, ax, pal = P.figure("q3", (107, 78))
    g_left = n - np.cumsum(np.r_[0, sc["greedy_gain"]])
    k_opt = n - np.r_[0, sc["maxcov"]]
    sel_left = n - np.cumsum(np.r_[0, sc["sel_gain"]])
    kg = np.arange(len(g_left))
    grey = pal.line["base"]
    ax.plot(kg, g_left, color=grey, lw=1.2, marker="s", ms=4.6, mfc=pal.fill["base"], mec=grey, mew=1.0, zorder=3,
            label=f"贪心选站（{len(g_left) - 1} 站）")
    ax.plot(np.arange(len(k_opt)), k_opt, color="#2F2F2F", lw=0.9, ls=(0, (1.2, 1.4)), zorder=2.5,
            label="k 站最大覆盖（精确枚举）")
    ax.plot(np.arange(len(sel_left)), sel_left, color="#2F2F2F", lw=1.2, zorder=3.2, label="本文三站（精确集合覆盖）")
    for k, s in enumerate(sc["sel_order"], start=1):
        ax.plot(k, sel_left[k], ls="", marker="v", ms=7.5, mfc=pal.fill[str(s)], mec=pal.line[str(s)], mew=1.0,
                zorder=4)
        dy = {1: (6, 2), 2: (6, 2), 3: (6, 4)}[k]
        ax.annotate(f"+{s} 站", (k, sel_left[k]), xytext=dy, textcoords="offset points", ha="left", va="bottom",
                    fontsize=7, color=pal.line[str(s)], zorder=5)
    for k in range(1, len(g_left)):
        if g_left[k] == 0:                         # 0 由纵轴刻度读出，不再标注
            continue
        ax.annotate(DA.fmt_int(g_left[k]), (k, g_left[k]), xytext=(0, -8), textcoords="offset points", ha="center",
                    va="top", fontsize=6.8, color=grey, zorder=5)
    ax.annotate(DA.fmt_int(k_opt[2]), (2, k_opt[2]), xytext=(-5, 0), textcoords="offset points", ha="right",
                va="center", fontsize=6.8, color="#2F2F2F", zorder=5)
    ax.set_yscale("symlog", linthresh=1.0, linscale=0.6)
    ax.set_ylim(-0.25, 6000)
    ax.set_yticks([0, 1, 10, 100, 1000])
    ax.set_yticklabels(["0", "1", "10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xlim(-0.2, len(g_left) - 0.6)
    ax.set_xticks(kg)
    ax.set_xlabel("选用站数")
    ax.set_ylabel("未覆盖的盲区采样点数")
    P.light_grid(ax, axis="y")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], ls="", marker="v", ms=7, mfc="#D9D9D9", mec="#6B6B6B", mew=1.0))
    labels.append("新增的站（颜色 = 站）")
    P.legend_top(ax, handles=handles, labels=labels, ncol=2, center=True, fontsize=7.5, handlelength=2.0)
    c = A.candidates()
    stats = {"n_points": n, "n_candidates": int(sc["n_candidates"]), "n_backhaul_ok": int(sc["n_backhaul_ok"]),
             "milp_min_stations": int(sc["milp_n"]), "greedy_stations": int(len(sc["greedy"])),
             "greedy_gain": sc["greedy_gain"].tolist(), "greedy_uncovered": g_left.tolist(),
             "maxcov_k1_k2_k3": sc["maxcov"].tolist(), "opt_uncovered": k_opt.tolist(),
             "selected_order": [str(s) for s in sc["sel_order"]], "selected_gain": sc["sel_gain"].tolist(),
             "selected_uncovered": sel_left.tolist(), "n_unique_cover_sets": int(sc["n_unique_sets"]),
             "greedy_sites": [{"lon": round(float(c["lon"][i]), 5), "lat": round(float(c["lat"][i]), 5),
                               "n_cov": int(c["n_cov"][i])} for i in sc["greedy"]]}
    P.save(fig, "q3", "Q3-13_贪心与精确覆盖曲线", stats=stats)


# ---------------------------------------------------------------------------
# Q3-14 候选点价值图
# ---------------------------------------------------------------------------
def q3_14():
    """66 868 个候选悬停点（每 3 个像元一个，约 90 m）的价值：颜色 = 离地 300 m 悬停时可服务的直达盲区采样点数；
    斜线 = 回传不可用的候选点；倒三角 = 本文三站，带数字的圆 = 贪心法依次选出的 5 个站。"""
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    c = A.candidates()
    sc = A.set_cover()
    rows, cols = np.unique(c["row"]), np.unique(c["col"])
    ri = np.searchsorted(rows, c["row"])
    ci = np.searchsorted(cols, c["col"])
    V = np.full((len(rows), len(cols)), np.nan)
    V[ri, ci] = np.where(c["backhaul_ok"], c["n_cov"], np.nan)
    bad = np.zeros_like(V)
    bad[ri, ci] = (~c["backhaul_ok"]).astype(float)
    dem = A.io.scenario().dem
    lon_c = dem.x0 + (cols + 0.5) * dem.px
    lat_c = dem.y0 - (rows + 0.5) * dem.px
    h = 1.5 * dem.px
    ext_r = (lon_c.min() - h, lon_c.max() + h, lat_c.min() - h, lat_c.max() + h)
    fig, ax, pal = P.figure("q3", (160, 136))
    ext = geo.study_extent()
    geo.basemap(ax, extent=ext, tint="warm", roads=False, settlements=False, fade_outside=0.0)
    cmap = LinearSegmentedColormap.from_list("v", pal.seq[10:236])
    norm = Normalize(0, 3000)
    rgba = cmap(norm(np.nan_to_num(V, nan=0.0)))
    rgba[..., 3] = np.where(np.isfinite(V), 0.88, 0.0)
    im = ax.imshow(rgba, extent=ext_r, origin="upper", interpolation="nearest", zorder=1.6, rasterized=True)
    im.set_gid("basemap")
    LON, LAT = np.meshgrid(lon_c, lat_c)
    ax.contourf(LON, LAT, bad, levels=[0.5, 1.5], colors=["white"], alpha=0.45, zorder=1.64)
    ax.contourf(LON, LAT, bad, levels=[0.5, 1.5], colors="none", hatches=["///"], zorder=1.65)
    ax.contour(LON, LAT, bad, levels=[0.5], colors=[pal.line["infeasible"]], linewidths=[0.5], zorder=1.66)
    DA.fade_outside(ax, ext, alpha=0.40, zorder=1.7)
    geo.draw_boundary(ax)
    DA.areas(ax, ms=4.0, fontsize=7, offsets=AREA_OFF)
    st = A.D.stations()
    for _sid, r in st.iterrows():                    # 站点下垫白色大三角，避免与蓝色底图混在一起
        ax.plot(r.lon, r.lat, ls="", marker="v", ms=11, mfc="white", mec="white", zorder=7.1)
    geo.draw_stations(ax, offsets=STATION_OFF, ms=8.5)
    # 贪心站：真实位置画小黑点，序号偏移标注（第 2、5 站与 E 站相距约 0.5 km，避免互相遮挡）
    goff = {1: (0.0030, -0.0030), 2: (-0.0034, 0.0030), 3: (0.0030, 0.0030), 4: (0.0030, 0.0), 5: (0.0034, 0.0030)}
    for k, i in enumerate(sc["greedy"], start=1):
        ax.plot(c["lon"][i], c["lat"][i], ls="", marker="o", ms=5.2, mfc="#1F1F1F", mec="white", mew=0.9, zorder=7.9)
        dx, dy = goff[k]
        ax.text(c["lon"][i] + dx, c["lat"][i] + dy, f"G{k}", ha="left" if dx > 0 else "right", va="center",
                fontsize=7.5, fontweight="bold", color="#1F1F1F", path_effects=geo.HALO, zorder=7.95)
    DA.hub(ax, label="G01")
    DA.finish_map(ax, ext)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    P.colorbar(fig, sm, ax, ticks=[0, 1000, 2000, 3000], label="可服务的直达盲区采样点数", shrink=0.62)
    handles = [DA.h_hub(label="网关 G01"),
               Line2D([], [], ls="", marker="v", ms=8, mfc="#D9D9D9", mec="#5B5B5B", mew=0.9, label="本文三站"),
               Line2D([], [], ls="", marker="o", ms=5.2, mfc="#1F1F1F", mec="white", mew=0.9,
                      label="贪心选站 G1–G5"),
               Patch(fc="#F4F2EF", ec=pal.line["infeasible"], hatch="///", lw=0.5, label="回传不可用"),
               DA.h_need(ms=4.0), DA.h_direct(ms=4.0)]
    DA.map_legend(ax, handles, loc="upper left")
    ok = c["backhaul_ok"]
    top = np.argsort(-np.where(ok, c["n_cov"], -1))[:1]
    stats = {"n_candidates": int(len(ok)), "n_backhaul_ok": int(ok.sum()),
             "n_cov_backhaul_ok": {"max": int(c["n_cov"][ok].max()), "median": float(np.median(c["n_cov"][ok])),
                                   "share_zero": round(float((c["n_cov"][ok] == 0).mean()), 3)},
             "best_single": {"lon": round(float(c["lon"][top[0]]), 5), "lat": round(float(c["lat"][top[0]]), 5),
                             "n_cov": int(c["n_cov"][top[0]])},
             "selected_n_cov": {s: int(A.blind_points().query("group == 'radial'")[f"cov_{s}"].sum()) for s in SIDS},
             "greedy_sites": [{"order": k, "lon": round(float(c["lon"][i]), 5), "lat": round(float(c["lat"][i]), 5),
                               "n_cov": int(c["n_cov"][i]), "gain": int(g)}
                              for k, (i, g) in enumerate(zip(sc["greedy"], sc["greedy_gain"], strict=True), start=1)],
             "grid": f"{len(rows)}×{len(cols)}（每 3 像元）"}
    P.save(fig, "q3", "Q3-14_候选点价值图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-15 覆盖率—悬停高度曲线
# ---------------------------------------------------------------------------
def q3_15():
    """上：三个入选站址降到不同离地高度时对直达盲区采样点的覆盖率，顶部一行为该高度下重新选站所需的最少站数；
    下：粗网格（每 10 像元）候选站中回传可用的比例（300 m 一档由本图补算，与其余高度同一网格）。"""
    sens = A.D.comm_table("sensitivity_agl.csv").sort_values("agl_m")
    cb300 = A.coarse_backhaul_300()
    n_c = sens.set_index("agl_m").n_candidates.to_dict()
    bh = sens.set_index("agl_m").backhaul_ok.to_dict()
    coarse_n = int(sens[sens.grid_step_cells == 10].n_candidates.iloc[0])
    n_c[300.0], bh[300.0] = cb300["n_candidates"], cb300["backhaul_ok"]
    fig, (ax, bx), pal = P.subplots("q3", (107, 88), 2, 1, sharex=True, gridspec_kw={"height_ratios": [2.0, 1.0]})
    x = sens.agl_m.to_numpy()
    y = 100 * sens.selected_sites_coverage.to_numpy()
    ax.axvspan(287, 313, color=pal.fill["band"], lw=0, zorder=0)
    ax.plot(x, y, color="#2F2F2F", lw=1.2, marker="o", ms=4.8, mfc="white", mec="#2F2F2F", mew=1.0, zorder=3)
    ax.plot(300, 100 * float(sens.set_index("agl_m").loc[300.0, "selected_sites_coverage"]), ls="", marker="D", ms=6.5,
            mfc=pal.fill["ours"], mec=pal.line["ours"], mew=1.0, zorder=4)
    for xi, yi in zip(x, y, strict=True):
        ax.annotate(f"{yi:.1f}", (xi, yi), xytext=(0, -9), textcoords="offset points", ha="center", va="top",
                    fontsize=7, zorder=5)
    ax.set_ylim(93.2, 101.8)
    ax.set_yticks([94, 96, 98, 100])
    ax.set_ylabel("入选站址覆盖率 / %")
    P.light_grid(ax, axis="y")
    for xi, k in zip(x, sens.min_stations, strict=True):
        ax.text(xi, 101.35, f"{k}", ha="center", va="center", fontsize=7.5, color="#5B544C")
    ax.text(91, 101.35, "最少站数", ha="right", va="center", fontsize=7.5, color="#5B544C")
    ax.spines["left"].set_bounds(93.2, 100.4)          # 纵轴线只画到数据范围，上方一行留给"最少站数"
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    share = np.array([100 * bh[a] / n_c[a] for a in x])
    bx.bar(x, share, width=22, color="#D6CFC6", edgecolor="#A39A8E", lw=0.6, zorder=2)
    for xi, si in zip(x, share, strict=True):
        bx.text(xi, si + 1.0, f"{si:.1f}", ha="center", va="bottom", fontsize=7)
    bx.set_ylim(0, 40)
    bx.set_yticks([0, 20, 40])
    bx.set_ylabel("回传可用 / %", fontsize=8)
    bx.set_xticks(x)
    bx.set_xlim(80, 320)
    bx.spines["bottom"].set_bounds(100, 300)
    bx.set_xlabel("悬停离地高度 / m")
    P.light_grid(bx, axis="y")
    handles = [Line2D([], [], color="#2F2F2F", lw=1.2, marker="o", ms=4.8, mfc="white", mec="#2F2F2F", mew=1.0),
               Line2D([], [], ls="", marker="D", ms=6.5, mfc=pal.fill["ours"], mec=pal.line["ours"], mew=1.0),
               Patch(fc="#D6CFC6", ec="#A39A8E", lw=0.6)]
    P.legend_fig(fig, handles, ["入选站址覆盖率", "本文取值 300 m", f"回传可用候选点（{DA.fmt_int(coarse_n)} 个）"],
                 ncol=3, fontsize=7.5)
    stats = {"agl_m": x.tolist(), "selected_coverage_pct": np.round(y, 2).tolist(),
             "min_stations": sens.min_stations.tolist(), "uncoverable_points": sens.uncoverable_points.tolist(),
             "coarse_grid_n": coarse_n, "backhaul_ok_coarse": {int(a): int(bh[a]) for a in x},
             "backhaul_ok_share_pct": np.round(share, 1).tolist(),
             "fine_grid_300m": {"n_candidates": int(sens.set_index("agl_m").loc[300.0, "n_candidates"]),
                                "backhaul_ok": int(sens.set_index("agl_m").loc[300.0, "backhaul_ok"])}}
    P.save(fig, "q3", "Q3-15_覆盖率悬停高度曲线", stats=stats)


# ---------------------------------------------------------------------------
# Q3-16 回传链路余量图
# ---------------------------------------------------------------------------
def q3_16():
    """横轴 = 站到 G01 的三维距离，纵轴 = 视距余隙（悬停海拔 − 该处对 G01 的最低可见海拔，> 0 为视距）。
    视距时回传门限 19.83 km（在图右侧之外），非视距时 6.27 km：右下角斜线区不可用。标注为回传余量（dB）。"""
    rp = A.D.comm_table("relay_profiles.csv").set_index("station_id")
    rp["clear"] = rp.hover_alt_m - rp.backhaul_mva_m
    sp = A.specs()["backhaul"]
    rp["lim"] = np.where(rp.backhaul_visible, sp["d_los"], sp["d_obs"])
    rp["margin_db"] = 20 * np.log10(rp.lim / rp.backhaul_d_m)
    fig, ax, pal = P.figure("q3", (107, 80))
    x0, x1, y0, y1 = 3.5, 7.0, -260, 260
    d_obs = sp["d_obs"] / 1000
    ax.add_patch(Rectangle((d_obs, y0), x1 - d_obs, -y0, fc=pal.fill["infeasible"], ec="none", zorder=0.5))
    ax.add_patch(Rectangle((d_obs, y0), x1 - d_obs, -y0, fc="none", ec=pal.line["infeasible"], lw=0, hatch="///",
                           zorder=0.6))
    ax.axhline(0, color="#5B544C", lw=0.8, zorder=1)
    ax.plot([d_obs, d_obs], [y0, 0], color="#2A2622", lw=0.9, ls=(0, (4, 1.6, 1, 1.6)), zorder=1.2)
    ax.text(d_obs - 0.05, y0 + 12, f"非视距门限 {d_obs:.2f} km", ha="right", va="bottom", fontsize=7, color="#2A2622",
            zorder=5)
    ax.text(x0 + 0.05, 8, "视距", ha="left", va="bottom", fontsize=7.5, color="#5B544C")
    ax.text(x0 + 0.05, -8, "非视距", ha="left", va="top", fontsize=7.5, color="#5B544C")
    alt = rp[~rp.selected]
    ax.plot(alt.backhaul_d_m / 1000, alt.clear, ls="", marker="v", ms=5.0, mfc="#D9D4CD", mec="#8C8478", mew=0.7,
            zorder=3)
    off = {"W": (7, -5), "E": (7, -4), "N": (-6, 6)}
    for sid in SIDS:
        r = rp.loc[sid]
        ax.plot(r.backhaul_d_m / 1000, r.clear, ls="", marker="v", ms=9.5, mfc=pal.fill[sid], mec=pal.line[sid],
                mew=1.0, zorder=4)
        dx, dy = off[sid]
        ax.annotate(f"{sid} 站  {r.margin_db:.2f} dB", (r.backhaul_d_m / 1000, r.clear), xytext=(dx, dy),
                    textcoords="offset points", ha="left" if dx > 0 else "right", va="bottom" if dy > 0 else "top",
                    fontsize=7.5, color=pal.line[sid], path_effects=geo.HALO, zorder=5)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("回传三维距离 / km")
    ax.set_ylabel("视距余隙 / m")
    ax.set_yticks([-200, -100, 0, 100, 200])
    ax.set_yticklabels(["−200", "−100", "0", "100", "200"])
    P.light_grid(ax, axis="both")
    handles = [Line2D([], [], ls="", marker="v", ms=8, mfc="#BDBDBD", mec="#5B5B5B", mew=1.0),
               Line2D([], [], ls="", marker="v", ms=5.0, mfc="#D9D4CD", mec="#8C8478", mew=0.7),
               Patch(fc=pal.fill["infeasible"], ec=pal.line["infeasible"], hatch="///", lw=0.5)]
    P.legend_top(ax, handles=handles, labels=["本文三站（标注为回传余量）", "备选站 ALT1–ALT9",
                                              f"回传不可用（视距门限 {sp['d_los'] / 1000:.2f} km 在图外）"],
                 ncol=2, center=True, fontsize=7.5)
    stats = {s: {"backhaul_d_km": round(float(rp.loc[s, "backhaul_d_m"]) / 1000, 3),
                 "visible": bool(rp.loc[s, "backhaul_visible"]), "clearance_m": round(float(rp.loc[s, "clear"]), 1),
                 "limit_km": round(float(rp.loc[s, "lim"]) / 1000, 2), "margin_db": round(float(rp.loc[s, "margin_db"]), 2),
                 "distance_slack_km": round(float(rp.loc[s, "lim"] - rp.loc[s, "backhaul_d_m"]) / 1000, 2)}
             for s in rp.index}
    stats["E_alternatives"] = A.e_alternatives()
    P.save(fig, "q3", "Q3-16_回传链路余量图", stats=stats)


FIGS = [("Q3-09", q3_09), ("Q3-10", q3_10), ("Q3-11", q3_11), ("Q3-12", q3_12), ("Q3-13", q3_13), ("Q3-14", q3_14),
        ("Q3-15", q3_15), ("Q3-16", q3_16)]
