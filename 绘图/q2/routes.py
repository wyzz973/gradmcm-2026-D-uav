"""问题二 A 组：运输路线与空间（Q2-01 ~ Q2-05）。"""
from __future__ import annotations

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from common import geo
from common import plot as P
from q2 import calc_a as CA
from q2 import data as D
from q2 import draw_a as DA

# 问题二地图范围（经纬度）：只取服务区所在的中部，航线束更清楚
EXTENT = (109.150, 109.300, 22.988, 23.093)
# Q2-01 服务区标签偏移（经纬度；第三项为对齐方式），避开航线束，由看图逐个调定
LABEL_Q201 = {
    "S001": (0.0042, -0.0008), "S005": (0.0, 0.0042), "S011": (-0.0035, 0.0035),
}


def _map_ticks(ax):
    from matplotlib.ticker import FuncFormatter
    ax.set_xticks([109.15, 109.20, 109.25, 109.30])
    ax.set_yticks([23.00, 23.03, 23.06, 23.09])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}°E"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}°N"))
    ax.tick_params(labelsize=7.5)


def _km_per_pt(fig, ax) -> float:
    """地图上 1 pt 对应的水平距离（km）。"""
    fig.canvas.draw()
    w_pt = ax.get_window_extent().width * 72 / fig.dpi
    lo0, lo1 = ax.get_xlim()
    return (lo1 - lo0) * CA.KM_LON * CA._origin()[2] / w_pt


# ---------------------------------------------------------------------------
# Q2-01 路线地图
# ---------------------------------------------------------------------------
def _lw(kg: float) -> float:
    """线宽（pt）= 该航段起飞时的载荷。空载航段用细虚线。"""
    return 0.65 + 0.03 * kg


def q2_01():
    """淡雅分层设色晕渲底图 + 25 个架次的航线：同一航段上的多个架次并排成束（两端收拢到节点）；
    色相 = 机型，线宽 = 该航段的载荷；多点架次沿途加箭头表示访问顺序，空载返程为细虚线。"""
    fig, ax, pal = P.figure("q2", (160, 116))
    geo.basemap(ax, extent=EXTENT)
    kpp = _km_per_pt(fig, ax)
    nd = D.nodes()
    xy = {n: np.array(CA.to_km(nd.loc[n, "lon"], nd.loc[n, "lat"]), float) for n in nd.index}
    # 航段"通行"：单点架次一条（往返同线），多点架次每段一条
    trav = []
    for s in D.solution().sorties:
        if len(s.stops) == 1:
            trav.append({"sid": s.sortie_id, "t": s.type_id, "u": "O01", "v": s.stops[0].area_id,
                         "kg": s.weight_kg, "multi": False, "k": 0, "t0": s.start_s})
        else:
            for k, lg in enumerate(s.legs):
                trav.append({"sid": s.sortie_id, "t": s.type_id, "u": lg.frm, "v": lg.to, "kg": lg.payload_kg,
                             "multi": True, "k": k, "t0": s.start_s})
    by_edge = {}
    for tr in trav:
        by_edge.setdefault(tuple(sorted((tr["u"], tr["v"]))), []).append(tr)
    gap_pt, taper_km = 0.45, 0.55
    order_t = {t: i for i, t in enumerate(D.TYPES)}
    for lst in by_edge.values():
        lst.sort(key=lambda r: (order_t[r["t"]], r["t0"], r["k"]))
    # 从 O01 出发方位几乎相同（< 3°）的航段合成一条"走廊"统一排布，线条并排而不重叠（如 S001 / S009 / S002）
    bear = {e: np.degrees(np.arctan2(*(xy[e[1]] - xy[e[0]]))) % 360 for e in by_edge if e[0] == "O01"}
    corridors, cur = [], []
    for e in sorted(bear, key=bear.get):
        if cur and bear[e] - bear[cur[-1]] > 3.0:
            corridors.append(cur)
            cur = []
        cur.append(e)
    corridors.append(cur)
    # 走廊内远处的航段排在逆时针一侧，最近服务区的线束在顺时针一侧收拢，其右侧留给标签
    dist = {e: float(np.hypot(*(xy[e[1]] - xy[e[0]]))) for e in bear}
    corridors = [sorted(c, key=lambda e: -dist[e]) for c in corridors]
    corridors += [[e] for e in by_edge if e[0] != "O01"]
    offset = {}
    for cor in corridors:
        lst = [r for e in cor for r in by_edge[e]]
        occ = [(_lw(r["kg"]) if r["kg"] > 0 else 0.7) + 0.9 + gap_pt for r in lst]   # 线宽 + 描边 + 间隙（pt）
        cen = np.cumsum(occ) - np.array(occ) / 2 - sum(occ) / 2
        for r, c in zip(lst, cen, strict=True):
            offset[id(r)] = float(c)
    n_arrows = 0
    for (a, b), lst in by_edge.items():
        widths = [_lw(r["kg"]) if r["kg"] > 0 else 0.7 for r in lst]
        pa, pb = xy[a], xy[b]
        L = float(np.hypot(*(pb - pa)))
        ux = (pb - pa) / L
        nrm = np.array([ux[1], -ux[0]])                            # 顺时针一侧为正
        u = np.linspace(0, 1, 120)
        s_km = u * L
        far = max(taper_km, 0.45 * L) if a == "O01" else taper_km      # 远端缓慢收拢，途经近处服务区时仍保持并排
        ramp = np.clip(np.minimum(s_km / taper_km, (L - s_km) / far), 0, 1)
        ramp = ramp * ramp * (3 - 2 * ramp)
        for r, w in zip(lst, widths, strict=True):
            off = offset[id(r)]
            path = pa[None, :] + np.outer(s_km, ux) + np.outer(ramp * off * kpp, nrm)
            lon, lat = CA.to_lonlat(path[:, 0], path[:, 1])
            fc, ec = pal.fill[r["t"]], pal.line[r["t"]]
            if r["kg"] > 0:
                ax.plot(lon, lat, color=fc, lw=w, solid_capstyle="round", zorder=4 + 0.01 * w,
                        path_effects=[pe.Stroke(linewidth=w + 0.9, foreground=ec), pe.Normal()])
            else:
                ax.plot(lon, lat, color=ec, lw=0.8, ls=(0, (2.6, 1.6)), zorder=4.2)
            if r["multi"]:                                   # 箭头：航段中点，沿飞行方向
                fwd = r["u"] == a
                i0, i1 = (54, 66) if fwd else (66, 54)
                ax.add_patch(FancyArrowPatch((lon[i0], lat[i0]), (lon[i1], lat[i1]), arrowstyle="-|>",
                                             mutation_scale=8.5, color=ec, lw=0.0, shrinkA=0, shrinkB=0,
                                             zorder=4.6))
                n_arrows += 1
    geo.draw_areas(ax, ms=5.2, zorder=6, labels=False)
    DA.area_labels(ax, LABEL_Q201)
    geo.draw_hub(ax, label="O01", ms=12.5)
    _map_ticks(ax)
    geo.scale_bar(ax, km=2, loc=(0.035, 0.045))
    geo.north_arrow(ax, loc=(0.955, 0.84))
    # 图例（坐标区上方两行）
    wkg = [20, 45, 70]
    handles = [Line2D([], [], color=pal.fill[t], lw=2.4, solid_capstyle="butt", label=f"{t} 型",
                      path_effects=[pe.Stroke(linewidth=3.3, foreground=pal.line[t]), pe.Normal()]) for t in D.TYPES]
    handles += [Line2D([], [], color="#7A7268", lw=0.0, marker=">", ms=4.5, mfc="#7A7268", mec="none",
                       label="多点架次飞行方向")]
    handles += [Line2D([], [], color="#CFC8BE", lw=_lw(k), solid_capstyle="butt", label=f"载荷 {k} kg",
                       path_effects=[pe.Stroke(linewidth=_lw(k) + 0.9, foreground="#7A7268"), pe.Normal()])
                for k in wkg]
    handles += [Line2D([], [], color="#7A7268", lw=0.8, ls=(0, (2.6, 1.6)), label="多点架次空载返程")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, fontsize=7.5,
                 handlelength=2.4, columnspacing=1.6, pad=0.015)
    geo.side_colorbars(fig, ax, [(geo.elevation_mappable(), [100, 300, 500, 700], "地面高程 / m")],
                       top=0.80, bottom=0.20)
    s = D.sorties()
    lg = CA.legs()
    stats = {"sorties": len(s), "by_type": s.type_id.value_counts().sort_index().to_dict(),
             "multi_stop": int((s.n_stops > 1).sum()),
             "multi_stop_by_type": s[s.n_stops > 1].type_id.value_counts().sort_index().to_dict(),
             "multi_routes": s[s.n_stops > 1].set_index("sortie_id").areas.str.replace(",", "→").to_dict(),
             "payload_range_kg": {t: [float(g.weight_kg.min()), float(g.weight_kg.max())] for t, g in s.groupby("type_id")},
             "kg_by_type": s.groupby("type_id").weight_kg.sum().to_dict(),
             "sorties_per_edge_max": max(len(v) for v in by_edge.values()),
             "busiest_edge": "-".join(max(by_edge, key=lambda k: len(by_edge[k]))),
             "area_sorties": s.assign(a=s.areas.str.split(",")).explode("a").groupby("a").size().to_dict(),
             "route_km_total": round(float(lg.d_km.sum()), 2), "arrows": n_arrows}
    P.save(fig, "q2", "Q2-01_路线地图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-02 Marey 时—距图
# ---------------------------------------------------------------------------
def q2_02():
    """列车运行图式的时—距图：横轴为时刻，纵轴为到 O01 的水平距离；15 个服务区为水平细线，
    每个架次一条"去程—交接平台—回程"折线（色相 = 机型），标记为各站交付时刻（交接结束）。"""
    fig, ax, pal = P.figure("q2", (160, 100))
    dist = CA.area_dist_km()
    sol = D.solution()
    mk = float(D.sorties().return_s.max())
    tmax = 1000 * np.ceil(mk / 1000)
    for d in dist.values:
        ax.plot([0, tmax], [d, d], color="#E6E2DC", lw=0.55, zorder=0.5, label="_legend_grid")
    for s in sorted(sol.sorties, key=lambda x: (x.type_id, x.start_s)):
        t, d = CA.marey_track(s)
        ax.plot(t, d, color=pal.line[s.type_id], lw=0.95, zorder=2 + 0.1 * D.TYPES.index(s.type_id),
                solid_joinstyle="round")
    st = CA.stops()
    for r in st.itertuples():
        ax.plot(r.done_s, dist[r.area_id], ls="", marker=pal.extra["markers"][r.type_id], ms=3.6,
                mfc=pal.fill[r.type_id], mec=pal.line[r.type_id], mew=0.7, zorder=3)
    ax.plot([mk, mk], [0, 8.9], color=pal.ref, lw=0.7, ls=(0, (4, 2.5)), zorder=1, label="_legend_ref")
    ax.text(mk - 45, 8.52, f"全部完成 {mk:.1f} s", ha="right", va="bottom", fontsize=7.5, color="#555555")
    DA.time_axis(ax, tmax)
    ax.set_ylim(-0.18, 8.95)
    ax.set_yticks(np.arange(0, 9, 2))
    ax.spines["left"].set_bounds(0, 8)
    ax.set_ylabel("到 O01 的水平距离 / km")
    # 右侧服务区标签：几乎重合的合并，其余竖直避让，被推开的用细引线连到对应水平线
    groups = []
    for a, d in dist.sort_values().items():
        if groups and d - groups[-1][1] < 0.06:
            groups[-1][0].append(a)
            groups[-1][1] = (groups[-1][1] * (len(groups[-1][0]) - 1) + d) / len(groups[-1][0])
        else:
            groups.append([[a], d])
    fig.canvas.draw()
    bb = ax.get_window_extent()
    km_per_px = (ax.get_ylim()[1] - ax.get_ylim()[0]) / bb.height
    gap = 8.6 * fig.dpi / 72 * km_per_px                   # 标签行距（约 8.6 pt）
    ys = DA.spread([g[1] for g in groups], gap, lo=0.2, hi=8.6)
    trans = ax.get_yaxis_transform()
    for (names, d), yl in zip(groups, ys, strict=True):
        lab = " / ".join(sorted(names))
        ax.text(1.025, yl, lab, transform=trans, ha="left", va="center", fontsize=7, clip_on=False)
        ax.plot([1.0, 1.02], [d, yl], transform=trans, color="#B5AEA4", lw=0.5, clip_on=False, label="_legend_lead")
    from matplotlib.legend_handler import HandlerTuple
    handles = [Line2D([], [], color=pal.line[t], lw=0.95, label=f"{t} 型架次") for t in D.TYPES]
    marks = tuple(Line2D([], [], ls="", marker=pal.extra["markers"][t], ms=3.6, mfc=pal.fill[t], mec=pal.line[t],
                         mew=0.7) for t in D.TYPES)
    handles += [marks, Line2D([], [], color="#E6E2DC", lw=0.8)]
    labels = [f"{t} 型架次" for t in D.TYPES] + ["交付时刻", "服务区所在距离"]
    P.legend_top(ax, handles=handles, labels=labels, ncol=5, fontsize=7.5, handlelength=2.0, columnspacing=1.2,
                 handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    s = D.sorties()
    first_wave = s[s.start_s < 1e-6]
    stats = {"makespan_s": round(mk, 1), "first_wave": int(len(first_wave)),
             "first_wave_types": first_wave.type_id.value_counts().sort_index().to_dict(),
             "later_start_range_s": [round(float(s[s.start_s > 0].start_s.min()), 1),
                                     round(float(s.start_s.max()), 1)],
             "area_dist_km": dist.round(2).to_dict(),
             "first_delivery_s": round(float(st.done_s.min()), 1), "last_delivery_s": round(float(st.done_s.max()), 1),
             "max_drones_busy": int(max(((s.start_s <= t) & (s.return_s > t)).sum() for t in s.start_s)),
             "area_first_served_s": st.groupby("area_id").done_s.min().round(1).to_dict()}
    P.save(fig, "q2", "Q2-02_时距图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-03 多点架次合并收益
# ---------------------------------------------------------------------------
_METRICS = [("energy", "总能耗"), ("drone_s", "无人机占用"), ("battery_s", "电池占用"),
            ("last_done_s", "末站交付耗时")]


def q2_03():
    """6 个多点架次若拆成同机型、同货箱的单点架次，各项指标相对合并架次的变化（%）。
    每行一项指标，每个点是一个多点架次（色相与标记 = 机型）；金色竖线（0）即合并架次本身。"""
    sp = CA.split_eval().sort_values("start_s")
    fig, ax, pal = P.figure("q2", (107, 66))
    y0 = np.arange(len(_METRICS))[::-1].astype(float)
    xl = (-60, 100)
    pct = {m: 100 * (sp[f"split_{m}"] / sp[m] - 1) for m in [k for k, _ in _METRICS] + ["sorties"]}
    ranges = {m: (float(v.min()), float(v.max())) for m, v in pct.items()}
    for yi, (m, _) in zip(y0, _METRICS, strict=True):
        lo, hi = ranges[m]
        ax.plot([min(0, lo), max(0, hi)], [yi, yi], color="#EFECE8", lw=6, solid_capstyle="round", zorder=1,
                label="_legend_bg")
    ax.axvline(0, color=pal.line["ours"], lw=1.1, zorder=2)
    ax.set_yticks(y0, [n for _, n in _METRICS])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(*xl)
    ax.set_ylim(-0.6, len(_METRICS) - 0.35)
    ax.set_xticks([-60, -40, -20, 0, 20, 40, 60, 80])
    ax.spines["bottom"].set_bounds(-60, 80)
    ax.set_xlabel("拆成单点架次后相对合并架次的变化 / %")
    P.light_grid(ax, axis="x")
    handles = DA.type_handles(pal, types=[t for t in D.TYPES if t in set(sp.type_id)], ms=5.0)
    handles += [Line2D([], [], color=pal.line["ours"], lw=1.1, label="本文方案：合并架次")]
    P.legend_fig(fig, handles, ncol=4, fontsize=7.5, handlelength=1.5, columnspacing=1.2)
    fig.canvas.draw()                                         # 布局定稿后再按显示尺寸排蜂群
    bb = ax.get_window_extent()
    px_per_x = bb.width / (xl[1] - xl[0])
    px_per_y = bb.height / (ax.get_ylim()[1] - ax.get_ylim()[0])
    r_px = 2.9 * fig.dpi / 72
    for yi, (m, _) in zip(y0, _METRICS, strict=True):
        v = pct[m].values
        off = DA.swarm(v * px_per_x, r_px) / px_per_y
        for (_, r), val, dy in zip(sp.iterrows(), v, off, strict=True):
            ax.plot(val, yi + dy, ls="", marker=pal.extra["markers"][r.type_id], ms=5.0, mfc=pal.fill[r.type_id],
                    mec=pal.line[r.type_id], mew=0.8, zorder=3)
        lo, hi = ranges[m]
        txt = f"{hi:+.0f}%" if hi - lo < 0.5 else f"{lo:+.0f}%～{hi:+.0f}%"
        ax.text(max(hi, 0) + 6, yi, txt.replace("-", "−"), ha="left", va="center", fontsize=7.5, color="#555555")
    stats = {"sorties": sp.sortie_id.tolist(), "routes": dict(zip(sp.sortie_id, sp.route, strict=True)),
             "pct_range": {m: [round(a, 1), round(b, 1)] for m, (a, b) in ranges.items()},
             "pct": {m: dict(zip(sp.sortie_id, v.round(1), strict=True)) for m, v in pct.items()},
             "abs": {r.sortie_id: {"energy_kwh": [round(r.energy, 3), round(r.split_energy, 3)],
                                   "drone_s": [round(r.drone_s, 1), round(r.split_drone_s, 1)],
                                   "battery_s": [round(r.battery_s, 1), round(r.split_battery_s, 1)],
                                   "last_done_s": [round(r.last_done_s, 1), round(r.split_last_done_s, 1)],
                                   "d_km": [round(r.d_km, 2), round(r.split_d_km, 2)]}
                     for r in sp.itertuples()},
             "sum_saved": {"energy_kwh": round(float((sp.split_energy - sp.energy).sum()), 2),
                           "drone_s": round(float((sp.split_drone_s - sp.drone_s).sum()), 1),
                           "battery_s": round(float((sp.split_battery_s - sp.battery_s).sum()), 1),
                           "sorties": int((sp.split_sorties - sp.sorties).sum())},
             "last_stop_delay_s": [round(float((sp.last_done_s - sp.split_last_done_s).min()), 1),
                                   round(float((sp.last_done_s - sp.split_last_done_s).max()), 1)],
             "split_all_feasible": bool(sp.split_feasible.all())}
    P.save(fig, "q2", "Q2-03_多点架次合并收益图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-04 硬时限余量地图
# ---------------------------------------------------------------------------
def q2_04():
    """各服务区按硬时限箱的最小余量着色（余量越小颜色越深），点面积 = 需求质量。"""
    fig, ax, pal = P.figure("q2", (107, 84))
    geo.basemap(ax, extent=EXTENT)
    d = D.deliveries()
    slack = d.groupby("area_id").hard_slack_s.min()
    dl = d.groupby("area_id").hard_deadline_s.min()
    kg = D.boxes().groupby("area_id").weight_kg.sum()
    nd = D.nodes()
    from matplotlib.colors import LogNorm
    cmap = LinearSegmentedColormap.from_list("w_r", pal.extra["seq_warm"][::-1][:240])
    norm = LogNorm(300, 8000)                                   # 对数色标：拉开 400–2000 s 的紧余量
    ms = lambda w: 4.2 + 0.045 * w                              # noqa: E731  标记直径（pt）∝ 需求
    for a in slack.sort_values(ascending=False).index:
        s = nd.loc[a]
        ax.plot(s.lon, s.lat, ls="", marker="o", ms=ms(kg[a]), mfc=cmap(norm(slack[a])), mec="#2F2F2F", mew=0.7,
                zorder=6)
    DA.area_labels(ax, {}, fontsize=7)
    geo.draw_hub(ax, label="O01", ms=11)
    _map_ticks(ax)
    geo.scale_bar(ax, km=2, loc=(0.035, 0.045))
    from matplotlib.cm import ScalarMappable
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = P.colorbar(fig, sm, ax, ticks=[500, 1000, 2000, 5000], label="最小硬时限余量 / s", match_axes=True,
                    shrink=0.86, pad=0.035, width=0.04)
    cb.ax.minorticks_off()
    cb.ax.set_yticklabels(["500", "1000", "2000", "5000"])
    cb.ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], ls="", marker="o", ms=ms(w), mfc="#E4DED6", mec="#2F2F2F", mew=0.7,
                      label=(f"需求 {w} kg" if w == 25 else f"{w} kg")) for w in (25, 80, 150)]
    handles += [Line2D([], [], ls="", marker="*", ms=9, mfc=pal.fill["ours"], mec="#2F2F2F", mew=0.7,
                       label="调度中心 O01")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, fontsize=7.5,
                 handletextpad=0.5, columnspacing=1.1, center=True)
    tight = slack.sort_values()
    stats = {"min_hard_slack_s": slack.round(1).to_dict(), "tightest": tight.index[:3].tolist(),
             "tightest_values_s": tight.round(1).iloc[:3].tolist(), "loosest": tight.index[-2:].tolist(),
             "hard_deadline_by_area_s": dl.to_dict(),
             "dist_km_tightest": CA.area_dist_km().loc[tight.index[:3]].round(2).to_dict(),
             "demand_kg": kg.to_dict()}
    P.save(fig, "q2", "Q2-04_硬时限余量地图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-05 代表架次时间线组件（a 高度—时间，b SOC—时间）
# ---------------------------------------------------------------------------
def _key_multi():
    """航程最长的多点架次。"""
    multi = [s for s in D.solution().sorties if len(s.stops) > 1]
    return max(multi, key=lambda s: sum(lg.d_m for lg in s.legs))


def q2_05():
    """两个等宽、左右边距相同的组件，上下拼接即共享时间轴（自架次开始的分钟数）：
    a 航程最长的多点架次的高度—时间剖面（顶部色带为作业阶段，平台处标服务区与交付箱数，巡航段标剩余载荷）；
    b 全部 25 个架次的 SOC—时间曲线，该架次突出。"""
    sol = D.solution()
    key = _key_multi()
    t0 = key.start_s
    tmax = max(x.duration_s for x in sol.sorties) / 60
    xmax = 5 * np.ceil(tmax / 5)
    lab = f"{CA.sortie_short(key.sortie_id)}（{key.type_id} 型）"
    # ---------------- a：高度—时间 ----------------
    fig, ax, pal = P.fixed_figure("q2", 64, bottom_mm=10, **DA.TL_05)
    sh = pal.extra["phase_shades"][key.type_id]
    tt, zz = CA.terrain_vs_time(key)
    tt = (tt - t0) / 60
    base = 50 * np.floor((zz.min() - 60) / 50)
    ax.fill_between(tt, base, zz, color="#E5DFD7", lw=0, zorder=1)
    ax.plot(tt, zz, color="#9A9186", lw=0.5, zorder=1.1)
    ft = np.array([key.phases[0].t0_s] + [p.t1_s for p in key.phases])
    fz = np.array([key.phases[0].alt0_m] + [p.alt1_m for p in key.phases])
    ax.plot((ft - t0) / 60, fz, color=pal.line[key.type_id], lw=1.4, zorder=3, solid_joinstyle="round")
    top = 100 * np.ceil((fz.max() + 70) / 100)
    rib0, rib1 = top + 0.05 * (top - base), top + 0.12 * (top - base)
    for g, a0, a1 in CA.merged_phases(key):
        ax.add_patch(Rectangle(((a0 - t0) / 60, rib0), (a1 - a0) / 60, rib1 - rib0, fc=sh[g], ec="white", lw=0.5,
                               zorder=3))
    # 平台（交接）处标服务区与箱数；巡航段标该段载荷
    z_lab = min(float(D.nodes().loc[st.area_id, "elev_m"]) for st in key.stops) - 70
    for st in key.stops:                                     # 服务区与交付箱数写在悬停平台正下方的地形里（同一高度）
        xm = ((st.arrive_s + st.done_s) / 2 - t0) / 60
        ax.text(xm, z_lab, f"{st.area_id}\n交付 {st.n_boxes} 箱", ha="center", va="top", fontsize=7,
                linespacing=1.15, color="#3A3A3A", zorder=4, gid="inside")
    for p in key.phases:
        if p.kind == "cruise":
            xm = ((p.t0_s + p.t1_s) / 2 - t0) / 60
            ax.text(xm, p.alt0_m + 10, f"{p.payload_kg:.0f} kg", ha="center", va="bottom", fontsize=7,
                    color=pal.line[key.type_id], zorder=4)
    ax.set_xlim(0, xmax)
    ax.set_ylim(base, rib1 + 0.01 * (top - base))
    ax.set_yticks(np.arange(100 * np.ceil(base / 100), top + 1, 100))
    ax.spines["left"].set_bounds(base, top)
    ax.set_ylabel("海拔 / m")
    ax.set_xlabel("自架次开始的时间 / min")
    ax.set_xticks(np.arange(0, xmax + 1, 5))
    handles = [Rectangle((0, 0), 1, 1, fc=sh[g], ec="none", label=DA.PHASE_CN[g]) for g in D.PHASE_ORDER]
    handles += [Line2D([], [], color=pal.line[key.type_id], lw=1.4, label="飞行剖面"),
                Rectangle((0, 0), 1, 1, fc="#E5DFD7", ec="#9A9186", lw=0.5, label="沿线地形")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5, handlelength=1.4,
              handleheight=0.9, labelspacing=0.45, borderaxespad=0, title=lab, title_fontsize=7.5)
    phase_s = {g: round(sum(a1 - a0 for gg, a0, a1 in CA.merged_phases(key) if gg == g), 1) for g in D.PHASE_ORDER}
    stats_a = {"sortie": key.sortie_id, "type": key.type_id, "route": "→".join(st.area_id for st in key.stops),
               "route_km": round(sum(lg.d_m for lg in key.legs) / 1000, 2),
               "leg_km": [round(lg.d_m / 1000, 2) for lg in key.legs],
               "leg_payload_kg": [float(lg.payload_kg) for lg in key.legs],
               "cruise_alt_m": [round(lg.cruise_alt_m, 1) for lg in key.legs],
               "duration_min": round(key.duration_s / 60, 2), "start_s": round(key.start_s, 1),
               "stop_done_after_start_s": [round(st.done_s - t0, 1) for st in key.stops],
               "phase_s": phase_s, "energy_kwh": round(key.energy_kwh, 3), "soc_end_pct": round(100 * key.soc_end, 1)}
    P.save(fig, "q2", "Q2-05a_代表架次高度时间剖面", stats=stats_a, tight=False)
    # ---------------- b：SOC—时间 ----------------
    fig, ax, pal = P.fixed_figure("q2", 56, bottom_mm=10, **DA.TL_05)
    rho = float(D.types().return_soc_min.iloc[0])
    ax.axhspan(0, 100 * rho, fc=pal.fill["band"], ec="none", zorder=0)
    ax.axhline(100 * rho, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    low = min(sol.sorties, key=lambda x: x.soc_end)
    for x in sorted(sol.sorties, key=lambda x: x.type_id):
        if x is key:
            continue
        t, soc = CA.flight_soc(x)
        ax.plot((t - x.start_s) / 60, 100 * soc, color=pal.fill[x.type_id], lw=0.8, alpha=0.95, zorder=2)
    t, soc = CA.flight_soc(key)
    ax.plot((t - t0) / 60, 100 * soc, color=pal.line[key.type_id], lw=1.5, zorder=4)
    ax.plot((t[-1] - t0) / 60, 100 * soc[-1], ls="", marker=pal.extra["markers"][key.type_id], ms=4.5,
            mfc=pal.fill[key.type_id], mec=pal.line[key.type_id], mew=0.8, zorder=5)
    ax.annotate(f"{100 * soc[-1]:.1f}%", ((t[-1] - t0) / 60, 100 * soc[-1]), xytext=(-4, 4),
                textcoords="offset points", fontsize=7.5, color=pal.line[key.type_id], va="bottom", ha="right")
    if low is not key:
        tl, sl = CA.flight_soc(low)
        ax.plot((tl[-1] - low.start_s) / 60, 100 * sl[-1], ls="", marker=pal.extra["markers"][low.type_id], ms=4.2,
                mfc=pal.fill[low.type_id], mec=pal.line[low.type_id], mew=0.8, zorder=5)
        ax.annotate(f"最低 {100 * sl[-1]:.1f}%（{CA.sortie_short(low.sortie_id)}）",
                    ((tl[-1] - low.start_s) / 60, 100 * sl[-1]), xytext=(-5, -5), textcoords="offset points",
                    fontsize=7.5, color=pal.line[low.type_id], va="top", ha="right")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("电池 SOC / %")
    ax.set_xlabel("自架次开始的时间 / min")
    ax.set_xticks(np.arange(0, xmax + 1, 5))
    P.light_grid(ax, axis="y")
    types_other = [t for t in D.TYPES]
    handles = [Line2D([], [], color=pal.line[key.type_id], lw=1.5, label=lab)]
    handles += [Line2D([], [], color=pal.fill[t], lw=0.9, label=f"其余 {t} 型架次") for t in types_other]
    handles += [Rectangle((0, 0), 1, 1, fc=pal.fill["band"], ec=pal.ref, lw=0.6, ls=(0, (4, 2.5)),
                          label=f"低于返航余量 {100 * rho:.0f}%")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7, handlelength=1.4,
              labelspacing=0.5, borderaxespad=0)
    ends = {x.sortie_id: round(100 * x.soc_end, 1) for x in sol.sorties}
    stats_b = {"rho_pct": 100 * rho, "key_sortie": key.sortie_id, "key_soc_end_pct": round(100 * key.soc_end, 1),
               "lowest_sortie": low.sortie_id, "lowest_soc_end_pct": round(100 * low.soc_end, 1),
               "soc_end_range_pct": [min(ends.values()), max(ends.values())],
               "max_duration_min": round(tmax, 2)}
    P.save(fig, "q2", "Q2-05b_代表架次SOC时间曲线", stats=stats_b, tight=False)


FIGS = [("Q2-01", q2_01), ("Q2-02", q2_02), ("Q2-03", q2_03), ("Q2-04", q2_04), ("Q2-05", q2_05)]
