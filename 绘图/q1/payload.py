"""问题一 B 组：1.1 最大安全载荷（Q1-08 ~ Q1-14）。

参考地形（Q1-08、Q1-09、Q1-14 的扫描曲线与等值线场）：回程爬升 = max(去程爬升 − Δz, 0)，Δz 为 15 个服务区作业高度
相对 O01 高出值的中位数（见 calc_payload.ref_dz）；15 个服务区本身的点一律用真实航段与 results/q1 的结果。
"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import geo, io
from common import plot as P
from q1 import calc_payload as CP
from q1 import data as D

INK, MUTED = "#3A3A3A", "#6B6B6B"


def _qstar_table():
    return io.q1_table("q1_qstar.csv").set_index(["area_id", "type_id"])


def _type_handle(pal, t, ls="-", filled=True, label=None):
    return Line2D([], [], color=pal.line[t], lw=1.2, ls=ls, marker=pal.extra["markers"][t], ms=4.6,
                  mfc=pal.fill[t] if filled else "white", mec=pal.line[t], mew=0.9, label=label or f"{t} 型")


def _fig_legend(fig, handles, ncol, **kw):
    """图例放在整张图上方居中（不挤占坐标区宽度）；多行时按行排列。"""
    n = len(handles)
    order = [i for j in range(ncol) for i in range(j, n, ncol)] if ncol < n else list(range(n))
    hs = [handles[i] for i in order]
    style = dict(fontsize=7.5, columnspacing=1.3, handlelength=2.0)
    style.update(kw)
    return fig.legend(hs, [h.get_label() for h in hs], loc="outside upper center", ncol=ncol, **style)


def _label_along(ax, x, y, i1, i2, text, offset_pt=9.0, **kw):
    """沿曲线（x[i1]→x[i2] 段）放置文字：方向取显示坐标下的切线，向曲线右上侧法向偏移 offset_pt。"""
    ax.figure.canvas.draw()
    p1, p2 = ax.transData.transform((x[i1], y[i1])), ax.transData.transform((x[i2], y[i2]))
    a = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    if abs(a) > math.pi / 2:
        a += math.pi if a < 0 else -math.pi
    nx, ny = -math.sin(a), math.cos(a)
    if nx < 0:
        nx, ny = -nx, -ny
    xm, ym = 0.5 * (x[i1] + x[i2]), 0.5 * (y[i1] + y[i2])
    return ax.annotate(text, xy=(xm, ym), xytext=(nx * offset_pt, ny * offset_pt), textcoords="offset points",
                       rotation=math.degrees(a), rotation_mode="anchor", ha="center", va="center", **kw)


def _matrix_legend(ax, rows, cols, colors, bbox, fontsize=7.5, row_w=1.6):
    """矩阵图例：行 × 列的色块（colors[i][j]），行名在左、列名在上。画在坐标区上方的内嵌坐标区里。"""
    lg = ax.inset_axes(list(bbox))
    lg.set_axis_off()
    lg.set_xlim(0, row_w + len(cols))
    lg.set_ylim(0, len(rows) + 1.0)
    for j, c in enumerate(cols):
        lg.text(row_w + 0.5 + j, len(rows) + 0.5, c, ha="center", va="center", fontsize=fontsize)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        lg.text(row_w - 0.15, y + 0.5, r, ha="right", va="center", fontsize=fontsize)
        for j in range(len(cols)):
            lg.add_patch(Rectangle((row_w + 0.12 + j, y + 0.2), 0.76, 0.6, fc=colors[i][j], ec="white", lw=0.5))
    return lg


# ---------------------------------------------------------------------------
# Q1-08 载荷—航程图
# ---------------------------------------------------------------------------
def q1_08():
    """仿航空器 payload–range（elbow）图：水平段 = 最大载货质量限制，下降段 = 返航能量限制。

    色带为 15 区去程爬升的最小—最大范围，实线为中位数爬升；点为 15 个服务区的真实最大安全载荷。
    """
    fig, ax, pal = P.figure("q1", (160, 100))
    arcs = D.out_arcs()
    h_lo, h_mid, h_hi = float(arcs.climb_m.min()), float(arcs.climb_m.median()), float(arcs.climb_m.max())
    d = np.linspace(0.0, 11.8, 1500)
    qs = _qstar_table()
    elbow, reach = {}, {}
    for t in D.TYPES:
        Q = float(D.types().loc[t, "max_payload_kg"])
        q_up = np.nan_to_num(CP.qstar(t, d, h_lo), nan=0.0)          # 爬升最小 → 载荷最大（色带上沿）
        q_dn = np.nan_to_num(CP.qstar(t, d, h_hi), nan=0.0)
        q_md = CP.qstar(t, d, h_mid)
        ax.fill_between(d, q_dn, q_up, color=pal.fill[t], alpha=0.5, lw=0, zorder=1)
        for qq in (q_up, q_dn):
            ax.plot(d, np.where(qq > 0, qq, np.nan), color=pal.line[t], lw=0.45, alpha=0.55, zorder=1.5)
        ax.plot(d, q_md, color=pal.line[t], lw=1.3, zorder=3, solid_capstyle="butt")
        ok = np.isfinite(q_md)
        elbow[t] = float(d[np.argmax(q_md < Q - 1e-9)])
        reach[t] = float(d[ok][-1])
    for (_a, t), r in qs.iterrows():
        lim = not bool(r.q_star_is_Q)
        ax.plot(r.d_out_m / 1000, r.q_star_kg, ls="", marker=pal.extra["markers"][t], ms=4.8,
                mfc=pal.fill[t] if lim else "white", mec=pal.line[t], mew=0.9, zorder=6 if lim else 5)
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 88)
    ax.set_xticks(np.arange(0, 12, 1))
    ax.set_yticks([0, 10, 20, 25, 30, 40, 50, 60, 70, 80])
    ax.set_xlabel("单程水平距离 / km")
    ax.set_ylabel("最大安全载荷 q* / kg")
    P.light_grid(ax, axis="y")
    handles = [_type_handle(pal, t) for t in D.TYPES]
    handles += [Patch(fc="#DDD8D1", ec="none", label=f"色带：爬升 {h_lo:.0f}–{h_hi:.0f} m"),
                Line2D([], [], color="#6B645C", lw=1.3, label=f"实线：爬升 {h_mid:.0f} m（中位数）"),
                Line2D([], [], ls="", marker="o", ms=4.8, mfc="white", mec="#555555", mew=0.9, label="空心：可满载"),
                Line2D([], [], ls="", marker="o", ms=4.8, mfc="#BDB6AC", mec="#555555", mew=0.9,
                       label="实心：受能量限制")]
    _fig_legend(fig, handles, ncol=4)
    # 两段的含义（只在 C 型曲线上标一次）
    ax.text(0.35, 82.2, "水平段：最大载货质量限制（q* = Q）", fontsize=7, color=MUTED, va="bottom")
    qc = CP.qstar("C", d, h_mid)
    qn = np.nan_to_num(qc, nan=-99)
    i1, i2 = int(np.argmin(np.abs(qn - 52))), int(np.argmin(np.abs(qn - 32)))
    _label_along(ax, d, qc, i1, i2, "下降段：返航能量限制", offset_pt=10, fontsize=7, color=MUTED)
    lim_cells = {f"{a}-{t}": round(float(r.q_star_kg), 2) for (a, t), r in qs.iterrows() if not r.q_star_is_Q}
    stats = {"climb_m": {"min": h_lo, "median": h_mid, "max": h_hi}, "ref_dz_m": CP.ref_dz(),
             "elbow_km_at_median_climb": elbow, "empty_reach_km_at_median_climb": reach,
             "energy_limited_cells": lim_cells, "n_full_cells": int(qs.q_star_is_Q.sum())}
    P.save(fig, "q1", "Q1-08_载荷航程图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-09 距离 × 爬升可行包线
# ---------------------------------------------------------------------------
def q1_09():
    """距离 × 爬升可行包线：底色为 C 型载荷缺口（平滑等值线场），叠三机型满载边界与 15 个服务区。"""
    fig, ax, pal = P.figure("q1", (160, 86))
    dz = CP.ref_dz()
    dd, hh = np.meshgrid(np.linspace(0.02, 11.6, 420), np.linspace(0, 700, 300))
    q, margin = D.payload_field_dh("C", dd, hh, back_offset_m=dz)
    deficit = np.where(np.isfinite(q), 80 - q, 80.0)
    cmap = LinearSegmentedColormap.from_list("warm", pal.extra["seq_warm"])
    cf = ax.contourf(dd, hh, deficit, levels=np.linspace(0, 80, 81), cmap=cmap, zorder=1)
    cf.set_rasterized(True)
    ax.contourf(dd, hh, margin, levels=[0, 10], colors=[pal.fill["infeasible"]], zorder=2)
    ax.contourf(dd, hh, margin, levels=[0, 10], colors="none", hatches=["////"], zorder=2)
    cs = ax.contour(dd, hh, q, levels=[20, 40, 60], colors="#6B645C", linewidths=0.55,
                    linestyles=[(0, (4, 3))], zorder=3)
    ax.clabel(cs, fmt=lambda v: f"{v:.0f} kg", fontsize=6.5, inline=True, inline_spacing=2)
    ax.contour(dd, hh, margin, levels=[0], colors="#3F3F3F", linewidths=0.9, zorder=3)
    # 三机型满载边界：满载往返能耗余量比的 0 等值线（光滑场，不用截断在 Q 处的载荷场）
    styles = {"A": (0, (1.2, 1.4)), "B": (0, (5, 2)), "C": "-"}
    for t in D.TYPES:
        ax.contour(dd, hh, D.full_load_margin(t, dd, hh, back_offset_m=dz), levels=[0], colors=[pal.line[t]],
                   linewidths=1.3, linestyles=[styles[t]], zorder=4)
    arcs = D.out_arcs()
    qs = io.q1_table("q1_qstar.csv")
    lim_c = set(qs[(qs.type_id == "C") & ~qs.q_star_is_Q].area_id)
    for a in arcs.index:
        x, y = arcs.loc[a, "d_m"] / 1000, arcs.loc[a, "climb_m"]
        lim = a in lim_c
        ax.plot(x, y, ls="", marker="o", ms=5, mfc=pal.fill["C"] if lim else "white",
                mec=pal.line["C"] if lim else "#3A3A3A", mew=0.8, zorder=6)
        ax.text(x + 0.13, y + 10, a[-2:], fontsize=6.8, zorder=7, path_effects=geo.HALO)
    ax.text(0.8, 640, "三型均可满载", fontsize=7.5, color="#555555", va="center")
    ax.text(11.05, 330, "空载也\n无法往返", fontsize=7.2, color="#555555", ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=1.0), zorder=8)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 700)
    ax.set_xlabel("单程水平距离 / km")
    ax.set_ylabel("去程爬升高度 / m")
    handles = [Line2D([], [], color=pal.line[t], lw=1.3, ls=styles[t], label=f"{t} 型满载边界") for t in D.TYPES]
    handles += [Line2D([], [], color="#3F3F3F", lw=0.9, label="C 型空载可达边界"),
                Line2D([], [], ls=(0, (4, 3)), color="#6B645C", lw=0.6, label="C 型最大安全载荷等值线"),
                Line2D([], [], ls="", marker="o", ms=5, mfc=pal.fill["C"], mec=pal.line["C"], label="服务区（C 型受能量限制）"),
                Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#3A3A3A", label="服务区（C 型可满载）")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True, fontsize=7)
    P.colorbar(fig, cf, ax, ticks=[0, 20, 40, 60, 80], label="C 型载荷缺口 / kg")
    at0 = {t: float(dd[0][np.argmax(D.full_load_margin(t, dd[0], hh[0], back_offset_m=dz) > 0)]) for t in D.TYPES}
    reach0 = float(dd[0][np.argmax(margin[0] > 0)])
    stats = {"limited_C": sorted(lim_c),
             "assumption": f"参考地形：回程爬升 = max(去程爬升 − {dz:.1f} m, 0)，{dz:.1f} m 为 15 区作业高度高出 O01 的中位数",
             "ref_dz_m": dz, "full_load_max_km_at_climb0": at0, "C_empty_reach_km_at_climb0": reach0,
             "areas": {a: {"d_km": round(arcs.loc[a, "d_m"] / 1000, 3), "climb_m": round(arcs.loc[a, "climb_m"], 1)}
                       for a in arcs.index}}
    P.save(fig, "q1", "Q1-09_距离爬升可行包线", stats=stats)


# ---------------------------------------------------------------------------
# Q1-10 载荷缺口热图
# ---------------------------------------------------------------------------
def q1_10():
    """机型 × 服务区的最大安全载荷表（1.1 的完整答案）：格色 = 载荷缺口 Q − q*，格内写 q*；上方条带为单程距离。"""
    order = D.areas_by_distance()
    qs = _qstar_table()
    Qs = D.types().max_payload_kg
    M = np.array([[qs.loc[(a, t), "q_star_kg"] for a in order] for t in D.TYPES])
    gap = Qs.loc[D.TYPES].values[:, None] - M
    fig, (top, ax), pal = P.subplots("q1", (160, 64), 2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 2.25]})
    arcs = D.out_arcs().loc[order]
    x = np.arange(len(order))
    top.bar(x, arcs.d_m / 1000, width=0.62, color="#D8D2CA", ec="none", zorder=2)
    top.set_ylim(0, 9)
    top.set_yticks([0, 4, 8])
    top.set_ylabel("单程距离\n/ km", fontsize=8, linespacing=1.1)
    top.tick_params(axis="x", length=0)
    top.spines["bottom"].set_visible(False)
    P.light_grid(top, axis="y")
    cmap = LinearSegmentedColormap.from_list("warm", pal.extra["seq_warm"])
    vmax = 25.0
    mesh = ax.pcolormesh(np.arange(len(order) + 1) - 0.5, np.arange(4) - 0.5, gap[::-1], cmap=cmap, vmin=0,
                         vmax=vmax, edgecolors="white", linewidth=1.2, zorder=1)
    for i, t in enumerate(D.TYPES[::-1]):
        ti = D.TYPES.index(t)
        for j in range(len(order)):
            q = M[ti, j]
            full = gap[ti, j] < 1e-9
            rgb = np.array(cmap(gap[ti, j] / vmax)[:3])
            dark = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.45
            ax.text(j, i, f"{q:.0f}" if full else f"{q:.1f}", ha="center", va="center", fontsize=7.2,
                    color="#9A9A9A" if full else ("white" if dark else INK))
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks(range(3), [f"{t} 型" for t in D.TYPES[::-1]])
    for lab, t in zip(ax.get_yticklabels(), D.TYPES[::-1], strict=True):
        lab.set_color(pal.line[t])
    ax.set_xticks(x, order)
    ax.tick_params(length=0, labelsize=7.5)
    for s in ax.spines.values():
        s.set_visible(False)
    # 色条挂在上下两个坐标区上（两者同宽、横轴对齐），缩短并贴底，只与热图等高
    cb = fig.colorbar(mesh, ax=[top, ax], ticks=[0, 5, 10, 15, 20, 25], fraction=0.035, pad=0.015, aspect=12,
                      shrink=0.66, anchor=(0.0, 0.0))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=1.5)
    cb.set_label("载荷缺口 Q − q* / kg")
    lim = {f"{a}-{t}": round(float(qs.loc[(a, t), "q_star_kg"]), 2) for t in D.TYPES for a in order
           if not qs.loc[(a, t), "q_star_is_Q"]}
    stats = {"order_by_distance": order, "energy_limited": lim, "n_full": int(qs.q_star_is_Q.sum()),
             "max_gap_kg": round(float(gap.max()), 2), "max_gap_cell": f"{order[int(gap.argmax() % len(order))]}-"
             f"{D.TYPES[int(gap.argmax() // len(order))]}"}
    P.save(fig, "q1", "Q1-10_载荷缺口热图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-11 带容量线的点图
# ---------------------------------------------------------------------------
def q1_11():
    """每行一个服务区（按距离由近到远），A/B/C 最大安全载荷各一点；竖虚线为各型最大载货质量。
    实心点 = 受能量限制，点线为它到容量线的缺口；右侧边栏为单程距离。"""
    order = D.areas_by_distance()
    qs = _qstar_table()
    Qs = D.types().max_payload_kg
    fig, (ax, bx), pal = P.subplots("q1", (160, 96), 1, 2, sharey=True, gridspec_kw={"width_ratios": [4.4, 1.0]})
    y = np.arange(len(order))[::-1].astype(float)
    for t in D.TYPES:
        ax.axvline(Qs[t], color=pal.line[t], lw=0.8, ls=(0, (4, 2.5)), alpha=0.85, zorder=1)
    for yi, a in zip(y, order, strict=True):
        ax.axhline(yi, color="#EFECE8", lw=0.5, zorder=0)
        for t in D.TYPES:
            q = qs.loc[(a, t), "q_star_kg"]
            lim = not qs.loc[(a, t), "q_star_is_Q"]
            if lim:
                ax.plot([q, Qs[t]], [yi, yi], color=pal.line[t], lw=1.0, ls=(0, (1.2, 1.2)), zorder=2)
            ax.plot(q, yi, ls="", marker=pal.extra["markers"][t], ms=5.0, mfc=pal.fill[t] if lim else "white",
                    mec=pal.line[t], mew=0.9, zorder=4 if lim else 3)
    arcs = D.out_arcs().loc[order]
    bx.barh(y, arcs.d_m / 1000, height=0.56, color="#D8D2CA", ec="none", zorder=2)
    bx.set_xlim(0, 9)
    bx.set_xticks([0, 4, 8])
    bx.set_xlabel("单程距离 / km")
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0, labelleft=False)
    P.light_grid(bx, axis="x")
    ax.set_yticks(y, order)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(19, 83)
    ax.set_xticks([20, 25, 30, 40, 50, 60, 70, 80])
    ax.set_xlabel("最大安全载荷 q* / kg")
    handles = [Line2D([], [], color=pal.line[t], lw=0.8, ls=(0, (4, 2.5)), marker=pal.extra["markers"][t], ms=5,
                      mfc="white", mec=pal.line[t], mew=0.9, label=f"{t} 型（竖虚线：Q = {Qs[t]:.0f} kg）")
               for t in D.TYPES]
    handles += [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#555555", mew=0.9, label="空心：可满载"),
                Line2D([], [], ls=(0, (1.2, 1.2)), color="#555555", lw=1.0, marker="o", ms=5, mfc="#BDB6AC",
                       mec="#555555", mew=0.9, label="实心 + 点线：受能量限制及缺口")]
    _fig_legend(fig, handles, ncol=3, handlelength=2.4)
    stats = {"order_by_distance": order,
             "energy_limited": {f"{a}-{t}": round(float(qs.loc[(a, t), "q_star_kg"]), 2) for t in D.TYPES
                                for a in order if not qs.loc[(a, t), "q_star_is_Q"]}}
    P.save(fig, "q1", "Q1-11_容量线点图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-12 颗粒度损失哑铃图
# ---------------------------------------------------------------------------
def q1_12():
    """连续最大安全载荷 q* 与"实际能装多少"（该区货箱组合在载重、容积、q* 下的最大质量）之差。

    分三栏（A / B / C，各栏横轴范围不同）；实线段 = 箱重颗粒度与容积造成的损失，虚线段 = 该区货物总量小于 q*
    （此时全部货物一次装完，实际可装最大质量即总需求）。
    """
    order = D.areas_by_distance()
    qs = _qstar_table()
    dem = CP.demand_kg()
    xr = {"A": (20.5, 25.8), "B": (23.5, 31.0), "C": (20.0, 83.0)}
    fig, axes, pal = P.subplots("q1", (160, 104), 1, 3, sharey=True,
                                gridspec_kw={"width_ratios": [1.0, 1.35, 3.6], "wspace": 0.06})
    y = np.arange(len(order))[::-1].astype(float)
    loss = {}
    for ax, t in zip(axes, D.TYPES, strict=True):
        mk = pal.extra["markers"][t]
        for yi, a in zip(y, order, strict=True):
            ax.axhline(yi, color="#EFECE8", lw=0.5, zorder=0)
            q, R, Dm = qs.loc[(a, t), "q_star_kg"], qs.loc[(a, t), "realizable_max_kg"], float(dem[a])
            cap = min(q, Dm)
            if cap - R > 1e-9:
                ax.plot([R, cap], [yi, yi], color=pal.line[t], lw=1.6, zorder=2, solid_capstyle="butt")
            if q - Dm > 1e-9:                    # 需求不足：该区全部货物一次装完（此时 R = 总需求）
                ax.plot([Dm, q], [yi, yi], color="#A39B90", lw=1.0, ls=(0, (2.2, 1.6)), zorder=1.5)
            ax.plot(q, yi, ls="", marker=mk, ms=5.0, mfc="white", mec=pal.line[t], mew=0.9, zorder=3)
            ax.plot(R, yi, ls="", marker=mk, ms=5.0, mfc=pal.fill[t], mec=pal.line[t], mew=0.9, zorder=4)
            loss[f"{a}-{t}"] = {"q_star": round(float(q), 2), "realizable": float(R), "demand": Dm,
                                "granularity_loss": round(float(max(cap - R, 0)), 2),
                                "demand_short": round(float(max(q - Dm, 0)), 2)}
        ax.set_xlim(*xr[t])
        ax.set_title(f"{t} 型（Q = {D.types().loc[t, 'max_payload_kg']:.0f} kg）", fontsize=8.5, color=pal.line[t],
                     pad=4)
        ax.set_xlabel("载荷 / kg")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#EEEBE7", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_xticks([21, 23, 25])
    axes[1].set_xticks([24, 26, 28, 30])
    axes[2].set_xticks([20, 30, 40, 50, 60, 70, 80])
    axes[0].set_yticks(y, order)
    axes[0].tick_params(axis="y", labelsize=7.5)
    axes[0].set_ylim(-0.7, len(order) - 0.3)
    g = "#6B6B6B"
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=g, mew=0.9, label="最大安全载荷 q*（连续上限）"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="#BDB6AC", mec=g, mew=0.9, label="实际可装最大质量（货箱组合）"),
               Line2D([], [], color=g, lw=1.6, label="箱重颗粒度与容积造成的损失"),
               Line2D([], [], color="#A39B90", lw=1.0, ls=(0, (2.2, 1.6)), label="需求不足：该区货物总量小于 q*，可一次装完")]
    _fig_legend(fig, handles, ncol=2, columnspacing=2.5)
    tot = {t: {"granularity_loss_kg": sorted({v["granularity_loss"] for k, v in loss.items() if k.endswith(t)})}
           for t in D.TYPES}
    stats = {"cells": loss, "loss_values_by_type": tot,
             "patterns": {t: sorted(set(qs.xs(t, level="type_id").realizable_pattern)) for t in D.TYPES}}
    P.save(fig, "q1", "Q1-12_颗粒度损失哑铃图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-13 能量预算子弹图
# ---------------------------------------------------------------------------
def q1_13():
    """C 型满载（80 kg）单点往返的能耗构成占电池能量的百分比；背景带为可用 80% 与返航安全余量 20%。"""
    order = D.areas_by_distance()
    p = CP.area_parts("C").loc[order]
    E = float(p.E.iloc[0])
    rho = float(D.types().loc["C", "return_soc_min"])
    fig, ax, pal = P.figure("q1", (160, 104))
    shades = pal.extra["kind_shades"]["C"]
    colors = {"out_hor": shades["MED"], "out_up": shades["FOD"], "back_hor": "#ABA398", "back_up": "#DCD6CE"}
    y = np.arange(len(order))[::-1].astype(float)
    xmax = 106.0
    ax.axvspan(0, 100 * (1 - rho), color="#F6F5F3", lw=0, zorder=0)
    ax.axvspan(100 * (1 - rho), 100, color=pal.fill["band"], lw=0, zorder=0)
    ax.axvspan(100, xmax, fc="none", ec=pal.line["infeasible"], hatch="////", lw=0, zorder=0)
    ax.axvline(100 * (1 - rho), color=pal.line["band"], lw=0.9, ls=(0, (4, 2.5)), zorder=1)
    for yi, a in zip(y, order, strict=True):
        left = 0.0
        for c in ("out_hor", "out_up", "back_hor", "back_up"):
            w = 100 * p.loc[a, c] / E
            ax.barh(yi, w, 0.58, left=left, color=colors[c], ec="white", lw=0.5, zorder=3)
            left += w
    ax.set_yticks(y, order)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("C 型满载往返能耗 / 电池能量 %")
    _matrix_legend(ax, ["去程（载 80 kg）", "回程（空载）"], ["水平飞行", "爬升"],
                   [[colors["out_hor"], colors["out_up"]], [colors["back_hor"], colors["back_up"]]],
                   bbox=(0.0, 1.015, 0.36, 0.13), row_w=2.3)
    handles = [Patch(fc="#F6F5F3", ec="#D8D2CA", lw=0.5, label=f"可用能量（{100 * (1 - rho):.0f}%）"),
               Patch(fc=pal.fill["band"], ec=pal.line["band"], lw=0.5, label=f"返航安全余量 ρ = {100 * rho:.0f}%"),
               Patch(fc="white", ec=pal.line["infeasible"], hatch="////", lw=0.5, label="超出电池能量")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.015), fontsize=7.5, borderaxespad=0,
              labelspacing=0.35, ncol=1, handlelength=1.8)
    share = 100 * (p.out_up + p.back_up) / p.total
    pct = 100 * p.total / E
    stats = {"total_pct": pct.round(2).to_dict(), "over_available": pct[pct > 100 * (1 - rho)].round(2).to_dict(),
             "climb_share_pct_range": [round(float(share.min()), 2), round(float(share.max()), 2)],
             "horizontal_share_pct_range": [round(float(100 - share.max()), 2), round(float(100 - share.min()), 2)],
             "max_total_pct": [pct.idxmax(), round(float(pct.max()), 2)]}
    P.save(fig, "q1", "Q1-13_能量预算子弹图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-14 地毯图
# ---------------------------------------------------------------------------
def q1_14():
    """C 型往返能耗比的地毯图（参考地形、中位数爬升）：等载荷线与等距离线交织，横向错位无量纲。

    纵轴为往返能耗占电池能量的比例；80% 线（1 − ρ）与等距离线的交点即该距离的最大安全载荷。
    点为 15 个服务区满载时的真实能耗比（按同一错位规则放在 q = 80 kg 处）。
    """
    t = "C"
    fig, ax, pal = P.figure("q1", (160, 104))
    arcs = D.out_arcs()
    h = float(arcs.climb_m.median())
    hb = float(CP.back_climb(h))
    rho = float(D.types().loc[t, "return_soc_min"])
    Q = float(D.types().loc[t, "max_payload_kg"])
    s_ = 0.05                                    # 错位：载荷每增加 1 kg 左移 0.05（无量纲），只为把网格铺开
    q_lines, d_lines = [0, 20, 40, 60, 80], [2, 4, 6, 8, 10]
    ymax = 130.0
    ax.axhspan(100 * (1 - rho), 100, color=pal.fill["band"], lw=0, zorder=0)
    ax.axhspan(100, ymax, fc="none", ec=pal.line["infeasible"], hatch="////", lw=0, zorder=0)
    ax.axhline(100 * (1 - rho), color=pal.line["band"], lw=0.9, ls=(0, (4, 2.5)), zorder=1)
    cq, cd = pal.line[t], "#7A7266"
    X = lambda dk, q: dk - s_ * np.asarray(q, float)  # noqa: E731
    for q in q_lines:
        dl = np.linspace(d_lines[0], d_lines[-1], 80)
        yy = 100 * CP.trip_frac(t, dl, h, hb, q)
        ax.plot(X(dl, q), yy, color=cq, lw=1.1, zorder=3)
        lab = f"q = {q} kg" if q == q_lines[-1] else f"{q} kg"
        ax.text(X(dl[0], q) - 0.12, yy[0] - 1.0, lab, color=cq, fontsize=7.2, va="top", ha="right")
    for dk in d_lines:
        ql = np.linspace(q_lines[0], q_lines[-1], 80)
        yy = 100 * CP.trip_frac(t, dk, h, hb, ql)
        ax.plot(X(dk, ql), yy, color=cd, lw=0.9, ls=(0, (4, 2)), zorder=2.5)
        lab = f"d = {dk} km" if dk == d_lines[0] else f"{dk} km"
        ax.text(X(dk, 0) + 0.12, yy[0] - 1.6, lab, color=cd, fontsize=7.2, va="top", ha="left")
    # 80% 线与等距离线的交点 = 该距离的最大安全载荷
    cross = {}
    for dk in d_lines:
        qx = float(CP.qstar(t, dk, h, hb))
        if np.isfinite(qx) and qx < Q - 1e-9:
            cross[dk] = qx
            ax.plot(X(dk, qx), 100 * (1 - rho), ls="", marker="D", ms=4.2, mfc=pal.fill["ours"],
                    mec=pal.line["ours"], mew=0.8, zorder=6)
    # 15 个服务区满载时的真实能耗比
    p = CP.area_parts(t)
    for _, r in p.iterrows():
        v = 100 * r.total / r.E
        lim = v > 100 * (1 - rho)
        ax.plot(X(r.d_km, Q), v, ls="", marker="o", ms=4.8, mfc=pal.fill[t] if lim else "white", mec=cq, mew=0.9,
                zorder=5)
    ax.set_xlim(X(d_lines[0], Q) - 1.6, X(d_lines[-1], 0) + 1.6)
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("往返能耗 / 电池能量 %")
    P.light_grid(ax, axis="y")
    handles = [Line2D([], [], color=cq, lw=1.1, label="等载荷线（去程载荷 q）"),
               Line2D([], [], color=cd, lw=0.9, ls=(0, (4, 2)), label="等距离线（单程距离 d）"),
               Line2D([], [], ls="", marker="D", ms=4.2, mfc=pal.fill["ours"], mec=pal.line["ours"], mew=0.8,
                      label="与 1 − ρ 线的交点（该距离的 q*）"),
               Line2D([], [], ls="", marker="o", ms=4.8, mfc="white", mec=cq, mew=0.9, label="服务区满载：可行"),
               Line2D([], [], ls="", marker="o", ms=4.8, mfc=pal.fill[t], mec=cq, mew=0.9, label="服务区满载：超出 1 − ρ"),
               Patch(fc=pal.fill["band"], ec=pal.line["band"], lw=0.5, label=f"返航安全余量 ρ = {100 * rho:.0f}%"),
               Patch(fc="white", ec=pal.line["infeasible"], hatch="////", lw=0.5, label="超出电池能量")]
    _fig_legend(fig, handles, ncol=4)
    stats = {"type": t, "ref_climb_m": h, "ref_back_climb_m": hb, "shear_per_kg": s_,
             "qstar_on_d_lines": {k: round(v, 2) for k, v in cross.items()},
             "full_load_pct": {a: round(float(100 * r.total / r.E), 2) for a, r in p.iterrows()}}
    P.save(fig, "q1", "Q1-14_能耗地毯图", stats=stats)


FIGS = [("Q1-08", q1_08), ("Q1-09", q1_09), ("Q1-10", q1_10), ("Q1-11", q1_11), ("Q1-12", q1_12),
        ("Q1-13", q1_13), ("Q1-14", q1_14)]
