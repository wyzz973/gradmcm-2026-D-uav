"""问题二 D 组：多目标权衡（Q2-20 ~ Q2-24）。

Q2-20 与 Q2-21 是上下拼接的一组组件：同宽、同左右边距、同横轴范围（P.fixed_figure + save(tight=False)）。
前沿合并全部来源的零延误可行解（calc_b.feasible_points）；下界为列生成 LP 下界，按保守阶梯画（calc_b.lb_staircase）。
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

from common import io
from common import plot as P
from q2 import calc_b as K
from q2 import data as D
from q2.draw_b import INK, LB_COLOR, LB_LS, SUB, handle, mk, num, plan_style

# Q2-20 / Q2-21 共用的画布与横轴
_FL = dict(width_mm=160, left_mm=17, right_mm=5)
_XL = (5150.0, 9100.0)
_XT = [5500, 6000, 6500, 7000, 7500, 8000, 8500, 9000]
_EPS_FC, _EPS_EC = "#6E6E6E", "#3F3F3F"          # ε-约束与单目标方案（候选池内 CP-SAT）
HALO3 = [__import__("matplotlib.patheffects", fromlist=["withStroke"]).withStroke(linewidth=3.0, foreground="white")]


def _front():
    pts = K.feasible_points()
    nd = K.nondominated(pts)
    return pts, nd


def _point_style(src: str, pal, dominated: bool):
    """来源 → (填充, 描边, 标记, 大小)。被支配的点画成空心、淡色。"""
    if src == "ours":
        fc, ec, m, ms = pal.fill["ours"], pal.line["ours"], "D", 8.0
    elif src == "cpsat_round":
        fc, ec, m, ms = "white", pal.line["ours"], "D", 5.2
    elif src.startswith("pb_"):
        fc, ec, m, ms = pal.fill["alt"], pal.line["alt"], "p", 6.8
    elif src == "alns":
        fc, ec, m, ms = pal.fill["base"], pal.line["base"], "h", 6.6
    else:                                   # eps / min_energy / min_sorties / min_wdelivery
        fc, ec, m, ms = _EPS_FC, _EPS_EC, "o", 4.6
    if dominated:
        fc, ms = "white", ms * 0.92
        ec = {"o": "#A39C90"}.get(m, ec)
    return fc, ec, m, ms


# ---------------------------------------------------------------------------
# Q2-20 完成时间—能耗前沿
# ---------------------------------------------------------------------------
def _draw_front(ax, pal, pts, nd, xl, yl, scale=1.0):
    """不可达区、下界阶梯、支配区、非支配阶梯与各来源的点（主图与放大图共用）。"""
    x0, x1 = xl
    y0, y1 = yl
    lx, ly = K.lb_staircase(x1)
    poly = [(x0, y0), (x0, y1), (lx[0], y1)] + list(zip(lx, ly, strict=True)) + [(x1, y0)]
    ax.add_patch(Polygon(poly, closed=True, fc=pal.fill["infeasible"], ec="none", zorder=0.2))
    ax.add_patch(Polygon(poly, closed=True, fc="none", ec=pal.line["infeasible"], lw=0,
                         hatch=pal.extra["hatches"]["infeasible"], zorder=0.3))
    ax.plot(np.r_[lx[0], lx], np.r_[y1, ly], color=LB_COLOR, lw=1.0, ls=LB_LS, zorder=2)
    fx, fy = K.front_staircase(nd, x1)
    dom = [(fx[0], y1)] + list(zip(fx, fy, strict=True)) + [(x1, y1)]
    ax.add_patch(Polygon(dom, closed=True, fc=pal.fill["band"], ec="none", zorder=0.1))
    ax.plot(np.r_[fx[0], fx], np.r_[y1, fy], color=INK, lw=1.1, zorder=3, solid_joinstyle="miter")
    for r in pts.sort_values(["dominated", "src"], ascending=[False, True]).itertuples():
        fc, ec, m, ms = _point_style(r.src, pal, r.dominated)
        z = 4 if r.dominated else (7 if r.src == "ours" else 5)
        mk(ax, r.makespan_s, r.energy_kwh, fc, ec, m, ms=ms * scale, z=z, mew=0.8 if r.dominated else 0.9)


def q2_20():
    """完成时间—能耗平面：合并全部零延误可行解后的非支配阶梯（实线）、能耗 LP 下界阶梯（虚线）与不可达区；
    内嵌图放大本文方案附近的三种方法。"""
    fig, ax, pal = P.fixed_figure("q2", 98, bottom_mm=10.5, top_mm=13.5, **_FL)
    pts, nd = _front()
    y0, y1 = 54.5, 77.0
    x0, x1 = _XL
    _draw_front(ax, pal, pts, nd, _XL, (y0, y1))
    om = nd[nd.src == "ours"].iloc[0]
    # 间隙标注：完成时间（水平）与能耗（竖直）
    m_lb = K.lp_value("c_makespan")
    lbp = K.energy_lb_points()
    e_lb = float(lbp[lbp.src == "final"].lb_kwh.iloc[0])
    gap_t = 100 * (om.makespan_s - m_lb) / om.makespan_s
    gap_e = 100 * (om.energy_kwh - e_lb) / om.energy_kwh
    arr = dict(arrowstyle="<|-|>", color=SUB, lw=0.7, mutation_scale=6, shrinkA=0, shrinkB=0)
    ya = 70.6
    ax.annotate("", xy=(m_lb, ya), xytext=(om.makespan_s, ya), arrowprops=arr, zorder=6)
    ax.text((m_lb + om.makespan_s) / 2, ya + 0.4, f"完成时间间隙\n{gap_t:.2f}%", ha="center", va="bottom",
            fontsize=7.5, color=INK, linespacing=1.2, zorder=6)
    xa = om.makespan_s - 55
    ax.annotate("", xy=(xa, e_lb), xytext=(xa, om.energy_kwh), arrowprops=arr, zorder=6)
    ax.text(xa - 40, 66.35, f"能耗间隙\n{gap_e:.2f}%", ha="right", va="center",
            fontsize=7.5, color=INK, linespacing=1.2, zorder=6)
    # 直接标注
    me = nd[nd.src == "min_energy"].iloc[0]
    ax.annotate("最少能耗", xy=(me.makespan_s, me.energy_kwh), xytext=(me.makespan_s + 20, me.energy_kwh + 1.9),
                fontsize=7.5, color=INK, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", color=SUB, lw=0.6, shrinkA=1, shrinkB=3))
    ax.text(x1 - 60, y1 - 0.6, "被已知可行解支配", ha="right", va="top", fontsize=7.5, color="#A0757A")
    ax.text(5560, 56.2, "不可达区：低于 LP 下界", ha="left", va="center", fontsize=7.5, color=INK,
            bbox=dict(fc="white", ec="none", pad=1.2), zorder=6)
    # 内嵌放大：本文方案、迭代中间解与价格与分支的完成时间方案
    ins = ax.inset_axes([0.405, 0.555, 0.30, 0.37])
    zx, zy = (5906.0, 6036.0), (65.45, 67.15)
    _draw_front(ins, pal, pts, nd, zx, zy, scale=1.05)
    ins.set_xlim(*zx)
    ins.set_ylim(*zy)
    ins.set_xticks([5925, 5975, 6025])
    ins.set_yticks([65.5, 66.0, 66.5, 67.0])
    ins.tick_params(labelsize=6.8, length=2, pad=1.5)
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color("#9A9A9A")
        sp.set_linewidth(0.6)
    lab = dict(fontsize=6.8, color=INK, zorder=8)
    lead = dict(arrowstyle="-", color=SUB, lw=0.5, shrinkA=0.5, shrinkB=3.5)
    cr = pts[pts.src == "cpsat_round"].set_index("label")
    pb0 = pts[pts.src == "pb_makespan"].iloc[0]
    ins.annotate(f"本文方案 {om.makespan_s:.1f} s", xy=(om.makespan_s, om.energy_kwh),
                 xytext=(om.makespan_s + 8, 67.03), ha="left", va="center", arrowprops=lead, **lab)
    r2 = cr.loc["CP-SAT 第 2 轮"]
    ins.annotate("第 2 轮", xy=(r2.makespan_s, r2.energy_kwh), xytext=(r2.makespan_s + 5, 66.33), ha="left",
                 va="center", arrowprops=lead, **lab)
    r1 = cr.loc["CP-SAT 第 1 轮"]
    ins.annotate("第 1 轮", xy=(r1.makespan_s, r1.energy_kwh), xytext=(r1.makespan_s - 26, 65.62), ha="right",
                 va="center", arrowprops=lead, **lab)
    ins.annotate("价格与分支", xy=(pb0.makespan_s, pb0.energy_kwh), xytext=(pb0.makespan_s + 2, 66.62), ha="center",
                 va="bottom", arrowprops=lead, **lab)
    ax.indicate_inset_zoom(ins, edgecolor="#9A9A9A", lw=0.6, alpha=1)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks(_XT)
    ax.set_yticks([56, 60, 64, 68, 72, 76])
    ax.set_xlabel("完成时间 / s")
    ax.set_ylabel("总能耗 / kWh")
    handles = [handle(pal.fill["ours"], pal.line["ours"], "D", 7, label="本文方案"),
               handle("white", pal.line["ours"], "D", 5, label="迭代中间解"),
               handle(_EPS_FC, _EPS_EC, "o", 4.6, label="ε-约束与单目标方案"),
               handle(pal.fill["alt"], pal.line["alt"], "p", 6.5, label="价格与分支"),
               handle(pal.fill["base"], pal.line["base"], "h", 6.2, label="ALNS"),
               handle("white", "#A39C90", "o", 4.4, label="空心：被支配的可行解"),
               Line2D([], [], color=INK, lw=1.1, label="非支配阶梯"),
               Line2D([], [], color=LB_COLOR, lw=1.0, ls=LB_LS, label="能耗 LP 下界")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True,
                 fontsize=7.5, columnspacing=1.5, handlelength=1.6, pad=0.035)
    stats = {"n_feasible": int(len(pts)), "n_nondominated": int(len(nd)),
             "nondominated": [{"src": r.src, "label": r.label, "makespan_s": round(float(r.makespan_s), 1),
                               "energy_kwh": round(float(r.energy_kwh), 4), "sorties": int(r.sorties)}
                              for r in nd.itertuples()],
             "dominated": [{"src": r.src, "label": r.label, "makespan_s": round(float(r.makespan_s), 1),
                            "energy_kwh": round(float(r.energy_kwh), 4)} for r in pts[pts.dominated].itertuples()],
             "makespan_lb_s": round(m_lb, 1), "energy_lb_at_ours_kwh": round(e_lb, 3),
             "gap_makespan_pct": round(gap_t, 2), "gap_energy_pct": round(gap_e, 2),
             "energy_lb_points": [{"cap_s": round(float(r.cap_s), 1), "lb_kwh": round(float(r.lb_kwh), 3)}
                                  for r in lbp.itertuples()],
             "energy_lb_unconstrained_kwh": round(K.lp_value("b_energy"), 3),
             "min_energy": {"makespan_s": round(float(me.makespan_s), 1), "energy_kwh": round(float(me.energy_kwh), 4)},
             "front_energy_drop_pct": round(100 * (1 - me.energy_kwh / om.energy_kwh), 2)}
    P.save(fig, "q2", "Q2-20_完成时间能耗前沿", stats=stats, tight=False)


# ---------------------------------------------------------------------------
# Q2-21 前沿上的机型构成（与 Q2-20 横轴对齐）
# ---------------------------------------------------------------------------
def _dodge(c: np.ndarray, w: float, gap: float, passes: int = 50) -> np.ndarray:
    """固定宽度 w 的条按真实位置 c 排列；相距不足 w + gap 的相邻两根向两侧对称错开。"""
    d = np.asarray(c, float).copy()
    for _ in range(passes):
        moved = False
        for i in range(1, len(d)):
            short = w + gap - (d[i] - d[i - 1])
            if short > 1e-9:
                d[i - 1] -= short / 2
                d[i] += short / 2
                moved = True
        if not moved:
            break
    return d


def q2_21():
    """前沿上每个方案一根固定宽度的堆叠条（以该方案的完成时间为中心，横轴与 Q2-20 对齐）：各机型的架次数。"""
    fig, ax, pal = P.fixed_figure("q2", 60, bottom_mm=10.5, top_mm=7.0, **_FL)
    pts, nd = _front()
    x0, x1 = _XL
    cols = [f"n_{g}" for g in D.TYPES]
    nd = nd[nd[cols].notna().all(axis=1)].reset_index(drop=True)
    w = 120.0
    # 与前一方案构成相同且相距不到一根条宽的（第 2 轮中间解与本文方案相差 3.3 s）合并为一根
    same = (nd[cols].diff().abs().sum(axis=1) == 0) & (nd.makespan_s.diff() < w) & (nd.index > 0)
    merged = nd[same].label.tolist()
    nd = nd[~same].reset_index(drop=True)
    cx = _dodge(nd.makespan_s.to_numpy(), w, gap=14.0)
    for i, r in nd.iterrows():
        lo = 0.0
        for g in D.TYPES:                                    # A 在最下，读数直接对纵轴
            n = float(r[f"n_{g}"])
            ax.add_patch(Rectangle((cx[i] - w / 2, lo), w, n, fc=pal.fill[g], ec=pal.line[g], lw=0.6, zorder=3))
            ax.text(cx[i], lo + n / 2, f"{n:.0f}", ha="center", va="center", fontsize=7.2, color=pal.line[g],
                    zorder=5)
            lo += n
        if r.src == "ours":
            ax.text(cx[i], lo + 0.6, "本文方案", ha="center", va="bottom", fontsize=7.5, color=INK, zorder=5)
    # 完成时间 < LP 下界：不可达（与 Q2-20 一致）
    m_lb = K.lp_value("c_makespan")
    ax.axvspan(x0, m_lb, fc=pal.fill["infeasible"], ec="none", zorder=0.2)
    ax.axvspan(x0, m_lb, fc="none", ec=pal.line["infeasible"], lw=0, hatch=pal.extra["hatches"]["infeasible"],
               zorder=0.3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, 28.5)
    ax.set_xticks(_XT)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.spines["left"].set_bounds(0, 25)
    ax.set_xlabel("完成时间 / s")
    ax.set_ylabel("架次数")
    P.light_grid(ax, axis="y")
    handles = [Patch(fc=pal.fill[g], ec=pal.line[g], lw=0.8, label=f"{g} 型") for g in D.TYPES]
    handles.append(Patch(fc=pal.fill["infeasible"], ec=pal.line["infeasible"], lw=0.0,
                         hatch=pal.extra["hatches"]["infeasible"], label="完成时间低于 LP 下界"))
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True, fontsize=7.5,
                 columnspacing=1.6, pad=0.04)
    stats = {"bars": [{"makespan_s": round(float(r.makespan_s), 1), "bar_center_s": round(float(cx[i]), 1),
                       "src": r.src, "label": r.label, **{g: int(r[f"n_{g}"]) for g in D.TYPES},
                       "total": int(r.sorties)} for i, r in nd.iterrows()],
             "bar_width_s": w, "merged_same_mix": merged,
             "A_range": [int(nd.n_A.max()), int(nd.n_A.min())], "B_range": [int(nd.n_B.min()), int(nd.n_B.max())],
             "C_range": [int(nd.n_C.min()), int(nd.n_C.max())],
             "pb_energy_mix_reproduced": bool(K.pb_energy_mix()["matches_record"])}
    P.save(fig, "q2", "Q2-21_前沿机型构成", stats=stats, tight=False)


# ---------------------------------------------------------------------------
# Q2-22 收益表热图
# ---------------------------------------------------------------------------
_COLS = [("makespan_s", "完成时间\n/ s", 1), ("energy_kwh", "总能耗\n/ kWh", 2), ("sorties", "架次数", 0),
         ("wmean_delivery_s", "加权平均送达\n时刻 / s", 1), ("tardiness", "加权延误", 1),
         ("hard_viol_s", "硬时限超时\n/ s", 1)]


def _fmt(v: float, nd: int) -> str:
    return "0" if abs(v) < 1e-9 else f"{v:.{nd}f}"


def q2_22():
    """行 = 方案，列 = 指标；格色 = 列内最小—最大归一化（0 = 该列最好，1 = 最差，幂次 0.5 拉开小差异），格内写原值。"""
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm

    T = K.plan_table()
    V = T[[c for c, _, _ in _COLS]].to_numpy(float)
    lo, hi = V.min(0), V.max(0)
    Z = (V - lo) / np.where(hi > lo, hi - lo, 1.0)
    fig, ax, pal = P.figure("q2", (160, 80))
    cmap = LinearSegmentedColormap.from_list("warm", pal.extra["seq_warm"][:208])      # 截去最深的一段，色调更柔和
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=1)
    im = ax.imshow(Z, cmap=cmap, norm=norm, aspect="auto")
    n, m = Z.shape
    for i in range(n):
        for j, (_c, _, nd) in enumerate(_COLS):
            best = abs(V[i, j] - lo[j]) < 1e-9
            dark = norm(Z[i, j]) > 0.72
            ax.text(j, i, _fmt(V[i, j], nd), ha="center", va="center", fontsize=7.5,
                    color="white" if dark else INK, fontweight="bold" if best else "normal", zorder=4)
    P.clean_heatmap(ax, lw=1.2)
    ax.set_xticks(range(m), [lab for _, lab, _ in _COLS])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=7.5, pad=2)
    ax.set_yticks(range(n), T.name.tolist())
    ax.tick_params(axis="y", pad=13, labelsize=8)
    for i, key in enumerate(T.key):                          # 行首标记：与 Q2-23 的线型、标记对应
        fc, ec, mkr, _ = plan_style(key, pal)
        ax.plot(-0.72, i, ls="", marker=mkr, ms=5.6, mfc=fc, mec=ec, mew=0.9, clip_on=False, zorder=5)
    i0 = int(np.flatnonzero(T.key == "ours")[0])
    ax.add_patch(Rectangle((-0.5, i0 - 0.5), m, 1, fc="none", ec=pal.line["ours"], lw=1.3, zorder=6, clip_on=False))
    cb = P.colorbar(fig, im, ax, ticks=[0, 0.1, 0.25, 0.5, 1], label="列内归一化：0 为该列最好，1 为该列最差",
                    orientation="horizontal", shrink=0.42, pad=0.03)
    cb.ax.set_xticklabels(["0", "0.1", "0.25", "0.5", "1"])
    cb.ax.tick_params(labelsize=7)
    stats = {"plans": {r.name: {c: round(float(getattr(r, c)), 4) for c, _, _ in _COLS} for r in T.itertuples()},
             "col_best": {c: T.name[int(np.argmin(V[:, j]))] for j, (c, _, _) in enumerate(_COLS)},
             "relax_saves_s": round(float(T.set_index("key").makespan_s["ours"]
                                          - T.set_index("key").makespan_s["relax_on_time→min_makespan"]), 1),
             "min_wdelivery_earlier_s": round(float(T.set_index("key").wmean_delivery_s["ours"]
                                                    - T.set_index("key").wmean_delivery_s["min_wdelivery"]), 1)}
    P.save(fig, "q2", "Q2-22_方案收益表热图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-23 平行坐标图
# ---------------------------------------------------------------------------
def q2_23():
    """同 Q2-22 的 6 个方案 × 6 项指标；各轴自带刻度、越低越好；加权延误轴按 log10(1 + x) 缩放（0 与 7 万并存）。"""
    T = K.plan_table()
    fig, ax, pal = P.figure("q2", (160, 86))
    L10 = np.log10

    def lin(lo_, hi_):
        return (lambda v: (np.asarray(v, float) - lo_) / (hi_ - lo_)), lo_, hi_

    axes = [("makespan_s", "完成时间 / s", *lin(5500, 10000), [6000, 7000, 8000, 9000, 10000]),
            ("energy_kwh", "总能耗 / kWh", *lin(58, 68), [58, 63, 68]),       # 刻度避开方案取值（60、62、66）
            ("sorties", "架次数", *lin(16, 26), [16, 21, 26]),                 # 同上（18、20、24、25）
            ("wmean_delivery_s", "加权平均送达时刻 / s", *lin(2500, 4000), [2500, 3000, 3500, 4000]),
            ("tardiness", "加权延误", (lambda v: L10(1 + np.asarray(v, float)) / 5.0), 0, 1e5,
             [0, 1e1, 1e2, 1e3, 1e4, 1e5]),
            ("hard_viol_s", "硬时限超时 / s", *lin(0, 2000), [0, 500, 1000, 1500, 2000])]
    xs = np.arange(len(axes))
    order = ["q1", "relax_on_time→min_makespan", "min_energy", "min_sorties", "min_wdelivery", "ours"]
    Ti = T.set_index("key")
    polys = {}
    for key in order:
        fc, ec, m, ls = plan_style(key, pal)
        ys = [float(f(Ti.loc[key, c])) for c, _, f, *_ in axes]
        polys[key] = np.asarray(ys)
        if key == "ours":
            ax.plot(xs, ys, color=fc, lw=3.0, zorder=3, solid_capstyle="round", alpha=0.95)
            ax.plot(xs, ys, ls="", marker=m, ms=6.5, mfc=fc, mec=ec, mew=0.9, zorder=6)
        else:
            ax.plot(xs, ys, color=ec, lw=1.2, ls=ls, zorder=4)
            ax.plot(xs, ys, ls="", marker=m, ms=5.2, mfc=fc, mec=ec, mew=0.8, zorder=5)
    labels = []
    minor = {"energy_kwh": np.arange(58, 69), "sorties": np.arange(16, 27)}      # 每 1 kWh、每 1 架次一个小刻度
    for x, (col, name, f, _lo, _hi, ticks) in zip(xs, axes, strict=True):
        ax.plot([x, x], [0, 1], color="#8A8A8A", lw=0.8, zorder=1)
        for t in minor.get(col, []):
            if t not in ticks:
                ax.plot([x - 0.014, x], [float(f(t))] * 2, color="#A8A8A8", lw=0.5, zorder=1)
        for t in ticks:
            yy = float(f(t))
            lab = ("0" if t == 0 else f"$10^{{{int(round(L10(t)))}}}$") if name.startswith("加权延误") else f"{t:g}"
            labels.append((x, yy, ax.text(x - 0.075, yy, lab, ha="right", va="center", fontsize=7, color=SUB,
                                          zorder=8, path_effects=HALO3)))
        ax.text(x, 1.045, name, ha="center", va="bottom", fontsize=8)
    ax.text(xs.mean(), -0.06, "各轴均为越低越好；加权延误轴为对数刻度", fontsize=7, color=SUB, ha="center", va="top")
    ax.set_xlim(-0.45, len(axes) - 0.62)
    ax.set_ylim(-0.1, 1.13)
    ax.set_axis_off()
    handles = []
    for key, name in K.PLANS:
        fc, ec, m, ls = plan_style(key, pal)
        handles.append(Line2D([], [], color=fc if key == "ours" else ec, lw=3.0 if key == "ours" else 1.2,
                              ls="-" if key == "ours" else ls, marker=m, ms=5, mfc=fc, mec=ec, label=name))
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=6, center=True, fontsize=7.5,
                 columnspacing=1.3, handlelength=2.2, pad=0.02)
    # 刻度数字放在折线少的一侧：先按版面定稿，再逐个检查左 / 右两侧是否有折线穿过数字，选穿过少的一侧
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    seg_x = np.linspace(0, 1, 400)
    pts = np.concatenate([np.c_[x0 + seg_x, ys[i] + (ys[i + 1] - ys[i]) * seg_x]
                          for ys in polys.values() for i, x0 in enumerate(xs[:-1])])

    pad = 2.5 * fig.dpi / 150                                # 约 0.4 mm：数字外缘与折线中心线的最小间距（另有白色描边）

    def hits(txt):
        b = txt.get_window_extent(r)
        (bx0, by0), (bx1, by1) = inv.transform([(b.x0 - pad, b.y0 - pad), (b.x1 + pad, b.y1 + pad)])
        return int(((pts[:, 0] > bx0) & (pts[:, 0] < bx1) & (pts[:, 1] > by0) & (pts[:, 1] < by1)).sum())

    sides = {}
    for x, yy, txt in labels:                                # 左右两侧各试一次，取折线穿过少的一侧（并有白色描边）
        cand = []
        for sgn in (-1, 1):
            txt.set_position((x + sgn * 0.075, yy))
            txt.set_ha("right" if sgn < 0 else "left")
            cand.append((hits(txt), sgn))
        n, sgn = min(cand)
        txt.set_position((x + sgn * 0.075, yy))
        txt.set_ha("right" if sgn < 0 else "left")
        ax.plot([x, x + sgn * 0.025], [yy, yy], color="#8A8A8A", lw=0.6, zorder=1)
        sides[f"{axes[int(x)][1]} {txt.get_text()}"] = ["左" if sgn < 0 else "右", n]
    stats = {r_.name: {c: round(float(getattr(r_, c)), 4) for c, *_ in axes} for r_ in T.itertuples()}
    stats["tick_label_side"] = sides
    P.save(fig, "q2", "Q2-23_方案平行坐标图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-24 问题一 / 问题二哑铃图
# ---------------------------------------------------------------------------
def q2_24():
    """问题一的最优单点方案放进问题二的实体机队、电池周转与时限中执行，与本文方案逐项对比（各项越低越好）。
    横轴为本文方案相对问题一方案的变化（%），行下小字为两方案原值。"""
    q1 = D.table("q2_q1_baseline.csv").iloc[0]
    s = io.result_json("q2", "q2_summary.json")["main"]
    dv = D.deliveries()
    n_box = len(dv)
    late_ours = int((dv.slack_s < -1e-9).sum())
    rows = [("完成时间 / s", q1.makespan_s, s["makespan_s"], 1),
            ("加权平均送达时刻 / s", q1.wmean_delivery_s, s["wmean_delivery_s"], 1),
            ("未准时送达箱数", n_box - q1.on_time_boxes, late_ours, 0),
            ("硬时限超时合计 / s", q1.hard_viol_s, s["hard_viol_s"], 1),
            ("总能耗 / kWh", q1.energy_kwh, s["energy_kwh"], 2),
            ("架次数", q1.sorties, s["sorties"], 0)]
    ch = [100 * (b / a - 1) for _, a, b, _ in rows]
    order = np.argsort(ch)[::-1]                               # 自下而上：变化由大到小（最上为降幅最大）
    fig, ax, pal = P.figure("q2", (107, 84))
    ax.axvline(0, color=pal.ref, lw=0.8, zorder=1)
    fq, eq, mq, _ = plan_style("q1", pal)
    fo, eo, mo, _ = plan_style("ours", pal)
    ys = np.arange(len(rows))
    for y, k in zip(ys, order, strict=True):
        v = ch[k]
        key = "neg" if v < 0 else "pos"
        ax.plot([0, v], [y, y], color=pal.fill[key], lw=3.2, solid_capstyle="butt", zorder=2)
        ax.plot(0, y, ls="", marker=mq, ms=6.4, mfc=fq, mec=eq, mew=0.9, zorder=4)
        ax.plot(v, y, ls="", marker=mo, ms=6.8, mfc=fo, mec=eo, mew=0.9, zorder=5)
        txt = f"{num(v, 0 if abs(v - round(v)) < 1e-9 else 1, sign=True)}%"
        ax.text(v + (-5.5 if v < 0 else 5.5), y + 0.02, txt, ha="right" if v < 0 else "left",
                va="center", fontsize=7.5, color=pal.line[key], zorder=6)
        name, a, b, nd = rows[k]
        ax.text(-0.02, y - 0.3, f"{_fmt(a, nd)} → {_fmt(b, nd)}", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=6.8, color=SUB)
    ax.set_yticks(ys, [rows[k][0] for k in order])
    ax.tick_params(axis="y", length=0, pad=4)
    for t in ax.get_yticklabels():
        t.set_va("bottom")
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-136, 62)
    ax.set_xticks([-100, -75, -50, -25, 0, 25, 50])
    ax.spines["bottom"].set_bounds(-100, 50)
    from q2.draw_b import minus_axis
    minus_axis(ax.xaxis)
    ax.set_ylim(-0.7, len(rows) - 0.35)
    ax.set_xlabel("本文方案相对问题一方案的变化 / %")
    P.light_grid(ax, axis="x")
    handles = [handle(fq, eq, mq, 6, label="问题一方案，按问题二条件执行"), handle(fo, eo, mo, 6.4, label="本文方案")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=2, center=True, fontsize=7.5,
                 columnspacing=1.6)
    stats = {name: {"q1": round(float(a), 4), "ours": round(float(b), 4), "change_pct": round(float(c), 2)}
             for (name, a, b, _), c in zip(rows, ch, strict=True)}
    stats["q1_tardiness"] = round(float(q1.tardiness), 1)
    stats["q1_max_late_s"] = round(float(q1.max_late_s), 1)
    P.save(fig, "q2", "Q2-24_问题一二对比哑铃图", stats=stats)


FIGS = [("Q2-20", q2_20), ("Q2-21", q2_21), ("Q2-22", q2_22), ("Q2-23", q2_23), ("Q2-24", q2_24)]
