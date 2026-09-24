"""问题一 D 组：1.3 三目标权衡（Q1-24 ~ Q1-32）。"""
from __future__ import annotations

import math

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter

from common import io
from common import plot as P
from q1 import calc_tradeoff as T
from q1 import data as D

# 方案 → (配色角色, 标记, 名称)；mixed_time 与 mixed_lex 完全相同，不重复画
PLANS = {
    "mixed_lex": ("ours", "D", "推荐方案"),
    "mixed_energy": ("alt", "D", "能耗优先方案"),
    "only_A": ("A", "^", "只用 A 型"),
    "only_B": ("B", "s", "只用 B 型"),
    "only_C": ("C", "o", "只用 C 型"),
}
INK, SUB = "#3A3A3A", "#6B6B6B"
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]


def _plans():
    S = io.q1_table("q1_plans_summary.csv").set_index("plan_id")
    occ = io.q1_table("q1_occupancy.csv").set_index("plan_id")
    S["battery_h"] = occ.battery_time_s / 3600
    S["drone_h"] = occ.drone_time_s / 3600
    return S


def _mk(ax, x, y, key, mk, pal, ms=6.5, z=5, **kw):
    return ax.plot(x, y, ls="", marker=mk, ms=ms, mfc=pal.fill[key], mec=pal.line[key], mew=0.9, zorder=z, **kw)


def _num(v: float, nd: int = 2, sign: bool = True) -> str:
    """带正负号的数字，负号用 U+2212（排版上的减号），与坐标轴的 _minus_axis 一致。"""
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "−")


def _minus_axis(axis, fmt="{:g}"):
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v).replace("-", "−")))


def _alpha(c, a):
    return (*to_rgb(c), a)


# ---------------------------------------------------------------------------
# Q1-24 目标空间图
# ---------------------------------------------------------------------------
def q1_24():
    """架次—能耗目标空间：5 个方案（累计时间写在图例里），Pareto 前沿支配区浅底，内嵌放大前沿两点。"""
    fig, ax, pal = P.figure("q1", (160, 88))
    S = _plans()
    pp = T.pareto_points()
    s1, e1, t1 = pp.iloc[0]
    s2, e2, t2 = pp.iloc[1]
    xmax, ymax = 56.0, 118.0
    stair = [(s1, ymax), (s1, e1), (s2, e1), (s2, e2), (xmax, e2), (xmax, ymax)]
    ax.add_patch(Polygon(stair, closed=True, fc=pal.fill["band"], ec="none", zorder=0))
    ax.plot([p[0] for p in stair[:5]], [p[1] for p in stair[:5]], color=pal.line["band"], lw=0.8, zorder=1)
    handles = []
    for pid, (key, mk, name) in PLANS.items():
        r = S.loc[pid]
        _mk(ax, r.sorties, r.energy_kwh, key, mk, pal, ms=7.5 if pid == "mixed_lex" else 6.5,
            z=6 if pid == "mixed_lex" else 5)
        handles.append(Line2D([], [], ls="", marker=mk, ms=6, mfc=pal.fill[key], mec=pal.line[key], mew=0.9,
                              label=f"{name}（累计 {r.time_h:.2f} h）"))
    handles.append(Patch(fc=pal.fill["band"], ec=pal.line["band"], lw=0.6, label="被 Pareto 前沿支配的区域"))
    ax.set_xlim(14, xmax)
    ax.set_ylim(50, ymax)
    ax.set_xticks([20, 30, 40, 50])
    ax.set_xlabel("架次数")
    ax.set_ylabel("总能耗 / kWh")
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True,
                 fontsize=7.5, columnspacing=1.4)
    # 内嵌放大：Pareto 前沿两点
    ins = ax.inset_axes([0.25, 0.42, 0.36, 0.53])
    ins.add_patch(Polygon([(s1, 60), (s1, e1), (s2, e1), (s2, e2), (20, e2), (20, 60)], closed=True,
                          fc=pal.fill["band"], ec="none", zorder=0))
    ins.plot([s1, s1, s2, s2, 20], [60, e1, e1, e2, e2], color=pal.line["band"], lw=0.8, zorder=1)
    ins.plot([s1, s2], [e1, e2], color="#9A9A9A", lw=0.7, ls=(0, (3, 2)), zorder=2)
    _mk(ins, s1, e1, "ours", "D", pal, ms=7.5, z=6)
    _mk(ins, s2, e2, "alt", "D", pal, ms=7, z=6)
    ins.text(s1 + 0.5, e2 - 0.012, f"+1 架次，+{(t2 - t1) / 3600:.2f} h\n{_num(e2 - e1, 3)} kWh"
             f"（{_num(100 * (e2 / e1 - 1), 2)}%）", fontsize=7, color=INK, ha="center", va="top", linespacing=1.25)
    ins.set_xlim(17.45, 19.55)
    ins.set_ylim(58.99, 59.19)
    ins.set_xticks([18, 19])
    ins.set_yticks([59.0, 59.05, 59.1, 59.15])
    ins.tick_params(labelsize=7, length=2)
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color("#9A9A9A")
        sp.set_linewidth(0.6)
    ins.text(0.03, 0.96, "Pareto 前沿（放大）", transform=ins.transAxes, fontsize=7, color=SUB, va="top")
    ax.indicate_inset_zoom(ins, edgecolor="#9A9A9A", lw=0.6, alpha=1)
    stats = {pid: {"sorties": int(S.loc[pid, "sorties"]), "energy_kwh": round(float(S.loc[pid, "energy_kwh"]), 4),
                   "time_h": round(float(S.loc[pid, "time_h"]), 4)} for pid in PLANS}
    stats["pareto_delta"] = {"sorties": 1, "energy_kwh": round(e2 - e1, 4), "energy_pct": round(100 * (e2 / e1 - 1), 3),
                             "time_h": round((t2 - t1) / 3600, 4), "time_pct": round(100 * (t2 / t1 - 1), 3)}
    stats["mixed_vs_onlyC_energy_pct"] = round(100 * (S.loc["mixed_lex", "energy_kwh"] / S.loc["only_C", "energy_kwh"] - 1), 2)
    stats["mixed_vs_onlyB_energy_pct"] = round(100 * (S.loc["mixed_lex", "energy_kwh"] / S.loc["only_B", "energy_kwh"] - 1), 2)
    P.save(fig, "q1", "Q1-24_目标空间图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-25 权重空间分解三角图
# ---------------------------------------------------------------------------
H = math.sqrt(3) / 2


def _tern(ws, wE, wT):
    """重心坐标 → 平面：w_s 左下、w_T 右下、w_E 顶点。"""
    return 0.5 * np.asarray(wE) + np.asarray(wT), H * np.asarray(wE)


def _edge_pts(part):
    """P2 区域在两条边上的端点（左边 w_T = 0，右边 w_s = 0）。"""
    e1, e2 = part["wE_edge_sT0"], part["wE_edge_s0"]
    return _tern(1 - e1, e1, 0.0), _tern(0.0, e2, 1 - e2)


def _draw_simplex(ax, pal, part, grid=True):
    (lx, ly), (rx, ry) = _edge_pts(part)
    ax.add_patch(Polygon([(0, 0), (1, 0), (rx, ry), (lx, ly)], closed=True, fc=_alpha(pal.fill["ours"], 0.30),
                         ec="none", zorder=1))
    ax.add_patch(Polygon([(lx, ly), (rx, ry), (0.5, H)], closed=True, fc=_alpha(pal.fill["alt"], 0.60), ec="none",
                         zorder=1))
    if grid:
        for c in (0.2, 0.4, 0.6, 0.8):
            for a, b in ((_tern(1 - c, c, 0), _tern(0, c, 1 - c)), (_tern(1 - c, 0, c), _tern(0, 1 - c, c)),
                         (_tern(c, 1 - c, 0), _tern(c, 0, 1 - c))):
                ax.plot([a[0], b[0]], [a[1], b[1]], color="white", lw=0.7, zorder=2)
    ax.plot([lx, rx], [ly, ry], color=INK, lw=1.0, zorder=4)
    ax.add_patch(Polygon([(0, 0), (1, 0), (0.5, H)], closed=True, fc="none", ec="#5A5A5A", lw=0.8, zorder=5))


def q1_25():
    """权重空间分解：三目标（各除以推荐方案的目标值）加权和最小时，单纯形上哪个 Pareto 解最优。

    点线为按 Pareto 前沿极差归一化（最有利于能耗优先方案）时的分界；放大图中虚线为按 6 个方案极差归一化时的分界。
    """
    fig, ax, pal = P.figure("q1", (107, 100))
    S = _plans()
    pp = T.pareto_points()
    rng_all = np.array([S.sorties.max() - S.sorties.min(), S.energy_kwh.max() - S.energy_kwh.min(),
                        S.time_s.max() - S.time_s.min()])
    parts = {"pct": T.weight_partition(pp.iloc[0].to_numpy()), "all": T.weight_partition(rng_all),
             "front": T.weight_partition(np.abs(pp.iloc[1].to_numpy() - pp.iloc[0].to_numpy()))}
    _draw_simplex(ax, pal, parts["pct"])
    fr = parts["front"]
    (fx0, fy0), (fx1, fy1) = _edge_pts(fr)
    ax.plot([fx0, fx1], [fy0, fy1], color=INK, lw=0.9, ls=(0, (1.2, 1.6)), zorder=4)
    # 刻度（逆时针：时间权重在底边、能耗权重在右边、架次权重在左边）；顶点处不标 0 与 1
    for c in (0.2, 0.4, 0.6, 0.8):
        x, y = _tern(1 - c, 0, c)
        ax.text(x, y - 0.03, f"{c:.1f}", ha="center", va="top", fontsize=7.5)
        x, y = _tern(0, c, 1 - c)
        ax.text(x + 0.028, y + 0.012, f"{c:.1f}", ha="left", va="center", fontsize=7.5)
        x, y = _tern(c, 1 - c, 0)
        ax.text(x - 0.028, y + 0.012, f"{c:.1f}", ha="right", va="center", fontsize=7.5)
    ax.text(0.5, -0.1, "时间权重 →", ha="center", va="top", fontsize=9)
    for side, rot in ((1, -60), (-1, 60)):          # 两条斜边的标题放在边外侧（沿法向外移），避开刻度与放大图
        mx, my = 0.5 + side * 0.35, H * 0.3
        nx, ny = side * math.cos(math.radians(30)), math.sin(math.radians(30))
        ax.text(mx + 0.2 * nx, my + 0.2 * ny, "← 能耗权重" if side > 0 else "← 架次权重", ha="center",
                va="center", fontsize=9, rotation=rot)
    for (x, y, s, ha, va) in ((-0.02, -0.02, "只看架次", "right", "top"), (1.02, -0.02, "只看时间", "left", "top"),
                              (0.5, H + 0.025, "只看能耗", "center", "bottom")):
        ax.text(x, y, s, ha=ha, va=va, fontsize=7.5, color=SUB)
    # 等权重点
    ex, ey = _tern(1 / 3, 1 / 3, 1 / 3)
    ax.plot(ex, ey, ls="", marker="o", ms=5, mfc="white", mec=INK, mew=0.9, zorder=6)
    ax.text(ex + 0.03, ey, "等权重", fontsize=7.5, va="center", ha="left", color=INK, zorder=6)
    ax.text(0.5, 0.17, f"推荐方案最优\n占权重空间 {100 * (1 - parts['pct']['p2_area_frac']):.2f}%", ha="center",
            va="center", fontsize=8, color=pal.line["ours"], linespacing=1.3, zorder=6)
    ax.text(0.5, fy0 - 0.018, f"点线：按前沿极差归一化时的分界\n（此时推荐方案仍占 {100 * (1 - fr['p2_area_frac']):.0f}%）",
            fontsize=6.8, color=SUB, ha="center", va="top", linespacing=1.2, zorder=6)
    ax.set_xlim(-0.22, 1.22)
    ax.set_ylim(-0.16, H + 0.07)
    ax.set_aspect("equal")
    ax.set_axis_off()
    # 顶点放大
    ins = ax.inset_axes([0.69, 0.60, 0.31, 0.37])
    _draw_simplex(ins, pal, parts["pct"], grid=False)
    (ax0, ay0), (ax1, ay1) = _edge_pts(parts["all"])
    ins.plot([ax0, ax1], [ay0, ay1], color=INK, lw=0.8, ls=(0, (4, 2)), zorder=4)
    for c in (0.94, 0.96, 0.98):
        a, b = _tern(1 - c, c, 0), _tern(0, c, 1 - c)
        ins.plot([a[0], b[0]], [a[1], b[1]], color="#C8C8C8", lw=0.5, zorder=2)
        ins.text(b[0] + 0.004, b[1], f"{c:.2f}", fontsize=6.5, va="center", ha="left", color=SUB)
    ins.text(0.97, 0.97, "能耗权重", transform=ins.transAxes, fontsize=6.5, color=SUB, va="top", ha="right")
    ins.set_xlim(0.5 - 0.05, 0.5 + 0.05)
    ins.set_ylim(H * 0.925, H * 1.003)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_visible(True)
        sp.set_color("#9A9A9A")
        sp.set_linewidth(0.6)
    ax.indicate_inset_zoom(ins, edgecolor="#9A9A9A", lw=0.6, alpha=1)
    handles = [Patch(fc=_alpha(pal.fill["ours"], 0.30), ec="none", label="推荐方案（18 架次）最优"),
               Patch(fc=_alpha(pal.fill["alt"], 0.60), ec="none", label="能耗优先方案（19 架次）最优"),
               Line2D([], [], color=INK, lw=1.0, label="分界：各目标除以推荐方案的值"),
               Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)), label="分界：按 6 个方案的极差归一化")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=2, center=True, fontsize=7.2,
                 columnspacing=1.0, handlelength=1.8, pad=0.0)
    d = pp.iloc[1].to_numpy() - pp.iloc[0].to_numpy()
    stats = {k: {"wE_threshold_left": round(v["wE_edge_sT0"], 4), "wE_threshold_right": round(v["wE_edge_s0"], 4),
                 "p2_area_pct": round(100 * v["p2_area_frac"], 3)} for k, v in parts.items()}
    stats["pct_coef"] = [round(float(x), 5) for x in parts["pct"]["c"]]
    stats["implied_rate"] = {"sorties_per_kwh": round(float(d[0] / -d[1]), 2),
                             "hours_per_kwh": round(float(d[2] / -d[1] / 3600), 2)}
    P.save(fig, "q1", "Q1-25_权重空间分解三角图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-26 ε-约束扫描阶梯图
# ---------------------------------------------------------------------------
def q1_26():
    """全局架次上限 K 下的最小总能耗（上）与累计时间（下）；K < 18 不可行。"""
    fig, (ax, bx), pal = P.subplots("q1", (107, 88), 2, 1, sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
    ep = T.eps_scan()
    kmin, kshow = int(ep.K.min()), 28
    sub = ep[ep.K <= kshow]
    for a in (ax, bx):
        a.axvspan(15.5, kmin - 0.5, fc=pal.fill["infeasible"], ec="none", zorder=0)
        a.axvspan(15.5, kmin - 0.5, fc="none", hatch="////", ec=pal.line["infeasible"], lw=0, zorder=0.5)
    # 上：最小能耗
    ax.step(sub.K, sub.e_min, where="post", color="#9A9A9A", lw=1.0, zorder=2)
    ax.plot(sub.K[sub.K >= kmin + 2], sub.e_min[sub.K >= kmin + 2], ls="", marker="o", ms=3.2, mfc="white",
            mec="#8A8A8A", mew=0.7, zorder=3)
    e18, e19 = float(ep.e_min.iloc[0]), float(ep.e_min.iloc[1])
    _mk(ax, kmin, e18, "ours", "D", pal, ms=7, z=5)
    _mk(ax, kmin + 1, e19, "alt", "D", pal, ms=6.5, z=5)
    ax.annotate(f"S008 由 1×C 改 2×B\n能耗 {_num(e19 - e18, 3)} kWh", xy=(kmin + 1, e19), xytext=(kmin + 2.2, e18 - 0.01),
                fontsize=7.2, color=INK, ha="left", va="center", linespacing=1.2,
                arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6, shrinkA=2, shrinkB=4, mutation_scale=6))
    ax.text(kshow - 0.2, e19 + 0.012, f"K ≥ {kmin + 1} 后不再下降（已算至 K = {int(ep.K.max())}）", fontsize=7,
            color=SUB, ha="right", va="bottom")
    ax.set_ylim(58.99, 59.17)
    ax.set_yticks([59.0, 59.05, 59.1, 59.15])
    ax.set_ylabel("最小总能耗 / kWh")
    ax.text((15.5 + kmin - 0.5) / 2, 59.08, f"不可行\n（至少\n{kmin} 架次）", fontsize=7, color=SUB, ha="center",
            va="center", linespacing=1.15, bbox=dict(fc="white", ec="none", pad=1.2), zorder=3)
    # 下：时间
    th, tl = sub.t_min / 3600, sub.t_at_emin / 3600
    bx.step(sub.K, tl, where="post", color=pal.line["alt"], lw=1.0, ls=(0, (3, 2)), zorder=2)
    bx.step(sub.K, th, where="post", color=pal.line["ours"], lw=1.2, zorder=3)
    bx.plot(sub.K[sub.K >= kmin + 1], tl[sub.K >= kmin + 1], ls="", marker="D", ms=4, mfc=pal.fill["alt"],
            mec=pal.line["alt"], mew=0.7, zorder=4)
    bx.plot(sub.K, th, ls="", marker="D", ms=4, mfc=pal.fill["ours"], mec=pal.line["ours"], mew=0.7, zorder=4)
    bx.set_ylim(8.9, 9.8)
    bx.set_yticks([9.0, 9.2, 9.4, 9.6])
    bx.set_ylabel("累计作业时间 / h")
    bx.set_xlabel("允许的架次上限 K")
    bx.set_xlim(15.5, kshow + 0.5)
    bx.set_xticks(range(16, kshow + 1, 2))
    handles = [Line2D([], [], color=pal.line["ours"], lw=1.2, marker="D", ms=4, mfc=pal.fill["ours"],
                      mec=pal.line["ours"], label="最短累计时间"),
               Line2D([], [], color=pal.line["alt"], lw=1.0, ls=(0, (3, 2)), marker="D", ms=4, mfc=pal.fill["alt"],
                      mec=pal.line["alt"], label="能耗最优方案的累计时间")]
    bx.legend(handles=handles, loc="center right", fontsize=7.2, ncol=1, borderaxespad=0.3)
    for a in (ax, bx):
        P.light_grid(a, axis="y")
    stats = {"K_min": kmin, "E_at_Kmin": round(e18, 4), "E_at_Kmin_plus1": round(e19, 4),
             "E_flat_from_K": kmin + 1, "K_max_checked": int(ep.K.max()),
             "T_min_h": round(float(ep.t_min.iloc[0]) / 3600, 4),
             "T_at_emin_h_K19": round(float(ep.t_at_emin.iloc[1]) / 3600, 4)}
    P.save(fig, "q1", "Q1-26_ε约束扫描阶梯图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-27 差异显式矩阵
# ---------------------------------------------------------------------------
def q1_27():
    """3 目标 × 15 区：推荐方案是否达到该区各目标的最小值（✓），未达到的格写相对差；底行为各区 Pareto 点。"""
    fig, ax, pal = P.figure("q1", (160, 72), layout=None)
    fr = io.q1_table("q1_pareto_area.csv")
    rec = io.q1_table("q1_plans_by_area.csv")
    rec = rec[rec.plan_id == "mixed_lex"].set_index("area_id")
    areas = list(rec.index)
    rows = [("sorties", "架次数"), ("energy_kwh", "总能耗"), ("time_s", "累计时间")]
    gold, rose = _alpha(pal.fill["ours"], 0.28), _alpha(pal.fill["alt"], 0.55)
    y_par = -0.35                                   # Pareto 点行（与目标行之间留空）
    gaps = {}
    for j, a in enumerate(areas):
        f = fr[fr.area_id == a]
        for i, (c, _) in enumerate(rows):
            y = len(rows) - i
            m, v = f[c].min(), rec.loc[a, c]
            gap = v - m
            ok = gap <= 1e-6 * max(1.0, abs(m))
            ax.add_patch(FancyBboxPatch((j + 0.07, y + 0.07), 0.86, 0.86, boxstyle="round,pad=0,rounding_size=0.12",
                                        fc=gold if ok else rose, ec="none", zorder=1))
            if ok:
                ax.plot([j + 0.33, j + 0.45, j + 0.67], [y + 0.52, y + 0.37, y + 0.66], color=pal.line["ours"],
                        lw=1.2, solid_capstyle="round", solid_joinstyle="round", zorder=2)
            else:
                ax.text(j + 0.5, y + 0.5, f"+{100 * gap / m:.1f}%", ha="center", va="center", fontsize=6.6,
                        color="#7A3A5C", zorder=2)
                gaps[f"{a}_{c}"] = {"gap": round(float(gap), 4), "pct": round(float(100 * gap / m), 3)}
        # Pareto 点：推荐方案所选的为金色，其余为玫瑰色
        pts = f.sort_values("sorties")
        xs = j + 0.5 + 0.24 * (np.arange(len(pts)) - (len(pts) - 1) / 2)
        for x, (_, p) in zip(xs, pts.iterrows(), strict=True):
            chosen = abs(p.energy_kwh - rec.loc[a, "energy_kwh"]) < 1e-6
            _mk(ax, x, y_par + 0.5, "ours" if chosen else "alt", "D", pal, ms=4.6, z=3)
    s8 = fr[fr.area_id == "S008"].sort_values("sorties")
    j8 = areas.index("S008")
    d_e = s8.energy_kwh.iloc[1] - s8.energy_kwh.iloc[0]
    d_t = s8.time_s.iloc[1] - s8.time_s.iloc[0]
    ax.annotate(f"S008 另有 2×B：能耗 {_num(d_e, 3)} kWh，但多 1 架次、多 {d_t / 60:.0f} min",
                xy=(j8 + 0.62, y_par + 0.3), xytext=(j8 + 1.0, y_par - 0.45), fontsize=7, color=INK, ha="left",
                va="center", arrowprops=dict(arrowstyle="-", color="#9A9A9A", lw=0.6, shrinkA=1, shrinkB=2,
                                             connectionstyle="angle,angleA=0,angleB=90,rad=0"))
    ax.set_xlim(-0.05, len(areas) + 0.05)
    ax.set_ylim(y_par - 0.8, len(rows) + 1.05)
    # 手动定位坐标区，使格子为正方形：宽 140 mm 对应 15.1 个单位
    W, Hf = fig.get_size_inches() * 25.4
    unit = 140 / (len(areas) + 0.1)
    h_mm = unit * (len(rows) + 1.05 - (y_par - 0.8))
    ax.set_position([18 / W, 13 / Hf, 140 / W, h_mm / Hf])
    ax.set_xticks(np.arange(len(areas)) + 0.5, areas)
    ax.xaxis.tick_top()
    ax.set_yticks([len(rows) - i + 0.5 for i in range(len(rows))] + [y_par + 0.5],
                  [r[1] for r in rows] + ["Pareto 点"])
    ax.tick_params(length=0, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    handles = [Line2D([], [], color=pal.line["ours"], lw=1.2, label="达到该区该目标的最小值"),
               Patch(fc=rose, ec="none", label="高于该区最小值（格内为相对差）"),
               Line2D([], [], ls="", marker="D", ms=4.6, mfc=pal.fill["ours"], mec=pal.line["ours"],
                      label="推荐方案所选的 Pareto 点"),
               Line2D([], [], ls="", marker="D", ms=4.6, mfc=pal.fill["alt"], mec=pal.line["alt"],
                      label="该区另一个 Pareto 点")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=7.2,
              borderaxespad=0, columnspacing=1.2, handlelength=1.5)
    n_ideal = int(sum(len(fr[fr.area_id == a]) == 1 for a in areas))
    stats = {"areas_with_ideal_point": n_ideal, "non_ideal_areas": [a for a in areas if len(fr[fr.area_id == a]) > 1],
             "gaps": gaps, "S008_alt_delta": {"energy_kwh": round(float(d_e), 4), "time_s": round(float(d_t), 1),
                                              "time_min": round(float(d_t) / 60, 1)}}
    P.save(fig, "q1", "Q1-27_差异显式矩阵", stats=stats)


# ---------------------------------------------------------------------------
# Q1-28 S008 取舍哑铃图
# ---------------------------------------------------------------------------
def q1_28():
    """S008 的两个 Pareto 选择：以 1×C 为基准，2×B 在架次、无人机占用、充电、电池占用、能耗上的相对变化。"""
    fig, ax, pal = P.figure("q1", (107, 62))
    o = io.q1_table("q1_occupancy_s008.csv").sort_values("sorties").reset_index(drop=True)
    base, alt = o.iloc[0], o.iloc[1]
    rows = [("架次数", "sorties"), ("无人机占用时间", "drone_time_s"), ("电池占用时间", "battery_time_s"),
            ("充电时间", "charge_time_s"), ("总能耗", "energy_kwh")]
    vals = [100 * (alt[c] / base[c] - 1) for _, c in rows]
    order = np.argsort(vals)
    ys = np.arange(len(rows))
    ax.axvline(0, color=pal.ref, lw=0.8, zorder=1)
    for y, k in zip(ys, order, strict=True):
        v = vals[k]
        ax.plot([0, v], [y, y], color="#C9C3BA", lw=2.6, solid_capstyle="round", zorder=2)
        _mk(ax, 0, y, "ours", "D", pal, ms=6.5, z=4)
        _mk(ax, v, y, "alt", "D", pal, ms=6.5, z=5)
        txt = (f"{_num(v, 0 if abs(v - round(v)) < 1e-9 else 1)}%" if abs(v) >= 10
               else f"{_num(v, 2)}%（唯一减少的一项）")
        ax.text(max(v, 0) + 3.2, y, txt, fontsize=7.5, ha="left", va="center", color=pal.line["alt"])
    ax.set_yticks(ys, [rows[k][0] for k in order])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-12, 120)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("2×B 相对 1×C 的变化 / %")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    P.light_grid(ax, axis="x")
    handles = [Line2D([], [], ls="", marker="D", ms=6, mfc=pal.fill["ours"], mec=pal.line["ours"],
                      label="1×C（推荐方案在 S008 的选择）"),
               Line2D([], [], ls="", marker="D", ms=6, mfc=pal.fill["alt"], mec=pal.line["alt"],
                      label="2×B（能耗优先方案的选择）")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=2, center=True, fontsize=7.5)
    stats = {r[0]: {"1xC": round(float(base[r[1]]), 4), "2xB": round(float(alt[r[1]]), 4),
                    "pct": round(float(vals[i]), 3)} for i, r in enumerate(rows)}
    P.save(fig, "q1", "Q1-28_S008取舍哑铃图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-29 平行坐标图
# ---------------------------------------------------------------------------
def q1_29():
    """5 个方案在架次、能耗、累计时间、电池占用四个指标上的平行坐标（各轴越低越好）。"""
    fig, ax, pal = P.figure("q1", (160, 84))
    S = _plans()
    axes = [("sorties", "架次数", (10, 60), [10, 20, 30, 40, 50, 60]),
            ("energy_kwh", "总能耗 / kWh", (50, 120), [50, 70, 90, 110]),
            ("time_h", "累计作业时间 / h", (5, 30), [5, 10, 15, 20, 25, 30]),
            ("battery_h", "电池占用时间 / h", (15, 45), [15, 25, 35, 45])]
    xs = np.arange(len(axes))
    for x, (_, name, (lo, hi), ticks) in zip(xs, axes, strict=True):
        ax.plot([x, x], [0, 1], color="#8A8A8A", lw=0.8, zorder=1)
        for t in ticks:
            yy = (t - lo) / (hi - lo)
            ax.plot([x - 0.02, x], [yy, yy], color="#8A8A8A", lw=0.6, zorder=1)
            ax.text(x - 0.05, yy, f"{t:g}", ha="right", va="center", fontsize=7, color=SUB, zorder=7,
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))      # 白底：折线穿过刻度值时仍可读
        ax.text(x, 1.05, name, ha="center", va="bottom", fontsize=8)
    for pid in ["only_A", "only_B", "only_C", "mixed_energy", "mixed_lex"]:
        key, mk, label = PLANS[pid]
        ys = [(S.loc[pid, c] - lo) / (hi - lo) for c, _, (lo, hi), _ in axes]
        if pid == "mixed_lex":
            ax.plot(xs, ys, color=pal.fill[key], lw=3.0, zorder=3, solid_capstyle="round")
            ax.plot(xs, ys, ls="", marker=mk, ms=6.5, mfc=pal.fill[key], mec=pal.line[key], mew=0.9, zorder=6)
        elif pid == "mixed_energy":
            ax.plot(xs, ys, color=pal.line[key], lw=0.9, ls=(0, (3, 2)), zorder=4)
            ax.plot(xs + 0.035, ys, ls="", marker=mk, ms=5, mfc=pal.fill[key], mec=pal.line[key], mew=0.8, zorder=6)
        else:
            ax.plot(xs, ys, color=pal.line[key], lw=1.3, zorder=3)
            ax.plot(xs, ys, ls="", marker=mk, ms=5.5, mfc=pal.fill[key], mec=pal.line[key], mew=0.8, zorder=5)
    ax.text(1.5, -0.03, "各轴均为越低越好", fontsize=7, color=SUB, ha="center", va="top")
    ax.set_xlim(-0.3, len(axes) - 0.7)
    ax.set_ylim(-0.08, 1.14)
    ax.set_axis_off()
    handles = [Line2D([], [], color=pal.fill["ours"] if pid == "mixed_lex" else pal.line[PLANS[pid][0]],
                      lw=3.0 if pid == "mixed_lex" else (0.9 if pid == "mixed_energy" else 1.3),
                      ls=(0, (3, 2)) if pid == "mixed_energy" else "-", marker=PLANS[pid][1], ms=5,
                      mfc=pal.fill[PLANS[pid][0]], mec=pal.line[PLANS[pid][0]], label=PLANS[pid][2])
               for pid in ["mixed_lex", "mixed_energy", "only_A", "only_B", "only_C"]]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=5, center=True, fontsize=7.5,
                 pad=0.04)
    stats = {pid: {c: round(float(S.loc[pid, c]), 4) for c, *_ in axes} for pid in PLANS}
    P.save(fig, "q1", "Q1-29_方案平行坐标图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-30 逐区瀑布图
# ---------------------------------------------------------------------------
def q1_30():
    """从"只用 C 型"逐区累计到混合方案的节能（左轴），右轴换算为总能耗；只画有差异的服务区。"""
    fig, ax, pal = P.figure("q1", (160, 80))
    pa = io.q1_table("q1_plans_by_area.csv")
    lex = pa[pa.plan_id == "mixed_lex"].set_index("area_id")
    oc = pa[pa.plan_id == "only_C"].set_index("area_id")
    d = (lex.energy_kwh - oc.energy_kwh).sort_values()
    nz = d[d < -1e-9]
    zero = [a for a in d.index if a not in nz.index]
    e0 = float(oc.energy_kwh.sum())
    cum, w = 0.0, 0.62
    for i, v in enumerate(nz.to_numpy()):
        ax.add_patch(Rectangle((i - w / 2, cum + v), w, -v, fc=pal.fill["B"], ec=pal.line["B"], lw=0.6, zorder=3))
        if i < len(nz) - 1:
            ax.plot([i + w / 2, i + 1 - w / 2], [cum + v, cum + v], color="#9A9A9A", lw=0.6, ls=(0, (2, 1.5)),
                    zorder=2)
        ax.text(i, cum + v - 0.25, _num(v, 2, sign=False), ha="center", va="top", fontsize=6.8, color=pal.line["B"])
        cum += v
    n = len(nz)
    ax.plot([n - 1 + w / 2, n + 0.4 - w / 2], [cum, cum], color="#9A9A9A", lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    ax.add_patch(Rectangle((n + 0.4 - w / 2, cum), w, -cum, fc=pal.fill["ours"], ec=pal.line["ours"], lw=0.6, zorder=3))
    ax.text(n + 0.4, cum - 0.25, f"{_num(cum, 2, sign=False)}\n（{_num(100 * cum / e0, 1, sign=False)}%）", ha="center",
            va="top", fontsize=7, color=pal.line["ours"], linespacing=1.15)
    ax.axhline(0, color=pal.ref, lw=0.8, zorder=1)
    ax.set_xticks(list(range(n)) + [n + 0.4], list(nz.index) + ["合计"])
    ax.tick_params(axis="x", length=0, labelsize=7.5)
    ax.set_xlim(-0.6, n + 1.0)
    ax.set_ylim(cum - 2.6, 1.0)
    ax.set_ylabel("相对只用 C 型的累计节能 / kWh")
    _minus_axis(ax.yaxis)
    sec = ax.secondary_yaxis("right", functions=(lambda s: s + e0, lambda e: e - e0))
    sec.set_ylabel("总能耗 / kWh")
    sec.set_yticks([60, 65, 70])
    sec.tick_params(labelsize=8)
    P.light_grid(ax, axis="y")
    ax.text(n - 0.2, 0.45, f"其余 {len(zero)} 区（{'、'.join(zero)}）两方案相同", fontsize=7, color=SUB,
            ha="right", va="center")
    handles = [Patch(fc=pal.fill["B"], ec=pal.line["B"], lw=0.6, label="改用 B 型的服务区节能"),
               Patch(fc=pal.fill["ours"], ec=pal.line["ours"], lw=0.6, label="混合方案合计节能")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=2, center=True, fontsize=7.5)
    stats = {"only_C_kwh": round(e0, 4), "mixed_kwh": round(float(lex.energy_kwh.sum()), 4),
             "saving_kwh": round(-cum, 4), "saving_pct": round(-100 * cum / e0, 2),
             "by_area": {a: round(float(v), 4) for a, v in nz.items()}, "unchanged": zero,
             "switched_to_B": {a: rec for a, rec in lex.loc[nz.index, "mix"].items()}}
    P.save(fig, "q1", "Q1-30_逐区节能瀑布图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-31 拆分代价曲线
# ---------------------------------------------------------------------------
def q1_31():
    """同机型把载荷 q 的一个架次拆成两个的额外能耗：每条细线一个服务区（止于该区最大安全载荷），全部在 0 以上。"""
    fig, ax, pal = P.figure("q1", (107, 72))
    sp = T.split_cost()
    for t in D.TYPES:
        s = sp[sp.type_id == t]
        for _, g in s.groupby("area_id"):
            g = g.sort_values("q")
            ax.plot(g.q, g.split_kwh, color=pal.line[t], lw=0.75, alpha=0.75, zorder=2 + 0.1 * D.TYPES.index(t),
                    solid_capstyle="round")
            ax.plot(g.q.iloc[-1], g.split_kwh.iloc[-1], ls="", marker=pal.extra["markers"][t], ms=3.6,
                    mfc=pal.fill[t], mec=pal.line[t], mew=0.6, zorder=3)
    ax.axhline(0, color=pal.ref, lw=0.8, zorder=0.5)
    ax.set_xlim(0, 84)
    ax.set_ylim(-0.2, 5.6)
    ax.set_xlabel("原架次载荷 q / kg")
    ax.set_ylabel("拆成两架次的额外能耗 / kWh")
    mn = sp.loc[sp.split_kwh.idxmin()]
    ax.annotate(f"最小 {mn.split_kwh:.2f} kWh（{mn.type_id} 型，{mn.area_id}）", xy=(mn.q, mn.split_kwh),
                xytext=(mn.q + 12, 0.35), fontsize=7.2, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6, shrinkA=2, shrinkB=3, mutation_scale=6))
    handles = [Line2D([], [], color=pal.line[t], lw=0.9, marker=pal.extra["markers"][t], ms=4, mfc=pal.fill[t],
                      mec=pal.line[t], label=f"{t} 型") for t in D.TYPES]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True, fontsize=7.5,
                 columnspacing=1.6)
    ax.text(83, 5.5, "每条线一个服务区；末端标记 = 该区最大安全载荷", fontsize=6.8, color=SUB, ha="right", va="top")
    stats = {t: {"min_kwh": round(float(sp[sp.type_id == t].split_kwh.min()), 4),
                 "max_kwh": round(float(sp[sp.type_id == t].split_kwh.max()), 4),
                 "extra_time_s": [round(float(sp[sp.type_id == t].t_extra_s.min()), 1),
                                  round(float(sp[sp.type_id == t].t_extra_s.max()), 1)]} for t in D.TYPES}
    stats["overall_min_kwh"] = round(float(sp.split_kwh.min()), 4)
    stats["overall_max_kwh"] = round(float(sp.split_kwh.max()), 4)
    stats["argmin"] = {"type": mn.type_id, "area": mn.area_id, "q": round(float(mn.q), 2)}
    stats["best_split_is_even"] = bool((sp.q1_best - sp.q / 2).abs().max() < 1e-9)
    P.save(fig, "q1", "Q1-31_同型拆分代价曲线", stats=stats)


# ---------------------------------------------------------------------------
# Q1-32 能耗—时间"汇率"
# ---------------------------------------------------------------------------
def q1_32():
    """两阶段充电下单架次能耗与充电时间的关系（线），叠推荐方案 18 个架次（标记）；斜率即每 kWh 折合的电池占用。"""
    from uavr.physics.charging import charge_time_s

    fig, ax, pal = P.figure("q1", (107, 74))
    tp = D.types()
    rate = io.q1_table("q1_energy_time_rate.csv").set_index("type_id")
    rho = io.q1_summary()["rho"]
    for t in D.TYPES:
        Ecap, Tf = float(tp.loc[t, "energy_kwh"]), float(rate.loc[t, "t_full_s"])
        E = np.linspace(0, (1 - rho) * Ecap, 200)
        tc = np.array([charge_time_s(1 - e / Ecap, Tf) for e in E]) / 60
        ax.plot(E, tc, color=pal.line[t], lw=1.3, zorder=3)
        ax.plot(E[-1], tc[-1], ls="", marker="|", ms=7, mec=pal.line[t], mew=1.2, zorder=3)
        # 快充段直线外推到 E = 0：截距即"每次充电的固定时间"
        ax.plot([0, 0.1 * Ecap], [rate.loc[t, "fixed_charge_s"] / 60,
                                  (rate.loc[t, "fixed_charge_s"] + rate.loc[t, "sec_per_kwh"] * 0.1 * Ecap) / 60],
                color=pal.line[t], lw=0.8, ls=(0, (1.2, 1.4)), zorder=2)
    sol = io.q1_table("q1_plan_mixed_lex.csv")
    for t in D.TYPES:
        s = sol[sol.type_id == t]
        if len(s):
            ax.plot(s.energy_kwh, s.charge_s / 60, ls="", marker=pal.extra["markers"][t], ms=5, mfc=pal.fill[t],
                    mec=pal.line[t], mew=0.8, zorder=5)
    ax.set_xlim(0, 6.8)
    ax.set_ylim(0, 46)
    ax.set_xlabel("单架次能耗 / kWh")
    ax.set_ylabel("充满所需时间 / min")
    P.light_grid(ax, axis="y")
    used = set(sol.type_id)
    handles = [Line2D([], [], color=pal.line[t], lw=1.3, marker=pal.extra["markers"][t] if t in used else "",
                      ms=4.5, mfc=pal.fill[t], mec=pal.line[t],
                      label=f"{t} 型：{rate.loc[t, 'sec_per_kwh']:.0f} s/kWh，固定 {rate.loc[t, 'fixed_charge_s']:.0f} s")
               for t in D.TYPES]
    handles += [Line2D([], [], color="#6B6B6B", lw=0.8, ls=(0, (1.2, 1.4)), label="快充段外推（截距 = 固定时间）"),
                Line2D([], [], ls="", marker="|", ms=7, mec="#6B6B6B", mew=1.2, label="ρ = 20% 时的单架次能耗上限")]
    ax.legend(handles=handles, loc="lower right", fontsize=7.2, borderaxespad=0.3, handlelength=2.2,
              title="标记：推荐方案的 18 个架次", title_fontsize=7.2)
    stats = {t: {"sec_per_kwh": round(float(rate.loc[t, "sec_per_kwh"]), 2),
                 "fixed_charge_s": round(float(rate.loc[t, "fixed_charge_s"]), 1),
                 "E_max_kwh": round((1 - rho) * float(tp.loc[t, "energy_kwh"]), 3),
                 "slow_only_below_kwh": round(0.1 * float(tp.loc[t, "energy_kwh"]), 3)} for t in D.TYPES}
    stats["plan_charge_min_range"] = [round(float(sol.charge_s.min() / 60), 2), round(float(sol.charge_s.max() / 60), 2)]
    P.save(fig, "q1", "Q1-32_能耗时间汇率图", stats=stats)


FIGS = [("Q1-24", q1_24), ("Q1-25", q1_25), ("Q1-26", q1_26), ("Q1-27", q1_27), ("Q1-28", q1_28),
        ("Q1-29", q1_29), ("Q1-30", q1_30), ("Q1-31", q1_31), ("Q1-32", q1_32)]
