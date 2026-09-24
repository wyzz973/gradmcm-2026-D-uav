"""问题一 F 组：方法验证（Q1-43 ~ Q1-48）。

方法配色全组固定（见 METHODS）：模式 ILP（思路 1，本文主方法）金黄 ◆；标签 DP（思路 2）玫瑰 ▼；
紧凑 MILP（思路 3）长春花蓝 ⬟；启发式三个阶段（思路 4）为由浅到深的暖灰（FFD ✕、+换型 ✚、+局部搜索 ⬢）。
本组图里不出现机型，因此不用机型的 ▲■● 标记。
"""
from __future__ import annotations

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.font_manager import FontProperties
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter

from common import io
from common import plot as P
from q1 import data as D
from q1.calc_validation import EXACT, HEUR, instances, lp_bounds

# 方法：名称、填充色、描边色、标记（填充 / 描边为 None 时取调色板角色）
_HEUR_FILL = {"heur_ffd": "#DDD8D0", "heur_swap": "#BDB6AA", "heur_ls": "#978F82"}
_HEUR_LINE = {"heur_ffd": "#A59E92", "heur_swap": "#7E776B", "heur_ls": "#57514A"}
METHODS = {
    "ilp_pattern": ("模式 ILP（思路 1）", "ours", "D"),
    "label_dp": ("标签 DP（思路 2）", "alt", "v"),
    "compact_milp": ("紧凑 MILP（思路 3）", "peri", "p"),
    "heur_ffd": ("启发式：FFD", None, "X"),
    "heur_swap": ("启发式：FFD + 换型", None, "P"),
    "heur_ls": ("启发式：FFD + 换型 + 局部搜索", None, "h"),
}
SHORT = {"ilp_pattern": "模式 ILP", "label_dp": "标签 DP", "compact_milp": "紧凑 MILP", "heur_ffd": "FFD",
         "heur_swap": "+ 换型", "heur_ls": "+ 局部搜索"}
ZERO_CELL, DOT = "#F3F1EE", "#857E73"
# ⌈ ⌉ 不在 Times New Roman 与宋体里：这类文字把 STIX 加为第三回退字体（不用 $...$，中文与 mathtext 不能混排）
FAM_CEIL = ["Times New Roman", "SimSun", "STIXGeneral"]


def mstyle(m: str, pal) -> tuple[str, str, str]:
    """(填充色, 描边色, 标记)。"""
    _, role, mk = METHODS[m]
    if role is None:
        return _HEUR_FILL[m], _HEUR_LINE[m], mk
    return pal.fill[role], pal.line[role], mk


def _warm(pal):
    return LinearSegmentedColormap.from_list("warm", pal.extra["seq_warm"])


# ---------------------------------------------------------------------------
# Q1-43 一致性指纹矩阵
# ---------------------------------------------------------------------------
def q1_43():
    """行 = 方法 × 指标（上块：主配置下五种方法的三目标偏差；下块：其他 5 种配置下两种精确方法是否与模式 ILP 一致），
    列 = 15 个服务区；格色 = 相对模式 ILP 的偏差（%），灰格加点 = 三目标值完全相同。"""
    area = io.q1_table("q1_xval_area.csv")
    orders = io.q1_table("q1_xval_orders.csv")
    areas = sorted(area.area_id.unique())
    ref = area[area.method == "ilp_pattern"].set_index("area_id")
    main_methods = ["label_dp", "compact_milp", "heur_ffd", "heur_swap", "heur_ls"]
    metrics = [("sorties", "架次"), ("energy_kwh", "能耗"), ("time_s", "时间")]
    configs = [("mixed_energy", "能耗优先"), ("mixed_time", "时间优先"), ("only_A", "只用 A 型"),
               ("only_B", "只用 B 型"), ("only_C", "只用 C 型")]

    fig, ax, pal = P.figure("q1", (160, 128))
    cmap, vmax = _warm(pal), 80.0
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)
    rows, y = [], 0.0                          # 自上而下：(y, 组名, 行名, 各区数值或布尔)
    g_gap, b_gap = 0.45, 2.6
    groups = []
    for m in main_methods:
        sub = area[area.method == m].set_index("area_id")
        y0 = y
        for col, name in metrics:
            dev = [100 * (sub.loc[a, col] - ref.loc[a, col]) / ref.loc[a, col] for a in areas]
            rows.append((y, name, dev, None))
            y -= 1
        groups.append((y0, y + 1, SHORT[m] if m.startswith("heur") and m != "heur_ffd" else METHODS[m][0].split("（")[0],
                       mstyle(m, pal)[1]))
        y -= g_gap
    y -= b_gap - g_gap
    y_b2 = y                                  # 下块第一行
    for cid, cname in configs:
        sub = orders[orders.config == cid].set_index("area_id")
        y0 = y
        for key, name in (("dp_match", "标签 DP"), ("compact_match", "紧凑 MILP")):
            rows.append((y, name, None, [bool(sub.loc[a, key]) for a in areas]))
            y -= 1
        groups.append((y0, y + 1, cname, "#B8B1A6"))
        y -= g_gap
    n_dev_nonzero = 0
    for yy, _, dev, ok in rows:
        for j in range(len(areas)):
            if dev is not None:
                v = dev[j]
                same = abs(v) < 1e-9
                fc = ZERO_CELL if same else cmap(norm(min(abs(v), vmax)))
                n_dev_nonzero += (not same)
            else:
                same = ok[j]
                fc = ZERO_CELL if same else pal.fill["infeasible"]
            ax.add_patch(Rectangle((j + 0.05, yy - 0.45), 0.9, 0.9, fc=fc, ec="none", zorder=2))
            if same:
                ax.plot(j + 0.5, yy, ls="", marker="o", ms=2.0, mfc=DOT, mec="none", zorder=3)
    # 行标签（两级）：组名在左，指标 / 方法名贴着格子
    for yy, name, _, _ in rows:
        ax.text(-0.25, yy, name, ha="right", va="center", fontsize=7.5)
    for y0, y1, gname, gcol in groups:          # 组名 + 竖括线（主配置块的括线用方法色，与 F 组其他图一致）
        ax.text(-3.4, (y0 + y1) / 2, gname, ha="right", va="center", fontsize=7.5)
        ax.plot([-3.15, -3.15], [y1 - 0.4, y0 + 0.4], color=gcol, lw=1.6 if gcol != "#B8B1A6" else 0.8,
                solid_capstyle="butt")
    # 块标题
    top = rows[0][0]
    ax.text(-8.9, top + 1.25, "主配置：混合机队，字典序 架次 → 能耗 → 时间", ha="left", va="center", fontsize=8,
            color="#3A3A3A")
    ax.text(-8.9, y_b2 + 1.25, "其他 5 种配置：精确方法与模式 ILP 的一致性", ha="left", va="center", fontsize=8,
            color="#3A3A3A")
    ax.plot([-8.9, len(areas)], [y_b2 + 2.0, y_b2 + 2.0], color="#D9D4CC", lw=0.6)
    # 列标签（服务区）放在上方
    ax.set_xticks(np.arange(len(areas)) + 0.5, areas)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0, labelsize=7, pad=2)
    ax.tick_params(axis="y", left=False, labelleft=False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlim(-8.9, len(areas) + 0.05)
    ax.set_ylim(y + g_gap - 0.6, top + 1.75)
    # 图例：点 = 完全相同；色条 = 偏差
    h = [Line2D([], [], ls="", marker="s", ms=7, mfc=ZERO_CELL, mec="none"),
         Line2D([], [], ls="", marker="o", ms=2.0, mfc=DOT, mec="none")]
    ax.legend([tuple(h)], ["三目标值与模式 ILP 完全相同"], loc="upper left", bbox_to_anchor=(0.0, -0.005),
              fontsize=7.5, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
              borderaxespad=0, handlelength=1.2)
    cax = ax.inset_axes([0.52, -0.035, 0.42, 0.018])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0.5, 5, 20, 40, 80])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=1.5, labelsize=7)
    cb.ax.set_xticklabels(["0.5", "5", "20", "40", "80"])
    cb.set_label("相对模式 ILP 的偏差 / %", fontsize=7.5, labelpad=2)
    # 统计
    summ = io.q1_table("q1_xval_summary.csv").set_index("method")
    stats = {"areas": len(areas), "configs": 1 + len(configs),
             "exact_all_match_main": bool(summ.loc[list(EXACT), "all_areas_match"].all()),
             "exact_all_match_other_configs": bool(orders[["dp_match", "compact_match", "plan_match"]].all().all()),
             "nonzero_cells": n_dev_nonzero,
             "areas_differ": {m: area[(area.method == m) & ~area.matches_ilp].area_id.tolist() for m in HEUR},
             "max_energy_dev_pct": {m: round(float(100 * (area[area.method == m].set_index("area_id").energy_kwh
                                                         / ref.energy_kwh - 1).max()), 2) for m in HEUR},
             "max_time_dev_pct": {m: round(float(100 * (area[area.method == m].set_index("area_id").time_s
                                                       / ref.time_s - 1).max()), 2) for m in HEUR},
             "total_energy_gap_pct": {m: round(float(summ.loc[m, "energy_gap_pct"]), 2) for m in HEUR}}
    P.save(fig, "q1", "Q1-43_一致性指纹矩阵", stats=stats)


# ---------------------------------------------------------------------------
# Q1-44 启发式改进瀑布图
# ---------------------------------------------------------------------------
def q1_44():
    """总能耗从 FFD 经"换型""局部搜索"两步降到最终值（= 精确最优），纵轴自 50 kWh 起（轴上有折断号）。"""
    summ = io.q1_table("q1_xval_summary.csv").set_index("method")
    e = {m: float(summ.loc[m, "energy_kwh"]) for m in HEUR}
    e_opt = float(summ.loc["ilp_pattern", "energy_kwh"])
    fig, ax, pal = P.figure("q1", (78, 70))
    base, w = 50.0, 0.6
    d1, d2 = e["heur_swap"] - e["heur_ffd"], e["heur_ls"] - e["heur_swap"]
    bars = [(0, base, e["heur_ffd"], *mstyle("heur_ffd", pal)[:2]),
            (1, e["heur_swap"], e["heur_ffd"], pal.fill["neg"], pal.line["neg"]),
            (2, e["heur_ls"], e["heur_swap"], pal.fill["neg"], pal.line["neg"]),
            (3, base, e["heur_ls"], *mstyle("heur_ls", pal)[:2])]
    for x, lo, hi, fc, ec in bars:
        ax.add_patch(Rectangle((x - w / 2, lo), w, max(hi - lo, 0.12), fc=fc, ec=ec, lw=0.7, zorder=3))
    for x, yv in ((0, e["heur_ffd"]), (1, e["heur_swap"]), (2, e["heur_ls"])):     # 台阶连线
        ax.plot([x + w / 2, x + 1 - w / 2], [yv, yv], color="#9A9489", lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    ax.axhline(e_opt, color=pal.line["ours"], lw=0.9, ls=(0, (4, 2)), zorder=2.5)
    ax.text(2.0, e_opt - 0.6, f"精确最优 {e_opt:.2f}\n（模式 ILP）", color=pal.line["ours"], fontsize=7, ha="center",
            va="top", linespacing=1.15)
    lab = dict(ha="center", fontsize=7.5, color="#3A3A3A")
    ax.text(0, e["heur_ffd"] + 0.4, f"{e['heur_ffd']:.2f}", va="bottom", **lab)
    ax.text(1, (e["heur_ffd"] + e["heur_swap"]) / 2 + 0.9, f"{d1:+.2f}".replace("-", "−"), va="center", **lab)
    ax.text(1, (e["heur_ffd"] + e["heur_swap"]) / 2 - 0.9, f"占 {100 * d1 / (d1 + d2):.1f}%", va="center", fontsize=7,
            ha="center", color="#555555")
    ax.text(2, e["heur_swap"] + 0.4, f"{d2:+.2f}".replace("-", "−"), va="bottom", **lab)
    ax.text(3, e["heur_ls"] + 0.4, f"{e['heur_ls']:.2f}", va="bottom", **lab)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylim(base, 78)
    ax.set_xticks(range(4), ["FFD", "换型", "局部搜索", "最终"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("18 架次总能耗 / kWh")
    ax.set_yticks([50, 55, 60, 65, 70, 75])
    P.light_grid(ax, axis="y")
    # 纵轴折断号（纵轴不从 0 开始）
    kw = dict(transform=ax.transAxes, color="#3A3A3A", lw=0.6, clip_on=False, zorder=6)
    for dy in (0.0, 0.022):
        ax.plot([-0.022, 0.022], [0.02 + dy, 0.045 + dy], **kw)
    stats = {"energy_kwh": {m: round(v, 4) for m, v in e.items()}, "exact_kwh": round(e_opt, 4),
             "swap_saving_kwh": round(-d1, 4), "ls_saving_kwh": round(-d2, 4),
             "swap_share_pct": round(100 * d1 / (d1 + d2), 1),
             "ffd_gap_pct": round(float(summ.loc["heur_ffd", "energy_gap_pct"]), 2),
             "swap_gap_pct": round(float(summ.loc["heur_swap", "energy_gap_pct"]), 2),
             "time_h": {m: round(float(summ.loc[m, "time_h"]), 4) for m in HEUR},
             "sorties": {m: int(summ.loc[m, "sorties"]) for m in HEUR}}
    P.save(fig, "q1", "Q1-44_启发式改进瀑布图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-45 LP 下界证书哑铃图
# ---------------------------------------------------------------------------
_FLEETS = [("ABC", "混合机队（推荐）", "ours", "D"), ("B", "只用 B 型", "B", "s"), ("A", "只用 A 型", "A", "^")]


def q1_45():
    """三个面板（混合、只用 B、只用 A）：每区一行，空心 = 架次数线性松弛下界 LP，实心 = 整数最优，连线 = 取整缺口。
    各区 ⌈LP⌉ 都等于整数最优，各区独立 ⇒ Σ⌈LP⌉ 是全局下界且被达到，证明方案全局最优。"""
    lp = lp_bounds()
    areas = sorted(lp.area_id.unique())
    n = len(areas)
    widths = [2.7 + 0.62 * (lp[lp.fleet == f].ip_opt.max() - 1) for f, *_ in _FLEETS]
    fig, axes, pal = P.subplots("q1", (160, 96), 1, 3, sharey=True, gridspec_kw={"width_ratios": widths})
    tot = {}
    for ax, (fl, name, role, mk) in zip(axes, _FLEETS, strict=True):
        sub = lp[lp.fleet == fl].set_index("area_id")
        xmax = int(sub.ip_opt.max())
        for k in range(1, xmax + 1):
            ax.axvline(k, color=pal.grid, lw=0.6, zorder=0)
        for i, a in enumerate(areas):
            y = n - 1 - i
            lo, ip = sub.loc[a, "lp_bound"], sub.loc[a, "ip_opt"]
            if ip - lo > 1e-9:
                ax.plot([lo, ip], [y, y], color=pal.fill[role], lw=2.6, solid_capstyle="butt", zorder=2)
            ax.plot(lo, y, ls="", marker=mk, ms=5.2, mfc="white", mec=pal.line[role], mew=0.9, zorder=3)
            ax.plot(ip, y, ls="", marker=mk, ms=5.2, mfc=pal.fill[role], mec=pal.line[role], mew=0.9, zorder=4)
        tot[fl] = {"lp_sum": float(sub.lp_bound.sum()), "ceil_sum": int(sub.lp_ceil.sum()),
                   "ip_sum": int(sub.ip_opt.sum()), "global_ceil": int(np.ceil(sub.lp_bound.sum() - 1e-9)),
                   "all_tight": bool(sub.tight.all()), "n_fractional": int((sub.lp_bound % 1 > 1e-9).sum())}
        t = tot[fl]
        ax.text(0.0, 1.075, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=pal.line[role])
        ax.text(0.0, 1.015, f"ΣLP = {t['lp_sum']:.2f}，Σ⌈LP⌉ = {t['ceil_sum']} = 最优", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7, color="#555555", fontfamily=FAM_CEIL)
        ax.set_xlim(0.45, xmax + 0.55)
        ax.set_xticks(range(1, xmax + 1))
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_bounds(1, xmax)
        ax.set_xlabel("架次数")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(n), areas[::-1])
    axes[0].tick_params(axis="y", labelsize=7.5)
    axes[0].set_ylim(-0.7, n - 0.3)
    hollow = tuple(Line2D([], [], ls="", marker=mk, ms=5, mfc="white", mec=pal.line[r], mew=0.9) for _, _, r, mk in _FLEETS)
    solid = tuple(Line2D([], [], ls="", marker=mk, ms=5, mfc=pal.fill[r], mec=pal.line[r], mew=0.9) for _, _, r, mk in _FLEETS)
    gap = Line2D([], [], color="#D9D4CC", lw=2.6)
    fig.legend([hollow, solid, gap], ["架次数线性松弛下界 LP", "整数最优（各区均等于 ⌈LP⌉）", "取整缺口"],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, borderaxespad=0,
               prop=FontProperties(family=FAM_CEIL, size=7.5),
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, handlelength=3.2, columnspacing=1.6)
    stats = {"fleets": tot, "C_only_equals_mixed": bool(
        (lp[lp.fleet == "C"].set_index("area_id")[["lp_bound", "ip_opt"]]
         .sub(lp[lp.fleet == "ABC"].set_index("area_id")[["lp_bound", "ip_opt"]]).abs().max().max()) < 1e-9)}
    P.save(fig, "q1", "Q1-45_LP下界证书哑铃图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-46 求解耗时点图（扩展实例集）
# ---------------------------------------------------------------------------
def q1_46():
    """耗时—规模散点：横轴为区内货箱数（对数），纵轴为单区求解耗时（对数）；每点一个实例 × 方法，
    实线为各方法在对数—对数坐标下的最小二乘拟合（斜率即经验复杂度阶数）。"""
    d = instances()
    d = d[d.ok]
    fig, ax, pal = P.figure("q1", (160, 92))
    rng = np.random.default_rng(7)
    order = ["heur_ffd", "heur_swap", "heur_ls", "label_dp", "ilp_pattern", "compact_milp"]
    fits = {}
    dodge = dict(zip(order, np.linspace(-0.035, 0.035, len(order)), strict=True))
    for m in order:
        sub = d[d.method == m]
        fc, ec, mk = mstyle(m, pal)
        x = sub.n_boxes.to_numpy(float) * np.exp(dodge[m] + rng.uniform(-0.012, 0.012, len(sub)))
        ax.scatter(x, sub.runtime_s, s=13 if m != "ilp_pattern" else 16, marker=mk, fc=fc, ec=ec, lw=0.5,
                   alpha=0.85, zorder=3 if m != "ilp_pattern" else 4)
        b, a = np.polyfit(np.log(sub.n_boxes), np.log(sub.runtime_s), 1)
        xs = np.geomspace(sub.n_boxes.min(), sub.n_boxes.max(), 50)
        ax.plot(xs, np.exp(a) * xs ** b, color=ec, lw=1.1, zorder=2)
        fits[m] = {"slope": round(float(b), 2), "max_s": float(sub.runtime_s.max()), "median_s": float(sub.runtime_s.median())}
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([3, 5, 10, 20, 45], ["3", "5", "10", "20", "45"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(2.6, 52)
    ax.set_ylim(1e-6, 2e2)
    ax.set_xlabel("服务区货箱数（实例规模）")
    ax.set_ylabel("单区求解耗时 / s")
    P.light_grid(ax, axis="y")
    handles = [Line2D([], [], ls="-", lw=1.1, marker=mstyle(m, pal)[2], ms=5, mfc=mstyle(m, pal)[0],
                      mec=mstyle(m, pal)[1], color=mstyle(m, pal)[1],
                      label=f"{METHODS[m][0]}，斜率 {fits[m]['slope']:.1f}") for m in METHODS]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True, fontsize=7,
                 columnspacing=1.2, handlelength=2.0)
    stats = {"instances": int(d.instance.nunique()), "fits_loglog": fits,
             "exact_max_s": {m: fits[m]["max_s"] for m in EXACT},
             "slowest": d.sort_values("runtime_s").iloc[-1][["instance", "method", "runtime_s"]].to_dict()}
    P.save(fig, "q1", "Q1-46_求解耗时点图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-47 性能剖面图（扩展实例集）
# ---------------------------------------------------------------------------
def _profile(ratio: np.ndarray, taus: np.ndarray) -> np.ndarray:
    return (ratio[None, :] <= taus[:, None] + 1e-12).mean(axis=1)


def q1_47():
    """Dolan–Moré 性能剖面：τ = 方法能耗 / 同实例精确最优能耗，架次多于最优或求解失败记为 τ = ∞；
    纵轴为 τ 以内的实例比例。150 个实例 = 5 类构造（见 calc_validation）。"""
    d = instances()
    fig, ax, pal = P.figure("q1", (160, 86))
    taus = np.linspace(1.0, 1.85, 1701)
    ratios = {}
    for m in METHODS:
        sub = d[d.method == m].set_index("instance").sort_index()
        r = np.where(sub.ok & (sub.extra_sorties == 0), sub.energy_ratio, np.inf)
        r = np.where(sub.same_as_opt, 1.0, r)
        ratios[m] = r
    n = len(next(iter(ratios.values())))
    style = {"ilp_pattern": dict(lw=3.2, alpha=0.9, zorder=3), "label_dp": dict(lw=1.0, ls=(0, (4, 2.4)), zorder=4),
             "compact_milp": dict(lw=1.0, ls=(0, (1.2, 1.4)), zorder=4.5),
             "heur_ffd": dict(lw=1.2, zorder=3), "heur_swap": dict(lw=1.2, zorder=3), "heur_ls": dict(lw=1.2, zorder=3)}
    marks = {"ilp_pattern": 1.10, "label_dp": 1.30, "compact_milp": 1.50, "heur_ffd": 1.20, "heur_swap": 1.40,
             "heur_ls": 1.60}
    for m in METHODS:
        fc, ec, mk = mstyle(m, pal)
        yv = _profile(ratios[m], taus)
        col = fc if m == "ilp_pattern" else ec
        ax.step(taus, yv, where="post", color=col, **style[m])
        for tx in (marks[m], marks[m] + 0.2):
            if tx <= taus[-1]:
                ax.plot(tx, _profile(ratios[m], np.array([tx]))[0], ls="", marker=mk, ms=5, mfc=fc, mec=ec, mew=0.8,
                        zorder=6)
    ax.set_xlim(0.99, 1.85)
    ax.set_ylim(0.38, 1.02)
    ax.set_yticks(np.arange(0.4, 1.01, 0.1), [f"{v:.0%}" for v in np.arange(0.4, 1.01, 0.1)])
    # 放大顶部：精确方法与三个启发式阶段的最终比例相差不到 1.5 个百分点
    ins = ax.inset_axes([0.47, 0.08, 0.5, 0.42])
    for m in METHODS:
        fc, ec, mk = mstyle(m, pal)
        col = fc if m == "ilp_pattern" else ec
        ins.step(taus, _profile(ratios[m], taus), where="post", color=col, **style[m])
        ins.plot(1.8, _profile(ratios[m], np.array([1.8]))[0], ls="", marker=mk, ms=4.5, mfc=fc, mec=ec, mew=0.8,
                 zorder=6)
    ins.set_xlim(0.99, 1.85)
    ins.set_ylim(0.978, 1.004)
    ins.set_yticks([0.98, 0.99, 1.0], ["98%", "99%", "100%"])
    ins.set_xticks([1.0, 1.2, 1.4, 1.6, 1.8])
    ins.tick_params(labelsize=6.5, length=2)
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(False)
    ins.patch.set_facecolor("white")
    ins.text(0.02, 0.97, "顶部放大（纵轴 98%–100%）", transform=ins.transAxes, ha="left", va="top", fontsize=6.5,
             color="#6B6B6B")
    ax.set_xlabel("性能比 τ（方法能耗 / 同实例精确最优能耗）")
    ax.set_ylabel("τ 以内的实例比例")
    P.light_grid(ax, axis="y")
    handles = [Line2D([], [], color=mstyle(m, pal)[0] if m == "ilp_pattern" else mstyle(m, pal)[1],
                      lw=style[m]["lw"] if m == "ilp_pattern" else 1.1, ls=style[m].get("ls", "-"),
                      marker=mstyle(m, pal)[2], ms=5, mfc=mstyle(m, pal)[0], mec=mstyle(m, pal)[1],
                      label=METHODS[m][0]) for m in METHODS]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True, fontsize=7,
                 columnspacing=1.2, handlelength=2.4)
    at1 = {m: round(float(_profile(ratios[m], np.array([1.0]))[0]), 4) for m in METHODS}
    fam = d[d.method == "ilp_pattern"].groupby("family").instance.nunique().to_dict()
    stats = {"instances": n, "families": fam, "share_optimal_at_tau1": at1,
             "share_within_1pct": {m: round(float(_profile(ratios[m], np.array([1.01]))[0]), 4) for m in METHODS},
             "max_finite_ratio": {m: round(float(np.max(ratios[m][np.isfinite(ratios[m])])), 4) for m in METHODS},
             "failures_inf": {m: int(np.isinf(ratios[m]).sum()) for m in METHODS},
             "compact_milp_failures": d[(d.method == "compact_milp") & ~d.ok][["instance", "message"]].to_dict("records")}
    P.save(fig, "q1", "Q1-47_性能剖面图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-48 实例空间足迹图
# ---------------------------------------------------------------------------
_STAGE = ["FFD 即为最优", "换型后达到最优", "局部搜索后达到最优", "三阶段后差距 < 0.1%", "三阶段后差距 ≥ 0.1%"]


def q1_48():
    """实例空间：横轴区内需求质量（对数），纵轴单程距离；45 个实例（ρ = 20%，混合机队，需求 ×1、×2、×3）。
    颜色 = 启发式最早在哪个阶段达到精确最优（由浅到深越来越难）；外圈 = 最终多用了架次。"""
    d = instances()
    d = d[(d.family.isin(["base", "scale"])) & (d.rho == 0.20) & (d.fleet == "ABC")]
    arcs = D.out_arcs()
    h = d[d.method.isin(HEUR)].pivot_table(index=["instance", "area_id", "scale", "demand_kg"], columns="method",
                                           values="same_as_opt").reset_index()
    ex = d[d.method == "heur_ls"].set_index("instance").extra_sorties
    ls_gap = d[d.method == "heur_ls"].set_index("instance").energy_ratio - 1
    h["ls_gap_pct"] = 100 * h.instance.map(ls_gap)
    h["extra"] = h.instance.map(ex) > 0
    h["stage"] = np.select([h.heur_ffd.astype(bool), h.heur_swap.astype(bool), h.heur_ls.astype(bool),
                            (h.ls_gap_pct < 0.1) & ~h.extra], [0, 1, 2, 3], 4)
    h["d_km"] = h.area_id.map(arcs.d_m / 1000)
    fig, ax, pal = P.figure("q1", (160, 92))
    warm = pal.extra["seq_warm"]
    cols = [ZERO_CELL, warm[45], warm[105], warm[175], warm[250]]
    edges = ["#9A9489", pal.line["C"], pal.line["C"], pal.line["C"], "#6E2422"]
    lim = D.out_arcs()
    qs = io.q1_table("q1_qstar.csv")
    lim_areas = qs[(qs.type_id == "C") & ~qs.q_star_is_Q].area_id
    y_lo, y_hi = lim.loc[lim_areas, "d_m"].min() / 1000 - 0.18, lim.loc[lim_areas, "d_m"].max() / 1000 + 0.18
    ax.axhspan(y_lo, y_hi, fc=pal.fill["band"], ec="none", zorder=0)
    ax.text(505, y_hi - 0.05, f"C 型受能量限制的 {len(lim_areas)} 个服务区", fontsize=7, color="#8A6F70", ha="right",
            va="top")
    qb, qc = D.types().loc["B", "max_payload_kg"], D.types().loc["C", "max_payload_kg"]
    for q, lab in ((qb, f"B 型最大载货 {qb:.0f} kg"), (qc, f"C 型最大载货 {qc:.0f} kg")):
        ax.axvline(q, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
        ax.text(q * 1.03, 8.62, lab, fontsize=7, color="#6B6B6B", ha="left", va="top")
    for k, g in h.groupby("stage"):
        ax.scatter(g.demand_kg, g.d_km, s=46, marker="o", fc=cols[k], ec=edges[k], lw=0.8, zorder=3 + 0.1 * k)
    e = h[h.extra]
    ax.scatter(e.demand_kg, e.d_km, s=120, marker="o", fc="none", ec="#3A3A3A", lw=0.8, zorder=5)
    ax.set_xscale("log")
    ax.set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(20, 520)
    ax.set_ylim(2.4, 8.7)
    ax.set_xlabel("服务区需求质量 / kg（原始需求 ×1、×2、×3）")
    ax.set_ylabel("单程水平距离 / km")
    handles = [Line2D([], [], ls="", marker="o", ms=6, mfc=c, mec=ec, mew=0.8, label=lab)
               for c, ec, lab in zip(cols, edges, _STAGE, strict=True)]
    handles.append(Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec="#3A3A3A", mew=0.8,
                          label="最终仍多用 1 个架次"))
    P.legend_top(ax, handles=handles, labels=[x.get_label() for x in handles], ncol=3, center=True, fontsize=7.5,
                 columnspacing=1.4)
    ax.set_zorder(1)
    stats = {"instances": len(h), "stage_counts": {_STAGE[k]: int((h.stage == k).sum()) for k in range(5)},
             "ls_gap_pct_nonopt": h[h.stage >= 3].set_index("instance").ls_gap_pct.round(3).to_dict(),
             "stage_by_scale": h.groupby(["scale", "stage"]).size().unstack(fill_value=0).to_dict(),
             "extra_sortie_instances": h[h.extra].instance.tolist(),
             "base_ffd_fail_areas": h[(h.scale == 1) & (h.stage > 0)].area_id.tolist()}
    P.save(fig, "q1", "Q1-48_实例空间足迹图", stats=stats)


FIGS = [("Q1-43", q1_43), ("Q1-44", q1_44), ("Q1-45", q1_45), ("Q1-46", q1_46), ("Q1-47", q1_47),
        ("Q1-48", q1_48)]
