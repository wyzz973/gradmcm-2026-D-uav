"""问题一 E 组：1.4 返航余量的影响（Q1-33 ~ Q1-42）。"""
from __future__ import annotations

import numpy as np

from common import plot as P
from q1 import data as D

_STYLE = {"only_A": ("A", "^"), "only_B": ("B", "s"), "only_C": ("C", "o"), "mixed": ("ours", "D")}


def q1_33():
    """ρ 阶梯图：四种机队所需架次随返航安全余量的分段常数变化（串珠标记），标当前值、首个断点与可行上限。"""
    fig, ax, pal = P.figure("q1", (160, 84))
    st = D.rho_steps()
    lim = 100 * st[(st.fleet == "mixed") & ~st.feasible].rho_lo.min()
    first_break = 100 * st[(st.fleet == "mixed") & st.feasible].rho_hi.iloc[0]
    ax.axvspan(lim, 40, fc=pal.fill["band"], ec="none", zorder=0)
    ax.axvspan(lim, 40, fc="none", hatch="////", ec=pal.line["infeasible"], lw=0, zorder=0.5, alpha=0.55)
    label_y = {}
    # 混合机队与只用 C 型的架次曲线完全重合：混合画成宽的浅金色带，C 型画成压在上面的细虚线，
    # 两者的串珠标记错开半个间距（◆ 在奇数、● 在偶数百分点），读者能同时认出两条线
    phase = {"only_A": 1.0, "only_B": 1.0, "mixed": 1.0, "only_C": 2.0}
    for fleet in ["only_A", "only_B", "mixed", "only_C"]:
        key, mk = _STYLE[fleet]
        sub = st[(st.fleet == fleet) & st.feasible]
        xs, ys = [], []
        for r in sub.itertuples():
            xs += [100 * r.rho_lo, 100 * r.rho_hi]
            ys += [r.sorties, r.sorties]
        if fleet == "mixed":
            ax.plot(xs, ys, color=pal.fill[key], lw=2.8, zorder=3, solid_joinstyle="miter", solid_capstyle="butt")
        elif fleet == "only_C":
            ax.plot(xs, ys, color=pal.line[key], lw=0.9, ls=(0, (3.5, 2.2)), zorder=3.2)
        else:
            ax.plot(xs, ys, color=pal.line[key], lw=1.1, zorder=3, solid_joinstyle="miter")
        beads = np.arange(phase[fleet], min(lim, xs[-1]) - 0.2, 2.0)
        yb = [D.step_value(fleet, b / 100) for b in beads]
        ax.plot(beads, yb, ls="", marker=mk, ms=4.8 if fleet == "mixed" else 4.4, mfc=pal.fill[key],
                mec=pal.line[key], mew=0.8, zorder=5)
        label_y[fleet] = ys[0]
    for fleet in ["only_A", "only_B", "mixed"]:           # 当前 ρ 下的架次数（C 型与混合相同，不重复标）
        v = D.step_value(fleet, 0.2)
        ax.text(20.35, v + 0.7, f"{v:.0f}", color=pal.line[_STYLE[fleet][0]], fontsize=7, ha="left", va="bottom",
                zorder=6)
    a_end = 100 * st[(st.fleet == "only_A") & ~st.feasible].rho_lo.min()
    ax.plot(a_end, D.step_value("only_A", a_end / 100 - 1e-6), ls="", marker="x", ms=5, mec=pal.line["A"], mew=1.0,
            zorder=5)
    ax.text(a_end, D.step_value("only_A", a_end / 100 - 1e-6) + 1.3, f"ρ > {a_end:.2f}% 时\n只用 A 型不可行",
            fontsize=7, color=pal.line["A"], va="bottom", ha="center", linespacing=1.15)
    ax.text(0.6, label_y["only_A"] + 1.6, "只用 A 型", color=pal.line["A"], fontsize=8, va="bottom")
    ax.text(0.6, label_y["only_B"] + 1.6, "只用 B 型", color=pal.line["B"], fontsize=8, va="bottom")
    ax.text(0.6, label_y["mixed"] + 1.6, "混合机队（推荐）", color=pal.line["ours"], fontsize=8, va="bottom")
    ax.text(0.6, label_y["only_C"] - 1.6, "只用 C 型（与混合机队架次相同）", color=pal.line["C"], fontsize=8, va="top")
    ax.axvline(20, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=2)
    ax.text(20.35, 60.2, "当前 ρ = 20%", fontsize=7.5, color="#555555", va="top")
    ax.annotate(f"首个断点 {first_break:.2f}%", xy=(first_break, 18.4), xytext=(first_break + 1.2, 26.5),
                fontsize=7.5, color="#555555", ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6, shrinkA=2, shrinkB=2, mutation_scale=6,
                                connectionstyle="arc3,rad=0.15"))
    ax.text((lim + 40) / 2, 44, f"整题不可行\nρ > {lim:.2f}%", ha="center", va="center", fontsize=7.5, color="#555555",
            bbox=dict(fc="white", ec="none", pad=1.2), linespacing=1.15, zorder=6)
    ax.set_xlim(0, 40)
    ax.set_ylim(10, 61)
    ax.set_xticks(np.arange(0, 41, 5))
    ax.set_xlabel("返航安全余量 ρ / %")
    ax.set_ylabel("所需架次数")
    P.light_grid(ax, axis="y")
    stats = {"first_break_pct": round(first_break, 2), "infeasible_from_pct": round(lim, 2),
             "only_A_infeasible_from_pct": round(a_end, 2),
             "at_20pct": {f: D.step_value(f, 0.2) for f in _STYLE},
             "segments": st.groupby("fleet").size().to_dict(),
             "mixed_sorties_at": {f"{r}%": D.step_value("mixed", r / 100) for r in (10, 20, 25, 30, 34, 35)}}
    P.save(fig, "q1", "Q1-33_返航余量阶梯图", stats=stats)


FIGS = [("Q1-33", q1_33)]
