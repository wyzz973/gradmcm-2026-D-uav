"""问题一 C 组：1.2 组批方案（Q1-15 ~ Q1-23）。"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from common import plot as P
from q1 import data as D
from q1.draw import kind_type_legend


def _row_positions(rows) -> np.ndarray:
    """行位置：同一服务区的架次紧挨，不同服务区之间留空。"""
    y, cur, prev = [], 0.0, None
    for r in rows.itertuples():
        if prev is not None:
            cur -= 1.0 if r.area == prev else 1.45
        y.append(cur)
        prev = r.area
    return np.array(y)


def q1_17():
    """装箱条带图：18 架次逐行，色相表示机型、明度表示物资；行末刻线为最大载货质量与（能量受限时的）最大安全载荷；
    右侧边栏为各架次返航 SOC（棒棒糖，自 ρ = 20% 起画）。"""
    rows = D.plan_rows("mixed_lex")
    n = len(rows)
    fig, (ax, bx), pal = P.subplots("q1", (160, 124), 1, 2, sharey=True, gridspec_kw={"width_ratios": [4.3, 1.0]})
    shades = pal.extra["kind_shades"]
    y = _row_positions(rows)
    h = 0.66
    for yi, r in zip(y, rows.itertuples(), strict=True):
        left = 0.0
        for k in D.KINDS:
            w = getattr(r, f"w_{k}")
            if w > 0:
                ax.barh(yi, w, h, left=left, color=shades[r.type][k], ec="white", lw=0.6, zorder=3)
                left += w
        tick = dict(color=pal.line[r.type], lw=1.1, zorder=4, solid_capstyle="butt")
        ax.plot([r.Q, r.Q], [yi - h / 2 - 0.1, yi + h / 2 + 0.1], **tick)
        if r.q_star < r.Q - 1e-6:
            ax.plot([r.q_star, r.q_star], [yi - h / 2 - 0.1, yi + h / 2 + 0.1], ls=(0, (1.6, 1.2)), **tick)
        # 返航 SOC 边栏：自安全余量 ρ = 20% 起的棒棒糖，长度即剩余的余量
        bx.plot([20, 100 * r.soc_end], [yi, yi], color=pal.line[r.type], lw=0.9, zorder=3)
        bx.plot(100 * r.soc_end, yi, ls="", marker=pal.extra["markers"][r.type], ms=4.4, mfc=pal.fill[r.type],
                mec=pal.line[r.type], mew=0.8, zorder=4)
    ax.set_yticks(y, [s.replace("Q1-", "") for s in rows.sortie])
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 82)
    ax.set_ylim(y.min() - 0.8, y.max() + 0.8)
    ax.spines["bottom"].set_bounds(0, 80)
    ax.set_xticks(np.arange(0, 81, 10))
    ax.set_xlabel("架次装载质量 / kg")
    P.light_grid(ax, axis="x")
    # 边栏
    bx.axvspan(0, 20, fc=pal.fill["band"], ec="none", zorder=0)
    bx.axvline(20, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    bx.set_xlim(0, 80)
    bx.set_xticks([0, 20, 40, 60, 80])
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0, labelleft=False)
    bx.spines["bottom"].set_bounds(0, 80)
    bx.set_xlabel("返航 SOC / %")
    P.light_grid(bx, axis="x")
    bx.text(10, y.mean(), "低于返航安全余量 ρ = 20%", rotation=90, ha="center", va="center", fontsize=7,
            color="#9A7F80")
    # 图例：左上为机型 × 物资矩阵；右上为刻线与边栏标记
    types = [t for t in D.TYPES if t in set(rows.type)]
    kind_type_legend(ax, pal, types=types, bbox=(0.0, 1.02, 0.47, 0.035 * (len(types) + 1)))
    handles = [Line2D([], [], color="#4A4A4A", lw=1.1, label="最大载货质量"),
               Line2D([], [], color="#4A4A4A", lw=1.1, ls=(0, (1.6, 1.2)), label="最大安全载荷（受能量限制）")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.02), fontsize=7.5, borderaxespad=0,
              handlelength=1.6, labelspacing=0.35)
    stats = {"sorties": n, "total_kg": float(rows.weight.sum()), "mix": rows.type.value_counts().to_dict(),
             "energy_limited_sorties": rows[rows.q_star < rows.Q - 1e-6].sortie.tolist(),
             "weight_range": [float(rows.weight.min()), float(rows.weight.max())],
             "soc_range_pct": [round(100 * rows.soc_end.min(), 1), round(100 * rows.soc_end.max(), 1)],
             "min_soc_sortie": rows.loc[rows.soc_end.idxmin(), "sortie"],
             "load_rate_pct": {r.sortie: round(100 * r.weight / min(r.Q, r.q_star), 1) for r in rows.itertuples()}}
    P.save(fig, "q1", "Q1-17_装箱条带图", stats=stats)


FIGS = [("Q1-17", q1_17)]
