"""问题一 C 组：1.2 组批方案（Q1-15 ~ Q1-23）。"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import plot as P
from q1 import data as D

X_W, X_T, X_S = 87.0, 90.6, 96.4          # 右侧表格列：装载（右对齐）、机型（居中）、返航 SOC（右对齐）


def q1_17():
    """装箱条带图：18 架次逐行，按物资分段的装载质量；行末刻线为最大载货质量与（能量受限时的）最大安全载荷。"""
    rows = D.plan_rows("mixed_lex")
    n = len(rows)
    fig, ax, pal = P.figure("q1", (160, 122))
    # 行位置：同一服务区的架次紧挨，不同服务区之间留空
    y, cur, prev = [], 0.0, None
    for r in rows.itertuples():
        if prev is not None:
            cur -= 1.0 if r.area == prev else 1.45
        y.append(cur)
        prev = r.area
    y = np.array(y)
    h = 0.66
    for yi, r in zip(y, rows.itertuples(), strict=True):
        left = 0.0
        for k in D.KINDS:
            w = getattr(r, f"w_{k}")
            if w > 0:
                ax.barh(yi, w, h, left=left, color=pal.fill[k], ec="white", lw=0.6, zorder=3)
                left += w
        ax.plot([r.Q, r.Q], [yi - h / 2 - 0.08, yi + h / 2 + 0.08], color="#3A3A3A", lw=1.0, zorder=4)
        if r.q_star < r.Q - 1e-6:
            ax.plot([r.q_star, r.q_star], [yi - h / 2 - 0.08, yi + h / 2 + 0.08], color="#3A3A3A", lw=1.0,
                    ls=(0, (2, 1.4)), zorder=4)
        ax.text(X_W, yi, f"{r.weight:.0f}", va="center", ha="right", fontsize=7.2, color="#3A3A3A")
        ax.text(X_T, yi, r.type, va="center", ha="center", fontsize=7.2, color="#3A3A3A")
        ax.text(X_S, yi, f"{100 * r.soc_end:.0f}%", va="center", ha="right", fontsize=7.2, color="#3A3A3A")
    top = y[0] + 0.62
    for x, txt, ha in [(X_W, "装载\n/ kg", "right"), (X_T, "机型", "center"), (X_S, "返航\nSOC", "right")]:
        ax.text(x, top, txt, ha=ha, va="bottom", fontsize=7, color="#555555", linespacing=1.05)
    ax.set_yticks(y, [s.replace("Q1-", "") for s in rows.sortie])
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, X_S + 0.4)
    ax.set_ylim(y.min() - 0.8, y.max() + 1.75)
    ax.spines["bottom"].set_bounds(0, 80)
    ax.set_xticks(np.arange(0, 81, 10))
    ax.set_xlabel("架次装载质量 / kg")
    P.light_grid(ax, axis="x")
    handles = [Patch(fc=pal.fill[k], ec="white", label=D.KIND_CN[k]) for k in D.KINDS]
    handles += [Line2D([], [], color="#3A3A3A", lw=1.0, label="最大载货质量"),
                Line2D([], [], color="#3A3A3A", lw=1.0, ls=(0, (2, 1.4)), label="最大安全载荷（受能量限制）")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=6, center=True, fontsize=7.5,
                 handlelength=1.6, columnspacing=1.1)
    stats = {"sorties": n, "total_kg": float(rows.weight.sum()), "mix": rows.type.value_counts().to_dict(),
             "energy_limited_sorties": rows[rows.q_star < rows.Q - 1e-6].sortie.tolist(),
             "weight_range": [float(rows.weight.min()), float(rows.weight.max())],
             "soc_range_pct": [round(100 * rows.soc_end.min(), 1), round(100 * rows.soc_end.max(), 1)]}
    P.save(fig, "q1", "Q1-17_装箱条带图", stats=stats)


FIGS = [("Q1-17", q1_17)]
