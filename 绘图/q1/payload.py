"""问题一 B 组：1.1 最大安全载荷（Q1-08 ~ Q1-14）。"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from common import geo, io
from common import plot as P
from q1 import data as D


def q1_09():
    """距离 × 爬升可行包线：底色为 C 型载荷缺口（平滑等值线场），叠三机型满载边界与 15 个服务区。"""
    fig, ax, pal = P.figure("q1", (160, 86))
    dd, hh = np.meshgrid(np.linspace(0.02, 11.6, 420), np.linspace(0, 700, 300))
    q, margin = D.payload_field_dh("C", dd, hh)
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
        ax.contour(dd, hh, D.full_load_margin(t, dd, hh), levels=[0], colors=[pal.line[t]], linewidths=1.3,
                   linestyles=[styles[t]], zorder=4)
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
    at0 = {t: float(dd[0][np.argmax(D.full_load_margin(t, dd[0], hh[0]) > 0)]) for t in D.TYPES}
    reach0 = float(dd[0][np.argmax(margin[0] > 0)])
    stats = {"limited_C": sorted(lim_c), "assumption": "参考地形：服务区与 O01 同高程，回程爬升 = 去程爬升 − 30 m",
             "full_load_max_km_at_climb0": at0, "C_empty_reach_km_at_climb0": reach0,
             "areas": {a: {"d_km": round(arcs.loc[a, "d_m"] / 1000, 3), "climb_m": round(arcs.loc[a, "climb_m"], 1)}
                       for a in arcs.index}}
    P.save(fig, "q1", "Q1-09_距离爬升可行包线", stats=stats)


FIGS = [("Q1-09", q1_09)]
