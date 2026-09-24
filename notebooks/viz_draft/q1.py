"""问题一图表。数据全部从 results/q1/ 与场景读取，不写死数值。

每个 fig_* 函数返回输出 PNG 路径；依赖文件缺失时返回 None 并打印提示（文件生成后重跑即可）。
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..config import get_paths
from ..domain.solution import Solution
from ..physics.arcs import arc_profile, get_arc_paths, get_arcs
from . import basemap as BM
from . import style as S

Q = "q1"
HALO = [pe.withStroke(linewidth=2.0, foreground="#ffffff", alpha=0.9)]


# ---------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------
def _res_dir() -> Path:
    return get_paths().results / "q1"


def _read(name: str) -> pd.DataFrame | None:
    p = _res_dir() / name
    if not p.exists():
        print(f"  [跳过] 缺少 {name}")
        return None
    return pd.read_csv(p, encoding="utf-8-sig")


def _sol(pid: str) -> Solution | None:
    p = _res_dir() / f"q1_solution_{pid}.json"
    if not p.exists():
        print(f"  [跳过] 缺少 q1_solution_{pid}.json")
        return None
    return Solution.from_json(p)


def _areas(scn) -> list[str]:
    return list(scn.area_ids)


def _sorties_per_area(sol: Solution) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in sol.sorties:
        a = s.stops[0].area_id
        out[a] = out.get(a, 0) + 1
    return out


# ---------------------------------------------------------------------------
# ① 研究区域与调度节点
# ---------------------------------------------------------------------------
def fig_study_area(scn) -> Path:
    ext = BM.default_extent(1.5)
    fig, ax = plt.subplots(figsize=(S.FULL_W, S.FULL_W * 0.86))
    _, norm, cmap = BM.basemap(ax, scn, ext, label_settlements=True)
    BM.draw_nodes(ax, scn, size_by="weight")
    BM.add_scalebar(ax, ext, 4.0)
    BM.add_north_arrow(ax, loc=(0.045, 0.86))
    cax = ax.inset_axes([1.015, 0.08, 0.022, 0.42])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("地表高程 DSM (m)", fontsize=7, color=S.INK_2)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_visible(False)
    w = BM.area_weights(scn)
    wmin, wmax = min(w.values()), max(w.values())
    handles = [
        Line2D([], [], marker="*", ls="", ms=10, mfc=S.INK, mec="#ffffff", label="调度中心 O01（同址网关 G01）"),
        Line2D([], [], marker="o", ls="", ms=math.sqrt(14 + 0.55 * wmin), mfc="#2d3338", mec="#ffffff",
               label=f"服务区（面积∝需求质量，{wmin:g}–{wmax:g} kg）"),
        Line2D([], [], marker="o", ls="", ms=3.2, mfc="#ffffff", mec=S.INK_2, mew=0.6, label="乡内村镇"),
        Line2D([], [], color=S.BOUNDARY, lw=1.1, label="镇龙乡边界"),
        Patch(facecolor=S.WATER_FILL, edgecolor=S.WATER_LINE, lw=0.4, label="水体"),
        Line2D([], [], color=S.WATER_LINE, lw=0.9, label="河流、溪流"),
        Line2D([], [], color=BM.ROAD_TIERS[1][2], lw=1.1, label=BM.ROAD_TIER_NAMES[1]),
        Line2D([], [], color=BM.ROAD_TIERS[3][2], lw=0.6, label="一般与其他道路"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=6.8, frameon=False,
              borderaxespad=0.0, labelspacing=0.7)
    return S.save(fig, Q, "fig_q1_01_study_area")


# ---------------------------------------------------------------------------
# ② 直线航段：颜色 = 巡航海拔，线宽 = 推荐方案架次数
# ---------------------------------------------------------------------------
def fig_routes(scn) -> Path | None:
    arcs_df = _read("q1_arcs.csv")
    sol = _sol("mixed_lex")
    if arcs_df is None or sol is None:
        return None
    n_sorties = _sorties_per_area(sol)
    ext = BM.nodes_extent(scn, pad_km=1.6)
    fig, ax = plt.subplots(figsize=(S.FULL_W, S.FULL_W * 0.78))
    BM.basemap(ax, scn, ext, road_tiers=(1, 2, 3), settlements=False, dem_alpha=0.95, tick_step=0.02)
    out = arcs_df[arcs_df.i == scn.depot_id].set_index("j")
    norm = Normalize(vmin=math.floor(out.cruise_alt_m.min() / 50) * 50, vmax=math.ceil(out.cruise_alt_m.max() / 50) * 50)
    cmap = S.listed_ramp(S.ORANGE_RAMP[1:])
    d = scn.depot
    for a in _areas(scn):
        n = scn.nodes[a]
        k = n_sorties.get(a, 0)
        ax.plot([d.lon, n.lon], [d.lat, n.lat], color="#ffffff", lw=1.6 * k + 1.6, zorder=3.9, solid_capstyle="round")
        ax.plot([d.lon, n.lon], [d.lat, n.lat], color=cmap(norm(out.loc[a, "cruise_alt_m"])), lw=1.6 * k,
                zorder=4, solid_capstyle="round")
        ax.scatter(out.loc[a, "ctrl_lon"], out.loc[a, "ctrl_lat"], marker="^", s=16, facecolor="#ffffff",
                   edgecolor=S.INK, linewidths=0.7, zorder=4.5)
    BM.draw_nodes(ax, scn, size_by="weight")
    BM.add_scalebar(ax, ext, 2.0)
    BM.add_north_arrow(ax)
    cax = ax.inset_axes([1.015, 0.08, 0.022, 0.42])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("航段巡航海拔 (m)", fontsize=7, color=S.INK_2)
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.outline.set_visible(False)
    ks = sorted({v for v in n_sorties.values() if v > 0})
    handles = [Line2D([], [], color=S.ORANGE_RAMP[4], lw=1.6 * k, label=f"推荐方案 {k} 架次") for k in ks]
    handles += [Line2D([], [], marker="^", ls="", ms=5, mfc="#ffffff", mec=S.INK, mew=0.7,
                       label="控制巡航海拔的最高像元"),
                Line2D([], [], marker="*", ls="", ms=10, mfc=S.INK, mec="#ffffff", label="调度中心 O01"),
                Line2D([], [], marker="o", ls="", ms=5, mfc="#2d3338", mec="#ffffff", label="服务区"),
                Line2D([], [], color=S.BOUNDARY, lw=1.1, label="镇龙乡边界")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=6.8, frameon=False,
              borderaxespad=0.0, labelspacing=0.8)
    return S.save(fig, Q, "fig_q1_02_routes")


# ---------------------------------------------------------------------------
# ③ 15 条 O01→Si 航段地形剖面
# ---------------------------------------------------------------------------
def fig_profiles(scn) -> Path:
    arcs, paths = get_arcs(scn), get_arc_paths(scn)
    areas = _areas(scn)
    order = sorted(areas, key=lambda a: arcs[(scn.depot_id, a)].d_m)
    nrow, ncol = 5, 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(S.FULL_W, S.FULL_W * 1.12), sharey=True)
    ymax = max(arcs[(scn.depot_id, a)].cruise_alt_m for a in areas)
    ytop = math.ceil((ymax + 40) / 100) * 100
    for ax, a in zip(axes.ravel(), order, strict=True):
        arc = arcs[(scn.depot_id, a)]
        prof = arc_profile(scn, arc, paths[(scn.depot_id, a)])
        prof = prof[prof.s_out_m > prof.s_in_m]  # 去掉角点零长度像元，便于画阶梯
        xs = np.r_[prof.s_in_m.values, prof.s_out_m.values[-1]] / 1000
        zs = np.r_[prof.dem_m.values, prof.dem_m.values[-1]]
        ax.fill_between(xs, 0, zs, step="post", color="#e3e1da", lw=0)
        ax.step(xs, zs, where="post", color="#a9a79e", lw=0.6)
        d = arc.d_m / 1000
        ax.plot([0, 0, d, d], [arc.z_from_m, arc.cruise_alt_m, arc.cruise_alt_m, arc.z_to_m], color=S.ACCENT,
                lw=1.5, solid_joinstyle="round")
        ax.scatter([arc.ctrl_t * d], [arc.max_dem_m], s=14, color=S.INK, zorder=5, edgecolor="#ffffff", lw=0.6)
        ha = "right" if arc.ctrl_t > 0.8 else ("left" if arc.ctrl_t < 0.2 else "center")
        ax.annotate(f"H={arc.cruise_alt_m:.0f} m", (arc.ctrl_t * d, arc.cruise_alt_m), xytext=(0, 3),
                    textcoords="offset points", ha=ha, va="bottom", fontsize=6, color=S.INK_2,
                    path_effects=HALO)
        ax.set_title(f"{a}  {d:.2f} km", fontsize=7.5, fontweight="bold", loc="left", pad=2)
        ax.set_xlim(-0.05 * d, d * 1.05)
        ax.set_ylim(0, ytop)
        ax.tick_params(labelsize=6.5)
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("海拔 (m)", fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("距 O01 水平距离 (km)", fontsize=7)
    handles = [Patch(color="#e3e1da", label="沿线 DEM（经过像元）"),
               Line2D([], [], color=S.ACCENT, lw=1.5, label="飞行剖面：爬升→巡航→下降"),
               Line2D([], [], marker="o", ls="", ms=4, mfc=S.INK, mec="#ffffff", label="控制性最高像元（巡航海拔 = 该高程 + 50 m）")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.015), fontsize=7)
    fig.tight_layout(h_pad=0.9, w_pad=0.6, rect=(0, 0.025, 1, 1))
    return S.save(fig, Q, "fig_q1_03_profiles")
