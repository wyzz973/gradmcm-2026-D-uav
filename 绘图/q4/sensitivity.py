"""问题四 E 组：方法对照与敏感性（Q4-25 ~ Q4-31）。

方法配色（与问题一 F 组一致）：精确最优（精确枚举 = MILP）金黄；启发式三个阶段为由浅到深的暖灰：
随机起点 ✕、局部搜索 ✚、迭代局部搜索 ⬢。缺口一律用暖色顺序色图；K = 2 / K = 3 用实线 / 虚线区分。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

from common import plot as P
from q4 import calc_b as B
from q4 import data as D
from q4 import draw_b as G


# ---------------------------------------------------------------------------
# Q4-25 多起点结果 ECDF（K = 2、K = 3 各一张）
# ---------------------------------------------------------------------------
def _ecdf(ax, vals, xs, **kw):
    v = np.sort(np.asarray(vals, float))
    y = np.array([(v <= x + 1e-9).mean() for x in xs])
    return ax.step(xs, y, where="post", **kw)[0]


def _multistart(k: int):
    fig, ax, pal = P.figure("q4", (107, 78))
    h = B.heuristic_table(k)
    rnd = h[h.kind == "random"]
    opt = int(D.evaluated(k).f_gap[D.selected_index(k, "main")])
    starts, ls, ils = (rnd[rnd.stage == s].sort_values("run").f_gap.to_numpy() for s in ("start", "ls", "ils"))
    lo = int(min(opt, ls.min(), ils.min())) - 1
    hi = int(max(starts.max(), h.f_gap.max())) + 1
    xs = np.arange(lo, hi + 1)
    fc, ec, mk, _ = G.heur_style("start")
    _ecdf(ax, starts, xs, color=ec, lw=1.1, zorder=3)
    fc2, ec2, mk2, _ = G.heur_style("ils")
    _ecdf(ax, ils, xs, color=fc2, lw=3.2, alpha=0.75, zorder=3.5)
    fc1, ec1, mk1, _ = G.heur_style("ls")
    _ecdf(ax, ls, xs, color=ec1, lw=1.1, ls=(0, (3, 2)), zorder=4)
    for vals, st in ((starts, "start"), (ls, "ls"), (ils, "ils")):   # 每条曲线在台阶处加标记
        f_, e_, m_, _ = G.heur_style(st)
        for x in np.unique(vals):
            y = (vals <= x + 1e-9).mean()
            ax.plot(x, y, ls="", marker=m_, ms=4.6, mfc=f_, mec=e_, mew=0.7, zorder=5)
    ax.axvline(opt, color=pal.line["ours"], lw=1.1, zorder=2)
    G.plan_marker(ax, opt, 0.0, "main", pal, ms=6.5, z=9, clip_on=False)
    # 谱聚类与 K-Means：确定性起点，各一条轨迹（起点 → 局部搜索 → 迭代局部搜索），画在 100% 上方的两条泳道
    lanes = (("spectral", "谱聚类起点", 1.14), ("kmeans", "K-Means 起点", 1.27))
    for kind, _lab, y in lanes:
        sub = h[h.kind == kind].set_index("stage")
        pts = [(float(sub.loc[s, "f_gap"]), s) for s in ("start", "ls", "ils")]
        ax.annotate("", xy=(pts[-1][0], y), xytext=(pts[0][0], y),
                    arrowprops=dict(arrowstyle="-|>", color=G.FAINT, lw=0.7, shrinkA=4, shrinkB=4, mutation_scale=7),
                    zorder=4)
        for j, (x, s) in enumerate(pts):
            f_, e_, m_, _ = G.heur_style(s)
            ax.plot(x + (0.18 if (j == 2 and pts[2][0] == pts[1][0]) else 0.0), y, ls="", marker=m_, ms=5.2,
                    mfc=f_, mec=e_, mew=0.8, zorder=6, clip_on=False)
    ax.axhline(1.0, color="#E6E2DC", lw=0.6, zorder=0)
    ax.set_xlim(lo - 0.3, hi + 0.5)
    ax.set_ylim(-0.03, 1.36)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0] + [y for _, _, y in lanes],
                  ["0", "25%", "50%", "75%", "100%"] + [lab for _, lab, _ in lanes])
    for t in ax.get_yticklabels()[5:]:
        t.set_color(G.SUB)
        t.set_fontsize(7.5)
    for t in ax.yaxis.get_major_ticks()[5:]:
        t.tick1line.set_visible(False)
    ax.spines["left"].set_bounds(0, 1.0)
    ax.set_xticks(xs[(xs - lo) % 2 == (opt - lo) % 2])
    ax.set_xlabel("缺口 / 件")
    ax.set_ylabel(f"{len(starts)} 个随机起点中的累积比例")
    P.light_grid(ax, "y")
    handles = [Line2D([], [], color=G.heur_style(s)[1] if s != "ils" else G.heur_style(s)[0],
                      lw=3.2 if s == "ils" else 1.1, ls=(0, (3, 2)) if s == "ls" else "-",
                      marker=G.heur_style(s)[2], ms=4.6, mfc=G.heur_style(s)[0], mec=G.heur_style(s)[1], mew=0.7,
                      label=G.heur_style(s)[3] if s != "start" else "随机起点")
               for s in ("start", "ls", "ils")]
    handles.append(Line2D([], [], color=pal.line["ours"], lw=1.1, marker="D", ms=5, mfc=pal.fill["ours"],
                          mec=pal.line["ours"], label="精确最优：枚举 = MILP"))
    P.legend_top(ax, handles=handles, labels=[hh.get_label() for hh in handles], ncol=2, fontsize=7.5,
                 columnspacing=1.4, handletextpad=0.4, handlelength=2.2)
    xm = h[h.stage != "start"]
    stats = {"K": k, "optimum_gap": opt, "n_random": int(len(starts)),
             "start_gap_range": [int(starts.min()), int(starts.max())],
             "start_feasible_share": round(float((rnd[rnd.stage == "start"].violation <= 1e-12).mean()), 3),
             "ls_gap_counts": {int(g): int(c) for g, c in zip(*np.unique(ls, return_counts=True), strict=True)},
             "ils_gap_counts": {int(g): int(c) for g, c in zip(*np.unique(ils, return_counts=True), strict=True)},
             "ils_optimal_rate": round(float((ils == opt).mean()), 4), "ls_optimal_rate": round(float((ls == opt).mean()), 4),
             "spectral": {s: float(h[(h.kind == "spectral") & (h.stage == s)].f_gap.iloc[0]) for s in ("start", "ls", "ils")},
             "kmeans": {s: float(h[(h.kind == "kmeans") & (h.stage == s)].f_gap.iloc[0]) for s in ("start", "ls", "ils")},
             "all_runs_optimal_rate": round(float(xm.optimal.mean()), 4)}
    return fig, stats


def q4_25():
    for k in (2, 3):
        fig, stats = _multistart(k)
        P.save(fig, "q4", f"Q4-25_多起点结果ECDF_K{k}", stats=stats)


# ---------------------------------------------------------------------------
# Q4-26 局部最优网络（K = 2、K = 3 各一张）
# ---------------------------------------------------------------------------
def _lon_layout(nodes: pd.DataFrame, edges: pd.DataFrame, spacing: float) -> dict[int, tuple[float, float]]:
    """按缺口分层（纵坐标 = 缺口），层内按重心法排序以减少交叉：先放最优层，再逐层按与下层相连结点的平均横坐标排序。"""
    pos: dict[int, tuple[float, float]] = {}
    for g in sorted(nodes.gap.unique()):
        layer = nodes[nodes.gap == g]
        ids = list(layer.idx)

        def bary(i):
            e = edges[(edges.src == i) & (edges.dst.isin(list(pos)))]
            if len(e) == 0:
                return 0.0
            return float(np.average([pos[j][0] for j in e.dst], weights=e.prob))
        ids.sort(key=lambda i: (bary(i), i))
        xs = (np.arange(len(ids)) - (len(ids) - 1) / 2) * spacing
        for i, x in zip(ids, xs, strict=True):
            pos[int(i)] = (float(x), float(g))
    return pos


def _lon_fig(k: int, size, spacing: float, p_min: float = 0.0):
    """p_min：进入全局最优以外的改进转移只画概率 ≥ p_min 的（K = 3 的转移太多，图中只保留主要的）。"""
    fig, ax, pal = P.figure("q4", size)
    L = B.lon(k)
    nodes = pd.DataFrame(L["nodes"])
    edges = pd.DataFrame(L["edges"])
    edges = edges[edges.dst >= 0]
    imp = edges[edges.improving & (edges.src != edges.dst)]
    opt = int(D.selected_index(k, "main"))
    pos = _lon_layout(nodes, imp, spacing)
    area = lambda share: 14.0 * 100 * share  # noqa: E731   结点面积 ∝ 吸引盆占全部划分的比例
    cmap = G.warm_cmap(pal)
    gmin, gmax = int(nodes.gap.min()), int(nodes.gap.max())
    norm = Normalize(gmin - 1, gmax + 1)
    rad = {i: np.sqrt(area(b / L["P"])) / 2 for i, b in zip(nodes.idx, nodes.basin, strict=True)}   # 半径（pt）
    shown = imp[(imp.dst == opt) | (imp.prob >= p_min - 1e-12)]
    for _, e in shown.sort_values("prob").iterrows():
        (x0, y0), (x1, y1) = pos[int(e.src)], pos[int(e.dst)]
        into_opt = int(e.dst) == opt
        col = G.INK if into_opt else "#C9C3BA"
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6 + 10 * e.prob,
                              lw=0.5 + 7.0 * e.prob, color=col, alpha=0.95 if into_opt else 0.8,
                              connectionstyle="arc3,rad=0.12", shrinkA=rad[int(e.src)] + 1.0,
                              shrinkB=rad[int(e.dst)] + 1.0, zorder=3 if into_opt else 2)
        ax.add_patch(arr)
    for _, r in nodes.iterrows():
        x, y = pos[int(r.idx)]
        ax.scatter(x, y, s=area(r.basin / L["P"]), c=[cmap(norm(r.gap))], ec=G.INK, lw=0.8, zorder=5)
        if int(r.idx) == opt:
            G.plan_marker(ax, x, y, "main", pal, ms=5.2, z=7)
    # 启发式终点标记（局部搜索 ✚、迭代局部搜索 ⬢），贴在结点右上
    h = B.heuristic_table(k)
    ends = h[h.stage != "start"].groupby(["stage", "idx"]).size()
    for (stage, i), _c in ends.items():
        if int(i) not in pos:
            continue
        x, y = pos[int(i)]
        f_, e_, m_, _ = G.heur_style(stage)
        dx = rad[int(i)] / 72 * 25.4                          # 半径（mm）
        off = 0.9 if stage == "ls" else 1.9
        ax.plot(x, y, ls="", marker=m_, ms=5.2, mfc=f_, mec=e_, mew=0.8, zorder=8,
                transform=ax.transData + _offset(fig, dx + off, dx * 0.6))
    trap = None
    if k == 2:
        trap = int(ends.loc["ls"].idxmax())
        x, y = pos[trap]
        ax.text(x, y - 0.42, "无改进出边", ha="center", va="top", fontsize=7.2, color=G.SUB)
    ax.set_ylim(gmin - 0.5, gmax + 0.6)
    ax.spines["left"].set_bounds(gmin, gmax)
    xs = [p_[0] for p_ in pos.values()]
    ax.set_xlim(min(xs) - spacing * 0.9, max(xs) + spacing * 0.9)
    ax.set_yticks(range(gmin, gmax + 1))
    ax.set_ylabel("缺口 / 件")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    P.light_grid(ax, "y")
    sh = [0.05, 0.15, 0.30]
    handles = [Line2D([], [], ls="", marker="o", ms=np.sqrt(area(v)), mfc="#E6E2DC", mec=G.INK, mew=0.6)
               for v in sh]
    leg_s = ax.legend(handles=handles, labels=[f"{int(100 * v)}%" for v in sh], title="吸引盆占\n全部划分" if k == 2
                      else "吸引盆占全部划分", loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=7.2,
                      title_fontsize=7.5, ncol=1 if k == 2 else 3, columnspacing=0.9, handlelength=3.2,
                      handletextpad=0.3, borderaxespad=0, labelspacing=1.1 if k == 2 else 0.5, borderpad=0.6,
                      handleheight=1.0 if k == 2 else 2.6)
    ax.add_artist(leg_s)
    lh = [G.plan_handle("main", pal, ms=6, label="本文方案：全局最优"),
          Line2D([], [], color=G.INK, lw=1.4, label="改进转移：进入全局最优"),
          Line2D([], [], color="#C9C3BA", lw=1.4,
                 label="其他改进转移" if p_min <= 0 else f"其他改进转移，概率 ≥ {int(round(100 * p_min))}%"),
          Line2D([], [], ls="", marker=G.heur_style("ls")[2], ms=5, mfc=G.heur_style("ls")[0],
                 mec=G.heur_style("ls")[1], label="局部搜索终点"),
          Line2D([], [], ls="", marker=G.heur_style("ils")[2], ms=5, mfc=G.heur_style("ils")[0],
                 mec=G.heur_style("ils")[1], label="迭代局部搜索终点")]
    P.legend_top(ax, handles=lh, labels=[hh.get_label() for hh in lh], ncol=3, fontsize=7.5, columnspacing=1.0,
                 handletextpad=0.4)
    into = imp[imp.dst == opt]
    stats = {"K": k, "n_partitions": int(L["P"]), "n_local_optima": int(len(nodes)), "kick": int(L["kick"]),
             "basins": {int(r.idx): {"gap": int(r.gap), "tot": int(r.tot), "max_share": round(float(r.bal), 4),
                                     "basin": int(r.basin), "basin_pct": round(100 * r.basin / L["P"], 2)}
                        for _, r in nodes.iterrows()},
             "optimum_basin_pct": round(100 * float(nodes[nodes.idx == opt].basin.iloc[0]) / L["P"], 2),
             "n_improving_edges": int(len(imp)), "n_edges_shown": int(len(shown)), "p_min_shown": p_min,
             "n_edges_into_optimum": int(len(into)),
             "edges_into_optimum": {int(r.src): round(float(r.prob), 4) for _, r in into.iterrows()},
             "self_return": {int(r.src): round(float(r.prob), 4) for _, r in edges[edges.src == edges.dst].iterrows()},
             "heuristic_endpoints": {f"{st}_{int(i)}": int(c) for (st, i), c in ends.items()},
             "solver_ls_terminals_all_starts": {int(r.idx): int(r["count"]) for _, r in B.solver_ls_terminals(k).iterrows()}}
    if trap is not None:
        stats["trap"] = {"idx": trap, "improving_out_edges": int((imp.src == trap).sum()),
                         "self_return": round(float(edges[(edges.src == trap) & (edges.dst == trap)].prob.iloc[0]), 4)}
    return fig, stats


def _offset(fig, dx_mm: float, dy_mm: float):
    from matplotlib.transforms import ScaledTranslation
    return ScaledTranslation(dx_mm / 25.4, dy_mm / 25.4, fig.dpi_scale_trans)


def q4_26():
    for k, size, sp, pm in ((2, (107, 86), 1.25, 0.0), (3, (160, 100), 1.0, 0.05)):
        fig, stats = _lon_fig(k, size, sp, pm)
        P.save(fig, "q4", f"Q4-26_局部最优网络_K{k}", stats=stats)


# ---------------------------------------------------------------------------
# Q4-27 划分距离 MDS 图（K = 2、K = 3 各一张）
# ---------------------------------------------------------------------------
_DEBUG = False


def _place_labels(fig, ax, items, pts_xy, fontsize=7.0, color=G.SUB, gap_pt=5.0):
    """逐个放置标注：依次尝试 右、下、上、左 四个位置，选第一个既不压数据点、也不压已放标注的位置。"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.asarray(pts_xy, float))
    placed = []
    d = gap_pt * 0.75
    cands = [((gap_pt, 0), "left", "center"), ((0, -gap_pt), "center", "top"), ((0, gap_pt), "center", "bottom"),
             ((d, -d), "left", "top"), ((d, d), "left", "bottom"), ((-gap_pt, 0), "right", "center"),
             ((-d, -d), "right", "top"), ((-d, d), "right", "bottom")]
    for x, y, txt in items:
        best, best_bad = None, None
        for (dx, dy), ha, va in cands:
            t = ax.annotate(txt, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                            fontsize=fontsize, color=color, zorder=9)
            bb0 = t.get_window_extent(r)
            bb = bb0.expanded(1.08, 1.3)                      # 与数据点保持间距（点有半径）
            self_pt = ax.transData.transform((x, y))
            n_pts = sum(bb.contains(px, py) for px, py in pts if np.hypot(px - self_pt[0], py - self_pt[1]) > 1)
            n_lab = sum(bb0.overlaps(o) for o in placed)
            bad = n_pts + 2 * n_lab
            if _DEBUG:
                print("  label", txt, ha, va, "pts", n_pts, "labs", n_lab)
            if best_bad is None or bad < best_bad:
                if best is not None:
                    best[0].remove()
                best, best_bad = (t, bb0), bad
            else:
                t.remove()
            if bad == 0:
                break
        placed.append(best[1])


def _mds_fig(k: int, size):
    fig, ax, pal = P.figure("q4", size)
    m = B.mds_points(k)
    tags = m.tags.str.split(";")
    has = lambda t: tags.map(lambda x: t in x)  # noqa: E731
    cmap = G.warm_cmap(pal)
    ev = D.evaluated(k)
    norm = Normalize(ev.f_gap.min(), ev.f_gap.max())
    i0 = int(D.selected_index(k, "main"))
    x0, y0 = m.loc[m.idx == i0, ["x", "y"]].iloc[0]
    is_heur = (has("random_ls") | has("random_ils") | has("spectral_ls") | has("spectral_ils") | has("kmeans_ls")
               | has("kmeans_ils"))
    heur = m[is_heur & (m.idx != i0)]
    for _, r in heur.iterrows():              # 启发式终点 → 精确最优
        ax.plot([r.x, x0], [r.y, y0], color=G.FAINT, lw=0.7, ls=(0, (3, 2)), zorder=1)
    f0 = m[has("front0") & ~has("front")]
    ax.scatter(f0.x, f0.y, s=30, fc=G.INFEAS_FC, ec=G.INFEAS_EC, lw=0.7, zorder=3)
    fr = m[has("front")]
    ax.scatter(fr.x, fr.y, s=34, c=fr.gap, cmap=cmap, norm=norm, ec=G.INK, lw=0.9, zorder=4)
    other = m[~has("front") & ~has("front0")]               # 只作为启发式终点出现的划分
    ax.scatter(other.x, other.y, s=34, c=other.gap, cmap=cmap, norm=norm, ec=G.FAINT, lw=0.9, zorder=4)
    for rule in ("min_resource", "most_balanced", "main"):
        r = m[has(rule)].iloc[0]
        G.plan_marker(ax, r.x, r.y, rule, pal, ms=7.5 if rule == "main" else 6.5, z=8)
    # 坐标范围：等比例，四周留白
    xs, ys = m.x.to_numpy(), m.y.to_numpy()
    cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 0.3
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal", adjustable="box")
    # 启发式终点标记（局部搜索 ✚ 左上、迭代局部搜索 ⬢ 左下）
    h = B.heuristic_table(k)
    ends = h[h.stage != "start"].groupby(["stage", "idx"]).size()
    for (stage, i), _c in ends.items():
        r = m[m.idx == i].iloc[0]
        f_, e_, m_, _ = G.heur_style(stage)
        dy = 1.0 if stage == "ls" else -1.0
        ax.plot(r.x, r.y, ls="", marker=m_, ms=5.4, mfc=f_, mec=e_, mew=0.8, zorder=9,
                transform=ax.transData + _offset(fig, -2.6, 1.8 * dy))
    ev1, ev2 = float(m.ev1.iloc[0]), float(m.ev2.iloc[0])
    ax.set_xlabel("MDS 第 1 维 / bit")
    ax.set_ylabel("MDS 第 2 维 / bit")
    ax.text(0.99, 0.015, f"两维解释 {100 * ev1:.0f}% + {100 * ev2:.0f}%", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=7.2, color=G.SUB)
    G.minus_axis(ax.xaxis)
    G.minus_axis(ax.yaxis)
    gl, gh = int(ev.f_gap.min()), int(ev.f_gap.max())
    cb = P.colorbar(fig, ScalarMappable(norm=norm, cmap=cmap), ax, label="缺口 / 件", match_axes=True,
                    width_mm=2.6, pad=0.04, ticks=np.arange(int(np.ceil(gl / 5) * 5), gh + 1, 5))
    cb.ax.tick_params(labelsize=7.5)
    handles = [G.plan_handle("main", pal), G.plan_handle("min_resource", pal), G.plan_handle("most_balanced", pal),
               Line2D([], [], ls="", marker="o", ms=5.5, mfc=cmap(0.5), mec=G.INK, mew=0.9,
                      label=f"β = {D.BETA:g} 精确前沿"),
               Line2D([], [], ls="", marker="o", ms=5, mfc=G.INFEAS_FC, mec=G.INFEAS_EC, mew=0.7,
                      label="仅属 β = 0 前沿"),
               *([Line2D([], [], ls="", marker="o", ms=5.5, mfc=cmap(0.5), mec=G.FAINT, mew=0.9,
                         label="不在前沿上的终点")] if len(other) else []),
               Line2D([], [], ls="", marker=G.heur_style("ls")[2], ms=5.2, mfc=G.heur_style("ls")[0],
                      mec=G.heur_style("ls")[1], label="局部搜索终点"),
               Line2D([], [], ls="", marker=G.heur_style("ils")[2], ms=5.2, mfc=G.heur_style("ils")[0],
                      mec=G.heur_style("ils")[1], label="迭代局部搜索终点"),
               Line2D([], [], color=G.FAINT, lw=0.7, ls=(0, (3, 2)), label="到本文方案的距离")]
    P.legend_top(ax, handles=handles, labels=[hh.get_label() for hh in handles], ncol=3, fontsize=7.3,
                 columnspacing=0.9, handletextpad=0.3)
    # 真实信息变差距离（bit）标在启发式终点旁
    items = [(r.x, r.y, f"{r.vi_to_main:.2f} bit") for _, r in heur.drop_duplicates("idx").iterrows()]
    _place_labels(fig, ax, items, np.c_[xs, ys])
    stats = {"K": k, "n_points": int(len(m)), "explained_2d_pct": [round(100 * ev1, 1), round(100 * ev2, 1)],
             "neg_eig_ratio": round(float(m.neg_ratio.iloc[0]), 3),
             "vi_max_among_points": round(float(B.vi_matrix(B.labels(k)[m.idx.to_numpy()],
                                                             B.labels(k)[m.idx.to_numpy()]).max()), 3),
             "vi_max_possible_bits": round(float(np.log2(D.tables().n)), 3),
             "heuristic_endpoints": [{"idx": int(r.idx), "gap": int(r.gap), "vi_to_main": round(float(r.vi_to_main), 3),
                                      "moves_to_main": int(r.moves_to_main),
                                      "runs": {st: int(ends.get((st, r.idx), 0)) for st in ("ls", "ils")}}
                                     for _, r in m[is_heur].iterrows()]}
    return fig, stats


def q4_27():
    for k, size in ((2, (107, 106)), (3, (107, 106))):
        fig, stats = _mds_fig(k, size)
        P.save(fig, "q4", f"Q4-27_划分距离MDS图_K{k}", stats=stats)


# ---------------------------------------------------------------------------
# Q4-28 β 阶梯图
# ---------------------------------------------------------------------------
GAP_C = "#C4504C"          # 缺口曲线（暖色，与缺口色图同色相）
RED_C = "#6F685C"          # 冗余曲线（中性深暖灰）


def _band(ax, segs: pd.DataFrame, y: float, h: float, pal):
    """所选划分色带：本文方案金黄，其余划分深浅暖灰交替；无满足门槛划分的区间为斜线。"""
    shade = ["#DAD5CD", "#EEEBE6"]
    j = 0
    for _, r in segs.iterrows():
        if r.idx < 0:
            ax.add_patch(Rectangle((r.lo, y - h / 2), r.hi - r.lo, h, fc=G.INFEAS_FC, ec="none", zorder=2))
            ax.add_patch(Rectangle((r.lo, y - h / 2), r.hi - r.lo, h, fc="none", ec=G.INFEAS_EC, lw=0,
                                   hatch="//////", zorder=2.1))
            continue
        fc = pal.fill["ours"] if bool(r.same_as_main) else shade[j % 2]
        j += 0 if bool(r.same_as_main) else 1
        ax.add_patch(Rectangle((r.lo, y - h / 2), r.hi - r.lo, h, fc=fc, ec="white", lw=0.5, zorder=2))


def q4_28():
    """所选方案的缺口与冗余随均衡门槛 β 的精确变化（β 只在 K·最小组份额处切换所选划分，逐段精确求出）。
    冗余 = 资源总量 − 联合需求（26 件），与资源总量只差常数。下方色带：每段一个所选划分，金黄为本文方案。"""
    fig, ax, pal = P.figure("q4", (160, 92))
    stats = {}
    band_y = {2: -2.6, 3: -4.6}
    for k in (2, 3):
        sg = B.beta_segments(k)
        ok = sg[sg.idx >= 0]
        xs = np.append(ok.lo.to_numpy(), ok.hi.iloc[-1])
        for col, c in (("gap", GAP_C), ("red", RED_C)):
            ys = np.append(ok[col].to_numpy(), ok[col].iloc[-1])
            ax.step(xs, ys, where="post", color=c, lw=1.4, ls=G.K_LS[k], zorder=4)
        _band(ax, sg, band_y[k], 1.25, pal)
        # 与求解代码的敏感性表（β 网格）逐点核对：同一 β 下选中的划分与缺口、资源总量一致
        sens = D.table("q4_sensitivity.csv")
        sens = sens[(sens.dimension == "beta") & (sens.K == k)]
        agree = []
        for _, r in sens.iterrows():
            b = float(r.value)
            seg = ok[(ok.lo < b - 1e-12) & (ok.hi >= b - 1e-12)] if b > 0 else ok.iloc[:1]
            agree.append(bool(len(seg) and seg.groups.iloc[0] == r.groups and int(seg.gap.iloc[0]) == int(r.f_gap)
                              and int(seg.tot.iloc[0]) == int(r.f_tot)))
        # 本文方案所在区间的两端点
        mseg = ok[ok.same_as_main.astype(bool)].iloc[0]
        stats[f"K{k}"] = {"matches_sensitivity_csv": bool(all(agree)), "n_grid_checked": len(agree),
                          "segments": int(len(ok)), "beta_max_feasible": round(float(ok.hi.iloc[-1]), 4),
                          "main_interval": [round(float(mseg.lo), 4), round(float(mseg.hi), 4)],
                          "gap_at_0": int(ok.gap.iloc[0]),
                          "gap_at_0.8": int(ok[(ok.lo < 0.8) & (ok.hi >= 0.8)].gap.iloc[0]),
                          "gap_at_max": int(ok.gap.iloc[-1]),
                          "red_at_0": int(ok.red.iloc[0]), "red_at_0.8": int(ok[(ok.lo < 0.8) & (ok.hi >= 0.8)].red.iloc[0]),
                          "tot_at_0": int(ok.tot.iloc[0]), "tot_at_0.8": int(ok[(ok.lo < 0.8) & (ok.hi >= 0.8)].tot.iloc[0]),
                          "breakpoints": [round(float(v), 4) for v in ok.hi.iloc[:-1]],
                          "table": [{"lo": round(float(r.lo), 4), "hi": round(float(r.hi), 4), "gap": int(r.gap),
                                     "tot": int(r.tot), "red": int(r.red), "same_as_main": bool(r.same_as_main)}
                                    for _, r in ok.iterrows()]}
    ax.axvline(D.BETA, color=pal.line["ours"], lw=0.9, ls=(0, (4, 2)), zorder=3)
    ax.text(D.BETA + 0.006, 23.6, f"β = {D.BETA:g}", ha="left", va="top", fontsize=7.5, color=pal.line["ours"])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-5.5, 25)
    ax.set_yticks([0, 5, 10, 15, 20, 25] + list(band_y.values()), ["0", "5", "10", "15", "20", "25", "K = 2",
                                                                    "K = 3"])
    for t in ax.get_yticklabels()[6:]:
        t.set_fontsize(7.5)
        t.set_color(G.SUB)
    for t in ax.yaxis.get_major_ticks()[6:]:
        t.tick1line.set_visible(False)
    ax.spines["left"].set_bounds(0, 25)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("均衡门槛 β")
    ax.set_ylabel("缺口、冗余 / 件")
    ax.yaxis.set_label_coords(-0.045, 0.6)
    P.light_grid(ax, "y")
    for gl in ax.yaxis.get_gridlines()[6:]:
        gl.set_visible(False)
    handles = [Line2D([], [], color=GAP_C, lw=1.4, label="缺口"), Line2D([], [], color=RED_C, lw=1.4, label="冗余"),
               Line2D([], [], color=G.INK, lw=1.2, label="K = 2"),
               Line2D([], [], color=G.INK, lw=1.2, ls=G.K_LS[3], label="K = 3"),
               Patch(fc=pal.fill["ours"], ec="none", label="本文方案"),
               Patch(fc="#DAD5CD", ec="none", label="其他所选划分"),
               Patch(fc=G.INFEAS_FC, ec=G.INFEAS_EC, hatch="//////", lw=0, label="无满足门槛的划分")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=7, fontsize=7.5,
                 columnspacing=1.0, handletextpad=0.4, handlelength=1.8)
    P.save(fig, "q4", "Q4-28_β阶梯图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-29 工作量口径平行坐标（K = 2、K = 3 各一张）
# ---------------------------------------------------------------------------
WL_CN = {"busy_h": "运输机\n忙碌时长", "sorties": "架次数", "boxes": "箱数", "weight_kg": "质量", "energy_kwh": "能耗",
         "population": "保障人口"}


def _parallel(k: int, size):
    fig, ax, pal = P.figure("q4", size)
    ms = B.max_share_by_workload(k)
    ok = B.feasible(k)
    cols = B.WORKLOADS
    X = np.arange(len(cols))
    V = ms[cols].to_numpy()
    for x in X:
        ax.axvline(x, color="#D9D4CC", lw=0.8, zorder=1)
    from matplotlib.collections import LineCollection
    segs = [np.c_[X, v] for v in V[ok]]
    ax.add_collection(LineCollection(segs, colors="#9A948A", linewidths=0.5, alpha=0.16 if k == 2 else 0.035,
                                     zorder=2, rasterized=True))
    for rule, z in (("min_resource", 5), ("most_balanced", 5), ("main", 7)):
        i = D.selected_index(k, rule)
        fc, ec, mk, _ = G.plan_style(rule, pal)
        ax.plot(X, V[i], color=fc if rule == "main" else ec, lw=2.6 if rule == "main" else 1.2,
                ls="-" if rule == "main" else (0, (3, 1.6)), zorder=z)
        ax.plot(X, V[i], ls="", marker=mk, ms=6.5 if rule == "main" else 5.2, mfc=fc, mec=ec, mew=0.9, zorder=z + 1)
    if k == 2:
        yb = 1 - D.BETA / 2
        ax.plot([-0.15, X[-1] + 0.15], [yb, yb], color=G.SUB, lw=0.7, ls=(0, (3, 2)), zorder=3)
        ax.text(X[-1] + 0.18, yb, f"β = {D.BETA:g}\n门槛", ha="left", va="center", fontsize=7.2, color=G.SUB,
                linespacing=1.2)
    ax.set_xticks(X, [WL_CN[c] for c in cols], fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(-0.35, X[-1] + (0.75 if k == 2 else 0.35))
    ax.set_ylim(1 / k - 0.01, 1.0)
    if k == 2:
        ax.spines["left"].set_bounds(0.5, 1.0)
    ax.set_ylabel("最大组工作量份额")
    P.light_grid(ax, "y")
    handles = [G.plan_handle("main", pal), G.plan_handle("min_resource", pal), G.plan_handle("most_balanced", pal),
               Line2D([], [], color="#9A948A", lw=1.0, alpha=0.6, label=f"满足 β = {D.BETA:g} 门槛的全部划分")]
    for hh, rule in zip(handles[:3], ("main", "min_resource", "most_balanced"), strict=True):
        fc, ec, _, _ = G.plan_style(rule, pal)
        hh.set_linestyle("-" if rule == "main" else (0, (3, 1.6)))
        hh.set_color(fc if rule == "main" else ec)
        hh.set_linewidth(2.6 if rule == "main" else 1.2)
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=2, fontsize=7.5,
                 columnspacing=1.2, handlelength=2.4)
    i0 = D.selected_index(k, "main")
    stats = {"K": k, "n_feasible_busy_h": int(ok.sum()),
             "main_max_share": {c: round(float(V[i0, j]), 4) for j, c in enumerate(cols)},
             "main_pct_rank_among_feasible": {c: round(100 * float((V[ok, j] < V[i0, j]).mean()), 1)
                                              for j, c in enumerate(cols)},
             "main_feasible_under": {c: bool(B.evaluated_as(k, "unit", c).min_share[i0] >= D.BETA / k - 1e-12)
                                     for c in cols},
             "feasible_share_under_each": {c: round(float((B.evaluated_as(k, "unit", c).min_share
                                                          >= D.BETA / k - 1e-12).mean()), 4) for c in cols},
             "min_max_share_feasible": {c: round(float(V[ok, j].min()), 4) for j, c in enumerate(cols)},
             "median_max_share_feasible": {c: round(float(np.median(V[ok, j])), 4) for j, c in enumerate(cols)}}
    return fig, stats


def q4_29():
    for k in (2, 3):
        fig, stats = _parallel(k, (107, 80))
        P.save(fig, "q4", f"Q4-29_工作量口径平行坐标_K{k}", stats=stats)


# ---------------------------------------------------------------------------
# Q4-30 方案稳定性热图
# ---------------------------------------------------------------------------
VARIANTS = [("unit", "busy_h", "忙碌时长"), ("unit", "sorties", "架次数"), ("unit", "boxes", "箱数"),
            ("unit", "weight_kg", "质量"), ("unit", "energy_kwh", "能耗"), ("unit", "population", "保障人口"),
            ("stock", "busy_h", "库存归一化权重")]


def q4_30():
    """行 = 工作量口径（前 6 行，资源按件数计权）或资源权重（第 7 行：按库存归一化，工作量仍为忙碌时长），K = 2、K = 3 两块；
    横轴 = 均衡门槛 β。所选划分只在 β 的精确切换点变化，每格为一个切换区间（不等宽）：金黄 = 与本文方案为同一划分，
    其余按"与本文方案相差的超节点数"着色（蓝色越深差别越大），格内数字为该划分的缺口（件）；斜线 = 无满足门槛的划分。"""
    fig, ax, pal = P.figure("q4", (160, 112))
    cmap = pal.cmap_seq()
    dmax = 6
    dcol = {d: cmap(0.18 + 0.72 * (d - 1) / (dmax - 1)) for d in range(1, dmax + 1)}
    rows, y, ylab, stats = [], 0.0, [], {}
    for k in (2, 3):
        stats[f"K{k}"] = {}
        for wk, wl, name in VARIANTS:
            sg = B.beta_segments(k, wk, wl)
            for _, r in sg.iterrows():
                if r.idx < 0:
                    ax.add_patch(Rectangle((r.lo, y - 0.42), r.hi - r.lo, 0.84, fc=G.INFEAS_FC, ec="none", zorder=2))
                    ax.add_patch(Rectangle((r.lo, y - 0.42), r.hi - r.lo, 0.84, fc="none", ec=G.INFEAS_EC, lw=0,
                                           hatch="//////", zorder=2.1))
                    continue
                same = bool(r.same_as_main)
                fc = pal.fill["ours"] if same else dcol[min(int(r.dist_to_main), dmax)]
                ax.add_patch(Rectangle((r.lo, y - 0.42), r.hi - r.lo, 0.84, fc=fc, ec="white", lw=0.6, zorder=2))
                if r.hi - r.lo >= 0.032:
                    dark = (not same) and int(r.dist_to_main) >= 4
                    ax.text((r.lo + r.hi) / 2, y, f"{int(r.gap)}", ha="center", va="center", fontsize=7,
                            color="white" if dark else G.INK, zorder=3, gid="inside")
            ok = sg[sg.idx >= 0]
            main_len = float((ok.hi - ok.lo)[ok.same_as_main.astype(bool)].sum())
            at05 = ok[(ok.lo < D.BETA) & (ok.hi >= D.BETA)].iloc[0]
            stats[f"K{k}"][f"{wk}_{wl}"] = {"beta_len_same_as_main": round(main_len, 4),
                                            "same_at_beta_0.5": bool(at05.same_as_main),
                                            "gap_at_beta_0.5": int(at05.gap), "dist_at_beta_0.5": int(at05.dist_to_main),
                                            "groups_at_beta_0.5": at05.groups,
                                            "beta_max_feasible": round(float(ok.hi.iloc[-1]), 4),
                                            "n_segments": int(len(ok))}
            ylab.append((y, name))
            y += 1.0
        rows.append(y)
        y += 0.7
    ax.axvline(D.BETA, color=pal.line["ours"], lw=1.0, ls=(0, (4, 2)), zorder=1)      # 画在格子下层，只在行间露出
    y_top = -0.62
    ax.plot(D.BETA, y_top, ls="", marker="v", ms=5, mfc=pal.fill["ours"], mec=pal.line["ours"], mew=0.7, zorder=5,
            clip_on=False)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(y - 0.7 + 0.1, -1.05)
    ax.set_yticks([v for v, _ in ylab], [n for _, n in ylab], fontsize=7.8)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("均衡门槛 β")
    n_var = len(VARIANTS)
    for j, k in enumerate((2, 3)):
        y0 = j * (n_var + 0.7)
        ax.text(-0.195, y0 + (n_var - 1) / 2, f"K = {k}", transform=ax.get_yaxis_transform(), ha="center",
                va="center", fontsize=8.5, rotation=90)
        ax.plot([-0.172, -0.172], [y0 - 0.35, y0 + n_var - 0.65], color="#B8B1A6", lw=0.8,
                transform=ax.get_yaxis_transform(), clip_on=False)
    ax.text(D.BETA + 0.012, y_top, f"β = {D.BETA:g}", ha="left", va="center", fontsize=7.5, color=pal.line["ours"])
    handles = [Patch(fc=pal.fill["ours"], ec="none", label="与本文方案相同"),
               Patch(fc="none", ec="none", label="相差的超节点数：")]
    handles += [Patch(fc=dcol[d], ec="none", label=f"{d}" if d < dmax else f"≥ {d}") for d in range(1, dmax + 1)]
    handles += [Patch(fc=G.INFEAS_FC, ec=G.INFEAS_EC, hatch="//////", lw=0, label="无满足门槛的划分")]
    leg = P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=len(handles), fontsize=7.5,
                       columnspacing=0.7, handletextpad=0.3, handlelength=1.3, pad=0.06)
    leg.get_patches()[1].set_visible(False)
    leg.get_texts()[1].set_position((-18, 0))
    stats["note"] = "格内数字为缺口（件）；颜色为与本文方案相差的超节点数（组号任意置换下的最少移动数）"
    P.save(fig, "q4", "Q4-30_方案稳定性热图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-31 机动池规模曲线
# ---------------------------------------------------------------------------
def q4_31():
    """横轴 = 跨组机动单位总数 B，纵轴 = 剩余缺口 F(B) = min Σ_r gap_r(m_r)（Σ m_r ≤ B）；gap_r(m) 由任务—单位区间指派 MILP
    精确求出（机动单位可服务任一组，由机动单位执行的中继架次只飞一次）。下方色带 = 逐个加入的单位属于哪类资源
    （每一步都达到 F(B) 的一条加入顺序）。K = 2 实线、K = 3 虚线。"""
    CURVE_C = "#4A4642"      # 剩余缺口曲线用中性深灰：下方色带里有 C 型机珊瑚色，避免混淆
    fig, ax, pal = P.figure("q4", (107, 82))
    rc = G.res_colors(pal)
    band_y = {2: -1.7, 3: -2.9}
    used, stats = [], {}
    pool_ref = D.table("q4_shared_pool.csv")
    for k in (2, 3):
        cv = B.pool_curve(k)
        xs = cv.B.to_numpy()
        ys = cv.F.to_numpy()
        ax.step(np.append(xs, xs[-1] + 0.5), np.append(ys, ys[-1]), where="post", color=CURVE_C, lw=1.4,
                ls=G.K_LS[k], zorder=4)
        ax.plot(xs, ys, ls="", marker="o", ms=4.6, mfc=CURVE_C if k == 2 else "white", mec=CURVE_C, mew=1.0, zorder=5)
        b0 = int(xs[np.argmax(ys == 0)])
        ax.text(b0 + 0.62, band_y[k], f"共 {b0} 件", ha="left", va="center", fontsize=7.3, color=G.INK)
        for b, r in zip(cv.B.iloc[1:], cv.add_res.iloc[1:], strict=True):
            fc, ec = rc[r]
            ax.add_patch(Rectangle((b - 0.5, band_y[k] - 0.42), 1, 0.84, fc=fc, ec="white", lw=0.8, zorder=2))
            if r not in used:
                used.append(r)
        ref = pool_ref[pool_ref.K == k]
        comp = cv.add_res.iloc[1:].value_counts().to_dict()
        stats[f"K{k}"] = {"F": [int(v) for v in ys], "B_zero": b0, "order": list(cv.add_res.iloc[1:]),
                          "composition": {r: int(c) for r, c in comp.items()},
                          "matches_shared_pool_csv": bool(all(comp.get(r, 0) == int(p_)
                                                              for r, p_ in zip(ref.res, ref.pool, strict=True))),
                          "shared_pool_csv": {r: int(p_) for r, p_ in zip(ref.res, ref.pool, strict=True) if p_ > 0}}
    ax.set_xlim(-0.6, max(stats[f"K{k}"]["B_zero"] for k in (2, 3)) + 1.9)
    ax.spines["bottom"].set_bounds(0, max(stats[f"K{k}"]["B_zero"] for k in (2, 3)))
    ymax = max(stats[f"K{k}"]["F"][0] for k in (2, 3))
    ax.set_ylim(-3.6, ymax + 1.0)
    ax.set_yticks(list(range(0, ymax + 1, 2)) + list(band_y.values()),
                  [str(v) for v in range(0, ymax + 1, 2)] + ["K = 2", "K = 3"])
    for t in ax.get_yticklabels()[-2:]:
        t.set_fontsize(7.5)
        t.set_color(G.SUB)
    for t in ax.yaxis.get_major_ticks()[-2:]:
        t.tick1line.set_visible(False)
    ax.spines["left"].set_bounds(0, ymax)
    ax.set_xticks(range(0, stats["K3"]["B_zero"] + 1))
    ax.set_xlabel("跨组机动单位数 / 件")
    ax.set_ylabel("剩余缺口 / 件")
    ax.yaxis.set_label_coords(-0.075, 0.62)
    P.light_grid(ax, "y")
    for gl in ax.yaxis.get_gridlines()[-2:]:
        gl.set_visible(False)
    order = [r for r in D.RES if r in used]
    handles = [Line2D([], [], color=CURVE_C, lw=1.4, marker="o", ms=4.6, mfc=CURVE_C, mec=CURVE_C, label="K = 2"),
               Line2D([], [], color=CURVE_C, lw=1.4, ls=G.K_LS[3], marker="o", ms=4.6, mfc="white", mec=CURVE_C,
                      label="K = 3")]
    handles += [Patch(fc=rc[r][0], ec="white", label=D.RES_SHORT[r]) for r in order]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, fontsize=7.5,
                 columnspacing=1.0, handletextpad=0.4, handlelength=1.8)
    P.save(fig, "q4", "Q4-31_机动池规模曲线", stats=stats)


FIGS = [("Q4-25", q4_25), ("Q4-26", q4_26), ("Q4-27", q4_27), ("Q4-28", q4_28), ("Q4-29", q4_29), ("Q4-30", q4_30), ("Q4-31", q4_31)]
