"""问题四 D 组：全部划分与最优性（Q4-16 ~ Q4-24）。

全部划分由精确枚举得到（K = 2 共 511 种、K = 3 共 9330 种），分位数、前沿都是精确值。
配色见 q4/draw_b.py：点色 = 缺口（暖色顺序色），淡暖灰 = 不满足均衡门槛 β = 0.5，
本文方案 金黄 ◆、资源最省方案 玫瑰 ▼、最均衡方案 长春花蓝 ■；K = 2 / K = 3 用实线 / 虚线区分。
"""
from __future__ import annotations

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle

from common import plot as P
from q4 import calc_b as B
from q4 import data as D
from q4 import draw_b as G


# ---------------------------------------------------------------------------
# Q4-16 目标散点与精确前沿（K = 2、K = 3 各一张）
# ---------------------------------------------------------------------------
def _jitter(n: int, width: float, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-width / 2, width / 2, n)


def _dodge_close(x: np.ndarray, y: np.ndarray, dy: float = 0.015, dx: float = 0.24) -> np.ndarray:
    """同一横坐标上纵向几乎重合（差 < dy）的点左右错开 dx，避免前沿点互相遮挡。"""
    xo = x.astype(float).copy()
    for xv in np.unique(x):
        idx = np.flatnonzero(x == xv)
        idx = idx[np.argsort(y[idx])]
        run = [idx[0]]
        for a in list(idx[1:]) + [None]:
            if a is not None and y[a] - y[run[-1]] < dy:
                run.append(a)
                continue
            if len(run) > 1:
                xo[run] += (np.arange(len(run)) - (len(run) - 1) / 2) * dx
            run = [a] if a is not None else []
    return xo


def _objective_scatter(k: int, size):
    """横轴 = 缺口（字典序第一目标，整数，列内水平抖动），纵轴 = 最大组工作量份额，点色 = 资源总量。"""
    fig, ax, pal = P.figure("q4", size)
    ev = D.evaluated(k)
    ok = B.feasible(k)
    gap, tot, bal = ev.f_gap.astype(int), ev.f_tot.astype(int), ev.f_bal
    cmap = pal.cmap_seq()
    norm = Normalize(tot.min() - 2, tot.max())                 # 下端留 2 件，最浅的点在白底上也可见
    x = gap + _jitter(len(gap), 0.64, 16 + k)
    s_bg = 7.0 if k == 2 else 2.2
    ax.scatter(x[~ok], bal[~ok], s=s_bg, fc=G.INFEAS_FC, ec=G.INFEAS_EC, lw=0.3 if k == 2 else 0.2, zorder=2,
               rasterized=k == 3)
    ax.scatter(x[ok], bal[ok], s=s_bg, c=tot[ok], cmap=cmap, norm=norm, ec="white" if k == 2 else "none",
               lw=0.25, zorder=3, rasterized=k == 3)
    fr = B.front_indices(k)
    # 目标值完全相同的前沿划分只画一次（K = 3 缺口 20 处有 2 种）
    _, first = np.unique(np.stack([gap[fr], tot[fr], np.round(bal[fr], 9)], axis=1), axis=0, return_index=True)
    fu = fr[np.sort(first)]
    xf = _dodge_close(gap[fu], bal[fu], dx=0.3 if k == 2 else 0.44)
    ax.scatter(xf, bal[fu], s=28, c=tot[fu], cmap=cmap, norm=norm, ec=G.INK, lw=0.9, zorder=5)
    pos = dict(zip(fu.tolist(), xf, strict=True))
    plans = B.plan_indices(k)
    for rule, i in plans.items():
        G.plan_marker(ax, pos.get(i, gap[i]), bal[i], rule, pal, ms=7.5 if rule == "main" else 6.5,
                      z=9 if rule == "main" else 8)
    ax.set_xlabel("缺口 / 件")
    ax.set_ylabel("最大组工作量份额")
    ax.set_xlim(gap.min() - 0.7, gap.max() + 0.7)
    ax.set_xticks(np.arange(gap.min() + (gap.min() % 2), gap.max() + 1, 2))
    lo_y = np.floor(bal.min() * 20) / 20
    ax.set_ylim(lo_y - 0.012, 1.005)
    P.light_grid(ax, "y")
    if k == 2:
        yb_ = 1 - D.BETA / 2
        P.zero_line(ax, "y", yb_, color=G.SUB, lw=0.7, zorder=4)
        ax.text(gap.max() + 0.6, yb_ + 0.006, f"β = {D.BETA:g} 门槛", ha="right", va="bottom", fontsize=7.5,
                color=G.SUB)
    cb = P.colorbar(fig, ScalarMappable(norm=norm, cmap=cmap), ax, label="资源总量 / 件",
                    ticks=np.arange(np.ceil(tot.min() / 5) * 5, tot.max() + 1, 5))
    cb.ax.tick_params(labelsize=7.5)
    handles = [G.plan_handle("main", pal), G.plan_handle("min_resource", pal), G.plan_handle("most_balanced", pal),
               Line2D([], [], ls="", marker="o", ms=5.2, mfc=cmap(norm(np.median(tot[fr]))), mec=G.INK, mew=0.9,
                      label=f"β = {D.BETA:g} 精确前沿"),
               Line2D([], [], ls="", marker="o", ms=4.2, mfc=G.INFEAS_FC, mec=G.INFEAS_EC, mew=0.5,
                      label=f"不满足 β = {D.BETA:g} 门槛")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, fontsize=7.5,
                 columnspacing=1.0, handletextpad=0.3)
    i0 = plans["main"]
    stats = {"K": k, "n_partitions": int(len(gap)), "n_feasible": int(ok.sum()), "n_front": int(len(fr)),
             "gap_range": [int(gap.min()), int(gap.max())], "tot_range": [int(tot.min()), int(tot.max())],
             "bal_range": [round(float(bal.min()), 4), round(float(bal.max()), 4)],
             "plans": {r: {"gap": int(gap[i]), "tot": int(tot[i]), "max_share": round(float(bal[i]), 4),
                           "min_share": round(float(ev.min_share[i]), 4), "feasible": bool(ok[i])}
                       for r, i in plans.items()},
             "front": [{"gap": int(gap[i]), "tot": int(tot[i]), "max_share": round(float(bal[i]), 4)} for i in fr],
             "n_lower_gap_than_main": int((gap < gap[i0]).sum()),
             "n_lower_gap_than_main_feasible": int(((gap < gap[i0]) & ok).sum()),
             "n_same_gap_as_main_feasible": int(((gap == gap[i0]) & ok).sum())}
    return fig, stats


def q4_16():
    for k in (2, 3):
        fig, stats = _objective_scatter(k, (107, 86))
        P.save(fig, "q4", f"Q4-16_目标散点与精确前沿_K{k}", stats=stats)


# ---------------------------------------------------------------------------
# Q4-17 集合直方图（精确分位）
# ---------------------------------------------------------------------------
def q4_17():
    """全部划分的缺口分布：K = 2 在上、K = 3 在下（背靠背），纵轴为占该 K 全部划分的比例；
    彩色 = 满足 β 门槛的划分（颜色同时表示缺口），斜线 = 不满足门槛；黑色阶梯线为全部划分的轮廓。"""
    fig, ax, pal = P.figure("q4", (107, 92))
    gmin = int(min(D.evaluated(k).f_gap.min() for k in (2, 3)))
    gmax = int(max(D.evaluated(k).f_gap.max() for k in (2, 3)))
    cmap = G.warm_cmap(pal)
    norm = Normalize(gmin, gmax)
    stats = {}
    ymax = 0.0
    ymax_k = {}
    for k, sgn in ((2, 1), (3, -1)):
        ev = D.evaluated(k)
        ok = B.feasible(k)
        gap = ev.f_gap.astype(int)
        P_ = len(gap)
        vals = np.arange(gap.min(), gap.max() + 1)
        n_all = np.array([(gap == v).sum() for v in vals])
        n_ok = np.array([((gap == v) & ok).sum() for v in vals])
        f_all, f_ok = 100 * n_all / P_, 100 * n_ok / P_
        ymax = max(ymax, f_all.max())
        for v, a, o in zip(vals, f_all, f_ok, strict=True):
            if o > 0:
                ax.add_patch(Rectangle((v - 0.5, 0), 1, sgn * o, fc=cmap(norm(v)), ec="white", lw=0.4, zorder=2))
            if a - o > 0:
                ax.add_patch(Rectangle((v - 0.5, sgn * o), 1, sgn * (a - o), fc=G.INFEAS_FC, ec="white", lw=0.4,
                                       zorder=2))
                ax.add_patch(Rectangle((v - 0.5, sgn * o), 1, sgn * (a - o), fc="none", ec=G.INFEAS_EC, lw=0,
                                       hatch="//////", zorder=2.1))
        ax.stairs(sgn * f_all, np.append(vals - 0.5, vals[-1] + 0.5), color=G.INK, lw=0.8, zorder=3)
        # 本文方案：金色竖线 + ◆，说明文字放在左侧空白处，细引线指向 ◆
        i0 = D.selected_index(k, "main")
        g0 = int(gap[i0])
        h0 = f_all[vals == g0][0]
        tip = sgn * (h0 + 1.3)
        ax.plot([g0, g0], [0, tip], color=pal.line["ours"], lw=1.0, zorder=4)
        G.plan_marker(ax, g0, tip, "main", pal, ms=6.5, z=6)
        lt = (gap < g0).mean()
        le = (gap <= g0).mean()
        lt_ok = int(((gap < g0) & ok).sum())
        ty = sgn * (11.5 if k == 2 else 8.0)
        ax.annotate(f"本文方案 {g0} 件\n更小者 {G.pct(lt)}，均不满足 β", xy=(g0, tip), xytext=(gmin - 0.3, ty),
                    fontsize=7.2, color=G.INK, ha="left", va="bottom" if sgn > 0 else "top", linespacing=1.3,
                    zorder=6, arrowprops=dict(arrowstyle="-", color=G.FAINT, lw=0.6, shrinkA=1.5, shrinkB=4,
                                              relpos=(0.62, 0.0) if sgn > 0 else (0.62, 1.0)))
        ymax_k[k] = f_all.max()
        mode = int(vals[np.argmax(n_all)])
        ax.text(gmax + 0.4, sgn * f_all.max() * 0.62, f"K = {k}\n{G.fint(P_)} 种划分", fontsize=8,
                ha="right", va="center", color=G.INK, linespacing=1.35)
        stats[f"K{k}"] = {"n_partitions": P_, "n_feasible": int(ok.sum()), "gap_range": [int(gap.min()), int(gap.max())],
                          "mode": mode, "mode_share_pct": round(float(100 * n_all.max() / P_), 2),
                          "median": float(np.median(gap)), "main_gap": g0,
                          "share_lower_than_main_pct": round(100 * float(lt), 3),
                          "share_le_main_pct": round(100 * float(le), 3),
                          "n_lower_than_main": int((gap < g0).sum()), "n_lower_than_main_feasible": lt_ok,
                          "n_equal_main_feasible": int(((gap == g0) & ok).sum()),
                          "feasible_min_gap": int(gap[ok].min()),
                          "hist": {int(v): int(c) for v, c in zip(vals, n_all, strict=True)},
                          "hist_feasible": {int(v): int(c) for v, c in zip(vals, n_ok, strict=True)}}
    ax.axhline(0, color=G.INK, lw=0.6, zorder=3)
    top = np.ceil((ymax_k[2] + 1.0) / 5) * 5
    bot = np.ceil((ymax_k[3] + 1.0) / 5) * 5
    ax.set_ylim(-bot - 0.6, top + 0.6)
    ticks = np.arange(-bot, top + 0.1, 5)
    ax.set_yticks(ticks, [f"{abs(t):g}" for t in ticks])
    ax.spines["left"].set_bounds(-bot, top)
    ax.set_xlim(gmin - 0.8, gmax + 0.8)
    ax.set_xticks(np.arange(gmin + gmin % 2, gmax + 1, 2))
    ax.set_xlabel("缺口 / 件")
    ax.set_ylabel("占全部划分的比例 / %")
    P.light_grid(ax, "y")
    mid = cmap(norm((gmin + gmax) / 2))
    handles = [Patch(fc=mid, ec="white", label=f"满足 β = {D.BETA:g} 门槛，颜色 = 缺口"),
               Patch(fc=G.INFEAS_FC, ec=G.INFEAS_EC, hatch="//////", lw=0.4, label="不满足门槛"),
               Line2D([], [], color=G.INK, lw=0.8, label="全部划分")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, fontsize=7.5,
                 columnspacing=1.0, handlelength=1.6)
    P.save(fig, "q4", "Q4-17_集合直方图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-18 排序组份额箱线图
# ---------------------------------------------------------------------------
VIOLIN_FC = "#E2DED7"


def q4_18():
    """每个划分先把各组工作量份额从大到小排序，再对第 k 大组在全部满足 β 门槛的划分上画小提琴 + 箱线；
    叠加本文方案、资源最省方案（不满足门槛）与最均衡方案。排序后组号的任意性不再影响比较。"""
    fig, ax, pal = P.figure("q4", (107, 76))
    pos = {2: [0.0, 1.0], 3: [2.35, 3.35, 4.35]}
    stats = {}
    for k in (2, 3):
        ev = D.evaluated(k)
        ok = B.feasible(k)
        sh = -np.sort(-ev.shares, axis=1)                    # 降序
        data = [sh[ok, j] for j in range(k)]
        for d, x in zip(data, pos[k], strict=True):          # 密度只画在取值范围内（份额有理论上下界）
            P.violin_box(ax, [d], [x], [VIOLIN_FC], [pal.line["base"]], width=0.62, box_w=0.1, bw=0.3,
                         clip=(float(d.min()), float(d.max())))
        x0, x1 = pos[k][0] - 0.45, pos[k][-1] + 0.45
        ax.plot([x0, x1], [1 / k, 1 / k], color=pal.ref, lw=0.8, zorder=1)
        xs = pos[k][-1]
        ax.plot([xs - 0.42, xs + 0.42], [D.BETA / k] * 2, color=G.SUB, lw=0.7, ls=(0, (3, 2)), zorder=5)
        for rule, i in B.plan_indices(k).items():
            for j in range(k):
                dx = {"main": 0.0, "min_resource": -0.2, "most_balanced": 0.2}[rule]
                G.plan_marker(ax, pos[k][j] + dx, sh[i, j], rule, pal, ms=6.5 if rule == "main" else 5.5,
                              z=9 if rule == "main" else 8)
        i0 = D.selected_index(k, "main")
        stats[f"K{k}"] = {"n_feasible": int(ok.sum()),
                          "median_sorted_shares": [round(float(np.median(d)), 4) for d in data],
                          "q1_q3": [[round(float(np.percentile(d, 25)), 4), round(float(np.percentile(d, 75)), 4)]
                                    for d in data],
                          "range": [[round(float(d.min()), 4), round(float(d.max()), 4)] for d in data],
                          "plans": {r: [round(float(v), 4) for v in sh[i]] for r, i in B.plan_indices(k).items()},
                          "main_rank_pct_of_largest": round(100 * float((data[0] < sh[i0, 0]).mean()), 2),
                          "beta_floor": round(D.BETA / k, 4)}
    ax.set_xticks(pos[2] + pos[3], ["最大组", "最小组", "最大组", "中间组", "最小组"])
    ax.tick_params(axis="x", length=0)
    for k in (2, 3):
        ax.text(np.mean(pos[k]), -0.115, f"K = {k}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8.5)
    ax.set_xlim(-0.6, pos[3][-1] + 0.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("组工作量份额")
    P.light_grid(ax, "y")
    handles = [G.plan_handle("main", pal), G.plan_handle("min_resource", pal), G.plan_handle("most_balanced", pal),
               Patch(fc=VIOLIN_FC, ec=pal.line["base"], lw=0.6, label="满足门槛的全部划分"),
               Line2D([], [], color=pal.ref, lw=0.8, label="均分 1/K"),
               Line2D([], [], color=G.SUB, lw=0.7, ls=(0, (3, 2)), label=f"门槛 β/K，β = {D.BETA:g}")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, fontsize=7.5,
                 columnspacing=1.0, handletextpad=0.35)
    P.save(fig, "q4", "Q4-18_排序组份额箱线图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-19 K = 3 份额三元图
# ---------------------------------------------------------------------------
_H = np.sqrt(3) / 2


def _tern(s1, s2, s3):
    """三元坐标：最大组份额 s1 → 左下顶点，次大 s2 → 右下顶点，最小 s3 → 上顶点（标准等边三角形）。"""
    return np.asarray(s2) + 0.5 * np.asarray(s3), _H * np.asarray(s3)


def q4_19():
    """份额降序后（s1 ≥ s2 ≥ s3）全部 9330 种划分落在单纯形的 1/6 区域（直角三角形：一组承担全部 — 两组各半 — 三组均分），
    图只画这一区域。点色 = 缺口（资源总量与缺口高度相关，不再用点大小重复表示）；β 门槛 s3 ≥ β/3 是水平线，
    其上方浅色三角形为满足门槛的区域。"""
    k = 3
    fig, ax, pal = P.figure("q4", (107, 80))
    ev = D.evaluated(k)
    ok = B.feasible(k)
    sh = -np.sort(-ev.shares, axis=1)
    gap = ev.f_gap.astype(int)
    x, y = _tern(sh[:, 0], sh[:, 1], sh[:, 2])
    A, M, Cc = _tern(1, 0, 0), _tern(0.5, 0.5, 0), _tern(1 / 3, 1 / 3, 1 / 3)
    b3 = D.BETA / k
    F1, F2 = _tern(1 - 2 * b3, b3, b3), _tern((1 - b3) / 2, (1 - b3) / 2, b3)
    ax.add_patch(Polygon([F1, F2, Cc], closed=True, fc=G.lighten(pal.fill["band"], 0.0), ec="none", zorder=0))
    # 网格：最小组份额（水平线）与最大组份额（斜线）
    for c in (0.1, 0.2, 0.3):
        xa, ya = _tern(1 - 2 * c, c, c)
        xb, yb = _tern((1 - c) / 2, (1 - c) / 2, c)
        ax.plot([xa, xb], [ya, yb], color=pal.grid, lw=0.6, zorder=0.5)
        ax.plot([xb, xb + 0.009], [yb, yb], color="#8C9AA2", lw=0.6, zorder=6)          # 刻度线：沿网格线方向外延
        ax.text(xb + 0.014, yb, f"{c:.1f}", ha="left", va="center", fontsize=7.5, color=G.INK)
    for c in (0.5, 0.6, 0.7, 0.8, 0.9):
        xa, ya = _tern(c, 1 - c, 0)                       # 底边（s3 = 0）
        xb, yb = _tern(c, (1 - c) / 2, (1 - c) / 2)       # 斜边（s2 = s3）
        ax.plot([xa, xb], [ya, yb], color=pal.grid, lw=0.6, zorder=0.5)
        ax.plot([xa, xa + 0.0045], [ya, ya - 0.0078], color="#8C9AA2", lw=0.6, zorder=6)
        ax.text(xa + 0.006, ya - 0.012, f"{c:.1f}", ha="center", va="top", fontsize=7.5, color=G.INK)
    ax.add_patch(Polygon([A, M, Cc], closed=True, fc="none", ec="#8C9AA2", lw=0.7, zorder=6))
    ax.plot([F1[0], F2[0]], [F1[1], F2[1]], color=G.SUB, lw=0.7, ls=(0, (3, 2)), zorder=6)
    ax.text(F1[0] - 0.012, F1[1] + 0.004, f"β = {D.BETA:g} 门槛", ha="right", va="bottom", fontsize=7.2,
            color=G.SUB, rotation=0)
    # 点
    cmap = G.warm_cmap(pal)
    norm = Normalize(gap.min(), gap.max())
    size = np.full(len(gap), 2.2)
    ax.scatter(x[~ok], y[~ok], s=size[~ok], fc=G.INFEAS_FC, ec=G.INFEAS_EC, lw=0.2, zorder=2, rasterized=True)
    order = np.argsort(-gap[ok])                          # 缺口小的画在上层
    xi, yi = x[ok][order], y[ok][order]
    ax.scatter(xi, yi, s=size[ok][order], c=gap[ok][order], cmap=cmap, norm=norm, ec="white", lw=0.15, zorder=3,
               rasterized=True)
    fr = B.front_indices(k)
    ax.scatter(x[fr], y[fr], s=22, c=gap[fr], cmap=cmap, norm=norm, ec=G.INK, lw=1.0, zorder=5)
    for rule, i in B.plan_indices(k).items():
        G.plan_marker(ax, x[i], y[i], rule, pal, ms=7.5 if rule == "main" else 6.5, z=9 if rule == "main" else 8)
    # 顶点说明与轴名
    ax.text(A[0] - 0.012, A[1], "一组承担\n全部", ha="right", va="center", fontsize=7.5, color=G.SUB,
            linespacing=1.2)
    ax.text(M[0] + 0.012, M[1] + 0.01, "两组各半", ha="left", va="bottom", fontsize=7.5, color=G.SUB)
    ax.text(Cc[0] + 0.012, Cc[1] + 0.008, "三组均分", ha="left", va="bottom", fontsize=7.5, color=G.SUB)
    ax.text(0.25, -0.05, "最大组份额", ha="center", va="top", fontsize=9)
    ax.text(0.575, 0.145, "最小组份额", ha="center", va="center", fontsize=9, rotation=90)
    ax.set_xlim(-0.085, 0.6)
    ax.set_ylim(-0.075, 0.325)
    ax.set_aspect("equal")
    ax.set_axis_off()
    cb = P.colorbar(fig, ScalarMappable(norm=norm, cmap=cmap), ax, label="缺口 / 件", shrink=0.62,
                    ticks=np.arange(gap.min(), gap.max() + 1, 3), pad=0.0)
    cb.ax.tick_params(labelsize=7.5)
    handles = [G.plan_handle("main", pal), G.plan_handle("min_resource", pal), G.plan_handle("most_balanced", pal),
               Line2D([], [], ls="", marker="o", ms=5, mfc=cmap(norm(np.median(gap[fr]))), mec=G.INK, mew=0.9,
                      label=f"β = {D.BETA:g} 精确前沿"),
               Line2D([], [], ls="", marker="o", ms=4, mfc=G.INFEAS_FC, mec=G.INFEAS_EC, mew=0.4,
                      label="不满足门槛")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, fontsize=7.5,
                 columnspacing=0.9, handletextpad=0.3)
    i0 = D.selected_index(k, "main")
    stats = {"n_partitions": int(len(gap)), "n_feasible": int(ok.sum()), "beta_floor_s3": round(b3, 4),
             "main_shares": [round(float(v), 4) for v in sh[i0]],
             "main_margin_above_floor": round(float(sh[i0, 2] - b3), 4),
             "plans": {r: [round(float(v), 4) for v in sh[i]] for r, i in B.plan_indices(k).items()},
             "share_feasible_pct": round(100 * float(ok.mean()), 2),
             "s3_max": round(float(sh[:, 2].max()), 4)}
    P.save(fig, "q4", "Q4-19_K3份额三元图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-20 共分组概率矩阵
# ---------------------------------------------------------------------------
def _cell_outline(ax, mask: np.ndarray, color, lw=1.1, z=6):
    """画出布尔矩阵 mask 中全部为真的单元格并集的外边界（行 i 对应纵坐标 i，列 j 对应横坐标 j）。"""
    n = mask.shape[0]

    def on(i, j):
        return 0 <= i < n and 0 <= j < n and mask[i, j]
    segs = []
    for i in range(n):
        for j in range(n):
            if not mask[i, j]:
                continue
            if not on(i - 1, j):
                segs.append(((j - 0.5, i - 0.5), (j + 0.5, i - 0.5)))
            if not on(i + 1, j):
                segs.append(((j - 0.5, i + 0.5), (j + 0.5, i + 0.5)))
            if not on(i, j - 1):
                segs.append(((j - 0.5, i - 0.5), (j - 0.5, i + 0.5)))
            if not on(i, j + 1):
                segs.append(((j + 0.5, i - 0.5), (j + 0.5, i + 0.5)))
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, zorder=z, capstyle="projecting"))


class _TriPatch(Patch):
    """图例用：方格的右上或左下三角。"""

    def __init__(self, which: str, color):
        super().__init__(fc=color, ec="none")
        self.which = which


class _TriHandler:
    def legend_artist(self, legend, orig, fontsize, handlebox):
        x0, y0 = handlebox.xdescent, handlebox.ydescent
        w = h = handlebox.height * 1.25
        x0 += (handlebox.width - w) / 2
        y0 -= (h - handlebox.height) / 2
        pts = ([(x0, y0 + h), (x0 + w, y0 + h), (x0 + w, y0)] if orig.which == "upper"
               else [(x0, y0 + h), (x0, y0), (x0 + w, y0)])
        frame = Rectangle((x0, y0), w, h, fc="#F3F1EE", ec="none", transform=handlebox.get_transform())
        tri = Polygon(pts, closed=True, fc=orig.get_facecolor(), ec="none", transform=handlebox.get_transform())
        handlebox.add_artist(frame)
        handlebox.add_artist(tri)
        return tri


def q4_20():
    """15 × 15 服务区：格色 = 两区在精确前沿划分（β = 0.5）中同组的比例；右上三角 K = 2（8 种前沿划分）、
    左下三角 K = 3（13 种）；行列按两者平均的层次聚类（平均连接 + 最优叶序）重排；金色框线围出本文方案中同组的格。"""
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform
    fig, ax, pal = P.figure("q4", (96, 94))
    areas = B.area_list()
    n = len(areas)
    C, same = {}, {}
    for k in (2, 3):
        L = B.area_labels(k)[B.front_indices(k)]
        C[k] = (L[:, :, None] == L[:, None, :]).mean(0)
        g = D.group_of_area(k)
        same[k] = np.array([[g[a] == g[b] for b in areas] for a in areas])
    dist = 1 - (C[2] + C[3]) / 2
    np.fill_diagonal(dist, 0)
    Z = optimal_leaf_ordering(linkage(squareform(dist, checks=False), "average"), squareform(dist, checks=False))
    o = leaves_list(Z)
    M = np.full((n, n), np.nan)
    iu = np.triu_indices(n, 1)
    il = np.tril_indices(n, -1)
    C2, C3 = C[2][np.ix_(o, o)], C[3][np.ix_(o, o)]
    M[iu] = C2[iu]
    M[il] = C3[il]
    cmap = pal.cmap_seq()
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    for i in range(n):                                    # 对角格：浅灰
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fc="#F3F1EE", ec="none", zorder=2))
    P.clean_heatmap(ax, lw=0.5)
    S2, S3 = same[2][np.ix_(o, o)], same[3][np.ix_(o, o)]
    up = np.zeros((n, n), bool)
    up[iu] = S2[iu]
    lo = np.zeros((n, n), bool)
    lo[il] = S3[il]
    _cell_outline(ax, up, pal.line["ours"], lw=1.2)
    _cell_outline(ax, lo, pal.line["ours"], lw=1.2)
    names = [areas[i] for i in o]
    ax.set_xticks(range(n), names, rotation=90, fontsize=7.5)
    ax.set_yticks(range(n), names, fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    cb = P.colorbar(fig, im, ax, label="前沿划分中同组的比例", match_axes=True, width_mm=2.6, pad=0.1,
                    ticks=[0, 0.25, 0.5, 0.75, 1.0])
    cb.ax.tick_params(labelsize=7.5)
    tri_c = cmap(0.7)
    h = [_TriPatch("upper", tri_c), _TriPatch("lower", tri_c),
         Patch(fc="none", ec=pal.line["ours"], lw=1.2, label="本文方案中同组")]
    ax.legend(handles=h, labels=["右上三角：K = 2", "左下三角：K = 3", "本文方案中同组"], loc="upper left",
              bbox_to_anchor=(0.0, -0.012), fontsize=7.5, borderaxespad=0, handlelength=1.3, ncol=3,
              columnspacing=1.6, handler_map={_TriPatch: _TriHandler()})
    stable = {k: [[names[i], names[j]] for i, j in zip(*np.nonzero(np.triu(Cm == 1.0, 1)), strict=True)
                  if not any(set((names[i], names[j])) <= set(g) for g in D.tables().nodes)]
              for k, Cm in ((2, C2), (3, C3))}
    stats = {"order": names, "n_front": {k: int(len(B.front_indices(k))) for k in (2, 3)},
             "always_together_not_supernode": stable,
             "never_together": {k: [[names[i], names[j]] for i, j in zip(*np.nonzero(np.triu(Cm == 0.0, 1)),
                                                                         strict=True)] for k, Cm in ((2, C2), (3, C3))},
             "main_same_group_mean_cooc": {k: round(float(C[k][same[k] & ~np.eye(n, dtype=bool)].mean()), 3)
                                           for k in (2, 3)},
             "main_diff_group_mean_cooc": {k: round(float(C[k][~same[k]].mean()), 3) for k in (2, 3)}}
    P.save(fig, "q4", "Q4-20_共分组概率矩阵", stats=stats)


# ---------------------------------------------------------------------------
# Q4-21 整数划分子空间图
# ---------------------------------------------------------------------------
def _signatures(k: int) -> np.ndarray:
    """每个划分的组规模签名（各组超节点数降序），(P, K)。"""
    from uavr.solvers.q4.subsets import popcount
    return -np.sort(-popcount(D.evaluated(k).masks), axis=1)


def q4_21():
    """横轴 = 组规模签名（各组所含超节点数，K = 2 共 5 种、K = 3 共 8 种），每列一个子空间：
    细竖线 = 缺口最小到最大值；外圈灰泡 = 该缺口的全部划分，内部彩色泡 = 其中满足 β 门槛的划分（面积 ∝ 占该子空间划分的比例，
    颜色 = 缺口）；列顶数字 = 子空间内划分数；标出三个方案所在的子空间。"""
    fig, ax, pal = P.figure("q4", (160, 84))
    cmap = G.warm_cmap(pal)
    gmin = int(min(D.evaluated(k).f_gap.min() for k in (2, 3)))
    gmax = int(max(D.evaluated(k).f_gap.max() for k in (2, 3)))
    norm = Normalize(gmin, gmax)
    area = lambda frac: 190.0 * frac  # noqa: E731   面积（pt²）∝ 占该子空间划分的比例
    x0, labels, stats = 0.0, [], {}
    xs_k = {}
    for k in (2, 3):
        ev = D.evaluated(k)
        ok = B.feasible(k)
        gap = ev.f_gap.astype(int)
        sig = _signatures(k)
        subs = sorted({tuple(r) for r in sig}, key=lambda t: t)[::-1]      # 规模越悬殊越靠左
        xs_k[k] = []
        rows = []
        for t in subs:
            m = np.all(sig == np.array(t), axis=1)
            g = gap[m]
            ax.plot([x0, x0], [g.min(), g.max()], color="#B8B1A6", lw=0.9, zorder=1, solid_capstyle="round")
            for v in np.unique(g):
                n_all = int((g == v).sum())
                n_ok = int(((gap == v) & m & ok).sum())
                ax.scatter(x0, v, s=area(n_all / m.sum()), fc=G.INFEAS_FC, ec=G.INFEAS_EC, lw=0.4, zorder=2)
                if n_ok:
                    ax.scatter(x0, v, s=area(n_ok / m.sum()), fc=cmap(norm(v)), ec="white", lw=0.3, zorder=3)
            ax.text(x0, g.max() + 0.9, f"{int(m.sum())}", ha="center", va="bottom", fontsize=7.2, color=G.SUB)
            labels.append("+".join(map(str, t)))
            xs_k[k].append(x0)
            rows.append({"signature": "+".join(map(str, t)), "n": int(m.sum()), "n_feasible": int((m & ok).sum()),
                         "gap_min": int(g.min()), "gap_max": int(g.max()),
                         "gap_min_feasible": int(gap[m & ok].min()) if (m & ok).any() else None,
                         "gap_median": float(np.median(g))})
            x0 += 1.0
        for rule, i in B.plan_indices(k).items():
            t = tuple(sig[i])
            xi = xs_k[k][subs.index(t)]
            dx = {"main": 0.0, "min_resource": 0.0, "most_balanced": 0.0}[rule]
            G.plan_marker(ax, xi + 0.34 + dx, gap[i], rule, pal, ms=6.5 if rule == "main" else 5.5,
                          z=9 if rule == "main" else 8)
            ax.plot([xi + 0.1, xi + 0.26], [gap[i], gap[i]], color=G.FAINT, lw=0.6, zorder=7)
        stats[f"K{k}"] = {"subspaces": rows,
                          "plans": {r: {"signature": "+".join(map(str, sig[i])), "gap": int(gap[i])}
                                    for r, i in B.plan_indices(k).items()}}
        x0 += 0.8
    ax.set_xticks([x for k in (2, 3) for x in xs_k[k]], labels, fontsize=7.8)
    ax.tick_params(axis="x", length=0)
    for k in (2, 3):
        ax.text(np.mean(xs_k[k]), -0.105, f"K = {k}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=8.5)
    ax.set_xlim(-0.7, x0 - 0.8 + 0.2)
    ax.set_ylim(gmin - 1.5, gmax + 3.0)
    ax.set_ylabel("缺口 / 件")
    ax.set_xlabel("组规模：各组所含超节点数", labelpad=19)
    P.light_grid(ax, "y")
    sz = [0.05, 0.15, 0.30]
    hs = [Line2D([], [], ls="", marker="o", ms=np.sqrt(area(f)), mfc=G.INFEAS_FC, mec=G.INFEAS_EC, mew=0.4)
          for f in sz]
    handles = [G.plan_handle("main", pal), G.plan_handle("min_resource", pal), G.plan_handle("most_balanced", pal),
               Line2D([], [], ls="", marker="o", ms=6, mfc=cmap(norm(12)), mec="white", mew=0.3),
               Line2D([], [], ls="", marker="o", ms=6, mfc=G.INFEAS_FC, mec=G.INFEAS_EC, mew=0.4)]
    lab = ["本文方案", "资源最省方案", "最均衡方案", f"满足 β = {D.BETA:g} 门槛", "全部划分"]
    leg_s = ax.legend(handles=hs, labels=[f"{int(100 * f)}%" for f in sz], title="泡面积：占该子空间划分的比例",
                      loc="lower right", bbox_to_anchor=(1.0, 0.02), fontsize=7.2, title_fontsize=7.5, ncol=3,
                      columnspacing=0.8, handletextpad=0.2, borderaxespad=0)
    ax.add_artist(leg_s)
    P.legend_top(ax, handles=handles, labels=lab, ncol=5, fontsize=7.5, columnspacing=1.1, handletextpad=0.3)
    P.save(fig, "q4", "Q4-21_整数划分子空间图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-22 前沿方案 UpSet 图
# ---------------------------------------------------------------------------
def _front_groups() -> dict[int, dict[int, int]]:
    """精确前沿（β = 0.5）划分中出现的组：组掩码 → {K: 出现次数}。"""
    out: dict[int, dict[int, int]] = {}
    for k in (2, 3):
        ev = D.evaluated(k)
        for i in B.front_indices(k):
            for m in ev.masks[i]:
                d = out.setdefault(int(m), {})
                d[k] = d.get(k, 0) + 1
    return out


def q4_22():
    """UpSet：行 = 10 个超节点，列 = 精确前沿划分中出现过的组（成员为实心点并以竖线相连），上方柱高 = 出现次数
    （深色 K = 2、浅色 K = 3）。左块为出现 2 次及以上的组，右块为本文方案的 5 个组（各出现 1 次）。"""
    tb = D.tables()
    n = tb.n
    fg = _front_groups()
    total = {m: sum(d.values()) for m, d in fg.items()}
    main_groups = [int(m) for k in (2, 3) for m in D.evaluated(k).masks[D.selected_index(k, "main")]]
    rec = sorted([m for m, c in total.items() if c >= 2], key=lambda m: (-total[m], -bin(m).count("1"), m))
    cols = rec + [m for m in main_groups if m not in rec]
    xs = list(range(len(rec))) + [len(rec) + 0.6 + j for j in range(len(cols) - len(rec))]
    fig, (bx, ax), pal = P.subplots("q4", (160, 96), 2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 2.1]})
    c2, c3 = "#8F887C", "#D6D1C8"
    for x, m in zip(xs, cols, strict=True):
        a, b = fg[m].get(2, 0), fg[m].get(3, 0)
        if a:
            bx.bar(x, a, width=0.62, color=c2, ec="white", lw=0.4, zorder=2)
        if b:
            bx.bar(x, b, bottom=a, width=0.62, color=c3, ec="white", lw=0.4, zorder=2)
        bx.text(x, a + b + 0.12, f"{a + b}", ha="center", va="bottom", fontsize=7.5, color=G.INK)
        if m in main_groups:
            G.plan_marker(bx, x, a + b + 1.45, "main", pal, ms=5.5, z=6)
    bx.set_ylim(0, max(total[m] for m in cols) + 1.6)
    bx.set_yticks(range(0, max(total[m] for m in cols) + 1, 1))
    bx.set_ylabel("出现次数")
    P.light_grid(bx, "y")
    bx.spines["bottom"].set_visible(False)
    bx.tick_params(axis="x", length=0, labelbottom=False)
    # 矩阵：行 = 超节点（按编号），隔行浅底便于对行
    order = list(range(n))
    for r in range(n):
        if r % 2 == 0:
            ax.axhspan(r - 0.5, r + 0.5, fc="#F6F4F1", ec="none", zorder=0)
    for x, m in zip(xs, cols, strict=True):
        mem = [r for r, i in enumerate(order) if m >> i & 1]
        ax.scatter([x] * n, range(n), s=26, fc="#E4E0D9", ec="none", zorder=2)
        ax.scatter([x] * len(mem), mem, s=30, fc=G.INK, ec="none", zorder=4)
        if len(mem) > 1:
            ax.plot([x, x], [min(mem), max(mem)], color=G.INK, lw=1.4, zorder=3)
    ax.set_yticks(range(n), [G.node_label(i) for i in order], fontsize=7.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    # 两块的说明
    ax.text(np.mean(xs[:len(rec)]), n - 0.1, "前沿中出现 2 次及以上的组", ha="center", va="top", fontsize=7.8,
            color=G.SUB)
    ax.text(np.mean(xs[len(rec):]), n - 0.1, "本文方案的组", ha="center", va="top", fontsize=7.8, color=G.SUB)
    sep = (xs[len(rec) - 1] + xs[len(rec)]) / 2
    for a_ in (ax, bx):
        a_.axvline(sep, color="#D9D4CC", lw=0.6, ls=(0, (3, 2)), zorder=1)
    handles = [Patch(fc=c2, ec="white", label="K = 2 前沿划分"), Patch(fc=c3, ec="white", label="K = 3 前沿划分"),
               Line2D([], [], ls="", marker="o", ms=5, mfc=G.INK, mec="none", label="组内超节点"),
               G.plan_handle("main", pal, ms=5.5)]
    P.legend_top(bx, handles=handles, labels=[h.get_label() for h in handles], ncol=4, fontsize=7.5,
                 columnspacing=1.4, handletextpad=0.4)
    stats = {"n_front": {k: int(len(B.front_indices(k))) for k in (2, 3)}, "n_distinct_groups": len(fg),
             "n_groups_once": int(sum(1 for c in total.values() if c == 1)),
             "recurring": [{"areas": tb.areas_of(m), "count": total[m], "by_K": fg[m]} for m in rec],
             "main_groups": [{"areas": tb.areas_of(m), "count": total[m]} for m in main_groups]}
    P.save(fig, "q4", "Q4-22_前沿方案UpSet图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-23 前沿划分格
# ---------------------------------------------------------------------------
def _refines(fine, coarse) -> bool:
    """fine 的每一组都包含在 coarse 的某一组里。"""
    return all(any((int(f) & ~int(c)) == 0 for c in coarse) for f in fine)


def _lattice_data():
    ev2, ev3 = D.evaluated(2), D.evaluated(3)
    F2, F3 = B.front_indices(2), B.front_indices(3)
    edges = [(int(i), int(j)) for i in F2 for j in F3 if _refines(ev3.masks[j], ev2.masks[i])]
    i2, i3 = D.selected_index(2, "main"), D.selected_index(3, "main")
    ok3, ok2 = B.feasible(3), B.feasible(2)
    # 本文 K = 2 方案的全部细化（拆一组为二）中满足门槛的最优者
    refs = [j for j in range(len(ev3.masks)) if ok3[j] and _refines(ev3.masks[j], ev2.masks[i2])]
    best_ref = min(refs, key=lambda j: (ev3.f_gap[j], ev3.f_tot[j], ev3.f_bal[j]))
    # 本文 K = 3 方案的全部合并（两组并一组）中满足门槛的最优者
    row = [int(m) for m in ev3.masks[i3]]
    coars = []
    for a in range(3):
        for b in range(a + 1, 3):
            coars.append(B.index_of_masks(2, [row[a] | row[b]] + [row[c] for c in range(3) if c not in (a, b)]))
    coars_ok = [c for c in coars if ok2[c]]
    best_coar = min(coars_ok, key=lambda c: (ev2.f_gap[c], ev2.f_tot[c], ev2.f_bal[c]))
    return F2, F3, edges, int(best_ref), int(best_coar), coars


def q4_23():
    """前沿划分格：三层依次为 K = 1（不分组）、K = 2 与 K = 3 的精确前沿划分（β = 0.5），横轴 = 缺口，点色 = 最大组份额；
    实线 = 细化关系（下层划分由上层某一组一拆为二得到）；虚线 = 本文 K = 2 方案的最优细化与本文 K = 3 方案的最优合并
    （均不在前沿上），用以回答"K = 3 的最优是否是 K = 2 最优的细化"。"""
    fig, ax, pal = P.figure("q4", (160, 78))
    ev = {2: D.evaluated(2), 3: D.evaluated(3)}
    F2, F3, edges, best_ref, best_coar, coars = _lattice_data()
    cmap = pal.cmap_seq()
    norm = Normalize(0.3, 1.0)
    pos = {}
    ylay = {1: 0.0, 2: 1.0, 3: 2.0}
    ghost_ids = {(3, best_ref), (2, best_coar)}
    for k, F in ((2, F2), (3, F3)):
        members = [int(i) for i in F] + [i for kk, i in ghost_ids if kk == k and i not in F]
        g = ev[k].f_gap[members].astype(int)
        for v in np.unique(g):
            idx = [i for i, gg in zip(members, g, strict=True) if gg == v]
            idx.sort(key=lambda i: ((k, i) in ghost_ids, ev[k].f_bal[i]))          # 虚结点排在最下
            offs = (np.arange(len(idx)) - (len(idx) - 1) / 2) * 0.22
            for i, o in zip(idx, offs, strict=True):
                pos[(k, i)] = (float(v), ylay[k] + o)
    pos[(1, 0)] = (0.0, ylay[1])
    g_ref = int(ev[3].f_gap[best_ref])
    g_coar = int(ev[2].f_gap[best_coar])
    ghost = {key: pos.pop(key) for key in ghost_ids}
    # 边
    for i in F2:
        (x1, y1), (x0, y0) = pos[(2, int(i))], pos[(1, 0)]
        ax.plot([x0, x1], [y0, y1], color="#E1DDD6", lw=0.6, zorder=1)
    for i, j in edges:
        (x0, y0), (x1, y1) = pos[(2, i)], pos[(3, j)]
        ax.plot([x0, x1], [y0, y1], color=G.SUB, lw=1.0, zorder=2)
    i2, i3 = D.selected_index(2, "main"), D.selected_index(3, "main")
    for a, b in (((2, i2), (3, best_ref)), ((2, best_coar), (3, i3))):
        pa = pos.get(a, ghost.get(a))
        pb = pos.get(b, ghost.get(b))
        ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color=pal.line["ours"], lw=1.0, ls=(0, (3, 2)), zorder=2)
    # 结点
    for (k, i), (x, y) in pos.items():
        if k == 1:
            ax.scatter(x, y, s=70, c=[cmap(norm(1.0))], ec=G.INK, lw=0.8, zorder=5)
            continue
        b = ev[k].f_bal[i]
        rule = "main" if i == D.selected_index(k, "main") else "most_balanced" if i == D.selected_index(
            k, "most_balanced") else None
        if rule:
            G.plan_marker(ax, x, y, rule, pal, ms=8 if rule == "main" else 6.8, z=8)
        else:
            ax.scatter(x, y, s=46, c=[cmap(norm(b))], ec=G.INK, lw=0.8, zorder=5)
    for (k, i), (x, y) in ghost.items():
        ax.scatter(x, y, s=46, c=[cmap(norm(ev[k].f_bal[i]))], ec=pal.line["ours"], lw=0.9, ls=(0, (2, 1.2)),
                   zorder=5)
    ax.set_yticks([0, 1, 2], ["K = 1：不分组", "K = 2", "K = 3"])
    ax.set_ylim(2.55, -0.45)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xmax = max(x for x, _ in list(pos.values()) + list(ghost.values()))
    ax.set_xlim(-0.8, xmax + 0.8)
    ax.set_xticks(np.arange(0, xmax + 1, 2))
    ax.set_xlabel("缺口 / 件")
    P.light_grid(ax, "x")
    cb = P.colorbar(fig, ScalarMappable(norm=norm, cmap=cmap), ax, label="最大组工作量份额", shrink=0.9,
                    ticks=[0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=7.5)
    handles = [G.plan_handle("main", pal), G.plan_handle("most_balanced", pal),
               Line2D([], [], ls="", marker="o", ms=6, mfc=cmap(norm(0.6)), mec=G.INK, mew=0.8,
                      label=f"β = {D.BETA:g} 精确前沿划分"),
               Line2D([], [], color=G.SUB, lw=1.0, label="细化：一组拆成两组"),
               Line2D([], [], ls=(0, (3, 2)), color=pal.line["ours"], lw=1.0, marker="o", ms=6,
                      mfc=cmap(norm(0.6)), mec=pal.line["ours"], mew=0.9, label="本文方案的最优细化 / 合并")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, fontsize=7.5,
                 columnspacing=1.2, handletextpad=0.4, handlelength=2.2)
    tb = D.tables()
    stats = {"n_front": {"2": int(len(F2)), "3": int(len(F3))},
             "refinement_edges": [{"K2": " | ".join(",".join(g) for g in D.describe(2, i)), "K2_gap": int(ev[2].f_gap[i]),
                                   "K3": " | ".join(",".join(g) for g in D.describe(3, j)), "K3_gap": int(ev[3].f_gap[j])}
                                  for i, j in edges],
             "main3_refines_main2": bool(_refines(ev[3].masks[i3], ev[2].masks[i2])),
             "best_refinement_of_main2": {"gap": g_ref, "tot": int(ev[3].f_tot[best_ref]),
                                          "groups": D.describe(3, best_ref)},
             "coarsenings_of_main3": [{"gap": int(ev[2].f_gap[c]), "feasible": bool(B.feasible(2)[c]),
                                       "groups": D.describe(2, c)} for c in coars],
             "best_feasible_coarsening_of_main3": {"gap": g_coar, "groups": D.describe(2, best_coar)},
             "n_supernodes": tb.n}
    P.save(fig, "q4", "Q4-23_前沿划分格", stats=stats)


# ---------------------------------------------------------------------------
# Q4-24 计算规模图
# ---------------------------------------------------------------------------
def q4_24():
    """第二类 Stirling 数 S(n, K)（n 个超节点分成 K 个非空组的划分数）随 n 的增长（对数纵轴）；
    标出本题 n = 10（511、9330 种与实测枚举用时）与不合并超节点时的 n = 15；
    水平虚线 = 按本题实测的评价速度（K = 3：9330 种 / 实测用时）1 s、1 min、1 h 内可评价的划分数。"""
    fig, ax, pal = P.figure("q4", (107, 80))
    st = B.stirling_table(28)
    tm = D.summary()["timing_s"]
    n0 = D.tables().n
    n_areas = len(B.area_list())
    col = G.INK
    for k, ls, lw in ((2, "-", 1.3), (3, (0, (4, 2.2)), 1.3), (4, (0, (1.2, 1.6)), 1.1)):
        ax.plot(st.n, st[f"K{k}"], color=col if k < 4 else G.SUB, ls=ls, lw=lw, zorder=3)
        xe = st.n.iloc[-1]
        ax.text(xe + 0.3, st[f"K{k}"].iloc[-1], f"K = {k}", ha="left", va="center", fontsize=7.5,
                color=col if k < 4 else G.SUB)
    rate = float(st.loc[st.n == n0, "K3"].iloc[0]) / float(tm["enumerate_K3_s"])
    for sec, lab in ((1, "1 s"), (60, "1 min"), (3600, "1 h")):
        v = rate * sec
        ax.plot([1.5, st.n.iloc[-1]], [v, v], color=pal.ref, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.text(2.2, v * 1.25, lab, ha="left", va="bottom", fontsize=7.2, color=G.SUB)
    ax.axvline(n0, color=pal.line["ours"], lw=0.8, zorder=2)
    for k in (2, 3):
        v = float(st.loc[st.n == n0, f"K{k}"].iloc[0])
        G.plan_marker(ax, n0, v, "main", pal, ms=6.5, z=8)
        t = float(tm[f"enumerate_K{k}_s"]) * 1000
        if k == 3:        # 左上方空白处（各曲线在 n < 10 时都低于此处）
            ax.text(n0 - 0.4, v * 3.2, f"{G.fint(v)} 种，{t:.1f} ms", ha="right", va="bottom", fontsize=7.5,
                    color=G.INK)
        else:             # 右下方空白处
            ax.text(n0 + 0.5, v / 2.6, f"{G.fint(v)} 种，{t:.1f} ms", ha="left", va="top", fontsize=7.5,
                    color=G.INK)
        v15 = float(st.loc[st.n == n_areas, f"K{k}"].iloc[0])
        ax.plot(n_areas, v15, ls="", marker="o", ms=5, mfc="white", mec=G.INK, mew=0.9, zorder=8)
        ax.text(n_areas + 0.45, v15 / 1.9, G.fint(v15), ha="left", va="top", fontsize=7.0, color=G.SUB)
    ax.set_yscale("log")
    ax.set_xlim(1.5, st.n.iloc[-1] + 2.6)
    ax.set_ylim(1, 1e16)
    ax.set_xticks([2, 5, 10, 15, 20, 25])
    ax.set_yticks([1, 1e3, 1e6, 1e9, 1e12, 1e15])
    ax.spines["bottom"].set_bounds(2, st.n.iloc[-1])
    ax.set_xlabel("超节点数 n")
    ax.set_ylabel("划分数 S(n, K)")
    P.light_grid(ax, "y")
    handles = [G.plan_handle("main", pal, ms=6, label=f"本题 n = {n0}"),
               Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=G.INK, mew=0.9,
                      label=f"不合并超节点：n = {n_areas}"),
               Line2D([], [], color=pal.ref, lw=0.7, ls=(0, (3, 2)), label="按实测速度可评价的划分数")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=2, fontsize=7.5,
                 columnspacing=1.0, handletextpad=0.4)
    cross = {}
    for k in (2, 3, 4):
        for sec, lab in ((1, "1s"), (60, "1min"), (3600, "1h")):
            over = st[st[f"K{k}"] > rate * sec]
            cross[f"K{k}_{lab}"] = int(over.n.iloc[0]) if len(over) else None
    stats = {"n": n0, "S_n_2": int(st.loc[st.n == n0, "K2"].iloc[0]), "S_n_3": int(st.loc[st.n == n0, "K3"].iloc[0]),
             "S_15_2": int(st.loc[st.n == n_areas, "K2"].iloc[0]), "S_15_3": int(st.loc[st.n == n_areas, "K3"].iloc[0]),
             "enum_time_ms": {k: round(1000 * float(tm[f"enumerate_K{k}_s"]), 2) for k in (2, 3)},
             "rate_per_s": round(rate), "first_n_exceeding": cross}
    P.save(fig, "q4", "Q4-24_计算规模图", stats=stats)


FIGS = [("Q4-16", q4_16), ("Q4-17", q4_17), ("Q4-18", q4_18), ("Q4-19", q4_19), ("Q4-20", q4_20), ("Q4-21", q4_21), ("Q4-22", q4_22), ("Q4-23", q4_23), ("Q4-24", q4_24)]
