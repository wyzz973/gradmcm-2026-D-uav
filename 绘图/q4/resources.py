"""问题四 B 组：资源配置与缺口（Q4-06 ~ Q4-09）。"""
from __future__ import annotations

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import plot as P
from q4 import calc_a as CA
from q4 import data as D
from q4 import draw_a as DA


def _rows_y(blocks=DA.RES_BLOCKS, gap=0.55):
    """资源类自上而下的行位置（三块之间留空）。返回 {资源: y} 与块边界。"""
    y, out, bounds = 0.0, {}, []
    for _, rs in blocks:
        top = y
        for r in rs:
            out[r] = y
            y -= 1.0
        bounds.append((top + 0.5, y + 0.5))
        y -= gap
    return out, bounds


# ---------------------------------------------------------------------------
# Q4-06 需求—库存哑铃图
# ---------------------------------------------------------------------------
def q4_06():
    """行 = 8 类资源（运输机、电池、中继三块），竖线 = 库存，实心 = K = 2 各组需求之和，空心 = K = 3；
    需求超出库存的部分画成斜线条（缺口），需求低于库存时为灰色点线（闲置）。颜色色相 = 机型，明度区分运输机与电池。"""
    fig, ax, pal = P.figure("q4", (107, 100))
    col = DA.res_colors(pal)
    cmp = CA.compare_k()
    tb = D.tables()
    stock = {r: int(v) for r, v in zip(D.RES, tb.stock, strict=True)}
    Y, bounds = _rows_y()
    off = {2: 0.2, 3: -0.2}
    hatch = pal.extra["hatches"]["shortage"]
    for r in D.RES:
        y = Y[r]
        ax.plot([stock[r], stock[r]], [y - 0.36, y + 0.36], color=DA.STOCK_C, lw=1.5, solid_capstyle="butt", zorder=4)
        for k in (2, 3):
            need = int(cmp.loc[k, f"need_{r}"])
            yy = y + off[k]
            if need > stock[r]:
                ax.add_patch(Rectangle((stock[r], yy - 0.075), need - stock[r], 0.15, fc="white", ec=DA.INK, lw=0.5,
                                       hatch=hatch, zorder=2))
                ax.text(need + 0.28, yy + (0.03 if k == 2 else -0.03), f"缺 {need - stock[r]}", ha="left",
                        va="center", fontsize=6.8, color="#3A3A3A")
            elif need < stock[r]:
                ax.plot([need, stock[r]], [yy, yy], color="#A39B90", lw=0.9, ls=(0, (1.5, 1.5)), zorder=1.5)
            fc, ec = col[r]
            ax.plot(need, yy, ls="", marker=DA.RES_MARK[r], ms=5.6, mfc=fc if k == 2 else "white", mec=ec, mew=0.95,
                    zorder=5)
    for top, _bot in bounds[1:]:
        ax.axhline(top + 0.275, color="#E4E0DA", lw=0.6, zorder=0)
    ax.set_yticks([Y[r] for r in D.RES], [D.RES_SHORT[r] for r in D.RES])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    xmax = int(max(cmp.loc[k, f"need_{r}"] for k in (2, 3) for r in D.RES))
    ax.set_xlim(-0.2, xmax + 1.6)
    ax.set_xticks(range(0, xmax + 1, 1))
    ax.spines["bottom"].set_bounds(0, xmax)
    ax.set_ylim(bounds[-1][1] - 0.25, 0.62)
    ax.set_xlabel("数量 / 架或组")
    ax.grid(axis="x", color="#EEEBE7", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    g = "#6B6B6B"
    handles = [Line2D([], [], color=DA.STOCK_C, lw=1.5),
               Line2D([], [], ls="", marker="o", ms=5.6, mfc="#BDB6AC", mec=g, mew=0.95),
               Line2D([], [], ls="", marker="o", ms=5.6, mfc="white", mec=g, mew=0.95),
               Patch(fc="white", ec=DA.INK, lw=0.5, hatch=hatch),
               Line2D([], [], color="#A39B90", lw=0.9, ls=(0, (1.5, 1.5)))]
    labels = ["库存", f"K = 2 需求合计（缺 {int(cmp.loc[2, 'gap_total'])} 件）",
              f"K = 3 需求合计（缺 {int(cmp.loc[3, 'gap_total'])} 件）", "缺口", "闲置"]
    handles = [handles[1], handles[2], handles[0], handles[3], handles[4]]
    labels = [labels[1], labels[2], labels[0], labels[3], labels[4]]
    P.legend_fig(fig, handles, labels, ncol=5 if False else 3, fontsize=7.5, handlelength=1.6, columnspacing=1.2)
    stats = {"stock": stock, "need": {k: {r: int(cmp.loc[k, f"need_{r}"]) for r in D.RES} for k in (2, 3)},
             "gap": {k: {r: int(cmp.loc[k, f"gap_{r}"]) for r in D.RES} for k in (2, 3)},
             "gap_total": {k: int(cmp.loc[k, "gap_total"]) for k in (2, 3)},
             "need_total": {k: int(cmp.loc[k, "need_total"]) for k in (2, 3)},
             "idle": {k: {r: int(cmp.loc[k, f"idle_{r}"]) for r in D.RES} for k in (2, 3)}}
    P.save(fig, "q4", "Q4-06_需求库存哑铃图", stats=stats)




# ---------------------------------------------------------------------------
# Q4-07 各组配置堆叠条
# ---------------------------------------------------------------------------
def q4_07():
    """左半 K = 2、右半 K = 3：每类资源一根条，按组堆叠（组色），格内数字为该组所需数量；
    横线 = 库存，白点 = 不分组时的联合需求，超出库存的部分加斜线（缺口）。"""
    fig, ax, pal = P.figure("q4", (160, 74))
    tb = D.tables()
    stock = {r: int(v) for r, v in zip(D.RES, tb.stock, strict=True)}
    joint = {r: int(v) for r, v in zip(D.RES, tb.joint, strict=True)}
    hatch = pal.extra["hatches"]["shortage"]
    bw, half_gap = 0.66, 1.3
    tick = {"UA": "A", "UB": "B", "UC": "C", "BA": "A", "BB": "B", "BC": "C", "R": "机体", "M": "能源"}
    xs, xt, xl, blocks = {}, [], [], []
    x = 0.0
    for k in (2, 3):
        for bname, rs in DA.RES_BLOCKS:
            x_first = x
            for r in rs:
                xs[(k, r)] = x
                xt.append(x)
                xl.append(tick[r])
                x += 1.0
            blocks.append((0.5 * (x_first + x - 1.0), bname))
            x += 0.3
        x += half_gap - 0.3
    cfg = {}
    for k in (2, 3):
        ms = CA.masks(k)
        for r in D.RES:
            x0 = xs[(k, r)]
            bottom = 0
            for g, m in enumerate(ms, 1):
                v = CA.group_need(m)[r]
                if v <= 0:
                    continue
                ax.add_patch(Rectangle((x0 - bw / 2, bottom), bw, v, fc=DA.gfill(pal, g), ec="white", lw=0.8,
                                       zorder=2))
                yl = bottom + v / 2
                if abs(yl - stock[r]) < 0.3 and bottom < stock[r] < bottom + v:     # 数字不压库存线
                    yl = 0.5 * (bottom + stock[r]) if stock[r] - bottom >= bottom + v - stock[r] else \
                        0.5 * (stock[r] + bottom + v)
                ax.text(x0, yl, f"{v}", ha="center", va="center", fontsize=7, zorder=5,
                        color="#2F2F2F", path_effects=[pe.withStroke(linewidth=1.8, foreground=DA.gfill(pal, g))])
                bottom += v
            cfg[(k, r)] = bottom
            if bottom > stock[r]:
                ax.add_patch(Rectangle((x0 - bw / 2, stock[r]), bw, bottom - stock[r], fc="none", ec="none",
                                       hatch=hatch, lw=0, zorder=3))
            ax.plot([x0 - bw / 2 - 0.1, x0 + bw / 2 + 0.1], [stock[r], stock[r]], color=DA.STOCK_C, lw=1.3,
                    solid_capstyle="butt", zorder=4)
            ax.plot(x0 + bw / 2 + 0.1, joint[r], ls="", marker="o", ms=3.6, mfc="white", mec=DA.STOCK_C, mew=0.8,
                    zorder=6)
    cmp = CA.compare_k()
    ymax = max(cfg.values())
    for k in (2, 3):
        xk = [xs[(k, r)] for r in D.RES]
        ax.text(0.5 * (min(xk) + max(xk)), ymax + 0.9, f"K = {k}　资源 {int(cmp.loc[k, 'need_total'])} 件，"
                f"缺口 {int(cmp.loc[k, 'gap_total'])} 件", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xt, xl)
    ax.tick_params(axis="x", length=0, labelsize=7.5, pad=2)
    for xb, bname in blocks:                                   # 第二层横轴标签：资源大类
        ax.annotate(bname, (xb, 0), xycoords=("data", "axes fraction"), xytext=(0, -15), textcoords="offset points",
                    ha="center", va="top", fontsize=7.5)
    ax.set_xlim(min(xt) - 0.6, max(xt) + 0.75)
    ax.set_ylim(0, ymax + 1.9)
    ax.set_yticks(range(0, int(ymax) + 1, 2))
    ax.spines["left"].set_bounds(0, ymax)
    ax.set_ylabel("数量 / 架或组")
    P.light_grid(ax, "y")
    handles = [Patch(fc=DA.gfill(pal, g), ec="white", lw=0.5) for g in (1, 2, 3)]
    labels = [DA.gname(g) for g in (1, 2, 3)]
    handles += [Line2D([], [], color=DA.STOCK_C, lw=1.3),
                Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec=DA.STOCK_C, mew=0.8),
                Patch(fc="white", ec=DA.INK, lw=0.5, hatch=hatch)]
    labels += ["库存", "不分组需求", "缺口"]
    P.legend_fig(fig, handles, labels, ncol=6, fontsize=7.5, handlelength=1.5, columnspacing=1.3)
    stats = {"config": {k: [CA.group_need(m) for m in CA.masks(k)] for k in (2, 3)},
             "sum": {f"K{k}-{r}": int(cfg[(k, r)]) for k in (2, 3) for r in D.RES}, "stock": stock, "joint": joint,
             "need_total": {k: int(cmp.loc[k, "need_total"]) for k in (2, 3)},
             "gap_total": {k: int(cmp.loc[k, "gap_total"]) for k in (2, 3)}}
    P.save(fig, "q4", "Q4-07_各组配置堆叠条", stats=stats)




# ---------------------------------------------------------------------------
# Q4-08 K = 2 与 K = 3 斜率图
# ---------------------------------------------------------------------------
def _slope_axes(ax):
    ax.set_xlim(-0.55, 1.55)
    ax.set_xticks([0, 1], ["K = 2", "K = 3"])
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)


def q4_08a():
    """资源规模斜率图：各组需求合计、冗余（相对不分组）、缺口从 K = 2 到 K = 3 的变化；虚线为不分组时的联合需求。"""
    fig, ax, pal = P.figure("q4", (78, 72))
    cmp = CA.compare_k()
    joint = int(cmp.loc[2, "joint_total"])
    rows = [("资源合计", "need_total", "#5B544C", "o"), ("冗余", "redundancy_total", "#A39B90", "s"),
            ("缺口", "gap_total", pal.line["pos"], "D")]
    for nm, key, c, mk in rows:
        v = [int(cmp.loc[2, key]), int(cmp.loc[3, key])]
        ax.plot([0, 1], v, color=c, lw=1.4, zorder=3)
        ax.plot([0, 1], v, ls="", marker=mk, ms=5.2, mfc=c, mec="white", mew=0.7, zorder=4)
        ax.text(-0.09, v[0], f"{v[0]}", ha="right", va="center", fontsize=7.5, color=c)
        ax.text(1.09, v[1], f"{v[1]}  {nm}", ha="left", va="center", fontsize=7.5, color=c)
    ax.axhline(joint, color=DA.STOCK_C, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax.text(0.5, joint + 0.8, f"不分组需求 {joint}", ha="center", va="bottom", fontsize=7, color="#555555")
    _slope_axes(ax)
    top = int(cmp.need_total.max())
    ax.set_ylim(0, top + 5)
    ax.set_yticks(range(0, top + 5, 10))
    ax.spines["left"].set_bounds(0, 40)
    ax.set_ylabel("件数 / 件")
    stats = {nm: [int(cmp.loc[2, key]), int(cmp.loc[3, key])] for nm, key, _, _ in rows}
    stats["joint_total"] = joint
    stats["stock_total"] = int(cmp.loc[2, "stock_total"])
    P.save(fig, "q4", "Q4-08a_资源规模斜率图", stats=stats)


def _spread(vals, gap):
    """标签纵向错开：保持顺序，相邻至少相差 gap（数据单位），整体尽量贴近原值。"""
    order = np.argsort(vals)
    out = np.asarray(vals, float).copy()
    ys = out[order]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = (np.asarray(vals, float)[order] - ys).mean()
    ys += shift
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    out[order] = ys
    return out


def q4_08b():
    """工作量份额斜率图：各组工作量份额（点色 = 组），灰线连接最大组与最小组；
    虚线为均衡门槛 β/K（每组份额下限），点线为平均份额 1/K。"""
    fig, ax, pal = P.figure("q4", (78, 72))
    sh = {k: CA.shares(k) for k in (2, 3)}
    X0 = {2: 0.0, 3: 1.0}
    pos = {}
    for k in (2, 3):                                            # 相距很近的点左右错开
        v = np.asarray(sh[k])
        dx = np.zeros(len(v))
        order = np.argsort(v)
        for a, b in zip(order[:-1], order[1:], strict=True):
            if v[b] - v[a] < 0.04:
                dx[a], dx[b] = 0.07, -0.07
        pos[k] = [(X0[k] + d, float(val)) for d, val in zip(dx, v, strict=True)]
    for fn in (np.argmax, np.argmin):
        a, b = pos[2][int(fn(sh[2]))], pos[3][int(fn(sh[3]))]
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#8C857B", lw=1.1, zorder=2)
    for k in (2, 3):
        x = X0[k]
        thr = D.BETA / k
        ax.plot([x - 0.3, x + 0.3], [thr, thr], color="#5B544C", lw=0.9, ls=(0, (3, 2)), zorder=1)
        ax.text(x, thr - 0.018, f"β/K = {thr:.3f}", ha="center", va="top", fontsize=6.8, color="#5B544C")
        ax.plot([x - 0.3, x + 0.3], [1 / k, 1 / k], color="#9A958C", lw=0.9, ls=(0, (1, 1.5)), zorder=1)
        ax.text(x, 1 / k + 0.015, f"1/K = {1 / k:.3f}", ha="center", va="bottom", fontsize=6.8, color="#6B6B6B")
        for g, (px, py) in enumerate(pos[k], 1):
            ax.plot(px, py, ls="", marker="o", ms=6.0, mfc=DA.gfill(pal, g), mec=DA.gline(pal, g), mew=0.9, zorder=4)
        ly = _spread([py for _, py in pos[k]], 0.034)
        for (_px, py), yy in zip(pos[k], ly, strict=True):
            if k == 2:
                ax.text(x - 0.36, yy, f"{py:.3f}", ha="right", va="center", fontsize=7.5)
            else:
                ax.text(x + 0.36, yy, f"{py:.3f}", ha="left", va="center", fontsize=7.5)
    _slope_axes(ax)
    ax.set_xlim(-0.8, 1.8)
    ax.set_ylim(0, 0.8)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.set_ylabel("工作量份额")
    handles = [Line2D([], [], ls="", marker="o", ms=5.5, mfc=DA.gfill(pal, g), mec=DA.gline(pal, g), mew=0.9)
               for g in (1, 2, 3)]
    P.legend_top(ax, handles=handles, labels=[DA.gname(g) for g in (1, 2, 3)], ncol=3, center=True)
    stats = {"shares": {k: [round(v, 4) for v in sh[k]] for k in (2, 3)},
             "threshold": {k: D.BETA / k for k in (2, 3)},
             "margin_over_threshold": {k: round(min(sh[k]) - D.BETA / k, 4) for k in (2, 3)}}
    P.save(fig, "q4", "Q4-08b_工作量份额斜率图", stats=stats)




# ---------------------------------------------------------------------------
# Q4-09 组内单位指派甘特图
# ---------------------------------------------------------------------------
def _unit_gantt(k: int, name: str, size):
    """每行一个具体单位（运输机、电池、中继机、能源组件），按组分块；条 = 占用区间：实心为飞行，
    斜线为电池 / 能源组件充电或中继机周转；浅红底的行为超出库存的缺口单位，条内写所执行的架次。"""
    ua = D.table("q4_unit_assignment.csv")
    ua = ua[ua.K == k]
    fig, ax, pal = P.figure("q4", size)
    col = DA.res_colors(pal)
    rows = []                                          # (组, 资源, 单位)
    for g in sorted(ua.group.unique()):
        sub = ua[ua.group == g]
        for r in D.RES:
            units = list(dict.fromkeys(sub[sub.res == r].unit_id))
            rows += [(g, r, u) for u in units]
    y, ypos, heads, seps = 0.0, {}, [], []
    cur_g = None
    for g, r, u in rows:
        if g != cur_g:
            if cur_g is not None:
                seps.append(y + 0.35)
                y -= 0.5
            heads.append((g, y))
            y -= 1.15
            cur_g = g
        ypos[(g, r, u)] = y
        y -= 1.0
    tmax = float(ua.busy_until_s.max())
    band = pal.fill["band"]
    for (g, r, u), yy in ypos.items():
        short = "缺" in str(u)
        if short:
            ax.axhspan(yy - 0.5, yy + 0.5, color=band, lw=0, zorder=0.5)
        fc, ec = col[r]
        for t in ua[(ua.group == g) & (ua.res == r) & (ua.unit_id == u)].itertuples():
            P.gantt_bar(ax, yy, t.start_s, t.return_s, fc=fc, ec="white", lw=0.4, zorder=3)
            if t.busy_until_s > t.return_s + 1e-6:
                P.gantt_bar(ax, yy, t.return_s, t.busy_until_s, fc="white", ec=fc, lw=0.5,
                            hatch=pal.extra["hatches"]["charge"], zorder=2.9)
            if short:
                ax.text(0.5 * (t.start_s + t.return_s), yy, t.task_id.replace("Q3-", ""), ha="center", va="center",
                        fontsize=6.3, zorder=4, color="#2F2F2F")
    labels = {}
    for (_g, _r, u), yy in ypos.items():
        labels[yy] = f"缺 {str(u).split('缺')[1]}" if "缺" in str(u) else str(u)
    ax.set_yticks(list(labels), list(labels.values()))
    ax.tick_params(axis="y", length=0, labelsize=6.8, pad=2)
    for g, yy in heads:
        ax.text(0, yy + 0.05, f"{DA.gname(g)}（{len(D.groups(k)[g - 1])} 个服务区）", ha="left", va="center",
                fontsize=7.8, color="#2F2F2F", transform=ax.get_yaxis_transform())
    for yy in seps:
        ax.axhline(yy, color="#CFC8BE", lw=0.6, zorder=0.6)
    ax.set_ylim(y + 0.4, 0.75)
    ax.set_xlim(0, np.ceil(tmax / 500) * 500)
    ax.set_xlabel("时刻 / s")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#EEEBE7", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    order = ["UA", "UB", "UC", "R", "BA", "BB", "BC", "M"]
    handles = [Patch(fc=col[r][0], ec="white", lw=0.4) for r in order]
    labs = [D.RES_SHORT[r] for r in order]
    handles = handles[:4] + [Patch(fc="white", ec="#8C857B", lw=0.5, hatch=pal.extra["hatches"]["charge"])] + \
        handles[4:] + [Patch(fc=band, ec="none")]
    labs = labs[:4] + ["充电或周转"] + labs[4:] + ["缺口单位"]
    P.legend_fig(fig, handles, labs, ncol=5, fontsize=7.5, handlelength=1.5, columnspacing=1.3)
    sh = ua[ua.shortage]
    stats = {"units": int(len(ypos)), "tasks": int(len(ua)),
             "shortage_units": sorted(set(sh.unit_id)),
             "shortage_tasks": {u: sorted(sh[sh.unit_id == u].task_id.str.replace("Q3-", "")) for u in sorted(set(sh.unit_id))},
             "units_per_group": {int(g): int(sum(1 for key in ypos if key[0] == g)) for g in sorted(ua.group.unique())},
             "t_max_s": tmax}
    P.save(fig, "q4", name, stats=stats)


def q4_09a():
    _unit_gantt(2, "Q4-09a_组内单位指派甘特图K2", (160, 128))


def q4_09b():
    _unit_gantt(3, "Q4-09b_组内单位指派甘特图K3", (160, 146))


FIGS = [("Q4-06", q4_06), ("Q4-07", q4_07), ("Q4-08", q4_08a), ("Q4-08", q4_08b), ("Q4-09", q4_09a),
        ("Q4-09", q4_09b)]
