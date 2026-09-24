"""示例模块：演示单图的约定写法。先运行 python make_all.py 确认环境无误，然后删除本文件，
换成本问真实的模块（按类别分，例如 overview.py、quality.py），并在 q1/run.py 的 MODULES 中登记。

演示内容：
- Q1-01 分布：小提琴 + 箱线，类别由刻度标签说明，汇总符号含义进图例；
- Q1-02 趋势：带置信带的折线，颜色 + 标记双重编码，图例在坐标区上方；
- Q1-03 有符号热图：发散色图以 0 为中心，色条写量名；
- Q1-04 固定边距组件：可与同组组件上下拼接、时间轴严格对齐。
真实模块里数据一律通过 common.io 读取并现算，这里为了能直接运行用随机数代替。
"""
from __future__ import annotations

import numpy as np
from common import plot as P
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

Q = "q1"
GROUPS = [("c1", "甲组", "o"), ("c2", "乙组", "s"), ("c3", "丙组", "^")]


def rng():
    return np.random.default_rng(20260924)


def fig_distribution():
    fig, ax, pal = P.figure(Q, "S")
    r = rng()
    data = [r.normal(m, s, 200) for m, s in ((0.2, 0.5), (0.6, 0.4), (1.1, 0.6))]
    P.violin_box(ax, data, range(3), [pal.fill[k] for k, _, _ in GROUPS], [pal.line[k] for k, _, _ in GROUPS])
    ax.set_xticks(range(3), [name for _, name, _ in GROUPS])
    ax.set_ylabel("得分 / 分")
    P.light_grid(ax)
    box = [Patch(fc="white", ec="#555555", lw=0.6, label="四分位距"),
           Line2D([], [], color="#333333", lw=0.9, label="中位数")]
    P.legend_top(ax, handles=box, labels=[h.get_label() for h in box])
    P.save(fig, Q, "Q1-01_示例分布图", stats={"中位数": [float(np.median(d)) for d in data],
                                            "样本量": [len(d) for d in data]})


def fig_curves():
    fig, ax, pal = P.figure(Q, "M")
    r = rng()
    x = np.array([0, 20, 40, 60])
    out = {}
    for (k, name, mk), slope in zip(GROUPS, (0.004, 0.0015, 0.0008), strict=False):
        y = slope * x + r.normal(0, 0.004, len(x)) * (x > 0)
        half = 0.01 + 0.0006 * x
        ax.fill_between(x, y - half, y + half, color=pal.fill[k], alpha=pal.extra.get("band_alpha", 0.3), lw=0)
        ax.plot(x, y, color=pal.line[k], marker=mk, ms=3.5, mfc="white", mew=0.8, label=name)
        out[name] = y.round(4).tolist()
    P.zero_line(ax)
    ax.set_xticks(x)
    ax.set_xlabel("缺失比例 / %")
    ax.set_ylabel("误差增量")
    band = Patch(fc=pal.fill["base"], alpha=0.5, lw=0, label="95% 区间")
    h, lab = ax.get_legend_handles_labels()
    P.legend_top(ax, handles=h + [band], labels=lab + ["95% 区间"])
    P.save(fig, Q, "Q1-02_示例趋势图", stats={"误差增量": out})


def fig_heatmap():
    fig, ax, pal = P.figure(Q, "M")
    r = rng()
    rows = ["甲", "乙", "丙", "甲乙", "甲丙", "乙丙", "全部"]
    cols = [f"{p}{pos}" for p in ("20%", "40%", "60%") for pos in ("起", "中", "末")]
    m = r.normal(0, 0.03, (len(rows), len(cols))) + np.linspace(0, 0.06, len(cols))
    vmax = float(np.abs(m).max())
    im = ax.imshow(m, cmap=pal.cmap_div(), norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("缺失比例与位置")
    ax.set_ylabel("缺失组合")
    P.clean_heatmap(ax)
    P.colorbar(fig, im, ax, label="误差变化")
    P.save(fig, Q, "Q1-03_示例有符号热图", stats={"最大绝对值": vmax})


def fig_track():
    fig, ax, pal = P.fixed_figure(Q, height_mm=30)
    r = rng()
    t = np.linspace(0, 6, 600)
    y = np.abs(np.sin(t * 2.1)) * np.exp(-0.1 * t) + r.normal(0, 0.03, t.size)
    for x0, x1 in ((0.8, 1.5), (3.1, 3.9)):
        ax.add_patch(Rectangle((x0, y.min()), x1 - x0, np.ptp(y), fc=pal.fill["c1"], alpha=0.25, lw=0, zorder=0))
    ax.plot(t, y, color=pal.line["c2"], lw=0.8, label="响度")
    ax.set_xlim(0, 6)
    ax.set_xlabel("时间 / s")
    ax.set_ylabel("响度")
    hi = Patch(fc=pal.fill["c1"], alpha=0.25, lw=0, label="证据段")
    ax.legend(handles=[ax.lines[0], hi], loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0,
              handlelength=1.0)                           # 图例放进右边距内，保证组件之间对齐
    P.save(fig, Q, "Q1-04_示例对齐组件", tight=False)


FIGS = [("Q1-01", fig_distribution), ("Q1-02", fig_curves), ("Q1-03", fig_heatmap), ("Q1-04", fig_track)]
