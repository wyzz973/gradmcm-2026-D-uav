"""问题二 Q2-01 ~ Q2-19 共用的绘图小件（只读公共层与 q2.data，不改公共层）。

- matrix_legend：行 × 列色块矩阵图例（机型 × 阶段、机型 × 物资等），画在坐标区外的内嵌坐标区里；
- type_handles：机型图例句柄（颜色 + 标记）；
- spread：一维标签避让（竖直方向把重叠的标签推开，保持原顺序）；
- swarm：蜂群图的横向偏移（按显示尺寸避让，点不重叠）；
- band / stack：冲积图流带与节点排布；
- 拼接组件共用的固定画布参数。
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from q2 import data as D

# 可上下拼接的组件：宽度、左右边距、横轴范围一致（单位 mm），导出时 tight=False
TL_05 = dict(width_mm=160, left_mm=17, right_mm=36, top_mm=3)          # Q2-05a / Q2-05b（横轴：自架次开始 / min）
TL_67 = dict(width_mm=160, left_mm=16, right_mm=34, top_mm=3)          # Q2-06 / Q2-07（横轴：时刻 / s）
PHASE_CN = {"prep": "准备", "load": "装载", "hand": "交接", "fly": "飞行"}
INK = "#3A3A3A"


def matrix_legend(ax, rows, cols, color, bbox, col_labels=None, row_labels=None, fontsize=7.5, hatch=None,
                  cell_w: float = 0.76, cell_h: float = 0.6, edge="white", corner: str | None = None):
    """行 × 列的色块矩阵图例（内嵌坐标区，bbox 为坐标区比例 [x0, y0, 宽, 高]）。color(row, col) 返回颜色；
    hatch(row, col) 返回纹理或 None。行标签默认"X 型"；corner 为左上角（行标签列之上）的说明。返回内嵌坐标区。"""
    lg = ax.inset_axes(list(bbox))
    lg.set_axis_off()
    lg.set_xlim(0, len(cols) + 1.0)
    lg.set_ylim(0, len(rows) + 1.0)
    if corner:
        lg.text(0.9, len(rows) + 0.5, corner, ha="right", va="center", fontsize=fontsize)
    for j, c in enumerate(cols):
        lg.text(1.5 + j, len(rows) + 0.5, (col_labels or {}).get(c, c), ha="center", va="center", fontsize=fontsize)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        lg.text(0.9, y + 0.5, (row_labels or {}).get(r, f"{r} 型"), ha="right", va="center", fontsize=fontsize)
        for j, c in enumerate(cols):
            h = hatch(r, c) if hatch else None
            lg.add_patch(Rectangle((1.5 + j - cell_w / 2, y + 0.5 - cell_h / 2), cell_w, cell_h, fc=color(r, c),
                                   ec=edge if not h else "#867E6F", lw=0.5 if not h else 0.4, hatch=h))
    return lg


def type_handles(pal, types=("A", "B", "C"), kind: str = "marker", ms: float = 4.8, lw: float = 1.4, fmt="{t} 型"):
    """机型图例句柄：kind="marker" 为填充标记，"line" 为描边色线条，"patch" 为填充色块。"""
    out = []
    for t in types:
        if kind == "marker":
            out.append(Line2D([], [], ls="", marker=pal.extra["markers"][t], ms=ms, mfc=pal.fill[t], mec=pal.line[t],
                              mew=0.8, label=fmt.format(t=t)))
        elif kind == "line":
            out.append(Line2D([], [], color=pal.line[t], lw=lw, label=fmt.format(t=t)))
        else:
            out.append(Rectangle((0, 0), 1, 1, fc=pal.fill[t], ec=pal.line[t], lw=0.6, label=fmt.format(t=t)))
    return out


def spread(y, min_gap: float, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """一维标签避让：保持顺序，把相距小于 min_gap 的标签成组推开（组中心尽量不动），再夹在 [lo, hi] 内。"""
    y = np.asarray(y, float)
    order = np.argsort(y)
    ys = y[order].copy()
    groups = [[i] for i in range(len(ys))]
    pos = list(ys)
    changed = True
    while changed:
        changed = False
        k = 0
        while k < len(groups) - 1:
            a, b = groups[k], groups[k + 1]
            top_a = pos[a[-1]]
            bot_b = pos[b[0]]
            if bot_b - top_a < min_gap - 1e-12:
                g = a + b
                c = float(np.mean(ys[g]))
                n = len(g)
                for m, i in enumerate(g):
                    pos[i] = c + (m - (n - 1) / 2) * min_gap
                groups[k:k + 2] = [g]
                changed = True
            else:
                k += 1
    pos = np.asarray(pos)
    if lo is not None and pos.min() < lo:
        pos = np.maximum(pos, lo + np.arange(len(pos)) * min_gap)
    if hi is not None and pos.max() > hi:
        pos = np.minimum(pos, hi - (len(pos) - 1 - np.arange(len(pos))) * min_gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out


def swarm(y, r, order=None) -> np.ndarray:
    """蜂群图横向偏移（与 y 同单位的显示比例下计算）：y 为纵坐标（已换算到与横向相同的长度单位），
    r 为各点半径。按 order（默认按半径从大到小）依次放置，取离中线最近且不与已放点重叠的横向位置。"""
    y = np.asarray(y, float)
    r = np.broadcast_to(np.asarray(r, float), y.shape)
    idx = np.argsort(-r, kind="stable") if order is None else np.asarray(order)
    x = np.zeros_like(y)
    placed = []
    for i in idx:
        cands = [0.0]
        for j in placed:
            dy = y[i] - y[j]
            rr = r[i] + r[j]
            if abs(dy) < rr:
                dx = np.sqrt(rr * rr - dy * dy)
                cands += [x[j] + dx, x[j] - dx]
        cands = sorted(cands, key=abs)
        for c in cands:
            if all((c - x[j]) ** 2 + (y[i] - y[j]) ** 2 >= (r[i] + r[j]) ** 2 - 1e-9 for j in placed):
                x[i] = c
                break
        placed.append(i)
    return x


def band(ax, x0, x1, a0, b0, a1, b1, color, alpha=0.78, zorder=1.0, n=64):
    """冲积图流带：从 x0 处的竖直区间 [a0, b0] 以 smoothstep 曲线过渡到 x1 处的 [a1, b1]。"""
    t = np.linspace(0.0, 1.0, n)
    sm = t * t * (3 - 2 * t)
    xs = x0 + (x1 - x0) * t
    ax.fill_between(xs, a0 + (a1 - a0) * sm, b0 + (b1 - b0) * sm, color=color, alpha=alpha, lw=0, zorder=zorder)


def stack(nodes, sizes, gap, center=0.0):
    """节点自上而下排列：返回 {node: (下沿, 上沿)}，整体以 center 为中心。"""
    total = sum(sizes[n] for n in nodes) + gap * (len(nodes) - 1)
    top = center + total / 2
    out = {}
    for n in nodes:
        out[n] = (top - sizes[n], top)
        top -= sizes[n] + gap
    return out


def time_axis(ax, t_max: float, step: float = 1000.0, label: str = "时刻 / s", minor: float | None = None):
    """调度类图的时间轴：0 起，每 step 秒一个刻度，底轴只画到最后一个刻度。"""
    from matplotlib.ticker import MultipleLocator
    ax.set_xlim(0, t_max)
    ax.set_xticks(np.arange(0, t_max + 1e-9, step))
    if minor:
        ax.xaxis.set_minor_locator(MultipleLocator(minor))
    ax.set_xlabel(label)


def area_labels(ax, offsets: dict | None = None, fontsize: float = 7.5, zorder: float = 7.0, areas=None):
    """服务区编号标签。默认偏移同 Q1-01（geo.AREA_LABEL_OFFSET）；offsets[a] = (dx, dy) 或 (dx, dy, ha)，
    ha 缺省时按 dx 的符号取左 / 右对齐，dx = 0 时居中。"""
    from common import geo
    nd = D.nodes()
    off = {**geo.AREA_LABEL_OFFSET, **(offsets or {})}
    for a in areas or [n for n in nd.index if n.startswith("S")]:
        o = off[a]
        dx, dy = o[0], o[1]
        ha = o[2] if len(o) > 2 else ("left" if dx > 0 else "right" if dx < 0 else "center")
        ax.text(nd.loc[a, "lon"] + dx, nd.loc[a, "lat"] + dy, a, fontsize=fontsize, ha=ha, va="center",
                zorder=zorder, path_effects=geo.HALO)
