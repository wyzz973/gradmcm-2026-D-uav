"""问题四 b 组图（Q4-16 ~ Q4-31）共用的绘图小件：方案与方法的配色标记、缺口色图、K 的线型、数字格式。

配色语义（全组固定）：
- 方案：本文方案 金黄 ◆；资源最省方案 玫瑰 ▼；最均衡方案 长春花蓝 ■；
- 全部划分：点色 = 缺口（暖色顺序色图，越深缺口越大）；不满足均衡门槛 β 的划分为淡暖灰；
- K = 2 与 K = 3：同色，实线 / 虚线（实心 / 空心）区分；
- 启发式：随机起点 浅暖灰 ✕、局部搜索 中暖灰 ✚、迭代局部搜索 深暖灰 ⬢（与问题一 F 组一致）；
- 资源类：色相 = 机型（A 浅紫、B 钢蓝、C 珊瑚，中继为暖灰），明度 = 机体（深）/ 电池或能源组件（浅）。
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from q4 import data as D

INK, SUB, FAINT = "#3A3A3A", "#6B6B6B", "#9A9A9A"
PLAN = {"main": ("ours", "D", "本文方案"), "min_resource": ("alt", "v", "资源最省方案"),
        "most_balanced": ("peri", "s", "最均衡方案")}
# 启发式三个阶段（同问题一 F 组：由浅到深）
HEUR = {"start": ("#DDD8D0", "#A59E92", "X", "起点"), "ls": ("#BDB6AA", "#7E776B", "P", "局部搜索"),
        "ils": ("#978F82", "#57514A", "h", "迭代局部搜索")}
K_LS = {2: "-", 3: (0, (4, 2.2))}
INFEAS_FC, INFEAS_EC = "#ECEAE6", "#C9C3BA"


def warm_cmap(pal, lo: float = 0.14, hi: float = 1.0):
    """缺口色图：暖色顺序色（CIELAB 插值），去掉最浅的一段，保证最小缺口的点在白底上仍可见。"""
    seq = pal.extra["seq_warm"]
    n = len(seq)
    return LinearSegmentedColormap.from_list("gap", seq[int(lo * (n - 1)):int(hi * (n - 1)) + 1])


def gap_levels_cmap(pal, vmin: int, vmax: int, lo: float = 0.14):
    """整数缺口的离散色图（每个整数一格）与对应 BoundaryNorm。"""
    cm = warm_cmap(pal, lo)
    vals = np.arange(vmin, vmax + 1)
    cols = [cm(x) for x in np.linspace(0, 1, len(vals))]
    return ListedColormap(cols), BoundaryNorm(np.arange(vmin - 0.5, vmax + 1.5), len(vals)), vals


def plan_style(rule: str, pal):
    role, mk, name = PLAN[rule]
    return pal.fill[role], pal.line[role], mk, name


def plan_marker(ax, x, y, rule: str, pal, ms: float = 7.0, z: float = 8, mew: float = 0.9, **kw):
    fc, ec, mk, _ = plan_style(rule, pal)
    return ax.plot(x, y, ls="", marker=mk, ms=ms, mfc=fc, mec=ec, mew=mew, zorder=z, **kw)[0]


def plan_handle(rule: str, pal, ms: float = 6.0, label: str | None = None):
    fc, ec, mk, name = plan_style(rule, pal)
    return Line2D([], [], ls="", marker=mk, ms=ms, mfc=fc, mec=ec, mew=0.9, label=label or name)


def heur_style(stage: str):
    return HEUR[stage]


def num(v: float, nd: int = 0, sign: bool = False) -> str:
    """数字格式：负号用 U+2212；nd 位小数。"""
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "−")


def fint(n: int) -> str:
    """整数：四位及以下不分组（9330），五位及以上每三位用空格分组（16 383）。"""
    n = int(n)
    return f"{n:,}".replace(",", " ") if abs(n) >= 10000 else f"{n}"


def pct(v: float, nd: int = 1) -> str:
    return f"{100 * v:.{nd}f}%"


def minus_axis(axis, fmt="{:g}"):
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v).replace("-", "−")))


def node_label(i: int, sep: str = "+") -> str:
    """超节点标签：同架次合并的服务区用 + 连接。"""
    return sep.join(D.tables().nodes[i])


def lighten(c, t: float) -> str:
    """与白色按 t 混合（t = 0 原色，1 白色）。"""
    r, g, b = to_rgb(c)
    return to_hex((r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t))


def res_colors(pal) -> dict[str, tuple[str, str]]:
    """资源类 → (填充色, 描边色)。与 Q4-01 ~ 15 统一，直接取 q4/draw_a.py 的定义（色相 = 机型，机体深、电池浅；中继暖灰）。"""
    from q4 import draw_a as DA
    return DA.res_colors(pal)
