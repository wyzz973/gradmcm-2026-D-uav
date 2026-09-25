"""问题二 D–F 组（Q2-20 ~ Q2-34）共用的绘图小件：方法与方案的配色、标记，数字格式。

方法配色全组固定：ALNS = 暖灰（base，⬢）；列生成 / 价格与分支 = 玫瑰（alt，⬟）；
ALNS ↔ CP-SAT 迭代（本文方案流程）= 金黄（ours，◆）；下界 = 深色虚线。
本组图里出现机型时（Q2-21、Q2-25、Q2-26、Q2-29、Q2-30）才用机型的 ▲■● 与三色。
"""
from __future__ import annotations

import matplotlib.patheffects as pe
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

INK, SUB, FAINT = "#3A3A3A", "#6B6B6B", "#B8B1A6"
LB_COLOR = "#4A4A4A"                     # 下界（深色虚线）
LB_LS = (0, (4, 2))
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

# 方法 → (配色角色, 标记, 名称)
METHOD = {
    "alns": ("base", "h", "ALNS"),
    "pb": ("alt", "p", "价格与分支"),
    "cpsat": ("ours", "D", "ALNS ↔ CP-SAT"),
}


# 方案 → (填充角色, 标记, 线型)。Q2-22 ~ Q2-24 共用；三个单目标方案沿用 Q2-20 的圆形标记、以颜色区分。
PLAN_STYLE = {
    "ours": ("ours", "D", "-"),
    "min_wdelivery": ("W", "o", "-"),
    "min_sorties": ("peri", "o", "-"),
    "min_energy": ("N", "o", "-"),
    "relax_on_time→min_makespan": ("base2", "X", (0, (1.2, 1.3))),
    "q1": ("base", "8", (0, (4, 2))),
}


def plan_style(key: str, pal) -> tuple[str, str, str, object]:
    """(填充色, 描边色, 标记, 线型)。"""
    role, m, ls = PLAN_STYLE[key]
    return pal.fill[role], pal.line[role], m, ls


def num(v: float, nd: int = 1, sign: bool = False) -> str:
    """数字（负号用 U+2212）；sign=True 时正数带 +。"""
    s = f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"
    return s.replace("-", "−")


def thousands(v: float) -> str:
    """五位及以上的整数用细空格分组（1 584 441）；四位数不分组（6413），与正文写法一致。"""
    n = int(round(v))
    return f"{n:,}".replace(",", "\u2009") if abs(n) >= 10000 else str(n)


def minus_axis(axis, fmt="{:g}"):
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v).replace("-", "−")))


def alpha(c, a):
    return (*to_rgb(c), a)


def mk(ax, x, y, fc, ec, marker, ms=6.0, z=5, mew=0.9, **kw):
    return ax.plot(x, y, ls="", marker=marker, ms=ms, mfc=fc, mec=ec, mew=mew, zorder=z, **kw)


def mstyle(method: str, pal) -> tuple[str, str, str]:
    """(填充色, 描边色, 标记)。"""
    role, marker, _ = METHOD[method]
    return pal.fill[role], pal.line[role], marker


def handle(fc, ec, marker, ms=5.5, mew=0.9, label="", **kw):
    return Line2D([], [], ls="", marker=marker, ms=ms, mfc=fc, mec=ec, mew=mew, label=label, **kw)


def spines_off(ax, which=("left",)):
    for s in which:
        ax.spines[s].set_visible(False)
