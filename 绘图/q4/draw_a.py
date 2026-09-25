"""问题四 A 部分（Q4-01 ~ Q4-15）共用的绘图小件（只读 style、common 与 q4 数据，不改公共层）。

配色约定（全篇一致）：
- 分组 G1 浅青、G2 深玫瑰、G3 金黄；分组色与机型色不在同一张图里出现。
- 资源类按机型着色时：色相 = 机型（A 浅紫、B 钢蓝、C 珊瑚），明度区分运输机（深）与电池（浅）；
  中继机与中继能源组件用暖灰的深、浅两级。标记 A ▲、B ■、C ●，中继类用六边形。
"""
from __future__ import annotations

import numpy as np
from matplotlib import transforms
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Polygon, Rectangle

from q4 import data as D
from style import palettes as SP

RES_MARK = {"UA": "^", "UB": "s", "UC": "o", "BA": "^", "BB": "s", "BC": "o", "R": "h", "M": "h"}
RES_BLOCKS = [("运输机", ["UA", "UB", "UC"]), ("电池", ["BA", "BB", "BC"]), ("中继", ["R", "M"])]
INK = "#3A3A3A"
STOCK_C = "#4A4A4A"                   # 库存线（深灰）
NEUTRAL = "#9A958C"                   # 中性色（中继站、坐标块）


def gname(g: int) -> str:
    return f"组 {g}"


def gfill(pal, g: int) -> str:
    return pal.fill[D.GROUP_KEYS[g - 1]]


def gline(pal, g: int) -> str:
    return pal.line[D.GROUP_KEYS[g - 1]]


def res_colors(pal) -> dict[str, tuple[str, str]]:
    """资源类 → (填充色, 描边色)：色相 = 机型，运输机深、电池浅；中继机、能源组件为暖灰深、浅两级。"""
    out = {}
    for t, hue, c in (("A", SP.MAUVE, 40), ("B", SP.BLUE, 46), ("C", SP.CORAL, 56)):
        dark, light = SP.kind_shades(hue, Ls=(64, 85), chroma=c)
        out[f"U{t}"] = (dark, pal.line[t])
        out[f"B{t}"] = (light, pal.line[t])
    dark, light = SP.kind_shades("#8C8272", Ls=(66, 87), chroma=14)
    out["R"] = (dark, pal.line["base"])
    out["M"] = (light, pal.line["base"])
    return out


def res_legend_handles(pal, order=("UA", "UB", "UC", "R", "BA", "BB", "BC", "M"), lw=0.5):
    """8 类资源的色块图例（按行排：第一行运输机与中继机，第二行电池与能源组件）。"""
    from matplotlib.patches import Patch
    col = res_colors(pal)
    return [Patch(fc=col[r][0], ec="white", lw=lw, label=D.RES_SHORT[r]) for r in order]


# ---------------------------------------------------------------------------
# 分色倒三角：中继站按"使用该站中继架次的组"分色（地图与图例共用）
# ---------------------------------------------------------------------------
def _split_tri(w: float, h: float, n: int):
    """以原点为中心、宽 2w 高 2h 的倒三角，竖向等分为 n 条，返回各条的顶点列表与整体外框。"""
    def ylow(x):
        return -h + 2 * h * abs(x) / w
    parts = []
    for j in range(n):
        x0, x1 = -w + 2 * w * j / n, -w + 2 * w * (j + 1) / n
        v = [(x0, h), (x1, h), (x1, ylow(x1))]
        if x0 < 0 < x1:
            v.append((0.0, -h))
        v.append((x0, ylow(x0)))
        parts.append(v)
    return parts, [(-w, h), (w, h), (0.0, -h)]


def split_triangle(ax, x, y, colors, size_pt=9.0, ec="#2F2F2F", lw=0.8, zorder=7.2):
    """在数据坐标 (x, y) 处画一个按 colors 竖向分色的倒三角（尺寸以磅计，不随坐标缩放）。"""
    fig = ax.figure
    s = size_pt / 72.0
    trans = fig.dpi_scale_trans + transforms.ScaledTranslation(x, y, ax.transData)
    parts, outline = _split_tri(0.5 * s, 0.5 * s, len(colors))
    for v, c in zip(parts, colors, strict=True):
        ax.add_patch(Polygon(v, closed=True, fc=c, ec="none", lw=0, transform=trans, zorder=zorder))
    ax.add_patch(Polygon(outline, closed=True, fc="none", ec=ec, lw=lw, transform=trans, zorder=zorder + 0.05,
                         joinstyle="miter"))


class SplitTriangle:
    """图例句柄：分色倒三角。"""

    def __init__(self, colors, ec="#2F2F2F"):
        self.colors, self.ec = list(colors), ec


class HandlerSplitTriangle(HandlerBase):
    def create_artists(self, legend, orig, xdescent, ydescent, width, height, fontsize, trans):
        s = min(height * 1.35, width)
        cx, cy = width / 2 - xdescent, height / 2 - ydescent
        parts, outline = _split_tri(s / 2, s / 2, len(orig.colors))
        arts = [Polygon(np.asarray(v) + [cx, cy], closed=True, fc=c, ec="none", transform=trans)
                for v, c in zip(parts, orig.colors, strict=True)]
        arts.append(Polygon(np.asarray(outline) + [cx, cy], closed=True, fc="none", ec=orig.ec, lw=0.8,
                            transform=trans))
        return arts


class HandlerBoxDot(HandlerBase):
    """图例句柄：浅色片区块 + 同色圆点（分区图的"组"）。orig 为 (填充, 描边, 片区透明度)。"""

    def create_artists(self, legend, orig, xdescent, ydescent, width, height, fontsize, trans):
        fc, ec, alpha = orig
        box = Rectangle((-xdescent, -ydescent - 0.15 * height), width, 1.3 * height, fc=fc, ec="none",
                        alpha=alpha, transform=trans)
        from matplotlib.lines import Line2D
        dot = Line2D([width / 2 - xdescent], [height / 2 - ydescent], ls="", marker="o", ms=5.2, mfc=fc, mec=ec,
                     mew=0.9, transform=trans)
        return [box, dot]


class GroupKey:
    def __init__(self, fc, ec, alpha):
        self.fc, self.ec, self.alpha = fc, ec, alpha


class HandlerGroupKey(HandlerBoxDot):
    def create_artists(self, legend, orig, *a, **kw):
        return super().create_artists(legend, (orig.fc, orig.ec, orig.alpha), *a, **kw)


def hatch_box(ax, x0, y0, w, h, ec=None, zorder=3.2, hatch="xxxx", fc="none", lw=0.0):
    """斜线纹理块（缺口）。颜色取 rc 的 hatch.color（暖灰）。"""
    r = Rectangle((x0, y0), w, h, fc=fc, ec=ec or "none", lw=lw, hatch=hatch, zorder=zorder)
    ax.add_patch(r)
    return r


def fmt_share(x: float) -> str:
    return f"{x:.3f}"


def fmt_num(x: float, nd: int = 2) -> str:
    """数值文字：负号用 U+2212，−0 显示为 0。"""
    if abs(x) < 0.5 * 10 ** (-nd):
        return "0"
    return f"{x:.{nd}f}".replace("-", "−")
