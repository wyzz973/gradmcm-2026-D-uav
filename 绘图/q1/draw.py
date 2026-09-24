"""问题一各模块共用的绘图小件（只读 style 与 q1.data，不改公共层）。"""
from __future__ import annotations

from matplotlib.patches import Rectangle

from q1 import data as D


def kind_type_legend(ax, pal, types=("B", "C"), bbox=(0.0, 1.02, 0.50, 0.105), fontsize=7.5):
    """机型 × 物资的矩阵图例：列为四类物资，行为机型，格为"机型色相 × 物资明度"色块。

    画在坐标区上方的内嵌坐标区里（bbox 为坐标区比例 [x0, y0, 宽, 高]），返回该内嵌坐标区。
    """
    lg = ax.inset_axes(list(bbox))
    lg.set_axis_off()
    ncol = len(D.KINDS)
    lg.set_xlim(0, ncol + 1.0)
    lg.set_ylim(0, len(types) + 1.0)
    for j, k in enumerate(D.KINDS):
        lg.text(1.5 + j, len(types) + 0.5, D.KIND_CN[k], ha="center", va="center", fontsize=fontsize)
    for i, t in enumerate(types):
        y = len(types) - 1 - i
        lg.text(0.9, y + 0.5, f"{t} 型", ha="right", va="center", fontsize=fontsize)
        for j, k in enumerate(D.KINDS):
            lg.add_patch(Rectangle((1.12 + j, y + 0.2), 0.76, 0.6, fc=pal.extra["kind_shades"][t][k], ec="white",
                                   lw=0.5))
    return lg
