"""全题统一的出图样式：字体、配色、标记规格、保存。

配色取自 dataviz 参考调色板（已用 validate_palette.js 校验）：
- 机型 A/B/C：分类色前 3 位（蓝/橙/青），散点等"任意两点可相邻"的图也通过全对 CVD 检查；
- 物资四类：红/紫/黄/绿（医疗/饮用水/食品/卫生用品），仅用于堆叠等相邻关系，已通过相邻检查；
- 连续量：单一色相由浅到深（蓝色阶；第二个连续量用橙色阶）；
- 发散：蓝 ↔ 红，中点为中性灰；
- 底图：灰度晕渲，只让数据"响亮"。
青、黄两色对浅色背景对比度 < 3:1，使用时必须配直接标注或图例（按规则的补偿要求）。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm

from ..config import get_paths

# ---------------------------------------------------------------------------
# 调色板（hex 均来自 dataviz 参考调色板 palette.md）
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"          # 次要文字
MUTED = "#898781"          # 轴标签、刻度
GRID = "#e1e0d9"           # 网格细线
AXIS = "#c3c2b7"           # 基线/坐标轴

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

TYPE_COLORS = {"A": SLOTS[0], "B": SLOTS[1], "C": SLOTS[2]}
TYPE_NAMES = {"A": "A 型（中轻载）", "B": "B 型（中载）", "C": "C 型（重载）"}

KIND_COLORS = {"MED": SLOTS[7], "WAT": SLOTS[6], "FOD": SLOTS[3], "HYG": SLOTS[5]}
KIND_NAMES = {"MED": "医疗物资", "WAT": "饮用水", "FOD": "应急食品", "HYG": "生活卫生用品"}

ACCENT = SLOTS[0]          # 强调色（单系列、推荐方案）
DEEMPH = "#c3c2b7"         # 弱化灰

# 蓝色连续色阶 100→700
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
# 橙色连续色阶（第二个连续量）：以分类色 2 号橙 #eb6834 的 OKLCH 色相（40.6°）为准，
# 亮度 L 从 0.93 线性降到 0.40，每级取色域内最大彩度（色相漂移 < 1°）
ORANGE_RAMP = ["#ffe0d5", "#ffbea6", "#ff9872", "#f6723f", "#dc5a24", "#c04300", "#9d3500", "#7c2800"]
DIVERGING_MID = "#f0efec"
DIVERGING_NEG = "#e34948"  # 红（低于基线）
DIVERGING_POS = "#2a78d6"  # 蓝（高于基线）

# 底图：灰度高程色阶（低处浅、高处深）
TERRAIN_GRAYS = ["#f7f6f2", "#ebe9e3", "#d9d7cf", "#c3c1b8", "#a9a79e", "#8e8c84"]
WATER_FILL = "#cde2fb"
WATER_LINE = "#86b6ef"
ROAD_COLOR = "#8a8984"
BOUNDARY = "#2d3338"

PHASE_NAMES = {"prep": "准备", "load": "装载", "climb": "爬升", "cruise": "巡航", "descent": "下降",
               "handover": "交接", "link": "建链", "service": "中继服务"}


def seq_cmap(name: str = "blue") -> LinearSegmentedColormap:
    ramp = {"blue": BLUE_RAMP, "orange": ORANGE_RAMP, "gray": TERRAIN_GRAYS}[name]
    return LinearSegmentedColormap.from_list(f"seq_{name}", ramp)


def listed_ramp(ramp) -> LinearSegmentedColormap:
    """任意色阶子段（如线条编码时去掉最浅一档）。"""
    return LinearSegmentedColormap.from_list("ramp_sub", list(ramp))


def diverging_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "div_red_blue", [DIVERGING_NEG, "#f2a3a2", DIVERGING_MID, "#9ec5f4", DIVERGING_POS])


def diverging_norm(vmin: float, vcenter: float, vmax: float) -> TwoSlopeNorm:
    return TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)


def listed(colors) -> ListedColormap:
    return ListedColormap(colors)


# ---------------------------------------------------------------------------
# rcParams
# ---------------------------------------------------------------------------
FONT_FAMILY = ["Arial", "Microsoft YaHei", "Hiragino Sans GB", "PingFang SC", "Heiti SC", "SimHei",
               "Noto Sans CJK SC", "Arial Unicode MS", "DejaVu Sans"]

def _installed(names: list[str]) -> list[str]:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    keep = [n for n in names if n in have]
    return keep or ["DejaVu Sans"]


CM = 1 / 2.54
FULL_W = 16.5 * CM         # 论文通栏宽
HALF_W = 8.0 * CM


def apply() -> None:
    mpl.rcParams.update({
        # 必须把字体名单直接给 font.family：若写成通用名 "sans-serif"，matplotlib 只取第一个匹配字体，
        # 不会逐字回退到中文字体（实测 3.11 如此）。只保留本机已安装的字体，避免 findfont 刷屏。
        "font.family": _installed(FONT_FAMILY),
        "font.sans-serif": _installed(FONT_FAMILY),
        "axes.unicode_minus": True,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 8.5,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.facecolor": SURFACE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": 5,
        "patch.linewidth": 0,
        "figure.facecolor": SURFACE,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.color": INK,
    })


def figures_dir(question: str) -> Path:
    d = get_paths().figures / question
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(fig, question: str, name: str, pdf: bool = True) -> Path:
    d = figures_dir(question)
    png = d / f"{name}.png"
    fig.savefig(png)
    if pdf:
        fig.savefig(d / f"{name}.pdf")
    plt.close(fig)
    return png


def panel_label(ax, text: str, x: float = -0.02, y: float = 1.02) -> None:
    """子图编号（a）(b)…，左上角、主文字色。"""
    ax.text(x, y, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=9, fontweight="bold",
            color=INK)


def ink_for(fill_hex: str) -> str:
    """色块内文字：按填充亮度选白或墨色。"""
    h = fill_hex.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))

    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    return INK if lum > 0.36 else "#ffffff"
