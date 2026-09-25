"""配色方案注册。本项目采用用户给定的八色科研色板（2026-09-24，第二版）：

    暖灰 #E9E7E3 · 浅粉 #FCEBEC · 浅紫 #DEBCD9 · 钢蓝 #A8C7E6
    珊瑚 #F0918E · 金黄 #FBC600 · 长春花蓝 #B1C3E5 · 玫瑰 #D591B4

风格参照用户样图：浅色做填充，同色相的饱和深色做线条、描边与标记；灰色作中性与基线；热图用蓝—白—红。
palette_tool 检验要点：
- 钢蓝与长春花蓝几乎相同（色盲下 ΔE00 < 1），只当一种蓝用；长春花蓝只作顺序色图的锚点。
- 暖灰、浅粉很浅（L* 92–94），只作中性色、背景与浅底。
- 机型三色照用户样图的红 / 蓝 / 紫：C 珊瑚、B 钢蓝、A 浅紫（深紫描边）；B—C 在各类色盲下 ΔE00 ≥ 37，A—B 在红绿色盲下约 8，靠 ▲/■ 标记区分。
- 金黄只作推荐方案（本文）的点缀色。
- 描边色对白底对比度 3.3–4.9:1。

语义角色键（全篇固定）：
- 机型 A / B / C；物资 MED / WAT / FOD / HYG。
  · 图中只有物资、没有机型时，物资用 MED 珊瑚、WAT 钢蓝、FOD 金黄、HYG 浅紫四色；
  · 物资与机型同时出现时（如装箱条带图），颜色的色相表示机型、明度表示物资（extra["kind_shades"]：
    医疗最深 → 饮用水 → 食品 → 卫生用品最浅），同一张图里一种颜色只表示一种含义，不用文字列标注机型；
- 方法与方案 ours（本文、推荐、混合机队）/ alt（对照、替代方案）/ base、base2（基线、启发式）；
- 有符号量 neg / neu / pos；状态 infeasible（不可行，配斜线纹理）、band（强调区域浅底）。
- 问题三通信保障 direct（直连，暖灰）/ W、E、N（三个中继站：浅青、金黄、深玫瑰）；问题四分组 G1、G2、G3（同上三色）。
  站点色与分组色不在同一张图里同时出现；站点色与机型色同框时（如联合甘特图），运输机改用中性色或只用标记区分机型。
  检验：W/E/N/直连四色两两 ΔE00 正常视觉 ≥ 13、三类色盲下最差 13.6（W—N），配合站点字母标注；
  含站点色的地图里，调度中心 O01 / 地面站 G01 用深灰五角星，不用金黄（避免与 E 站混淆）。
- 作业阶段（extra["phase_shades"][机型]）：同一机型色相按明度区分 准备 prep（最深）→ 装载 load → 交接 hand → 飞行 fly（最浅），
  与问题一 Q1-22/23 一致。
"""
from __future__ import annotations

import math as _m
from colorsys import hls_to_rgb, rgb_to_hls

from matplotlib.colors import to_hex, to_rgb

from style.theme import SCHEMES


def derive_line(fill: str, dl: float = 0.16, ds: float = 0.75, l_min: float = 0.28) -> str:
    """由填充色派生描边色：HLS 空间色相不变，亮度降低 dl、饱和度乘 ds（粉彩填充配同色相深色线）。"""
    h, lum, sat = rgb_to_hls(*to_rgb(fill))
    return to_hex(hls_to_rgb(h, max(lum - dl, l_min), sat * ds))


def register(name: str, title: str, fill: dict, div, questions: dict, line: dict | None = None,
             cycle: list | None = None, ink: str | None = None, grid: str | None = None,
             ref: str | None = None, **extra):
    line = {k: (line or {}).get(k) or derive_line(v) for k, v in fill.items()}
    spec = dict(name=name, title=title, fill=fill, line=line, div=div, questions=questions,
                cycle=cycle, extra=extra)
    spec.update({k: v for k, v in (("ink", ink), ("grid", grid), ("ref", ref)) if v})
    SCHEMES[name] = spec


# ---------------------------------------------------------------------------
# 平滑色图：在 CIELAB（LCh）空间插值，明度线性、彩度平滑，避免 RGB 插值的色阶断层与发脏中间色
# ---------------------------------------------------------------------------
_WHITE = (0.95047, 1.0, 1.08883)


def _lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _gam(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def hex_to_lab(h: str) -> tuple[float, float, float]:
    r, g, b = (_lin(v) for v in to_rgb(h))
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / _WHITE[0]
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / _WHITE[1]
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / _WHITE[2]
    f = lambda t: t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29  # noqa: E731
    fx, fy, fz = f(x), f(y), f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def lab_to_rgb(L: float, a: float, b: float) -> tuple[tuple[float, float, float], bool]:
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    inv = lambda t: t ** 3 if t > 6 / 29 else 3 * (6 / 29) ** 2 * (t - 4 / 29)  # noqa: E731
    x, y, z = inv(fx) * _WHITE[0], inv(fy) * _WHITE[1], inv(fz) * _WHITE[2]
    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    bb = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    ok = all(-1e-6 <= v <= 1 + 1e-6 for v in (r, g, bb))
    return tuple(min(max(_gam(min(max(v, 0.0), 1.0)), 0.0), 1.0) for v in (r, g, bb)), ok


def _max_chroma(L: float, H: float) -> float:
    """明度 L、色相 H 下 sRGB 色域内的最大彩度（二分）。"""
    lo, hi = 0.0, 160.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if lab_to_rgb(L, mid * _m.cos(H), mid * _m.sin(H))[1]:
            lo = mid
        else:
            hi = mid
    return lo


def _ramp(H: float, Ls: list[float], shape: list[float], cmax: float) -> tuple[list[str], float]:
    """彩度 = s·shape(t)，s 取期望值与"整条曲线都在色域内"所允许的最大值中的较小者：曲线光滑且无截断折点。"""
    s = cmax
    for L, w in zip(Ls, shape, strict=False):
        if w > 1e-9:
            s = min(s, 0.985 * _max_chroma(L, H) / w)
    cols = []
    for L, w in zip(Ls, shape, strict=False):
        rgb, _ = lab_to_rgb(L, s * w * _m.cos(H), s * w * _m.sin(H))
        cols.append(to_hex(rgb))
    return cols, s


def smooth_seq(hue_hex: str, n: int = 256, L_light: float = 97.0, L_dark: float = 42.0,
               chroma: float = 48.0, power: float = 0.75) -> list[str]:
    """单色相顺序色图：浅 → 深；明度线性，彩度按 t^power 平滑增长（整体缩放到色域内）。色相取自色板颜色。"""
    _, a0, b0 = hex_to_lab(hue_hex)
    H = _m.atan2(b0, a0)
    ts = [i / (n - 1) for i in range(n)]
    Ls = [L_light + (L_dark - L_light) * t for t in ts]
    return _ramp(H, Ls, [t ** power for t in ts], chroma)[0]


def smooth_div(neg_hex: str, pos_hex: str, n: int = 257, L_end: float = 45.0, L_mid: float = 97.0,
               chroma: tuple[float, float] = (46.0, 58.0), power: float = 0.75) -> list[str]:
    """发散色图：负端色相 → 近白 → 正端色相；两侧明度严格对称、彩度各自平滑（红色需更高彩度才与蓝色观感相当）。"""
    half = n // 2
    ts = [i / half for i in range(half + 1)]
    Ls = [L_mid + (L_end - L_mid) * t for t in ts]
    shape = [t ** power for t in ts]
    Hn = _m.atan2(hex_to_lab(neg_hex)[2], hex_to_lab(neg_hex)[1])
    Hp = _m.atan2(hex_to_lab(pos_hex)[2], hex_to_lab(pos_hex)[1])
    left, _ = _ramp(Hn, Ls, shape, chroma[0])
    right, _ = _ramp(Hp, Ls, shape, chroma[1])
    return left[::-1][:-1] + right


def kind_shades(hue_hex: str, Ls=(56.0, 69.0, 80.0, 90.0), chroma: float = 48.0, power: float = 0.75) -> list[str]:
    """同一色相、明度分级的一组颜色（深 → 浅），彩度随明度平滑变化并整体缩放到色域内。"""
    _, a0, b0 = hex_to_lab(hue_hex)
    H = _m.atan2(b0, a0)
    return _ramp(H, list(Ls), [((97 - L) / 57) ** power for L in Ls], chroma)[0]


# ---------------------------------------------------------------------------
# 用户八色色板与派生色
# ---------------------------------------------------------------------------
SWATCHES = ["#E9E7E3", "#FCEBEC", "#DEBCD9", "#A8C7E6", "#F0918E", "#FBC600", "#B1C3E5", "#D591B4"]
SWATCH_NAMES = ["暖灰", "浅粉", "浅紫", "钢蓝", "珊瑚", "金黄", "长春花蓝", "玫瑰"]
GREY, PINK_BG, MAUVE, BLUE, CORAL, GOLD, PERI, ROSE = SWATCHES
# 同色相饱和描边（HLS 亮度 0.54，对白底对比度 3.5–4.5；金黄为 0.36）
BLUE_L, CORAL_L, GOLD_L, ROSE_L, MAUVE_L, GREY_L = "#447AB1", "#D24642", "#AD8900", "#B4608B", "#9C5992", "#867E6F"
# 平滑色图（CIELAB 插值，256 级）：顺序色图取钢蓝、珊瑚色相；发散色图 钢蓝 → 近白 → 珊瑚（同用户样图热图）
SEQ_BLUE = smooth_seq(BLUE, L_light=97, L_dark=40, chroma=46)
SEQ_WARM = smooth_seq(CORAL, L_light=97, L_dark=44, chroma=56)
DIV = smooth_div(BLUE, CORAL, L_end=45, L_mid=97, chroma=(46, 60))
# 机型色相 × 物资明度（医疗、饮用水、食品、卫生用品：深 → 浅）
KIND_SHADES = {t: dict(zip(("MED", "WAT", "FOD", "HYG"), kind_shades(h, chroma=c), strict=True))
               for t, h, c in (("A", MAUVE, 40), ("B", BLUE, 46), ("C", CORAL, 56))}
# 机型色相 × 作业阶段明度（准备、装载、交接、飞行：深 → 浅），与 Q1-22/23 相同
PHASE_SHADES = {t: dict(zip(("prep", "load", "hand", "fly"), kind_shades(h, chroma=c), strict=True))
                for t, h, c in (("A", MAUVE, 40), ("B", BLUE, 46), ("C", CORAL, 56))}
# 问题三中继站 / 问题四分组的补充色（八色之外；2026-09-25 经 palette_tool 检验后选定）
TEAL, ROSE_D = "#7DBFCB", "#C77096"
TEAL_L, ROSE_D_L = "#3F8E9B", "#9E4570"

register(
    "keyan8", "科研八色（用户色板）",
    # 机型照用户样图的"红 / 蓝 / 紫"三色；金黄只作推荐方案的点缀
    fill={"A": MAUVE, "B": BLUE, "C": CORAL,
          "MED": CORAL, "WAT": BLUE, "FOD": GOLD, "HYG": MAUVE,
          "ours": GOLD, "alt": ROSE, "base": GREY, "base2": "#F4F3F1",
          "neg": BLUE, "neu": GREY, "pos": CORAL,
          "infeasible": GREY, "band": PINK_BG, "peri": PERI,
          "direct": GREY, "W": TEAL, "E": GOLD, "N": ROSE_D, "G1": TEAL, "G2": ROSE_D, "G3": GOLD},
    line={"A": MAUVE_L, "B": BLUE_L, "C": CORAL_L,
          "MED": CORAL_L, "WAT": BLUE_L, "FOD": GOLD_L, "HYG": MAUVE_L,
          "ours": GOLD_L, "alt": ROSE_L, "base": GREY_L, "base2": "#A9A397",
          "neg": BLUE_L, "neu": GREY_L, "pos": CORAL_L,
          "infeasible": GREY_L, "band": "#E8AEB1", "peri": "#5B7BB9",
          "direct": GREY_L, "W": TEAL_L, "E": GOLD_L, "N": ROSE_D_L, "G1": TEAL_L, "G2": ROSE_D_L, "G3": GOLD_L},
    div=DIV,
    questions={
        "default": {"accent": GOLD_L, "seq": SEQ_BLUE},
        "q1": {"accent": GOLD_L, "seq": SEQ_BLUE},
        "q2": {"accent": GOLD_L, "seq": SEQ_BLUE},
        "q3": {"accent": GOLD_L, "seq": SEQ_BLUE},
        "q4": {"accent": GOLD_L, "seq": SEQ_BLUE},
    },
    cycle=["A", "B", "C"],
    swatches=SWATCHES, swatch_names=SWATCH_NAMES, band_alpha=0.35, seq_warm=SEQ_WARM,
    markers={"A": "^", "B": "s", "C": "o", "ours": "D"}, kind_shades=KIND_SHADES,
    phase_shades=PHASE_SHADES, phase_cn={"prep": "准备", "load": "装载", "hand": "交接", "fly": "飞行"},
    station_cn={"W": "W 站", "E": "E 站", "N": "N 站", "direct": "直连"},
    hatches={"charge": "////", "infeasible": "////", "shortage": "xxxx"},
)
