"""问题三绘图 b 组（Q3-17 ~ Q3-36）共用的绘图小件：中性作业阶段色、中继阶段色、时间轴、矩阵图例。

配色约定（与 style/palettes.py 的语义一致）：
- 保障方式 direct / W / E / N 用 pal.fill / pal.line 同名键；
- 以通信为主题的图里运输机不用机型色，改用中性暖灰按作业阶段明度区分（准备最深 → 飞行最浅）；
- 中继架次：准备 = 中性深灰（与运输机准备同色），转场飞行 = 站点色浅调，建链 = 站点描边色，值守 = 站点填充色。
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator

from q3 import data as D
from style.palettes import kind_shades

MM = 1 / 25.4
STATION_ORDER = ["W", "E", "N"]
TICK_S = 1000                                    # 调度类图时间轴主刻度（s）
INK = "#3A3A3A"
MUTED = "#6B665E"                                # 次要文字（直接标注）
NEUTRAL = dict(zip(("prep", "load", "hand", "fly"), kind_shades("#867E6F", chroma=10), strict=True))
GROUND_LINE = "#B7B1A7"                          # 地面准备与装载（细线）
TURN_FC = "#F4F3F1"                              # 周转（中继机落地后 300 s）
PHASE_CN = {"prep": "准备", "load": "装载", "hand": "投送", "fly": "飞行"}
KIND_GROUP = {"prep": "prep", "load": "load", "climb": "fly", "cruise": "fly", "descent": "fly", "handover": "hand"}


def mix(c: str, a: float, base: str = "#FFFFFF") -> str:
    """c 与 base 按 a : (1 − a) 线性混合（a = 1 为原色）。"""
    x, y = np.asarray(to_rgb(c)), np.asarray(to_rgb(base))
    return to_hex(a * x + (1 - a) * y)


def relay_colors(pal, st: str) -> dict[str, str]:
    """中继架次各阶段的颜色。"""
    return {"prep": NEUTRAL["prep"], "transit": mix(pal.fill[st], 0.42), "link": pal.line[st],
            "service": pal.fill[st]}


def relay_segments(r) -> list[tuple[str, float, float]]:
    """中继架次的阶段段落：准备、转场（去程）、建链、值守、转场（返程）。零时长阶段略去。"""
    segs = [("prep", r.start_s, r.takeoff_s), ("transit", r.takeoff_s, r.arrive_s),
            ("link", r.arrive_s, r.link_ready_s), ("service", r.link_ready_s, r.service_end_s),
            ("transit", r.service_end_s, r.return_s)]
    return [(k, a, b) for k, a, b in segs if b - a > 1e-9]


def relay_phase_energy(r) -> dict[str, float]:
    """中继架次各段能耗（kWh）：去程（准备后的爬升 + 巡航 + 下降）、建链、值守、返程。"""
    out = {"out": 0.0, "link": 0.0, "service": 0.0, "back": 0.0}
    seen_service = False
    for ph in r.phases:
        if ph.kind == "service":
            out["service"] += ph.energy_kwh
            seen_service = True
        elif ph.kind == "link":
            out["link"] += ph.energy_kwh
        elif ph.kind in ("climb", "cruise", "descent"):
            out["back" if seen_service else "out"] += ph.energy_kwh
    return out


def time_axis(ax, t_max: float, label: str = "时刻 / s", step: float = TICK_S, t_min: float = 0.0,
              minor: float | None = None):
    """时间轴：主刻度每 step 秒，范围 [t_min, t_max]；底轴线截到最后一个刻度。"""
    ax.set_xlim(t_min, t_max)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    if minor:
        ax.xaxis.set_minor_locator(MultipleLocator(minor))
    ax.set_xlabel(label)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}")


def mode_handles(pal, modes=("direct", "W", "E", "N"), h=None):
    """保障方式图例色块。"""
    return [Rectangle((0, 0), 1, 1, fc=pal.fill[m], ec=pal.line[m] if m == "direct" else "none", lw=0.4,
                      label=D.MODE_CN[m]) for m in modes]


def switch_handle(ms: float = 4.2):
    return Line2D([], [], ls="", marker="v", ms=ms, mfc=INK, mec="white", mew=0.4, label="途中切换")


def matrix_legend(ax, rows, cols, style, bbox, row_labels=None, col_labels=None, fontsize=7.5, cell=(0.76, 0.6),
                  transform=None):
    """行 × 列的色块矩阵图例（画在内嵌坐标区里，bbox 为 [x0, y0, 宽, 高]，默认坐标区比例）。

    style(row, col) 返回 Rectangle 的关键字（fc、ec、lw、ls、hatch 等）或颜色字符串；None 表示空格。"""
    lg = ax.inset_axes(list(bbox), transform=transform) if transform is not None else ax.inset_axes(list(bbox))
    lg.set_axis_off()
    lg.set_xlim(0, len(cols) + 1.0)
    lg.set_ylim(0, len(rows) + 1.0)
    for j, c in enumerate(cols):
        lg.text(1.5 + j, len(rows) + 0.5, (col_labels or {}).get(c, c), ha="center", va="center", fontsize=fontsize)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        lg.text(0.95, y + 0.5, (row_labels or {}).get(r, r), ha="right", va="center", fontsize=fontsize)
        for j, c in enumerate(cols):
            kw = style(r, c)
            if kw is None:
                continue
            kw = {"fc": kw, "ec": "none"} if isinstance(kw, str) else {"ec": "none", "lw": 0.5, **kw}
            lg.add_patch(Rectangle((1.5 + j - cell[0] / 2, y + 0.5 - cell[1] / 2), cell[0], cell[1], **kw))
    return lg


def short(sid: str) -> str:
    """Q3-T020 → T020；Q3-RS001 → RS001。"""
    return sid.split("-")[-1]


def fmt_s(v: float, nd: int = 1) -> str:
    """数值统一写法：不加千位分隔（如 5931.6）。"""
    return f"{v:.{nd}f}"


# ---------------------------------------------------------------------------
# 冲积图小件（与 Q1-20 同一画法）
# ---------------------------------------------------------------------------
def band(ax, x0, x1, a0, b0, a1, b1, color, alpha=0.75, zorder=1.0, n=64):
    """从 x0 处的竖直区间 [a0, b0] 平滑过渡到 x1 处的 [a1, b1]（smoothstep 曲线）。"""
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


# ---------------------------------------------------------------------------
# Q3-23 与 Q3-27 上下拼接用的公共画布（同宽、同左右边距、同横轴范围）
# ---------------------------------------------------------------------------
PAIR = dict(width_mm=160, left_mm=17, right_mm=37, bottom_mm=10, top_mm=3)
PAIR_SORTIE = "Q3-T020"
TERRAIN_FC, TERRAIN_EC = "#E5DFD7", "#9A9186"


def pair_xlim(sortie) -> tuple[float, float]:
    """代表架次的横轴范围：起飞前 50 s 到返回后 30 s，取整到 50 s。"""
    return 50 * np.floor((sortie.takeoff_s - 50) / 50), 50 * np.ceil((sortie.return_s + 30) / 50)


def pair_time_axis(ax, sortie):
    a, b = pair_xlim(sortie)
    time_axis(ax, b, t_min=a, step=500, minor=100)
