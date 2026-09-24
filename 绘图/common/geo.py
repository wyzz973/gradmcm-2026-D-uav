"""地图公共层（四问共用）：DEM 晕渲底图、乡界、水系、道路、村镇、比例尺、指北针、经纬度刻度。

坐标一律用经纬度（度）作数据坐标，坐标区纵横比设为 1/cos(φ0)，使东西、南北方向的 1 km 等长。
地形底色用暖灰色系（色板暖灰派生）与晕渲柔光混合；水体用长春花蓝派生色；乡界外整体淡化，突出研究区。
"""
from __future__ import annotations

import math

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter

from common import io

# 地图专用中性色（由色板暖灰、长春花蓝派生，不占用任何类别色）
TERRAIN = ["#F8F6F3", "#ECE8E2", "#DDD6CC", "#C9BFB2", "#B3A798"]
WATER_FILL, WATER_LINE = "#DDE6F5", "#8FA8D8"
ROAD_MAJOR, ROAD_MINOR = "#B3ABA0", "#CFC9C0"
BOUNDARY = "#5E574E"
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

_MAJOR = {"高速公路", "干线公路", "主要道路", "干线公路连接线", "主要道路连接线"}
_MINOR = {"次要道路", "一般道路", "普通道路", "次要道路连接线", "在建道路", "农林作业道路"}


# ---------------------------------------------------------------------------
# 范围与坐标
# ---------------------------------------------------------------------------
def boundary_xy() -> np.ndarray:
    g = io.geo_layer("boundary")["features"][0]["geometry"]
    ring = g["coordinates"][0] if g["type"] == "Polygon" else g["coordinates"][0][0]
    return np.asarray(ring, float)


def study_extent(margin_deg: float = 0.01) -> tuple[float, float, float, float]:
    b = boundary_xy()
    return (b[:, 0].min() - margin_deg, b[:, 0].max() + margin_deg,
            b[:, 1].min() - margin_deg, b[:, 1].max() + margin_deg)


def geo_aspect(ax, extent) -> float:
    lat0 = 0.5 * (extent[2] + extent[3])
    k = 1 / math.cos(math.radians(lat0))
    ax.set_aspect(k)
    return k


def lonlat_ticks(ax, step: float = 0.05, ndigits: int = 2) -> None:
    lo0, lo1 = ax.get_xlim()
    la0, la1 = ax.get_ylim()
    ax.set_xticks(np.arange(math.ceil(lo0 / step) * step, lo1 + 1e-9, step))
    ax.set_yticks(np.arange(math.ceil(la0 / step) * step, la1 + 1e-9, step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.{ndigits}f}°E"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.{ndigits}f}°N"))


# ---------------------------------------------------------------------------
# 图层
# ---------------------------------------------------------------------------
def dem_crop(extent):
    dem = io.scenario().dem
    lo0, lo1, la0, la1 = extent
    (r0, c0), (r1, c1) = dem.cell_of(lo0, la1), dem.cell_of(lo1, la0)
    r0, c0 = max(int(r0), 0), max(int(c0), 0)
    r1, c1 = min(int(r1) + 1, dem.shape[0]), min(int(c1) + 1, dem.shape[1])
    z = dem.z[r0:r1, c0:c1]
    ext = (dem.x0 + c0 * dem.px, dem.x0 + c1 * dem.px, dem.y0 - r1 * dem.px, dem.y0 - r0 * dem.px)
    return z, ext


def hillshade(ax, extent, cmap=None, vmin=None, vmax=None, vert_exag=4.0, zorder=0, fade_outside=0.55):
    """DEM 晕渲 + 分层设色（柔光混合）；fade_outside > 0 时乡界外叠白色半透明层淡化。"""
    z, ext = dem_crop(extent)
    lat0 = 0.5 * (ext[2] + ext[3])
    px = io.scenario().dem.px
    dx = px * 111320 * math.cos(math.radians(lat0))
    dy = px * 110574
    cm = cmap or LinearSegmentedColormap.from_list("terrain_warm", TERRAIN)
    vmin = np.percentile(z, 1) if vmin is None else vmin
    vmax = np.percentile(z, 99.5) if vmax is None else vmax
    ls = LightSource(azdeg=315, altdeg=40)
    shade = ls.hillshade(z, vert_exag=vert_exag, dx=dx, dy=dy)
    tint = cm(np.clip((z - vmin) / (vmax - vmin), 0, 1))[..., :3]
    rgb = np.clip(tint * (0.60 + 0.46 * shade[..., None] ** 1.15), 0, 1)
    im = ax.imshow(rgb, extent=ext, origin="upper", interpolation="bilinear", zorder=zorder, rasterized=True)
    if fade_outside:
        outer = [(ext[0], ext[2]), (ext[1], ext[2]), (ext[1], ext[3]), (ext[0], ext[3]), (ext[0], ext[2])]
        inner = boundary_xy()[::-1]
        path = Path(np.vstack([outer, inner]), [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY]
                    + [Path.MOVETO] + [Path.LINETO] * (len(inner) - 2) + [Path.CLOSEPOLY])
        ax.add_patch(PathPatch(path, fc="white", ec="none", alpha=fade_outside, zorder=zorder + 0.1))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    return im


def draw_boundary(ax, zorder=4, lw=1.0):
    b = boundary_xy()
    ax.plot(b[:, 0], b[:, 1], color="white", lw=lw + 1.6, zorder=zorder - 0.1, solid_capstyle="round")
    return ax.plot(b[:, 0], b[:, 1], color=BOUNDARY, lw=lw, zorder=zorder, solid_capstyle="round")[0]


def _lines(features, keep=None):
    segs = []
    for f in features:
        if keep is not None and not keep(f["properties"]):
            continue
        g = f["geometry"]
        parts = [g["coordinates"]] if g["type"] == "LineString" else g["coordinates"]
        segs += [np.asarray(p, float) for p in parts if len(p) >= 2]
    return segs


def draw_water(ax, zorder=1.5):
    for f in io.geo_layer("water_surfaces")["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for rings in polys:
            ax.add_patch(Polygon(np.asarray(rings[0]), closed=True, fc=WATER_FILL, ec=WATER_LINE, lw=0.3,
                                 zorder=zorder))
    feats = io.geo_layer("waterways")["features"]
    big = _lines(feats, lambda p: p["class"] == "河流")
    small = _lines(feats, lambda p: p["class"] != "河流")
    ax.add_collection(LineCollection(small, colors=WATER_LINE, linewidths=0.35, alpha=0.8, zorder=zorder))
    ax.add_collection(LineCollection(big, colors=WATER_LINE, linewidths=0.8, zorder=zorder))


def draw_roads(ax, zorder=1.8):
    feats = io.geo_layer("roads")["features"]
    minor = _lines(feats, lambda p: p["class"] in _MINOR)
    major = _lines(feats, lambda p: p["class"] in _MAJOR)
    ax.add_collection(LineCollection(minor, colors=ROAD_MINOR, linewidths=0.35, zorder=zorder))
    ax.add_collection(LineCollection(major, colors=ROAD_MAJOR, linewidths=0.75, zorder=zorder))


def draw_settlements(ax, inside_only=True, zorder=2.2, size=2.2):
    pts = [f["geometry"]["coordinates"] for f in io.geo_layer("settlements")["features"]
           if (f["properties"]["location"] == "乡内" or not inside_only)]
    if pts:
        p = np.asarray(pts)
        ax.plot(p[:, 0], p[:, 1], ls="", marker="o", ms=size, mfc="#A39B90", mec="white", mew=0.3, zorder=zorder,
                label="_legend_settle")


def basemap(ax, extent=None, roads=True, water=True, settlements=True, fade_outside=0.55):
    """常用底图：晕渲地形 + 水系 + 道路 + 村镇 + 乡界。返回使用的范围。"""
    extent = extent or study_extent()
    hillshade(ax, extent, fade_outside=fade_outside)
    if water:
        draw_water(ax)
    if roads:
        draw_roads(ax)
    if settlements:
        draw_settlements(ax)
    draw_boundary(ax)
    geo_aspect(ax, extent)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    return extent


# ---------------------------------------------------------------------------
# 地图元素
# ---------------------------------------------------------------------------
def scale_bar(ax, km: float = 2.0, loc=(0.04, 0.05), height_frac=0.008, zorder=8):
    """两段黑白比例尺（左下角），长度按所在纬度换算。"""
    lo0, lo1 = ax.get_xlim()
    la0, la1 = ax.get_ylim()
    lat = la0 + loc[1] * (la1 - la0)
    deg = km / (111.32 * math.cos(math.radians(lat)))
    x0 = lo0 + loc[0] * (lo1 - lo0)
    y0 = lat
    h = height_frac * (la1 - la0)
    for k, fc in enumerate(("#333333", "white")):
        ax.add_patch(Polygon([(x0 + k * deg / 2, y0), (x0 + (k + 1) * deg / 2, y0), (x0 + (k + 1) * deg / 2, y0 + h),
                              (x0 + k * deg / 2, y0 + h)], closed=True, fc=fc, ec="#333333", lw=0.5, zorder=zorder))
    for v, xx in ((0, x0), (km / 2, x0 + deg / 2), (km, x0 + deg)):
        ax.text(xx, y0 + 2.2 * h, f"{v:g}", ha="center", va="bottom", fontsize=7, zorder=zorder, path_effects=HALO)
    ax.text(x0 + deg + 0.012 * (lo1 - lo0), y0 + h / 2, "km", ha="left", va="center", fontsize=7, zorder=zorder,
            path_effects=HALO)


def north_arrow(ax, loc=(0.95, 0.90), size=0.055, zorder=8):
    lo0, lo1 = ax.get_xlim()
    la0, la1 = ax.get_ylim()
    x = lo0 + loc[0] * (lo1 - lo0)
    y = la0 + loc[1] * (la1 - la0)
    h = size * (la1 - la0)
    w = 0.022 * (lo1 - lo0)
    ax.add_patch(Polygon([(x, y + h), (x - w, y - 0.1 * h), (x, y + 0.18 * h)], closed=True, fc="#333333",
                         ec="#333333", lw=0.5, zorder=zorder))
    ax.add_patch(Polygon([(x, y + h), (x + w, y - 0.1 * h), (x, y + 0.18 * h)], closed=True, fc="white",
                         ec="#333333", lw=0.5, zorder=zorder))
    ax.text(x, y + h * 1.12, "N", ha="center", va="bottom", fontsize=8, zorder=zorder, path_effects=HALO)
