"""地图底图（四问复用）。

坐标：直接用经纬度作图，纵横比取 1/cos(φ₀) 使东西、南北方向的距离比例一致。
图层（自下而上）：DEM 灰度晕渲 → 水体面 → 水系线 → 道路 → 乡界 → 村镇 → 航线 → 节点与标注。

常用接口：
    ext = default_extent(pad_km=1.5)
    ax = new_map_axes(fig, rect or subplot, ext)
    basemap(ax, scn, ext)                       # 一次画齐底图
    draw_route(ax, scn, ["O01", "S002", "O01"], color=..., lw=...)
    draw_nodes(ax, scn, size_by="weight")
    add_scalebar(ax, ext); add_north_arrow(ax)
"""
from __future__ import annotations

import json
import math
from functools import cache

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LightSource, Normalize
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.ticker import FuncFormatter

from ..config import get_paths
from . import style as S

KM_PER_DEG_LAT = 110.574


def km_per_deg_lon(lat: float) -> float:
    return 111.320 * math.cos(math.radians(lat))


@cache
def load_layer(name: str) -> dict:
    return json.loads((get_paths().processed / "geo" / f"{name}.geojson").read_text(encoding="utf-8"))


def boundary_bbox() -> tuple[float, float, float, float]:
    c = np.asarray(load_layer("boundary")["features"][0]["geometry"]["coordinates"][0])
    return float(c[:, 0].min()), float(c[:, 0].max()), float(c[:, 1].min()), float(c[:, 1].max())


def default_extent(pad_km: float = 1.5) -> tuple[float, float, float, float]:
    lo0, lo1, la0, la1 = boundary_bbox()
    lat_mid = 0.5 * (la0 + la1)
    dlo, dla = pad_km / km_per_deg_lon(lat_mid), pad_km / KM_PER_DEG_LAT
    return lo0 - dlo, lo1 + dlo, la0 - dla, la1 + dla


def nodes_extent(scn, pad_km: float = 1.2) -> tuple[float, float, float, float]:
    lons = [n.lon for n in scn.nodes.values()]
    lats = [n.lat for n in scn.nodes.values()]
    lat_mid = float(np.mean(lats))
    dlo, dla = pad_km / km_per_deg_lon(lat_mid), pad_km / KM_PER_DEG_LAT
    return min(lons) - dlo, max(lons) + dlo, min(lats) - dla, max(lats) + dla


# ---------------------------------------------------------------------------
# 坐标轴
# ---------------------------------------------------------------------------
def setup_map_axes(ax, extent, tick_step: float | None = None) -> None:
    lo0, lo1, la0, la1 = extent
    ax.set_xlim(lo0, lo1)
    ax.set_ylim(la0, la1)
    ax.set_aspect(1.0 / math.cos(math.radians(0.5 * (la0 + la1))))
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(S.AXIS)
        sp.set_linewidth(0.6)
    step = tick_step or (0.05 if (lo1 - lo0) > 0.15 else 0.02)
    ax.set_xticks(np.arange(math.ceil(lo0 / step) * step, lo1, step))
    ax.set_yticks(np.arange(math.ceil(la0 / step) * step, la1, step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}°E"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}°N"))
    ax.tick_params(labelsize=6.5, length=2)


# ---------------------------------------------------------------------------
# 图层
# ---------------------------------------------------------------------------
def draw_dem(ax, dem, extent, *, vert_exag: float = 1.6, zmin: float | None = None, zmax: float | None = None,
             cmap=None, alpha: float = 1.0):
    """灰度高程 + 晕渲。返回 (image, norm, cmap) 以便加色条。"""
    lo0, lo1, la0, la1 = extent
    r0 = max(int(math.floor((dem.y0 - la1) / dem.px)), 0)
    r1 = min(int(math.ceil((dem.y0 - la0) / dem.px)), dem.z.shape[0])
    c0 = max(int(math.floor((lo0 - dem.x0) / dem.px)), 0)
    c1 = min(int(math.ceil((lo1 - dem.x0) / dem.px)), dem.z.shape[1])
    z = dem.z[r0:r1, c0:c1]
    lat_mid = dem.y0 - (0.5 * (r0 + r1)) * dem.px
    dx = dem.px * km_per_deg_lon(lat_mid) * 1000
    dy = dem.px * KM_PER_DEG_LAT * 1000
    cmap = cmap or S.seq_cmap("gray")
    norm = Normalize(vmin=zmin if zmin is not None else float(np.percentile(z, 1)),
                     vmax=zmax if zmax is not None else float(np.percentile(z, 99.5)))
    ls = LightSource(azdeg=315, altdeg=40)
    rgb = ls.shade(z, cmap=cmap, norm=norm, blend_mode="soft", vert_exag=vert_exag, dx=dx, dy=dy)
    img_ext = (dem.x0 + c0 * dem.px, dem.x0 + c1 * dem.px, dem.y0 - r1 * dem.px, dem.y0 - r0 * dem.px)
    im = ax.imshow(rgb, extent=img_ext, origin="upper", interpolation="bilinear", zorder=0, alpha=alpha)
    return im, norm, cmap


def _clip_lines(coords_list, extent):
    lo0, lo1, la0, la1 = extent
    out = []
    for c in coords_list:
        a = np.asarray(c)
        if a[:, 0].max() < lo0 or a[:, 0].min() > lo1 or a[:, 1].max() < la0 or a[:, 1].min() > la1:
            continue
        out.append(a)
    return out


def draw_water(ax, extent, *, fill: str = S.WATER_FILL, line: str = S.WATER_LINE) -> None:
    patches = []
    for f in load_layer("water_surfaces")["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for rings in polys:
            patches.append(MplPolygon(np.asarray(rings[0]), closed=True))
    ax.add_collection(PatchCollection(patches, facecolor=fill, edgecolor=line, linewidths=0.3, zorder=1))
    widths = {"河流": 0.9, "溪流": 0.5, "排水沟": 0.35, "渠道": 0.35}
    for cls, lw in widths.items():
        segs = [f["geometry"]["coordinates"] for f in load_layer("waterways")["features"]
                if f["properties"]["class"] == cls]
        segs = _clip_lines(segs, extent)
        if segs:
            ax.add_collection(LineCollection(segs, colors=line, linewidths=lw, zorder=1.1, capstyle="round"))


ROAD_TIERS = {
    1: (["高速公路", "高速公路匝道", "干线公路", "干线公路连接线"], 1.1, "#6f6e69"),
    2: (["主要道路", "主要道路连接线", "次要道路", "次要道路连接线"], 0.8, "#7d7c77"),
    3: (["一般道路", "普通道路"], 0.5, "#8a8984"),
    4: (["居住区道路", "服务通道", "生活街道", "农林作业道路", "步行街", "人行步道", "小径", "在建道路", "公路服务区"],
        0.25, "#a3a29c"),
}
ROAD_TIER_NAMES = {1: "高速与干线公路", 2: "主要/次要道路", 3: "一般道路", 4: "村内与作业道路"}


def draw_roads(ax, extent, tiers=(1, 2, 3, 4), alpha: float = 0.9) -> None:
    feats = load_layer("roads")["features"]
    for tier in sorted(tiers, reverse=True):
        classes, lw, color = ROAD_TIERS[tier]
        segs = _clip_lines([f["geometry"]["coordinates"] for f in feats if f["properties"]["class"] in classes], extent)
        if segs:
            ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, alpha=alpha, zorder=1.5 + 0.1 * (5 - tier),
                                             capstyle="round", joinstyle="round"))


def draw_boundary(ax, *, lw: float = 1.1, color: str = S.BOUNDARY, halo: bool = True) -> None:
    c = np.asarray(load_layer("boundary")["features"][0]["geometry"]["coordinates"][0])
    if halo:
        ax.plot(c[:, 0], c[:, 1], color="#ffffff", lw=lw + 1.6, alpha=0.8, zorder=2, solid_joinstyle="round")
    ax.plot(c[:, 0], c[:, 1], color=color, lw=lw, zorder=2.1, solid_joinstyle="round")


def draw_settlements(ax, extent, *, label_inside: bool = True, show_outside: bool = True, fontsize: float = 5.5,
                     avoid: list[tuple[float, float]] | None = None, avoid_km: float = 0.9) -> None:
    """村镇点。avoid 给出需要避让的点（如服务区），其 avoid_km 范围内的村镇不标注名称（服务区名已含村名）。"""
    lo0, lo1, la0, la1 = extent
    halo = [pe.withStroke(linewidth=1.6, foreground="#ffffff", alpha=0.85)]
    kx = km_per_deg_lon(0.5 * (la0 + la1))
    for f in load_layer("settlements")["features"]:
        lon, lat = f["geometry"]["coordinates"]
        if not (lo0 <= lon <= lo1 and la0 <= lat <= la1):
            continue
        p = f["properties"]
        inside = p["location"] == "乡内"
        if not inside and not show_outside:
            continue
        ax.scatter(lon, lat, s=7 if inside else 3, facecolor="#ffffff" if inside else S.MUTED,
                   edgecolor=S.INK_2 if inside else "none", linewidths=0.5, zorder=3)
        near = any(math.hypot((lon - x) * kx, (lat - y) * KM_PER_DEG_LAT) < avoid_km for x, y in (avoid or []))
        if inside and label_inside and not near:
            ax.annotate(p["name"], (lon, lat), xytext=(2.5, -2.5), textcoords="offset points", fontsize=fontsize,
                        color=S.INK_2, ha="left", va="top", zorder=3.1, path_effects=halo)


# 服务区标注的默认偏移（点），参照题目图 1 的版式，避免与航线、邻点重叠
LABEL_OFFSETS = {
    "O01": (0, -8, "center", "top"), "S001": (6, -5, "left", "top"), "S002": (6, 4, "left", "bottom"),
    "S003": (-6, -5, "right", "top"), "S004": (0, 7, "center", "bottom"), "S005": (6, -5, "left", "top"),
    "S006": (6, 5, "left", "bottom"), "S007": (-6, -5, "right", "top"), "S008": (-6, 5, "right", "bottom"),
    "S009": (6, -5, "left", "top"), "S010": (6, 4, "left", "bottom"), "S011": (-6, -5, "right", "top"),
    "S012": (-6, 5, "right", "bottom"), "S013": (6, 5, "left", "bottom"), "S014": (6, 5, "left", "bottom"),
    "S015": (-6, 5, "right", "bottom"),
}


def area_weights(scn) -> dict[str, float]:
    return {a: sum(b.weight_kg for b in scn.boxes_by_area[a]) for a in scn.area_ids}


def draw_nodes(ax, scn, *, size_by: str | None = "weight", label: bool = True, fontsize: float = 7,
               area_color: str = "#2d3338", depot_color: str = S.INK, extra_label: dict | None = None,
               highlight: dict | None = None, zorder: float = 6) -> None:
    """O01 用星形，服务区用圆点（面积 ∝ 需求质量），带 2px 白色描边环。"""
    halo = [pe.withStroke(linewidth=2.2, foreground="#ffffff", alpha=0.9)]
    w = area_weights(scn)
    for a in scn.area_ids:
        n = scn.nodes[a]
        s = 14 + 0.55 * w[a] if size_by == "weight" else 22
        col = (highlight or {}).get(a, area_color)
        ax.scatter(n.lon, n.lat, s=s, facecolor=col, edgecolor="#ffffff", linewidths=1.0, zorder=zorder)
        if label:
            dx, dy, ha, va = LABEL_OFFSETS.get(a, (5, 5, "left", "bottom"))
            txt = a + ((extra_label or {}).get(a, ""))
            ax.annotate(txt, (n.lon, n.lat), xytext=(dx, dy), textcoords="offset points", fontsize=fontsize,
                        color=S.INK, ha=ha, va=va, zorder=zorder + 0.1, path_effects=halo)
    d = scn.depot
    ax.scatter(d.lon, d.lat, s=120, marker="*", facecolor=depot_color, edgecolor="#ffffff", linewidths=0.9,
               zorder=zorder + 0.2)
    if label:
        dx, dy, ha, va = LABEL_OFFSETS["O01"]
        ax.annotate("O01 调度中心/G01", (d.lon, d.lat), xytext=(dx, dy), textcoords="offset points",
                    fontsize=fontsize, color=S.INK, ha=ha, va=va, fontweight="bold", zorder=zorder + 0.3,
                    path_effects=halo)


def draw_route(ax, scn, route, *, color: str = S.ACCENT, lw: float = 1.5, alpha: float = 1.0, zorder: float = 4,
               arrow: bool = False) -> None:
    """按节点序列画直线航段（水平直线，口径 §2.2）。"""
    pts = np.array([[scn.nodes[n].lon, scn.nodes[n].lat] for n in route])
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=alpha, zorder=zorder, solid_capstyle="round")
    if arrow:
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:], strict=True):
            xm, ym = x0 + 0.55 * (x1 - x0), y0 + 0.55 * (y1 - y0)
            ax.annotate("", xy=(xm + 0.01 * (x1 - x0), ym + 0.01 * (y1 - y0)), xytext=(xm, ym),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=0, mutation_scale=7), zorder=zorder)


# ---------------------------------------------------------------------------
# 地图要素
# ---------------------------------------------------------------------------
def add_scalebar(ax, extent, length_km: float = 2.0, loc: tuple[float, float] = (0.04, 0.05)) -> None:
    lo0, lo1, la0, la1 = extent
    lat = la0 + loc[1] * (la1 - la0)
    x0 = lo0 + loc[0] * (lo1 - lo0)
    dlon = length_km / km_per_deg_lon(lat)
    h = 0.006 * (la1 - la0)
    halo = [pe.withStroke(linewidth=2, foreground="#ffffff", alpha=0.9)]
    for k in range(2):
        seg = dlon / 2
        ax.add_patch(MplPolygon([[x0 + k * seg, lat], [x0 + (k + 1) * seg, lat], [x0 + (k + 1) * seg, lat + h],
                                 [x0 + k * seg, lat + h]], closed=True, facecolor=S.INK if k == 0 else "#ffffff",
                                edgecolor=S.INK, linewidth=0.6, zorder=8))
    for frac, txt in [(0, "0"), (0.5, f"{length_km / 2:g}"), (1, f"{length_km:g} km")]:
        ax.text(x0 + frac * dlon, lat + 2.4 * h, txt, ha="center", va="bottom", fontsize=6.5, color=S.INK, zorder=8,
                path_effects=halo)


def add_north_arrow(ax, loc: tuple[float, float] = (0.955, 0.87), size: float = 0.06) -> None:
    x, y = loc
    tri = MplPolygon([[x, y + size], [x - size * 0.28, y], [x, y + size * 0.28], [x + size * 0.28, y]],
                     closed=True, transform=ax.transAxes, facecolor=S.INK, edgecolor="#ffffff", linewidth=0.6,
                     zorder=8)
    ax.add_patch(tri)
    ax.text(x, y + size * 1.12, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
            fontweight="bold", color=S.INK, zorder=8,
            path_effects=[pe.withStroke(linewidth=2, foreground="#ffffff")])


def basemap(ax, scn, extent=None, *, dem: bool = True, water: bool = True, roads: bool = True,
            road_tiers=(1, 2, 3, 4), settlements: bool = True, label_settlements: bool = False,
            boundary: bool = True, dem_alpha: float = 1.0, vert_exag: float = 1.6, tick_step: float | None = None):
    """一次画齐底图（不含节点）。返回 (extent, dem_norm, dem_cmap)。"""
    extent = extent or default_extent()
    setup_map_axes(ax, extent, tick_step)
    norm = cmap = None
    if dem:
        _, norm, cmap = draw_dem(ax, scn.dem, extent, vert_exag=vert_exag, alpha=dem_alpha)
    if water:
        draw_water(ax, extent)
    if roads:
        draw_roads(ax, extent, road_tiers)
    if boundary:
        draw_boundary(ax)
    if settlements:
        draw_settlements(ax, extent, label_inside=label_settlements,
                         avoid=[(n.lon, n.lat) for n in scn.nodes.values()])
    return extent, norm, cmap
