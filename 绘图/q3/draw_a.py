"""问题三 A 组（Q3-01 ~ Q3-16）共用的绘图小件：地图框架、服务区与 G01 符号、晕渲相乘、乡界外淡化、图例句柄。

只读 common 与 style，不改公共层。地图坐标一律经纬度，纵横比 1/cos φ₀。
"""
from __future__ import annotations

import math

import numpy as np
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path

from common import geo, io
from q3 import calc_a as A

INK = "#333333"
NEED_FC = "#4A443C"              # 需中继服务区：深色实心
AREA_EC = "#2F2F2F"
ROUTE = "#2F2F2F"


def relief(z, extent, vert_exag=4.0):
    """与 geo.hillshade 相同的晕渲系数（0–1）。"""
    lat0 = 0.5 * (extent[2] + extent[3])
    px = io.scenario().dem.px
    ls = LightSource(azdeg=315, altdeg=40)
    return ls.hillshade(z, vert_exag=vert_exag, dx=px * 111320 * math.cos(math.radians(lat0)), dy=px * 110574)


def shaded_rgb(rgb, shade, lo=0.74, k=0.32):
    """数据色 × 晕渲（同 Q1-04）：保留地形纹理而不改变色相。"""
    return np.clip(rgb[..., :3] * (lo + k * shade[..., None] ** 1.15), 0, 1)


def fade_outside(ax, extent, alpha=0.55, zorder=1.4):
    """乡界外叠白色半透明层。"""
    lo0, lo1, la0, la1 = extent
    outer = [(lo0, la0), (lo1, la0), (lo1, la1), (lo0, la1), (lo0, la0)]
    inner = geo.boundary_xy()[::-1]
    path = Path(np.vstack([outer, inner]), [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY]
                + [Path.MOVETO] + [Path.LINETO] * (len(inner) - 2) + [Path.CLOSEPOLY])
    ax.add_patch(PathPatch(path, fc="white", ec="none", alpha=alpha, zorder=zorder))


def finish_map(ax, ext, scale_km=4, scale_loc=(0.795, 0.035), north_loc=(0.955, 0.86), step=0.05, labelsize=7.5):
    geo.geo_aspect(ax, ext)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    geo.lonlat_ticks(ax, step=step)
    ax.tick_params(labelsize=labelsize)
    if scale_km:
        geo.scale_bar(ax, km=scale_km, loc=scale_loc)
    if north_loc:
        geo.north_arrow(ax, loc=north_loc)


def routes(ax, areas=None, color=ROUTE, lw=0.6, alpha=0.75, zorder=5):
    nd = geo.nodes_table()
    o = nd.loc["O01"]
    for a in areas or [x for x in nd.index if x.startswith("S")]:
        s = nd.loc[a]
        ax.plot([o.lon, s.lon], [o.lat, s.lat], color=color, lw=lw, alpha=alpha, zorder=zorder,
                solid_capstyle="round")


def areas(ax, ms=4.6, labels=True, offsets=None, fontsize=7.5, zorder=6.0, need_fc=NEED_FC, direct_fc="white"):
    """服务区：需中继的实心深色、全程直连的空心。"""
    need = set(A.need_relay())
    nd = geo.nodes_table()
    ids = [a for a in nd.index if a.startswith("S")]
    face = {a: (need_fc if a in need else direct_fc) for a in ids}
    geo.draw_areas(ax, face=face, edge=AREA_EC, ms=ms, labels=labels, offsets=offsets, fontsize=fontsize,
                   zorder=zorder, mew=0.8)


def hub(ax, label="G01", offset=(0.004, -0.005), ms=11.0, fontsize=7.5, zorder=7.5):
    return geo.draw_hub(ax, face=geo.HUB_DARK, label=label, ms=ms, offset=offset, fontsize=fontsize, zorder=zorder)


def h_hub(label="调度中心 O01 / 网关 G01", ms=9.0):
    return Line2D([], [], ls="", marker="*", ms=ms, mfc=geo.HUB_DARK, mec="white", mew=0.7, label=label)


def h_need(ms=4.6, label="需中继的服务区"):
    return Line2D([], [], ls="", marker="o", ms=ms, mfc=NEED_FC, mec=AREA_EC, mew=0.8, label=label)


def h_direct(ms=4.6, label="全程直连的服务区"):
    return Line2D([], [], ls="", marker="o", ms=ms, mfc="white", mec=AREA_EC, mew=0.8, label=label)


def h_route(label="直达航线", color=ROUTE, lw=0.6):
    return Line2D([], [], color=color, lw=lw, label=label)


def map_legend(ax, handles, loc="upper left", fontsize=7, **kw):
    style = dict(loc=loc, fontsize=fontsize, borderpad=0.45, labelspacing=0.36, handlelength=1.8, framealpha=0.92)
    style.update(kw)
    return ax.legend(handles=handles, **style)


def circle_lonlat(lon0, lat0, r_m, n=361):
    """以 (lon0, lat0) 为圆心、测地线半径 r_m 的圆（经纬度折线）。"""
    from pyproj import Geod
    g = Geod(ellps="WGS84")
    az = np.linspace(0, 360, n)
    lo, la, _ = g.fwd(np.full(n, lon0), np.full(n, lat0), az, np.full(n, r_m))
    return lo, la


def fmt_db(v: float, digits: int = 2) -> str:
    """余量等小数值的显示：接近 0 时写 “< 0.01”，避免 “+0.00”。"""
    if abs(v) < 10 ** (-digits):
        return f"< {10 ** (-digits):g}"
    return f"{v:.{digits}f}"


def fmt_int(n) -> str:
    """整数的显示：四位及以下不加空格（3325），五位及以上每三位空一格（30 961、66 868）。"""
    n = int(round(float(n)))
    return f"{n:,}".replace(",", " ") if abs(n) >= 10000 else str(n)
