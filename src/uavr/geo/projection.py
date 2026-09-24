"""坐标与距离（口径 §2.1）。

- 水平距离：WGS84 椭球面测地线长度（pyproj.Geod，Karney 算法）。
- 平面坐标：UTM 49N（EPSG:32649），只用于出图与局部几何；本区域比例因子 1.000004–1.000032，
  UTM 距离与测地线长度相差 ≤ 30 ppm（2.6 km 约 8 cm）。
"""
from __future__ import annotations

from functools import cache

import numpy as np
from pyproj import Geod, Transformer

_GEOD = Geod(ellps="WGS84")


def geodesic_distance(lon1, lat1, lon2, lat2) -> float:
    """两点间 WGS84 测地线长度（米）。"""
    return float(_GEOD.inv(lon1, lat1, lon2, lat2)[2])


@cache
def _fwd(src: str = "EPSG:4326", dst: str = "EPSG:32649") -> Transformer:
    return Transformer.from_crs(src, dst, always_xy=True)


@cache
def _inv(src: str = "EPSG:4326", dst: str = "EPSG:32649") -> Transformer:
    return Transformer.from_crs(dst, src, always_xy=True)


def to_xy(lon, lat):
    """经纬度（度）→ UTM 49N（米）。标量或数组。"""
    x, y = _fwd().transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    return x, y


def to_lonlat(x, y):
    """UTM 49N（米）→ 经纬度（度）。"""
    lon, lat = _inv().transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return lon, lat


def horizontal_distance(lon1, lat1, lon2, lat2) -> float:
    x1, y1 = to_xy(lon1, lat1)
    x2, y2 = to_xy(lon2, lat2)
    return float(np.hypot(x2 - x1, y2 - y1))
