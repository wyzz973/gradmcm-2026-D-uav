"""30 m DEM 访问。

栅格为 EPSG:4326、像元 1/3600°。transform 为 GDAL 仿射 (a, b, c, d, e, f)：
lon = c + a·col，lat = f + e·row（像元左上角），其中 a = Δ、e = −Δ。
连续像元坐标：col_f = (lon − c)/Δ，row_f = (f − lat)/Δ；像元索引取 floor（口径 §2.1）。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class DEM:
    z: np.ndarray          # (nrows, ncols) 高程，m
    x0: float              # 左边界经度（像元边缘）
    y0: float              # 上边界纬度（像元边缘）
    px: float              # 像元大小，度
    nodata: float

    @property
    def shape(self) -> tuple[int, int]:
        return self.z.shape

    @property
    def extent_edges(self) -> tuple[float, float, float, float]:
        """(lon_min, lon_max, lat_min, lat_max)，按像元边缘。"""
        nr, nc = self.z.shape
        return self.x0, self.x0 + nc * self.px, self.y0 - nr * self.px, self.y0

    @property
    def extent_centers(self) -> tuple[float, float, float, float]:
        lo0, lo1, la0, la1 = self.extent_edges
        h = self.px / 2
        return lo0 + h, lo1 - h, la0 + h, la1 - h

    # --- 坐标换算 ---
    def frac_index(self, lon, lat):
        """连续像元坐标 (col_f, row_f)。"""
        return (np.asarray(lon, float) - self.x0) / self.px, (self.y0 - np.asarray(lat, float)) / self.px

    def cell_of(self, lon, lat):
        c, r = self.frac_index(lon, lat)
        return np.floor(r).astype(int), np.floor(c).astype(int)

    def cell_center(self, row, col):
        return self.x0 + (np.asarray(col) + 0.5) * self.px, self.y0 - (np.asarray(row) + 0.5) * self.px

    def contains(self, lon, lat) -> np.ndarray:
        r, c = self.cell_of(lon, lat)
        nr, nc = self.z.shape
        return (r >= 0) & (r < nr) & (c >= 0) & (c < nc)

    def value_at(self, lon, lat):
        """所在像元的高程（平顶柱模型）。越界报错。"""
        r, c = self.cell_of(lon, lat)
        if not np.all(self.contains(lon, lat)):
            raise ValueError("坐标超出 DEM 覆盖范围")
        return self.z[r, c]


def dem_from_raw(raw: dict) -> DEM:
    a, _b, c, _d, e, f = raw["transform"]
    if not np.isclose(a, -e):
        raise ValueError("DEM 像元非正方形")
    return DEM(z=raw["dem"], x0=float(c), y0=float(f), px=float(a), nodata=raw["nodata"])


@lru_cache(maxsize=1)
def load_dem() -> DEM:
    from ..config import get_paths
    from ..io.raw import read_dem_mat

    return dem_from_raw(read_dem_mat(get_paths().dem_mat))
