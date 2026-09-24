"""视距遮挡判定（口径 §6.2）。

DEM 视为"平顶柱"；沿两端点连线的水平投影做精确网格穿越，对除两端点所在像元以外的每个像元，
连线在该像元内的高度是 t 的线性函数，最低点在 t_in 或 t_out 处；若像元高程 > 该最低高度即判遮挡。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dem import DEM
from .traverse import traverse


@dataclass(frozen=True)
class LosResult:
    blocked: bool
    clearance_m: float          # 连线相对地形的最小净空（负值表示侵入深度）
    worst_t: float              # 最小净空出现的位置参数
    worst_cell: tuple[int, int] | None


def line_of_sight(dem: DEM, lon_a: float, lat_a: float, z_a: float,
                  lon_b: float, lat_b: float, z_b: float) -> LosResult:
    path = traverse(dem, lon_a, lat_a, lon_b, lat_b)
    ra, ca = dem.cell_of(lon_a, lat_a)
    rb, cb = dem.cell_of(lon_b, lat_b)
    mask = ~(((path.rows == ra) & (path.cols == ca)) | ((path.rows == rb) & (path.cols == cb)))
    if not mask.any():
        return LosResult(False, float("inf"), float("nan"), None)
    rows, cols = path.rows[mask], path.cols[mask]
    t_in, t_out = path.t_in[mask], path.t_out[mask]
    z_in = z_a + t_in * (z_b - z_a)
    z_out = z_a + t_out * (z_b - z_a)
    line_min = np.minimum(z_in, z_out)
    clearance = line_min - dem.z[rows, cols]
    k = int(np.argmin(clearance))
    t_worst = float(t_in[k] if z_in[k] <= z_out[k] else t_out[k])
    return LosResult(bool(clearance[k] < 0), float(clearance[k]), t_worst, (int(rows[k]), int(cols[k])))
