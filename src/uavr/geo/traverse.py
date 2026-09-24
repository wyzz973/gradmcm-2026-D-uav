"""线段经过的 DEM 像元：Amanatides–Woo 精确网格穿越（口径 §2.2）。

- 在连续像元坐标 (col_f, row_f) 中沿直线前进，逐个记录穿过的像元及其参数区间 [t_in, t_out]，
  t ∈ [0, 1] 为线段参数（0 为起点、1 为终点）。
- 恰好穿过像元角点时，两侧相邻像元以零长度区间计入（supercover，偏保守）。
- 两端点所在像元（按 floor 定义）一定计入。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .dem import DEM

_EPS = 1e-12


@dataclass(frozen=True)
class CellPath:
    rows: np.ndarray    # int
    cols: np.ndarray    # int
    t_in: np.ndarray    # float，进入像元的参数
    t_out: np.ndarray   # float，离开像元的参数（零长度触碰时 t_in == t_out）

    def __len__(self) -> int:
        return len(self.rows)

    def values(self, dem: DEM) -> np.ndarray:
        return dem.z[self.rows, self.cols]

    def unique_cells(self) -> set[tuple[int, int]]:
        return set(zip(self.rows.tolist(), self.cols.tolist(), strict=True))


def traverse_frac(c0: float, r0: float, c1: float, r1: float) -> CellPath:
    """在连续像元坐标中穿越，返回经过的像元序列。"""
    dc, dr = c1 - c0, r1 - r0
    ci, ri = math.floor(c0), math.floor(r0)
    ce, re = math.floor(c1), math.floor(r1)
    sc = (dc > 0) - (dc < 0)
    sr = (dr > 0) - (dr < 0)
    if sc:
        tmc = ((ci + (1 if sc > 0 else 0)) - c0) / dc
        tdc = 1.0 / abs(dc)
    else:
        tmc = tdc = math.inf
    if sr:
        tmr = ((ri + (1 if sr > 0 else 0)) - r0) / dr
        tdr = 1.0 / abs(dr)
    else:
        tmr = tdr = math.inf

    rows, cols, tin, tout = [], [], [], []

    def add(r, c, a, b):
        rows.append(r)
        cols.append(c)
        tin.append(a)
        tout.append(b)

    t_cur = 0.0
    guard = 0
    while True:
        t_next = min(tmc, tmr)
        if t_next >= 1.0 - _EPS:
            add(ri, ci, t_cur, 1.0)
            break
        add(ri, ci, t_cur, t_next)
        if abs(tmc - tmr) <= _EPS:          # 恰好穿过角点
            add(ri, ci + sc, t_next, t_next)
            add(ri + sr, ci, t_next, t_next)
            ci += sc
            ri += sr
            tmc += tdc
            tmr += tdr
        elif tmc < tmr:
            ci += sc
            tmc += tdc
        else:
            ri += sr
            tmr += tdr
        t_cur = t_next
        guard += 1
        if guard > 10_000_000:
            raise RuntimeError("网格穿越未终止")
    if (ri, ci) != (re, ce):                # 终点恰在像元边界上：补上 floor 定义的终点像元
        add(re, ce, 1.0, 1.0)
    return CellPath(np.array(rows, int), np.array(cols, int), np.array(tin), np.array(tout))


def traverse(dem: DEM, lon0: float, lat0: float, lon1: float, lat1: float) -> CellPath:
    """两点（经纬度）之间直线经过的像元。"""
    c0, r0 = dem.frac_index(lon0, lat0)
    c1, r1 = dem.frac_index(lon1, lat1)
    return traverse_frac(float(c0), float(r0), float(c1), float(r1))
