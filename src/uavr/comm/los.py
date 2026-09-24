"""视距判定的"最低可见海拔"（MVA）表达（口径 §6.2）。

口径：DEM 为平顶柱；沿两端点连线的水平投影做精确网格穿越，除两端点所在像元外，若某像元高程
h_c > min(z(t_in), z(t_out)) 即判遮挡，z(t) = z_O + t (z_T − z_O)。

对固定观测点 O（海拔 z_O）与目标水平位置 T，逐像元解出"不遮挡所需的目标海拔"：
    z_T ≥ z_O + (h_c − z_O) / s*_c，   s*_c = t_in（h_c > z_O） 或 t_out（h_c ≤ z_O）
取各像元最大值即 MVA(T)：目标海拔 ≥ MVA 时视线通畅，< MVA 时遮挡。该式在口径的平顶柱语义下是**精确**的，
且把"升降的竖直段"化为一个高度阈值、把"水平巡航段"化为逐点比较。视线判定对两端对称（像元集合与连线相同），
因此总把固定的一端（G01 或中继站）当作观测点。

两种独立实现，互为交叉验证：
- mva_exact：调用内核 geo.traverse（Amanatides–Woo，含角点 supercover）逐个目标计算；
- mva_batch：向量化"网格线交点排序"法，一次处理成千上万个目标（用于逐米暴力采样与候选站筛选）。
  两者的差别只在"恰好穿过像元角点"这种零测度情形（mva_batch 不补角点两侧的零长度像元）。
"""
from __future__ import annotations

import math

import numpy as np

from ..geo.dem import DEM
from ..geo.traverse import traverse

_NEG = -1.0e9


def mva_exact(dem: DEM, obs, tgt_lonlat) -> float:
    """观测点 obs = (lon, lat, z) 到目标水平位置 tgt_lonlat = (lon, lat) 的最低可见海拔（精确，逐个）。"""
    lon_o, lat_o, z_o = obs
    lon_t, lat_t = tgt_lonlat
    path = traverse(dem, lon_o, lat_o, lon_t, lat_t)
    ro, co = dem.cell_of(lon_o, lat_o)
    rt, ct = dem.cell_of(lon_t, lat_t)
    rows, cols = path.rows, path.cols
    mask = ~(((rows == ro) & (cols == co)) | ((rows == rt) & (cols == ct)))
    if not mask.any():
        return _NEG
    h = dem.z[rows[mask], cols[mask]].astype(float)
    t_in, t_out = path.t_in[mask], path.t_out[mask]
    s = np.where(h > z_o, t_in, t_out)
    ok = s > 0
    if not ok.any():
        return _NEG
    return float(np.max(z_o + (h[ok] - z_o) / s[ok]))


def mva_batch(dem: DEM, obs, tgt_lon, tgt_lat, chunk: int = 1024) -> np.ndarray:
    """观测点 obs = (lon, lat, z) 到一批目标水平位置的最低可见海拔（向量化网格线交点法）。"""
    lon_o, lat_o, z_o = obs
    co, ro = (lon_o - dem.x0) / dem.px, (dem.y0 - lat_o) / dem.px
    tc_all = (np.asarray(tgt_lon, float) - dem.x0) / dem.px
    tr_all = (dem.y0 - np.asarray(tgt_lat, float)) / dem.px
    out = np.full(tc_all.shape, _NEG)
    flat_c, flat_r, flat_out = tc_all.ravel(), tr_all.ravel(), out.ravel()
    nr, nc = dem.z.shape
    fo_c, fo_r = math.floor(co), math.floor(ro)
    for k0 in range(0, flat_c.size, chunk):
        tc = flat_c[k0:k0 + chunk]
        tr = flat_r[k0:k0 + chunk]
        dc, dr = tc - co, tr - ro
        # 竖直网格线 c = k（k 为整数，严格位于两端之间）
        lo_c = np.floor(np.minimum(co, tc))
        hi_c = np.floor(np.maximum(co, tc))
        n_c = (hi_c - lo_c).astype(int)
        lo_r = np.floor(np.minimum(ro, tr))
        hi_r = np.floor(np.maximum(ro, tr))
        n_r = (hi_r - lo_r).astype(int)
        mc, mr = int(n_c.max(initial=0)), int(n_r.max(initial=0))
        parts = [np.zeros((tc.size, 1))]
        if mc > 0:
            kk = lo_c[:, None] + 1 + np.arange(mc)[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (kk - co) / dc[:, None]
            parts.append(np.where(np.arange(mc)[None, :] < n_c[:, None], t, 2.0))
        if mr > 0:
            kk = lo_r[:, None] + 1 + np.arange(mr)[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (kk - ro) / dr[:, None]
            parts.append(np.where(np.arange(mr)[None, :] < n_r[:, None], t, 2.0))
        parts.append(np.ones((tc.size, 1)))
        T = np.sort(np.concatenate(parts, axis=1), axis=1)
        a, b = T[:, :-1], T[:, 1:]
        valid = (b <= 1.0 + 1e-12) & (b - a > 1e-12)
        m = 0.5 * (a + b)
        cc = np.floor(co + m * dc[:, None]).astype(int)
        rr = np.floor(ro + m * dr[:, None]).astype(int)
        end_c = np.floor(tc).astype(int)[:, None]
        end_r = np.floor(tr).astype(int)[:, None]
        valid &= ~((cc == fo_c) & (rr == fo_r))
        valid &= ~((cc == end_c) & (rr == end_r))
        valid &= (rr >= 0) & (rr < nr) & (cc >= 0) & (cc < nc)
        h = dem.z[np.clip(rr, 0, nr - 1), np.clip(cc, 0, nc - 1)].astype(float)
        s = np.where(h > z_o, a, b)
        valid &= s > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            mva = np.where(valid, z_o + (h - z_o) / s, _NEG)
        flat_out[k0:k0 + chunk] = mva.max(axis=1)
    return out
