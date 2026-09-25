"""三维地形图公共层：PyVista（VTK）离屏渲染 + matplotlib 叠加文字、图例与色条。

- 坐标：以 O01 为原点的局部平面坐标（km），x 向东、y 向北；竖直 z = 海拔（m）/ 1000 × VE（竖向夸张，本组统一 2 倍）。
- 地形：与问题一"所需巡航海拔场"、问题三可见性栅格同一网格的像元中心 DEM，淡雅分层设色；沿乡界（或给定矩形）
  裁成"地形块"，侧壁落到统一底面，像沙盘。
- 光照：一盏方向光（方位 315°、高度角 45°，与二维晕渲同向）+ 环境光 + 相机方向的弱补光；屏幕空间环境光遮蔽（SSAO）
  加深沟谷；平行投影（没有近大远小，同一方向上的长度可比）。按成图像素的 2 倍渲染、再用 Lanczos 缩小，边缘平滑。
- 文字：三维场景里不写字。锚点按相机矩阵换算到图像像素，由 matplotlib 排版（宋体 + Times New Roman），与二维图一致。

依赖可选组 viz（pyvista）。运行：在 绘图/ 下 ``uv run --extra viz --project .. python -m scene3d.run``。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize, to_rgb

from common import geo
from style import theme

MM = 1 / 25.4
DPI = 300
VE = 2.0                                  # 竖向夸张（图中注明）
BASE_M = -250.0                           # 地形块底面海拔（m）：只决定侧壁厚度，不参与任何数值
WALL = "#E6E0D7"                          # 侧壁：浅暖灰（地图中性色）
RIM = geo.BOUNDARY                        # 地形块上沿（乡界）
LIGHT_AZ, LIGHT_EL = 315.0, 45.0          # 方向光：方位角（自北顺时针）、高度角（°）
KEY, FILL = 1.0, 0.15                     # 方向光、相机补光强度
AMBIENT, DIFFUSE = 0.30, 0.80             # 地形材质
SS = 2                                    # 超采样倍数


# ---------------------------------------------------------------------------
# 坐标
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Frame:
    """经纬度、海拔 → 局部三维坐标（km；z 已乘竖向夸张）。"""
    lon0: float
    lat0: float
    kx: float
    ky: float
    ve: float = VE

    def xyz(self, lon, lat, alt) -> np.ndarray:
        lon, lat, alt = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float), np.asarray(alt, float))
        return np.stack([(lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky, alt / 1000.0 * self.ve], axis=-1)

    def z(self, alt):
        return np.asarray(alt, float) / 1000.0 * self.ve


@cache
def frame(ve: float = VE) -> Frame:
    o = geo.nodes_table().loc["O01"]
    return Frame(float(o.lon), float(o.lat), 111.32 * math.cos(math.radians(float(o.lat))), 110.574, ve)


# ---------------------------------------------------------------------------
# 地形
# ---------------------------------------------------------------------------
@cache
def dem_grid(step: int = 2, sigma: float = 0.7):
    """像元中心网格 (lon, lat, z)，二维、北在上（行号增大向南）。sigma > 0 时先轻微高斯平滑（像元），再按 step 抽稀。"""
    from scipy.ndimage import gaussian_filter

    from q1 import calc_scene as Q1S
    cf = Q1S.cruise_field()
    z = cf["z"].astype(float)
    if sigma:
        z = gaussian_filter(z, sigma)
    return cf["lon"][::step, ::step], cf["lat"][::step, ::step], z[::step, ::step]


@cache
def _ground_interp():
    from scipy.interpolate import RegularGridInterpolator
    lon, lat, z = dem_grid(1, 0.0)
    la, lo = lat[:, 0], lon[0, :]
    if la[0] > la[-1]:
        la, z = la[::-1], z[::-1]
    return RegularGridInterpolator((la, lo), z, bounds_error=False, fill_value=None)


def ground(lon, lat) -> np.ndarray:
    """任意经纬度处的地面高程（m，双线性）。"""
    lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
    return _ground_interp()(np.c_[lat.ravel(), lon.ravel()]).reshape(lon.shape)


@cache
def _hypso3d(n: int = 256, dL: float = -3.0, kC: float = 1.45):
    """三维用分层设色：与二维 HYPSO 同一组 LCh 控制点，明度略降、彩度略升（受光后不发灰），仍属淡雅一类。"""
    from matplotlib.colors import LinearSegmentedColormap
    from scipy.interpolate import PchipInterpolator

    from style.palettes import lab_to_rgb
    ctrl = np.array([(0.00, 94.0, 12.0, 126.0), (0.22, 93.0, 15.0, 110.0), (0.45, 92.0, 18.0, 94.0),
                     (0.70, 88.5, 18.0, 78.0), (1.00, 84.0, 15.0, 64.0)])
    t = np.linspace(0, 1, n)
    L, Cc, h = (PchipInterpolator(ctrl[:, 0], ctrl[:, k])(t) for k in (1, 2, 3))
    cols = [lab_to_rgb(Li + dL, Ci * kC * math.cos(math.radians(hi)), Ci * kC * math.sin(math.radians(hi)))[0]
            for Li, Ci, hi in zip(L, Cc, h, strict=True)]
    return LinearSegmentedColormap.from_list("hypso3d", cols)


def hypso_rgb(z: np.ndarray) -> np.ndarray:
    """三维地形的分层设色（高程范围与二维地图相同）。"""
    return _hypso3d()(Normalize(*geo.ELEV_RANGE, clip=True)(z))[..., :3]


def elevation_mappable():
    """色条：三维分层设色 × 平地受光系数（与图上平坦处的颜色一致）。"""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap
    k = AMBIENT + DIFFUSE * (KEY * math.sin(math.radians(LIGHT_EL)) + FILL * 0.6)
    cols = np.clip(_hypso3d()(np.linspace(0, 1, 256))[:, :3] * k, 0, 1)
    return ScalarMappable(norm=Normalize(*geo.ELEV_RANGE), cmap=LinearSegmentedColormap.from_list("h3bar", cols))


def densify(xy: np.ndarray, ds: float) -> np.ndarray:
    """折线按间距 ≤ ds 加密（端点保留）。"""
    out = [xy[:1]]
    for a, b in zip(xy[:-1], xy[1:], strict=True):
        n = max(1, int(math.ceil(float(np.hypot(*(b - a))) / ds)))
        out.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
    return np.vstack(out)


def cut_polygon(cut) -> np.ndarray:
    """裁切范围 → 经纬度多边形外环：cut = "boundary"（乡界）、经纬度矩形 (lon0, lon1, lat0, lat1) 或多边形数组。"""
    if isinstance(cut, str) and cut == "boundary":
        return geo.boundary_xy()
    if isinstance(cut, np.ndarray):
        return cut
    lo0, lo1, la0, la1 = cut
    return np.array([(lo0, la0), (lo1, la0), (lo1, la1), (lo0, la1), (lo0, la0)])


def _signed_distance(fr: Frame, lon, lat, cut) -> np.ndarray:
    """到裁切边界的有符号距离（km，内正外负），cut 同 cut_polygon。"""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    poly = cut_polygon(cut)
    P = fr.xyz(poly[:, 0], poly[:, 1], 0.0)[:, :2]
    pts = fr.xyz(lon.ravel(), lat.ravel(), 0.0)[:, :2]
    d, _ = cKDTree(densify(P, 0.01)).query(pts)
    inside = Path(P).contains_points(pts)
    return np.where(inside, d, -d).reshape(lon.shape)


@dataclass
class Block:
    surface: object            # pv.PolyData，点数据 "rgb"（0–1）
    walls: object              # pv.PolyData
    rim: object                # pv.PolyData（上沿折线）
    z_base: float


def terrain_block(rgb=None, cut="boundary", step: int = 2, sigma: float = 0.7, base_m: float = BASE_M,
                  fr: Frame | None = None) -> Block:
    """地形块：顶面（逐点颜色 rgb，默认分层设色）+ 侧壁 + 上沿。rgb 为与 dem_grid(step) 同形的 (ny, nx, 3) 数组。"""
    import pyvista as pv
    fr = fr or frame()
    lon, lat, z = dem_grid(step, sigma)
    P = fr.xyz(lon, lat, z)
    g = pv.StructuredGrid(P[..., 0], P[..., 1], P[..., 2])
    col = hypso_rgb(z) if rgb is None else np.asarray(rgb, float)
    g.point_data["rgb"] = np.c_[[col[..., k].ravel(order="F") for k in range(3)]].T
    g.point_data["sd"] = _signed_distance(fr, lon, lat, cut).ravel(order="F")
    surf = g.extract_surface(algorithm="dataset_surface").triangulate()
    surf = surf.clip_scalar(scalars="sd", invert=False, value=0.0).extract_surface(algorithm="dataset_surface")
    rim = surf.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False,
                                     non_manifold_edges=False)
    zb = float(fr.z(base_m))
    c = surf.center
    plane = pv.Plane(center=(c[0], c[1], zb), direction=(0, 0, 1), i_size=500, j_size=500)
    walls = rim.extrude_trim((0, 0, -1.0), plane)
    return Block(surf, walls, rim, zb)


def add_block(pl, blk: Block, wall=WALL, rim=RIM, rim_r: float = 0.010, ambient: float = AMBIENT,
              diffuse: float = DIFFUSE):
    pl.add_mesh(blk.surface, scalars="rgb", rgb=True, smooth_shading=True, ambient=ambient, diffuse=diffuse,
                specular=0.0)
    pl.add_mesh(blk.walls, color=wall, ambient=0.78, diffuse=0.28, specular=0.0, smooth_shading=False)
    if rim:
        pl.add_mesh(blk.rim.tube(radius=rim_r, n_sides=10), color=rim, ambient=0.5, diffuse=0.5)


def paint(rgb: np.ndarray, mask: np.ndarray, color, alpha: float = 1.0) -> np.ndarray:
    """在逐点颜色上按掩码（布尔或 0–1 权重）混入颜色。"""
    w = (np.asarray(mask, float) * alpha)[..., None]
    return rgb * (1 - w) + np.asarray(to_rgb(color))[None, None, :] * w


def water_mask(step: int = 2) -> np.ndarray:
    """水面（水库、宽河道）多边形覆盖的网格点。"""
    from matplotlib.path import Path

    from common import io
    lon, lat, _ = dem_grid(step)
    pts = np.c_[lon.ravel(), lat.ravel()]
    m = np.zeros(len(pts), bool)
    for f in io.geo_layer("water_surfaces")["features"]:
        gm = f["geometry"]
        for rings in ([gm["coordinates"]] if gm["type"] == "Polygon" else gm["coordinates"]):
            ring = np.asarray(rings[0], float)
            box = (pts[:, 0] >= ring[:, 0].min()) & (pts[:, 0] <= ring[:, 0].max()) & \
                  (pts[:, 1] >= ring[:, 1].min()) & (pts[:, 1] <= ring[:, 1].max())
            if box.any():
                m[box] |= Path(ring).contains_points(pts[box])
    return m.reshape(lon.shape)


def rivers(fr: Frame | None = None, lift_m: float = 6.0, ds_km: float = 0.03) -> list[np.ndarray]:
    """主要河流（class = 河流）的贴地三维折线（乡界内外都取，由地形块裁切范围决定显示）。"""
    from common import io
    fr = fr or frame()
    out = []
    for f in io.geo_layer("waterways")["features"]:
        if f["properties"]["class"] != "河流":
            continue
        gm = f["geometry"]
        for part in ([gm["coordinates"]] if gm["type"] == "LineString" else gm["coordinates"]):
            ll = np.asarray(part, float)
            if len(ll) < 2:
                continue
            xy = densify(fr.xyz(ll[:, 0], ll[:, 1], 0.0)[:, :2], ds_km)
            lo = xy[:, 0] / fr.kx + fr.lon0
            la = xy[:, 1] / fr.ky + fr.lat0
            out.append(fr.xyz(lo, la, ground(lo, la) + lift_m))
    return out


def clip_to(paths: list[np.ndarray], fr: Frame, cut="boundary") -> list[np.ndarray]:  # noqa: B006
    """折线按乡界（或矩形）裁剪，返回界内的各段。"""
    from matplotlib.path import Path
    poly = cut_polygon(cut)
    pp = Path(fr.xyz(poly[:, 0], poly[:, 1], 0.0)[:, :2])
    out = []
    for p in paths:
        ins = pp.contains_points(p[:, :2])
        idx = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        for a, b in zip(idx[::2], idx[1::2], strict=True):
            if b - a >= 2:
                out.append(p[a:b])
    return out


def extent_of(lons, lats, pad_km: float = 1.2, fr: Frame | None = None) -> tuple[float, float, float, float]:
    """一组点的经纬度外接矩形，四周各留 pad_km。"""
    fr = fr or frame()
    return (float(np.min(lons)) - pad_km / fr.kx, float(np.max(lons)) + pad_km / fr.kx,
            float(np.min(lats)) - pad_km / fr.ky, float(np.max(lats)) + pad_km / fr.ky)


def offset_xy(P: np.ndarray, off: float) -> np.ndarray:
    """折线在水平面内沿法向平移 off（km）。法向按固定朝向取（方向统一成 x 分量为正），同一航段往返两程平移到
    同一侧；竖直段沿用相邻段的方向。"""
    P = np.asarray(P, float).copy()
    if off == 0 or len(P) < 2:
        return P
    d = np.gradient(P[:, :2], axis=0)
    flip = (d[:, 0] < 0) | ((d[:, 0] == 0) & (d[:, 1] < 0))
    d[flip] *= -1
    L = np.hypot(d[:, 0], d[:, 1])
    ok = L > 1e-9
    if not ok.any():
        return P
    idx = np.where(ok, np.arange(len(P)), -1)
    idx = np.maximum.accumulate(idx)
    first = int(np.argmax(ok))
    idx[idx < 0] = first
    n = np.c_[-d[idx, 1], d[idx, 0]] / L[idx, None]
    P[:, :2] += n * off
    return P


def darker(color, k: float = 0.72):
    return tuple(np.clip(np.asarray(to_rgb(color)) * k, 0, 1))


# ---------------------------------------------------------------------------
# 图元
# ---------------------------------------------------------------------------
def polyline(pts: np.ndarray):
    import pyvista as pv
    return pv.lines_from_points(np.asarray(pts, float))


def tube(pl, pts, r: float, color, ambient: float = 0.45, diffuse: float = 0.65, **kw):
    pl.add_mesh(polyline(pts).tube(radius=r, n_sides=14, capping=True), color=color, ambient=ambient,
                diffuse=diffuse, specular=0.0, smooth_shading=True, **kw)


def dashed(pl, pts, r: float, color, dash: float = 0.25, gap: float = 0.16, **kw):
    """虚线管（dash、gap 为 km）。"""
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    t, on = 0.0, True
    while t < s[-1] - 1e-9:
        t1 = min(t + (dash if on else gap), s[-1])
        if on:
            ss = np.r_[t, s[(s > t) & (s < t1)], t1]
            tube(pl, np.c_[[np.interp(ss, s, pts[:, k]) for k in range(3)]].T, r, color, **kw)
        t, on = t1, not on


def sphere(pl, center, r: float, color, ambient: float = 0.5, diffuse: float = 0.6, **kw):
    import pyvista as pv
    pl.add_mesh(pv.Sphere(radius=r, center=tuple(map(float, center)), theta_resolution=36, phi_resolution=24),
                color=color, ambient=ambient, diffuse=diffuse, specular=0.12, specular_power=20, smooth_shading=True,
                **kw)


def curtain(pl, bottom: np.ndarray, top: np.ndarray, color, opacity: float = 0.5, **kw):
    """竖直帘幕：bottom、top 为同样长度的三维折线（上下缘）。"""
    import pyvista as pv
    n = len(bottom)
    pts = np.vstack([bottom, top])
    faces = np.hstack([[4, k, k + 1, n + k + 1, n + k] for k in range(n - 1)])
    pl.add_mesh(pv.PolyData(pts, faces=faces), color=color, opacity=opacity, ambient=0.75, diffuse=0.3,
                specular=0.0, **kw)


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------
def plotter(width_px: int, height_px: int, ssao: float | None = 0.5, peel: bool = False):
    """离屏 Plotter：白底、方向光 + 弱补光、可选 SSAO。尺寸为最终像素，内部按 SS 倍渲染。"""
    import pyvista as pv
    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=(width_px * SS, height_px * SS), lighting="none")
    pl.set_background("white")
    az, el = math.radians(LIGHT_AZ), math.radians(LIGHT_EL)
    d = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])
    key = pv.Light(position=tuple(d * 100), focal_point=(0, 0, 0), light_type="scene light", intensity=KEY)
    key.positional = False
    pl.add_light(key)
    pl.add_light(pv.Light(light_type="headlight", intensity=FILL))
    if ssao:                              # 偏置过小或相机过远时深度精度不足，坡面会出现等高线状条纹
        pl.enable_ssao(radius=ssao, bias=0.04, kernel_size=128, blur=True)
    if peel:                              # 半透明面（帘幕）正确排序
        pl.enable_depth_peeling(number_of_peels=12, occlusion_ratio=0.0)
    return pl


def set_camera(pl, focal, azim: float = -18.0, elev: float = 36.0, scale: float = 8.0, dist: float = 30.0):
    """平行投影相机。azim：相机从正南偏东的角度（°，正值 = 相机在东南侧）；elev：俯视角（°）；scale：视野半高（km）。"""
    a, e = math.radians(azim), math.radians(elev)
    f = np.asarray(focal, float)
    pos = f + dist * np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    pl.enable_parallel_projection()
    pl.camera.focal_point = tuple(f)
    pl.camera.position = tuple(pos)
    pl.camera.up = (0, 0, 1)
    pl.camera.parallel_scale = scale


@dataclass
class Shot:
    img: np.ndarray            # 最终像素的图像 (H, W, 3) uint8（已裁白边）
    M: np.ndarray              # 世界 → NDC 的 4×4 矩阵
    size: tuple[int, int]      # 渲染窗口 (W, H)（超采样后）
    crop: tuple[int, int]      # 裁边偏移 (c0, r0)（超采样像素）
    scale: float               # 超采样像素 → 最终像素

    def px(self, P) -> np.ndarray:
        """世界坐标 (N, 3) → 最终图像像素 (N, 2)，x 向右、y 向下。"""
        P = np.atleast_2d(np.asarray(P, float))
        h = np.c_[P, np.ones(len(P))] @ self.M.T
        ndc = h[:, :3] / h[:, 3:4]
        W, H = self.size
        x = (ndc[:, 0] + 1) / 2 * W - self.crop[0]
        y = (1 - ndc[:, 1]) / 2 * H - self.crop[1]
        return np.c_[x, y] * self.scale

    def direction(self, P0, v) -> np.ndarray:
        """世界向量 v 在图像上的方向与长度（像素）。"""
        a, b = self.px([P0, np.asarray(P0, float) + np.asarray(v, float)])
        return b - a


def render(pl, pad_px: int = 16, keep: tuple[int, int, int, int] | None = None) -> Shot:
    """渲染并裁去白边（keep = 需要保留的最终像素边距 上、下、左、右），缩小到最终像素。"""
    from PIL import Image
    pl.render()
    img = pl.screenshot(return_img=True)
    W, H = pl.window_size
    M = _vtk_matrix(pl.camera.GetCompositeProjectionTransformMatrix(W / H, -1, 1))
    pl.close()
    nz = np.where(img.min(axis=2) < 250)
    p = pad_px * SS
    r0, r1 = max(nz[0].min() - p, 0), min(nz[0].max() + p, img.shape[0])
    c0, c1 = max(nz[1].min() - p, 0), min(nz[1].max() + p, img.shape[1])
    if keep:
        t, b, lft, rgt = (k * SS for k in keep)
        r0, r1, c0, c1 = max(r0 - t, 0), min(r1 + b, img.shape[0]), max(c0 - lft, 0), min(c1 + rgt, img.shape[1])
    img = img[r0:r1, c0:c1]
    out = Image.fromarray(img).resize((img.shape[1] // SS, img.shape[0] // SS), Image.LANCZOS)
    return Shot(np.asarray(out), M, (W, H), (c0, r0), 1.0 / SS)


def _vtk_matrix(m) -> np.ndarray:
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


# ---------------------------------------------------------------------------
# 叠加（matplotlib）
# ---------------------------------------------------------------------------
def canvas(shot: Shot, question: str, width_mm: float = 160.0):
    """图像铺满宽度（300 dpi 下 1 像素 = 1 个图像像素）；返回 fig、ax（数据坐标 = 图像像素，y 向下）、pal。"""
    pal = theme.use(question)
    h, w = shot.img.shape[:2]
    scale = width_mm * MM * DPI / w
    fig = plt.figure(figsize=(width_mm * MM, h * scale / DPI))
    ax = fig.add_axes([0, 0, 1, 1])
    im = ax.imshow(shot.img, extent=(0, w, h, 0), interpolation="antialiased", zorder=0)
    im.set_gid("basemap")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_axis_off()
    return fig, ax, pal


def label(ax, shot: Shot, P, text: str, dx: float = 6, dy: float = -6, ha: str = "left", va: str = "bottom",
          fontsize: float = 7.5, color=None, halo: bool = True, leader: bool = False, **kw):
    """在世界点 P 处标注（dx、dy 为 pt，y 向上为正）。"""
    x, y = shot.px(P)[0]
    kw.setdefault("path_effects", geo.HALO if halo else None)
    arrow = {"arrowprops": {"arrowstyle": "-", "lw": 0.5, "color": "#6B6B6B", "shrinkA": 0, "shrinkB": 2}} \
        if leader else {}
    return ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=fontsize,
                       color=color or "#333333", zorder=10, **arrow, **kw)


def north_arrow(ax, shot: Shot, at_frac=(0.95, 0.90), length_pt: float = 16, fr: Frame | None = None):
    """指北针：世界 +y 方向在图上的投影方向。"""
    fr = fr or frame()
    v = shot.direction((0, 0, 0), (0, 1, 0))
    v = v / np.hypot(*v)
    x0, y0 = ax.transAxes.transform(at_frac)
    inv = ax.transData.inverted()
    k = length_pt * ax.figure.dpi / 72
    p0 = inv.transform((x0, y0))
    tip = p0 + v * k * (shot.img.shape[1] / ax.bbox.width)
    ax.annotate("", xy=tip, xytext=p0, arrowprops={"arrowstyle": "-|>,head_length=0.5,head_width=0.22",
                                                   "lw": 0.9, "color": "#3A3A3A", "shrinkA": 0, "shrinkB": 0},
                zorder=10)
    ax.annotate("N", tip, xytext=(v[0] * 5, -v[1] * 5), textcoords="offset points", ha="center", va="center",
                fontsize=7.5, color="#3A3A3A", zorder=10)


def scale_bar(ax, shot: Shot, km: float = 5.0, at_frac=(0.80, 0.07), label_txt: str | None = None):
    """东西向比例尺（平行投影下，东西方向的长度处处同比例）。"""
    v = shot.direction((0, 0, 0), (km, 0, 0))
    x0, y0 = ax.transData.inverted().transform(ax.transAxes.transform(at_frac))
    p1 = (x0 + v[0], y0 + v[1])
    ax.plot([x0, p1[0]], [y0, p1[1]], color="#3A3A3A", lw=1.2, solid_capstyle="butt", zorder=10)
    n = np.array([-v[1], v[0]]) / np.hypot(*v) * 4
    for q in ((x0, y0), p1):
        ax.plot([q[0] - n[0], q[0] + n[0]], [q[1] - n[1], q[1] + n[1]], color="#3A3A3A", lw=0.8, zorder=10)
    ax.annotate(label_txt or f"东西向 {km:g} km", ((x0 + p1[0]) / 2, (y0 + p1[1]) / 2), xytext=(0, 3),
                textcoords="offset points", ha="center", va="bottom", fontsize=7, color="#3A3A3A", zorder=10,
                rotation=-math.degrees(math.atan2(v[1], v[0])), rotation_mode="anchor")


def ve_note(ax, text: str | None = None, at=(0.995, 0.005), **kw):
    kw.setdefault("color", "#6B6B6B")
    va = "top" if at[1] > 0.5 else "bottom"
    ax.text(*at, text or f"竖向夸张 {VE:g} 倍", transform=ax.transAxes, ha="right", va=va, fontsize=7, **kw)
