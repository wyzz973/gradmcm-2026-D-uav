"""问题四 A 部分（Q4-01 ~ Q4-15）专用计算：方案分组、完整占用剖面、Voronoi 片区、子集超额、冲积图布局等。

只读 q4.data（results/q4 与 uavr.solvers.q4 的同一实现），不修改任何结果；全部计算 < 1 s，只做进程内缓存。
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import pandas as pd

from common import geo
from q4 import data as D

EPS = 1e-6                                   # 区间端点容差（与求解代码 EPS_S 一致）
TRANSPORT = ("UA", "UB", "UC", "BA", "BB", "BC")
RELAY = ("R", "M")
UNIT = {"UA": "架", "UB": "架", "UC": "架", "BA": "组", "BB": "组", "BC": "组", "R": "架", "M": "组"}


# ---------------------------------------------------------------------------
# 方案与分组
# ---------------------------------------------------------------------------
def masks(k: int) -> list[int]:
    """本文方案（β = 0.5）各组的超节点位掩码，组号顺序同 q4_summary.json。"""
    tb = D.tables()
    return [tb.mask_of(g) for g in D.groups(k)]


def plan_masks(k: int, rule: str) -> list[int]:
    """main（本文）、min_resource（资源最省）、most_balanced（最均衡）的划分掩码。"""
    ev = D.evaluated(k)
    return [int(m) for m in ev.masks[D.selected_index(k, rule)]]


def masks_of_groups(groups: list[list[str]]) -> list[int]:
    tb = D.tables()
    return [tb.mask_of(g) for g in groups]


def parse_groups(s: str) -> list[list[str]]:
    """"S001,S002 | S004" → [["S001", "S002"], ["S004"]]。"""
    return [[a.strip() for a in part.split(",") if a.strip()] for part in s.split("|")]


def members(mask: int) -> list[int]:
    return [i for i in range(D.tables().n) if mask >> i & 1]


def node_label(i: int, sep: str = "+") -> str:
    return sep.join(D.tables().nodes[i])


def group_of_node(k: int) -> np.ndarray:
    """超节点 → 本文方案组号（1 起）。"""
    out = np.zeros(D.tables().n, dtype=int)
    for g, m in enumerate(masks(k), 1):
        for i in members(m):
            out[i] = g
    return out


def group_need(mask: int) -> dict[str, int]:
    tb = D.tables()
    return {r: int(tb.req[mask, ri]) for ri, r in enumerate(D.RES)}


def group_relays(mask: int) -> list[str]:
    """组内运输架次引用的中继架次编号。"""
    tb = D.tables()
    return tb.relay_mask_ids(int(tb.refmask[mask]))


def relay_station() -> dict[str, str]:
    """中继架次 → 悬停站点（W / E / N）。"""
    return {t.task_id: t.station_id for t in D.instance().relays}


def station_groups(k: int) -> dict[str, list[int]]:
    """站点 → 使用该站中继架次的本文方案组号。"""
    st = relay_station()
    out: dict[str, list[int]] = {s: [] for s in sorted(set(st.values()))}
    for g, m in enumerate(masks(k), 1):
        for rid in group_relays(m):
            out[st[rid]].append(g)
    return out


def shares(k: int, workload: str = "busy_h") -> list[float]:
    tb = D.tables()
    tot = float(tb.wl[workload][tb.full])
    return [float(tb.wl[workload][m]) / tot for m in masks(k)]


# ---------------------------------------------------------------------------
# 完整占用剖面（阶梯函数；子集表只在区间开始时刻取样，出图需要含结束时刻的完整阶梯）
# ---------------------------------------------------------------------------
def tasks_of(mask: int | None, res: str):
    """mask 内占用 res 类资源的任务；mask = None 表示不分组（全体）。中继类取组内运输架次引用的中继架次。"""
    tb = D.tables()
    inst = tb.inst
    if mask is None:
        return inst.tasks_of(res)
    if res in RELAY:
        rel = inst.relay_by_id()
        return [rel[x] for x in group_relays(mask)]
    typ = res[1]
    return [inst.transport[k] for i in members(mask) for k in tb.node_tasks[i] if inst.transport[k].type_id == typ]


def intervals(mask: int | None, res: str) -> list[tuple[float, float]]:
    inst = D.instance()
    return [inst.interval(t, res) for t in tasks_of(mask, res)]


def step_profile(ivs: list[tuple[float, float]], grid: np.ndarray) -> np.ndarray:
    """区间 [s, e) 在各断点处（右连续）的占用数。"""
    y = np.zeros(len(grid), dtype=int)
    for s, e in ivs:
        y += (grid >= s - EPS) & (grid < e - EPS)
    return y


def profile_grid(res: str) -> np.ndarray:
    """res 类全部任务的开始、结束时刻（与 0）合并去重后的断点。"""
    ivs = intervals(None, res)
    return np.unique(np.r_[0.0, [s for s, _ in ivs], [e for _, e in ivs]])


def profiles(k: int, res: str) -> dict:
    """本文方案 K 组在 res 上的完整阶梯剖面：grid、各组 o_k、Σ_k o_k、不分组 o_N，以及分解量。"""
    grid = profile_grid(res)
    ms = masks(k)
    groups = [step_profile(intervals(m, res), grid) for m in ms]
    joint = step_profile(intervals(None, res), grid)
    tot = np.sum(groups, axis=0)
    tb = D.tables()
    ri = D.RES.index(res)
    peaks = [int(g.max()) for g in groups]
    # 与子集表核对：各组峰值 = v_r(G_k)，不分组峰值 = v_r(N)
    assert peaks == [int(tb.req[m, ri]) for m in ms], (res, peaks)
    assert int(joint.max()) == int(tb.joint[ri]), res
    stock = int(tb.stock[ri])
    return {"grid": grid, "groups": groups, "sum": tot, "joint": joint, "peaks": peaks,
            "need": sum(peaks), "peak_of_sum": int(tot.max()), "joint_peak": int(joint.max()), "stock": stock,
            "misalign": sum(peaks) - int(tot.max()), "dup": int(tot.max()) - int(joint.max()),
            "gap": max(0, sum(peaks) - stock), "t_end": float(grid.max())}


def peak_windows(t: np.ndarray, y: np.ndarray) -> list[tuple[float, float]]:
    """阶梯剖面取到最大值的时段。"""
    top = y.max()
    out = []
    for i in range(len(t) - 1):
        if y[i] == top:
            if out and abs(out[-1][1] - t[i]) < EPS:
                out[-1] = (out[-1][0], t[i + 1])
            else:
                out.append((t[i], t[i + 1]))
    return out


# ---------------------------------------------------------------------------
# 缺口分解
# ---------------------------------------------------------------------------
def decomposition(k: int) -> pd.DataFrame:
    """q4_gap_decomposition.csv 中第 K 种方案的逐类分解（索引为资源类）。"""
    d = D.table("q4_gap_decomposition.csv")
    return d[d.K == k].set_index("res").loc[list(D.RES)]


def compare_k() -> pd.DataFrame:
    return D.table("q4_compare_K.csv").set_index("K")


# ---------------------------------------------------------------------------
# 地理：服务区坐标、Voronoi 片区（示意）、超节点形心
# ---------------------------------------------------------------------------
@cache
def area_xy() -> pd.DataFrame:
    nd = geo.nodes_table()
    return nd.loc[[a for a in nd.index if a.startswith("S")], ["lon", "lat", "population"]]


def _kx() -> float:
    b = geo.boundary_xy()
    return math.cos(math.radians(float(b[:, 1].mean())))


@cache
def voronoi_cells() -> dict[str, np.ndarray]:
    """15 个服务区的 Voronoi 片区（在东西、南北等长的局部坐标中计算），裁到乡界内，返回经纬度多边形外环。

    片区只作示意（不是题目给定的行政片区）。"""
    import shapely
    from shapely.geometry import MultiPoint, Point, Polygon

    kx = _kx()
    xy = area_xy()
    pts = {a: (r.lon * kx, r.lat) for a, r in xy.iterrows()}
    b = geo.boundary_xy()
    bound = Polygon(np.c_[b[:, 0] * kx, b[:, 1]]).buffer(0)
    env = bound.envelope.buffer(0.05)
    vor = shapely.voronoi_polygons(MultiPoint(list(pts.values())), extend_to=env)
    cells = {}
    for poly in vor.geoms:
        owner = next(a for a, p in pts.items() if poly.contains(Point(p)))
        clip = shapely.intersection(poly, bound)
        if clip.geom_type == "MultiPolygon":            # 取最大块（乡界凹处可能切出碎片）
            clip = max(clip.geoms, key=lambda g: g.area)
        ring = np.asarray(clip.exterior.coords)
        cells[owner] = np.c_[ring[:, 0] / kx, ring[:, 1]]
    return cells


def group_regions(k: int) -> list:
    """各组片区（Voronoi 片区之并）的外环列表（经纬度），每组可能由多块组成。"""
    import shapely
    from shapely.geometry import Polygon

    kx = _kx()
    cells = voronoi_cells()
    out = []
    for g in D.groups(k):
        polys = [Polygon(np.c_[cells[a][:, 0] * kx, cells[a][:, 1]]).buffer(1e-9) for a in g]
        u = shapely.union_all(polys).buffer(-1e-9)
        parts = list(u.geoms) if u.geom_type == "MultiPolygon" else [u]
        out.append([np.c_[np.asarray(p.exterior.coords)[:, 0] / kx, np.asarray(p.exterior.coords)[:, 1]]
                    for p in parts])
    return out


def sortie_links() -> list[tuple[str, str]]:
    """多点架次中相邻两个服务区的连线（同一架次访问的服务区必须同组，即超节点的来由）。"""
    out = []
    for t in D.instance().transport:
        for a, b in zip(t.areas[:-1], t.areas[1:], strict=True):
            if (a, b) not in out and (b, a) not in out:
                out.append((a, b))
    return out


def node_centroid(i: int) -> tuple[float, float]:
    xy = area_xy()
    g = D.tables().nodes[i]
    return float(xy.loc[list(g), "lon"].mean()), float(xy.loc[list(g), "lat"].mean())


# ---------------------------------------------------------------------------
# Shapley 与子集超额
# ---------------------------------------------------------------------------
@cache
def subset_excess() -> pd.DataFrame:
    """全部 2^n − 1 个非空超节点子集：规模、需求合计 v(S)、Shapley 值之和、超额 e(S) = v(S) − Σφ（件，按类相加）。"""
    tb = D.tables()
    phi = D.shapley()
    n = tb.n
    S = np.arange(1, 1 << n, dtype=np.int64)
    mem = ((S[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
    v = tb.req[S].astype(float)
    ph = mem @ phi
    e = v - ph
    return pd.DataFrame({"mask": S, "size": mem.sum(1).astype(int), "need": v.sum(1), "phi": ph.sum(1),
                         "excess": e.sum(1), **{f"e_{r}": e[:, j] for j, r in enumerate(D.RES)}})


def shapley_table() -> pd.DataFrame:
    """每个超节点：服务区、Shapley 值（8 类）、按库存归一化的值与合计、单独执行需求。"""
    tb = D.tables()
    phi = D.shapley()
    stock = tb.stock.astype(float)
    rows = []
    for i in range(tb.n):
        alone = tb.req[1 << i]
        rows.append({"node": i, "areas": list(tb.nodes[i]), **{f"phi_{r}": phi[i, j] for j, r in enumerate(D.RES)},
                     **{f"norm_{r}": phi[i, j] / stock[j] for j, r in enumerate(D.RES)},
                     "norm_total": float((phi[i] / stock).sum()),
                     "alone_norm": float((alone / stock).sum()), "alone_total": int(alone.sum())})
    df = pd.DataFrame(rows).set_index("node")
    sn = D.table("q4_supernodes.csv")
    assert np.allclose(df.norm_total.values, sn.shapley_stock_norm.values, atol=1e-9)
    return df
