"""超节点与子集函数表（问题四各思路共用）。

- 超节点：同一运输架次访问的服务区必须同组，用并查集把它们合并；分区对象是超节点。
- 子集资源表 REQ[S]（S 为超节点集合的位掩码，8 维：UA UB UC BA BB BC R M）：
  * 运输类（可加）：REQ_r[S] = max_t Σ_{i∈S} o_{i,r}(t)，o_{i,r}(t) 为超节点 i 在 t 时刻占用的 r 类单位数；
  * 中继类（取并集）：REQ_r[S] = max_t Σ_{s∈R(S)} b_{s,r}(t)，R(S) 为 S 内运输架次引用的中继架次并集。
  固定时刻表下"最少单位数 = 占用区间最大重叠数"（区间图着色，按开始时刻贪心可达）。
- 工作量表 WL[S]：各种工作量口径按超节点相加。

子集表用"按最高位倍增"的方式一次向量化算出：T[2^b + m] = T[m] + t_b（m < 2^b）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import EPS_S, RELAY_RES, RES, TRANSPORT_RES, Q4Instance

WORKLOADS: dict[str, str] = {
    "busy_h": "运输机忙碌时长（h，含准备、装载、交接）",
    "sorties": "运输架次数",
    "boxes": "箱数",
    "weight_kg": "质量（kg）",
    "energy_kwh": "运输能耗（kWh）",
    "population": "保障人口",
}


class _DSU:
    def __init__(self, items):
        self.p = {x: x for x in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def supernodes(inst: Q4Instance) -> list[tuple[str, ...]]:
    """同架次共访的服务区合并为超节点，按最小服务区编号排序。"""
    dsu = _DSU(inst.areas)
    for t in inst.transport:
        for a in t.areas[1:]:
            dsu.union(t.areas[0], a)
    groups: dict[str, list[str]] = {}
    for a in inst.areas:
        groups.setdefault(dsu.find(a), []).append(a)
    return sorted((tuple(sorted(v)) for v in groups.values()), key=lambda g: g[0])


def occupancy_matrix(intervals: list[tuple[float, float]], owners: np.ndarray, n_owner: int,
                     events: np.ndarray) -> np.ndarray:
    """owner × 事件时刻 的占用计数矩阵：区间 [s, e) 在 t 处占用 ⇔ s ≤ t < e − ε。"""
    occ = np.zeros((n_owner, len(events)), dtype=np.int32)
    for (s, e), o in zip(intervals, owners, strict=True):
        occ[o] += (events >= s - EPS_S) & (events < e - EPS_S)
    return occ


def _doubling(base: np.ndarray, n: int) -> np.ndarray:
    """子集和表：out[S] = Σ_{i∈S} base[i]（base 形状 (n, …)）。"""
    out = np.zeros((1 << n,) + base.shape[1:], dtype=base.dtype)
    for b in range(n):
        lo = 1 << b
        out[lo:2 * lo] = out[:lo] + base[b]
    return out


def _doubling_or(base: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(1 << n, dtype=np.int64)
    for b in range(n):
        lo = 1 << b
        out[lo:2 * lo] = out[:lo] | base[b]
    return out


def popcount(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    c = np.zeros_like(x)
    while True:
        nz = x != 0
        if not nz.any():
            return c
        c += (x & 1)
        x = x >> 1


@dataclass
class SubsetTables:
    inst: Q4Instance
    nodes: list[tuple[str, ...]]               # 超节点 → 服务区
    node_of_area: dict[str, int]
    node_tasks: list[list[int]]                # 超节点 → 运输任务下标
    node_refs: list[tuple[str, ...]]           # 超节点 → 引用的中继架次
    relay_ids: list[str]                       # 参与分组的中继架次（位 j 对应 relay_ids[j]）
    events: dict[str, np.ndarray]              # 资源类 → 事件时刻（区间开始时刻去重）
    occ: dict[str, np.ndarray]                 # 运输类：(n, E)；中继类：(m, E)
    req: np.ndarray                            # (2^n, 8) 子集资源需求
    refmask: np.ndarray                        # (2^n,) 子集引用的中继架次位掩码
    wl: dict[str, np.ndarray]                  # 工作量口径 → (2^n,)
    node_wl: dict[str, np.ndarray]             # 工作量口径 → (n,)

    @property
    def n(self) -> int:
        return len(self.nodes)

    @property
    def full(self) -> int:
        return (1 << self.n) - 1

    @property
    def joint(self) -> np.ndarray:
        """不分组（联合执行）时的需求 v(N)。"""
        return self.req[self.full]

    @property
    def stock(self) -> np.ndarray:
        return np.array([self.inst.stock[r] for r in RES], dtype=np.int64)

    def mask_of(self, areas) -> int:
        m = 0
        for a in areas:
            m |= 1 << self.node_of_area[a]
        return m

    def areas_of(self, mask: int) -> list[str]:
        return sorted(a for i, g in enumerate(self.nodes) if mask >> i & 1 for a in g)

    def relay_mask_ids(self, rmask: int) -> list[str]:
        return [rid for j, rid in enumerate(self.relay_ids) if rmask >> j & 1]

    def profile(self, mask: int, res: str) -> np.ndarray:
        """超节点集合 mask 在资源类 res 事件时刻上的占用剖面。"""
        if res in TRANSPORT_RES:
            sel = [i for i in range(self.n) if mask >> i & 1]
            return self.occ[res][sel].sum(axis=0)
        rm = int(self.refmask[mask])
        sel = [j for j in range(len(self.relay_ids)) if rm >> j & 1]
        return self.occ[res][sel].sum(axis=0) if sel else np.zeros(len(self.events[res]), dtype=np.int32)


def build_tables(inst: Q4Instance) -> SubsetTables:
    nodes = supernodes(inst)
    n = len(nodes)
    if n > 22:
        raise ValueError(f"超节点数 {n} 过多，子集表规模 2^{n} 不可行")
    node_of_area = {a: i for i, g in enumerate(nodes) for a in g}
    tr = inst.transport
    node_of_task = np.array([node_of_area[t.areas[0]] for t in tr], dtype=np.int64)
    node_tasks = [[k for k, o in enumerate(node_of_task) if o == i] for i in range(n)]

    relay_ids = [t.task_id for t in inst.relays]
    rid_bit = {rid: j for j, rid in enumerate(relay_ids)}
    node_refs, node_rmask = [], np.zeros(n, dtype=np.int64)
    for i in range(n):
        refs = sorted({x for k in node_tasks[i] for x in tr[k].relay_refs if x in rid_bit})
        node_refs.append(tuple(refs))
        for x in refs:
            node_rmask[i] |= 1 << rid_bit[x]

    events: dict[str, np.ndarray] = {}
    occ: dict[str, np.ndarray] = {}
    req = np.zeros((1 << n, len(RES)), dtype=np.int32)
    for ri, res in enumerate(RES):
        tasks = inst.tasks_of(res)
        ivs = [inst.interval(t, res) for t in tasks]
        ev = np.unique(np.array([s for s, _ in ivs], dtype=float)) if ivs else np.zeros(0)
        events[res] = ev
        if res in TRANSPORT_RES:
            owners = np.array([node_of_area[t.areas[0]] for t in tasks], dtype=np.int64)
            occ[res] = occupancy_matrix(ivs, owners, n, ev)
            if len(ev):
                prof = _doubling(occ[res].astype(np.int32), n)
                req[:, ri] = prof.max(axis=1)
        else:
            owners = np.array([rid_bit[t.task_id] for t in tasks], dtype=np.int64)
            occ[res] = occupancy_matrix(ivs, owners, len(relay_ids), ev)

    refmask = _doubling_or(node_rmask, n)
    if relay_ids:
        uniq, inv = np.unique(refmask, return_inverse=True)
        bits = ((uniq[:, None] >> np.arange(len(relay_ids))[None, :]) & 1).astype(np.int32)
        for res in RELAY_RES:
            ri = RES.index(res)
            if len(events[res]):
                tab = (bits @ occ[res]).max(axis=1)
                req[:, ri] = tab[inv]

    node_wl = {
        "busy_h": np.array([sum(tr[k].busy_s for k in node_tasks[i]) / 3600.0 for i in range(n)]),
        "sorties": np.array([len(node_tasks[i]) for i in range(n)], dtype=float),
        "boxes": np.array([sum(tr[k].n_boxes for k in node_tasks[i]) for i in range(n)], dtype=float),
        "weight_kg": np.array([sum(tr[k].weight_kg for k in node_tasks[i]) for i in range(n)], dtype=float),
        "energy_kwh": np.array([sum(tr[k].energy_kwh for k in node_tasks[i]) for i in range(n)], dtype=float),
        "population": np.array([sum(inst.population.get(a, 0.0) for a in nodes[i]) for i in range(n)]),
    }
    wl = {k: _doubling(v.astype(float), n) for k, v in node_wl.items()}
    return SubsetTables(inst, nodes, node_of_area, node_tasks, node_refs, relay_ids, events, occ, req, refmask,
                        wl, node_wl)


def brute_force_need(inst: Q4Instance, areas: set[str]) -> np.ndarray:
    """不经子集表、直接按区间最大重叠数求某一组服务区的需求（用于测试与校核）。"""
    out = np.zeros(len(RES), dtype=np.int64)
    tr = [t for t in inst.transport if set(t.areas) <= areas]
    refs = {x for t in tr for x in t.relay_refs}
    rel = [t for t in inst.relays if t.task_id in refs]
    for ri, res in enumerate(RES):
        tasks = rel if res in RELAY_RES else [t for t in tr if t.type_id == res[1]]
        ivs = [inst.interval(t, res) for t in tasks]
        best = 0
        for s, _ in ivs:
            best = max(best, sum(1 for a, b in ivs if a <= s + EPS_S and s < b - EPS_S))
        out[ri] = best
    return out
