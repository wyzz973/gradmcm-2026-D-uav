"""问题四 b 组图（Q4-16 ~ Q4-31：全部划分、方法对照与敏感性）的新增计算。

只读 results/q4 与 uavr.solvers.q4（与求解代码同一实现），结果缓存到 cache/q4b_<名称>_<键>.csv，
键含本文件版本 _VERSION 与 q4_summary.json 的生成时间，结果重算后自动失效。

- 全部划分：精确枚举（K = 2 共 511 种、K = 3 共 9330 种），前沿取 enumerate.pareto_front 的全部同值划分；
- beta_segments：均衡门槛 β 的精确分段（所选划分只在 β = K·最小组份额 处切换）；
- lon：单点移动邻域的局部最优网络（最优改进下降定义吸引盆；扰动 = 迭代局部搜索的 2 次随机迁移，逐一枚举）；
- mds：划分间信息变差距离（以超节点为元素，等权）与经典 MDS（numpy 手写）；
- pool_curve：机动池规模 → 剩余缺口（任务—单位区间指派 MILP，机动池上限逐个取值，求最少单位总数）。
"""
from __future__ import annotations

import itertools
import json
from functools import cache

import numpy as np
import pandas as pd

from common import io
from q4 import data as D

_VERSION = "v2"
WORKLOADS = ["busy_h", "sorties", "boxes", "weight_kg", "energy_kwh", "population"]


def _key(name: str, *parts) -> str:
    return io.cache_key("q4b", name, _VERSION, D.summary()["created"], *parts)


def _cached(name: str, builder, *parts) -> pd.DataFrame:
    p = io.cache_path(f"q4b_{name}_{_key(name, *parts)}.csv")
    if p.exists():
        return pd.read_csv(p)
    out = builder()
    out.to_csv(p, index=False)
    return out


def _cached_json(name: str, builder, *parts):
    p = io.cache_path(f"q4b_{name}_{_key(name, *parts)}.json")
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    out = builder()
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 划分的基本表示
# ---------------------------------------------------------------------------
def n_nodes() -> int:
    return D.tables().n


@cache
def labels(k: int) -> np.ndarray:
    """(P, n) 超节点组号（0 起，与 evaluated(k).masks 的列顺序一致）。"""
    masks = D.evaluated(k).masks
    n = n_nodes()
    lab = np.zeros((len(masks), n), dtype=np.int64)
    bits = np.arange(n)
    for g in range(k):
        lab[((masks[:, g:g + 1] >> bits) & 1) == 1] = g
    return lab


@cache
def area_list() -> list[str]:
    return sorted(a for g in D.tables().nodes for a in g)


@cache
def area_labels(k: int) -> np.ndarray:
    """(P, 15) 服务区组号。"""
    tb = D.tables()
    col = [tb.node_of_area[a] for a in area_list()]
    return labels(k)[:, col]


@cache
def _index_of(k: int) -> dict:
    return {tuple(sorted(int(m) for m in row)): i for i, row in enumerate(D.evaluated(k).masks)}


def index_of_masks(k: int, masks) -> int:
    return _index_of(k)[tuple(sorted(int(m) for m in masks))]


def index_of_groups(k: int, groups: str) -> int:
    """'S001,S003 | S002,…' → 划分下标。"""
    tb = D.tables()
    return index_of_masks(k, [tb.mask_of(g.split(",")) for g in groups.split(" | ")])


def feasible(k: int, beta: float = D.BETA) -> np.ndarray:
    ev = D.evaluated(k)
    return ev.min_share >= beta / k - 1e-12


def front_indices(k: int, beta: float = D.BETA) -> np.ndarray:
    """精确 Pareto 前沿（缺口、资源总量、最大组份额）上的全部划分下标（含目标值完全相同的划分），按前沿顺序。"""
    from uavr.solvers.q4 import enumerate as EN
    ev = D.evaluated(k)
    front, _, _ = EN.pareto_front(ev, beta)
    ok = feasible(k, beta)
    out = []
    for g, t, b in front:
        sel = np.flatnonzero(ok & (np.abs(ev.f_gap - g) < 1e-9) & (np.abs(ev.f_tot - t) < 1e-9)
                             & (np.abs(ev.f_bal - b) < 1e-9))
        out += [int(i) for i in sel]
    return np.array(out, dtype=np.int64)


def plan_indices(k: int) -> dict[str, int]:
    return {r: D.selected_index(k, r) for r in ("main", "min_resource", "most_balanced")}


def transfer_distance(k: int, i: int, j: int) -> int:
    """把划分 i 变成划分 j 至少要移动的超节点数（组号任意置换下的最小不一致数）。"""
    a, b = labels(k)[i], labels(k)[j]
    return int(min((a != np.array(p)[b]).sum() for p in itertools.permutations(range(k))))


# ---------------------------------------------------------------------------
# 工作量口径（Q4-29、Q4-30）
# ---------------------------------------------------------------------------
@cache
def evaluated_as(k: int, wkind: str = "unit", workload: str = "busy_h"):
    """与 data.evaluated 相同，但可换权重与工作量口径（划分顺序与 evaluated(k) 一致）。"""
    if wkind == "unit" and workload == "busy_h":
        return D.evaluated(k)
    from uavr.solvers.q4 import enumerate as EN
    tb = D.tables()
    return EN.evaluate(tb, EN.enumerate_partitions(tb.n, k), wkind, workload)


@cache
def max_share_by_workload(k: int) -> pd.DataFrame:
    """(P, 6) 各工作量口径下的最大组份额。"""
    return pd.DataFrame({w: evaluated_as(k, "unit", w).f_bal for w in WORKLOADS})


# ---------------------------------------------------------------------------
# Q4-28、Q4-30：β 的精确分段
# ---------------------------------------------------------------------------
def _segments(k: int, wkind: str, workload: str, beta_max: float) -> list[dict]:
    """所选划分随 β 变化的精确分段。可行 ⇔ β ≤ K·最小组份额，故所选划分只在这些阈值处切换，
    每段为左开右闭区间 (lo, hi]（β = 0 并入第一段）；hi 之后若已无可行划分，记 idx = −1。"""
    from uavr.solvers.q4 import enumerate as EN
    ev = evaluated_as(k, wkind, workload)
    th = np.unique(np.round(k * ev.min_share, 12))
    th = th[th < beta_max - 1e-12]
    cuts = np.concatenate([[0.0], th, [beta_max]])
    segs: list[dict] = []
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        if hi - lo < 1e-15:
            continue
        i = EN.select(ev, "main", (lo + hi) / 2)
        if segs and segs[-1]["idx"] == i:
            segs[-1]["hi"] = float(hi)
        else:
            segs.append({"lo": float(lo), "hi": float(hi), "idx": int(i)})
    return segs


def beta_segments(k: int, wkind: str = "unit", workload: str = "busy_h", beta_max: float = 1.0) -> pd.DataFrame:
    def build():
        base = D.evaluated(k)
        i0 = D.selected_index(k, "main")
        rows = []
        for s in _segments(k, wkind, workload, beta_max):
            i = s["idx"]
            row = {"K": k, "wkind": wkind, "workload": workload, **s}
            if i >= 0:
                ev = evaluated_as(k, wkind, workload)
                row.update(gap=float(base.f_gap[i]), tot=float(base.f_tot[i]), red=int(base.redundancy[i].sum()),
                           max_share=float(ev.f_bal[i]), min_share=float(ev.min_share[i]),
                           same_as_main=bool(i == i0), dist_to_main=transfer_distance(k, i, i0),
                           groups=" | ".join(",".join(g) for g in D.describe(k, i)))
            rows.append(row)
        return pd.DataFrame(rows)
    return _cached(f"beta_seg_K{k}_{wkind}_{workload}", build, beta_max)


# ---------------------------------------------------------------------------
# Q4-25：多起点启发式（复现求解代码的随机起点，读取其结果表）
# ---------------------------------------------------------------------------
def heuristic_table(k: int) -> pd.DataFrame:
    """q4_xval_heuristic.csv 的 K 行，加上：起点类型 kind（random/spectral/kmeans）、阶段 stage（start/ls/ils）、
    划分下标 idx；随机起点的初始划分由 run_heuristics 的随机数序列复现（seed = 0），并核对其局部搜索终点与结果表一致。"""
    def build():
        from uavr.solvers.q4.heuristic import canonical, labels_to_masks, local_search
        tb = D.tables()
        xh = D.table("q4_xval_heuristic.csv")
        xh = xh[xh.K == k].copy()

        def kind(s):
            return "spectral" if s.startswith("谱聚类") else "kmeans" if s.startswith("地理") else "random"

        def stage(s):
            return "start" if "起点" in s else "ils" if "迭代" in s else "ls"
        xh["kind"] = xh.start.map(kind)
        xh["stage"] = xh.start.map(stage)
        xh["run"] = [int(s[2:4]) if kind(s) == "random" else -1 for s in xh.start]
        xh["idx"] = [index_of_groups(k, g) for g in xh.groups]
        n_random = int(D.summary()["params"]["random_starts"])
        rng = np.random.default_rng(0)
        extra = []
        for r in range(n_random):
            lab = rng.integers(0, k, tb.n)
            lab[rng.choice(tb.n, k, replace=False)] = np.arange(k)
            m0 = labels_to_masks(lab, k)
            ls = local_search(tb, m0, D.BETA)
            want = xh[(xh.kind == "random") & (xh.run == r) & (xh.stage == "ls")].idx.iloc[0]
            if index_of_masks(k, canonical(ls.masks)) != want:
                raise RuntimeError(f"随机起点 {r} 复现不一致（K = {k}）")
            i0 = index_of_masks(k, canonical(m0))
            ev = D.evaluated(k)
            extra.append({"K": k, "start": f"随机{r:02d}（起点）", "groups": " | ".join(",".join(g) for g in D.describe(k, i0)),
                          "violation": max(0.0, D.BETA / k - float(ev.min_share[i0])), "f_gap": float(ev.f_gap[i0]),
                          "f_tot": float(ev.f_tot[i0]), "max_share": float(ev.f_bal[i0]), "optimal": False, "moves": 0,
                          "time_s": 0.0, "kind": "random", "stage": "start", "run": r, "idx": i0})
        return pd.concat([xh, pd.DataFrame(extra)], ignore_index=True)
    return _cached(f"heur_K{k}", build)


# ---------------------------------------------------------------------------
# Q4-26：局部最优网络（单点移动邻域）
# ---------------------------------------------------------------------------
def _obj_keys(k: int, beta: float) -> list[tuple]:
    """与求解代码 heuristic.objective_key 相同的字典序键：（均衡门槛违约量，缺口，资源总量，最大组份额）。"""
    ev = D.evaluated(k)
    viol = np.maximum(0.0, beta / k - ev.min_share)
    return [(round(float(v), 12), round(float(g), 9), round(float(t), 9), round(float(b), 9))
            for v, g, t, b in zip(viol, ev.f_gap, ev.f_tot, ev.f_bal, strict=True)]


def _move(row: list[int], node: int, dst: int) -> list[int] | None:
    src = next(g for g, m in enumerate(row) if m >> node & 1)
    if dst == src:
        return list(row)
    out = list(row)
    out[src] &= ~(1 << node)
    out[dst] |= 1 << node
    return None if any(m == 0 for m in out) else out


@cache
def _lon_core(k: int, beta: float = D.BETA):
    ev = D.evaluated(k)
    n = n_nodes()
    keys = _obj_keys(k, beta)
    idx = _index_of(k)
    P = len(ev.masks)
    nbrs = []
    for i in range(P):
        row = [int(m) for m in ev.masks[i]]
        nb = []
        for node in range(n):
            for dst in range(k):
                c = _move(row, node, dst)
                if c is not None and c != row:
                    nb.append(idx[tuple(sorted(c))])
        nbrs.append(nb)
    # 最优改进下降：移到严格更优的邻居中最优者（同键时取下标小者，保证确定）；没有严格更优的邻居即为局部最优
    succ = np.array([min((j for j in nbrs[i] if keys[j] < keys[i]), key=lambda j: (keys[j], j), default=i)
                     for i in range(P)])
    lo = np.arange(P)
    for i in range(P):
        j = i
        while succ[j] != j:
            j = succ[j]
        lo[i] = j
    return keys, nbrs, lo


def lon(k: int, beta: float = D.BETA, kick: int = 2) -> dict:
    """局部最优网络。nodes：局部最优（下标、目标、吸引盆大小）；edges：从局部最优出发做 kick 次随机迁移
    （与迭代局部搜索相同：均匀选一个超节点，移到其余组中均匀选的一组），再做最优改进下降到达的局部最优与概率。
    全部 (n·(K−1))^kick 个扰动序列逐一枚举，概率是精确值；产生空组的扰动计为无效（迭代局部搜索跳过这一轮）。"""
    def build():
        ev = D.evaluated(k)
        keys, _, lo = _lon_core(k, beta)
        idx = _index_of(k)
        n = n_nodes()
        opt = sorted(set(int(x) for x in lo), key=lambda o: keys[o])
        basin = {o: int((lo == o).sum()) for o in opt}
        moves = [(node, dst) for node in range(n) for dst in range(k - 1)]
        edges = []
        for o in opt:
            cnt: dict[int, int] = {}
            invalid = 0
            for seq in itertools.product(moves, repeat=kick):
                row = [int(m) for m in ev.masks[o]]
                ok = True
                for node, d in seq:
                    src = next(g for g, m in enumerate(row) if m >> node & 1)
                    dst = d + (d >= src)
                    row[src] &= ~(1 << node)
                    row[dst] |= 1 << node
                if any(m == 0 for m in row):
                    invalid += 1
                    ok = False
                if ok:
                    t = int(lo[idx[tuple(sorted(row))]])
                    cnt[t] = cnt.get(t, 0) + 1
            total = len(moves) ** kick
            for t, c in cnt.items():
                edges.append({"src": o, "dst": t, "prob": c / total, "improving": keys[t] < keys[o]})
            edges.append({"src": o, "dst": -1, "prob": invalid / total, "improving": False})
        nodes = [{"idx": o, "gap": float(ev.f_gap[o]), "tot": float(ev.f_tot[o]), "bal": float(ev.f_bal[o]),
                  "min_share": float(ev.min_share[o]), "viol": keys[o][0], "basin": basin[o],
                  "groups": " | ".join(",".join(g) for g in D.describe(k, o))} for o in opt]
        return {"nodes": nodes, "edges": edges, "P": len(ev.masks), "kick": kick}
    return _cached_json(f"lon_K{k}", build, beta, kick)


def solver_ls_terminals(k: int, beta: float = D.BETA) -> pd.DataFrame:
    """求解代码的局部搜索（首次改进，迁移 + 交换）从全部划分出发的终点分布（对照用）。"""
    def build():
        from uavr.solvers.q4.heuristic import canonical, local_search
        tb = D.tables()
        ev = D.evaluated(k)
        cnt: dict[int, int] = {}
        for row in ev.masks:
            r = local_search(tb, [int(m) for m in row], beta)
            j = index_of_masks(k, canonical(r.masks))
            cnt[j] = cnt.get(j, 0) + 1
        return pd.DataFrame([{"idx": j, "count": c, "gap": float(ev.f_gap[j]), "tot": float(ev.f_tot[j])}
                             for j, c in sorted(cnt.items(), key=lambda x: -x[1])])
    return _cached(f"ls_terminals_K{k}", build, beta)


# ---------------------------------------------------------------------------
# Q4-27：信息变差距离与经典 MDS
# ---------------------------------------------------------------------------
def vi_matrix(L1: np.ndarray, L2: np.ndarray) -> np.ndarray:
    """两组划分（组号矩阵，元素等权）之间的信息变差距离 VI = H(X|Y) + H(Y|X)（bit）。"""
    n = L1.shape[1]
    k1, k2 = int(L1.max()) + 1, int(L2.max()) + 1
    O1 = np.stack([(L1 == a) for a in range(k1)], axis=1).astype(float)
    O2 = np.stack([(L2 == b) for b in range(k2)], axis=1).astype(float)
    C = np.einsum("pan,qbn->pqab", O1, O2) / n

    def h(p, axes):
        with np.errstate(divide="ignore", invalid="ignore"):
            return -np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0).sum(axis=axes)
    H1, H2 = h(O1.sum(2) / n, -1), h(O2.sum(2) / n, -1)
    Hj = h(C, (2, 3))
    return np.maximum(2 * Hj - H1[:, None] - H2[None, :], 0.0)


def classical_mds(Dm: np.ndarray, d: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """经典 MDS：B = −½ J D² J 的前 d 个特征向量 × √特征值。返回 (坐标, 全部特征值降序)。"""
    P = len(Dm)
    J = np.eye(P) - 1.0 / P
    B = -0.5 * J @ (Dm ** 2) @ J
    w, V = np.linalg.eigh(B)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    X = V[:, :d] * np.sqrt(np.maximum(w[:d], 0.0))
    # 符号固定：本文方案（第 0 个点）落在第一象限的左侧
    for j in range(d):
        if X[0, j] > 0:
            X[:, j] = -X[:, j]
    return X, w


def mds_points(k: int) -> pd.DataFrame:
    """MDS 点集：本文方案（第 0 个）、β = 0.5 与 β = 0 的精确前沿划分、资源最省与最均衡方案、启发式终点。
    每个划分一行，tags 用分号连接其全部来源。"""
    def build():
        ev = D.evaluated(k)
        tags: dict[int, set] = {}
        i0 = D.selected_index(k, "main")
        tags.setdefault(i0, set()).add("main")
        for b, t in ((D.BETA, "front"), (0.0, "front0")):
            for i in front_indices(k, b):
                tags.setdefault(int(i), set()).add(t)
        for r, i in plan_indices(k).items():
            tags.setdefault(int(i), set()).add(r)
        h = heuristic_table(k)
        h = h[h.stage != "start"]                      # 只取启发式终点（起点是随机划分，会冲淡距离结构）
        for _, r in h.iterrows():
            tags.setdefault(int(r.idx), set()).add(f"{r.kind}_{r.stage}")
        ids = list(tags)
        L = labels(k)[ids]
        Dm = vi_matrix(L, L)
        X, w = classical_mds(Dm)
        pos = w[w > 1e-12].sum()
        cnt = h.groupby("idx").size()
        rows = []
        for a, i in enumerate(ids):
            rows.append({"idx": i, "x": X[a, 0], "y": X[a, 1], "gap": float(ev.f_gap[i]), "tot": float(ev.f_tot[i]),
                         "bal": float(ev.f_bal[i]), "feasible": bool(feasible(k)[i]),
                         "vi_to_main": float(Dm[a, 0]), "moves_to_main": transfer_distance(k, i, i0),
                         "tags": ";".join(sorted(tags[i])), "n_heur": int(cnt.get(i, 0)),
                         "ev1": w[0] / pos, "ev2": w[1] / pos, "neg_ratio": float(-w[w < 0].sum() / pos)})
        return pd.DataFrame(rows)
    return _cached(f"mds_K{k}", build)


# ---------------------------------------------------------------------------
# Q4-31：机动池规模 → 剩余缺口
# ---------------------------------------------------------------------------
def _pool_items(tb, masks: list[int], res: str):
    """与 milp.min_shared_pool 相同的任务表：(占用区间, 引用组)。"""
    from uavr.solvers.q4.data import TRANSPORT_RES
    inst = tb.inst
    if res in TRANSPORT_RES:
        items = []
        for kk, mm in enumerate(masks):
            for i in range(tb.n):
                if mm >> i & 1:
                    for t in tb.node_tasks[i]:
                        task = inst.transport[t]
                        if task.type_id == res[1]:
                            items.append((inst.interval(task, res), (kk,)))
        return items
    rel = inst.relay_by_id()
    groups_of: dict[str, set] = {}
    for kk, mm in enumerate(masks):
        for x in tb.relay_mask_ids(int(tb.refmask[mm])):
            groups_of.setdefault(x, set()).add(kk)
    return [(inst.interval(rel[x], res), tuple(sorted(g))) for x, g in groups_of.items()]


def min_units_with_pool(masks: list[int], res: str, m: int) -> tuple[int, int, list[int]]:
    """机动池至多 m 个单位时完成全部任务所需的最少单位总数（机动 + 各组专属）。

    模型与 milp.min_shared_pool 相同（任务—单位区间指派；中继架次由机动单位执行时只飞一次，
    由专属单位执行时每个引用组各需一份），区别只在：机动池规模上限固定为 m、目标为单位总数最少、不设库存上限。
    返回 (单位总数, 机动池用量, 各组专属数)。"""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    from uavr.solvers.q4.data import EPS_S, RES
    tb = D.tables()
    k = len(masks)
    items = _pool_items(tb, masks, res)
    if not items:
        return 0, 0, [0] * k
    ri = RES.index(res)
    starts = np.unique([s for (s, _), _ in items])
    cover = [[j for j, ((s, e), _) in enumerate(items) if s <= t + EPS_S and t < e - EPS_S] for t in starts]
    ub = [int(tb.req[mm, ri]) for mm in masks]              # 各组单独执行所需数是专属单位数的上界
    units = [("pool", None, u) for u in range(m)] + [("ded", kk, u) for kk in range(k) for u in range(ub[kk])]
    U, J = len(units), len(items)
    va = {}
    for j, (_, gs) in enumerate(items):
        for u, (kind, kk, _) in enumerate(units):
            if kind == "pool" or kk in gs:
                va[(j, u)] = len(va)
    nv = len(va) + J + U
    rows, lb, hb = [], [], []

    def add(cf, lo, hi):
        rows.append(cf)
        lb.append(lo)
        hb.append(hi)
    for j, (_, gs) in enumerate(items):
        add({**{va[(j, u)]: 1.0 for u, (kind, _, _) in enumerate(units) if kind == "pool"}, len(va) + j: -1.0}, 0, 0)
        for kk in gs:
            add({**{va[(j, u)]: 1.0 for u, (kind, k2, _) in enumerate(units) if kind == "ded" and k2 == kk},
                 len(va) + j: 1.0}, 1, 1)
    for u in range(U):
        for cov in cover:
            cf = {va[(j, u)]: 1.0 for j in cov if (j, u) in va}
            if cf:
                cf[len(va) + J + u] = -1.0
                add(cf, -np.inf, 0.0)
    for u in range(U - 1):
        if units[u][:2] == units[u + 1][:2]:
            add({len(va) + J + u: 1.0, len(va) + J + u + 1: -1.0}, 0, np.inf)
    A = lil_matrix((len(rows), nv))
    for r, cf in enumerate(rows):
        for j, v in cf.items():
            A[r, j] += v
    obj = np.zeros(nv)
    for u, (kind, _, _) in enumerate(units):
        obj[len(va) + J + u] = 1.0 + (1e-3 if kind == "pool" else 0.0)    # 单位总数最少；同总数时少用机动池
    r = milp(c=obj, constraints=[LinearConstraint(A.tocsr(), np.array(lb), np.array(hb))], integrality=np.ones(nv),
             bounds=Bounds(np.zeros(nv), np.ones(nv)), options={"disp": False, "time_limit": 120})
    if r.x is None:
        raise RuntimeError(f"机动池 MILP 无解：{res}, m = {m}：{r.message}")
    use = np.round(r.x[len(va) + J:]).astype(int)
    pool = int(sum(use[u] for u, (kind, _, _) in enumerate(units) if kind == "pool"))
    ded = [int(sum(use[u] for u, (kind, k2, _) in enumerate(units) if kind == "ded" and k2 == kk)) for kk in range(k)]
    return pool + sum(ded), pool, ded


def pool_by_resource(k: int) -> pd.DataFrame:
    """本文方案（K 组）逐类资源、逐个机动池上限 m = 0…库存 的最少单位总数与剩余缺口。"""
    def build():
        from uavr.solvers.q4.data import RES
        tb = D.tables()
        i = D.selected_index(k, "main")
        masks = [int(x) for x in D.evaluated(k).masks[i]]
        rows = []
        for ri, res in enumerate(RES):
            stock = int(tb.stock[ri])
            for m in range(stock + 1):
                tot, pool, ded = min_units_with_pool(masks, res, m)
                rows.append({"K": k, "res": res, "m": m, "total": tot, "pool_used": pool,
                             "dedicated": ",".join(map(str, ded)), "stock": stock, "gap": max(0, tot - stock)})
        return pd.DataFrame(rows)
    return _cached(f"pool_res_K{k}", build)


def pool_curve(k: int) -> pd.DataFrame:
    """机动池总规模 B → 最小剩余缺口 F(B) = min Σ_r gap_r(m_r)，Σ m_r ≤ B（逐类独立，分组背包 DP，精确）。
    另给出一条逐个加入单位的顺序（每一步都达到 F(B)），列 add_res 为第 B 个加入的单位的资源类（B ≥ 1）。"""
    pr = pool_by_resource(k)
    res_list = [r for r in D.RES if pr[pr.res == r].gap.iloc[0] > 0]
    g = {r: pr[pr.res == r].sort_values("m").gap.to_numpy() for r in res_list}
    Bmax = sum(int(np.flatnonzero(g[r] == 0)[0]) for r in res_list)
    # DP：best[B] = 最小剩余缺口
    best = {0: (sum(int(g[r][0]) for r in res_list), {r: 0 for r in res_list})}
    F = [best[0][0]]
    for B in range(1, Bmax + 1):
        cand = None
        for alloc in itertools.product(*[range(len(g[r])) for r in res_list]):
            if sum(alloc) > B:
                continue
            v = sum(int(g[r][a]) for r, a in zip(res_list, alloc, strict=True))
            if cand is None or v < cand[0]:
                cand = (v, dict(zip(res_list, alloc, strict=True)))
        F.append(cand[0])
    # 逐个加入的顺序：搜索一条每步都达到 F(B) 的嵌套序列（按 D.RES 顺序优先，深度优先）
    order: list[str] = []

    def dfs(alloc: dict, B: int) -> bool:
        if B == Bmax:
            return True
        for r in res_list:
            if alloc[r] + 1 < len(g[r]):
                a2 = {**alloc, r: alloc[r] + 1}
                if sum(int(g[x][a2[x]]) for x in res_list) == F[B + 1]:
                    order.append(r)
                    if dfs(a2, B + 1):
                        return True
                    order.pop()
        return False
    nested = dfs({r: 0 for r in res_list}, 0)
    rows = [{"K": k, "B": B, "F": F[B], "add_res": (order[B - 1] if nested and B >= 1 else "")}
            for B in range(Bmax + 1)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Q4-24：计算规模
# ---------------------------------------------------------------------------
def stirling_table(n_max: int = 30) -> pd.DataFrame:
    from uavr.solvers.q4 import enumerate as EN
    return pd.DataFrame([{"n": n, "K2": EN.stirling2(n, 2), "K3": EN.stirling2(n, 3), "K4": EN.stirling2(n, 4)}
                         for n in range(2, n_max + 1)])
