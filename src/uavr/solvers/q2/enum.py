"""思路一的前置：向量化枚举每种机型全部 ≤3 站的可行架次模板。

一个模板 = (机型 g, 访问顺序 r₁…r_m, 各站各类箱数)。要求：每站至少 1 箱、站点不重复、
载重 ≤ Q、容积 ≤ V、能耗 ≤ (1−ρ)E。能耗、时长、交付偏移、充电时间的口径与 `Q2Instance.evaluate`
逐项一致（逐段剩余载荷、300 s 准备 + 30 s/箱装载、三阶段航段时间、各站交接 = 基础 + 每箱），
浮点运算的结合顺序也逐项照抄，因此与 `evaluate` 的结果**逐位相等**（测试 `test_q2_bounds.py` 抽样核对）。

做法：对每个无序站点集合只做一次"载重 + 容积"可行组合的广播筛选，再对集合的每种访问顺序向量化计算
能耗与时间；等效航程 L(q) 在整数载荷上查表（与标量公式同一表达式计算）。
结果存为紧凑数组，缓存在 data/interim/q2_templates_<机型>.npz。
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ...config import get_paths
from .model import NK, Q2Instance, Template

MAX_STOPS = 3


def _interim_dir() -> Path:
    d = Path(get_paths().interim)
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class TemplateSet:
    """一种机型的全部可行模板（按生成顺序排列）。站点下标为服务区序号 0..14，空站用 −1 补齐。"""
    type_id: str
    route: np.ndarray        # (n, 3) int8
    n_stops: np.ndarray      # (n,) int8
    loads: np.ndarray        # (n, 3, 4) int8，空站为 0
    weight: np.ndarray       # (n,) float64，kg
    volume: np.ndarray       # (n,) float64，m³
    n_boxes: np.ndarray      # (n,) int16
    energy: np.ndarray       # (n,) float64，kWh
    duration: np.ndarray     # (n,) float64，s（含准备、装载、交接）
    arrive: np.ndarray       # (n, 3) float64，各站到达偏移（空站 nan）
    done: np.ndarray         # (n, 3) float64，各站交付完成偏移（空站 nan）
    soc: np.ndarray          # (n,) float64
    charge: np.ndarray       # (n,) float64，s
    enum_time_s: float = 0.0

    def __len__(self) -> int:
        return len(self.energy)

    def key(self, i: int) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
        m = int(self.n_stops[i])
        route = tuple(int(a) for a in self.route[i, :m])
        loads = tuple(tuple(int(x) for x in self.loads[i, j]) for j in range(m))
        return route, loads

    def template(self, inst: Q2Instance, i: int) -> Template:
        route, loads = self.key(i)
        return inst.evaluate(self.type_id, route, loads)

    def save(self, path: Path) -> None:
        arrs = {f.name: getattr(self, f.name) for f in fields(self) if isinstance(getattr(self, f.name), np.ndarray)}
        np.savez_compressed(path, type_id=np.array(self.type_id), enum_time_s=np.array(self.enum_time_s), **arrs)

    @staticmethod
    def load(path: Path) -> TemplateSet:
        z = np.load(path)
        kw = {f.name: z[f.name] for f in fields(TemplateSet) if f.name not in ("type_id", "enum_time_s")}
        return TemplateSet(str(z["type_id"]), enum_time_s=float(z["enum_time_s"]), **kw)


# ---------------------------------------------------------------------------
# 单站可行装载
# ---------------------------------------------------------------------------
def area_loads(inst: Q2Instance, type_id: str, a: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """服务区 a 的全部单站装载（各类箱数 ≤ 需求，至少 1 箱，载重 ≤ Q、容积 ≤ V）。"""
    t = inst.tp[type_id]
    rng = [range(int(inst.demand[a, k]) + 1) for k in range(NK)]
    L = np.array(list(itertools.product(*rng)), dtype=np.int64).reshape(-1, NK)
    L = L[L.sum(1) > 0]
    w = _wsum(L, inst.unit_w)
    v = _wsum(L, inst.unit_v)
    keep = (w <= t.Q + 1e-9) & (v <= t.V + 1e-9)
    return L[keep], w[keep], v[keep]


def _wsum(L: np.ndarray, unit: np.ndarray) -> np.ndarray:
    """与 evaluate 中 sum(n * unit[k] for k) 相同的累加顺序：((0 + n₀u₀) + n₁u₁) + …"""
    s = np.zeros(len(L))
    for k in range(NK):
        s = s + L[:, k] * unit[k]
    return s


def _l_table(inst: Q2Instance, type_id: str) -> tuple[np.ndarray, np.ndarray]:
    """整数载荷 q = 0..Q 的等效航程。首段载荷是 Python float，后续各段是 numpy 标量，分别按原表达式计算。"""
    t = inst.tp[type_id]
    qmax = int(round(t.Q))
    first, later = [], []
    for q in range(qmax + 1):
        qf = float(q)
        qq = min(max(qf, 0.0), t.Q)
        first.append(t.L0 - (t.L0 - t.LF) * (qq / t.Q) ** 1.5)
        qn = np.float64(q)
        qq = min(max(qn, 0.0), t.Q)
        later.append(t.L0 - (t.L0 - t.LF) * (qq / t.Q) ** 1.5)
    return np.array(first, dtype=np.float64), np.array(later, dtype=np.float64)


# ---------------------------------------------------------------------------
# 一条访问顺序上的批量评估
# ---------------------------------------------------------------------------
def _eval_route(inst: Q2Instance, type_id: str, route: tuple[int, ...], stop_loads: list[np.ndarray],
                ltab: tuple[np.ndarray, np.ndarray]):
    """route 为服务区下标序列；stop_loads[j] 为 (n, 4) 各站装载。返回按 evaluate 口径的各量（未做能耗过滤）。"""
    t = inst.tp[type_id]
    uw, uv = inst.unit_w, inst.unit_v
    n = len(stop_loads[0])
    w_stop = [_wsum(ld, uw) for ld in stop_loads]
    v_stop = [_wsum(ld, uv) for ld in stop_loads]
    n_stop = [ld.sum(1) for ld in stop_loads]
    w_tot = np.zeros(n)
    v_tot = np.zeros(n)
    n_tot = np.zeros(n, dtype=np.int64)
    for j in range(len(route)):
        w_tot = w_tot + w_stop[j]
        v_tot = v_tot + v_stop[j]
        n_tot = n_tot + n_stop[j]
    nodes = [0] + [a + 1 for a in route] + [0]
    q = w_tot.copy()
    e = np.zeros(n)
    tm = t.prep + t.load_pb * n_tot.astype(np.float64)
    arr = np.full((n, MAX_STOPS), np.nan)
    done = np.full((n, MAX_STOPS), np.nan)
    first_tab, later_tab = ltab
    for s in range(len(nodes) - 1):
        i, j = nodes[s], nodes[s + 1]
        qi = np.rint(q).astype(np.int64)
        L = first_tab[qi] if s == 0 else later_tab[qi]
        ed = t.E * inst.dist[i, j]
        eu = t.eta * inst.kwh_j
        e = e + (ed / L + (t.m0 + q) * inst.g * inst.h_up[i, j] / eu)
        seg = inst.h_up[i, j] / t.v_up + inst.dist[i, j] / t.v_c + inst.h_dn[i, j] / t.v_dn
        tm = tm + seg
        if s < len(route):
            arr[:, s] = tm
            tm = tm + (t.ho_base + t.ho_pb * n_stop[s].astype(np.float64))
            done[:, s] = tm
            q = np.round(q - w_stop[s], 9)
    soc = 1.0 - e / t.E
    sc = np.clip(soc, 0.0, 1.0)
    charge = np.where(sc < 0.90, t.t_full * (0.65 * (0.90 - sc) / 0.90 + 0.35),
                      t.t_full * 0.35 * (1.0 - sc) / 0.10)
    return w_tot, v_tot, n_tot, e, tm, arr, done, soc, charge


def enumerate_type(inst: Q2Instance, type_id: str, max_stops: int = MAX_STOPS, verbose: bool = False) -> TemplateSet:
    t0 = time.perf_counter()
    t = inst.tp[type_id]
    na = inst.n_area
    per = [area_loads(inst, type_id, a) for a in range(na)]
    ltab = _l_table(inst, type_id)
    chunks: dict[str, list] = {k: [] for k in ("route", "n_stops", "loads", "weight", "volume", "n_boxes", "energy",
                                               "duration", "arrive", "done", "soc", "charge")}

    def emit(route: tuple[int, ...], stop_loads: list[np.ndarray]) -> None:
        if len(stop_loads[0]) == 0:
            return
        w, v, nb, e, dur, arr, dn, soc, chg = _eval_route(inst, type_id, route, stop_loads, ltab)
        ok = (w <= t.Q + 1e-9) & (v <= t.V + 1e-9) & (e <= t.e_avail + 1e-9)
        if not ok.any():
            return
        m = int(ok.sum())
        r = np.full((m, MAX_STOPS), -1, dtype=np.int8)
        ld = np.zeros((m, MAX_STOPS, NK), dtype=np.int8)
        for j, a in enumerate(route):
            r[:, j] = a
            ld[:, j, :] = stop_loads[j][ok]
        chunks["route"].append(r)
        chunks["n_stops"].append(np.full(m, len(route), dtype=np.int8))
        chunks["loads"].append(ld)
        chunks["weight"].append(w[ok])
        chunks["volume"].append(v[ok])
        chunks["n_boxes"].append(nb[ok].astype(np.int16))
        chunks["energy"].append(e[ok])
        chunks["duration"].append(dur[ok])
        chunks["arrive"].append(arr[ok])
        chunks["done"].append(dn[ok])
        chunks["soc"].append(soc[ok])
        chunks["charge"].append(chg[ok])

    for size in range(1, max_stops + 1):
        for combo in itertools.combinations(range(na), size):
            Ls = [per[a][0] for a in combo]
            if any(len(x) == 0 for x in Ls):
                continue
            # 载重、容积的广播可行性筛选（与访问顺序无关）
            W = per[combo[0]][1]
            V = per[combo[0]][2]
            idx = [np.arange(len(Ls[0]))]
            for a in combo[1:]:
                wa, va = per[a][1], per[a][2]
                Wn = W[:, None] + wa[None, :]
                Vn = V[:, None] + va[None, :]
                ok = (Wn <= t.Q + 1e-9) & (Vn <= t.V + 1e-9)
                ii, jj = np.nonzero(ok)
                idx = [x[ii] for x in idx] + [jj]
                W, V = Wn[ii, jj], Vn[ii, jj]
                if len(W) == 0:
                    break
            if len(W) == 0:
                continue
            base = [Ls[p][idx[p]] for p in range(size)]
            for perm in itertools.permutations(range(size)):
                emit(tuple(combo[p] for p in perm), [base[p] for p in perm])
        if verbose:
            print(f"[enum {type_id}] {size} 站完成，累计 {sum(len(x) for x in chunks['energy'])} 个，"
                  f"{time.perf_counter() - t0:.1f} s")
    cat = {k: (np.concatenate(v) if v else np.zeros((0,) + ((MAX_STOPS,) if k in ("route", "arrive", "done")
                                                            else (MAX_STOPS, NK) if k == "loads" else ())))
           for k, v in chunks.items()}
    return TemplateSet(type_id, enum_time_s=time.perf_counter() - t0, **cat)


def load_or_enumerate(inst: Q2Instance, type_id: str, refresh: bool = False, verbose: bool = False) -> TemplateSet:
    path = _interim_dir() / f"q2_templates_{type_id}.npz"
    if path.exists() and not refresh:
        return TemplateSet.load(path)
    ts = enumerate_type(inst, type_id, verbose=verbose)
    ts.save(path)
    return ts


def all_templates(inst: Q2Instance, refresh: bool = False, verbose: bool = False) -> dict[str, TemplateSet]:
    return {g: load_or_enumerate(inst, g, refresh, verbose) for g in inst.types}
