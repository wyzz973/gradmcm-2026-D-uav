"""问题二的公共模型：类级需求、架次模板的快速评估。

- 需求按（服务区 a, 物资类 k）聚合：同区同类货箱的质量、体积、期望时间、优先系数都相同（数据校验 B05，
  并已逐项核对），硬时限在同一（a, k）内也只有一个截止值、至多 2 箱。因此架次只需记"各站各类箱数"，
  具体箱号在调度后按"最早送达的交付承担硬时限箱"分配（交换论证不损失最优性）。
- 架次模板 = (机型 g, 访问顺序, 各站各类箱数)。评估口径与 physics.sortie.evaluate_sortie 完全一致
  （逐段剩余载荷算能耗、300 s 准备 + 30 s/箱装载、三阶段航段时间、各站交接 = 基础 + 每箱），
  这里只做纯数值的快速版本，供启发式与候选池使用；最终方案仍用 evaluate_sortie 生成完整时间线。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ...domain.entities import Scenario
from ...io.schema import KIND_ORDER
from ...physics.arcs import Arc
from ...physics.charging import charge_time_s

KINDS = tuple(KIND_ORDER)
NK = len(KINDS)
INF = float("inf")


@dataclass(frozen=True)
class TypeParams:
    type_id: str
    m0: float
    Q: float
    V: float
    L0: float
    LF: float
    E: float
    e_avail: float
    v_c: float
    v_up: float
    v_dn: float
    eta: float
    prep: float
    load_pb: float
    ho_base: float
    ho_pb: float
    t_full: float
    n_drones: int
    n_batt: int


@dataclass(frozen=True)
class Template:
    """一个架次模板的评估结果（开始时刻取 0 的相对量）。"""
    type_id: str
    route: tuple[int, ...]                 # 服务区下标（0..n_area-1），按访问顺序
    loads: tuple[tuple[int, ...], ...]     # 各站各类箱数，形如 ((m,w,f,h), ...)
    weight_kg: float
    volume_m3: float
    n_boxes: int
    energy_kwh: float
    duration_s: float                      # 往返时间（含准备、装载、交接）
    arrive_s: tuple[float, ...]            # 各站到达偏移
    done_s: tuple[float, ...]              # 各站交接结束偏移（交付完成）
    soc_end: float
    charge_s: float
    feasible: bool

    @property
    def n_stops(self) -> int:
        return len(self.route)

    def key(self) -> tuple:
        return (self.type_id, self.route, self.loads)


@dataclass
class Q2Instance:
    scn: Scenario
    arcs: dict[tuple[str, str], Arc]
    areas: list[str]                       # S001..S015
    demand: np.ndarray                     # (n_area, 4) 箱数
    hard_n: np.ndarray                     # (n_area, 4) 硬时限箱数
    hard_d: np.ndarray                     # (n_area, 4) 硬截止时间（无则 inf）
    exp_t: np.ndarray                      # (n_area, 4) 期望送达时间
    prio: np.ndarray                       # (n_area, 4) 应急优先系数
    unit_w: np.ndarray                     # (4,) 单箱质量
    unit_v: np.ndarray                     # (4,)
    tp: dict[str, TypeParams]
    dist: np.ndarray                       # (n_area+1, n_area+1) 水平距离，下标 0 = O01
    h_up: np.ndarray                       # 爬升高度
    h_dn: np.ndarray                       # 下降高度
    g: float = 9.81
    kwh_j: float = 3.6e6
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_area(self) -> int:
        return len(self.areas)

    @property
    def types(self) -> tuple[str, ...]:
        return tuple(self.tp)

    def area_index(self, area_id: str) -> int:
        return self.areas.index(area_id)

    # ------------------------------------------------------------------ 评估
    def evaluate(self, type_id: str, route, loads) -> Template:
        route = tuple(int(a) for a in route)
        loads = tuple(tuple(int(x) for x in ld) for ld in loads)
        key = (type_id, route, loads)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        t = self.tp[type_id]
        uw, uv = self.unit_w, self.unit_v
        w_stop = [sum(n * uw[k] for k, n in enumerate(ld)) for ld in loads]
        n_stop = [sum(ld) for ld in loads]
        w_tot = float(sum(w_stop))
        v_tot = float(sum(sum(n * uv[k] for k, n in enumerate(ld)) for ld in loads))
        n_tot = int(sum(n_stop))
        nodes = [0] + [a + 1 for a in route] + [0]
        q = w_tot
        e = 0.0
        tm = t.prep + t.load_pb * n_tot
        arr, done = [], []
        for s in range(len(nodes) - 1):
            i, j = nodes[s], nodes[s + 1]
            qq = min(max(q, 0.0), t.Q)
            L = t.L0 - (t.L0 - t.LF) * (qq / t.Q) ** 1.5
            e += t.E * self.dist[i, j] / L + (t.m0 + q) * self.g * self.h_up[i, j] / (t.eta * self.kwh_j)
            tm += self.h_up[i, j] / t.v_up + self.dist[i, j] / t.v_c + self.h_dn[i, j] / t.v_dn
            if s < len(route):
                arr.append(tm)
                tm += t.ho_base + t.ho_pb * n_stop[s]
                done.append(tm)
                q = round(q - w_stop[s], 9)
        soc = 1.0 - e / t.E
        ok = (w_tot <= t.Q + 1e-9 and v_tot <= t.V + 1e-9 and e <= t.e_avail + 1e-9 and n_tot > 0
              and all(n > 0 for n in n_stop) and len(set(route)) == len(route))
        tpl = Template(type_id, route, loads, w_tot, v_tot, n_tot, e, tm, tuple(arr), tuple(done), soc,
                       charge_s_time(soc, t.t_full), bool(ok))
        self._cache[key] = tpl
        return tpl

    def tardiness(self, tpl: Template, start_s: float) -> float:
        """模板在 start_s 开始时的加权延误（优先系数 × 秒）。"""
        tot = 0.0
        for a, ld, dn in zip(tpl.route, tpl.loads, tpl.done_s, strict=True):
            t_done = start_s + dn
            for k, n in enumerate(ld):
                if n:
                    late = t_done - self.exp_t[a, k]
                    if late > 0:
                        tot += n * self.prio[a, k] * late
        return tot


def charge_s_time(soc: float, t_full: float) -> float:
    return charge_time_s(soc, t_full)


def build_instance(scn: Scenario, arcs: dict[tuple[str, str], Arc], rho: float | None = None) -> Q2Instance:
    areas = list(scn.area_ids)
    na = len(areas)
    dem = np.zeros((na, NK), int)
    hn = np.zeros((na, NK), int)
    hd = np.full((na, NK), INF)
    ex = np.zeros((na, NK))
    pr = np.zeros((na, NK))
    uw = np.zeros(NK)
    uv = np.zeros(NK)
    for b in scn.boxes.values():
        a, k = areas.index(b.area_id), KINDS.index(b.kind)
        dem[a, k] += 1
        ex[a, k] = b.expected_s
        pr[a, k] = b.priority
        uw[k], uv[k] = b.weight_kg, b.volume_m3
        if b.hard_deadline_s is not None:
            hn[a, k] += 1
            hd[a, k] = min(hd[a, k], b.hard_deadline_s)
    nodes = [scn.depot_id] + areas
    n = len(nodes)
    dist = np.zeros((n, n))
    up = np.zeros((n, n))
    dn = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                arc = arcs[(nodes[i], nodes[j])]
                dist[i, j], up[i, j], dn[i, j] = arc.d_m, max(arc.climb_m, 0.0), max(arc.descent_m, 0.0)
    tp = {}
    for g, dt in scn.drone_types.items():
        r = dt.return_soc_min if rho is None else rho
        tp[g] = TypeParams(g, dt.empty_mass_kg, dt.max_payload_kg, dt.max_volume_m3, dt.range_empty_m,
                           dt.range_full_m, dt.energy_kwh, (1.0 - r) * dt.energy_kwh, dt.v_cruise_ms,
                           dt.v_climb_ms, dt.v_descent_ms, dt.eta_climb, dt.prep_s, dt.load_per_box_s,
                           dt.handover_base_s, dt.handover_per_box_s, dt.t_full_s, dt.n_drones, dt.n_batteries)
    return Q2Instance(scn, arcs, areas, dem, hn, hd, ex, pr, uw, uv, tp, dist, up, dn, scn.const.g,
                      scn.const.kwh_in_joule)
