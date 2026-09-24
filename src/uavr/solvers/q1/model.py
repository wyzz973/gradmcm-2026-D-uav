"""问题一的公共模型：实例、装载模式、方案。

装载模式（Pattern）：一个架次在某服务区用某机型装载的各类货箱箱数向量
    counts = (n_MED, n_WAT, n_FOD, n_HYG)。
同区同类货箱规格相同（数据校验 B05），因此模式完全刻画了架次的质量、体积、能耗与时长；
具体箱号在求解后按"首批包"规则分配（assign.py）。
"""
from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ...domain.entities import DroneType, Scenario
from ...io.schema import KIND_ORDER
from ...physics.arcs import Arc
from ...physics.charging import charge_time_s
from ...physics.energy import arc_time, direct_trip_energy, max_safe_payload

OBJECTIVES = ("sorties", "energy", "time")
_TOL = 1e-9


@dataclass(frozen=True)
class Pattern:
    area_id: str
    type_id: str
    counts: tuple[int, int, int, int]
    weight_kg: float
    volume_m3: float
    n_boxes: int
    energy_kwh: float
    duration_s: float
    soc_end: float
    charge_s: float

    def cost(self, obj: str) -> float:
        return {"sorties": 1.0, "energy": self.energy_kwh, "time": self.duration_s}[obj]

    def label(self) -> str:
        return f"{self.type_id}[" + ",".join(f"{k}{n}" for k, n in zip(KIND_ORDER, self.counts, strict=True) if n) + "]"


def direct_trip_duration(dt: DroneType, out: Arc, back: Arc, n_boxes: int) -> float:
    """单点往返架次时长（口径 §3.4）：准备 + 装载 + 去程 + 交接 + 回程。"""
    return (dt.prep_s + dt.load_per_box_s * n_boxes + arc_time(dt, out).total_s
            + dt.handover_base_s + dt.handover_per_box_s * n_boxes + arc_time(dt, back).total_s)


@dataclass
class Q1Instance:
    scn: Scenario
    arcs: dict[tuple[str, str], Arc]
    rho: float
    types: tuple[str, ...]
    demand: dict[str, tuple[int, int, int, int]]          # 各区各类箱数
    unit_w: dict[str, float]                              # 各类单箱质量
    unit_v: dict[str, float]
    qstar: dict[tuple[str, str], float] = field(default_factory=dict)
    patterns: dict[str, list[Pattern]] = field(default_factory=dict)   # 按服务区

    def area_patterns(self, area: str, types: Iterable[str] | None = None) -> list[Pattern]:
        ts = set(types or self.types)
        return [p for p in self.patterns[area] if p.type_id in ts]


def area_demand(scn: Scenario, area: str) -> tuple[int, int, int, int]:
    cnt = dict.fromkeys(KIND_ORDER, 0)
    for b in scn.boxes_by_area[area]:
        cnt[b.kind] += 1
    return tuple(cnt[k] for k in KIND_ORDER)


def make_pattern(inst_scn: Scenario, arcs, area: str, type_id: str, counts: Sequence[int],
                 unit_w: dict[str, float], unit_v: dict[str, float]) -> Pattern:
    dt = inst_scn.drone_types[type_id]
    out, back = arcs[(inst_scn.depot_id, area)], arcs[(area, inst_scn.depot_id)]
    w = float(sum(n * unit_w[k] for n, k in zip(counts, KIND_ORDER, strict=True)))
    v = float(sum(n * unit_v[k] for n, k in zip(counts, KIND_ORDER, strict=True)))
    n = int(sum(counts))
    e = direct_trip_energy(dt, out, back, w, inst_scn.const)
    soc = 1.0 - e / dt.energy_kwh
    return Pattern(area, type_id, tuple(int(c) for c in counts), w, v, n, e,
                   direct_trip_duration(dt, out, back, n), soc, charge_time_s(soc, dt.t_full_s))


def build_instance(scn: Scenario, arcs: dict[tuple[str, str], Arc], rho: float | None = None,
                   types: Sequence[str] = ("A", "B", "C")) -> Q1Instance:
    """枚举全部可行装载模式：箱数不超过需求、质量 ≤ Q、体积 ≤ V、往返能耗 ≤ (1−ρ)E。"""
    rho_by_type = {g: (scn.drone_types[g].return_soc_min if rho is None else rho) for g in types}
    unit_w = {k: next(b.weight_kg for b in scn.boxes.values() if b.kind == k) for k in KIND_ORDER}
    unit_v = {k: next(b.volume_m3 for b in scn.boxes.values() if b.kind == k) for k in KIND_ORDER}
    inst = Q1Instance(scn, arcs, rho if rho is not None else rho_by_type[types[0]], tuple(types),
                      {a: area_demand(scn, a) for a in scn.area_ids}, unit_w, unit_v)
    for a in scn.area_ids:
        out, back = arcs[(scn.depot_id, a)], arcs[(a, scn.depot_id)]
        pats = []
        for g in types:
            dt = scn.drone_types[g]
            cap_e = (1.0 - rho_by_type[g]) * dt.energy_kwh
            inst.qstar[(a, g)] = max_safe_payload(dt, out, back, scn.const, rho_by_type[g])
            for counts in itertools.product(*[range(n + 1) for n in inst.demand[a]]):
                if sum(counts) == 0:
                    continue
                w = sum(n * unit_w[k] for n, k in zip(counts, KIND_ORDER, strict=True))
                v = sum(n * unit_v[k] for n, k in zip(counts, KIND_ORDER, strict=True))
                if w > dt.max_payload_kg + _TOL or v > dt.max_volume_m3 + _TOL:
                    continue
                p = make_pattern(scn, arcs, a, g, counts, unit_w, unit_v)
                if p.energy_kwh <= cap_e + _TOL:
                    pats.append(p)
        inst.patterns[a] = pats
    return inst


# ---------------------------------------------------------------------------
# 方案（按区的模式组合）
# ---------------------------------------------------------------------------
@dataclass
class AreaPlan:
    area_id: str
    items: list[tuple[Pattern, int]]      # (模式, 使用架次数)

    @property
    def sorties(self) -> int:
        return sum(k for _, k in self.items)

    @property
    def energy(self) -> float:
        return sum(p.energy_kwh * k for p, k in self.items)

    @property
    def time(self) -> float:
        return sum(p.duration_s * k for p, k in self.items)

    def objectives(self) -> tuple[float, float, float]:
        return float(self.sorties), self.energy, self.time

    def covers(self, demand: Sequence[int]) -> bool:
        tot = np.zeros(4, int)
        for p, k in self.items:
            tot += np.array(p.counts) * k
        return tuple(int(x) for x in tot) == tuple(demand)

    def type_mix(self) -> dict[str, int]:
        mix: dict[str, int] = {}
        for p, k in self.items:
            mix[p.type_id] = mix.get(p.type_id, 0) + k
        return mix


@dataclass
class Plan:
    plan_id: str
    description: str
    areas: dict[str, AreaPlan]

    @property
    def sorties(self) -> int:
        return sum(ap.sorties for ap in self.areas.values())

    @property
    def energy(self) -> float:
        return sum(ap.energy for ap in self.areas.values())

    @property
    def time(self) -> float:
        return sum(ap.time for ap in self.areas.values())

    def objectives(self) -> tuple[float, float, float]:
        return float(self.sorties), self.energy, self.time

    def type_mix(self) -> dict[str, int]:
        mix: dict[str, int] = {}
        for ap in self.areas.values():
            for g, k in ap.type_mix().items():
                mix[g] = mix.get(g, 0) + k
        return dict(sorted(mix.items()))

    def summary(self) -> dict:
        return {"plan_id": self.plan_id, "description": self.description, "sorties": self.sorties,
                "energy_kwh": self.energy, "time_s": self.time, "time_h": self.time / 3600,
                **{f"n_{g}": k for g, k in self.type_mix().items()}}
