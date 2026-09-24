"""问题四输入：读取问题三的联合调度方案，构建任务、中继引用关系与资源占用区间。

资源占用区间（口径 §4.2，左闭右开，下一任务开始 ≥ 本区间右端即可复用）：

| 资源类 | 占用区间 |
|---|---|
| UA/UB/UC 运输机（分型） | [架次开始, 返回 O01) |
| BA/BB/BC 电池（分型） | [架次开始, 返回 + 充满时间(返航 SOC)) |
| R 中继机 | [中继架次开始, 返回 + 架次周转 300 s) |
| M 中继能源组件 | [中继架次开始, 返回 + 充满时间(返航 SOC)) |

充满时间统一按口径 §4.1 由返航 SOC 重算（与方案中记录的 charge_s 对照，不一致时记入告警）。
中继引用关系取自通信保障表中"保障方式 = 中继"的记录。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ...config import get_paths
from ...domain.solution import Solution
from ...physics.charging import charge_time_s

RES: tuple[str, ...] = ("UA", "UB", "UC", "BA", "BB", "BC", "R", "M")
TRANSPORT_RES: tuple[str, ...] = RES[:6]
RELAY_RES: tuple[str, ...] = RES[6:]
RES_CN = {"UA": "A型运输无人机", "UB": "B型运输无人机", "UC": "C型运输无人机", "BA": "A型电池",
          "BB": "B型电池", "BC": "C型电池", "R": "中继无人机", "M": "中继能源组件"}
RES_UNIT = {"UA": "架", "UB": "架", "UC": "架", "BA": "组", "BB": "组", "BC": "组", "R": "架", "M": "组"}
EPS_S = 1e-6          # 区间端点容差（s）：浮点误差造成的"首尾相接"不算重叠


@dataclass(frozen=True)
class Task:
    """一个需要占用资源的任务：运输架次或中继架次。"""
    task_id: str
    kind: str                       # "transport" | "relay"
    type_id: str                    # A / B / C / R
    unit_id: str | None             # 问题三指派的运输机或中继机编号
    energy_unit_id: str | None      # 问题三指派的电池或能源组件编号
    start_s: float
    return_s: float
    charge_s: float                 # 按口径重算的充满时间
    soc_end: float
    energy_kwh: float
    areas: tuple[str, ...] = ()     # 运输架次访问的服务区（按访问顺序）
    n_boxes: int = 0
    weight_kg: float = 0.0
    station_id: str | None = None   # 中继架次的悬停站点
    service_s: float = 0.0          # 中继服务时长
    relay_refs: tuple[str, ...] = ()  # 运输架次引用的中继架次

    @property
    def busy_s(self) -> float:
        return self.return_s - self.start_s

    def resources(self) -> tuple[str, str]:
        """(机体资源类, 能源资源类)。"""
        if self.kind == "transport":
            return f"U{self.type_id}", f"B{self.type_id}"
        return "R", "M"


@dataclass
class Q4Instance:
    source: str
    transport: list[Task]
    relays: list[Task]
    areas: list[str]
    stock: dict[str, int]                       # 库存（8 类）
    unit_ids: dict[str, list[str]]              # 库存单位编号（8 类）
    relay_turnaround_s: float
    population: dict[str, float] = field(default_factory=dict)
    area_xy: dict[str, tuple[float, float]] = field(default_factory=dict)   # UTM 49N
    orphans: list[str] = field(default_factory=list)                        # 未被引用的中继架次
    warnings: list[str] = field(default_factory=list)

    @property
    def tasks(self) -> list[Task]:
        return self.transport + self.relays

    def relay_by_id(self) -> dict[str, Task]:
        return {t.task_id: t for t in self.relays}

    def interval(self, task: Task, res: str) -> tuple[float, float]:
        """任务在资源类 res 上的占用区间 [s, e)。"""
        if res.startswith("U"):
            return task.start_s, task.return_s
        if res.startswith("B") or res == "M":
            return task.start_s, task.return_s + task.charge_s
        if res == "R":
            return task.start_s, task.return_s + self.relay_turnaround_s
        raise KeyError(res)

    def tasks_of(self, res: str) -> list[Task]:
        """占用资源类 res 的全部任务（运输类按机型筛选）。"""
        if res in RELAY_RES:
            return list(self.relays)
        g = res[1]
        return [t for t in self.transport if t.type_id == g]


def _read_processed(name: str) -> pd.DataFrame:
    return pd.read_csv(get_paths().processed / name, encoding="utf-8-sig")


def load_inventory() -> tuple[dict[str, int], dict[str, list[str]], dict[str, float], float, float]:
    """库存数量与编号（直接读规范化数据，不加载 DEM）。返回 (stock, unit_ids, t_full, 中继周转, 中继 t_full)。"""
    drones = _read_processed("drones.csv")
    batts = _read_processed("batteries.csv")
    relays = _read_processed("relays.csv")
    mods = _read_processed("energy_modules.csv")
    rtype = _read_processed("relay_types.csv").iloc[0]
    dtypes = _read_processed("drone_types.csv").set_index("type_id")
    ids: dict[str, list[str]] = {}
    for g in ("A", "B", "C"):
        ids[f"U{g}"] = sorted(drones.loc[drones.type_id == g, "drone_id"].tolist())
        ids[f"B{g}"] = sorted(batts.loc[batts.type_id == g, "battery_id"].tolist())
    ids["R"] = sorted(relays.relay_id.tolist())
    ids["M"] = sorted(mods.module_id.tolist())
    stock = {r: len(ids[r]) for r in RES}
    t_full = {g: float(dtypes.loc[g, "t_full_s"]) for g in ("A", "B", "C")}
    t_full["R"] = float(rtype.t_full_s)
    return stock, ids, t_full, float(rtype.turnaround_s), float(rtype.t_full_s)


def _area_meta() -> tuple[list[str], dict[str, float], dict[str, tuple[float, float]]]:
    nd = _read_processed("nodes.csv")
    ar = nd[nd.kind == "area"].sort_values("node_id")
    pop = {r.node_id: (0.0 if pd.isna(r.population) else float(r.population)) for r in ar.itertuples()}
    xy = {r.node_id: (float(r.x_m), float(r.y_m)) for r in ar.itertuples()}
    return ar.node_id.tolist(), pop, xy


def build_instance(sol: Solution, source: str = "", orphan_policy: str = "drop") -> Q4Instance:
    """由问题三 Solution 构建问题四实例。

    orphan_policy：未被任何运输架次引用的中继架次如何处理。
      "drop"（默认）：不计入任何组，记入 orphans 与告警；
      "keep_station"：计入引用了同一站点其他中继架次的全部组（偏保守）。
    """
    stock, ids, t_full, turnaround, _ = load_inventory()
    areas, pop, xy = _area_meta()
    warnings: list[str] = []

    refs: dict[str, set[str]] = {}
    for c in sol.comm:
        if c.mode == "中继" and c.relay_sortie_id:
            refs.setdefault(c.sortie_id, set()).add(c.relay_sortie_id)

    relay_ids_all = {r.relay_sortie_id for r in sol.relays}
    unknown = sorted({x for v in refs.values() for x in v} - relay_ids_all)
    if unknown:
        raise ValueError(f"通信保障表引用了不存在的中继架次：{unknown}")

    transport: list[Task] = []
    for s in sol.sorties:
        ch = charge_time_s(s.soc_end, t_full[s.type_id])
        if abs(ch - s.charge_s) > 1e-3:
            warnings.append(f"{s.sortie_id} 记录的充电时间 {s.charge_s:.1f}s 与口径重算 {ch:.1f}s 不一致，按口径计")
        transport.append(Task(
            s.sortie_id, "transport", s.type_id, s.drone_id, s.battery_id, float(s.start_s), float(s.return_s),
            float(ch), float(s.soc_end), float(s.energy_kwh), tuple(st.area_id for st in s.stops),
            int(s.n_boxes), float(s.weight_kg), None, 0.0, tuple(sorted(refs.get(s.sortie_id, ())))))
    unknown_areas = sorted({a for t in transport for a in t.areas} - set(areas))
    if unknown_areas:
        raise ValueError(f"运输架次访问了未知服务区：{unknown_areas}")

    referenced = {x for t in transport for x in t.relay_refs}
    relays: list[Task] = []
    orphans: list[str] = []
    for r in sol.relays:
        ch = charge_time_s(r.soc_end, t_full["R"])
        if abs(ch - r.charge_s) > 1e-3:
            warnings.append(f"{r.relay_sortie_id} 记录的充电时间 {r.charge_s:.1f}s 与口径重算 {ch:.1f}s 不一致，按口径计")
        task = Task(r.relay_sortie_id, "relay", "R", r.relay_id, r.module_id, float(r.start_s), float(r.return_s),
                    float(ch), float(r.soc_end), float(r.energy_kwh), (), 0, 0.0, r.station_id,
                    float(r.service_end_s - r.link_ready_s), ())
        if r.relay_sortie_id not in referenced:
            orphans.append(r.relay_sortie_id)
            if orphan_policy == "drop":
                warnings.append(f"中继架次 {r.relay_sortie_id} 未被任何运输架次引用，按 drop 口径不计入任何组")
                continue
        relays.append(task)

    if orphan_policy == "keep_station" and orphans:
        # 孤儿架次挂到"引用同站其他中继架次"的运输架次上
        station_of = {t.task_id: t.station_id for t in relays}
        new_tr = []
        for t in transport:
            stations = {station_of[x] for x in t.relay_refs}
            extra = tuple(o for o in orphans if station_of.get(o) in stations)
            new_tr.append(Task(**{**t.__dict__, "relay_refs": tuple(sorted(set(t.relay_refs) | set(extra)))}))
        transport = new_tr

    transport.sort(key=lambda t: (t.start_s, t.task_id))
    relays.sort(key=lambda t: (t.start_s, t.task_id))
    return Q4Instance(source, transport, relays, areas, stock, ids, turnaround, pop, xy, orphans, warnings)


def load_instance(path: str | Path, orphan_policy: str = "drop") -> Q4Instance:
    path = Path(path)
    return build_instance(Solution.from_json(path), str(path), orphan_policy)
