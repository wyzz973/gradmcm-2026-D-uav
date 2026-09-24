"""领域实体：全题统一的数据结构（字段名与 data/processed/*.csv 列名一致，单位写在字段名后缀）。"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..geo.dem import DEM


@dataclass(frozen=True)
class Node:
    node_id: str
    kind: str                  # "depot" | "area"
    name: str
    lon: float
    lat: float
    elev_m: float              # xlsx 地面海拔
    population: float | None
    x_m: float                 # UTM 49N
    y_m: float
    dem_m: float               # 所在像元 DEM（DSM）值
    op_alt_m: float            # 作业高度：O01 = 地面；服务区 = 地面 + 30
    dist_o01_m: float


@dataclass(frozen=True)
class Box:
    box_id: str
    area_id: str
    kind: str                  # MED / WAT / FOD / HYG
    seq: int
    weight_kg: float
    volume_m3: float
    is_first: bool
    first_deadline_s: float | None
    expected_s: float
    priority: float
    is_medical: bool
    hard_deadline_s: float | None
    hard_rule: str             # "first" | "medical" | "first+medical" | ""


@dataclass(frozen=True)
class DroneType:
    type_id: str
    type_name: str
    empty_mass_kg: float       # 含电池空载总质量 m0
    max_payload_kg: float      # Q
    max_volume_m3: float       # V
    v_cruise_ms: float
    range_empty_m: float       # L0
    range_full_m: float        # LF
    energy_kwh: float          # 电池可用能量 E_use
    return_soc_min: float      # ρ（小数）
    prep_s: float
    load_per_box_s: float
    handover_base_s: float
    handover_per_box_s: float
    v_climb_ms: float
    v_descent_ms: float
    eta_climb: float
    eta_descent: float
    n_batteries: int
    t_full_s: float
    n_drones: int

    @property
    def energy_avail_kwh(self) -> float:
        return (1.0 - self.return_soc_min) * self.energy_kwh


@dataclass(frozen=True)
class Drone:
    drone_id: str
    type_id: str
    init_node: str


@dataclass(frozen=True)
class Battery:
    battery_id: str
    type_id: str
    t_full_s: float


@dataclass(frozen=True)
class RelayType:
    type_id: str
    type_name: str
    empty_mass_kg: float
    comm_module_mass_kg: float
    takeoff_mass_kg: float
    v_cruise_ms: float
    p_cruise_kw: float
    energy_kwh: float
    return_soc_min: float
    prep_s: float
    link_setup_s: float
    turnaround_s: float
    v_climb_ms: float
    v_descent_ms: float
    eta_climb: float
    eta_descent: float
    p_hover_kw: float
    p_comm_kw: float
    max_hover_agl_m: float
    n_modules: int
    t_full_s: float

    @property
    def energy_avail_kwh(self) -> float:
        return (1.0 - self.return_soc_min) * self.energy_kwh

    @property
    def p_service_kw(self) -> float:
        return self.p_hover_kw + self.p_comm_kw


@dataclass(frozen=True)
class Relay:
    relay_id: str
    type_id: str
    init_node: str


@dataclass(frozen=True)
class EnergyModule:
    module_id: str
    type_id: str
    t_full_s: float


@dataclass(frozen=True)
class CommEndpoint:
    endpoint: str              # UAV / RELAY_ACCESS / RELAY_BACKHAUL / G01
    tx_power_dbm: float
    antenna_gain_dbi: float
    rx_threshold_dbm: float


@dataclass(frozen=True)
class LinkBudget:
    link: str                  # 如 "UAV-G01"
    name: str
    l_max_db: float            # 双向门限
    d_max_los_km: float
    d_max_obstructed_km: float


@dataclass(frozen=True)
class CommSpec:
    freq_mhz: float
    l_sys_db: float
    l_obs_db: float
    gateway_agl_m: float
    endpoints: dict[str, CommEndpoint]
    links: dict[str, LinkBudget]


@dataclass(frozen=True)
class Constants:
    g: float
    kwh_in_joule: float
    cruise_clearance_m: float
    service_op_agl_m: float


@dataclass
class Scenario:
    """一个完整的测试场景：所有问题共用。"""
    nodes: dict[str, Node]
    depot_id: str
    area_ids: list[str]
    boxes: dict[str, Box]
    drone_types: dict[str, DroneType]
    drones: list[Drone]
    batteries: list[Battery]
    relay_type: RelayType
    relays: list[Relay]
    modules: list[EnergyModule]
    comm: CommSpec
    const: Constants
    dem: DEM
    boxes_by_area: dict[str, list[Box]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.boxes_by_area:
            by: dict[str, list[Box]] = {a: [] for a in self.area_ids}
            for b in self.boxes.values():
                by[b.area_id].append(b)
            self.boxes_by_area = by

    @property
    def depot(self) -> Node:
        return self.nodes[self.depot_id]

    @property
    def gateway_alt_m(self) -> float:
        return self.depot.elev_m + self.comm.gateway_agl_m
