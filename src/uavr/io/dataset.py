"""从 data/processed/ 加载场景（Scenario）。若处理结果不存在则先运行清洗。"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from ..config import get_paths, load_config
from ..domain.entities import (
    Battery,
    Box,
    CommEndpoint,
    CommSpec,
    Constants,
    Drone,
    DroneType,
    EnergyModule,
    LinkBudget,
    Node,
    Relay,
    RelayType,
    Scenario,
)
from ..geo.dem import load_dem


def _opt(v):
    return None if pd.isna(v) else float(v)


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(get_paths().processed / name, encoding="utf-8-sig")


@lru_cache(maxsize=1)
def load_scenario() -> Scenario:
    paths = get_paths()
    if not (paths.processed / "boxes.csv").exists():
        from .cleaning import run_cleaning

        run_cleaning(strict=True)
    cfg = load_config()

    nd = _read("nodes.csv")
    nodes = {r.node_id: Node(r.node_id, r.kind, r.name, r.lon, r.lat, r.elev_m, _opt(r.population), r.x_m, r.y_m,
                             r.dem_m, r.op_alt_m, r.dist_o01_m) for r in nd.itertuples()}
    depot_id = nd.loc[nd.kind == "depot", "node_id"].item()
    area_ids = nd.loc[nd.kind == "area", "node_id"].tolist()

    bx = _read("boxes.csv")
    boxes = {r.box_id: Box(r.box_id, r.area_id, r.kind, int(r.seq), float(r.weight_kg), float(r.volume_m3),
                           bool(r.is_first), _opt(r.first_deadline_s), float(r.expected_s), float(r.priority),
                           bool(r.is_medical), _opt(r.hard_deadline_s),
                           "" if pd.isna(r.hard_rule) else str(r.hard_rule)) for r in bx.itertuples()}

    tt = _read("drone_types.csv")
    dtypes = {r.type_id: DroneType(
        r.type_id, r.type_name, r.empty_mass_kg, r.max_payload_kg, r.max_volume_m3, r.v_cruise_ms,
        r.range_empty_m, r.range_full_m, r.energy_kwh, r.return_soc_min, r.prep_s, r.load_per_box_s,
        r.handover_base_s, r.handover_per_box_s, r.v_climb_ms, r.v_descent_ms, r.eta_climb, r.eta_descent,
        int(r.n_batteries), float(r.t_full_s), int(r.n_drones)) for r in tt.itertuples()}
    drones = [Drone(r.drone_id, r.type_id, r.init_node) for r in _read("drones.csv").itertuples()]
    batteries = [Battery(r.battery_id, r.type_id, float(r.t_full_s)) for r in _read("batteries.csv").itertuples()]

    r = _read("relay_types.csv").iloc[0]
    rtype = RelayType(r.type_id, r.type_name, r.empty_mass_kg, r.comm_module_mass_kg, r.takeoff_mass_kg,
                      r.v_cruise_ms, r.p_cruise_kw, r.energy_kwh, r.return_soc_min, r.prep_s, r.link_setup_s,
                      r.turnaround_s, r.v_climb_ms, r.v_descent_ms, r.eta_climb, r.eta_descent, r.p_hover_kw,
                      r.p_comm_kw, r.max_hover_agl_m, int(r.n_modules), float(r.t_full_s))
    relays = [Relay(x.relay_id, x.type_id, x.init_node) for x in _read("relays.csv").itertuples()]
    modules = [EnergyModule(x.module_id, x.type_id, float(x.t_full_s)) for x in _read("energy_modules.csv").itertuples()]

    cp = _read("comm_params.csv")
    val = {(x.category, x.param): float(x.value) for x in cp.itertuples()}
    eps = {x.endpoint: CommEndpoint(x.endpoint, x.tx_power_dbm, x.antenna_gain_dbi, x.rx_threshold_dbm)
           for x in _read("comm_endpoints.csv").itertuples()}
    links = {x.link: LinkBudget(x.link, x.name, x.L_max_db, x.d_max_los_km, x.d_max_obstructed_km)
             for x in _read("link_budgets.csv").itertuples()}
    comm = CommSpec(val[("propagation", "freq_mhz")], val[("propagation", "l_sys_db")],
                    val[("propagation", "l_obs_db")], val[("G01", "antenna_agl_m")], eps, links)

    ph = cfg["physics"]
    const = Constants(float(ph["g"]), float(ph["kwh_in_joule"]), float(ph["cruise_clearance_m"]),
                      float(ph["service_op_agl_m"]))
    return Scenario(nodes, depot_id, area_ids, boxes, dtypes, drones, batteries, rtype, relays, modules, comm,
                    const, load_dem())
