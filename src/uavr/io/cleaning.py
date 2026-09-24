"""数据预处理与清洗：原始数据 → 规范化表 + 校验记录 + 数据质量报告。

输出（data/processed/）：
  nodes.csv, boxes.csv, demand_summary.csv,
  drone_types.csv, drones.csv, batteries.csv,
  relay_types.csv, relays.csv, energy_modules.csv,
  comm_params.csv, comm_endpoints.csv, link_budgets.csv,
  dem_meta.json, geo/*.geojson,
  data_checks.csv, data_quality_report.md

校验结论：PASS（通过）、INFO（信息，需知晓）、WARN（异常但不影响计算，已处理或已说明）、FAIL（必须修正）。
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape

from ..config import Paths, get_paths, load_config
from ..geo.dem import DEM, dem_from_raw
from ..geo.projection import geodesic_distance, to_xy
from . import raw
from . import schema as S

KIND_CN = {v: k for k, v in S.KIND_CODE.items()}


# ---------------------------------------------------------------------------
# 校验记录
# ---------------------------------------------------------------------------
@dataclass
class Check:
    cid: str
    group: str
    item: str
    status: str
    detail: str = ""


@dataclass
class CheckLog:
    items: list[Check] = field(default_factory=list)

    def add(self, cid: str, group: str, item: str, ok: bool, detail: str = "", *,
            fail_status: str = "FAIL") -> bool:
        self.items.append(Check(cid, group, item, "PASS" if ok else fail_status, detail))
        return ok

    def info(self, cid: str, group: str, item: str, detail: str) -> None:
        self.items.append(Check(cid, group, item, "INFO", detail))

    def warn(self, cid: str, group: str, item: str, detail: str) -> None:
        self.items.append(Check(cid, group, item, "WARN", detail))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([c.__dict__ for c in self.items])

    @property
    def n_fail(self) -> int:
        return sum(c.status == "FAIL" for c in self.items)


def _num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="raise")
    return df


# ---------------------------------------------------------------------------
# 节点
# ---------------------------------------------------------------------------
def clean_nodes(depot: pd.DataFrame, areas: pd.DataFrame, dem: DEM, boundary_geom,
                html: dict, log: CheckLog, service_agl: float) -> pd.DataFrame:
    g = "节点"
    depot = depot.assign(kind="depot", population=np.nan)
    areas = areas.assign(kind="area")
    nodes = pd.concat([depot, areas], ignore_index=True)
    nodes = _num(nodes, ["lon", "lat", "elev_m", "population"])

    ids = nodes["node_id"].tolist()
    exp_areas = [f"S{i:03d}" for i in range(1, 16)]
    log.add("N01", g, "1 个调度中心 + 15 个服务区，编号唯一且连续",
            ids == ["O01"] + exp_areas, f"实际：{ids[0]} + {ids[1]}…{ids[-1]}（共 {len(ids)}）")
    req = nodes[["lon", "lat", "elev_m"]].isna().sum().sum() + nodes.loc[nodes.kind == "area", "population"].isna().sum()
    log.add("N02", g, "必填字段无缺失（经纬度、海拔、服务区人口）", req == 0, f"缺失 {req} 处")

    inside_dem = dem.contains(nodes.lon.values, nodes.lat.values)
    log.add("N03", g, "全部节点位于 DEM 覆盖范围内", bool(inside_dem.all()))

    in_bd = [boundary_geom.contains(Point(lo, la)) for lo, la in zip(nodes.lon, nodes.lat, strict=True)]
    nodes["inside_boundary"] = in_bd
    out = nodes.loc[~nodes.inside_boundary, "node_id"].tolist()
    log.add("N04", g, "全部节点位于镇龙乡边界内", not out, f"边界外：{out}" if out else "", fail_status="WARN")

    x, y = to_xy(nodes.lon.values, nodes.lat.values)
    nodes["x_m"], nodes["y_m"] = x, y
    nodes["dem_m"] = dem.value_at(nodes.lon.values, nodes.lat.values)
    nodes["elev_minus_dem_m"] = nodes.elev_m - nodes.dem_m
    worst = nodes.loc[nodes.elev_minus_dem_m.abs().idxmax()]
    msg = (f"xlsx 海拔 − DEM 像元值：范围 {nodes.elev_minus_dem_m.min():+.1f} ~ "
           f"{nodes.elev_minus_dem_m.max():+.1f} m，最大偏差 {worst.node_id} {worst.elev_minus_dem_m:+.1f} m。"
           "DEM 为含植被/建筑的 DSM，差异属正常；作业高度按 xlsx 海拔计算（口径 §2.3）")
    if nodes.elev_minus_dem_m.abs().max() > 15:
        log.warn("N05", g, "节点海拔与 DEM 一致性", msg)
    else:
        log.info("N05", g, "节点海拔与 DEM 一致性", msg)

    nodes["op_alt_m"] = np.where(nodes.kind == "depot", nodes.elev_m, nodes.elev_m + service_agl)
    o = nodes.iloc[0]
    nodes["dist_o01_m"] = [geodesic_distance(o.lon, o.lat, lo, la) for lo, la in zip(nodes.lon, nodes.lat, strict=True)]
    nodes["bearing_o01_deg"] = (np.degrees(np.arctan2(nodes.x_m - o.x_m, nodes.y_m - o.y_m)) + 360) % 360

    # 与交互地图内嵌数据交叉核对
    hd = html["dispatchCenter"]["features"] + html["services"]["features"]
    hmap = {}
    for f in hd:
        p = f["properties"]
        nid = p.get("调度中心编号") or p.get("服务区编号")
        hmap[nid] = (f["geometry"]["coordinates"], p.get("海拔（米）"), p.get("本次需保障人口（人）"),
                     p.get("调度中心名称") or p.get("服务区名称"))
    diffs = []
    for r in nodes.itertuples():
        if r.node_id not in hmap:
            diffs.append(f"{r.node_id} 不在地图中")
            continue
        (lo, la), el, pop, name = hmap[r.node_id]
        if abs(lo - r.lon) > 1e-9 or abs(la - r.lat) > 1e-9:
            diffs.append(f"{r.node_id} 坐标不同")
        if abs(el - r.elev_m) > 1e-9:
            diffs.append(f"{r.node_id} 海拔不同")
        if r.kind == "area" and pop != r.population:
            diffs.append(f"{r.node_id} 人口不同")
        if name != r.name:
            diffs.append(f"{r.node_id} 名称不同")
    log.add("N06", g, "xlsx 节点与交互地图内嵌节点一致（坐标、海拔、人口、名称）", not diffs, "；".join(diffs))

    cols = ["node_id", "kind", "name", "lon", "lat", "elev_m", "population", "x_m", "y_m", "dem_m",
            "elev_minus_dem_m", "op_alt_m", "dist_o01_m", "bearing_o01_deg", "inside_boundary"]
    return nodes[cols]


# ---------------------------------------------------------------------------
# 需求与货箱
# ---------------------------------------------------------------------------
def clean_boxes(summary: pd.DataFrame, boxes: pd.DataFrame, area_ids: list[str],
                log: CheckLog) -> tuple[pd.DataFrame, pd.DataFrame]:
    g = "需求与货箱"
    summary = _num(summary, ["n_total", "n_first", "weight_kg", "volume_m3", "priority",
                             "first_deadline_s", "expected_s"])
    boxes = _num(boxes, ["weight_kg", "volume_m3", "first_deadline_s", "expected_s", "priority"])

    unk_kind = sorted(set(boxes.kind_cn) - set(S.KIND_CODE)) + sorted(set(summary.kind_cn) - set(S.KIND_CODE))
    log.add("B01", g, "物资类型均为已知四类（医疗/饮用水/食品/卫生用品）", not unk_kind, f"未知：{unk_kind}")
    boxes["kind"] = boxes.kind_cn.map(S.KIND_CODE)
    summary["kind"] = summary.kind_cn.map(S.KIND_CODE)

    pat = re.compile(r"^(S\d{3})-(MED|WAT|FOD|HYG)-(\d{2})$")
    m = boxes.box_id.str.extract(pat)
    bad_id = boxes.loc[m[0].isna(), "box_id"].tolist()
    log.add("B02", g, "货箱编号唯一且符合 Sxxx-类别-序号 格式",
            boxes.box_id.is_unique and not bad_id and len(boxes) == 80,
            f"共 {len(boxes)} 箱；格式不符：{bad_id}" if bad_id else f"共 {len(boxes)} 箱")
    boxes["seq"] = m[2].astype(int)
    mism = boxes.loc[(m[0] != boxes.area_id) | (m[1] != boxes.kind), "box_id"].tolist()
    log.add("B03", g, "编号中的服务区与类别和对应列一致", not mism, f"不一致：{mism}")
    log.add("B04", g, "服务区编号均在 S001–S015 内",
            set(boxes.area_id) <= set(area_ids) and set(summary.area_id) <= set(area_ids))

    # 同类货箱的质量、体积一致
    per_kind = boxes.groupby("kind")[["weight_kg", "volume_m3"]].nunique()
    same = bool((per_kind == 1).all().all())
    spec = boxes.groupby("kind")[["weight_kg", "volume_m3"]].first()
    log.add("B05", g, "同类货箱质量、体积完全一致", same,
            "；".join(f"{KIND_CN[k]} {r.weight_kg:g} kg / {r.volume_m3:g} m³"
                     for k, r in spec.reindex(S.KIND_ORDER).iterrows()))

    # 首批标记与首批截止时间
    flag_ok = set(boxes.is_first_cn) <= {"是", "否"}
    boxes["is_first"] = boxes.is_first_cn.eq("是")
    has_ddl = boxes.first_deadline_s.notna()
    log.add("B06", g, "“是否首批保障”取值为是/否，且首批截止时间当且仅当首批箱时存在",
            flag_ok and bool((has_ddl == boxes.is_first).all()))
    log.add("B07", g, "期望送达时间齐全且为正", bool((boxes.expected_s > 0).all()))

    # 序号连续
    gap = []
    for (a, k), grp in boxes.groupby(["area_id", "kind"]):
        if sorted(grp.seq) != list(range(1, len(grp) + 1)):
            gap.append(f"{a}-{k}")
    log.add("B08", g, "同一服务区同类货箱序号从 01 起连续", not gap, f"不连续：{gap}")

    # 汇总表与逐箱清单一致
    agg = boxes.groupby(["area_id", "kind"]).agg(
        n_total=("box_id", "size"), n_first=("is_first", "sum"),
        weight_kg=("weight_kg", "first"), volume_m3=("volume_m3", "first"),
        priority_nuniq=("priority", "nunique"), priority=("priority", "first"),
        expected_nuniq=("expected_s", "nunique"), expected_s=("expected_s", "first"),
        first_deadline_s=("first_deadline_s", "max"),
    ).reset_index()
    mg = summary.merge(agg, on=["area_id", "kind"], how="outer", suffixes=("_sum", "_box"), indicator=True)
    problems = []
    if (mg["_merge"] != "both").any():
        problems.append("汇总表与清单的（服务区，类别）组合不一致")
    for col in ["n_total", "n_first", "weight_kg", "volume_m3", "priority", "expected_s"]:
        a, b = mg[f"{col}_sum"], mg[f"{col}_box"]
        bad = mg.loc[~np.isclose(a.astype(float), b.astype(float)), ["area_id", "kind"]]
        if len(bad):
            problems.append(f"{col} 不一致：{bad.values.tolist()}")
    fd = mg.loc[mg.n_first_sum > 0]
    bad = fd.loc[~np.isclose(fd.first_deadline_s_sum, fd.first_deadline_s_box), ["area_id", "kind"]]
    if len(bad):
        problems.append(f"首批截止不一致：{bad.values.tolist()}")
    if (agg.priority_nuniq > 1).any() or (agg.expected_nuniq > 1).any():
        problems.append("同一（服务区，类别）内优先系数或期望时间不唯一")
    log.add("B09", g, "需求汇总表与逐箱清单逐项一致（箱数、首批数、单箱规格、优先系数、时限）",
            not problems, "；".join(problems) if problems else f"{len(summary)} 个（服务区，类别）组合全部一致")

    fb = boxes[boxes.is_first].groupby("area_id").kind.apply(sorted)
    bad_first = [a for a in area_ids if fb.get(a, []) != ["MED", "WAT"]]
    log.add("B10", g, "每个服务区恰有 1 箱首批医疗 + 1 箱首批饮用水", not bad_first, f"不符合：{bad_first}")

    # 派生：硬时限
    boxes["is_medical"] = boxes.kind.eq("MED")

    def _hard(r):
        c = []
        if r.is_first:
            c.append(("first", r.first_deadline_s))
        if r.is_medical:
            c.append(("medical", r.expected_s))
        if not c:
            return pd.Series({"hard_deadline_s": np.nan, "hard_rule": ""})
        v = min(t for _, t in c)
        rule = "+".join(n for n, t in c if t == v)
        return pd.Series({"hard_deadline_s": v, "hard_rule": rule})

    boxes = pd.concat([boxes, boxes.apply(_hard, axis=1)], axis=1)
    tight = boxes[(boxes.is_first & boxes.is_medical) & (boxes.first_deadline_s < boxes.expected_s)]
    log.info("B11", g, "医疗箱同时为首批箱且首批截止早于期望时间",
             "、".join(f"{r.box_id}（首批 {r.first_deadline_s:.0f} s < 期望 {r.expected_s:.0f} s）"
                      for r in tight.itertuples()) + "；硬时限取两者较小值（口径 §3.8）")
    nh = boxes.hard_deadline_s.notna()
    by_t = boxes[nh].groupby("hard_deadline_s").box_id.size().to_dict()
    log.info("B12", g, "硬时限货箱统计",
             f"共 {int(nh.sum())} 箱：" + "，".join(f"{int(t)} s 内 {n} 箱" for t, n in sorted(by_t.items())))
    log.info("B13", g, "需求总量",
             f"{len(boxes)} 箱，{boxes.weight_kg.sum():g} kg，{boxes.volume_m3.sum():.3f} m³")

    boxes = boxes.sort_values(["area_id", "kind", "seq"],
                              key=lambda s: s.map({k: i for i, k in enumerate(S.KIND_ORDER)}) if s.name == "kind" else s)
    bcols = ["box_id", "area_id", "kind", "kind_cn", "seq", "weight_kg", "volume_m3", "is_first",
             "first_deadline_s", "expected_s", "priority", "is_medical", "hard_deadline_s", "hard_rule"]
    scols = ["area_id", "kind", "kind_cn", "n_total", "n_first", "weight_kg", "volume_m3", "priority",
             "first_deadline_s", "expected_s"]
    return boxes[bcols].reset_index(drop=True), summary[scols]


# ---------------------------------------------------------------------------
# 运输无人机
# ---------------------------------------------------------------------------
def clean_transport(types: pd.DataFrame, drones: pd.DataFrame, bat: pd.DataFrame, node_ids: list[str],
                    log: CheckLog) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g = "运输无人机"
    num = [c for c in types.columns if c not in ("type_id", "type_name")]
    types = _num(types, num)
    bat = _num(bat, ["n_batteries", "t_full_s"])
    log.add("T01", g, "三种机型 A/B/C，编号唯一", types.type_id.tolist() == ["A", "B", "C"])

    pos = ["empty_mass_kg", "max_payload_kg", "max_volume_m3", "v_cruise_ms", "range_empty_m", "range_full_m",
           "energy_kwh", "prep_s", "load_per_box_s", "handover_base_s", "handover_per_box_s",
           "v_climb_ms", "v_descent_ms", "eta_climb"]
    ok = bool((types[pos] > 0).all().all()) and bool((types.range_empty_m > types.range_full_m).all()) \
        and bool(types.return_soc_min_pct.between(0, 100, inclusive="neither").all()) \
        and bool((types.eta_climb <= 1).all())
    log.add("T02", g, "参数取值合理（均为正，空载航程 > 满载航程，0 < 返航下限 < 100%，0 < η↑ ≤ 1）", ok)
    log.info("T03", g, "下降能耗效率", "三型均为 0：下降不单独计算附加能耗（题目附录 2）")

    log.add("T04", g, "8 架实体无人机编号唯一，机型有效，初始位置为 O01",
            len(drones) == 8 and drones.drone_id.is_unique and set(drones.type_id) <= set(types.type_id)
            and set(drones.init_node) <= set(node_ids) and set(drones.init_node) == {"O01"},
            "、".join(f"{t}×{n}" for t, n in drones.type_id.value_counts().sort_index().items()))
    nd = drones.type_id.value_counts()
    types = types.merge(bat, on="type_id", how="left")
    types["n_drones"] = types.type_id.map(nd).fillna(0).astype(int)
    log.add("T05", g, "每型电池数不少于该型无人机数", bool((types.n_batteries >= types.n_drones).all()),
            "、".join(f"{r.type_id}：{r.n_drones} 机 / {int(r.n_batteries)} 组电池" for r in types.itertuples()))

    types["return_soc_min"] = types.return_soc_min_pct / 100.0
    types["energy_avail_kwh"] = (1 - types.return_soc_min) * types.energy_kwh
    types["mtow_kg"] = types.empty_mass_kg + types.max_payload_kg
    types["kwh_per_km_empty"] = types.energy_kwh / types.range_empty_m * 1000
    types["kwh_per_km_full"] = types.energy_kwh / types.range_full_m * 1000
    log.info("T06", g, "最大起飞质量（空载 + 最大载货）",
             "、".join(f"{r.type_id} {r.mtow_kg:g} kg" for r in types.itertuples()))

    rows = []
    prefix = {"A": "BA", "B": "BB", "C": "BC"}
    for r in types.itertuples():
        for k in range(1, int(r.n_batteries) + 1):
            rows.append({"battery_id": f"{prefix[r.type_id]}{k:02d}", "type_id": r.type_id, "t_full_s": r.t_full_s})
    batteries = pd.DataFrame(rows)
    return types, drones[["drone_id", "type_id", "init_node"]], batteries


# ---------------------------------------------------------------------------
# 中继无人机
# ---------------------------------------------------------------------------
def clean_relay(types: pd.DataFrame, relays: pd.DataFrame, mods: pd.DataFrame, log: CheckLog):
    g = "中继无人机"
    num = [c for c in types.columns if c not in ("type_id", "type_name")]
    types = _num(types, num)
    mods = _num(mods, ["n_modules", "t_full_s"])
    r = types.iloc[0]
    log.add("R01", g, "中继机型唯一（R）", types.type_id.tolist() == ["R"])
    log.add("R02", g, "计划起飞总质量 = 含能源组件空载质量 + 通信模块质量",
            math.isclose(r.takeoff_mass_kg, r.empty_mass_kg + r.comm_module_mass_kg),
            f"{r.empty_mass_kg:g} + {r.comm_module_mass_kg:g} = {r.takeoff_mass_kg:g} kg")
    pos = ["takeoff_mass_kg", "v_cruise_ms", "p_cruise_kw", "energy_kwh", "prep_s", "link_setup_s", "turnaround_s",
           "v_climb_ms", "v_descent_ms", "eta_climb", "p_hover_kw", "p_comm_kw", "max_hover_agl_m"]
    log.add("R03", g, "参数取值合理（均为正）", bool((types[pos] > 0).all().all()))
    log.add("R04", g, "2 架中继机，初始位置 O01", len(relays) == 2 and set(relays.init_node) == {"O01"},
            "、".join(relays.relay_id))
    types = types.merge(mods, on="type_id", how="left")
    types["return_soc_min"] = types.return_soc_min_pct / 100.0
    types["energy_avail_kwh"] = (1 - types.return_soc_min) * types.energy_kwh
    types["p_service_kw"] = types.p_hover_kw + types.p_comm_kw
    log.info("R05", g, "能源组件与可用能量",
             f"{int(types.n_modules.iloc[0])} 组，单组可用 {r.energy_kwh:g} kWh，扣除 20% 返航下限后 "
             f"{types.energy_avail_kwh.iloc[0]:.2f} kWh；服务功率 {types.p_service_kw.iloc[0]:.2f} kW")
    modules = pd.DataFrame([{"module_id": f"RE{k:02d}", "type_id": "R", "t_full_s": types.t_full_s.iloc[0]}
                            for k in range(1, int(types.n_modules.iloc[0]) + 1)])
    return types, relays[["relay_id", "type_id", "init_node"]], modules


# ---------------------------------------------------------------------------
# 通信
# ---------------------------------------------------------------------------
def clean_comm(comm: pd.DataFrame, log: CheckLog) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    g = "通信参数"
    comm["value"] = pd.to_numeric(comm["value"], errors="raise")
    unmapped = comm[comm.category.isna() | comm.param.isna()]
    log.add("C01", g, "全部参数行可识别", unmapped.empty, unmapped[["category_cn", "param_cn"]].values.tolist())
    need = {("propagation", "freq_mhz"), ("propagation", "l_sys_db"), ("propagation", "l_obs_db"),
            ("receiver", "rx_sens_dbm"), ("receiver", "fade_margin_db"), ("G01", "antenna_agl_m")}
    for ep in ("UAV", "RELAY_ACCESS", "RELAY_BACKHAUL", "G01"):
        need |= {(ep, "tx_power_dbm"), (ep, "antenna_gain_dbi")}
    have = set(zip(comm.category, comm.param, strict=True))
    log.add("C02", g, "链路计算所需参数齐全", need <= have, f"缺少：{sorted(need - have)}")

    val = {(r.category, r.param): float(r.value) for r in comm.itertuples()}
    th = val[("receiver", "rx_sens_dbm")] + val[("receiver", "fade_margin_db")]
    eps = []
    for ep in ("UAV", "RELAY_ACCESS", "RELAY_BACKHAUL", "G01"):
        eps.append({"endpoint": ep, "tx_power_dbm": val[(ep, "tx_power_dbm")],
                    "antenna_gain_dbi": val[(ep, "antenna_gain_dbi")],
                    "rx_sens_dbm": val[("receiver", "rx_sens_dbm")],
                    "fade_margin_db": val[("receiver", "fade_margin_db")], "rx_threshold_dbm": th})
    endpoints = pd.DataFrame(eps).set_index("endpoint")

    f = val[("propagation", "freq_mhz")]
    lsys, lobs = val[("propagation", "l_sys_db")], val[("propagation", "l_obs_db")]
    fs0 = 32.45 + 20 * math.log10(f)
    links = []
    for a, b, name in [("UAV", "G01", "运输机—G01"), ("UAV", "RELAY_ACCESS", "运输机—中继接入"),
                       ("RELAY_BACKHAUL", "G01", "中继回传—G01")]:
        ea, eb = endpoints.loc[a], endpoints.loc[b]
        l_ab = ea.tx_power_dbm + ea.antenna_gain_dbi + eb.antenna_gain_dbi - lsys - eb.rx_threshold_dbm
        l_ba = eb.tx_power_dbm + eb.antenna_gain_dbi + ea.antenna_gain_dbi - lsys - ea.rx_threshold_dbm
        lm = min(l_ab, l_ba)
        links.append({"link": f"{a}-{b}", "name": name, "L_ab_db": l_ab, "L_ba_db": l_ba, "L_max_db": lm,
                      "d_max_los_km": 10 ** ((lm - fs0) / 20), "d_max_obstructed_km": 10 ** ((lm - lobs - fs0) / 20)})
    links = pd.DataFrame(links)
    log.info("C03", g, "双向链路门限与最大距离",
             "；".join(f"{r.name} {r.L_max_db:.1f} dB（视距 {r.d_max_los_km:.2f} km / 遮挡 {r.d_max_obstructed_km:.2f} km）"
                      for r in links.itertuples()))
    log.info("C04", g, "G01 天线离地高度", f"{val[('G01', 'antenna_agl_m')]:g} m")
    return comm[["category", "param", "category_cn", "param_cn", "symbol", "value"]], endpoints.reset_index(), links


# ---------------------------------------------------------------------------
# DEM
# ---------------------------------------------------------------------------
def check_dem(mat: dict, tif: dict, dem: DEM, boundary_geom, log: CheckLog) -> dict:
    g = "DEM"
    same_shape = mat["dem"].shape == tif["dem"].shape
    maxdiff = float(np.nanmax(np.abs(mat["dem"] - tif["dem"]))) if same_shape else float("nan")
    # GeoTIFF 若为 PixelIsPoint，锚点是左上像元"中心"；换算成像元角点后再与 MAT 仿射参数比较
    half = 0.5 * tif["pixel_scale"][0] if tif["raster_type"] == "PixelIsPoint" else 0.0
    tif_x0 = tif["tiepoint"][3] - half
    tif_y0 = tif["tiepoint"][4] + half
    geo_ok = (math.isclose(tif_x0, dem.x0, abs_tol=1e-9) and math.isclose(tif_y0, dem.y0, abs_tol=1e-9)
              and math.isclose(tif["pixel_scale"][0], dem.px, rel_tol=1e-9)
              and math.isclose(tif["pixel_scale"][1], dem.px, rel_tol=1e-9) and tif["epsg"] == mat["epsg"])
    log.add("D01", g, "MAT 与 GeoTIFF 的栅格值和地理参照完全一致", same_shape and maxdiff == 0 and geo_ok,
            f"形状 {mat['dem'].shape}，栅格最大差值 {maxdiff:g}；GeoTIFF 栅格类型 {tif['raster_type']}，"
            f"换算为像元角点后与 MAT 仿射参数一致={geo_ok}")
    if tif["raster_type"] == "PixelIsPoint":
        log.info("D01a", g, "GeoTIFF 锚点口径",
                 "GeoTIFF 为 PixelIsPoint（锚点 = 左上像元中心 "
                 f"{tif['tiepoint'][3]:.7f}°E, {tif['tiepoint'][4]:.7f}°N），MAT 仿射参数以像元角点为锚点；"
                 "若把 tif 锚点误当角点，整幅 DEM 会错位半个像元（约 15 m）。本项目统一采用 MAT 仿射参数")
    lo_c, la_c = dem.cell_center(0, np.arange(dem.shape[1]))[0], dem.cell_center(np.arange(dem.shape[0]), 0)[1]
    e1 = float(np.max(np.abs(lo_c - mat["lon"])))
    e2 = float(np.max(np.abs(la_c - mat["lat"])))
    log.add("D02", g, "MAT 中经纬度向量等于按仿射参数计算的像元中心", max(e1, e2) < 1e-9,
            f"最大偏差 {max(e1, e2):.2e}°")
    nod = int(np.sum(dem.z == dem.nodata)) + int(np.isnan(dem.z).sum())
    log.add("D03", g, "无 NoData 像元", nod == 0,
            f"NoData={dem.nodata:g}，数量 {nod}；高程范围 {dem.z.min():.1f}–{dem.z.max():.1f} m")
    lo0, lo1, la0, la1 = dem.extent_edges
    bx = boundary_geom.bounds
    margin_km = min((bx[0] - lo0), (lo1 - bx[2])) * 111.32 * math.cos(math.radians(23)), min(bx[1] - la0, la1 - bx[3]) * 110.57
    log.add("D04", g, "DEM 完整覆盖镇龙乡边界", lo0 < bx[0] and bx[2] < lo1 and la0 < bx[1] and bx[3] < la1,
            f"边界外留有余量：东西至少 {margin_km[0]:.1f} km，南北至少 {margin_km[1]:.1f} km")
    # 乡内高程统计
    nr, nc = dem.shape
    step = 1
    rr, cc = np.mgrid[0:nr:step, 0:nc:step]
    lon, lat = dem.cell_center(rr.ravel(), cc.ravel())
    from shapely import contains_xy
    inside = contains_xy(boundary_geom, lon, lat)
    zin = dem.z[rr.ravel()[inside], cc.ravel()[inside]]
    log.info("D05", g, "镇龙乡边界内地形统计",
             f"像元 {inside.sum()} 个，高程 {zin.min():.1f}–{zin.max():.1f} m，均值 {zin.mean():.1f} m，"
             f"中位数 {np.median(zin):.1f} m")
    return {"shape": list(dem.shape), "x0": dem.x0, "y0": dem.y0, "pixel_deg": dem.px, "nodata": dem.nodata,
            "extent_edges": list(dem.extent_edges), "extent_centers": list(dem.extent_centers),
            "z_min": float(dem.z.min()), "z_max": float(dem.z.max()), "epsg": mat["epsg"],
            "inside_boundary": {"cells": int(inside.sum()), "z_min": float(zin.min()), "z_max": float(zin.max()),
                                "z_mean": float(zin.mean())}}


# ---------------------------------------------------------------------------
# 地理图层（用于出图）
# ---------------------------------------------------------------------------
def _dedup(coords: list[list[float]]) -> tuple[list[list[float]], int]:
    out, n = [], 0
    for c in coords:
        if out and c[0] == out[-1][0] and c[1] == out[-1][1]:
            n += 1
            continue
        out.append(c)
    return out, n


def _none_if_unknown(v):
    return None if (v is None or (isinstance(v, float) and math.isnan(v)) or v == "未记录") else v


def build_geo_layers(paths: Paths, html: dict, log: CheckLog) -> dict[str, dict]:
    g = "地理图层"
    layers: dict[str, dict] = {}

    # 道路
    df = raw.read_geo_csv(paths.roads_csv, S.ROAD_COLS)
    feats, ndup, short, seqbad = [], 0, 0, 0
    for fid, grp in df.groupby("feature_id", sort=True):
        grp = grp.sort_values("seq")
        seqbad += int(grp.seq.tolist() != list(range(1, len(grp) + 1)))
        coords, n = _dedup(grp[["lon", "lat"]].values.tolist())
        ndup += n
        if len(coords) < 2:
            short += 1
            continue
        r = grp.iloc[0]
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                      "properties": {"id": fid, "name": _none_if_unknown(r["name"]), "class": r.road_class,
                                     "osm_id": int(r.osm_id)}})
    layers["roads"] = {"type": "FeatureCollection", "features": feats}
    log.add("G01", g, "道路：点序号连续、每条线至少 2 个点", seqbad == 0 and short == 0,
            f"{len(feats)} 条；去除相邻重复点 {ndup} 个；点数不足 {short} 条；序号不连续 {seqbad} 条",
            fail_status="WARN")

    # 村镇点位
    df = raw.read_geo_csv(paths.settlements_csv, S.SETTLEMENT_COLS)
    html_pts = {f["properties"]["点位编号"]: f["properties"] for f in html["settlements"]["features"]}
    feats = []
    for r in df.itertuples():
        hp = html_pts.get(r.feature_id, {})
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r.lon, r.lat]},
                      "properties": {"id": r.feature_id, "name": r.name, "category": r.category,
                                     "location": r.location, "osm_id": int(r.osm_id),
                                     "display_group": hp.get("显示分组"), "highlight": hp.get("重点显示")}})
    layers["settlements"] = {"type": "FeatureCollection", "features": feats}
    log.add("G02", g, "村镇点位编号唯一", df.feature_id.is_unique,
            f"{len(df)} 个（乡内 {int((df.location == '乡内').sum())}，乡外 {int((df.location == '乡外').sum())}）")

    # 水体（面）
    df = raw.read_geo_csv(paths.water_csv, S.WATER_COLS)
    feats, closed_fix, bad_ring = [], 0, 0
    for fid, grp in df.groupby("feature_id", sort=True):
        polys = []
        for _pid, pg in grp.groupby("polygon", sort=True):
            rings = []
            for _rid, rg in pg.groupby("ring", sort=True):
                coords, _ = _dedup(rg.sort_values("seq")[["lon", "lat"]].values.tolist())
                if coords[0] != coords[-1]:
                    coords.append(coords[0])
                    closed_fix += 1
                if len(coords) < 4:
                    bad_ring += 1
                    continue
                rings.append(coords)
            if rings:
                polys.append(rings)
        r = grp.iloc[0]
        geom = {"type": "Polygon", "coordinates": polys[0]} if len(polys) == 1 else \
            {"type": "MultiPolygon", "coordinates": polys}
        feats.append({"type": "Feature", "geometry": geom,
                      "properties": {"id": fid, "name": _none_if_unknown(r["name"]), "class": r.water_class,
                                     "osm_id": int(r.osm_id)}})
    layers["water_surfaces"] = {"type": "FeatureCollection", "features": feats}
    log.add("G03", g, "水体面：多边形环闭合、每环至少 4 个点", bad_ring == 0,
            f"{len(feats)} 个要素；补闭合 {closed_fix} 个环；无效环 {bad_ring} 个", fail_status="WARN")

    # 水系（线）
    df = raw.read_geo_csv(paths.waterways_csv, S.WATERWAY_COLS)
    feats = []
    for fid, grp in df.groupby("feature_id", sort=True):
        grp = grp.sort_values("seq")
        coords, _ = _dedup(grp[["lon", "lat"]].values.tolist())
        r = grp.iloc[0]
        feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
                      "properties": {"id": fid, "name": _none_if_unknown(r["name"]), "class": r.waterway_class,
                                     "osm_id": int(r.osm_id), "length_km": float(r.length_km)}})
    layers["waterways"] = {"type": "FeatureCollection", "features": feats}
    log.info("G04", g, "水系（线）", f"{len(feats)} 条，其中有名称 {sum(f['properties']['name'] is not None for f in feats)} 条")

    # 乡界（仅交互地图中有）
    bfc = html["boundary"]
    layers["boundary"] = bfc
    geom = shape(bfc["features"][0]["geometry"])
    x, y = to_xy(*np.asarray(geom.exterior.coords).T)
    from shapely.geometry import Polygon
    area_km2 = Polygon(np.c_[x, y]).area / 1e6
    stated = bfc["features"][0]["properties"].get("面积（平方千米）")
    log.add("G05", g, "乡界多边形有效，投影面积与标注面积一致（相对误差 < 1%）",
            geom.is_valid and abs(area_km2 - stated) / stated < 0.01,
            f"来源：交互地图内嵌数据（CSV 未提供）；UTM 面积 {area_km2:.3f} km²，标注 {stated} km²")

    # CSV 与交互地图一致性
    pairs = [("roads", "roads"), ("settlements", "settlements"), ("water_surfaces", "waterSurfaces"),
             ("waterways", "waterways")]
    diffs = []
    for ours, theirs in pairs:
        a, b = len(layers[ours]["features"]), len(html[theirs]["features"])
        if a != b:
            diffs.append(f"{ours}：CSV {a} / 地图 {b}")
    log.add("G06", g, "CSV 图层要素数与交互地图一致", not diffs, "；".join(diffs) if diffs else
            "道路 1829、村镇 166、水体 95、水系 101 均一致", fail_status="WARN")
    return layers


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------
def write_report(log: CheckLog, out_dir, nodes: pd.DataFrame, links: pd.DataFrame, dem_meta: dict) -> None:
    df = log.frame()
    df.to_csv(out_dir / "data_checks.csv", index=False, encoding="utf-8-sig")
    cnt = df.status.value_counts().to_dict()
    lines = [
        "# 数据质量报告（自动生成）",
        "",
        f"> 生成时间：{datetime.now():%Y-%m-%d %H:%M:%S}；由 `scripts/prepare_data.py` 生成，请勿手改。",
        "",
        "结论统计：" + "，".join(f"{k} {cnt.get(k, 0)}" for k in ["PASS", "INFO", "WARN", "FAIL"]),
        "",
    ]
    for grp, sub in df.groupby("group", sort=False):
        lines += [f"## {grp}", "", "| 编号 | 检查项 | 结论 | 说明 |", "|---|---|---|---|"]
        for r in sub.itertuples():
            lines.append(f"| {r.cid} | {r.item} | {r.status} | {str(r.detail).replace('|', '/')} |")
        lines.append("")
    lines += ["## 附：节点海拔与 DEM 对照", "", "| 节点 | xlsx 海拔 (m) | DEM 像元 (m) | 差值 (m) | 作业高度 (m) | 距 O01 (km) |",
              "|---|---|---|---|---|---|"]
    for r in nodes.itertuples():
        lines.append(f"| {r.node_id} | {r.elev_m:.1f} | {r.dem_m:.1f} | {r.elev_minus_dem_m:+.1f} | {r.op_alt_m:.1f} | "
                     f"{r.dist_o01_m / 1000:.3f} |")
    lines += ["", "## 附：链路门限", "", "| 链路 | a→b (dB) | b→a (dB) | 双向门限 (dB) | 视距最远 (km) | 遮挡最远 (km) |",
              "|---|---|---|---|---|---|"]
    for r in links.itertuples():
        lines.append(f"| {r.name} | {r.L_ab_db:.1f} | {r.L_ba_db:.1f} | {r.L_max_db:.1f} | {r.d_max_los_km:.2f} | "
                     f"{r.d_max_obstructed_km:.2f} |")
    lines += ["", "## 附：DEM 元数据", "", "```json", json.dumps(dem_meta, ensure_ascii=False, indent=2), "```", ""]
    (out_dir / "data_quality_report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 总入口
# ---------------------------------------------------------------------------
def run_cleaning(strict: bool = True) -> CheckLog:
    cfg = load_config()
    paths = get_paths()
    out = paths.processed
    (out / "geo").mkdir(parents=True, exist_ok=True)
    log = CheckLog()

    html = raw.read_html_layers(paths.html_map)
    boundary_geom = shape(html["boundary"]["features"][0]["geometry"])
    mat = raw.read_dem_mat(paths.dem_mat)
    tif = raw.read_dem_tif(paths.dem_tif)
    dem = dem_from_raw(mat)

    depot, areas = raw.read_nodes(paths.nodes_xlsx)
    nodes = clean_nodes(depot, areas, dem, boundary_geom, html, log, cfg["physics"]["service_op_agl_m"])
    area_ids = nodes.loc[nodes.kind == "area", "node_id"].tolist()

    summary, boxes = raw.read_demand(paths.demand_xlsx)
    boxes, summary = clean_boxes(summary, boxes, area_ids, log)

    ttypes, drones, bat = raw.read_transport(paths.transport_xlsx)
    ttypes, drones, batteries = clean_transport(ttypes, drones, bat, nodes.node_id.tolist(), log)

    rtypes, relays, mods = raw.read_relay(paths.relay_xlsx)
    rtypes, relays, modules = clean_relay(rtypes, relays, mods, log)

    comm, endpoints, links = clean_comm(raw.read_comm(paths.comm_xlsx), log)
    dem_meta = check_dem(mat, tif, dem, boundary_geom, log)
    layers = build_geo_layers(paths, html, log)

    def w(df: pd.DataFrame, name: str):
        df.to_csv(out / name, index=False, encoding="utf-8-sig")

    w(nodes, "nodes.csv")
    w(boxes, "boxes.csv")
    w(summary, "demand_summary.csv")
    w(ttypes, "drone_types.csv")
    w(drones, "drones.csv")
    w(batteries, "batteries.csv")
    w(rtypes, "relay_types.csv")
    w(relays, "relays.csv")
    w(modules, "energy_modules.csv")
    w(comm, "comm_params.csv")
    w(endpoints, "comm_endpoints.csv")
    w(links, "link_budgets.csv")
    (out / "dem_meta.json").write_text(json.dumps(dem_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, fc in layers.items():
        (out / "geo" / f"{name}.geojson").write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    write_report(log, out, nodes, links, dem_meta)
    if strict and log.n_fail:
        raise RuntimeError(f"数据校验存在 {log.n_fail} 项 FAIL，见 {out / 'data_quality_report.md'}")
    return log
