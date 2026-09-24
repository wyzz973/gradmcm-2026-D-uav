"""原始数据表头 → 规范字段名的映射。

原始 xlsx 表头为中文且带单位（全角括号），读取时先做 normalize_header 再查表。
规范字段名统一用英文小写 + 单位后缀（_m、_kg、_s、_kwh ……）。
"""
from __future__ import annotations

import re


def normalize_header(text: object) -> str:
    """统一表头：全角括号转半角、去掉所有空白。"""
    s = "" if text is None else str(text)
    s = s.replace("（", "(").replace("）", ")")
    return re.sub(r"\s+", "", s)


def _norm_keys(mapping: dict[str, str]) -> dict[str, str]:
    return {normalize_header(k): v for k, v in mapping.items()}


# ---------------- 调度中心与服务区 ----------------
DEPOT_COLS = _norm_keys({
    "调度中心编号": "node_id",
    "调度中心名称": "name",
    "经度（°）": "lon",
    "纬度（°）": "lat",
    "海拔（m）": "elev_m",
})
AREA_COLS = _norm_keys({
    "服务区编号": "node_id",
    "服务区名称": "name",
    "经度（°）": "lon",
    "纬度（°）": "lat",
    "海拔（m）": "elev_m",
    "本次需保障人口（人）": "population",
})

# ---------------- 物资需求与配送时限 ----------------
DEMAND_SUMMARY_COLS = _norm_keys({
    "服务区编号": "area_id",
    "物资类型": "kind_cn",
    "总需求箱数": "n_total",
    "首批必须送达箱数": "n_first",
    "单箱质量（kg）": "weight_kg",
    "单箱体积（m³）": "volume_m3",
    "应急优先系数": "priority",
    "首批截止时间（s）": "first_deadline_s",
    "期望送达时间（s）": "expected_s",
})
BOX_COLS = _norm_keys({
    "货箱编号": "box_id",
    "服务区编号": "area_id",
    "物资类型": "kind_cn",
    "单箱质量（kg）": "weight_kg",
    "单箱体积（m³）": "volume_m3",
    "是否首批保障": "is_first_cn",
    "首批截止时间（s）": "first_deadline_s",
    "期望送达时间（s）": "expected_s",
    "应急优先系数": "priority",
})
KIND_CODE = {"医疗物资": "MED", "饮用水": "WAT", "应急食品": "FOD", "生活卫生用品": "HYG"}
KIND_ORDER = ["MED", "WAT", "FOD", "HYG"]  # 装载模式向量的分量顺序

# ---------------- 运输无人机 ----------------
TRANSPORT_TYPE_COLS = _norm_keys({
    "机型编号": "type_id",
    "机型名称": "type_name",
    "含电池空载总质量（kg）": "empty_mass_kg",
    "最大载货质量（kg）": "max_payload_kg",
    "可用装载体积（m³）": "max_volume_m3",
    "计划巡航速度（m/s）": "v_cruise_ms",
    "空载标准航程（m）": "range_empty_m",
    "满载标准航程（m）": "range_full_m",
    "电池可用能量（kWh）": "energy_kwh",
    "返航电量下限（%）": "return_soc_min_pct",
    "工位固定准备时间（s）": "prep_s",
    "每箱装载时间（s）": "load_per_box_s",
    "接收点基础交接时间（s）": "handover_base_s",
    "每箱增加交接时间（s）": "handover_per_box_s",
    "最大爬升速度（m/s）": "v_climb_ms",
    "最大下降速度（m/s）": "v_descent_ms",
    "爬升能耗效率": "eta_climb",
    "下降能耗效率": "eta_descent",
})
DRONE_COLS = _norm_keys({"无人机编号": "drone_id", "机型编号": "type_id", "初始位置": "init_node"})
BATTERY_INV_COLS = _norm_keys({
    "机型编号": "type_id",
    "共享电池组总数（组）": "n_batteries",
    "等效完全充电时间（s）": "t_full_s",
})

# ---------------- 中继无人机 ----------------
RELAY_TYPE_COLS = _norm_keys({
    "机型编号": "type_id",
    "机型名称": "type_name",
    "含能源组件空载总质量（kg）": "empty_mass_kg",
    "中继通信模块质量（kg）": "comm_module_mass_kg",
    "计划起飞总质量（kg）": "takeoff_mass_kg",
    "计划巡航速度（m/s）": "v_cruise_ms",
    "巡航功率（kW）": "p_cruise_kw",
    "能源组件可用能量（kWh）": "energy_kwh",
    "返航电量下限（%）": "return_soc_min_pct",
    "工位固定准备时间（s）": "prep_s",
    "建链时间（s）": "link_setup_s",
    "架次周转时间（s）": "turnaround_s",
    "最大爬升速度（m/s）": "v_climb_ms",
    "最大下降速度（m/s）": "v_descent_ms",
    "爬升能耗效率": "eta_climb",
    "下降能耗效率": "eta_descent",
    "悬停功率（kW）": "p_hover_kw",
    "通信附加功率（kW）": "p_comm_kw",
    "最大悬停离地高度（m）": "max_hover_agl_m",
})
RELAY_COLS = _norm_keys({"中继无人机编号": "relay_id", "机型编号": "type_id", "初始位置": "init_node"})
MODULE_INV_COLS = _norm_keys({
    "机型编号": "type_id",
    "共享能源组件总数（组）": "n_modules",
    "等效完全充电时间（s）": "t_full_s",
})

# ---------------- 通信链路参数 ----------------
# 原表为"参数类别 | 参数名称 | (合并) | 符号 | 参数值"的长表，这里给出类别与参数的规范名
COMM_CATEGORY = {
    "传播参数": "propagation",
    "接收参数": "receiver",
    "运输无人机": "UAV",
    "中继接入端": "RELAY_ACCESS",
    "中继回传端": "RELAY_BACKHAUL",
    "固定网关G01": "G01",
}
COMM_PARAM = _norm_keys({
    "载波频率（MHz）": "freq_mhz",
    "系统损耗（dB）": "l_sys_db",
    "地形遮挡附加损耗（dB）": "l_obs_db",
    "接收灵敏度（dBm）": "rx_sens_dbm",
    "衰落裕量（dB）": "fade_margin_db",
    "发射功率（dBm）": "tx_power_dbm",
    "天线增益（dBi）": "antenna_gain_dbi",
    "天线离地高度（m）": "antenna_agl_m",
})

# ---------------- 地理 CSV ----------------
ROAD_COLS = {"道路要素编号": "feature_id", "点序号": "seq", "名称": "name", "道路类型": "road_class",
             "OSM编号": "osm_id", "经度": "lon", "纬度": "lat"}
SETTLEMENT_COLS = {"点位编号": "feature_id", "名称": "name", "类别": "category", "OSM编号": "osm_id",
                   "位置": "location", "经度": "lon", "纬度": "lat"}
WATER_COLS = {"水体要素编号": "feature_id", "多边形编号": "polygon", "环编号": "ring", "点序号": "seq",
              "名称": "name", "水体类型": "water_class", "OSM编号": "osm_id", "经度": "lon", "纬度": "lat"}
WATERWAY_COLS = {"水系要素编号": "feature_id", "点序号": "seq", "名称": "name", "水系类型": "waterway_class",
                 "OSM编号": "osm_id", "长度_km": "length_km", "经度": "lon", "纬度": "lat"}
