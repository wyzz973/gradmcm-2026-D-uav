"""问题三绘图共用数据（只读 results/q3、results/q3/comm、results/q2 与 uavr 内核）。

两个绘图模块组共用本文件，只放基础读取与简单派生；耗时或专用的计算（最低可见海拔栅格、逐点可服务站数、
校验采样点的链路余量等）写在各自的 calc_*.py 里并缓存到 cache/。时间单位一律为秒。
"""
from __future__ import annotations

from functools import cache

import pandas as pd

from common import geo, io

TYPES = ["A", "B", "C"]
STATIONS = ["W", "E", "N"]
MODES = ["direct", "W", "E", "N"]              # 保障方式：直连 + 三站中继（配色键同名）
MODE_CN = {"direct": "直连", "W": "W 站中继", "E": "E 站中继", "N": "N 站中继"}
PHASE_KIND_CN = {"climb": "爬升", "cruise": "巡航", "descent": "下降", "handover": "投送"}
METHOD_CN = {"seq": "序贯法", "alt": "交替法", "joint": "一体化 CP-SAT", "main": "本文方案"}


@cache
def solution(plan_id: str = "main"):
    """main（正式，= 一体化 CP-SAT 精修结果）、seq（序贯法）、joint（一体化）、alt（交替法）。"""
    return io.solution("q3", plan_id)


def table(name: str) -> pd.DataFrame:
    """results/q3/<name>：q3_transport.csv、q3_relays.csv、q3_comm.csv、q3_methods.csv、q3_tradeoffs.csv 等。"""
    return io.table("q3", name)


def comm_table(name: str) -> pd.DataFrame:
    """results/q3/comm/<name>：direct_arcs.csv、station_coverage.csv、station_area_cover.csv、sensitivity_agl.csv 等。"""
    return io.table("q3comm", name)


def comm_json(name: str):
    """results/q3/comm/<name>：station_selection.json、comm_library.json。"""
    return io.result_json("q3comm", name)


def stations() -> pd.DataFrame:
    """三站 W、E、N：lon、lat、ground_m、hover_alt_m、backhaul_d_m、backhaul_visible 等（station_selection.json）。"""
    return geo.stations()


@cache
def relay_station() -> dict[str, str]:
    """中继架次编号 → 站号，如 {"Q3-RS001": "E", ...}。"""
    return {r.relay_sortie_id: r.station_id for r in solution().relays}


@cache
def comm() -> pd.DataFrame:
    """通信保障记录（231 段）：sortie_id、phase、t0_s、t1_s、mode（直连 / 中继）、relay_sortie_id，
    另加 mode_key（direct / W / E / N，即配色键）、kind（climb / cruise / descent / handover）与时长 dur_s。"""
    c = table("q3_comm.csv").copy()
    st = relay_station()
    c["mode_key"] = [("direct" if m == "直连" else st[r]) for m, r in zip(c["mode"], c.relay_sortie_id, strict=True)]
    inv = {v: k for k, v in PHASE_KIND_CN.items()}
    c["kind"] = c.phase.str.split(" ").str[-1].map(inv)
    c["dur_s"] = c.t1_s - c.t0_s
    return c


@cache
def transport() -> pd.DataFrame:
    """运输架次（25 行，同问题二的 sorties 字段），另加 ready_s = return_s + charge_s。"""
    t = table("q3_transport.csv").copy()
    t["ready_s"] = t.return_s + t.charge_s
    return t


@cache
def relays() -> pd.DataFrame:
    """中继架次（3 行）：relay_id、module_id、station_id、start_s、link_ready_s、service_end_s、return_s、energy_kwh、
    soc_end、charge_s 等；另加 free_s = return_s + 300（周转结束）与 module_ready_s = return_s + charge_s。"""
    r = table("q3_relays.csv").copy()
    r["free_s"] = r.return_s + 300.0
    r["module_ready_s"] = r.return_s + r.charge_s
    return r


@cache
def deliveries() -> pd.DataFrame:
    """逐箱送达（80 行），并入货箱属性与余量 slack_s = expected_s − done_s。"""
    b = io.processed("boxes.csv")
    d = table("q3_deliveries.csv").merge(b, on=["box_id", "area_id"], how="left")
    d["slack_s"] = d.expected_s - d.done_s
    return d
