"""问题二绘图共用数据（只读 results/q2、data/processed 与 uavr 内核）。

两个绘图模块组共用本文件，只放基础读取与简单派生；耗时或专用的计算写在各自的 calc_*.py 里并缓存到 cache/。
时间单位一律为秒（调度图的时间轴写"时刻 / s"）。
"""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from common import io

TYPES = ["A", "B", "C"]
KINDS = ["MED", "WAT", "FOD", "HYG"]
KIND_CN = {"MED": "医疗", "WAT": "饮用水", "FOD": "食品", "HYG": "卫生用品"}
# 作业阶段归并（与 Q1-22/23 一致）：准备、装载、交接、飞行（爬升 + 巡航 + 下降）
PHASE_GROUP = {"prep": "prep", "load": "load", "climb": "fly", "cruise": "fly", "descent": "fly", "handover": "hand"}
PHASE_ORDER = ["prep", "load", "hand", "fly"]


# ---------------------------------------------------------------------------
# 基础表
# ---------------------------------------------------------------------------
@cache
def types() -> pd.DataFrame:
    """drone_types.csv：机型参数（n_drones、n_batteries、energy_kwh、max_payload_kg、t_full_s 充满时间等）。"""
    return io.processed("drone_types.csv").set_index("type_id")


@cache
def nodes() -> pd.DataFrame:
    return io.processed("nodes.csv").set_index("node_id")


@cache
def boxes() -> pd.DataFrame:
    """boxes.csv：kind、weight_kg、volume_m3、expected_s、priority、hard_deadline_s、is_first、is_medical。"""
    return io.processed("boxes.csv").set_index("box_id")


@cache
def solution(plan_id: str = "main"):
    """正式方案 main（ALNS ↔ CP-SAT 迭代），或 alns（ALNS 单独运行的最好解）。"""
    return io.solution("q2", plan_id)


def table(name: str) -> pd.DataFrame:
    """results/q2/<name>：q2_sorties.csv、q2_tradeoffs.csv、bounds/cg_history.csv 等。"""
    return io.table("q2", name)


# ---------------------------------------------------------------------------
# 派生
# ---------------------------------------------------------------------------
@cache
def sorties() -> pd.DataFrame:
    """逐架次：sortie_id、type_id、drone_id、battery_id、route、areas、n_boxes、weight_kg、start_s、return_s、
    duration_s、energy_kwh、soc_end、charge_s；另加 ready_s = return_s + charge_s（电池充满时刻）、n_stops。"""
    s = table("q2_sorties.csv").copy()
    s["ready_s"] = s.return_s + s.charge_s
    s["n_stops"] = s.areas.str.count(",") + 1
    return s


@cache
def deliveries() -> pd.DataFrame:
    """逐箱送达（80 行）：box_id、sortie_id、area_id、done_s，并入货箱属性与余量 slack_s = expected_s − done_s、
    硬时限余量 hard_slack_s（非硬时限箱为 NaN）、机型 type_id。"""
    d = table("q2_deliveries.csv").merge(boxes().reset_index(), on=["box_id", "area_id"], how="left")
    d = d.merge(sorties()[["sortie_id", "type_id"]], on="sortie_id", how="left")
    d["slack_s"] = d.expected_s - d.done_s
    d["hard_slack_s"] = d.hard_deadline_s - d.done_s
    return d


def occupancy(kind: str = "drone") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """各机型同时占用数的阶梯剖面 {机型: (t, n)}。kind="drone"：[start, return)；kind="battery"：[start, ready)。"""
    s = sorties()
    out = {}
    for g in TYPES:
        x = s[s.type_id == g]
        end = x.return_s if kind == "drone" else x.ready_s
        ev = sorted([(t, 1) for t in x.start_s] + [(t, -1) for t in end], key=lambda e: (e[0], e[1]))
        t, n, cur = [0.0], [0], 0
        for tt, dlt in ev:
            cur += dlt
            if tt == t[-1]:
                n[-1] = cur
            else:
                t.append(tt)
                n.append(cur)
        out[g] = (np.asarray(t), np.asarray(n))
    return out


def phases_frame(plan_id: str = "main") -> pd.DataFrame:
    """全部架次的逐阶段时间线（Solution.phases_frame()），另加 group = 准备 / 装载 / 交接 / 飞行 与 type_id。"""
    sol = solution(plan_id)
    f = sol.phases_frame()
    f["group"] = f.kind.map(PHASE_GROUP)
    return f
