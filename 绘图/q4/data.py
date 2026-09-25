"""问题四绘图共用数据（只读 results/q4、results/q3 与 uavr.solvers.q4）。

两个绘图模块组共用本文件，只放基础读取与精确枚举的缓存封装；其余专用计算写在各自的 calc_*.py 里。
资源类 8 个：UA/UB/UC（A/B/C 型运输无人机）、BA/BB/BC（A/B/C 型电池）、R（中继无人机）、M（中继能源组件）。
"""
from __future__ import annotations

from functools import cache

import pandas as pd

import config as C
from common import io

RES = ["UA", "UB", "UC", "BA", "BB", "BC", "R", "M"]
RES_CN = {"UA": "A 型运输机", "UB": "B 型运输机", "UC": "C 型运输机", "BA": "A 型电池", "BB": "B 型电池",
          "BC": "C 型电池", "R": "中继机", "M": "中继能源组件"}
RES_SHORT = {"UA": "A 型机", "UB": "B 型机", "UC": "C 型机", "BA": "A 电池", "BB": "B 电池", "BC": "C 电池",
             "R": "中继机", "M": "能源组件"}
RES_TYPE = {"UA": "A", "UB": "B", "UC": "C", "BA": "A", "BB": "B", "BC": "C", "R": None, "M": None}
GROUP_KEYS = ["G1", "G2", "G3"]               # 分组配色键（组号 1、2、3）
BETA = 0.5                                    # 正式方案的均衡门槛


def table(name: str) -> pd.DataFrame:
    """results/q4/<name>：q4_plans.csv、q4_pareto.csv、q4_occupancy_profiles.csv、q4_supernodes.csv 等。"""
    return io.table("q4", name)


@cache
def summary() -> dict:
    return io.result_json("q4", "q4_summary.json")


def groups(k: int) -> list[list[str]]:
    """正式方案（β = 0.5）第 k 种分区的各组服务区，组号按 q4_summary.json 的顺序（第 1 组 = 列表第 0 项）。"""
    return summary()["K"][str(k)]["groups"]


def group_of_area(k: int) -> dict[str, int]:
    """服务区 → 组号（1 起）。"""
    return {a: i + 1 for i, g in enumerate(groups(k)) for a in g}


# ---------------------------------------------------------------------------
# 精确枚举（与求解代码同一实现；全部划分 K = 2 共 511 种、K = 3 共 9 330 种，计算 < 1 s，进程内缓存）
# ---------------------------------------------------------------------------
@cache
def instance():
    from uavr.solvers.q4.data import load_instance
    return load_instance(C.RESULTS["q3"] / "q3_solution_main.json")


@cache
def tables():
    """子集表 SubsetTables：nodes（超节点 → 服务区）、req（2^n × 8 需求）、joint、stock、wl（工作量口径）、profile(mask, res)。"""
    from uavr.solvers.q4.subsets import build_tables
    return build_tables(instance())


@cache
def evaluated(k: int, wkind: str = "unit", workload: str = "busy_h"):
    """全部 K 划分的评价 Evaluated：masks (P, K)、need (P, 8)、gap_vec、f_gap、f_tot、f_bal（最大组份额）、
    min_share、shares (P, K)、redundancy (P, 8)。"""
    from uavr.solvers.q4 import enumerate as EN
    tb = tables()
    return EN.evaluate(tb, EN.enumerate_partitions(tb.n, k), wkind, workload)


def selected_index(k: int, rule: str = "main", beta: float = BETA) -> int:
    """按求解代码的规则选出的划分在 evaluated(k) 中的下标：main（β 门槛下缺口 → 资源 → 均衡，本文方案）、
    min_resource（不设门槛，资源最省）、most_balanced（均衡优先，最均衡）。"""
    from uavr.solvers.q4 import enumerate as EN
    ev = evaluated(k)
    if rule == "min_resource":
        return EN.select(ev, "main", 0.0)
    return EN.select(ev, rule, beta)


def describe(k: int, idx: int) -> list[list[str]]:
    """第 idx 个划分的各组服务区。"""
    from uavr.solvers.q4 import enumerate as EN
    return EN.describe(tables(), evaluated(k).masks[idx])


@cache
def shapley():
    """精确 Shapley 值 (n_supernodes, 8)，与 q4_supernodes.csv 的 shapley_* 列一致。"""
    from uavr.solvers.q4.attribution import shapley as _sh
    return _sh(tables())
