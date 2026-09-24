"""问题一交叉验证（独立运行，只打印汇总，不落盘；正式结果由 run_q1.py 生成）。

用法：uv run python scripts/q1_xval.py
"""
import time

import pandas as pd

from uavr.io.dataset import load_scenario
from uavr.physics.arcs import get_arcs
from uavr.solvers.q1 import pattern_ilp as P
from uavr.solvers.q1.model import build_instance
from uavr.solvers.q1.pipeline import solve_plans
from uavr.solvers.q1.xval import run_cross_validation


def main() -> None:
    pd.set_option("display.width", 200)
    scn = load_scenario()
    inst = build_instance(scn, get_arcs(scn))
    plans = solve_plans(inst)
    fronts = {a: P.area_pareto(inst, a) for a in scn.area_ids}
    t = time.perf_counter()
    out = run_cross_validation(inst, plans, fronts)
    print(f"交叉验证耗时 {time.perf_counter() - t:.2f} s")
    print(out["q1_xval_summary.csv"].round(4).to_string(index=False))
    o = out["q1_xval_orders.csv"]
    print(o.groupby("config")[["dp_match", "compact_match", "plan_match"]].all().to_string())
    print("Pareto 集一致：", bool(out["q1_pareto_compare.csv"].identical.all()))


if __name__ == "__main__":
    main()
