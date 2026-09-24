"""问题四一键运行：读取问题三联合调度方案，完成分区、资源测算、交叉验证、缺口归因、单位指派与校验。

用法（在 uav_rescue/ 下）：
    uv run python scripts/run_q4.py                                  # 正式：读 results/q3/q3_solution_main.json
    uv run python scripts/run_q4.py --q3 results/q4/mock/q3_solution_mock.json --out results/q4/mock   # 替身数据
可选：--beta 0.5（均衡门槛）--weights unit|stock --workload busy_h|sorties|boxes|weight_kg|energy_kwh|population
      --orphan drop|keep_station --random-starts 30 --no-milp --no-heuristic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from uavr.config import get_paths
from uavr.io.export import export_q4
from uavr.solvers.q4.pipeline import run


def main(argv=None) -> dict:
    res = get_paths().results
    ap = argparse.ArgumentParser(description="问题四：救援任务分区与资源配置")
    ap.add_argument("--q3", default=str(res / "q3" / "q3_solution_main.json"), help="问题三 Solution JSON")
    ap.add_argument("--out", default=str(res / "q4"), help="输出目录")
    ap.add_argument("--beta", type=float, default=0.5, help="均衡门槛：每组工作量 ≥ β·总量/K")
    ap.add_argument("--weights", default="unit", choices=["unit", "stock"])
    ap.add_argument("--workload", default="busy_h",
                    choices=["busy_h", "sorties", "boxes", "weight_kg", "energy_kwh", "population"])
    ap.add_argument("--orphan", default="drop", choices=["drop", "keep_station"])
    ap.add_argument("--random-starts", type=int, default=30)
    ap.add_argument("--no-milp", action="store_true")
    ap.add_argument("--no-heuristic", action="store_true")
    a = ap.parse_args(argv)
    if not Path(a.q3).exists():
        raise SystemExit(f"找不到问题三方案 {a.q3}。开发阶段可用：--q3 results/q4/mock/q3_solution_mock.json "
                         f"--out results/q4/mock")
    s = run(a.q3, a.out, a.beta, a.weights, a.workload, a.orphan, a.random_starts, not a.no_milp,
            not a.no_heuristic)
    brief = {K: {"groups": v.get("groups"), "gap": v.get("gap")} for K, v in s["K"].items()}
    print(json.dumps({"check_passed": s["check_passed"], "milp_all_match": s["xval"]["milp_all_match"],
                      "K": brief, "timing_s": s["timing_s"]}, ensure_ascii=False, indent=1, default=str))
    print(f"结果已写入 {a.out}")
    if Path(a.out).resolve() == (res / "q4").resolve() and s["check_passed"]:
        # 只有正式输入、且校验通过时才写提交表
        tab = pd.read_csv(Path(a.out) / "q4_partition_config.csv", encoding="utf-8-sig")
        print(f"提交表已更新：{export_q4(tab)}")
    return s


if __name__ == "__main__":
    main()
