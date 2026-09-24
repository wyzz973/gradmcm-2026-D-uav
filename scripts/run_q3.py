"""问题三：通信预处理（如需）+ 三种方法联合调度 + 权衡分析 + 校验 + 导出。

用法：
  uv run python scripts/run_q3.py              全流程（需要已有问题二结果与通信库 results/q3/comm/）
  uv run python scripts/run_q3.py --post-only  只对已有结果做校验与导出
"""
import argparse
import json

from uavr.checker.q2 import check_q2
from uavr.checker.q3_comm import check_q3_comm
from uavr.config import get_paths
from uavr.domain.solution import Solution
from uavr.io.dataset import load_scenario
from uavr.io.export import export_q3


def post() -> None:
    d = get_paths().results / "q3"
    scn = load_scenario()
    for plan in ("main", "seq", "joint", "alt"):
        f = d / f"q3_solution_{plan}.json"
        if not f.exists():
            continue
        sol = Solution.from_json(f)
        rep = check_q2(sol, "问题三（运输部分）")
        cr = check_q3_comm(scn, sol)
        rep.add("M1", "通信连续（0.5 s 逐时刻独立判定）、中继在服务时段内、接入与回传同时可用、中继能量与组件合规",
                bool(cr["ok"]), f"采样 {cr['n_samples']} 点，违规 {cr['n_violations']}" +
                (f"：{cr['violations'][:3]}" if cr["n_violations"] else ""))
        rep.save(d, f"q3_check_{plan}")
        print(f"校验 {plan}：{'通过' if rep.passed else '不通过'}（通信采样 {cr['n_samples']}，违规 {cr['n_violations']}）")
        if plan == "main":
            out = export_q3(sol)
            print(f"导出：{out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-only", action="store_true")
    ap.add_argument("--no-tradeoffs", action="store_true")
    args = ap.parse_args()
    if not args.post_only:
        from uavr.solvers.q3.pipeline import run
        res = run(do_tradeoffs=not args.no_tradeoffs)
        print(json.dumps(res["summary"]["main"], ensure_ascii=False, default=float))
    post()


if __name__ == "__main__":
    main()
