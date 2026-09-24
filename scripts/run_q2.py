"""问题二：求解（ALNS ↔ CP-SAT 迭代，列生成下界与价格与分支）+ 校验 + 导出。

用法：
  uv run python scripts/run_q2.py                    全流程（下界与价格与分支 → 迭代匹配启发式 → 权衡分析 → 资源弹性
                                                     → 最终下界 → 校验、分析与导出）
  uv run python scripts/run_q2.py --post-only        只对已有结果做校验、分析与导出
  uv run python scripts/run_q2.py --sensitivity-only 只在已有候选池与方案上重跑资源弹性
  uv run python scripts/run_q2.py --quick            快速版（调试用）
"""
import argparse
import json
from datetime import datetime

from uavr.checker.q2 import check_q2
from uavr.config import get_paths
from uavr.domain.solution import Solution
from uavr.io.export import export_q2


def post() -> None:
    d = get_paths().results / "q2"
    for plan in ("main", "alns"):
        f = d / f"q2_solution_{plan}.json"
        if not f.exists():
            continue
        sol = Solution.from_json(f)
        rep = check_q2(sol)
        rep.save(d, f"q2_check_{plan}")
        print(f"校验 {plan}：{'通过' if rep.passed else '不通过'}")
        if plan == "main":
            sol.sorties_frame().to_csv(d / "q2_sorties.csv", index=False, encoding="utf-8-sig")
            sol.deliveries_frame().to_csv(d / "q2_deliveries.csv", index=False, encoding="utf-8-sig")
            out = export_q2(sol)
            print(f"导出：{out}")
    from uavr.solvers.q2.pipeline import analyze
    q1b = analyze()["q1_baseline"]
    print(f"分析表已更新（问题一方案在问题二条件下：完成 {q1b['makespan_s']:.1f} s，准时 {q1b['on_time_boxes']:.0f} 箱）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--post-only", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-bounds", action="store_true", help="已有 results/q2/bounds 时跳过下界计算")
    ap.add_argument("--sensitivity-only", action="store_true")
    args = ap.parse_args()
    if args.sensitivity_only:
        from uavr.io.dataset import load_scenario
        from uavr.physics.arcs import get_arcs
        from uavr.solvers.q2.model import build_instance
        from uavr.solvers.q2.pipeline import load_saved, sensitivity
        scn = load_scenario()
        inst = build_instance(scn, get_arcs(scn))
        pool, main_tpls = load_saved(inst)
        print(sensitivity(inst, list(pool.values()), main_tpls).to_string())
        return
    if not args.post_only:
        from uavr.io.dataset import load_scenario
        from uavr.physics.arcs import get_arcs
        from uavr.solvers.q2.model import build_instance
        from uavr.solvers.q2.pipeline import run
        if not args.skip_bounds:
            from uavr.solvers.q2.bounds import run_bounds
            scn = load_scenario()
            run_bounds(build_instance(scn, get_arcs(scn)), get_paths().results / "q2" / "bounds")
        res = run(quick=args.quick)
        if not args.quick:
            from uavr.solvers.q2.pipeline import final_bounds
            fb = final_bounds(res["inst"], res["matheuristic"]["metrics"].makespan_s)
            print(f"完成时间 ≤ 本方案时：能耗 LP 下界 {fb['energy']['lp']:.4f} kWh，架次 LP 下界 {fb['sorties']['lp']:.4f}")
        run_dir = get_paths().experiments / "q2" / datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "summary.json").write_text(json.dumps(res["summary"], ensure_ascii=False, indent=1, default=float),
                                              encoding="utf-8")
    post()


if __name__ == "__main__":
    main()
