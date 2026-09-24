"""问题一：求解 + 校验 + 导出。

用法：uv run python scripts/run_q1.py [--no-extras]
"""
import argparse
import json
import shutil
from datetime import datetime

from uavr.checker.q1 import check_q1, check_q1_xlsx
from uavr.config import CONFIG_DIR, get_paths
from uavr.io.export import export_q1
from uavr.solvers.q1.pipeline import run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-extras", action="store_true", help="只跑主流程（不跑交叉验证与参数分析）")
    args = ap.parse_args()

    res = run(extras=not args.no_extras)
    s = res["summary"]
    m = s["main"]
    print(f"推荐方案：{m['sorties']} 架次，{m['energy_kwh']:.4f} kWh，{m['time_h']:.4f} h，机型 "
          f"{ {k: v for k, v in m.items() if k.startswith('n_')} }")
    print(f"线性松弛下界：Σ⌈LP⌉ = {s['lp_ceil_sum']}（Σ LP = {s['lp_bound_sum']:.3f}）")
    print("全局 Pareto：", [(p["sorties"], round(p["energy_kwh"], 4), round(p["time_s"] / 3600, 4))
                          for p in s["pareto_global"]])

    out_dir = get_paths().results / "q1"
    sol = res["solutions"]["mixed_lex"]
    rep = check_q1(sol)
    rep.save(out_dir, "q1_check_mixed_lex")
    print(f"校验（解 JSON）：{'通过' if rep.passed else '不通过'}")
    for pid in ("mixed_energy", "only_A", "only_B", "only_C"):
        r = check_q1(res["solutions"][pid])
        r.save(out_dir, f"q1_check_{pid}")
        print(f"校验 {pid}：{'通过' if r.passed else '不通过'}")

    xlsx = export_q1(sol)
    rx = check_q1_xlsx(xlsx, sol)
    rx.save(out_dir, "q1_check_submission")
    print(f"导出：{xlsx}；提交表核对：{'通过' if rx.passed else '不通过'}")

    run_dir = get_paths().experiments / "q1" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in ("base.yaml", "q1.yaml"):
        shutil.copy(CONFIG_DIR / f, run_dir / f)
    (run_dir / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"实验记录：{run_dir}")


if __name__ == "__main__":
    main()
