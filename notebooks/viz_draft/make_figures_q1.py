"""问题一全部图表 → figures/q1/（PNG 300 dpi + PDF）。

用法：uv run python scripts/make_figures_q1.py [图名关键字 ...]
例如只重画剖面图：uv run python scripts/make_figures_q1.py profiles
"""
import sys
import time

from uavr.io.dataset import load_scenario
from uavr.viz import q1 as F
from uavr.viz import style

FIGS = [
    ("study_area", lambda scn: F.fig_study_area(scn)),
    ("routes", lambda scn: F.fig_routes(scn)),
    ("profiles", lambda scn: F.fig_profiles(scn)),
]
for name in ("qstar", "plan_composition", "utilization", "pareto", "plan_compare", "timeline", "rho_steps",
             "qstar_rho", "rho_critical", "robustness", "occupancy", "lp_certificate", "xval"):
    fn = getattr(F, f"fig_{name}", None)
    if fn is not None:
        FIGS.append((name, (lambda f: (lambda scn: f(scn)))(fn)))


def main() -> None:
    style.apply()
    keys = sys.argv[1:]
    scn = load_scenario()
    for name, fn in FIGS:
        if keys and not any(k in name for k in keys):
            continue
        t = time.perf_counter()
        out = fn(scn)
        print(f"{name:18s} {'→ ' + str(out.name) if out else '（跳过）'}  {time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
