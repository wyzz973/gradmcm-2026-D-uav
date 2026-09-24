"""问题一交叉验证：思路 1（模式 ILP）、2（标签 DP）、3（紧凑 MILP）、4（启发式）。"""
import pytest

from uavr.io.dataset import load_scenario
from uavr.physics.arcs import get_arcs
from uavr.solvers.q1 import pattern_ilp as P
from uavr.solvers.q1.compact_milp import solve_area_compact
from uavr.solvers.q1.heuristic import STAGES, solve_heuristic
from uavr.solvers.q1.label_dp import area_pareto_dp, solve_area_lex_dp
from uavr.solvers.q1.model import OBJECTIVES, build_instance

TOL = 1e-6


@pytest.fixture(scope="module")
def inst():
    scn = load_scenario()
    return build_instance(scn, get_arcs(scn))


@pytest.fixture(scope="module")
def ilp_plans(inst):
    return {a: P.solve_area_lex(inst, a) for a in inst.scn.area_ids}


def _same(a, b):
    return a.sorties == b.sorties and abs(a.energy - b.energy) < TOL and abs(a.time - b.time) < TOL


def test_exact_methods_agree_per_area(inst, ilp_plans):
    for a in inst.scn.area_ids:
        ref = ilp_plans[a]
        dp = solve_area_lex_dp(inst, a)
        cm, info = solve_area_compact(inst, a)
        assert _same(dp, ref), (a, dp.objectives(), ref.objectives())
        assert _same(cm, ref), (a, cm.objectives(), ref.objectives(), info["stages"])
        assert dp.covers(inst.demand[a]) and cm.covers(inst.demand[a])


def test_exact_totals(inst, ilp_plans):
    # 只断言主结论（不硬编码能耗小数位：口径细节变动时能耗会有 1e-5 量级变化）
    assert sum(ap.sorties for ap in ilp_plans.values()) == 18
    mix: dict[str, int] = {}
    for ap in ilp_plans.values():
        for g, k in ap.type_mix().items():
            mix[g] = mix.get(g, 0) + k
    assert mix == {"B": 9, "C": 9}
    dp_total = sum(solve_area_lex_dp(inst, a).energy for a in inst.scn.area_ids)
    assert abs(dp_total - sum(ap.energy for ap in ilp_plans.values())) < TOL


@pytest.mark.parametrize("order,types", [(("energy", "sorties", "time"), None), ((OBJECTIVES), ("B",))])
def test_other_configs_agree(inst, order, types):
    for a in ("S001", "S008", "S012"):
        ref = P.solve_area_lex(inst, a, order, types)
        assert _same(solve_area_lex_dp(inst, a, order, types), ref), a
        assert _same(solve_area_compact(inst, a, order, types)[0], ref), a


def test_pareto_ilp_equals_dp(inst):
    for a in inst.scn.area_ids:
        il = sorted(p.vec() for p in P.area_pareto(inst, a))
        dv = sorted(p.vec() for p in area_pareto_dp(inst, a))
        assert len(il) == len(dv), a
        for x, y in zip(il, dv, strict=True):
            assert x[0] == y[0] and abs(x[1] - y[1]) < TOL and abs(x[2] - y[2]) < TOL, a
    s008 = area_pareto_dp(inst, "S008")
    assert [p.sorties for p in s008] == [1, 2]


def test_heuristics_feasible_and_not_better(inst, ilp_plans):
    plans = solve_heuristic(inst)
    feasible = {a: set(inst.patterns[a]) for a in inst.scn.area_ids}
    opt_s = sum(ap.sorties for ap in ilp_plans.values())
    opt_e = sum(ap.energy for ap in ilp_plans.values())
    for s in STAGES:
        pl = plans[s]
        for a, ap in pl.areas.items():
            assert ap.covers(inst.demand[a]), (s, a)
            assert all(p in feasible[a] for p, _ in ap.items), (s, a)
        assert pl.sorties > opt_s or (pl.sorties == opt_s and pl.energy >= opt_e - TOL), s
    assert plans["heur_swap"].energy <= plans["heur_ffd"].energy + TOL
    assert plans["heur_ls"].energy <= plans["heur_swap"].energy + TOL
