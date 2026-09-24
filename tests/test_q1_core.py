"""问题一主求解（思路 1）、参数分析（思路 5）与校验器。"""
import math

import pytest

from uavr.checker.q1 import check_q1
from uavr.solvers.q1 import parametric as PR
from uavr.solvers.q1 import pattern_ilp as P
from uavr.solvers.q1.assign import plan_to_solution
from uavr.solvers.q1.model import build_instance


@pytest.fixture(scope="module")
def inst(scn, arcs):
    return build_instance(scn, arcs)


@pytest.fixture(scope="module")
def main_plan(inst):
    return P.solve_lex(inst)


def test_pattern_count(inst):
    assert sum(len(v) for v in inst.patterns.values()) == 732


def test_main_plan(main_plan):
    assert main_plan.sorties == 18
    assert main_plan.energy == pytest.approx(59.131, abs=2e-3)   # 回归值（口径 v1.1：59.1313 kWh）
    assert main_plan.type_mix() == {"B": 9, "C": 9}


def test_lp_certificate(inst, main_plan):
    s = sum(math.ceil(P.lp_bound_sorties(inst, a) - 1e-9) for a in inst.scn.area_ids)
    assert s == main_plan.sorties == 18


def test_global_pareto(inst):
    fronts = {a: P.area_pareto(inst, a) for a in inst.scn.area_ids}
    assert [len(f) for a, f in fronts.items() if a != "S008"] == [1] * 14 and len(fronts["S008"]) == 2
    g = P.global_pareto(fronts)
    assert [x["sorties"] for x in g] == [18, 19]
    assert g[0]["energy_kwh"] - g[1]["energy_kwh"] == pytest.approx(0.0974, abs=1e-3)   # 唯一权衡：S008 的 1C vs 2B
    assert g[1]["time_s"] > g[0]["time_s"]


def test_solution_passes_checker(inst, main_plan):
    rep = check_q1(plan_to_solution(inst, main_plan))
    assert rep.passed, rep.items


def test_first_batch_packed_together(inst, main_plan):
    """首批包：每区首批医疗与首批饮用水在同一架次（该区存在同时含两类的架次时）。"""
    sol = plan_to_solution(inst, main_plan)
    for a in inst.scn.area_ids:
        first = {b.box_id for b in inst.scn.boxes_by_area[a] if b.is_first}
        hosts = [s for s in sol.sorties if s.stops[0].area_id == a and first & set(s.stops[0].box_ids)]
        assert hosts[0].sortie_id.endswith("-01")
        if any({"MED", "WAT"} <= {inst.scn.boxes[b].kind for b in s.stops[0].box_ids} for s in hosts):
            assert first <= set(hosts[0].stops[0].box_ids)


def test_rho_steps(inst):
    steps, _ = PR.rho_steps(inst, 0.40)
    m = steps[steps.fleet == "mixed"]
    first = m.iloc[0]
    assert first.sorties == 18 and first.rho_hi == pytest.approx(0.23088, abs=1e-4)
    infeasible_from = m[~m.feasible].rho_lo.min()
    assert infeasible_from == pytest.approx(0.35267, abs=1e-4)
