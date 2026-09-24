"""问题二思路一：模板枚举与 evaluate 逐位一致；列生成下界不超过已知可行解。"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

from uavr.config import get_paths
from uavr.io.dataset import load_scenario
from uavr.physics.arcs import get_arcs
from uavr.solvers.q2.bounds import CG, LPSpec, build_pool
from uavr.solvers.q2.enum import area_loads, enumerate_type, load_or_enumerate
from uavr.solvers.q2.model import build_instance


@pytest.fixture(scope="module")
def inst():
    scn = load_scenario()
    return build_instance(scn, get_arcs(scn))


def _check_same(inst, ts, idx):
    for i in idx:
        route, loads = ts.key(i)
        tpl = inst.evaluate(ts.type_id, route, loads)
        m = len(route)
        assert tpl.feasible
        assert tpl.energy_kwh == ts.energy[i]
        assert tpl.duration_s == ts.duration[i]
        assert tpl.charge_s == ts.charge[i]
        assert all(tpl.done_s[j] == ts.done[i, j] for j in range(m))
        assert all(tpl.arrive_s[j] == ts.arrive[i, j] for j in range(m))


@pytest.mark.parametrize("g", ["A", "B"])
def test_enumeration_matches_evaluate(inst, g):
    ts = enumerate_type(inst, g)
    rnd = random.Random(0)
    _check_same(inst, ts, rnd.sample(range(len(ts)), min(1500, len(ts))))
    # 单站模板数与问题一的装载模式一致
    n1 = sum(int(inst.evaluate(g, (a,), (tuple(int(x) for x in ld),)).feasible)
             for a in range(inst.n_area) for ld in area_loads(inst, g, a)[0])
    assert int((ts.n_stops == 1).sum()) == n1


def test_enumeration_complete_small_case(inst):
    """对一个 2 站路线穷举全部装载组合，确认可行者恰好都在枚举结果里。"""
    import itertools
    ts = load_or_enumerate(inst, "B")
    keys = {ts.key(i) for i in range(len(ts))}
    a, b = 8, 9                                            # S009、S010
    La, Lb = area_loads(inst, "B", a)[0], area_loads(inst, "B", b)[0]
    for la, lb in itertools.product(La, Lb):
        loads = (tuple(int(x) for x in la), tuple(int(x) for x in lb))
        tpl = inst.evaluate("B", (a, b), loads)
        assert tpl.feasible == (((a, b), loads) in keys)


def test_c_templates_sample(inst):
    ts = load_or_enumerate(inst, "C")
    assert len(ts) > 1_000_000
    rnd = random.Random(3)
    _check_same(inst, ts, rnd.sample(range(len(ts)), 800))


def test_lp_bounds_below_feasible(inst):
    pool = build_pool(inst)
    cg = CG(inst, pool)
    lp_s = cg.solve(LPSpec("t_sorties", "sorties"))
    lp_e = cg.solve(LPSpec("t_energy", "energy"))
    assert lp_s.status == "optimal" and lp_e.status == "optimal"
    # 已知可行解（主会话 ALNS + CP-SAT）：23 架次、64.98 kWh
    assert 9.5 < lp_s.objective <= 23
    assert 50.0 < lp_e.objective <= 64.98
    # 最优对偶下全部模板的约化成本非负（列生成收敛的证据）
    rc = cg.reduced_costs(lp_e.spec, lp_e.y_eq, lp_e.y_ub, np.arange(len(pool)))
    assert rc.min() > -1e-7


def test_saved_bounds_consistent():
    f = get_paths().results / "q2" / "bounds" / "lp_bounds.csv"
    if not f.exists():
        pytest.skip("尚未运行 run_bounds")
    df = pd.read_csv(f)
    for r in df.itertuples():
        assert r.lp_value <= r.best_known + 1e-6
        if not pd.isna(r.int_bound):
            assert r.lp_value - 1e-6 <= r.int_bound <= r.best_known + 1e-6
