"""问题四：子集表、枚举、MILP 交叉验证、归因恒等式、单位指派与独立校验（合成时刻表，不依赖 DEM）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from uavr.checker.q4 import check_q4
from uavr.config import get_paths
from uavr.domain.solution import CommSegment, RelaySortie, Solution, Sortie, Stop
from uavr.physics.charging import charge_time_s
from uavr.solvers.q4 import enumerate as EN
from uavr.solvers.q4.assign import assign_units
from uavr.solvers.q4.attribution import decompose, group_excess, identity_checks, shapley
from uavr.solvers.q4.data import RES, build_instance
from uavr.solvers.q4.milp import min_shared_pool, solve_partition_milp
from uavr.solvers.q4.pipeline import TEMPLATE_COLS, run
from uavr.solvers.q4.subsets import brute_force_need, build_tables

T_FULL = {"A": 1800.0, "B": 2400.0, "C": 3000.0}
AREAS = [f"S{i:03d}" for i in range(1, 16)]


def _sortie(sid, g, areas, start, dur, soc):
    stops = [Stop(a, [], 1, 5.0, 0.01, start, 0.0, start) for a in areas]
    return Sortie(sid, g, start, start, start + dur, dur, 5.0 * len(areas), 0.01, len(areas), 1.0, soc,
                  charge_time_s(soc, T_FULL[g]), stops, [], [], {}, None, None)


def _relay(rid, st, start, dur, soc):
    return RelaySortie(rid, None, None, st, 0.0, 0.0, 0.0, 0.0, 0.0, start, start, start, start + 100.0,
                       start + dur - 100.0, start + dur, 1.5, soc, charge_time_s(soc, 1800.0), [], {})


def random_solution(seed: int, n_tr: int = 20, n_rel: int = 4, p_multi: float = 0.15) -> Solution:
    rng = np.random.default_rng(seed)
    sorties = []
    for k in range(n_tr):
        g = str(rng.choice(["A", "B", "C"]))
        ar = [str(x) for x in rng.choice(AREAS, 2 if rng.random() < p_multi else 1, replace=False)]
        sorties.append(_sortie(f"T{k:03d}", g, ar, float(rng.integers(0, 15000)), float(rng.integers(900, 3500)),
                               float(rng.uniform(0.2, 0.8))))
    for a in AREAS:                       # 每个服务区至少一个架次
        if not any(a in [st.area_id for st in s.stops] for s in sorties):
            sorties.append(_sortie(f"T9{a[1:]}", "B", [a], float(rng.integers(0, 15000)), 1500.0, 0.5))
    relays = [_relay(f"RS{j}", "W" if j % 2 == 0 else "E", float(rng.integers(0, 12000)),
                     float(rng.integers(3000, 7000)), float(rng.uniform(0.2, 0.6))) for j in range(n_rel)]
    comm = []
    for s in sorties:
        if rng.random() < 0.7:
            for r in rng.choice(relays, 1 + int(rng.random() < 0.2), replace=False):
                comm.append(CommSegment(s.sortie_id, "巡航", s.start_s, s.return_s, "中继", r.relay_sortie_id))
    return Solution("Q3", "test", "合成", sorties, {}, {}, relays, comm)


@pytest.fixture(scope="module")
def tb_random():
    return build_tables(build_instance(random_solution(7)))


def test_supernodes_merge_multistop():
    sol = Solution("Q3", "t", "", [_sortie("T1", "C", ["S001", "S002"], 0, 2000, 0.5),
                                   _sortie("T2", "B", ["S002", "S005"], 100, 2000, 0.5),
                                   _sortie("T3", "A", ["S003"], 0, 1500, 0.6)], {}, {}, [], [])
    tb = build_tables(build_instance(sol))
    assert ("S001", "S002", "S005") in tb.nodes
    assert tb.n == 13


def test_req_matches_brute_force(tb_random):
    rng = np.random.default_rng(0)
    for _ in range(300):
        m = int(rng.integers(1, tb_random.full + 1))
        bf = brute_force_need(tb_random.inst, set(tb_random.areas_of(m)))
        assert (bf == tb_random.req[m]).all()


@pytest.mark.parametrize("n,k", [(4, 2), (5, 3), (7, 2), (8, 3)])
def test_enumeration_counts_and_validity(n, k):
    P = EN.enumerate_partitions(n, k)
    assert len(P) == EN.stirling2(n, k)
    full = (1 << n) - 1
    assert (P > 0).all()
    assert (np.bitwise_or.reduce(P, axis=1) == full).all()
    for a in range(k):
        for b in range(a + 1, k):
            assert ((P[:, a] & P[:, b]) == 0).all()
    low = P & -P
    assert (np.diff(low, axis=1) > 0).all()          # 规范顺序：各组最低位递增
    assert len({tuple(r) for r in P.tolist()}) == len(P)


@pytest.mark.parametrize("k,beta", [(2, 0.0), (2, 0.5), (3, 0.0), (3, 0.5)])
def test_milp_matches_enumeration(tb_random, k, beta):
    ev = EN.evaluate(tb_random, EN.enumerate_partitions(tb_random.n, k))
    i = EN.select(ev, "main", beta)
    r = solve_partition_milp(tb_random, k, beta)
    if i < 0:
        assert r.status != "optimal"
        return
    assert r.status == "optimal"
    assert abs(r.f_gap - ev.f_gap[i]) < 1e-6
    assert abs(r.f_tot - ev.f_tot[i]) < 1e-6
    assert abs(r.f_bal - ev.f_bal[i]) < 1e-6


def test_pareto_front_is_nondominated(tb_random):
    ev = EN.evaluate(tb_random, EN.enumerate_partitions(tb_random.n, 2))
    front, cnt, rep = EN.pareto_front(ev, 0.0)
    assert len(front) >= 1 and (cnt >= 1).all()
    F = np.stack([ev.f_gap, ev.f_tot, ev.f_bal], axis=1)
    for f in front:
        dom = np.all(F <= f + 1e-9, axis=1) & np.any(F < f - 1e-9, axis=1)
        assert not dom.any()
    i = EN.select(ev, "min_resource")
    assert (ev.f_gap[i], ev.f_tot[i]) == tuple(front[0][:2])


def test_attribution_identities(tb_random):
    phi = shapley(tb_random)
    ev = EN.evaluate(tb_random, EN.enumerate_partitions(tb_random.n, 3))
    for i in (0, len(ev.masks) // 2, len(ev.masks) - 1):
        masks = [int(m) for m in ev.masks[i]]
        dec = decompose(tb_random, masks)
        exc = group_excess(tb_random, masks, phi)
        assert all(identity_checks(tb_random, masks, phi, dec, exc).values())
        assert (dec.need_sum.to_numpy() == ev.need[i]).all()


def test_shared_pool_bounds(tb_random):
    ev = EN.evaluate(tb_random, EN.enumerate_partitions(tb_random.n, 3))
    i = EN.select(ev, "min_resource")
    masks = [int(m) for m in ev.masks[i]]
    for ri, res in enumerate(RES):
        if ev.need[i, ri] > tb_random.stock[ri] and tb_random.joint[ri] <= tb_random.stock[ri]:
            p = min_shared_pool(tb_random, masks, res)
            assert p.status == "optimal"
            assert 1 <= p.pool <= tb_random.stock[ri]
            assert p.total <= tb_random.stock[ri]


def test_assignment_passes_independent_checker():
    sol = random_solution(11)
    tb = build_tables(build_instance(sol))
    rows, asgs = [], []
    for k in (2, 3):
        ev = EN.evaluate(tb, EN.enumerate_partitions(tb.n, k))
        masks = [int(m) for m in ev.masks[EN.select(ev, "main", 0.0)]]
        asgs.append(assign_units(tb, masks, k))
        for g, m in enumerate(masks, 1):
            rows.append({TEMPLATE_COLS[0]: k, TEMPLATE_COLS[1]: g, TEMPLATE_COLS[2]: ",".join(tb.areas_of(m)),
                         **{c: int(tb.req[m, ri]) for ri, c in enumerate(TEMPLATE_COLS[3:])}})
    rep = check_q4(sol, pd.DataFrame(rows, columns=TEMPLATE_COLS), pd.concat(asgs, ignore_index=True))
    assert rep["passed"], rep["issues"][:5]


def test_checker_detects_overlap():
    sol = random_solution(12)
    tb = build_tables(build_instance(sol))
    ev = EN.evaluate(tb, EN.enumerate_partitions(tb.n, 2))
    masks = [int(m) for m in ev.masks[EN.select(ev, "main", 0.0)]]
    asg = assign_units(tb, masks, 2)
    rows = [{TEMPLATE_COLS[0]: 2, TEMPLATE_COLS[1]: g, TEMPLATE_COLS[2]: ",".join(tb.areas_of(m)),
             **{c: int(tb.req[m, ri]) for ri, c in enumerate(TEMPLATE_COLS[3:])}} for g, m in enumerate(masks, 1)]
    bad = asg.copy()
    sel = bad.res == "UC"
    bad.loc[sel, "unit_id"] = bad.loc[sel, "unit_id"].iloc[0] if sel.any() else None
    rep = check_q4(sol, pd.DataFrame(rows, columns=TEMPLATE_COLS), bad)
    if tb.req[masks[0], RES.index("UC")] + tb.req[masks[1], RES.index("UC")] > 1:
        assert not rep["passed"]


def test_pipeline_on_mock(tmp_path):
    mock = get_paths().results / "q4" / "mock" / "q3_solution_mock.json"
    if not mock.exists():
        pytest.skip("替身时刻表未生成（scripts/make_q4_mock.py）")
    s = run(mock, tmp_path, n_random=3)
    assert s["check_passed"]
    assert s["xval"]["milp_all_match"]
    cfg = pd.read_csv(tmp_path / "q4_partition_config.csv", encoding="utf-8-sig")
    assert list(cfg.columns) == TEMPLATE_COLS
    assert set(cfg[TEMPLATE_COLS[0]]) == {2, 3}
    for K, v in s["K"].items():
        assert all(v["identities"].values()), K


def test_pipeline_on_official(tmp_path):
    """正式输入（问题三方案）：独立校验通过、MILP 与枚举一致、库存口径下联合需求不超过库存。"""
    q3 = get_paths().results / "q3" / "q3_solution_main.json"
    if not q3.exists():
        pytest.skip("尚无问题三正式方案")
    s = run(q3, tmp_path, n_random=3)
    assert s["check_passed"]
    assert s["xval"]["milp_all_match"]
    inst = s["instance"]
    assert all(inst["joint_need"][r] <= inst["stock"][r] for r in inst["stock"])
    for K, v in s["K"].items():
        assert v["feasible"] and all(v["identities"].values()), K
