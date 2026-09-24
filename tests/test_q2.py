"""问题二：快速评估器与内核一致、解码器资源可行、热启动取整可行、正式方案通过独立校验。"""
import random
from pathlib import Path

import pytest

from uavr.config import get_paths
from uavr.io.dataset import load_scenario
from uavr.io.schema import KIND_ORDER
from uavr.physics.arcs import get_arcs
from uavr.physics.sortie import evaluate_sortie
from uavr.solvers.q2.model import build_instance
from uavr.solvers.q2.schedule import decode, metrics, occupancy_peak, rule_order


@pytest.fixture(scope="module")
def inst():
    scn = load_scenario()
    return build_instance(scn, get_arcs(scn))


def test_evaluator_matches_kernel(inst):
    rng = random.Random(3)
    scn = inst.scn
    n = 0
    while n < 150:
        g = rng.choice("ABC")
        route = rng.sample(range(inst.n_area), rng.randint(1, 3))
        stops, loads = [], []
        for a in route:
            area = inst.areas[a]
            ld, ids = [], []
            for kind in KIND_ORDER:
                bs = [b.box_id for b in scn.boxes_by_area[area] if b.kind == kind]
                k = rng.randint(0, min(1, len(bs)))
                ld.append(k)
                ids += bs[:k]
            if not ids:
                ld[0], ids = 1, [b.box_id for b in scn.boxes_by_area[area] if b.kind == "MED"][:1]
            loads.append(ld)
            stops.append((area, ids))
        t = inst.evaluate(g, route, loads)
        if t.weight_kg > inst.tp[g].Q:
            continue
        s = evaluate_sortie(scn, inst.arcs, g, stops)
        assert abs(t.energy_kwh - s.energy_kwh) < 1e-12
        assert abs(t.duration_s - s.duration_s) < 1e-9
        assert all(abs(d - st.done_s) < 1e-9 for d, st in zip(t.done_s, s.stops, strict=True))
        n += 1


def test_decoder_respects_capacity(inst):
    tpls = [inst.evaluate(g, (a,), ((1, 1, 0, 0),)) for g in "ABC" for a in range(6)]
    sch = decode(inst, tpls, rule_order(inst, tpls))
    for g, p in inst.tp.items():
        xs = [x for x in sch if x.tpl.type_id == g]
        assert occupancy_peak([(x.start_s, x.end_s) for x in xs]) <= p.n_drones
        assert occupancy_peak([(x.start_s, x.ready_s) for x in xs]) <= p.n_batt
    assert metrics(inst, sch).sorties == len(tpls)


def test_snap_hint_is_integer_feasible(inst):
    from uavr.solvers.q2.cpsat import _ceil, snap_hint
    tpls = [inst.evaluate(g, (a,), ((0, 1, 1, 0),)) for g in "ABC" for a in range(5)]
    sch = decode(inst, tpls, rule_order(inst, tpls))
    snapped = snap_hint(inst, [(x.tpl, x.start_s) for x in sch])
    for g, p in inst.tp.items():
        xs = [(t, s) for t, s in snapped if t.type_id == g]
        assert occupancy_peak([(s, s + _ceil(t.duration_s)) for t, s in xs]) <= p.n_drones
        assert occupancy_peak([(s, s + _ceil(t.duration_s) + _ceil(t.charge_s)) for t, s in xs]) <= p.n_batt


@pytest.mark.skipif(not (get_paths().results / "q2" / "q2_solution_main.json").exists(), reason="尚无问题二结果")
def test_main_solution_passes_checker():
    from uavr.checker.q2 import check_q2
    from uavr.domain.solution import Solution
    sol = Solution.from_json(Path(get_paths().results / "q2" / "q2_solution_main.json"))
    rep = check_q2(sol)
    assert rep.passed, [i for i in rep.items if i["status"] != "PASS"]
    assert sol.metrics["tardiness"] == 0.0


@pytest.mark.skipif(not (get_paths().results / "q2" / "q2_solution_main.json").exists(), reason="尚无问题二结果")
def test_saved_solution_roundtrip(inst):
    """存档方案还原成"模板 + 开始时刻"后，逐架次时长、能耗与原方案一致（资源弹性与问题三热启动依赖此还原）。"""
    from uavr.domain.solution import Solution
    from uavr.solvers.q2.solution import templates_of
    sol = Solution.from_json(Path(get_paths().results / "q2" / "q2_solution_main.json"))
    tp = templates_of(inst, sol)
    assert len(tp) == len(sol.sorties)
    for (t, start), s in zip(tp, sol.sorties, strict=True):
        assert start == s.start_s
        assert abs(t.duration_s - s.duration_s) < 1e-9 and abs(t.energy_kwh - s.energy_kwh) < 1e-12
    assert abs(sum(t.energy_kwh for t, _ in tp) - sol.metrics["energy_kwh"]) < 1e-9
