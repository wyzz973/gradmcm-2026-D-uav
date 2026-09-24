"""问题三：覆盖组构造、正式方案通信连续（独立校验器）且运输部分可行。"""
from pathlib import Path

import pytest

from uavr.config import get_paths
from uavr.io.dataset import load_scenario
from uavr.physics.arcs import get_arcs
from uavr.solvers.q2.model import build_instance
from uavr.solvers.q3.model import build_q3_instance

MAIN = get_paths().results / "q3" / "q3_solution_main.json"
COMM = get_paths().results / "q3" / "comm" / "comm_library.json"


@pytest.mark.skipif(not COMM.exists(), reason="尚无通信库")
def test_groups_direct_areas_need_no_relay():
    scn = load_scenario()
    inst = build_instance(scn, get_arcs(scn))
    q3 = build_q3_instance(inst)
    for area in ("S001", "S006", "S011"):
        t = inst.evaluate("B", (inst.area_index(area),), ((1, 1, 0, 0),))
        assert q3.groups(t) == []
    t = inst.evaluate("C", (inst.area_index("S004"),), ((1, 1, 0, 0),))
    gs = q3.groups(t)
    assert gs and all("N" in g.stations for g in gs)


@pytest.mark.skipif(not MAIN.exists(), reason="尚无问题三结果")
def test_main_solution_comm_and_transport():
    from uavr.checker.q2 import check_q2
    from uavr.checker.q3_comm import check_q3_comm
    from uavr.domain.solution import Solution
    sol = Solution.from_json(Path(MAIN))
    rep = check_q2(sol, "问题三")
    assert rep.passed, [i for i in rep.items if i["status"] != "PASS"]
    cr = check_q3_comm(load_scenario(), sol)
    assert cr["ok"] and cr["n_violations"] == 0
    assert all(c.mode in ("直连", "中继") for c in sol.comm)
