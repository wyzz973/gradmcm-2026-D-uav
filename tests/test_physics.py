"""物理内核：航段、能耗、充电、架次时间线。"""
import numpy as np
import pytest

from uavr.physics.charging import charge_time_s
from uavr.physics.energy import arc_energy, direct_trip_energy, equiv_range_m, max_safe_payload
from uavr.physics.sortie import evaluate_sortie


def test_charge_time_continuity():
    T = 1800.0
    assert charge_time_s(0.0, T) == pytest.approx(T)
    assert charge_time_s(1.0, T) == pytest.approx(0.0)
    assert charge_time_s(0.9 - 1e-12, T) == pytest.approx(charge_time_s(0.9, T), abs=1e-6)
    assert charge_time_s(0.9, T) == pytest.approx(0.35 * T)
    s = np.linspace(0, 1, 101)
    assert np.all(np.diff([charge_time_s(x, T) for x in s]) <= 1e-9)   # 单调不增


def test_equiv_range_endpoints(scn):
    for dt in scn.drone_types.values():
        assert equiv_range_m(dt, 0) == dt.range_empty_m
        assert equiv_range_m(dt, dt.max_payload_kg) == pytest.approx(dt.range_full_m)
        with pytest.raises(ValueError):
            equiv_range_m(dt, dt.max_payload_kg + 1)


def test_arcs_symmetric_and_positive(arcs):
    for (i, j), a in arcs.items():
        b = arcs[(j, i)]
        assert a.cruise_alt_m == b.cruise_alt_m and a.d_m == pytest.approx(b.d_m)
        assert a.climb_m >= 0 and a.descent_m >= 0


def test_energy_monotone_in_payload(scn, arcs):
    for dt in scn.drone_types.values():
        arc = arcs[("O01", "S008")]
        e = [arc_energy(dt, arc, q, scn.const).total_kwh for q in np.linspace(0, dt.max_payload_kg, 50)]
        assert np.all(np.diff(e) > 0)


def test_max_safe_payload_known_values(scn, arcs):
    out, back = arcs[("O01", "S008")], arcs[("S008", "O01")]
    q = {g: max_safe_payload(scn.drone_types[g], out, back, scn.const) for g in "ABC"}
    assert q["A"] == 25 and q["B"] == pytest.approx(28.80, abs=0.01) and q["C"] == pytest.approx(58.90, abs=0.01)
    dt = scn.drone_types["C"]
    assert direct_trip_energy(dt, out, back, q["C"], scn.const) == pytest.approx(dt.energy_avail_kwh, abs=1e-8)


def test_sortie_timeline_consistency(scn, arcs):
    boxes = ["S002-MED-01", "S002-WAT-01", "S012-MED-01", "S012-WAT-01"]
    s = evaluate_sortie(scn, arcs, "C", [("S002", boxes[:2]), ("S012", boxes[2:])], start_s=100.0)
    assert s.route == ["O01", "S002", "S012", "O01"]
    assert s.phases[0].t0_s == 100.0 and s.phases[-1].t1_s == pytest.approx(s.return_s)
    for a, b in zip(s.phases[:-1], s.phases[1:], strict=True):
        assert a.t1_s == pytest.approx(b.t0_s)
        assert a.soc1 == pytest.approx(b.soc0)
    assert sum(p.energy_kwh for p in s.phases) == pytest.approx(s.energy_kwh)
    assert [lg.payload_kg for lg in s.legs] == [34.0, 17.0, 0.0]
    assert s.stops[0].done_s < s.stops[1].arrive_s
    assert s.is_feasible
