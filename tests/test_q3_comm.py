"""问题三通信库：链路门限、最低可见海拔两种实现一致、直连盲区结构、中继能量模型、盲区窗与独立校验器。"""
import math
import time

import numpy as np
import pytest

from uavr.checker.q3_comm import check_q3_comm, link_limits, los_clear
from uavr.comm.library import CommLibrary, build_observer_lib, gateway_observer, vertical_available
from uavr.comm.link import link_specs
from uavr.comm.los import mva_batch, mva_exact
from uavr.comm.stations import build_relay_sortie, relay_profile, station_at
from uavr.comm.windows import default_library_path, get_library, sortie_comm_status, template_windows
from uavr.domain.solution import Solution
from uavr.geo.los import line_of_sight
from uavr.physics.sortie import evaluate_sortie


def _random_targets(scn, n, seed=0):
    rng = np.random.default_rng(seed)
    return (scn.depot.lon + rng.uniform(-0.09, 0.09, n), scn.depot.lat + rng.uniform(-0.07, 0.08, n))


def test_link_thresholds(scn):
    sp = link_specs(scn)
    expect = {"direct": (12510.9, 3956.3), "access": (6270.3, 1982.8), "backhaul": (19828.4, 6270.3)}
    lim = link_limits(scn)                      # 校验器按附录 3 公式独立重算
    for k, (dl, do) in expect.items():
        assert sp[k].d_los_m == pytest.approx(dl, abs=0.1)
        assert sp[k].d_obs_m == pytest.approx(do, abs=0.1)
        assert lim[k][0] == pytest.approx(sp[k].d_los_m, rel=1e-9)
        assert lim[k][1] == pytest.approx(sp[k].d_obs_m, rel=1e-9)


def test_mva_two_implementations_agree(scn):
    G = (scn.depot.lon, scn.depot.lat, scn.gateway_alt_m)
    lon, lat = _random_targets(scn, 300)
    b = mva_batch(scn.dem, G, lon, lat)
    e = np.array([mva_exact(scn.dem, G, (x, y)) for x, y in zip(lon, lat, strict=True)])
    real = e > -1e8
    assert np.max(np.abs(b[real] - e[real])) < 1e-6


def test_mva_matches_line_of_sight(scn):
    """z ≥ MVA ⇔ 不遮挡：与内核 geo.los 以及校验器的独立视距实现逐点一致。"""
    G = (scn.depot.lon, scn.depot.lat, scn.gateway_alt_m)
    lon, lat = _random_targets(scn, 120, seed=3)
    for x, y in zip(lon, lat, strict=True):
        m = mva_exact(scn.dem, G, (x, y))
        if m < -1e8:
            continue
        for dz in (-0.01, 0.01):
            z = m + dz
            assert line_of_sight(scn.dem, *G, x, y, z).blocked == (z < m)
            assert los_clear(scn.dem, G, (x, y, z)) == (z >= m)


def test_radial_blind_tail(scn):
    """径向航段的直连盲区是航段末端的一个尾段；S001、S006、S011 全程直连。"""
    g = build_observer_lib(scn, gateway_observer(scn), lines=[("O01", a) for a in scn.area_ids])
    lib = CommLibrary(scn, g)
    for a in scn.area_ids:
        bl = lib.direct_blind("O01", a, "cruise")
        d = lib.arcs[("O01", a)].d_m
        if a in ("S001", "S006", "S011"):
            assert not bl and not lib.direct_blind("O01", a, "descent")
        else:
            assert len(bl) == 1 and bl[0][1] == pytest.approx(d)
            assert lib.direct_blind("O01", a, "handover")
    assert lib.direct_blind("O01", "S002", "cruise")[0][0] == pytest.approx(3953.0, abs=1.0)


def test_vertical_closed_form(scn):
    g = build_observer_lib(scn, gateway_observer(scn), lines=[])
    spec = link_specs(scn)["direct"]
    G = (g.obs.lon, g.obs.lat, g.obs.alt_m)
    for a in ("S003", "S008", "S014"):
        nd = scn.nodes[a]
        av = vertical_available(g.node_mva[a], g.node_dh[a], g.obs.alt_m, spec, nd.op_alt_m, 1100.0)
        for z in np.arange(nd.op_alt_m, 1100.0, 0.5):
            los = not line_of_sight(scn.dem, *G, nd.lon, nd.lat, float(z)).blocked
            d3 = math.hypot(g.node_dh[a], z - G[2])
            ok = (los and d3 <= spec.d_los_m) or d3 <= spec.d_obs_m
            inside = any(x - 1e-6 <= z <= y + 1e-6 for x, y in av)
            assert ok == inside


def test_relay_energy_model(scn):
    st = station_at(scn, 109.2064, 23.0433, station_id="T")
    p = relay_profile(scn, st)
    rt = scn.relay_type
    assert p.energy(p.max_service_s) == pytest.approx(rt.energy_avail_kwh, abs=1e-9)
    assert p.t_ready_s == pytest.approx(rt.prep_s + p.t_climb_out_s + p.t_cruise_s + p.t_descent_out_s + rt.link_setup_s)
    rs = build_relay_sortie(scn, st, 0.0, p.t_ready_s + 3600.0, "R01", "RE01", "RS")
    assert rs.energy_kwh == pytest.approx(p.energy(3600.0), abs=1e-9)
    assert rs.link_ready_s == pytest.approx(p.t_ready_s)
    assert rs.return_s == pytest.approx(p.t_ready_s + 3600.0 + p.t_back_s)
    assert all(rs.feasible.values())


@pytest.fixture(scope="module")
def lib(scn):
    if not default_library_path().exists():
        pytest.skip("通信库尚未生成（scripts/q3_comm_prepare.py）")
    return get_library(scn)


def test_selected_stations_cover_all_radial(lib):
    sel = [k for k, v in lib.station_info.items() if v.get("selected")]
    assert len(sel) >= 2
    for a in lib.scn.area_ids:
        for kind in ("cruise", "descent", "handover"):
            w = template_windows(lib.scn, "B", [a], [1], stations=sel)
            assert all(x.stations for x in w), (a, kind)


def test_windows_status_and_checker(scn, lib):
    from uavr.physics.arcs import get_arcs

    bx = scn.boxes_by_area["S002"]
    boxes = [next(b.box_id for b in bx if b.kind == k) for k in ("MED", "WAT", "FOD")]
    w = template_windows(scn, "B", ["S002"], [3])
    assert w and all("E" in x.stations for x in w)
    so = evaluate_sortie(scn, get_arcs(scn), "B", [("S002", boxes)], start_s=1000.0, sortie_id="T1")
    info = lib.station_info["E"]
    st = station_at(scn, info["lon"], info["lat"], agl=info["agl_m"], station_id="E")
    t0, t1 = min(x.t0 for x in w) + 1000.0, max(x.t1 for x in w) + 1000.0
    rs = build_relay_sortie(scn, st, t0 - info["prof_t_ready_s"] - 5, t1 + 5, "R01", "RE01", "RS1")
    segs = sortie_comm_status(scn, so, [rs])
    assert {c.mode for c in segs} == {"直连", "中继"}
    assert check_q3_comm(scn, Solution("Q3", "t", "", [so], relays=[rs], comm=segs))["ok"]
    rs2 = build_relay_sortie(scn, st, t0 - info["prof_t_ready_s"] - 5, t1 - 60, "R01", "RE01", "RS1")
    segs2 = sortie_comm_status(scn, so, [rs2])
    assert "中断" in {c.mode for c in segs2}
    assert not check_q3_comm(scn, Solution("Q3", "t", "", [so], relays=[rs2], comm=segs2))["ok"]


def test_template_windows_fast(scn, lib):
    import itertools

    t = time.perf_counter()
    n = 0
    for r in itertools.permutations(scn.area_ids[:8], 2):
        template_windows(scn, "C", list(r), [3, 2])
        n += 1
    assert (time.perf_counter() - t) / n < 0.01
