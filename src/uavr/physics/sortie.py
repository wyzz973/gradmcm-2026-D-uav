"""运输架次评估（口径 §3.1–3.5、§3.7）：给定机型、访问顺序和各站货箱，生成完整时间线。

适用于单点往返（问题一）与多点架次（问题二、三）。返回的 Sortie 含：
逐段载荷/时间/能耗、各站到达与交付时刻、分阶段时间线（含三维位置与 SOC）、可行性标志。
"""
from __future__ import annotations

from collections.abc import Sequence

from ..domain.entities import Scenario
from ..domain.solution import Leg, Phase, Sortie, Stop
from .arcs import Arc
from .charging import charge_time_s
from .energy import arc_energy, arc_time

_TOL = 1e-9


def evaluate_sortie(scn: Scenario, arcs: dict[tuple[str, str], Arc], type_id: str,
                    stops: Sequence[tuple[str, Sequence[str]]], start_s: float = 0.0, sortie_id: str = "",
                    drone_id: str | None = None, battery_id: str | None = None, tags: dict | None = None) -> Sortie:
    dt = scn.drone_types[type_id]
    depot = scn.depot
    E = dt.energy_kwh
    stop_boxes = [[scn.boxes[b] for b in ids] for _, ids in stops]
    w_stop = [sum(b.weight_kg for b in bs) for bs in stop_boxes]
    v_stop = [sum(b.volume_m3 for b in bs) for bs in stop_boxes]
    n_total = sum(len(bs) for bs in stop_boxes)
    w_total, v_total = sum(w_stop), sum(v_stop)

    phases: list[Phase] = []
    legs: list[Leg] = []
    out_stops: list[Stop] = []
    t = start_s
    used = 0.0

    def ph(kind, t0, t1, a, b, p0, p1, q, e):
        nonlocal used
        soc0 = 1.0 - used / E
        used += e
        phases.append(Phase(kind, t0, t1, a, b, p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], q, e, soc0, 1.0 - used / E))

    ground = (depot.lon, depot.lat, depot.op_alt_m)
    ph("prep", t, t + dt.prep_s, depot.node_id, depot.node_id, ground, ground, 0.0, 0.0)
    t += dt.prep_s
    t_load = dt.load_per_box_s * n_total
    ph("load", t, t + t_load, depot.node_id, depot.node_id, ground, ground, 0.0, 0.0)
    t += t_load
    takeoff = t

    route = [depot.node_id] + [a for a, _ in stops] + [depot.node_id]
    q = w_total
    for k in range(len(route) - 1):
        i, j = route[k], route[k + 1]
        arc = arcs[(i, j)]
        ni, nj = scn.nodes[i], scn.nodes[j]
        en, tm = arc_energy(dt, arc, q, scn.const), arc_time(dt, arc)
        p_a = (ni.lon, ni.lat, arc.z_from_m)
        p_b = (ni.lon, ni.lat, arc.cruise_alt_m)
        p_c = (nj.lon, nj.lat, arc.cruise_alt_m)
        p_d = (nj.lon, nj.lat, arc.z_to_m)
        ph("climb", t, t + tm.t_climb_s, i, j, p_a, p_b, q, en.e_up_kwh)
        ph("cruise", t + tm.t_climb_s, t + tm.t_climb_s + tm.t_cruise_s, i, j, p_b, p_c, q, en.e_hor_kwh)
        ph("descent", t + tm.t_climb_s + tm.t_cruise_s, t + tm.total_s, i, j, p_c, p_d, q, 0.0)
        legs.append(Leg(i, j, q, arc.d_m, arc.cruise_alt_m, arc.climb_m, arc.descent_m, tm.t_climb_s,
                        tm.t_cruise_s, tm.t_descent_s, tm.total_s, en.e_hor_kwh, en.e_up_kwh, en.total_kwh))
        t += tm.total_s
        if k < len(stops):
            n_k = len(stop_boxes[k])
            h = dt.handover_base_s + dt.handover_per_box_s * n_k
            ph("handover", t, t + h, j, j, p_d, p_d, q, 0.0)
            out_stops.append(Stop(j, list(stops[k][1]), n_k, w_stop[k], v_stop[k], t, h, t + h))
            t += h
            q = round(q - w_stop[k], 9)

    energy = sum(leg.e_kwh for leg in legs)
    soc_end = 1.0 - energy / E
    areas_ok = all(b.area_id == a for (a, _), bs in zip(stops, stop_boxes, strict=True) for b in bs)
    all_ids = [b for _, ids in stops for b in ids]
    feasible = {
        "boxes_match_area": areas_ok,
        "no_duplicate_box": len(all_ids) == len(set(all_ids)),
        "weight": w_total <= dt.max_payload_kg + _TOL,
        "volume": v_total <= dt.max_volume_m3 + _TOL,
        "energy": energy <= dt.energy_avail_kwh + _TOL,
    }
    return Sortie(sortie_id, type_id, start_s, takeoff, t, t - start_s, w_total, v_total, n_total, energy, soc_end,
                  charge_time_s(soc_end, dt.t_full_s), out_stops, legs, phases, feasible, drone_id, battery_id,
                  dict(tags or {}))
