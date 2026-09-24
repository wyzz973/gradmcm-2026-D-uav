"""构造问题四开发用的替身时刻表（不是正式结果！）。

问题三的正式方案出来之前，用它开发、测试问题四的全部方法。结构尽量贴近真实问题三方案：
- 运输架次：以问题一的直达架次为基础，加入 2 个多点架次（S009+S011、S010+S013）和若干 A 型急救包架次；
  各型按"硬时限优先"的列表调度排出时刻，运输机与电池（返回后充满才能再用）都满足资源约束；
- 中继架次：西站 W、东站 E（问题三调研中的集合覆盖结果），按运输架次在需中继服务区附近的时段聚类，
  每段安排一个或多个中继架次（单架次服务时长受 2.56 kWh 限制），中继机固定到站、能源组件按充满时刻轮换；
- 通信保障：进出需中继服务区的巡航、下降、投送、爬升阶段记为"中继"，其余"直连"。
  替身数据只保证资源可行，不保证通信连续（问题四只用到引用关系与占用区间）。

输出：results/q4/mock/q3_solution_mock.json 与 README。
用法：uv run python scripts/make_q4_mock.py
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

from uavr.config import get_paths
from uavr.domain.solution import CommSegment, Phase, RelaySortie, Solution
from uavr.geo.projection import geodesic_distance
from uavr.geo.traverse import traverse
from uavr.io.dataset import load_scenario
from uavr.physics.arcs import get_arcs
from uavr.physics.charging import charge_time_s
from uavr.physics.sortie import evaluate_sortie

OUT = get_paths().results / "q4" / "mock"

STATIONS = {  # 问题三调研：离地 300 m 的最小集合覆盖（2 站）
    "W": (109.1992, 23.0575),
    "E": (109.2839, 23.0200),
}
STATION_AREAS = {
    "W": {"S003", "S004", "S005", "S007", "S008", "S009", "S015"},
    "E": {"S002", "S010", "S012", "S013", "S014"},
}


def _pick(scn, area: str, spec: dict[str, int], used: set[str]) -> list[str]:
    """从服务区 area 中按品类取箱（先取首批与硬时限箱）。"""
    out = []
    for kind, k in spec.items():
        pool = sorted((b for b in scn.boxes_by_area[area] if b.kind == kind and b.box_id not in used),
                      key=lambda b: (b.hard_deadline_s is None, b.seq))
        take = [b.box_id for b in pool[:k]]
        if len(take) < k:
            raise ValueError(f"{area} 的 {kind} 不足 {k} 箱")
        out += take
        used.update(take)
    return out


def _rest(scn, area: str, used: set[str]) -> list[str]:
    ids = [b.box_id for b in scn.boxes_by_area[area] if b.box_id not in used]
    used.update(ids)
    return ids


def mock_sorties(scn) -> list[tuple[str, list[tuple[str, list[str]]]]]:
    used: set[str] = set()
    P = lambda a, **k: (a, _pick(scn, a, k, used))  # noqa: E731
    R = lambda a: (a, _rest(scn, a, used))  # noqa: E731
    plan = [
        ("C", [P("S001", MED=2, WAT=3, FOD=2, HYG=2)]),
        ("C", [R("S001")]),
        ("B", [P("S002", MED=1, WAT=1, FOD=1)]),
        ("C", [R("S002")]),
        ("B", [P("S003", MED=1, WAT=1, FOD=1)]),
        ("C", [R("S003")]),
        ("B", [P("S004", MED=1, WAT=1, FOD=1)]),
        ("C", [R("S004")]),
        ("A", [P("S005", MED=1, WAT=1)]),
        ("C", [R("S005")]),
        ("A", [P("S006", MED=1, WAT=1)]),
        ("C", [R("S006")]),
        ("B", [P("S007", MED=1, WAT=1, FOD=1)]),
        ("B", [R("S007")]),
        ("C", [R("S008")]),
        ("C", [R("S011"), R("S009")]),                  # 多点：S011 → S009
        ("C", [R("S010"), R("S013")]),                  # 多点：S010 → S013
        ("A", [P("S012", MED=1, WAT=1)]),
        ("A", [R("S012")]),
        ("B", [R("S014")]),
        ("A", [P("S015", MED=1, WAT=1)]),
        ("A", [R("S015")]),
    ]
    left = set(scn.boxes) - used
    if left:
        raise ValueError(f"替身方案漏箱：{sorted(left)}")
    return plan


def _hard(scn, stops) -> float:
    ds = [scn.boxes[b].hard_deadline_s for _, ids in stops for b in ids if scn.boxes[b].hard_deadline_s]
    return min(ds) if ds else math.inf


def schedule_transport(scn, arcs, plan):
    """各型独立做列表调度：按硬时限、期望时间排序；取最早空闲的运输机与最早充满的电池。"""
    drones = {g: {d.drone_id: 0.0 for d in scn.drones if d.type_id == g} for g in "ABC"}
    batts = {g: {b.battery_id: 0.0 for b in scn.batteries if b.type_id == g} for g in "ABC"}
    order = sorted(plan, key=lambda p: (_hard(scn, p[1]), min(scn.boxes[b].expected_s for _, ids in p[1] for b in ids)))
    out = []
    for g, stops in order:
        d = min(drones[g], key=lambda k: (drones[g][k], k))
        b = min(batts[g], key=lambda k: (batts[g][k], k))
        start = max(drones[g][d], batts[g][b])
        s = evaluate_sortie(scn, arcs, g, stops, start_s=start, drone_id=d, battery_id=b)
        if not s.is_feasible:
            raise ValueError(f"替身架次不可行：{g} {[a for a, _ in stops]} {s.feasible}")
        drones[g][d] = s.return_s
        batts[g][b] = s.return_s + s.charge_s
        out.append(s)
    out.sort(key=lambda s: (s.start_s, s.drone_id))
    for k, s in enumerate(out, 1):
        s.sortie_id = f"Q3-T{k:03d}"
    return out


def _relay_geometry(scn, st: str):
    lon, lat = STATIONS[st]
    dem = scn.dem
    ground = float(dem.value_at(lon, lat))
    rt = scn.relay_type
    z_h = ground + rt.max_hover_agl_m
    o = scn.depot
    path = traverse(dem, o.lon, o.lat, lon, lat)
    h_path = float(path.values(dem).max())
    H = max(h_path + scn.const.cruise_clearance_m, z_h)
    d = geodesic_distance(o.lon, o.lat, lon, lat)
    return float(lon), float(lat), float(ground), float(z_h), float(H), float(d)


def build_relay(scn, st: str, link_ready: float, service_end: float, relay_id: str, module_id: str, rs_id: str):
    rt = scn.relay_type
    o = scn.depot
    lon, lat, ground, z_h, H, d = _relay_geometry(scn, st)
    g, J = scn.const.g, scn.const.kwh_in_joule
    t_up1, t_cr, t_dn1 = (H - o.op_alt_m) / rt.v_climb_ms, d / rt.v_cruise_ms, (H - z_h) / rt.v_descent_ms
    t_up2, t_dn2 = (H - z_h) / rt.v_climb_ms, (H - o.op_alt_m) / rt.v_descent_ms
    t_ready = rt.prep_s + t_up1 + t_cr + t_dn1 + rt.link_setup_s
    start = link_ready - t_ready
    e_up = lambda h: rt.takeoff_mass_kg * g * h / (rt.eta_climb * J)  # noqa: E731
    e_cr = rt.p_cruise_kw * t_cr / 3600
    serv = service_end - link_ready
    E = 0.0
    phases = []
    t = start
    gp, top_o, top_s, hov = (o.lon, o.lat, o.op_alt_m), (o.lon, o.lat, H), (lon, lat, H), (lon, lat, z_h)

    def ph(kind, dt, p0, p1, e, a="O01", b=st):
        nonlocal t, E
        phases.append(Phase(kind, t, t + dt, a, b, *p0, *p1, 0.0, e, 1 - E / rt.energy_kwh,
                            1 - (E + e) / rt.energy_kwh))
        t += dt
        E += e

    ph("prep", rt.prep_s, gp, gp, 0.0)
    ph("climb", t_up1, gp, top_o, e_up(H - o.op_alt_m))
    ph("cruise", t_cr, top_o, top_s, e_cr)
    ph("descent", t_dn1, top_s, hov, 0.0)
    ph("link", rt.link_setup_s, hov, hov, rt.p_service_kw * rt.link_setup_s / 3600, st, st)
    ph("service", serv, hov, hov, rt.p_service_kw * serv / 3600, st, st)
    ph("climb", t_up2, hov, top_s, e_up(H - z_h), st, "O01")
    ph("cruise", t_cr, top_s, top_o, e_cr, st, "O01")
    ph("descent", t_dn2, top_o, gp, 0.0, st, "O01")
    soc = 1 - E / rt.energy_kwh
    ok = {"energy": bool(E <= rt.energy_avail_kwh + 1e-9),
          "hover_agl": bool(z_h - ground <= rt.max_hover_agl_m + 1e-9)}
    return RelaySortie(rs_id, relay_id, module_id, st, lon, lat, ground, z_h, H, start, start + rt.prep_s,
                       link_ready - rt.link_setup_s, link_ready, service_end, t, E, soc,
                       charge_time_s(soc, rt.t_full_s), phases, ok, {"mock": True})


def max_service_s(scn, st: str) -> float:
    rt = scn.relay_type
    o = scn.depot
    _, _, _, z_h, H, d = _relay_geometry(scn, st)
    g, J = scn.const.g, scn.const.kwh_in_joule
    e_fix = (rt.takeoff_mass_kg * g * ((H - o.op_alt_m) + (H - z_h)) / (rt.eta_climb * J)
             + 2 * rt.p_cruise_kw * d / rt.v_cruise_ms / 3600 + rt.p_service_kw * rt.link_setup_s / 3600)
    return (rt.energy_avail_kwh - e_fix) / rt.p_service_kw * 3600


def plan_relays(scn, sorties, gap_merge_s: float = 1800.0):
    """每站把需要中继的运输时段按间隔 ≤ gap_merge_s 聚成簇，每簇用若干中继架次覆盖（中继机固定到站）。"""
    relay_of_station = {"W": "R01", "E": "R02"}
    rt = scn.relay_type
    modules = {m.module_id: 0.0 for m in scn.modules}
    relay_free = {"R01": 0.0, "R02": 0.0}
    out: list[RelaySortie] = []
    for st in ("W", "E"):
        wins = sorted((s.takeoff_s, s.return_s) for s in sorties if set(a.area_id for a in s.stops) & STATION_AREAS[st])
        clusters: list[list[float]] = []
        for a, b in wins:
            if clusters and a <= clusters[-1][1] + gap_merge_s:
                clusters[-1][1] = max(clusters[-1][1], b)
            else:
                clusters.append([a, b])
        cap = max_service_s(scn, st) * 0.95
        rid = relay_of_station[st]
        for a, b in clusters:
            t0 = a
            while t0 < b - 1e-6:
                t1 = min(b, t0 + cap)
                probe = build_relay(scn, st, t0, t1, rid, "", "")
                t_ready = t0 - probe.start_s
                start = max(t0 - t_ready, relay_free[rid])
                m = min(modules, key=lambda k: (modules[k], k))
                start = max(start, modules[m])
                link = start + t_ready
                r = build_relay(scn, st, link, max(t1, link + 60.0), rid, m, "")
                relay_free[rid] = r.return_s + rt.turnaround_s
                modules[m] = r.return_s + r.charge_s
                out.append(r)
                t0 = r.service_end_s
    out.sort(key=lambda r: (r.start_s, r.relay_id))
    for k, r in enumerate(out, 1):
        r.relay_sortie_id = f"Q3-RS{k:03d}"
    return out


def comm_segments(scn, sorties, relays):
    """按阶段生成保障记录：与需中继服务区相关的阶段记为"中继"，引用该站在时段上重叠最多的中继架次。"""
    need = {a: st for st, areas in STATION_AREAS.items() for a in areas}
    segs: list[CommSegment] = []
    for s in sorties:
        for p in s.phases:
            if p.kind in ("prep", "load"):
                continue
            if p.kind == "handover":
                label, areas = f"{p.node_from} 投送", {p.node_from}
            else:
                name = {"climb": "爬升", "cruise": "巡航", "descent": "下降"}[p.kind]
                label = f"{p.node_from}→{p.node_to} {name}"
                areas = {p.node_to} if p.kind in ("cruise", "descent") else {p.node_from}
                if p.kind == "cruise":
                    areas |= {p.node_from}
            st = next((need[a] for a in sorted(areas) if a in need), None)
            if st is None:
                segs.append(CommSegment(s.sortie_id, label, p.t0_s, p.t1_s, "直连", None))
                continue
            cands = [r for r in relays if r.station_id == st]
            ov = [(min(p.t1_s, r.service_end_s) - max(p.t0_s, r.link_ready_s), r) for r in cands]
            best = max(ov, key=lambda x: x[0])[1] if ov else None
            if best is not None and min(p.t1_s, best.service_end_s) - max(p.t0_s, best.link_ready_s) < 0:
                best = min(cands, key=lambda r: abs(r.link_ready_s - p.t0_s))
            segs.append(CommSegment(s.sortie_id, label, p.t0_s, p.t1_s, "中继",
                                    best.relay_sortie_id if best else None))
    return segs


def main() -> Path:
    scn = load_scenario()
    arcs = get_arcs(scn)
    sorties = schedule_transport(scn, arcs, mock_sorties(scn))
    relays = plan_relays(scn, sorties)
    comm = comm_segments(scn, sorties, relays)
    horizon = max([s.return_s for s in sorties] + [r.return_s for r in relays])
    metrics = {"transport_sorties": len(sorties), "relay_sorties": len(relays),
               "transport_energy_kwh": sum(s.energy_kwh for s in sorties),
               "relay_energy_kwh": sum(r.energy_kwh for r in relays), "joint_makespan_s": horizon}
    sol = Solution("Q3", "mock", "问题四开发用替身时刻表（非正式结果）", sorties, metrics,
                   {"mock": True, "created": datetime.now().isoformat(timespec="seconds"),
                    "note": "资源可行，但不保证通信连续；只用于问题四方法开发与测试"}, relays, comm)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "q3_solution_mock.json"
    sol.to_json(path)
    (OUT / "README.md").write_text(
        "# 问题四替身数据（非正式结果）\n\n"
        "`q3_solution_mock.json` 由 `scripts/make_q4_mock.py` 生成，只用于在问题三定稿前开发和测试问题四的方法。\n"
        "运输架次资源可行，中继架次与通信引用关系结构合理，但**不保证通信连续**。\n"
        "本目录下其余文件是在替身数据上运行 `scripts/run_q4.py --q3 results/q4/mock/q3_solution_mock.json "
        "--out results/q4/mock` 的输出，**不得写入正式结论**。\n", encoding="utf-8")
    print(f"替身方案：运输 {len(sorties)} 架次、中继 {len(relays)} 架次，联合完成 {horizon:.0f} s → {path}")
    return path


if __name__ == "__main__":
    main()
