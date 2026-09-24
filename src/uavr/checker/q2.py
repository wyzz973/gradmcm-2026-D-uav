"""问题二（及问题三运输部分）结果校验器：只读"规范数据 + 解 JSON"，用 reference.py 的独立实现重算。

  T1 每个货箱恰好交付一次，且交付到所属服务区        T2 机型有效，无人机、电池编号存在且与机型匹配
  T3 架次质量 ≤ 最大载货质量                       T4 架次体积 ≤ 可用装载体积
  T5 架次能耗 ≤ (1−ρ)·E（返航 SOC ≥ ρ）            T6 报告的能耗、往返时间、各站交付时刻、返航 SOC 与独立重算一致
  T7 同一无人机的架次时间不重叠                     T8 同一电池：再次使用前已按两阶段模型充满
  T9 同时在用的无人机、电池数不超过库存（由 T7、T8 与编号有效性蕴含，另行统计峰值）
  T10 硬时限：医疗箱不晚于期望送达时间，首批箱不晚于首批截止时间
  T11 汇总指标（架次、总能耗、完成时间、加权延误）与逐项重算一致
"""
from __future__ import annotations

import pandas as pd

from ..config import load_config
from ..domain.solution import Solution
from ..geo.dem import load_dem
from . import reference as R
from .q1 import CheckReport, _load_processed


def _stop_times(t: dict, route_geo: list[dict], stops: list[tuple[float, int]], start: float) -> tuple[list[float], dict]:
    """独立重算各站交付完成时刻（口径 §3.4、§3.7）。"""
    n = sum(k for _, k in stops)
    T = start + t["prep"] + t["load"] * n
    done = []
    for k, geo in enumerate(route_geo):
        T += R.leg_time(t, geo)
        if k < len(stops):
            T += t["hb"] + t["hx"] * stops[k][1]
            done.append(T)
    return done, R.sortie_metrics(t, route_geo, stops)


def check_q2(sol: Solution, question: str = "问题二") -> CheckReport:
    tol = load_config()["tolerance"]
    nodes_df, boxes, types = _load_processed()
    nodes = R.as_node_dict(nodes_df)
    dem = load_dem()
    p = __import__("uavr.config", fromlist=["get_paths"]).get_paths().processed
    drones = pd.read_csv(p / "drones.csv", encoding="utf-8-sig").set_index("drone_id")
    batts = pd.read_csv(p / "batteries.csv", encoding="utf-8-sig").set_index("battery_id")
    rep = CheckReport(f"{question}结果校验：{sol.plan_id}")
    geo: dict = {}

    def g(i, j):
        if (i, j) not in geo:
            geo[(i, j)] = R.arc_geometry(dem, nodes[i], nodes[j])
        return geo[(i, j)]

    # T1
    ids = [(b, st.area_id) for s in sol.sorties for st in s.stops for b in st.box_ids]
    seen = [b for b, _ in ids]
    dup = sorted({b for b in seen if seen.count(b) > 1})
    miss = sorted(set(boxes.index) - set(seen))
    wrong = sorted(b for b, a in ids if b in boxes.index and boxes.loc[b, "area_id"] != a)
    rep.add("T1", "每个货箱恰好交付一次，且交付到所属服务区", not (dup or miss or wrong),
            f"重复 {dup}；遗漏 {miss}；错区 {wrong}" if (dup or miss or wrong) else f"{len(seen)}/{len(boxes)} 箱")
    bad2, bad3, bad4, bad5, bad6 = [], [], [], [], []
    rows, deliver = [], {}
    for s in sol.sorties:
        ok_t = s.type_id in types.index
        if not ok_t or s.drone_id not in drones.index or s.battery_id not in batts.index \
                or drones.loc[s.drone_id, "type_id"] != s.type_id or batts.loc[s.battery_id, "type_id"] != s.type_id:
            bad2.append(s.sortie_id)
            continue
        t = R.type_dict(types.loc[s.type_id])
        route = [s.legs[0].frm] + [st.area_id for st in s.stops] + [s.legs[-1].to]
        rg = [g(route[k], route[k + 1]) for k in range(len(route) - 1)]
        loads = [(float(boxes.loc[st.box_ids, "weight_kg"].sum()), len(st.box_ids)) for st in s.stops]
        w = sum(x for x, _ in loads)
        v = float(sum(boxes.loc[st.box_ids, "volume_m3"].sum() for st in s.stops))
        done, mm = _stop_times(t, rg, loads, s.start_s)
        if w > t["Q"] + tol["weight_kg"]:
            bad3.append(s.sortie_id)
        if v > t["V"] + tol["volume_m3"]:
            bad4.append(s.sortie_id)
        if mm["energy"] > (1 - t["rho"]) * t["E"] + 1e-9:
            bad5.append(s.sortie_id)
        dd = max([abs(a - b.done_s) for a, b in zip(done, s.stops, strict=True)] + [0.0])
        diffs = {"energy": abs(mm["energy"] - s.energy_kwh), "duration": abs(mm["duration"] - s.duration_s),
                 "return": abs(s.start_s + mm["duration"] - s.return_s), "done": dd, "soc": abs(mm["soc"] - s.soc_end)}
        if diffs["energy"] > 1e-9 or diffs["duration"] > 1e-6 or diffs["return"] > 1e-6 or dd > 1e-6 or diffs["soc"] > 1e-9:
            bad6.append(f"{s.sortie_id}{diffs}")
        for st, tdone in zip(s.stops, done, strict=True):
            for b in st.box_ids:
                deliver[b] = tdone
        rows.append({"sortie_id": s.sortie_id, "type": s.type_id, "drone": s.drone_id, "battery": s.battery_id,
                     "route": "→".join(route), "start_s": s.start_s, "return_s": s.start_s + mm["duration"],
                     "energy_kwh": mm["energy"], "soc_end_pct": 100 * mm["soc"], "charge_s": mm["charge"],
                     "weight_kg": w, "volume_m3": v})
    rep.add("T2", "机型有效，无人机与电池编号存在且与机型一致", not bad2, f"不符合：{bad2}" if bad2 else "")
    rep.add("T3", "架次质量 ≤ 最大载货质量", not bad3, f"超重：{bad3}" if bad3 else "")
    rep.add("T4", "架次体积 ≤ 可用装载体积", not bad4, f"超容积：{bad4}" if bad4 else "")
    rep.add("T5", "架次能耗 ≤ (1−ρ)·E（返航 SOC ≥ ρ）", not bad5, f"超限：{bad5}" if bad5 else "")
    rep.add("T6", "报告的能耗、往返时间、各站交付时刻、返航 SOC 与独立重算一致", not bad6,
            "；".join(bad6[:4]) if bad6 else "能耗、SOC 偏差 < 1e-9，时间偏差 < 1e-6 s")
    tab = pd.DataFrame(rows)
    # T7、T8
    bad7, bad8 = [], []
    if len(tab):
        for d, grp in tab.sort_values("start_s").groupby("drone"):
            prev = None
            for r in grp.itertuples():
                if prev is not None and r.start_s < prev.return_s - tol["time_s"] * 1e-3:
                    bad7.append(f"{d}:{prev.sortie_id}/{r.sortie_id}")
                prev = r
        for b, grp in tab.sort_values("start_s").groupby("battery"):
            prev = None
            for r in grp.itertuples():
                if prev is not None and r.start_s < prev.return_s + prev.charge_s - tol["time_s"] * 1e-3:
                    bad8.append(f"{b}:{prev.sortie_id}/{r.sortie_id}")
                prev = r
    rep.add("T7", "同一无人机的架次时间不重叠", not bad7, f"冲突：{bad7}" if bad7 else "")
    rep.add("T8", "同一电池再次使用前已充满（两阶段充电模型）", not bad8, f"冲突：{bad8}" if bad8 else "")
    peaks = {}
    if len(tab):
        for g_, grp in tab.groupby("type"):
            ev = sorted([(x, 1) for x in grp.start_s] + [(x, -1) for x in grp.return_s], key=lambda z: (z[0], z[1]))
            cur = pk = 0
            for _, dlt in ev:
                cur += dlt
                pk = max(pk, cur)
            ev = sorted([(x, 1) for x in grp.start_s] + [(x + c, -1) for x, c in zip(grp.return_s, grp.charge_s, strict=True)],
                        key=lambda z: (z[0], z[1]))
            cur = pb = 0
            for _, dlt in ev:
                cur += dlt
                pb = max(pb, cur)
            peaks[g_] = (pk, int(types.loc[g_, "n_drones"]), pb, int(types.loc[g_, "n_batteries"]),
                         grp.drone.nunique(), grp.battery.nunique())
    ok9 = all(a <= b and c <= d for a, b, c, d, _, _ in peaks.values())
    rep.add("T9", "同时在用的无人机、电池数不超过库存", ok9,
            "；".join(f"{k}：无人机峰值 {a}/{b}、电池峰值 {c}/{d}（使用 {e} 架、{f} 块）"
                     for k, (a, b, c, d, e, f) in sorted(peaks.items())))
    bad10 = []
    for b, r in boxes.iterrows():
        t_b = deliver.get(b)
        if t_b is None:
            continue
        if pd.notna(r.hard_deadline_s) and t_b > float(r.hard_deadline_s) + tol["time_s"]:
            bad10.append(f"{b}（{t_b:.1f} > {r.hard_deadline_s:.0f}）")
    rep.add("T10", "硬时限：医疗箱 ≤ 期望送达时间，首批箱 ≤ 首批截止时间", not bad10,
            "；".join(bad10[:6]) if bad10 else f"{int(boxes.hard_deadline_s.notna().sum())} 个硬时限箱全部满足")
    tard = sum(float(r.priority) * max(0.0, deliver[b] - float(r.expected_s)) for b, r in boxes.iterrows() if b in deliver)
    mk = float(tab.return_s.max()) if len(tab) else 0.0
    m = sol.metrics
    # 问题三的汇总指标含中继部分，这里只核对运输部分（transport_* 字段）
    m_s = m.get("transport_sorties", m.get("sorties"))
    m_e = m.get("transport_energy_kwh", m.get("energy_kwh", 0))
    m_c = m.get("transport_makespan_s", m.get("makespan_s", 0))
    ok11 = (m_s == len(sol.sorties) and abs(m_e - tab.energy_kwh.sum()) < 1e-6
            and abs(m_c - mk) < 1e-3 and abs(m.get("tardiness", 0) - tard) < 1e-3)
    rep.add("T11", "汇总指标（架次、总能耗、完成时间、加权延误）与逐项重算一致", ok11,
            f"{len(sol.sorties)} 架次，{tab.energy_kwh.sum():.4f} kWh，完成 {mk:.1f} s，加权延误 {tard:.1f}")
    rep.table = tab
    return rep
