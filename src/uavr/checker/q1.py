"""问题一结果校验器（独立重算）。

输入：解 JSON（或导出的提交 xlsx）+ data/processed 中的规范数据 + DEM。
用 reference.py 的独立实现重算每个架次的质量、体积、能耗、时长与返航 SOC，逐项核对：
  C1 每个货箱恰好安排一次        C2 每架次只服务一个服务区且箱属于该区
  C3 机型有效                    C4 质量 ≤ 最大载货质量        C5 体积 ≤ 可用装载体积
  C6 能耗 ≤ (1−ρ)·E_use（返航 SOC ≥ ρ）
  C7 报告值与重算值一致（质量、体积、能耗、往返时间、返航 SOC）
  C8 汇总指标与逐架次之和一致      C9 航段几何（巡航海拔）两套实现一致
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..config import get_paths, load_config
from ..domain.solution import Solution
from ..geo.dem import load_dem
from . import reference as R


@dataclass
class CheckReport:
    title: str
    items: list[dict] = field(default_factory=list)
    table: pd.DataFrame | None = None

    def add(self, cid: str, item: str, ok: bool, detail: str = "") -> None:
        self.items.append({"id": cid, "item": item, "status": "PASS" if ok else "FAIL", "detail": detail})

    @property
    def passed(self) -> bool:
        return all(i["status"] == "PASS" for i in self.items)

    def to_markdown(self) -> str:
        lines = [f"# {self.title}", "", f"总体结论：**{'全部通过' if self.passed else '存在不通过项'}**", "",
                 "| 编号 | 检查项 | 结论 | 说明 |", "|---|---|---|---|"]
        for i in self.items:
            lines.append(f"| {i['id']} | {i['item']} | {i['status']} | {i['detail']} |")
        if self.table is not None:
            lines += ["", "## 逐架次重算", "", self.table.to_markdown(index=False, floatfmt=".4f")]
        return "\n".join(lines) + "\n"

    def save(self, out_dir: Path, stem: str) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{stem}.md").write_text(self.to_markdown(), encoding="utf-8")
        (out_dir / f"{stem}.json").write_text(json.dumps({"title": self.title, "passed": self.passed,
                                                           "items": self.items}, ensure_ascii=False, indent=1),
                                              encoding="utf-8")


def _load_processed():
    p = get_paths().processed
    nodes = pd.read_csv(p / "nodes.csv", encoding="utf-8-sig")
    boxes = pd.read_csv(p / "boxes.csv", encoding="utf-8-sig").set_index("box_id")
    types = pd.read_csv(p / "drone_types.csv", encoding="utf-8-sig").set_index("type_id")
    return nodes, boxes, types


def check_q1(sol: Solution, rho: float | None = None) -> CheckReport:
    tol = load_config()["tolerance"]
    nodes_df, boxes, types = _load_processed()
    nodes = R.as_node_dict(nodes_df)
    dem = load_dem()
    depot = nodes_df.loc[nodes_df.kind == "depot", "node_id"].item()
    rep = CheckReport(f"问题一结果校验：{sol.plan_id}")

    # C1 覆盖
    ids = [b for s in sol.sorties for st in s.stops for b in st.box_ids]
    dup = sorted({b for b in ids if ids.count(b) > 1})
    miss = sorted(set(boxes.index) - set(ids))
    extra = sorted(set(ids) - set(boxes.index))
    rep.add("C1", "每个货箱恰好安排一次", not dup and not miss and not extra,
            f"共 {len(ids)} 箱；重复 {dup}；遗漏 {miss}；未知 {extra}" if (dup or miss or extra) else "80/80 箱")

    geo_cache: dict = {}
    rows, bad2, bad3, bad4, bad5, bad6, bad7 = [], [], [], [], [], [], []
    for s in sol.sorties:
        if len(s.stops) != 1:
            bad2.append(s.sortie_id)
            continue
        st = s.stops[0]
        if any(boxes.loc[b, "area_id"] != st.area_id for b in st.box_ids):
            bad2.append(s.sortie_id)
        if s.type_id not in types.index:
            bad3.append(s.sortie_id)
            continue
        t = R.type_dict(types.loc[s.type_id])
        r_rho = t["rho"] if rho is None else rho
        w = float(boxes.loc[st.box_ids, "weight_kg"].sum())
        v = float(boxes.loc[st.box_ids, "volume_m3"].sum())
        for key in [(depot, st.area_id), (st.area_id, depot)]:
            if key not in geo_cache:
                geo_cache[key] = R.arc_geometry(dem, nodes[key[0]], nodes[key[1]])
        m = R.sortie_metrics(t, [geo_cache[(depot, st.area_id)], geo_cache[(st.area_id, depot)]], [(w, len(st.box_ids))])
        if w > t["Q"] + tol["weight_kg"]:
            bad4.append(s.sortie_id)
        if v > t["V"] + tol["volume_m3"]:
            bad5.append(s.sortie_id)
        if m["energy"] > (1 - r_rho) * t["E"] + tol["energy_kwh"] * 1e-3:
            bad6.append(s.sortie_id)
        diffs = {"weight": abs(w - s.weight_kg), "volume": abs(v - s.volume_m3), "energy": abs(m["energy"] - s.energy_kwh),
                 "duration": abs(m["duration"] - s.duration_s), "soc": abs(m["soc"] - s.soc_end)}
        if (diffs["weight"] > 1e-9 or diffs["volume"] > 1e-9 or diffs["energy"] > 1e-9 or diffs["duration"] > 1e-6
                or diffs["soc"] > 1e-9):
            bad7.append(f"{s.sortie_id}{diffs}")
        rows.append({"sortie_id": s.sortie_id, "area": st.area_id, "type": s.type_id, "n": len(st.box_ids),
                     "weight_kg": w, "volume_m3": v, "energy_kwh": m["energy"], "duration_s": m["duration"],
                     "soc_end_pct": 100 * m["soc"], "reported_energy": s.energy_kwh,
                     "max_abs_diff": max(diffs.values())})
    rep.add("C2", "每架次只服务一个服务区，且货箱属于该区", not bad2, f"不符合：{bad2}" if bad2 else "")
    rep.add("C3", "机型有效（A/B/C）", not bad3, f"不符合：{bad3}" if bad3 else "")
    rep.add("C4", "架次质量 ≤ 最大载货质量", not bad4, f"超重：{bad4}" if bad4 else "")
    rep.add("C5", "架次体积 ≤ 可用装载体积", not bad5, f"超容积：{bad5}" if bad5 else "")
    rep.add("C6", "往返能耗 ≤ (1−ρ)·可用能量（返航 SOC ≥ ρ）", not bad6, f"超限：{bad6}" if bad6 else "")
    rep.add("C7", "报告的质量、体积、能耗、往返时间、返航 SOC 与独立重算一致", not bad7,
            "；".join(bad7[:5]) if bad7 else "最大绝对偏差 < 1e-9（时间 < 1e-6 s）")
    tab = pd.DataFrame(rows)
    rep.table = tab

    m = sol.metrics
    ok8 = (m.get("sorties") == len(sol.sorties) and abs(m.get("energy_kwh", 0) - tab.energy_kwh.sum()) < 1e-6
           and abs(m.get("time_s", 0) - tab.duration_s.sum()) < 1e-3)
    rep.add("C8", "汇总指标（架次、总能耗、累计作业时间）与逐架次之和一致", ok8,
            f"{len(sol.sorties)} 架次，{tab.energy_kwh.sum():.4f} kWh，{tab.duration_s.sum() / 3600:.4f} h")

    bad9 = []
    for s in sol.sorties:
        for leg in s.legs:
            ref = geo_cache.get((leg.frm, leg.to)) or R.arc_geometry(dem, nodes[leg.frm], nodes[leg.to])
            if abs(ref["H"] - leg.cruise_alt_m) > 1e-9 or abs(ref["d"] - leg.d_m) > 1e-6:
                bad9.append(f"{leg.frm}->{leg.to}")
    rep.add("C9", "航段巡航海拔与水平距离：两套独立实现一致", not bad9, f"不一致：{sorted(set(bad9))}" if bad9 else
            "网格线交点法与 Amanatides–Woo 穿越结果相同")
    return rep


def check_q1_xlsx(xlsx: Path, sol: Solution) -> CheckReport:
    """核对导出的提交表与解 JSON 一致（箱号列表、数值按导出精度）。"""
    rep = CheckReport(f"问题一提交表核对：{xlsx.name}")
    df = pd.read_excel(xlsx, sheet_name="Q1_单点组批")
    by_id = {s.sortie_id: s for s in sol.sorties}
    rep.add("X1", "提交表架次数与解一致", len(df) == len(sol.sorties), f"表 {len(df)} / 解 {len(sol.sorties)}")
    bad = []
    for r in df.itertuples(index=False):
        sid, area, typ, lst, w, v, t, e, soc = r
        s = by_id.get(sid)
        if s is None:
            bad.append(f"{sid} 不存在")
            continue
        ids = [x.strip() for x in str(lst).split(",")]
        if (area != s.stops[0].area_id or typ != s.type_id or ids != s.stops[0].box_ids
                or abs(w - s.weight_kg) > 1e-6 or abs(v - s.volume_m3) > 5e-4 or abs(t - s.duration_s) > 0.051
                or abs(e - s.energy_kwh) > 5.1e-5 or abs(soc - 100 * s.soc_end) > 0.051):
            bad.append(sid)
    rep.add("X2", "逐行内容（服务区、机型、箱号、质量、体积、往返时间、能耗、SOC）与解一致", not bad, f"不一致：{bad}" if bad else "")
    return rep
