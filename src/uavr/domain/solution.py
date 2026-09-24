"""解的数据结构（四问通用）与 JSON 序列化。

层次：Solution → Sortie（架次）→ Stop（投送站）/ Leg（航段）/ Phase（时间线阶段）。
Phase 是出图与通信判定的基础：每个阶段给出起止时刻、起止三维位置、载荷、能耗、SOC，
阶段内位置按线性插值（竖直爬升/水平巡航/竖直下降均为直线运动）。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class Phase:
    kind: str                  # prep | load | climb | cruise | descent | handover（中继另有 link | service）
    t0_s: float
    t1_s: float
    node_from: str
    node_to: str
    lon0: float
    lat0: float
    alt0_m: float
    lon1: float
    lat1: float
    alt1_m: float
    payload_kg: float          # 阶段开始时的载荷
    energy_kwh: float          # 本阶段能耗
    soc0: float
    soc1: float


@dataclass
class Leg:
    frm: str
    to: str
    payload_kg: float
    d_m: float
    cruise_alt_m: float
    climb_m: float
    descent_m: float
    t_climb_s: float
    t_cruise_s: float
    t_descent_s: float
    t_s: float
    e_hor_kwh: float
    e_up_kwh: float
    e_kwh: float


@dataclass
class Stop:
    area_id: str
    box_ids: list[str]
    n_boxes: int
    weight_kg: float
    volume_m3: float
    arrive_s: float
    handover_s: float
    done_s: float              # 交接结束 = 本站货箱交付完成时刻（口径 §3.7）


@dataclass
class Sortie:
    sortie_id: str
    type_id: str
    start_s: float
    takeoff_s: float
    return_s: float
    duration_s: float          # 往返时间（含准备、装载、交接）
    weight_kg: float
    volume_m3: float
    n_boxes: int
    energy_kwh: float
    soc_end: float
    charge_s: float            # 返回后电池充满所需时间
    stops: list[Stop]
    legs: list[Leg]
    phases: list[Phase]
    feasible: dict[str, bool]
    drone_id: str | None = None
    battery_id: str | None = None
    tags: dict = field(default_factory=dict)

    @property
    def route(self) -> list[str]:
        return [self.legs[0].frm] + [leg.to for leg in self.legs]

    @property
    def is_feasible(self) -> bool:
        return all(self.feasible.values())


@dataclass
class Solution:
    question: str              # "Q1" … "Q4"
    plan_id: str               # 方案标识，如 "mixed_lex"
    description: str
    sorties: list[Sortie]
    metrics: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ---------- 表格视图（供导出与出图） ----------
    def sorties_frame(self) -> pd.DataFrame:
        rows = []
        for s in self.sorties:
            rows.append({
                "sortie_id": s.sortie_id, "type_id": s.type_id, "drone_id": s.drone_id, "battery_id": s.battery_id,
                "route": "→".join(s.route), "areas": ",".join(st.area_id for st in s.stops),
                "n_boxes": s.n_boxes, "weight_kg": s.weight_kg, "volume_m3": s.volume_m3,
                "start_s": s.start_s, "takeoff_s": s.takeoff_s, "return_s": s.return_s, "duration_s": s.duration_s,
                "energy_kwh": s.energy_kwh, "soc_end": s.soc_end, "charge_s": s.charge_s,
                "box_ids": ",".join(b for st in s.stops for b in st.box_ids),
                **{f"tag_{k}": v for k, v in s.tags.items()},
            })
        return pd.DataFrame(rows)

    def deliveries_frame(self) -> pd.DataFrame:
        rows = [{"box_id": b, "sortie_id": s.sortie_id, "area_id": st.area_id, "done_s": st.done_s}
                for s in self.sorties for st in s.stops for b in st.box_ids]
        return pd.DataFrame(rows)

    def phases_frame(self) -> pd.DataFrame:
        rows = [{"sortie_id": s.sortie_id, "type_id": s.type_id, "drone_id": s.drone_id, **asdict(p)}
                for s in self.sorties for p in s.phases]
        return pd.DataFrame(rows)

    # ---------- 序列化 ----------
    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def from_json(path: Path) -> Solution:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        sorties = []
        for s in d["sorties"]:
            s = dict(s)
            s["stops"] = [Stop(**x) for x in s["stops"]]
            s["legs"] = [Leg(**x) for x in s["legs"]]
            s["phases"] = [Phase(**x) for x in s["phases"]]
            sorties.append(Sortie(**s))
        return Solution(d["question"], d["plan_id"], d["description"], sorties, d.get("metrics", {}),
                        d.get("meta", {}))
