"""问题三的公共模型：在问题二的类级模板之上，加入通信盲区与中继站。

- 运输模板的盲区子窗由通信库 `uavr.comm.template_windows` 给出（相对架次开始，含两端外扩）；
- "覆盖组"：把按时间排列的盲区子窗贪心合并，只要站点集合的交集非空就并入同一组，交集变空时另起一组。
  同一组由一个中继架次整段保障（该架次的站点须在交集内，且服务时段包含整组）；不同组之间允许换由另一架中继保障
  （切换不耗时，口径 H10）。对一个时间序列，贪心取最长前缀交集得到的组数最少；
- 中继站：通信库入选的 W、E、N；中继到站、回程时间与固定能耗来自 `uavr.comm.relay_profile`。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from ...comm import get_library, relay_profile, select_stations, template_windows
from ..q2.model import Q2Instance, Template


@dataclass(frozen=True)
class CoverGroup:
    t0: float
    t1: float
    stations: frozenset[str]
    phases: tuple[str, ...]


@dataclass
class StationInfo:
    station_id: str
    station: object
    t_ready: float        # 开始 → 建链完成
    t_back: float         # 服务结束 → 落地
    e_fix: float          # 往返 + 建链能耗（kWh）
    max_service: float    # 最长服务时长（s）
    p_service: float      # 悬停 + 通信功率（kW）


@dataclass
class Q3Instance:
    q2: Q2Instance
    stations: dict[str, StationInfo]
    lib: object
    relay_ids: list[str]
    module_ids: list[str]
    turnaround_s: float
    relay_e_avail: float
    _gcache: dict = field(default_factory=dict, repr=False)

    @property
    def scn(self):
        return self.q2.scn

    def groups(self, tpl: Template) -> list[CoverGroup] | None:
        """模板的覆盖组；若某盲区子窗没有任何站可覆盖，返回 None（该模板在问题三中不可用）。"""
        key = tpl.key()
        if key in self._gcache:
            return self._gcache[key]
        route = [self.q2.areas[a] for a in tpl.route]
        ws = template_windows(self.scn, tpl.type_id, route, [sum(ld) for ld in tpl.loads],
                              stations=list(self.stations), lib=self.lib)
        ws = sorted(ws, key=lambda w: w.t0)
        out: list[CoverGroup] | None = []
        cur = None
        for w in ws:
            st = frozenset(w.stations)
            if not st:
                out = None
                break
            if cur is None:
                cur = [w.t0, w.t1, st, [w.phase]]
                continue
            inter = cur[2] & st
            if inter:
                cur = [cur[0], max(cur[1], w.t1), inter, cur[3] + [w.phase]]
            else:
                out.append(CoverGroup(cur[0], cur[1], cur[2], tuple(dict.fromkeys(cur[3]))))
                cur = [w.t0, w.t1, st, [w.phase]]
        if out is not None and cur is not None:
            out.append(CoverGroup(cur[0], cur[1], cur[2], tuple(dict.fromkeys(cur[3]))))
        self._gcache[key] = out
        return out

    def feasible(self, tpl: Template) -> bool:
        return tpl.feasible and self.groups(tpl) is not None


def build_q3_instance(q2: Q2Instance) -> Q3Instance:
    scn = q2.scn
    lib = get_library(scn)
    sts = {}
    for st in select_stations():
        p = relay_profile(scn, st)
        sts[st.station_id] = StationInfo(st.station_id, st, float(p.t_ready_s), float(p.t_back_s), float(p.e_fix_kwh),
                                         float(p.max_service_s), float(p.p_service_kw))
    rt = scn.relay_type
    return Q3Instance(q2, sts, lib, [r.relay_id for r in scn.relays], [m.module_id for m in scn.modules],
                      float(rt.turnaround_s), float(rt.energy_avail_kwh))


def ceil_i(x: float) -> int:
    return int(math.ceil(x - 1e-9))


def floor_i(x: float) -> int:
    return int(math.floor(x + 1e-9))
