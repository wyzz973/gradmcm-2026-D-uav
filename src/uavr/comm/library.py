"""航段通信可用性的空间库：G01 直连与各中继站接入，在"爬升—巡航—下降—投送"各阶段上的可用区间。

参数化（航段 i→j）：
    climb    在节点 i 上方竖直爬升，参数为海拔 z ∈ [z_i, H_ij]
    cruise   在 H_ij 高度沿经纬度直线巡航，参数为距 i 的水平距离 s ∈ [0, d_ij]
    descent  在节点 j 上方竖直下降，参数为海拔 z ∈ [z_j, H_ij]
    handover 在服务区 j 的作业高度悬停交接，参数为 z = z_j（整段可用或不可用）

竖直段：水平位置固定，最低可见海拔 MVA 是一个数，可用集合有闭式解
    {z ≥ MVA 且 |z − z_o| ≤ √(D_los² − dh²)} ∪ {|z − z_o| ≤ √(D_obs² − dh²)}。
巡航段：按 step（默认 1 m）逐点求 MVA 与三维距离，状态变化处用精确判定二分细化到 1e-4 m。
空间结果与机型无关；换算成时间由 windows 模块完成。同一对节点的往返航段共用一条巡航线（H 相同），
库里只存 i < j 方向，反向用 s' = d − s。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..domain.entities import Scenario
from ..physics.arcs import get_arcs
from .link import LinkSpec, horizontal_m, link_specs, ok_from
from .los import mva_batch, mva_exact

Interval = tuple[float, float]
_EPS = 1e-9


@dataclass(frozen=True)
class Observer:
    """链路的固定端：G01（kind = direct）或中继站（kind = access，另需回传可用）。"""
    key: str
    lon: float
    lat: float
    alt_m: float
    kind: str


def gateway_observer(scn: Scenario) -> Observer:
    return Observer("G01", scn.depot.lon, scn.depot.lat, scn.gateway_alt_m, "direct")


# ---------------------------------------------------------------------------
# 区间工具
# ---------------------------------------------------------------------------
def merge(iv: list[Interval], tol: float = 1e-7) -> list[Interval]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if b < a:
            continue
        if out and a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def clip(iv: list[Interval], lo: float, hi: float) -> list[Interval]:
    return [(max(a, lo), min(b, hi)) for a, b in iv if min(b, hi) >= max(a, lo)]


def complement(iv: list[Interval], lo: float, hi: float, min_len: float = 0.0) -> list[Interval]:
    """[lo, hi] 中不属于 iv 的部分（返回闭区间；长度 ≤ min_len 的碎片丢弃）。"""
    out, cur = [], lo
    for a, b in merge(clip(iv, lo, hi)):
        if a > cur + min_len:
            out.append((cur, a))
        cur = max(cur, b)
    if hi > cur + min_len:
        out.append((cur, hi))
    return out


def intersect(x: list[Interval], y: list[Interval]) -> list[Interval]:
    out, i, j = [], 0, 0
    x, y = merge(x), merge(y)
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if a <= b:
            out.append((a, b))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return out


def contains(iv: list[Interval], a: float, b: float, tol: float = 1e-6) -> bool:
    return any(x <= a + tol and b <= y + tol for x, y in merge(iv))


# ---------------------------------------------------------------------------
# 竖直段（闭式）
# ---------------------------------------------------------------------------
def vertical_available(mva: float, dh: float, z_obs: float, spec: LinkSpec, z_lo: float, z_hi: float) -> list[Interval]:
    """节点上方竖直段 [z_lo, z_hi] 内链路可用的海拔区间。"""
    iv = []
    if dh <= spec.d_obs_m:
        a = math.sqrt(max(spec.d_obs_m ** 2 - dh ** 2, 0.0))
        iv.append((z_obs - a, z_obs + a))
    if dh <= spec.d_los_m:
        a = math.sqrt(max(spec.d_los_m ** 2 - dh ** 2, 0.0))
        lo, hi = max(mva, z_obs - a), z_obs + a
        if hi >= lo:
            iv.append((lo, hi))
    return merge(clip(iv, z_lo, z_hi))


# ---------------------------------------------------------------------------
# 巡航段（采样 + 二分细化）
# ---------------------------------------------------------------------------
def _line_points(lon_a, lat_a, lon_b, lat_b, u):
    return lon_a + u * (lon_b - lon_a), lat_a + u * (lat_b - lat_a)


def _status_batch(scn: Scenario, obs: Observer, spec: LinkSpec, lon, lat, z) -> np.ndarray:
    mva = mva_batch(scn.dem, (obs.lon, obs.lat, obs.alt_m), lon, lat)
    dh = horizontal_m(obs.lon, obs.lat, lon, lat)
    d3 = np.hypot(dh, np.asarray(z, float) - obs.alt_m)
    return ok_from(np.asarray(z, float) >= mva, d3, spec)


def _status_exact(scn: Scenario, obs: Observer, spec: LinkSpec, lon: float, lat: float, z: float) -> bool:
    mva = mva_exact(scn.dem, (obs.lon, obs.lat, obs.alt_m), (lon, lat))
    dh = float(horizontal_m(obs.lon, obs.lat, lon, lat))
    d3 = math.hypot(dh, z - obs.alt_m)
    return bool(ok_from(z >= mva, d3, spec))


def cruise_available(scn: Scenario, obs: Observer, spec: LinkSpec, lon_a, lat_a, lon_b, lat_b, H: float, d: float,
                     step: float = 1.0, tol: float = 1e-4, s_ranges: list[Interval] | None = None) -> list[Interval]:
    """水平巡航线（从 a 到 b，长 d 米，海拔 H）上链路可用的距离区间 [s0, s1]（距 a）。

    s_ranges 给定时只在这些子区间内计算（其余视为"未计算"，不出现在结果里）。
    """
    ranges = s_ranges if s_ranges is not None else [(0.0, d)]
    out: list[Interval] = []
    for r0, r1 in ranges:
        if r1 - r0 <= 0:
            continue
        n = max(int(math.ceil((r1 - r0) / step)), 1)
        s = np.linspace(r0, r1, n + 1)
        u = s / d if d > 0 else np.zeros_like(s)
        lon, lat = _line_points(lon_a, lat_a, lon_b, lat_b, u)
        st = _status_batch(scn, obs, spec, lon, lat, np.full_like(s, H))
        # 相邻采样点状态变化处二分细化边界
        edges = []
        for k in np.nonzero(st[1:] != st[:-1])[0]:
            lo, hi, st_lo = float(s[k]), float(s[k + 1]), bool(st[k])
            while hi - lo > tol:
                mid = 0.5 * (lo + hi)
                lm, am = _line_points(lon_a, lat_a, lon_b, lat_b, mid / d)
                if _status_exact(scn, obs, spec, lm, am, H) == st_lo:
                    lo = mid
                else:
                    hi = mid
            edges.append((k, 0.5 * (lo + hi)))
        # 由采样状态和细化边界拼出可用区间
        cur_on = bool(st[0])
        start = float(s[0])
        for _, e in edges:
            if cur_on:
                out.append((start, e))
            cur_on = not cur_on
            start = e
        if cur_on:
            out.append((start, float(s[-1])))
    return merge(out)


# ---------------------------------------------------------------------------
# 空间库
# ---------------------------------------------------------------------------
@dataclass
class ObserverLib:
    """一个固定端（G01 或某中继站）对全部节点与巡航线的可用性。"""
    obs: Observer
    node_mva: dict[str, float] = field(default_factory=dict)
    node_dh: dict[str, float] = field(default_factory=dict)
    lines: dict[str, list[Interval]] = field(default_factory=dict)    # "a|b"（a < b）→ 可用的 s 区间（距 a）
    backhaul_ok: bool = True

    def to_dict(self) -> dict:
        return {"obs": self.obs.__dict__, "node_mva": self.node_mva, "node_dh": self.node_dh,
                "lines": {k: [list(x) for x in v] for k, v in self.lines.items()}, "backhaul_ok": self.backhaul_ok}

    @staticmethod
    def from_dict(d: dict) -> ObserverLib:
        return ObserverLib(Observer(**d["obs"]), d["node_mva"], d["node_dh"],
                           {k: [tuple(x) for x in v] for k, v in d["lines"].items()}, d.get("backhaul_ok", True))


def line_key(a: str, b: str) -> tuple[str, bool]:
    """巡航线键（字典序小的节点在前）与是否反向。"""
    return (f"{a}|{b}", False) if a < b else (f"{b}|{a}", True)


def build_observer_lib(scn: Scenario, obs: Observer, step: float = 1.0, lines: list[tuple[str, str]] | None = None,
                       s_ranges: dict[str, list[Interval]] | None = None) -> ObserverLib:
    spec = link_specs(scn)[obs.kind]
    arcs = get_arcs(scn)
    ids = [scn.depot_id] + scn.area_ids
    lib = ObserverLib(obs)
    for n in ids:
        nd = scn.nodes[n]
        lib.node_mva[n] = mva_exact(scn.dem, (obs.lon, obs.lat, obs.alt_m), (nd.lon, nd.lat))
        lib.node_dh[n] = float(horizontal_m(obs.lon, obs.lat, nd.lon, nd.lat))
    pairs = lines if lines is not None else [(a, b) for a in ids for b in ids if a < b]
    for a, b in pairs:
        arc = arcs[(a, b)]
        na, nb = scn.nodes[a], scn.nodes[b]
        key = f"{a}|{b}"
        rng = None if s_ranges is None else s_ranges.get(key, [])
        if rng is not None and not rng:
            lib.lines[key] = []
            continue
        lib.lines[key] = cruise_available(scn, obs, spec, na.lon, na.lat, nb.lon, nb.lat, arc.cruise_alt_m, arc.d_m,
                                          step=step, s_ranges=rng)
    return lib


class CommLibrary:
    """G01 直连库 + 若干中继站接入库；负责按航段、阶段给出可用 / 盲区区间。"""

    def __init__(self, scn: Scenario, g01: ObserverLib, stations: dict[str, ObserverLib] | None = None,
                 station_info: dict[str, dict] | None = None):
        self.scn = scn
        self.g01 = g01
        self.stations = stations or {}
        self.station_info = station_info or {}
        self.arcs = get_arcs(scn)
        self.specs = link_specs(scn)
        self._cache: dict = {}

    # ---- 基本查询 ----
    def _vertical(self, lib: ObserverLib, node: str, z_lo: float, z_hi: float) -> list[Interval]:
        spec = self.specs[lib.obs.kind]
        return vertical_available(lib.node_mva[node], lib.node_dh[node], lib.obs.alt_m, spec, z_lo, z_hi)

    def _cruise(self, lib: ObserverLib, a: str, b: str) -> list[Interval]:
        key, rev = line_key(a, b)
        iv = lib.lines[key]
        if not rev:
            return list(iv)
        d = self.arcs[(a, b)].d_m
        return merge([(d - y, d - x) for x, y in iv])

    def available(self, who: str, a: str, b: str, phase: str) -> list[Interval]:
        """航段 a→b 的某阶段上，who（"G01" 或站号）链路可用的区间（阶段自身的参数）。

        中继站还要求回传可用（站点属性）；不可用时返回空。
        """
        ck = (who, a, b, phase)
        if ck in self._cache:
            return self._cache[ck]
        lib = self.g01 if who == "G01" else self.stations[who]
        if who != "G01" and not lib.backhaul_ok:
            res: list[Interval] = []
        else:
            arc = self.arcs[(a, b)]
            if phase == "climb":
                res = self._vertical(lib, a, arc.z_from_m, arc.cruise_alt_m)
            elif phase == "cruise":
                res = self._cruise(lib, a, b)
            elif phase == "descent":
                res = self._vertical(lib, b, arc.z_to_m, arc.cruise_alt_m)
            elif phase == "handover":
                z = arc.z_to_m
                res = [(z, z)] if self._vertical(lib, b, z, z) else []
            else:
                raise ValueError(phase)
        self._cache[ck] = res
        return res

    def phase_range(self, a: str, b: str, phase: str) -> Interval:
        arc = self.arcs[(a, b)]
        if phase == "climb":
            return arc.z_from_m, arc.cruise_alt_m
        if phase == "cruise":
            return 0.0, arc.d_m
        if phase == "descent":
            return arc.z_to_m, arc.cruise_alt_m
        return arc.z_to_m, arc.z_to_m

    def direct_blind(self, a: str, b: str, phase: str) -> list[Interval]:
        """直连不可用的区间（该阶段的参数）；投送阶段返回 [(z, z)] 或 []。"""
        lo, hi = self.phase_range(a, b, phase)
        av = self.available("G01", a, b, phase)
        if phase == "handover":
            return [] if av else [(lo, hi)]
        return complement(av, lo, hi, min_len=1e-6)

    # ---- 保存 / 读取 ----
    def to_json(self, path: Path) -> None:
        d = {"g01": self.g01.to_dict(), "stations": {k: v.to_dict() for k, v in self.stations.items()},
             "station_info": self.station_info}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def from_json(scn: Scenario, path: Path) -> CommLibrary:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return CommLibrary(scn, ObserverLib.from_dict(d["g01"]),
                           {k: ObserverLib.from_dict(v) for k, v in d["stations"].items()}, d.get("station_info", {}))

    def add_station(self, lib: ObserverLib, info: dict | None = None) -> None:
        self.stations[lib.obs.key] = lib
        if info is not None:
            self.station_info[lib.obs.key] = info
        self._cache = {k: v for k, v in self._cache.items() if k[0] != lib.obs.key}
