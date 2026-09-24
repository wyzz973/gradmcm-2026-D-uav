"""运输架次的通信窗口（口径 §6.4–6.5）。

- template_windows：架次模板（开始时刻取 0）上需要通信的阶段里，直连不可用的"盲区子窗"，以及每个子窗
  在整个时段内都能提供中继的站点集合。按口径 §6.5，盲区在空间上两端各外扩一个规划步长
  （水平 5 m、竖直 1 m，偏保守）；覆盖集合变化处切分子窗。结果带缓存，调度器可反复调用。
- sortie_comm_status：给定已排定的运输架次与中继架次，逐阶段生成保障记录（直连优先；中继时尽量保持同一
  中继；都不可用记为"中断"）。

调度器使用子窗的方式：对每个子窗 w = [α, β] 与开始时刻 S，要求区间 [S+α, S+β] 内每一时刻都有某个
中继处于服务时段且其站点属于 w.stations（切换瞬时完成，口径 H10）。
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..config import get_paths
from ..domain.entities import Scenario
from ..domain.solution import CommSegment, RelaySortie, Sortie
from .library import CommLibrary, Interval, build_observer_lib, clip, contains, merge
from .link import scenario

PHASE_CN = {"climb": "爬升", "cruise": "巡航", "descent": "下降"}
COMM_KINDS = ("climb", "cruise", "descent", "handover")


@dataclass(frozen=True)
class BlindWindow:
    t0: float                  # 相对架次开始时刻（s）
    t1: float
    phase: str                 # 通信阶段名，如 "O01→S002 巡航"、"S002 投送"
    kind: str                  # climb / cruise / descent / handover
    arc: tuple[str, str]       # 所在航段（投送为到达该站的航段）
    stations: frozenset[str]   # 整个子窗都能提供中继（接入 + 回传同时可用）的站点


def phase_name(a: str, b: str, kind: str) -> str:
    return f"{b} 投送" if kind == "handover" else f"{a}→{b} {PHASE_CN[kind]}"


# ---------------------------------------------------------------------------
# 通信库（默认读 results/q3/comm/comm_library.json）
# ---------------------------------------------------------------------------
_LIBS: dict[tuple[int, str], CommLibrary] = {}


def default_library_path() -> Path:
    return get_paths().results / "q3" / "comm" / "comm_library.json"


def get_library(scn: Scenario | None = None, path: Path | None = None) -> CommLibrary:
    scn = scenario(scn)
    p = Path(path) if path is not None else default_library_path()
    key = (id(scn), str(p))
    if key not in _LIBS:
        if not p.exists():
            raise FileNotFoundError(f"通信库不存在：{p}（先运行 scripts/q3_comm_prepare.py）")
        _LIBS[key] = CommLibrary.from_json(scn, p)
    return _LIBS[key]


def selected_stations(lib: CommLibrary) -> list[str]:
    return [k for k, v in lib.station_info.items() if v.get("selected")]


# ---------------------------------------------------------------------------
# 模板级盲区子窗
# ---------------------------------------------------------------------------
_WCACHE: dict = {}


def _pad(iv: list[Interval], pad: float, lo: float, hi: float) -> list[Interval]:
    return merge(clip([(a - pad, b + pad) for a, b in iv], lo, hi))


def _split(blind: list[Interval], avail: dict[str, list[Interval]]) -> list[tuple[float, float, frozenset[str]]]:
    """把盲区区间按各站可用区间的端点切开，每段给出整段可用的站点集合；相邻同集合的段合并。"""
    out: list[tuple[float, float, frozenset[str]]] = []
    for a, b in blind:
        cuts = {a, b}
        for iv in avail.values():
            for x, y in iv:
                if a < x < b:
                    cuts.add(x)
                if a < y < b:
                    cuts.add(y)
        pts = sorted(cuts)
        segs = []
        for x, y in zip(pts[:-1], pts[1:], strict=False) if len(pts) > 1 else [(a, b)]:
            ok = frozenset(s for s, iv in avail.items() if contains(iv, x, y))
            if segs and segs[-1][2] == ok and abs(segs[-1][1] - x) < 1e-9:
                segs[-1] = (segs[-1][0], y, ok)
            else:
                segs.append((x, y, ok))
        out.extend(segs)
    return out


def template_windows(scn: Scenario | None, type_id: str, route: Sequence[str], stop_counts: Sequence[int],
                     stations: Iterable[str] | None = None, pad_h: float = 5.0, pad_v: float = 1.0,
                     lib: CommLibrary | None = None) -> list[BlindWindow]:
    """架次模板的盲区子窗（相对开始时刻）。

    route：访问的服务区顺序（可带或不带首尾 O01）；stop_counts：各站交付箱数；
    stations：候选中继站（默认用通信库中入选的站）。
    """
    scn = scenario(scn)
    lib = lib or get_library(scn)
    stops = [s for s in route if s != scn.depot_id]
    if len(stops) != len(stop_counts):
        raise ValueError("route 与 stop_counts 长度不一致")
    st_list = tuple(sorted(stations)) if stations is not None else tuple(sorted(selected_stations(lib)))
    key = (id(lib), type_id, tuple(stops), tuple(int(n) for n in stop_counts), st_list, pad_h, pad_v)
    if key in _WCACHE:
        return _WCACHE[key]
    dt = scn.drone_types[type_id]
    nodes = [scn.depot_id, *stops, scn.depot_id]
    t = dt.prep_s + dt.load_per_box_s * sum(stop_counts)
    out: list[BlindWindow] = []
    for k in range(len(nodes) - 1):
        a, b = nodes[k], nodes[k + 1]
        arc = lib.arcs[(a, b)]
        H = arc.cruise_alt_m
        durations = {"climb": arc.climb_m / dt.v_climb_ms, "cruise": arc.d_m / dt.v_cruise_ms,
                     "descent": arc.descent_m / dt.v_descent_ms}
        if b != scn.depot_id:
            durations["handover"] = dt.handover_base_s + dt.handover_per_box_s * stop_counts[k]
        for kind in COMM_KINDS:
            if kind not in durations:
                continue
            dur = durations[kind]
            t0 = t
            t += dur
            if dur <= 0:
                continue
            lo, hi = lib.phase_range(a, b, kind)
            blind = lib.direct_blind(a, b, kind)
            if not blind:
                continue
            if kind == "handover":
                ok = frozenset(s for s in st_list if lib.available(s, a, b, kind))
                out.append(BlindWindow(t0, t0 + dur, phase_name(a, b, kind), kind, (a, b), ok))
                continue
            pad = pad_h if kind == "cruise" else pad_v
            blind = _pad(blind, pad, lo, hi)
            avail = {s: lib.available(s, a, b, kind) for s in st_list}
            for x, y, ok in _split(blind, avail):
                if kind == "climb":
                    w0, w1 = t0 + (x - lo) / dt.v_climb_ms, t0 + (y - lo) / dt.v_climb_ms
                elif kind == "cruise":
                    w0, w1 = t0 + x / dt.v_cruise_ms, t0 + y / dt.v_cruise_ms
                else:                                   # descent：海拔由 H 降到 z_b
                    w0, w1 = t0 + (H - y) / dt.v_descent_ms, t0 + (H - x) / dt.v_descent_ms
                if w1 - w0 > 1e-9:
                    out.append(BlindWindow(w0, w1, phase_name(a, b, kind), kind, (a, b), ok))
    out.sort(key=lambda w: (w.t0, w.t1))
    _WCACHE[key] = out
    return out


def blind_union(windows: Sequence[BlindWindow], gap: float = 1e-6) -> list[Interval]:
    """盲区子窗的并（相对时刻）。"""
    return merge([(w.t0, w.t1) for w in windows], tol=gap)


def windows_feasible(windows: Sequence[BlindWindow], start_s: float, duty: dict[str, list[Interval]]) -> bool:
    """给定开始时刻与各站值守时段（绝对时刻），判断全部盲区子窗是否都被覆盖。"""
    for w in windows:
        cover = merge([iv for s in w.stations for iv in duty.get(s, [])])
        if not contains(cover, start_s + w.t0, start_s + w.t1):
            return False
    return True


# ---------------------------------------------------------------------------
# 已排定架次的通信保障记录
# ---------------------------------------------------------------------------
_ONFLY: dict = {}


def _station_key(r: RelaySortie) -> tuple:
    return round(r.lon, 9), round(r.lat, 9), round(r.hover_alt_m, 6)


def _ensure_station(lib: CommLibrary, r: RelaySortie) -> str:
    """中继站不在库中（或坐标不同）时，按其坐标现算接入可用性并加入库。"""
    sid = r.station_id
    lib_st = lib.stations.get(sid)
    if lib_st is not None and (round(lib_st.obs.lon, 9), round(lib_st.obs.lat, 9),
                               round(lib_st.obs.alt_m, 6)) == _station_key(r):
        return sid
    key = (id(lib), _station_key(r))
    if key not in _ONFLY:
        from .library import Observer
        from .stations import backhaul, station_at

        st = station_at(lib.scn, r.lon, r.lat, agl=r.hover_alt_m - r.ground_m, station_id=f"_R_{len(_ONFLY)}")
        obs_lib = build_observer_lib(lib.scn, Observer(st.station_id, r.lon, r.lat, r.hover_alt_m, "access"))
        obs_lib.backhaul_ok = backhaul(lib.scn, st)["backhaul_ok"]
        lib.add_station(obs_lib)
        _ONFLY[key] = st.station_id
    return _ONFLY[key]


def _phase_param_to_time(ph, kind: str, lo: float, hi: float, x: float, y: float, d: float) -> tuple[float, float]:
    t0, t1 = ph.t0_s, ph.t1_s
    if kind == "cruise":
        return t0 + (t1 - t0) * x / d, t0 + (t1 - t0) * y / d
    z0, z1 = ph.alt0_m, ph.alt1_m
    if abs(z1 - z0) < 1e-12:
        return t0, t1
    ta = t0 + (t1 - t0) * (x - z0) / (z1 - z0)
    tb = t0 + (t1 - t0) * (y - z0) / (z1 - z0)
    return min(ta, tb), max(ta, tb)


def _avail_times(lib: CommLibrary, who: str, ph, kind: str, a: str, b: str) -> list[Interval]:
    lo, hi = lib.phase_range(a, b, kind)
    if kind == "handover":
        return [(ph.t0_s, ph.t1_s)] if lib.available(who, a, b, kind) else []
    iv = lib.available(who, a, b, kind)
    d = lib.arcs[(a, b)].d_m
    return merge([_phase_param_to_time(ph, kind, lo, hi, x, y, d) for x, y in iv])


def sortie_comm_status(scn: Scenario | None, sortie: Sortie, relays: Sequence[RelaySortie],
                       lib: CommLibrary | None = None, strict: bool = False) -> list[CommSegment]:
    """运输架次逐阶段的保障记录。mode ∈ {直连, 中继, 中断}；strict=True 时出现中断即抛出异常。"""
    scn = scenario(scn)
    lib = lib or get_library(scn)
    rel = [(r, _ensure_station(lib, r)) for r in relays]
    segs: list[CommSegment] = []
    cur: tuple[str, str] | None = None
    last_relay: str | None = None
    for ph in sortie.phases:
        if ph.kind in ("climb", "cruise", "descent"):
            cur = (ph.node_from, ph.node_to)
        elif ph.kind != "handover" or cur is None:
            continue
        a, b = cur
        name = phase_name(a, b, ph.kind)
        if ph.t1_s - ph.t0_s <= 1e-9:
            continue
        direct = _avail_times(lib, "G01", ph, ph.kind, a, b)
        cover: dict[str, list[Interval]] = {}
        for r, sid in rel:
            iv = _avail_times(lib, sid, ph, ph.kind, a, b)
            cover[r.relay_sortie_id] = merge([(max(x, r.link_ready_s), min(y, r.service_end_s)) for x, y in iv
                                              if min(y, r.service_end_s) >= max(x, r.link_ready_s)])
        cuts = {ph.t0_s, ph.t1_s}
        for iv in [direct, *cover.values()]:
            for x, y in iv:
                for v in (x, y):
                    if ph.t0_s < v < ph.t1_s:
                        cuts.add(v)
        pts = sorted(cuts)
        for x, y in zip(pts[:-1], pts[1:], strict=False):
            if y - x <= 1e-9:
                continue
            if contains(direct, x, y):
                mode, rid = "直连", None
            else:
                ok = [k for k, iv in cover.items() if contains(iv, x, y)]
                if not ok:
                    mode, rid = "中断", None
                    if strict:
                        raise RuntimeError(f"{sortie.sortie_id} {name} [{x:.1f}, {y:.1f}] 通信中断")
                else:
                    rid = last_relay if last_relay in ok else max(
                        ok, key=lambda k: max(end for beg, end in cover[k] if beg <= x + 1e-9))
                    mode = "中继"
                    last_relay = rid
            if segs and segs[-1].phase == name and segs[-1].mode == mode and segs[-1].relay_sortie_id == rid \
                    and abs(segs[-1].t1_s - x) < 1e-6:
                segs[-1] = CommSegment(sortie.sortie_id, name, segs[-1].t0_s, y, mode, rid)
            else:
                segs.append(CommSegment(sortie.sortie_id, name, x, y, mode, rid))
    return segs
