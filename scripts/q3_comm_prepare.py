"""问题三通信预处理：一键生成 results/q3/comm/ 下的全部表与通信库。

步骤：
  1. G01 直连空间库（1 m 采样 + 二分细化），导出节点与巡航线的盲区表；
  2. 交叉验证：巡航线用 0.25 m 暴力采样（向量化网格线交点法），竖直段用 0.05 m 逐点精确视距（内核 geo.los），
     报告区间个数是否一致与端点误差；
  3. 候选中继站：网格（粗 10 像元、细 3 像元）上逐站求回传与对直达航段盲区点的接入覆盖；
     精确集合覆盖（HiGHS MILP）求最少站数，贪心法对照；按"服务区整区覆盖"组合挑选入选站，
     次级准则为服务区之间航段的覆盖率、到站时间；
  4. 入选站与备选站的精确接入库（1 m），覆盖明细与服务区之间航段的缺口；
  5. 中继架次时间与能耗（口径 §5）；
  6. 悬停离地 300/250/200/150/100 m 的敏感性；
  7. 保存通信库 comm_library.json 与运行摘要。
用法：uv run python scripts/q3_comm_prepare.py [--fine-step 3] [--workers 10]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import pickle
import time

import numpy as np
import pandas as pd

from uavr.comm.library import (
    CommLibrary,
    _status_batch,
    build_observer_lib,
    complement,
    gateway_observer,
    merge,
    vertical_available,
)
from uavr.comm.link import link_specs
from uavr.comm.stations import (
    Station,
    access_status,
    backhaul,
    blind_sample_points,
    coverage_matrix,
    grid_cells,
    relay_profile,
    set_cover_greedy,
    set_cover_milp,
    station_at_cell,
)
from uavr.config import get_paths
from uavr.geo.los import line_of_sight
from uavr.io.dataset import load_scenario
from uavr.physics.arcs import get_arcs

OUT = get_paths().results / "q3" / "comm"
TMP = get_paths().interim / "q3comm"


def log(msg: str, summary: list[str]) -> None:
    print(msg, flush=True)
    summary.append(msg)


# ---------------------------------------------------------------------------
# 1–2 直连库与交叉验证
# ---------------------------------------------------------------------------
def direct_tables(scn, lib: CommLibrary) -> tuple[pd.DataFrame, pd.DataFrame]:
    arcs = lib.arcs
    g = lib.g01
    spec = lib.specs["direct"]
    rows = []
    areas = scn.area_ids
    for n in [scn.depot_id] + areas:
        nd = scn.nodes[n]
        hi = max(arcs[(n, m)].cruise_alt_m for m in [scn.depot_id] + areas if m != n)
        av = vertical_available(g.node_mva[n], g.node_dh[n], g.obs.alt_m, spec, nd.op_alt_m, hi)
        bl = complement(av, nd.op_alt_m, hi, 1e-6)
        rows.append({"node": n, "lon": nd.lon, "lat": nd.lat, "op_alt_m": nd.op_alt_m, "dh_g01_m": g.node_dh[n],
                     "mva_g01_m": g.node_mva[n], "handover_direct_ok": bool(vertical_available(
                         g.node_mva[n], g.node_dh[n], g.obs.alt_m, spec, nd.op_alt_m, nd.op_alt_m)),
                     "max_cruise_alt_m": hi, "vertical_blind_z": json.dumps([[round(a, 3), round(b, 3)] for a, b in bl])})
    nodes = pd.DataFrame(rows)
    rows = []
    for (a, b), arc in arcs.items():
        for kind in ("climb", "cruise", "descent", "handover"):
            if kind == "handover" and b == scn.depot_id:
                continue
            lo, hi = lib.phase_range(a, b, kind)
            bl = lib.direct_blind(a, b, kind)
            length = sum(y - x for x, y in bl) if kind != "handover" else float(bool(bl))
            rows.append({"arc": f"{a}→{b}", "i": a, "j": b, "phase": kind, "lo": lo, "hi": hi, "d_m": arc.d_m,
                         "cruise_alt_m": arc.cruise_alt_m, "n_blind": len(bl), "blind_len": length,
                         "blind": json.dumps([[round(x, 3), round(y, 3)] for x, y in bl]),
                         "first_blind": bl[0][0] if bl else np.nan})
    return nodes, pd.DataFrame(rows)


def xval_cruise(scn, lib: CommLibrary, step: float = 0.25) -> pd.DataFrame:
    obs = lib.g01.obs
    spec = lib.specs["direct"]
    ids = [scn.depot_id] + scn.area_ids
    rows = []
    for a in ids:
        for b in ids:
            if not a < b:
                continue
            arc = lib.arcs[(a, b)]
            na, nb = scn.nodes[a], scn.nodes[b]
            s = np.append(np.arange(0.0, arc.d_m, step), arc.d_m)
            u = s / arc.d_m
            st = _status_batch(scn, obs, spec, na.lon + u * (nb.lon - na.lon), na.lat + u * (nb.lat - na.lat),
                               np.full_like(s, arc.cruise_alt_m))
            d = np.diff(st.astype(int))
            starts = list(s[1:][d == 1])
            ends = list(s[:-1][d == -1])
            if st[0]:
                starts = [s[0]] + starts
            if st[-1]:
                ends = ends + [s[-1]]
            lib_iv = lib.g01.lines[f"{a}|{b}"]
            same = len(starts) == len(lib_iv)
            err = max([max(abs(x0 - y0), abs(x1 - y1)) for x0, x1, (y0, y1) in zip(starts, ends, lib_iv, strict=False)],
                      default=0.0) if same else np.nan
            rows.append({"line": f"{a}|{b}", "d_m": arc.d_m, "n_intervals_lib": len(lib_iv),
                         "n_intervals_brute": len(starts), "count_match": same, "max_endpoint_err_m": err})
    return pd.DataFrame(rows)


def xval_vertical(scn, lib: CommLibrary, step: float = 0.05) -> pd.DataFrame:
    """竖直段：闭式可用区间 vs 逐点（0.05 m）用内核 geo.los 判视距 + 距离门限。"""
    g = lib.g01
    spec = lib.specs["direct"]
    G = (g.obs.lon, g.obs.lat, g.obs.alt_m)
    rows = []
    for n in scn.area_ids:
        nd = scn.nodes[n]
        hi = max(lib.arcs[(n, m)].cruise_alt_m for m in [scn.depot_id] + scn.area_ids if m != n)
        av = vertical_available(g.node_mva[n], g.node_dh[n], g.obs.alt_m, spec, nd.op_alt_m, hi)
        zs = np.append(np.arange(nd.op_alt_m, hi, step), hi)
        ok = []
        for z in zs:
            r = line_of_sight(scn.dem, G[0], G[1], G[2], nd.lon, nd.lat, float(z))
            d3 = math.hypot(g.node_dh[n], z - G[2])
            ok.append((not r.blocked and d3 <= spec.d_los_m) or d3 <= spec.d_obs_m)
        ok = np.array(ok)
        d = np.diff(ok.astype(int))
        starts = list(zs[1:][d == 1])
        ends = list(zs[:-1][d == -1])
        if ok[0]:
            starts = [zs[0]] + starts
        if ok[-1]:
            ends = ends + [zs[-1]]
        same = len(starts) == len(av)
        err = max([max(abs(x0 - y0), abs(x1 - y1)) for x0, x1, (y0, y1) in zip(starts, ends, av, strict=False)],
                  default=0.0) if same else np.nan
        rows.append({"node": n, "z_lo": nd.op_alt_m, "z_hi": hi, "mva_g01_m": g.node_mva[n],
                     "n_intervals_closed": len(av), "n_intervals_brute": len(starts), "count_match": same,
                     "max_endpoint_err_m": err})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3 候选站与选站
# ---------------------------------------------------------------------------
def screen(scn, pts: pd.DataFrame, step: int, agl: float, workers: int, tag: str):
    f = TMP / f"screen_{tag}_step{step}_agl{int(agl)}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    rad = pts[pts.group == "radial"].reset_index(drop=True)
    lon_rng = (rad.lon.min() - 0.064, rad.lon.max() + 0.064)
    lat_rng = (rad.lat.min() - 0.058, rad.lat.max() + 0.058)
    cells = grid_cells(scn, lon_rng, lat_rng, step)
    info, cov = coverage_matrix(scn, cells, rad[["lon", "lat", "z"]].to_numpy(), agl=agl, workers=workers)
    res = {"cells": cells, "info": info, "cov": cov}
    TMP.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(res))
    return res


def area_masks(cov: np.ndarray, rad: pd.DataFrame, areas: list[str]) -> np.ndarray:
    """每个候选站"整区覆盖"的服务区位掩码（该区全部直达航段盲区点都能覆盖）。"""
    m = np.zeros(cov.shape[0], np.int64)
    for k, a in enumerate(areas):
        idx = np.nonzero(rad.area.to_numpy() == a)[0]
        if idx.size:
            m |= (cov[:, idx].all(axis=1).astype(np.int64) << k)
    return m


def _popcount(x: int) -> int:
    return bin(int(x)).count("1")


def maximal_masks(masks) -> list[int]:
    uniq = sorted({int(x) for x in masks if x}, key=_popcount, reverse=True)
    out: list[int] = []
    for u in uniq:
        if not any((u | v) == v for v in out):
            out.append(u)
    return out


def area_deadline(scn, a: str) -> float:
    ds = [b.hard_deadline_s for b in scn.boxes_by_area[a] if b.hard_deadline_s is not None]
    return min(ds) if ds else math.inf


def choose_stations(scn, pts, scr, need, workers, summary, top_per_mask: int = 6):
    """选站：点级精确集合覆盖给出最少站数；再按"整区覆盖"组合挑选具体站址。

    准则（依次）：(1) 两站能整区覆盖的服务区尽量多；(2) 剩余服务区的最早硬时限尽量晚（第三站可晚些启用）；
    (3) 两站对服务区之间盲区点的覆盖率高；(4) 建链完成时刻早。第三站须整区覆盖剩余服务区，
    其次覆盖的服务区越多越好、服务区之间覆盖率高、建链早。
    """
    info, cov = scr["info"], scr["cov"]
    ok = info.backhaul_ok.to_numpy()
    rad = pts[pts.group == "radial"].reset_index(drop=True)
    inter = pts[pts.group == "inter"].reset_index(drop=True)
    milp = set_cover_milp(cov[ok])
    greedy = set_cover_greedy(cov[ok])
    log(f"点级精确集合覆盖（HiGHS MILP）：最少 {milp['n_stations']} 站（{milp['message'][:40]}）；贪心 {len(greedy)} 站；"
        f"不可覆盖点 {milp['uncoverable_points']}", summary)
    masks = area_masks(cov, rad, need)
    cand = info[ok].reset_index(drop=True)
    cand["mask"] = masks[ok]
    cand["n_cov_rad"] = cov[ok].sum(axis=1)
    full = (1 << len(need)) - 1
    mx = maximal_masks(cand["mask"])
    dl = {i: area_deadline(scn, a) for i, a in enumerate(need)}

    def left_key(m):
        L = full & ~m
        bits = [i for i in range(len(need)) if (L >> i) & 1]
        return _popcount(L), -min((dl[i] for i in bits), default=math.inf)

    pairs = sorted(itertools.combinations(mx, 2), key=lambda p: left_key(p[0] | p[1]))
    best_key = left_key(pairs[0][0] | pairs[0][1])
    top_pairs = [p for p in pairs if left_key(p[0] | p[1]) == best_key]
    left = full & ~(top_pairs[0][0] | top_pairs[0][1])
    left_areas = [need[i] for i in range(len(need)) if (left >> i) & 1]
    log(f"整区覆盖：{len(mx)} 种极大覆盖掩码；最佳两站组合整区覆盖 {len(need) - best_key[0]}/{len(need)} 个服务区，"
        f"剩余 {'、'.join(left_areas) or '无'}（最早硬时限 {-best_key[1]:.0f} s），这样的两站掩码组合 {len(top_pairs)} 个", summary)

    def reps_of(m, k=top_per_mask):
        sub = cand[(cand["mask"] & m) == m].copy()
        sub = sub.sort_values("n_cov_rad", ascending=False).head(4 * k)
        sub["t_ready"] = [relay_profile(scn, station_at_cell(scn, int(r), int(c), float(a))).t_ready_s
                          for r, c, a in zip(sub.row, sub.col, sub.agl_m, strict=True)]
        return sub.sort_values(["n_cov_rad", "t_ready"], ascending=[False, True]).head(k)

    rep = {m: reps_of(m) for p in top_pairs[:60] for m in p}
    third_masks = sorted([m for m in mx if (m & left) == left], key=_popcount, reverse=True)[:10] if left else []
    for m in third_masks:
        rep.setdefault(m, reps_of(m))
    inter_s = inter.iloc[::5].reset_index(drop=True)
    cells = sorted({(int(r), int(c)) for sub in rep.values() for r, c in zip(sub.row, sub.col, strict=True)})
    agl = float(cand.agl_m.iloc[0])
    info_i, cov_i = coverage_matrix(scn, cells, inter_s[["lon", "lat", "z"]].to_numpy(), agl=agl, workers=workers)
    idx = {(int(r), int(c)): k for k, (r, c) in enumerate(zip(info_i.row, info_i.col, strict=True))}
    tr = {(int(r), int(c)): t for sub in rep.values() for r, c, t in zip(sub.row, sub.col, sub.t_ready, strict=True)}
    best = None
    for m1, m2 in top_pairs[:60]:
        for c1 in zip(rep[m1].row, rep[m1].col, strict=True):
            for c2 in zip(rep[m2].row, rep[m2].col, strict=True):
                c1i, c2i = (int(c1[0]), int(c1[1])), (int(c2[0]), int(c2[1]))
                if c1i == c2i:
                    continue
                ic = (cov_i[idx[c1i]] | cov_i[idx[c2i]]).mean()
                key = (round(float(ic), 4), -round(max(tr[c1i], tr[c2i]), 1))
                if best is None or key > best[0]:
                    best = (key, [c1i, c2i], (m1, m2))
    chosen = list(best[1])
    third = None
    if left:
        base = cov_i[idx[chosen[0]]] | cov_i[idx[chosen[1]]]
        tb = None
        for m in third_masks:
            for c in zip(rep[m].row, rep[m].col, strict=True):
                ci = (int(c[0]), int(c[1]))
                if ci in chosen:
                    continue
                key = (_popcount(m), round(float((base | cov_i[idx[ci]]).mean()), 4), -round(tr[ci], 1))
                if tb is None or key > tb[0]:
                    tb = (key, ci, m)
        third = tb
        chosen.append(tb[1])
    union = np.logical_or.reduce([cov_i[idx[c]] for c in chosen]).mean()
    log(f"入选站址（像元行列）：{chosen}；两站服务区之间盲区点覆盖率 {best[0][0]:.3f}，三站合计 {union:.3f}", summary)
    alts = []
    for m, sub in rep.items():
        for r, c in zip(sub.row, sub.col, strict=True):
            if (int(r), int(c)) not in chosen:
                alts.append(((int(r), int(c)), m))
    return {"milp": milp, "greedy": greedy, "n_maximal_masks": len(mx), "pair_left": left_areas,
            "best_pair": best, "third": third, "chosen": chosen, "alts": alts, "need": need, "cand": cand}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine-step", type=int, default=3)
    ap.add_argument("--coarse-step", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--skip-xval", action="store_true")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    summary: list[str] = []
    t_all = time.perf_counter()
    scn = load_scenario()
    arcs = get_arcs(scn)
    specs = link_specs(scn)
    log("# 问题三通信预处理运行摘要", summary)
    log("链路距离门限（m）：" + "；".join(f"{k} 视距 {v.d_los_m:.1f} / 遮挡 {v.d_obs_m:.1f}" for k, v in specs.items()),
        summary)

    # 1 直连库
    t = time.perf_counter()
    g01 = build_observer_lib(scn, gateway_observer(scn), step=1.0)
    lib = CommLibrary(scn, g01)
    log(f"G01 直连库：120 条巡航线、16 个节点，用时 {time.perf_counter() - t:.1f} s", summary)
    nodes, arcs_tab = direct_tables(scn, lib)
    nodes.to_csv(OUT / "direct_nodes.csv", index=False, encoding="utf-8-sig")
    arcs_tab.to_csv(OUT / "direct_arcs.csv", index=False, encoding="utf-8-sig")
    need = [a for a in scn.area_ids if lib.direct_blind(scn.depot_id, a, "cruise")
            or lib.direct_blind(scn.depot_id, a, "descent") or lib.direct_blind(scn.depot_id, a, "handover")]
    log(f"直达航段需要中继的服务区 {len(need)} 个：{'、'.join(need)}；全程直连：{'、'.join(sorted(set(scn.area_ids) - set(need)))}",
        summary)
    ia = arcs_tab[(arcs_tab.i != scn.depot_id) & (arcs_tab.j != scn.depot_id) & (arcs_tab.phase == "cruise")]
    log(f"服务区之间 210 条航段中巡航段含直连盲区的 {int((ia.n_blind > 0).sum())} 条", summary)

    # 2 交叉验证
    if not args.skip_xval:
        t = time.perf_counter()
        xc = xval_cruise(scn, lib)
        xc.to_csv(OUT / "xval_cruise.csv", index=False, encoding="utf-8-sig")
        xv = xval_vertical(scn, lib)
        xv.to_csv(OUT / "xval_vertical.csv", index=False, encoding="utf-8-sig")
        log(f"交叉验证（{time.perf_counter() - t:.0f} s）：巡航线区间个数一致 {int(xc.count_match.sum())}/{len(xc)}，"
            f"端点最大误差 {xc.max_endpoint_err_m.max():.3f} m（暴力步长 0.25 m）；竖直段个数一致 "
            f"{int(xv.count_match.sum())}/{len(xv)}，端点最大误差 {xv.max_endpoint_err_m.max():.3f} m（步长 0.05 m）", summary)

    # 3 候选站与选站
    pts = blind_sample_points(lib)
    pts.to_csv(TMP / "blind_points.csv", index=False, encoding="utf-8-sig")      # 中间采样，可重建
    log(f"盲区采样点：直达航段 {int((pts.group == 'radial').sum())} 个，服务区之间 {int((pts.group == 'inter').sum())} 个",
        summary)
    t = time.perf_counter()
    coarse = screen(scn, pts, args.coarse_step, 300.0, args.workers, "rad")
    fine = screen(scn, pts, args.fine_step, 300.0, args.workers, "rad")
    log(f"候选站：粗网格 {len(coarse['cells'])} 个、细网格 {len(fine['cells'])} 个（回传可用 "
        f"{int(fine['info'].backhaul_ok.sum())} 个），用时 {time.perf_counter() - t:.0f} s", summary)
    sel = choose_stations(scn, pts, fine, need, args.workers, summary)
    cells = sel["chosen"]
    stations: list[Station] = []
    wx = sorted(cells[:2], key=lambda rc: scn.dem.cell_center(*rc)[0])
    names = {wx[0]: "W", wx[1]: "E"}
    if len(cells) > 2:
        names[cells[2]] = "N"
    for rc in cells:
        stations.append(station_at_cell(scn, rc[0], rc[1], 300.0, station_id=names[rc]))
    alt = []
    seen = set(cells)
    for rc, _m in sel["alts"]:
        if rc not in seen and len(alt) < 9:
            seen.add(rc)
            alt.append(station_at_cell(scn, rc[0], rc[1], 300.0, station_id=f"ALT{len(alt) + 1}"))

    # 4 精确接入库
    ranges = {}
    for key, iv in lib.g01.lines.items():
        a, b = key.split("|")
        d = arcs[(a, b)].d_m
        bl = complement(iv, 0.0, d, 1e-6)
        ranges[key] = merge([(max(x - 20.0, 0.0), min(y + 20.0, d)) for x, y in bl])
    for st in stations + alt:
        t = time.perf_counter()
        ol = build_observer_lib(scn, st.observer(), step=1.0, s_ranges=ranges)
        bh = backhaul(scn, st)
        ol.backhaul_ok = bh["backhaul_ok"]
        prof = relay_profile(scn, st)
        lib.add_station(ol, st.as_dict() | bh | {"selected": st in stations} | {
            f"prof_{k}": float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
            for k, v in prof.__dict__.items()})
        print(f"  站 {st.station_id} 接入库 {time.perf_counter() - t:.1f} s", flush=True)
    lib.to_json(OUT / "comm_library.json")

    # 覆盖明细
    rows = []
    for a, b in arcs:
        for kind in ("climb", "cruise", "descent", "handover"):
            if kind == "handover" and b == scn.depot_id:
                continue
            bl = lib.direct_blind(a, b, kind)
            if not bl:
                continue
            union = merge([iv for st in stations for iv in lib.available(st.station_id, a, b, kind)])
            if kind == "handover":
                gap = 0.0 if union else 1.0
            else:
                gap = sum(y - x for x0, y0 in bl for x, y in complement(union, x0, y0, 1e-6))
            row = {"arc": f"{a}→{b}", "i": a, "j": b, "phase": kind,
                   "blind_len": sum(y - x for x, y in bl) if kind != "handover" else 1.0, "uncovered_len": gap,
                   "radial": a == scn.depot_id or b == scn.depot_id}
            for st in stations:
                av = lib.available(st.station_id, a, b, kind)
                row[f"cov_{st.station_id}"] = (sum(y - x for x0, y0 in bl for x, y in
                                                   [(max(p, x0), min(q, y0)) for p, q in av] if y > x)
                                               if kind != "handover" else float(bool(av)))
            rows.append(row)
    covtab = pd.DataFrame(rows)
    covtab.to_csv(OUT / "station_coverage.csv", index=False, encoding="utf-8-sig")
    rad_gap = covtab[covtab.radial].uncovered_len.sum()
    ia = covtab[~covtab.radial]
    log("入选站：" + "；".join(f"{st.station_id} ({st.lon:.5f}°E, {st.lat:.5f}°N) 地面 {st.ground_m:.1f} m、悬停 "
                               f"{st.hover_alt_m:.1f} m" for st in stations), summary)
    log(f"直达航段盲区未覆盖长度合计 {rad_gap:.3f}；服务区之间航段：含盲区 {ia.arc.nunique()} 条，完全覆盖 "
        f"{int((ia.groupby('arc').uncovered_len.sum() <= 1e-6).sum())} 条", summary)
    # 各站 × 各服务区：直达航段（巡航 + 下降 + 投送）盲区被覆盖的比例；返程爬升与下降几何相同
    rows = []
    for st in stations + alt:
        row = {"station_id": st.station_id, "selected": st in stations}
        for a in need:
            tot = cov_len = 0.0
            for kind in ("cruise", "descent"):
                bl = lib.direct_blind(scn.depot_id, a, kind)
                av = lib.available(st.station_id, scn.depot_id, a, kind)
                tot += sum(y - x for x, y in bl)
                cov_len += sum(y - x for x0, y0 in bl for x, y in [(max(p, x0), min(q, y0)) for p, q in av] if y > x)
            ho_blind = bool(lib.direct_blind(scn.depot_id, a, "handover"))
            ho_ok = bool(lib.available(st.station_id, scn.depot_id, a, "handover"))
            row[a] = round(cov_len / tot, 4) if tot > 0 else 1.0
            row[f"{a}_full"] = bool(tot - cov_len <= 1e-6 and (ho_ok or not ho_blind))
        rows.append(row)
    area_cov = pd.DataFrame(rows)
    area_cov.to_csv(OUT / "station_area_cover.csv", index=False, encoding="utf-8-sig")
    for st in stations:
        r = area_cov[area_cov.station_id == st.station_id].iloc[0]
        log(f"站 {st.station_id} 整区覆盖：{'、'.join(a for a in need if r[f'{a}_full'])}", summary)
    gaps = ia.groupby("arc").agg(uncovered_len=("uncovered_len", "sum"), blind_len=("blind_len", "sum")).reset_index()
    gaps[gaps.uncovered_len > 1e-6].sort_values("uncovered_len", ascending=False).to_csv(
        OUT / "inter_area_gaps.csv", index=False, encoding="utf-8-sig")

    # 5 中继时间与能耗
    prof = pd.DataFrame([{"station_id": st.station_id, "selected": st in stations, "lon": st.lon, "lat": st.lat,
                          "ground_m": st.ground_m, "hover_alt_m": st.hover_alt_m,
                          **{k: v for k, v in relay_profile(scn, st).__dict__.items() if k != "station_id"},
                          **backhaul(scn, st)} for st in stations + alt])
    prof.to_csv(OUT / "relay_profiles.csv", index=False, encoding="utf-8-sig")
    for r in prof[prof.selected].itertuples():
        log(f"站 {r.station_id}：距 O01 {r.d_m / 1000:.2f} km，巡航 {r.cruise_alt_m:.1f} m，开始→建链完成 {r.t_ready_s:.0f} s，"
            f"服务结束→落地 {r.t_back_s:.0f} s，固定能耗 {r.e_fix_kwh:.3f} kWh，最长服务 {r.max_service_s / 60:.1f} min", summary)

    # 6 悬停高度敏感性
    rows = []
    for agl in (300.0, 250.0, 200.0, 150.0, 100.0):
        scr = screen(scn, pts, args.coarse_step if agl != 300.0 else args.fine_step, agl, args.workers, "rad")
        ok = scr["info"].backhaul_ok.to_numpy()
        m = set_cover_milp(scr["cov"][ok])
        rad = pts[pts.group == "radial"]
        sel_cov = np.zeros(len(rad), bool)
        for st in stations:
            s2 = station_at_cell(scn, st.row, st.col, agl)
            if backhaul(scn, s2)["backhaul_ok"]:
                sel_cov |= access_status(scn, s2, rad.lon, rad.lat, rad.z)
        rows.append({"agl_m": agl, "grid_step_cells": args.coarse_step if agl != 300.0 else args.fine_step,
                     "n_candidates": len(scr["cells"]), "backhaul_ok": int(ok.sum()),
                     "min_stations": m["n_stations"], "uncoverable_points": m["uncoverable_points"],
                     "selected_sites_coverage": float(sel_cov.mean())})
    sens = pd.DataFrame(rows)
    sens.to_csv(OUT / "sensitivity_agl.csv", index=False, encoding="utf-8-sig")
    log("悬停离地高度敏感性：" + "；".join(f"{r.agl_m:.0f} m → 最少 {r.min_stations} 站、入选站址覆盖 "
                                     f"{100 * r.selected_sites_coverage:.1f}%" for r in sens.itertuples()), summary)

    # 7 选站摘要
    full_cover = {st.station_id: [a for a in need if bool(area_cov.loc[area_cov.station_id == st.station_id,
                                                                          f"{a}_full"].iloc[0])] for st in stations}
    sel_json = {"milp_min_stations": sel["milp"]["n_stations"], "greedy_stations": len(sel["greedy"]),
                "full_cover_areas": full_cover,
                "n_maximal_masks": sel["n_maximal_masks"], "pair_leftover_areas": sel["pair_left"],
                "selected": [st.as_dict() | backhaul(scn, st) for st in stations],
                "alternates": [st.as_dict() | backhaul(scn, st) for st in alt],
                "areas_need_relay": need}
    (OUT / "station_selection.json").write_text(json.dumps(sel_json, ensure_ascii=False, indent=1, default=float),
                                                encoding="utf-8")
    log(f"总用时 {time.perf_counter() - t_all:.0f} s", summary)
    (OUT / "run_summary.md").write_text("\n\n".join(summary) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
