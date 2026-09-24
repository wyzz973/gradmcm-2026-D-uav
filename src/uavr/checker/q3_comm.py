"""问题三通信保障的独立校验器（口径 §5、§6.4–6.5：按 0.5 s 逐时刻重算）。

刻意不调用 uavr.comm 与 uavr.geo.los：
- 视距判定用"网格线交点排序"重新实现（含恰好穿过角点时的两侧像元），逐像元检查
  h_c > min(z(t_in), z(t_out))，不含两端点所在像元；
- 链路门限由附录 3 公式直接从 comm_endpoints 与 comm_params 重算（两个方向允许损耗取小）；
- 距离：水平用 pyproj 测地线，三维取勾股；中继能耗按口径 §5.3 由各阶段时长直接展开。
检查项：
  C1 通信阶段全覆盖：每个运输架次的爬升、巡航、下降、投送阶段都有保障记录，记录之间不重叠；
  C2 逐时刻可用：记为"直连"的时刻 G01 链路可用；记为"中继"的时刻，该中继处于服务时段，
     且接入（运输机↔中继）与回传（中继↔G01）同时可用；不允许"中断"；
  C3 中继架次：能耗 ≤ (1−20%)×3.2 kWh、返航 SOC ≥ 20%、悬停海拔在 (DEM, DEM+300]、位于 DEM 范围内、
     建链 30 s、时间线自洽；
  C4 中继机周转：同一中继机相邻架次间隔 ≥ 300 s；
  C5 能源组件：同一组件再次使用前已充满（返回 + 充电时间 ≤ 下次开始）。
另记录提示项：直连可用却使用中继的时长（不判为不可行）。
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from pyproj import Geod

from .reference import charge_time

_GEOD = Geod(ellps="WGS84")
_KINDS = ("climb", "cruise", "descent", "handover")


# ---------------------------------------------------------------------------
# 视距与链路（独立实现）
# ---------------------------------------------------------------------------
def _cells_t(dem, lon0, lat0, lon1, lat1, eps=1e-12):
    """线段经过的像元及其参数区间：[(row, col, t_in, t_out)]；角点处补两侧零长度像元。"""
    c0, r0 = (lon0 - dem.x0) / dem.px, (dem.y0 - lat0) / dem.px
    c1, r1 = (lon1 - dem.x0) / dem.px, (dem.y0 - lat1) / dem.px
    tc, tr = [], []
    if c1 != c0:
        for k in range(math.floor(min(c0, c1)) + 1, math.floor(max(c0, c1)) + 1):
            tc.append((k - c0) / (c1 - c0))
    if r1 != r0:
        for k in range(math.floor(min(r0, r1)) + 1, math.floor(max(r0, r1)) + 1):
            tr.append((k - r0) / (r1 - r0))
    ts = sorted(set([0.0, 1.0] + tc + tr))
    out = []
    for a, b in zip(ts[:-1], ts[1:], strict=False):
        if b - a <= eps:
            continue
        m = 0.5 * (a + b)
        out.append((math.floor(r0 + m * (r1 - r0)), math.floor(c0 + m * (c1 - c0)), a, b))
    trs = sorted(tr)
    for t in tc:
        j = np.searchsorted(trs, t)
        for u in trs[max(j - 1, 0):j + 1]:
            if abs(t - u) <= eps:
                c, r = c0 + t * (c1 - c0), r0 + t * (r1 - r0)
                ci, ri = round(c), round(r)
                for dr in (-1, 0):
                    for dc in (-1, 0):
                        out.append((ri + dr, ci + dc, t, t))
    return out


def los_clear(dem, p, q) -> bool:
    """p、q = (lon, lat, alt)：平顶柱模型下是否无遮挡（不含两端点所在像元）。"""
    cells = _cells_t(dem, p[0], p[1], q[0], q[1])
    ep = {(math.floor((dem.y0 - p[1]) / dem.px), math.floor((p[0] - dem.x0) / dem.px)),
          (math.floor((dem.y0 - q[1]) / dem.px), math.floor((q[0] - dem.x0) / dem.px))}
    nr, nc = dem.z.shape
    for r, c, a, b in cells:
        if (r, c) in ep or not (0 <= r < nr and 0 <= c < nc):
            continue
        zmin = min(p[2] + a * (q[2] - p[2]), p[2] + b * (q[2] - p[2]))
        if dem.z[r, c] > zmin:
            return False
    return True


def link_limits(scn) -> dict[str, tuple[float, float]]:
    """由附录 3 公式重算三类链路的 (视距最远, 遮挡最远) 距离（米）。"""
    ep = scn.comm.endpoints
    f0 = 32.45 + 20 * math.log10(scn.comm.freq_mhz)
    lsys, lobs = scn.comm.l_sys_db, scn.comm.l_obs_db

    def allow(a, b):
        return ep[a].tx_power_dbm + ep[a].antenna_gain_dbi + ep[b].antenna_gain_dbi - lsys - ep[b].rx_threshold_dbm

    pairs = {"direct": ("UAV", "G01"), "access": ("UAV", "RELAY_ACCESS"), "backhaul": ("RELAY_BACKHAUL", "G01")}
    out = {}
    for k, (a, b) in pairs.items():
        L = min(allow(a, b), allow(b, a))
        out[k] = (1000 * 10 ** ((L - f0) / 20), 1000 * 10 ** ((L - lobs - f0) / 20))
    return out


def _d3(p, q) -> float:
    dh = _GEOD.inv(p[0], p[1], q[0], q[1])[2]
    return math.hypot(dh, q[2] - p[2])


def link_ok(scn, kind: str, p, q, lim=None) -> bool:
    lim = lim or link_limits(scn)
    d_los, d_obs = lim[kind]
    d = _d3(p, q)
    if d <= d_obs:
        return True
    return d <= d_los and los_clear(scn.dem, p, q)


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------
def _pos(ph, t: float):
    u = 0.0 if ph.t1_s <= ph.t0_s else min(max((t - ph.t0_s) / (ph.t1_s - ph.t0_s), 0.0), 1.0)
    return (ph.lon0 + u * (ph.lon1 - ph.lon0), ph.lat0 + u * (ph.lat1 - ph.lat0), ph.alt0_m + u * (ph.alt1_m - ph.alt0_m))


def _relay_energy(scn, r) -> float:
    rt = scn.relay_type
    g, J = scn.const.g, scn.const.kwh_in_joule
    e = 0.0
    for ph in r.phases:
        dur = ph.t1_s - ph.t0_s
        if ph.kind == "cruise":
            e += rt.p_cruise_kw * dur / 3600
        elif ph.kind == "climb":
            e += rt.takeoff_mass_kg * g * max(ph.alt1_m - ph.alt0_m, 0.0) / (rt.eta_climb * J)
        elif ph.kind in ("link", "service"):
            e += (rt.p_hover_kw + rt.p_comm_kw) * dur / 3600
    return e


def check_q3_comm(scn, sol, step_s: float = 0.5, tol_s: float = 1e-6) -> dict:
    lim = link_limits(scn)
    G = (scn.depot.lon, scn.depot.lat, scn.depot.elev_m + scn.comm.gateway_agl_m)
    relays = {r.relay_sortie_id: r for r in sol.relays}
    segs = defaultdict(list)
    for c in sol.comm:
        segs[c.sortie_id].append(c)
    viol: list[str] = []
    warn_relay_when_direct = 0.0
    n_samples = n_relay_samples = 0
    bh_cache: dict[str, bool] = {}
    for s in sol.sorties:
        ss = sorted(segs.get(s.sortie_id, []), key=lambda c: c.t0_s)
        for a, b in zip(ss[:-1], ss[1:], strict=False):
            if b.t0_s < a.t1_s - tol_s:
                viol.append(f"C1 {s.sortie_id} 保障记录重叠：{a.phase} 与 {b.phase}")
        for c in ss:
            if c.mode not in ("直连", "中继"):
                viol.append(f"C2 {s.sortie_id} {c.phase} [{c.t0_s:.1f}, {c.t1_s:.1f}] 保障方式为 {c.mode}")
        for ph in s.phases:
            if ph.kind not in _KINDS or ph.t1_s - ph.t0_s <= 1e-9:
                continue
            ts = np.arange(ph.t0_s, ph.t1_s, step_s).tolist() + [ph.t1_s]
            for t in ts:
                n_samples += 1
                cov = [c for c in ss if c.t0_s - tol_s <= t <= c.t1_s + tol_s]
                if not cov:
                    viol.append(f"C1 {s.sortie_id} t={t:.1f} 无保障记录（{ph.kind}）")
                    continue
                p = _pos(ph, t)
                d_ok = link_ok(scn, "direct", G, p, lim)
                good = False
                for c in cov:
                    if c.mode == "直连" and d_ok:
                        good = True
                    elif c.mode == "中继":
                        r = relays.get(c.relay_sortie_id)
                        if r is None:
                            continue
                        n_relay_samples += 1
                        R = (r.lon, r.lat, r.hover_alt_m)
                        if r.relay_sortie_id not in bh_cache:
                            bh_cache[r.relay_sortie_id] = link_ok(scn, "backhaul", R, G, lim)
                        in_srv = r.link_ready_s - tol_s <= t <= r.service_end_s + tol_s
                        if in_srv and bh_cache[r.relay_sortie_id] and link_ok(scn, "access", R, p, lim):
                            good = True
                            if d_ok:
                                warn_relay_when_direct += step_s
                if not good:
                    viol.append(f"C2 {s.sortie_id} t={t:.1f} {cov[0].phase} {cov[0].mode} 不可用")
    # 中继架次
    rt = scn.relay_type
    for r in sol.relays:
        e = _relay_energy(scn, r)
        if e > rt.energy_avail_kwh + 1e-6:
            viol.append(f"C3 {r.relay_sortie_id} 能耗 {e:.4f} kWh 超过 {rt.energy_avail_kwh:.2f}")
        if abs(e - r.energy_kwh) > 1e-4:
            viol.append(f"C3 {r.relay_sortie_id} 能耗记录 {r.energy_kwh:.4f} 与重算 {e:.4f} 不符")
        soc = 1 - e / rt.energy_kwh
        if soc < rt.return_soc_min - 1e-9:
            viol.append(f"C3 {r.relay_sortie_id} 返航 SOC {soc:.3f} < {rt.return_soc_min}")
        rr, cc = math.floor((scn.dem.y0 - r.lat) / scn.dem.px), math.floor((r.lon - scn.dem.x0) / scn.dem.px)
        nr, nc = scn.dem.z.shape
        if not (0 <= rr < nr and 0 <= cc < nc):
            viol.append(f"C3 {r.relay_sortie_id} 悬停点不在 DEM 范围内")
        else:
            h = float(scn.dem.z[rr, cc])
            if not (h < r.hover_alt_m <= h + rt.max_hover_agl_m + 1e-6):
                viol.append(f"C3 {r.relay_sortie_id} 悬停海拔 {r.hover_alt_m:.1f} 不在 ({h:.1f}, {h + 300:.1f}]")
        if abs((r.link_ready_s - r.arrive_s) - rt.link_setup_s) > 1e-6:
            viol.append(f"C3 {r.relay_sortie_id} 建链时长不是 {rt.link_setup_s} s")
        if r.service_end_s < r.link_ready_s - 1e-6 or r.return_s < r.service_end_s:
            viol.append(f"C3 {r.relay_sortie_id} 时间线不自洽")
    by_relay, by_module = defaultdict(list), defaultdict(list)
    for r in sol.relays:
        by_relay[r.relay_id].append(r)
        by_module[r.module_id].append(r)
    for rid, lst in by_relay.items():
        lst.sort(key=lambda x: x.start_s)
        for a, b in zip(lst[:-1], lst[1:], strict=False):
            if b.start_s < a.return_s + rt.turnaround_s - tol_s:
                viol.append(f"C4 中继机 {rid}：{b.relay_sortie_id} 开始早于上一架次返回 + {rt.turnaround_s} s")
    for mid, lst in by_module.items():
        lst.sort(key=lambda x: x.start_s)
        for a, b in zip(lst[:-1], lst[1:], strict=False):
            ready = a.return_s + charge_time(1 - _relay_energy(scn, a) / rt.energy_kwh, rt.t_full_s)
            if b.start_s < ready - tol_s:
                viol.append(f"C5 组件 {mid}：{b.relay_sortie_id} 开始于 {b.start_s:.1f}，组件 {ready:.1f} 才充满")
    return {"ok": not viol, "n_violations": len(viol), "violations": viol[:200], "n_samples": n_samples,
            "n_relay_samples": n_relay_samples, "relay_while_direct_s": warn_relay_when_direct,
            "n_sorties": len(sol.sorties), "n_relays": len(sol.relays), "step_s": step_s}
