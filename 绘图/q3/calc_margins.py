"""问题三：独立校验采样点（0.5 s 步长）的链路余量，供 Q3-07、Q3-25、Q3-26、Q3-27 共用。

余量（dB）= 允许损耗 − 实际损耗。实际损耗按附录 3 的自由空间损耗，遮挡时另加 10 dB；允许损耗取两个方向的较小值。
等价写法：余量 = 20·log10(d_lim / d)，d_lim 为该链路在视距 / 遮挡下的最远距离。余量 ≥ 0 即链路可用。
视距判定与距离用独立校验器 uavr.checker.q3_comm 的实现（不调用求解用的通信库），与 70 107 个校验采样点一一对应。
结果缓存为 cache/q3_link_margins.csv.gz（删除后自动重算，约 1–2 min）。
"""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import pandas as pd

from common import io
from q3 import data as D

CACHE_NAME = "q3_link_margins_v1.csv.gz"
KINDS = ("climb", "cruise", "descent", "handover")


def _allowed_db(scn) -> dict[str, float]:
    """三类链路的允许损耗（dB，两个方向取小）。"""
    ep = scn.comm.endpoints

    def allow(a, b):
        return (ep[a].tx_power_dbm + ep[a].antenna_gain_dbi + ep[b].antenna_gain_dbi - scn.comm.l_sys_db
                - ep[b].rx_threshold_dbm)

    pairs = {"direct": ("UAV", "G01"), "access": ("UAV", "RELAY_ACCESS"), "backhaul": ("RELAY_BACKHAUL", "G01")}
    return {k: min(allow(a, b), allow(b, a)) for k, (a, b) in pairs.items()}


def _loss_db(scn, d_m: float, blocked: bool) -> float:
    return 32.45 + 20 * math.log10(scn.comm.freq_mhz) + 20 * math.log10(max(d_m, 1.0) / 1000) + (
        scn.comm.l_obs_db if blocked else 0.0)


@cache
def allowed_db() -> dict[str, float]:
    return _allowed_db(io.scenario())


def margins(step_s: float = 0.5) -> pd.DataFrame:
    """逐采样点：sortie_id、type_id、kind、t_s、lon、lat、alt_m、mode_key（direct / W / E / N）、relay_sortie_id；
    直连 d_direct_m、los_direct、loss_direct_db、m_direct_db；中继时另有 d_access_m、los_access、loss_access_db、
    m_access_db、m_backhaul_db；m_used_db = 实际所用保障方式的余量（中继取接入与回传的较小值）。"""
    f = io.cache_path(CACHE_NAME)
    if f.exists():
        return pd.read_csv(f)
    from uavr.checker.q3_comm import _d3, _pos, los_clear

    scn = io.scenario()
    allow = allowed_db()
    G = (scn.depot.lon, scn.depot.lat, scn.depot.elev_m + scn.comm.gateway_agl_m)
    sol = D.solution("main")
    relays = {r.relay_sortie_id: r for r in sol.relays}
    st = D.relay_station()
    bh = {}
    for rid, r in relays.items():
        R = (r.lon, r.lat, r.hover_alt_m)
        d = _d3(R, G)
        blocked = not los_clear(scn.dem, R, G)
        bh[rid] = (d, blocked, allow["backhaul"] - _loss_db(scn, d, blocked))
    comm = {}
    for c in sol.comm:
        comm.setdefault(c.sortie_id, []).append(c)
    rows = []
    for s in sol.sorties:
        segs = sorted(comm.get(s.sortie_id, []), key=lambda c: c.t0_s)
        for ph in s.phases:
            if ph.kind not in KINDS or ph.t1_s - ph.t0_s <= 1e-9:
                continue
            for t in np.arange(ph.t0_s, ph.t1_s, step_s).tolist() + [ph.t1_s]:
                cov = [c for c in segs if c.t0_s - 1e-6 <= t <= c.t1_s + 1e-6]
                c = next((x for x in cov if x.t0_s - 1e-6 <= t < x.t1_s - 1e-9), cov[-1] if cov else None)
                p = _pos(ph, t)
                d = _d3(G, p)
                blocked = not los_clear(scn.dem, G, p)
                ld = _loss_db(scn, d, blocked)
                row = {"sortie_id": s.sortie_id, "type_id": s.type_id, "kind": ph.kind, "t_s": round(t, 3),
                       "lon": p[0], "lat": p[1], "alt_m": p[2], "d_direct_m": d, "los_direct": not blocked,
                       "loss_direct_db": ld, "m_direct_db": allow["direct"] - ld,
                       "mode_key": None, "relay_sortie_id": None}
                if c is not None and c.mode == "中继":
                    r = relays[c.relay_sortie_id]
                    R = (r.lon, r.lat, r.hover_alt_m)
                    da = _d3(R, p)
                    ba = not los_clear(scn.dem, R, p)
                    la = _loss_db(scn, da, ba)
                    row.update({"mode_key": st[c.relay_sortie_id], "relay_sortie_id": c.relay_sortie_id,
                                "d_access_m": da, "los_access": not ba, "loss_access_db": la,
                                "m_access_db": allow["access"] - la, "m_backhaul_db": bh[c.relay_sortie_id][2],
                                "d_backhaul_m": bh[c.relay_sortie_id][0],
                                "los_backhaul": not bh[c.relay_sortie_id][1]})
                    row["m_used_db"] = min(row["m_access_db"], row["m_backhaul_db"])
                elif c is not None:
                    row["mode_key"] = "direct"
                    row["m_used_db"] = row["m_direct_db"]
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f, index=False)
    return df


if __name__ == "__main__":
    m = margins()
    print(len(m), m.mode_key.value_counts().to_dict())
    print("used margin min by mode:", m.groupby("mode_key").m_used_db.min().round(2).to_dict())
    print("allowed:", allowed_db())
