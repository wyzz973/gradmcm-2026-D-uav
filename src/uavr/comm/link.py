"""链路预算与可用性判定（口径 §6.3）。

FSPL = 32.45 + 20·lg f(MHz) + 20·lg D(km)，D 为三维直线距离；总损耗 L = FSPL + 10·b（b 为视距遮挡 0/1）。
链路可用 ⇔ L ≤ 双向门限。由于 FSPL 随 D 单调，等价于两个距离阈值：
    视距时 D ≤ D_los，遮挡时 D ≤ D_obs（D_obs = D_los · 10^(−L_obs/20)）。

三类链路（门限来自 data/processed/link_budgets.csv，按附录 3 由发射功率、天线增益、接收门限和系统损耗算出）：
    direct   运输机 ↔ G01          122 dB
    access   运输机 ↔ 中继接入端    116 dB
    backhaul 中继回传端 ↔ G01       126 dB
点坐标一律为 (lon, lat, alt_m)；水平距离取 WGS84 测地线长度（口径 §2.1）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
from pyproj import Geod

from ..domain.entities import Scenario
from .los import mva_exact

_GEOD = Geod(ellps="WGS84")
LINK_KEYS = {"direct": "UAV-G01", "access": "UAV-RELAY_ACCESS", "backhaul": "RELAY_BACKHAUL-G01"}


@dataclass(frozen=True)
class LinkSpec:
    kind: str
    l_max_db: float            # 双向门限（两个方向允许损耗的较小者）
    d_los_m: float             # 视距时的最远距离
    d_obs_m: float             # 被遮挡时的最远距离


@cache
def _default_scenario() -> Scenario:
    from ..io.dataset import load_scenario
    return load_scenario()


def scenario(scn: Scenario | None = None) -> Scenario:
    return scn if scn is not None else _default_scenario()


def fspl0_db(freq_mhz: float) -> float:
    """1 km 处的自由空间损耗 32.45 + 20·lg f。"""
    return 32.45 + 20.0 * math.log10(freq_mhz)


def fspl_db(d_km, freq_mhz: float = 2400.0):
    return fspl0_db(freq_mhz) + 20.0 * np.log10(np.asarray(d_km, float))


_SPECS: dict[int, dict[str, LinkSpec]] = {}


def link_specs(scn: Scenario | None = None) -> dict[str, LinkSpec]:
    scn = scenario(scn)
    key = id(scn)
    if key not in _SPECS:
        f0 = fspl0_db(scn.comm.freq_mhz)
        out = {}
        for kind, lk in LINK_KEYS.items():
            L = scn.comm.links[lk].l_max_db
            d_los = 1000.0 * 10 ** ((L - f0) / 20.0)
            d_obs = 1000.0 * 10 ** ((L - scn.comm.l_obs_db - f0) / 20.0)
            out[kind] = LinkSpec(kind, float(L), d_los, d_obs)
        _SPECS[key] = out
    return _SPECS[key]


def gateway(scn: Scenario | None = None) -> tuple[float, float, float]:
    scn = scenario(scn)
    return scn.depot.lon, scn.depot.lat, scn.gateway_alt_m


def horizontal_m(lon1, lat1, lon2, lat2):
    """测地线水平距离（米），支持数组广播。"""
    lon1, lat1, lon2, lat2 = np.broadcast_arrays(*(np.asarray(v, float) for v in (lon1, lat1, lon2, lat2)))
    return _GEOD.inv(lon1, lat1, lon2, lat2)[2]


def dist3d_m(p, q) -> float:
    dh = float(horizontal_m(p[0], p[1], q[0], q[1]))
    return math.hypot(dh, q[2] - p[2])


def path_loss_db(p, q, scn: Scenario | None = None) -> tuple[float, bool, float]:
    """两点之间的总路径损耗（dB）、是否遮挡、三维距离（m）。"""
    scn = scenario(scn)
    blocked = q[2] < mva_exact(scn.dem, p, (q[0], q[1]))
    d = max(dist3d_m(p, q), 1e-6)
    loss = float(fspl_db(d / 1000.0, scn.comm.freq_mhz)) + (scn.comm.l_obs_db if blocked else 0.0)
    return loss, bool(blocked), d


def link_ok(kind: str, p, q, scn: Scenario | None = None) -> bool:
    """两点链路是否可用（kind ∈ direct / access / backhaul）。p、q 为 (lon, lat, alt)。"""
    spec = link_specs(scn)[kind]
    loss, _, _ = path_loss_db(p, q, scn)
    return loss <= spec.l_max_db + 1e-9


def ok_from(visible, d3_m, spec: LinkSpec):
    """由"是否视距"与三维距离判定可用：视距时 D ≤ D_los，否则 D ≤ D_obs（数组化）。"""
    d3 = np.asarray(d3_m, float)
    return np.where(np.asarray(visible, bool), d3 <= spec.d_los_m, d3 <= spec.d_obs_m)
