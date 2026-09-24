"""航段几何（口径 §2.2–2.3）：水平距离、经过像元、巡航海拔、爬升与下降高度。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..domain.entities import Scenario
from ..geo.projection import geodesic_distance
from ..geo.traverse import CellPath, traverse


@dataclass(frozen=True)
class Arc:
    i: str
    j: str
    d_m: float                 # 水平距离（WGS84 测地线）
    max_dem_m: float           # 经过像元的最大 DEM
    cruise_alt_m: float        # 巡航海拔 H = max_dem + 50
    z_from_m: float            # 起点作业高度
    z_to_m: float              # 终点作业高度
    climb_m: float             # h⁺
    descent_m: float           # h⁻
    n_cells: int
    ctrl_t: float              # 控制性像元（最高点）在航段上的位置参数 0–1
    ctrl_lon: float
    ctrl_lat: float

    @property
    def key(self) -> tuple[str, str]:
        return self.i, self.j


def build_arc(scn: Scenario, i: str, j: str) -> tuple[Arc, CellPath]:
    a, b = scn.nodes[i], scn.nodes[j]
    path = traverse(scn.dem, a.lon, a.lat, b.lon, b.lat)
    z = path.values(scn.dem)
    k = int(np.argmax(z))
    hmax = float(z[k])
    H = hmax + scn.const.cruise_clearance_m
    t_mid = 0.5 * (path.t_in[k] + path.t_out[k])
    lon_c, lat_c = scn.dem.cell_center(path.rows[k], path.cols[k])
    d = geodesic_distance(a.lon, a.lat, b.lon, b.lat)
    climb, descent = H - a.op_alt_m, H - b.op_alt_m
    if climb < 0 or descent < 0:
        raise ValueError(f"航段 {i}->{j} 出现负的爬升/下降高度（{climb:.1f}, {descent:.1f}）")
    return Arc(i, j, d, hmax, H, a.op_alt_m, b.op_alt_m, climb, descent, len(path), float(t_mid),
               float(lon_c), float(lat_c)), path


_CACHE: dict[int, tuple[dict[tuple[str, str], Arc], dict[tuple[str, str], CellPath]]] = {}


def _all_arcs(scn: Scenario) -> tuple[dict[tuple[str, str], Arc], dict[tuple[str, str], CellPath]]:
    key = id(scn)
    if key not in _CACHE:
        ids = [scn.depot_id] + scn.area_ids
        arcs, paths = {}, {}
        for i in ids:
            for j in ids:
                if i != j:
                    arcs[(i, j)], paths[(i, j)] = build_arc(scn, i, j)
        _CACHE[key] = (arcs, paths)
    return _CACHE[key]


def get_arcs(scn: Scenario) -> dict[tuple[str, str], Arc]:
    return _all_arcs(scn)[0]


def get_arc_paths(scn: Scenario) -> dict[tuple[str, str], CellPath]:
    return _all_arcs(scn)[1]


def arcs_frame(arcs: dict[tuple[str, str], Arc]) -> pd.DataFrame:
    return pd.DataFrame([a.__dict__ for a in arcs.values()])


def arc_profile(scn: Scenario, arc: Arc, path: CellPath) -> pd.DataFrame:
    """沿航段的地形剖面（按经过像元），供出图：s_in/s_out 为距起点的水平距离。"""
    return pd.DataFrame({
        "s_in_m": path.t_in * arc.d_m,
        "s_out_m": path.t_out * arc.d_m,
        "dem_m": path.values(scn.dem),
        "row": path.rows,
        "col": path.cols,
    })
