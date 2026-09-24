"""配置与路径管理。

所有路径相对项目根目录（含 pyproject.toml 的目录）解析；业务参数来自原始数据，
这里只读取口径常数与工程参数（configs/*.yaml）。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(*names: str) -> dict[str, Any]:
    """读取 base.yaml，再按顺序叠加指定的配置文件（如 "q1"）。"""
    cfg = yaml.safe_load((CONFIG_DIR / "base.yaml").read_text(encoding="utf-8"))
    for name in names:
        path = CONFIG_DIR / f"{name}.yaml"
        cfg = _deep_merge(cfg, yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    return cfg


@dataclass(frozen=True)
class Paths:
    raw_root: Path
    basic_dir: Path
    geo_dir: Path
    html_map: Path
    template: Path
    processed: Path
    interim: Path
    results: Path
    figures: Path
    experiments: Path

    # 原始文件
    @property
    def nodes_xlsx(self) -> Path:
        return self.basic_dir / "调度中心与服务区.xlsx"

    @property
    def demand_xlsx(self) -> Path:
        return self.basic_dir / "物资需求与配送时限.xlsx"

    @property
    def transport_xlsx(self) -> Path:
        return self.basic_dir / "运输无人机数据.xlsx"

    @property
    def relay_xlsx(self) -> Path:
        return self.basic_dir / "中继无人机数据.xlsx"

    @property
    def comm_xlsx(self) -> Path:
        return self.basic_dir / "通信链路参数.xlsx"

    @property
    def dem_mat(self) -> Path:
        return self.geo_dir / "数字高程模型数据（DEM）" / "镇龙乡及周边30米DEM.mat"

    @property
    def dem_tif(self) -> Path:
        return self.geo_dir / "数字高程模型数据（DEM）" / "镇龙乡及周边30米DEM.tif"

    @property
    def roads_csv(self) -> Path:
        return self.geo_dir / "道路" / "镇龙乡及周边道路.csv"

    @property
    def settlements_csv(self) -> Path:
        return self.geo_dir / "村镇点位" / "镇龙乡及周边村镇点位.csv"

    @property
    def water_csv(self) -> Path:
        return self.geo_dir / "水体（面）" / "镇龙乡及周边水体.csv"

    @property
    def waterways_csv(self) -> Path:
        return self.geo_dir / "水系（线）" / "镇龙乡及周边水系.csv"


@cache
def get_paths() -> Paths:
    p = load_config()["paths"]
    root = (PROJECT_ROOT / p["raw_root"]).resolve()
    return Paths(
        raw_root=root,
        basic_dir=root / p["basic_dir"],
        geo_dir=root / p["geo_dir"],
        html_map=root / p["html_map"],
        template=root / p["template"],
        processed=PROJECT_ROOT / p["processed"],
        interim=PROJECT_ROOT / p["interim"],
        results=PROJECT_ROOT / p["results"],
        figures=PROJECT_ROOT / p["figures"],
        experiments=PROJECT_ROOT / p["experiments"],
    )
