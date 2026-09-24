"""原始数据读取：只负责"读出来"，不做业务判断（校验与派生在 cleaning.py）。

原始 xlsx 的版式：一个工作表里有多个分段，每段一行标题（合并单元格）+ 一行表头 + 若干数据行，
段与段之间空一行。这里按标题文字定位分段，按表头映射到规范字段名。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import scipy.io as sio

from . import schema as S


# ---------------------------------------------------------------------------
# xlsx 通用工具
# ---------------------------------------------------------------------------
def _sheet_rows(path: Path, sheet: str | None = None) -> list[list[object]]:
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb[sheet] if sheet else wb.worksheets[0]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    wb.close()
    return rows


def _is_empty(row: list[object]) -> bool:
    return all(v is None or (isinstance(v, str) and not v.strip()) for v in row)


def _section(rows: list[list[object]], title: str | None, colmap: dict[str, str]) -> pd.DataFrame:
    """取出一个分段。title=None 表示第一行就是表头。"""
    if title is None:
        h = 0
    else:
        idx = [i for i, r in enumerate(rows) if r and isinstance(r[0], str) and r[0].strip() == title]
        if len(idx) != 1:
            raise ValueError(f"分段标题 {title!r} 出现 {len(idx)} 次")
        h = idx[0] + 1
    header = [S.normalize_header(v) for v in rows[h]]
    data = []
    for r in rows[h + 1:]:
        if _is_empty(r):
            break
        data.append(r)
    df = pd.DataFrame(data, columns=header)
    df = df.loc[:, [c for c in df.columns if c]]  # 去掉空表头列
    unknown = [c for c in df.columns if c not in colmap]
    if unknown:
        raise ValueError(f"分段 {title!r} 出现未登记的表头：{unknown}")
    missing = [k for k in colmap if k not in df.columns]
    if missing:
        raise ValueError(f"分段 {title!r} 缺少表头：{missing}")
    df = df.rename(columns=colmap)
    for c in df.columns:  # 去掉字符串首尾空白（兼容 pandas 3 的 str dtype）
        df[c] = df[c].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


# ---------------------------------------------------------------------------
# 基础参数数据
# ---------------------------------------------------------------------------
def read_nodes(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = _sheet_rows(path)
    depot = _section(rows, "调度中心", S.DEPOT_COLS)
    areas = _section(rows, "服务区", S.AREA_COLS)
    return depot, areas


def read_demand(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = _section(_sheet_rows(path, "数据"), None, S.DEMAND_SUMMARY_COLS)
    boxes = _section(_sheet_rows(path, "逐箱货箱清单"), None, S.BOX_COLS)
    return summary, boxes


def read_transport(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = _sheet_rows(path)
    types = _section(rows, "三类机型参数", S.TRANSPORT_TYPE_COLS)
    drones = _section(rows, "逐架无人机清单", S.DRONE_COLS)
    batteries = _section(rows, "共享电池库存", S.BATTERY_INV_COLS)
    return types, drones, batteries


def read_relay(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = _sheet_rows(path)
    types = _section(rows, "中继机型参数", S.RELAY_TYPE_COLS)
    relays = _section(rows, "逐架中继无人机清单", S.RELAY_COLS)
    modules = _section(rows, "共享能源组件库存", S.MODULE_INV_COLS)
    return types, relays, modules


def read_comm(path: Path) -> pd.DataFrame:
    """通信参数长表：category, param, symbol, value。"""
    rows = _sheet_rows(path)
    h = next(i for i, r in enumerate(rows) if r and r[0] == "参数类别")
    out = []
    for r in rows[h + 1:]:
        if _is_empty(r):
            break
        cat, name, _merged, symbol, value = (list(r) + [None] * 5)[:5]
        out.append({
            "category_cn": str(cat).strip(),
            "param_cn": str(name).strip(),
            "symbol": None if symbol is None else str(symbol).strip(),
            "value": value,
        })
    df = pd.DataFrame(out)
    df["category"] = df["category_cn"].map(lambda s: S.COMM_CATEGORY.get(S.normalize_header(s)))
    df["param"] = df["param_cn"].map(lambda s: S.COMM_PARAM.get(S.normalize_header(s)))
    return df


# ---------------------------------------------------------------------------
# DEM
# ---------------------------------------------------------------------------
def read_dem_mat(path: Path) -> dict:
    m = sio.loadmat(path)
    tr = m["transform"].ravel().astype(float)  # GDAL 仿射：(a, b, c, d, e, f)
    return {
        "dem": m["dem"].astype(np.float64),
        "lat": m["latitude"].ravel().astype(float),
        "lon": m["longitude"].ravel().astype(float),
        "transform": tr,
        "nodata": float(np.asarray(m["nodata"]).ravel()[0]),
        "epsg": int(np.asarray(m["epsg_code"]).ravel()[0]),
    }


def read_dem_tif(path: Path) -> dict:
    import tifffile

    with tifffile.TiffFile(path) as t:
        page = t.pages[0]
        arr = page.asarray().astype(np.float64)
        tags = {tag.name: tag.value for tag in page.tags.values()}
    scale = tags.get("ModelPixelScaleTag")
    tie = tags.get("ModelTiepointTag")
    nodata = tags.get("GDAL_NODATA")
    # GeoKeyDirectory：头 4 个数后每 4 个一组 (key, location, count, value)；1025 = GTRasterTypeGeoKey
    keys = tags.get("GeoKeyDirectoryTag") or ()
    geokeys = {keys[i]: keys[i + 3] for i in range(4, len(keys) - 3, 4)}
    return {
        "dem": arr,
        "pixel_scale": tuple(float(v) for v in scale) if scale else None,
        "tiepoint": tuple(float(v) for v in tie) if tie else None,
        "raster_type": {1: "PixelIsArea", 2: "PixelIsPoint"}.get(geokeys.get(1025), "unknown"),
        "epsg": geokeys.get(2048),
        "nodata": float(nodata) if nodata not in (None, "") else None,
    }


# ---------------------------------------------------------------------------
# 地理 CSV 与交互地图
# ---------------------------------------------------------------------------
def read_geo_csv(path: Path, colmap: dict[str, str]) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    missing = [k for k in colmap if k not in df.columns]
    if missing:
        raise ValueError(f"{path.name} 缺少列 {missing}")
    return df.rename(columns=colmap)[list(colmap.values())]


def read_html_layers(path: Path) -> dict[str, dict]:
    """提取交互地图中 `const NAME = {"type":"FeatureCollection", ...};` 形式嵌入的 GeoJSON。"""
    text = path.read_text(encoding="utf-8")
    layers: dict[str, dict] = {}
    for m in re.finditer(r"const\s+(\w+)\s*=\s*\{\"type\":\"FeatureCollection\"", text):
        name = m.group(1)
        i = text.index("{", m.start())
        depth, j, in_str, esc = 0, i, False, False
        while True:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        layers[name] = json.loads(text[i:j + 1])
    return layers
