"""按官方模板导出提交结果（results/submission/结果提交.xlsx）。

以模板为底稿，只改写对应工作表的数据区（保留表头与格式）；多次导出可逐问累加。
"""
from __future__ import annotations

import shutil
from pathlib import Path

import openpyxl

from ..config import get_paths, load_config
from ..domain.solution import Solution

SUBMISSION_NAME = "结果提交.xlsx"


def submission_path() -> Path:
    return get_paths().results / "submission" / SUBMISSION_NAME


def _open_submission() -> tuple[openpyxl.Workbook, Path]:
    out = submission_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        shutil.copyfile(get_paths().template, out)
    return openpyxl.load_workbook(out), out


def _reset_sheet(ws, n_cols: int) -> None:
    for row in ws.iter_rows(min_row=2, max_row=max(ws.max_row, 2), max_col=n_cols):
        for c in row:
            c.value = None


def export_q1(sol: Solution) -> Path:
    fmt = load_config()["output"]
    wb, out = _open_submission()
    ws = wb["Q1_单点组批"]
    header = [c.value for c in ws[1]][:9]
    assert header[0] == "架次编号" and header[8] == "返航SOC（%）", header
    _reset_sheet(ws, 9)
    for k, s in enumerate(sol.sorties, start=2):
        st = s.stops[0]
        vals = [s.sortie_id, st.area_id, s.type_id, ",".join(st.box_ids), round(s.weight_kg, 3),
                round(s.volume_m3, 3), round(s.duration_s, fmt["time_decimals"]),
                round(s.energy_kwh, fmt["energy_decimals"]), round(100 * s.soc_end, fmt["soc_decimals"])]
        for j, v in enumerate(vals, start=1):
            ws.cell(row=k, column=j, value=v)
    wb.save(out)
    return out
