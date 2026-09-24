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


def _write_rows(ws, rows: list[list], n_cols: int) -> None:
    _reset_sheet(ws, n_cols)
    for k, vals in enumerate(rows, start=2):
        for j, v in enumerate(vals, start=1):
            ws.cell(row=k, column=j, value=v)


def export_q2(sol: Solution, sheet_sorties: str = "Q2_运输架次", sheet_boxes: str = "Q2_逐箱交付") -> Path:
    """问题二：运输架次表与逐箱交付表（问题三的运输部分不在模板中，另存 CSV）。"""
    fmt = load_config()["output"]
    td, ed = fmt["time_decimals"], fmt["energy_decimals"]
    wb, out = _open_submission()
    ws = wb[sheet_sorties]
    header = [c.value for c in ws[1]][:8]
    assert header[0] == "架次编号" and header[7] == "架次能耗（kWh）", header
    rows = [[s.sortie_id, s.drone_id, s.type_id, s.battery_id, round(s.start_s, td), "→".join(s.route),
             round(s.return_s, td), round(s.energy_kwh, ed)] for s in sol.sorties]
    _write_rows(ws, rows, 8)
    ws = wb[sheet_boxes]
    header = [c.value for c in ws[1]][:4]
    assert header[0] == "货箱编号" and header[3] == "交付完成时刻（s）", header
    order = {b: i for i, b in enumerate(sorted({b for s in sol.sorties for st in s.stops for b in st.box_ids}))}
    rows = sorted([[b, s.sortie_id, st.area_id, round(st.done_s, td)] for s in sol.sorties for st in s.stops
                   for b in st.box_ids], key=lambda r: order[r[0]])
    _write_rows(ws, rows, 4)
    wb.save(out)
    return out


def export_q3(sol: Solution) -> Path:
    """问题三：中继架次表与通信保障表。"""
    fmt = load_config()["output"]
    td, ed = fmt["time_decimals"], fmt["energy_decimals"]
    wb, out = _open_submission()
    ws = wb["Q3_中继架次"]
    header = [c.value for c in ws[1]][:11]
    assert header[0] == "中继架次编号" and header[10] == "架次能耗（kWh）", header
    rows = [[r.relay_sortie_id, r.relay_id, r.module_id, round(r.start_s, td), round(r.lon, 6), round(r.lat, 6),
             round(r.hover_alt_m, 1), round(r.link_ready_s, td), round(r.service_end_s, td), round(r.return_s, td),
             round(r.energy_kwh, ed)] for r in sol.relays]
    _write_rows(ws, rows, 11)
    ws = wb["Q3_通信保障"]
    header = [c.value for c in ws[1]][:6]
    assert header[0] == "运输架次编号" and header[5] == "中继架次编号", header
    rows = [[c.sortie_id, c.phase, round(c.t0_s, td), round(c.t1_s, td), c.mode, c.relay_sortie_id or ""]
            for c in sol.comm]
    _write_rows(ws, rows, 6)
    wb.save(out)
    return out


def export_q4(table) -> Path:
    """问题四：分区配置表（table 为按模板列序排列的 DataFrame）。"""
    wb, out = _open_submission()
    ws = wb["Q4_分区配置"]
    header = [c.value for c in ws[1]][:11]
    assert header[0] == "K（2或3）" and header[10] == "中继能源组件数", header
    rows = [list(r) for r in table.itertuples(index=False)]
    _write_rows(ws, rows, 11)
    wb.save(out)
    return out
