"""数据路径配置。数据位置变化时只改这里（或设置环境变量），然后重新运行 ``python make_all.py``。

绘图脚本从这些位置实时读取数据，不在代码里写死结果数值。
运行方式（在 绘图/ 下）：uv run --project .. python make_all.py
"""
from __future__ import annotations

import os
from pathlib import Path

PLOT = Path(__file__).resolve().parent          # 绘图/
REPO = PLOT.parent                              # uav_rescue/
OUTPUT = PLOT / "output"                        # 成图：output/q1/*.png|pdf 与 stats.json
CACHE = PLOT / "cache"                          # 中间缓存（不入库，可随时删除）

# 正式结果（仓库内）。问题一正式版本：git 标签 q1-v1.0，计算口径 v1.1（docs/01_计算口径.md）。
RESULTS = {
    "q1": REPO / "results" / "q1",
}

# 规范化数据（由 make data 生成，只读）与地理图层
PROCESSED = REPO / "data" / "processed"
GEO = PROCESSED / "geo"

# 原始数据（仓库外，只读）。可用环境变量 RAW_DATA 覆盖。
RAW = Path(os.environ.get("RAW_DATA", REPO.parent / "数据")).expanduser()
