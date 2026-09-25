"""一键重绘全部论文插图：在 绘图/ 目录下运行 ``python make_all.py [q1 q2 ... 3d]``。

不带参数时重画所有含 run.py 的问题目录，再画三维组（scene3d，需可选组 viz；没装 pyvista 时跳过）。
所有图都从数据实时计算，数据更新后重新运行即可。
"""
import importlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def discover():
    """找出 q1、q2…… 等含 run.py 的问题目录，按编号排序。"""
    dirs = [p.parent.name for p in ROOT.glob("q*/run.py")]
    return sorted(dirs, key=lambda s: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)])


if __name__ == "__main__":
    args = sys.argv[1:]
    for q in [a for a in args if a != "3d"] if args else discover():
        importlib.import_module(f"{q}.run").main([])     # 空列表 = 该问全部图
    if not args or "3d" in args:
        importlib.import_module("scene3d.run").main([])
