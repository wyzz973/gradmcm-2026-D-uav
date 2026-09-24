"""问题一全部图：在 绘图/ 下运行 ``uv run --project .. python -m q1.run [编号 ...]``，不带编号则全部重画。"""
import importlib
import sys

_NAMES = ["scene", "payload", "packing", "tradeoff", "reserve", "validation"]


def _modules():
    out = []
    for n in _NAMES:
        try:
            out.append(importlib.import_module(f"q1.{n}"))
        except ModuleNotFoundError as e:
            if e.name != f"q1.{n}":
                raise
    return out


def all_figs():
    for m in _modules():
        yield from m.FIGS


def main(argv=None):
    want = set(sys.argv[1:] if argv is None else argv)
    known = {fid for fid, _ in all_figs()}
    for fid in sorted(want - known):
        print(f"[q1] 未知编号：{fid}")
    for fid, fn in all_figs():
        if not want or fid in want:
            fn()


if __name__ == "__main__":
    main()
