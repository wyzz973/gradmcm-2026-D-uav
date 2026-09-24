"""问题一全部图：在 绘图/ 下运行 ``python -m q1.run [编号 ...]``，不带编号则全部重画。"""
import sys

from q1 import example  # 按类别拆分模块后在这里登记，例如 overview、quality、features

MODULES = [example]


def all_figs():
    for m in MODULES:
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
