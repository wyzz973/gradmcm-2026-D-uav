"""问题一全部图：在 绘图/ 下运行 ``uv run --project .. python -m q1.run [编号 ...]``，不带编号则全部重画。

只给编号时只导入对应模块（编号段见 _GROUPS），某个模块暂时出错不影响其他模块出图。
"""
import importlib
import sys
import traceback

# 模块 → 编号段（与 候选图清单.md 的 A–F 分组一致）
_GROUPS = [("scene", 1, 7), ("payload", 8, 14), ("packing", 15, 23), ("tradeoff", 24, 32),
           ("reserve", 33, 42), ("validation", 43, 48)]


def _module_of(fid: str) -> str | None:
    try:
        k = int(fid.split("-")[1])
    except (IndexError, ValueError):
        return None
    return next((m for m, lo, hi in _GROUPS if lo <= k <= hi), None)


def _modules(names):
    out = []
    for n in names:
        try:
            out.append(importlib.import_module(f"q1.{n}"))
        except ModuleNotFoundError as e:
            if e.name != f"q1.{n}":
                raise
        except Exception:                      # noqa: BLE001  某模块出错时报告并跳过
            print(f"[q1] 模块 q1.{n} 导入失败：\n{traceback.format_exc(limit=3)}")
    return out


def all_figs(names=None):
    for m in _modules(names or [g[0] for g in _GROUPS]):
        yield from m.FIGS


def main(argv=None):
    want = set(sys.argv[1:] if argv is None else argv)
    names = sorted({_module_of(f) for f in want} - {None}, key=[g[0] for g in _GROUPS].index) if want else None
    figs = list(all_figs(names))
    known = {fid for fid, _ in figs}
    for fid in sorted(want - known):
        print(f"[q1] 未知编号：{fid}")
    for fid, fn in figs:
        if not want or fid in want:
            fn()


if __name__ == "__main__":
    main()
