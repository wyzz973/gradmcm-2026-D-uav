"""三维组全部图：在 绘图/ 下运行 ``uv run --extra viz --project .. python -m scene3d.run [编号 ...]``，不带编号则全部重画。

依赖可选组 viz（pyvista）；未安装时只打印提示、不报错（make_all.py 默认环境里也能安全调用）。
"""
import importlib
import sys

_MODULES = ["terrain", "schedule", "comm", "partition"]


def main(argv=None):
    try:
        import pyvista  # noqa: F401
    except ModuleNotFoundError:
        print("[3d] 未安装 pyvista，跳过三维组（uv run --extra viz --project .. python -m scene3d.run）")
        return
    want = set(sys.argv[1:] if argv is None else argv)
    figs = [f for m in _MODULES for f in importlib.import_module(f"scene3d.{m}").FIGS]
    figs.sort(key=lambda f: f[0])
    for fid in sorted(want - {f for f, _ in figs}):
        print(f"[3d] 未知编号：{fid}")
    for fid, fn in figs:
        if not want or fid in want:
            fn()


if __name__ == "__main__":
    main()
