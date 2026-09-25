"""数据读取。所有函数只读原文件、不修改任何结果；慢的解码结果缓存到 cache/（删除后自动重建）。

项目专用的读取函数写在文件末尾，一问一节，统一加 @lru_cache，
绘图模块只通过这里取数据，数据位置变化时只需改 config.py。
"""
from __future__ import annotations

import hashlib
import json
import pickle
import subprocess
from functools import cache, lru_cache  # noqa: F401  项目读取函数使用
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

# ---------------------------------------------------------------------------
# 通用
# ---------------------------------------------------------------------------

class _SafeUnpickler(pickle.Unpickler):
    """只放行 numpy 数组相关的全局对象，避免反序列化时执行任意代码（竞赛、外部数据常给 PKL）。

    PKL 里还有其他类型（如 pandas 对象）时，确认来源可信后把对应 (模块, 名称) 加入 OK。
    """
    OK = {("numpy", "dtype"), ("numpy", "ndarray"), ("numpy", "asarray"),
          ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
          ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
          ("numpy._core.numeric", "_frombuffer"), ("numpy.core.numeric", "_frombuffer")}

    def find_class(self, module, name):
        if (module, name) not in self.OK:
            raise pickle.UnpicklingError(f"已拦截的全局对象 {module}.{name}")
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):          # numpy 2 生成的 PKL 在 numpy 1.x 下读取
            return super().find_class(module.replace("numpy._core", "numpy.core"), name)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_table(path: Path, **kw) -> pd.DataFrame:
    """按后缀读取表格：csv/txt、tsv、xlsx/xls、parquet、json。"""
    p = Path(path)
    s = p.suffix.lower()
    if s in (".csv", ".txt"):
        return pd.read_csv(p, **kw)
    if s == ".tsv":
        return pd.read_csv(p, sep="\t", **kw)
    if s in (".xlsx", ".xls"):
        return pd.read_excel(p, **kw)
    if s == ".parquet":
        return pd.read_parquet(p, **kw)
    if s == ".json":
        return pd.read_json(p, **kw)
    raise ValueError(f"不认识的表格格式：{p}")


def cache_path(name: str) -> Path:
    C.CACHE.mkdir(parents=True, exist_ok=True)
    return C.CACHE / name


def cache_key(*parts) -> str:
    """稳定的缓存键。不要用 Python 内置 hash()：它每次运行都会随机化。"""
    return hashlib.md5("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 原始音视频（需要 ffmpeg / opencv-python，用到时再装）
# ---------------------------------------------------------------------------

def decode_audio(video: Path, sr: int = 16000) -> np.ndarray:
    """FFmpeg 解码为单声道 float32 PCM，结果缓存为 .npy。"""
    key = cache_path(f"audio_{cache_key(video, sr)}.npy")
    if key.exists():
        return np.load(key)
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    y = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, dtype=np.float32).copy()
    np.save(key, y)
    return y


def read_frames(video: Path, times_s) -> list:
    """按时间（秒）读取真实视频帧（RGB 数组）；读不到的时刻返回 None。"""
    import cv2
    cap = cv2.VideoCapture(str(video))
    out = []
    for t in times_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, frame = cap.read()
        out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None)
    cap.release()
    return out


# ---------------------------------------------------------------------------
# 项目数据（按问题分节。示例：）
# ---------------------------------------------------------------------------

# @lru_cache(None)
# def q1_index() -> pd.DataFrame:
#     """问题一样本索引。"""
#     return read_table(C.RESULTS["q1"] / "index.csv")


# ---------------------------------------------------------------------------
# 本项目（D 题）通用：场景、航段、地理图层（通过 uavr 包读取，与求解代码同一口径）
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def scenario():
    from uavr.io.dataset import load_scenario

    return load_scenario()


@lru_cache(maxsize=1)
def arcs():
    from uavr.physics.arcs import get_arcs

    return get_arcs(scenario())


@cache
def geo_layer(name: str) -> dict:
    """data/processed/geo/<name>.geojson：boundary、roads、settlements、water_surfaces、waterways。"""
    return read_json(C.GEO / f"{name}.geojson")


@cache
def processed(name: str) -> pd.DataFrame:
    return pd.read_csv(C.PROCESSED / name, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 问题一（正式版本：results/q1，git 标签 q1-v1.0）
# ---------------------------------------------------------------------------
@cache
def q1_table(name: str) -> pd.DataFrame:
    """results/q1/<name>，如 q1_qstar.csv、q1_rho_steps.csv。"""
    return pd.read_csv(C.RESULTS["q1"] / name, encoding="utf-8-sig")


@cache
def q1_solution(plan_id: str = "mixed_lex"):
    from uavr.domain.solution import Solution

    return Solution.from_json(C.RESULTS["q1"] / f"q1_solution_{plan_id}.json")


@lru_cache(maxsize=1)
def q1_summary() -> dict:
    return read_json(C.RESULTS["q1"] / "q1_summary.json")


# ---------------------------------------------------------------------------
# 问题二至四（正式版本：results/q2、q3、q4，git 标签 q2-v1.0、q3-v1.0、q4-v1.0）
# ---------------------------------------------------------------------------
@cache
def table(question: str, name: str) -> pd.DataFrame:
    """results/<question>/<name> 的 CSV（utf-8-sig）。question 取 config.RESULTS 的键：q2、q3、q3comm、q4。

    例：table("q2", "q2_sorties.csv")、table("q2", "bounds/cg_history.csv")、table("q3comm", "direct_arcs.csv")。
    """
    return pd.read_csv(C.RESULTS[question] / name, encoding="utf-8-sig")


@cache
def result_json(question: str, name: str):
    """results/<question>/<name> 的 JSON（如 q2_summary.json、station_selection.json、q4_summary.json）。"""
    return read_json(C.RESULTS[question] / name)


@cache
def solution(question: str, plan_id: str = "main"):
    """问题二、三的方案（uavr.domain.solution.Solution）：results/<q>/<q>_solution_<plan_id>.json。

    问题二：main（正式）、alns；问题三：main（正式）、seq、joint、alt。
    Solution.sorties[i].phases 为逐阶段时间线（kind、t0_s、t1_s、经纬度、高度、载荷、能耗、SOC）；
    问题三另有 relays（中继架次）与 comm（通信保障记录）。
    """
    from uavr.domain.solution import Solution

    return Solution.from_json(C.RESULTS[question] / f"{question}_solution_{plan_id}.json")
