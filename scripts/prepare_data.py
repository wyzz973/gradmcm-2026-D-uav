"""数据预处理与清洗：原始数据 → data/processed/（含数据质量报告）。

用法：uv run python scripts/prepare_data.py
"""
from uavr.config import get_paths
from uavr.io.cleaning import run_cleaning


def main() -> None:
    log = run_cleaning(strict=True)
    df = log.frame()
    print(df.status.value_counts().to_string())
    for r in df[df.status.isin(["WARN", "FAIL", "INFO"])].itertuples():
        print(f"[{r.status}] {r.cid} {r.item}：{r.detail}")
    print(f"输出目录：{get_paths().processed}")


if __name__ == "__main__":
    main()
