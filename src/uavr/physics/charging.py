"""两阶段等效充电模型（口径 §4.1）。"""
from __future__ import annotations


def charge_time_s(soc_end: float, t_full_s: float) -> float:
    """从返回时 SOC 充到 100% 所需时间。SOC 以小数计。"""
    s = min(max(soc_end, 0.0), 1.0)
    if s < 0.90:
        return t_full_s * (0.65 * (0.90 - s) / 0.90 + 0.35)
    return t_full_s * 0.35 * (1.0 - s) / 0.10
