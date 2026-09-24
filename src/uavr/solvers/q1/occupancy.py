"""思路 6：资源占用统一度量——把能耗折算成电池充电占用时间，与无人机占用时间放在同一"时间货币"下比较。

无人机占用 = 架次往返时间；电池占用 = 往返时间 + 返回后充满时间（口径 §4.1–4.2）。
充电时间 t_chg = T_full·[0.2778 + 0.7222·E/E_use]（快充段，返回 SOC < 90%），
即每多耗 1 kWh 电池多占用 0.7222·T_full/E_use 秒：A 289 s、B 433 s、C 271 s。
"""
from __future__ import annotations

import pandas as pd

from ...domain.solution import Solution
from .model import Plan, Q1Instance
from .pattern_ilp import ParetoPoint


def occupancy_table(solutions: dict[str, Solution]) -> pd.DataFrame:
    rows = []
    for pid, sol in solutions.items():
        dur = sum(s.duration_s for s in sol.sorties)
        chg = sum(s.charge_s for s in sol.sorties)
        rows.append({"plan_id": pid, "sorties": len(sol.sorties), "energy_kwh": sum(s.energy_kwh for s in sol.sorties),
                     "drone_time_s": dur, "charge_time_s": chg, "battery_time_s": dur + chg})
    return pd.DataFrame(rows)


def energy_to_time_rate(inst: Q1Instance) -> pd.DataFrame:
    rows = []
    for g in ("A", "B", "C"):
        dt = inst.scn.drone_types[g]
        rows.append({"type_id": g, "t_full_s": dt.t_full_s, "energy_kwh": dt.energy_kwh,
                     "fixed_charge_s": 0.35 * dt.t_full_s - 0.65 * dt.t_full_s * 0.10 / 0.90,
                     "sec_per_kwh": 0.65 / 0.90 * dt.t_full_s / dt.energy_kwh})
    return pd.DataFrame(rows)


def area_alternatives(front: list[ParetoPoint], labels: dict[int, str] | None = None) -> pd.DataFrame:
    """某区 Pareto 点的资源占用对比（如 S008：1×C 与 2×B）。"""
    rows = []
    for p in front:
        items = p.plan.items
        dur = sum(q.duration_s * k for q, k in items)
        chg = sum(q.charge_s * k for q, k in items)
        opt = (labels or {}).get(p.sorties) or " + ".join(f"{k}×{q.type_id}" for q, k in items)
        rows.append({"option": opt, "patterns": "; ".join(f"{q.label()}×{k}" for q, k in items), "sorties": p.sorties,
                     "energy_kwh": p.energy, "drone_time_s": dur, "charge_time_s": chg, "battery_time_s": dur + chg})
    df = pd.DataFrame(rows).sort_values("sorties").reset_index(drop=True)
    base = df.iloc[0]
    for c in ("energy_kwh", "drone_time_s", "battery_time_s"):
        df[f"{c}_vs_first_pct"] = 100 * (df[c] / base[c] - 1)
    return df


def plan_mix_table(plans: dict[str, Plan]) -> pd.DataFrame:
    return pd.DataFrame([pl.summary() for pl in plans.values()])
