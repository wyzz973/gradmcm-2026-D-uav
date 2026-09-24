"""思路二：候选池 + CP-SAT，一次性"选架次 + 排调度"（在候选池内精确）。

模型（时间单位为整数秒；时长、交付偏移、充电时间一律向上取整，因此 CP-SAT 给出的调度在连续时间下必然可行，
最终指标再用精确值重算）：
- 每个候选模板 c 可用 u_c 份（副本 r），存在性 x_cr、开始 s_cr（不存在时 s=0）；
- 无人机区间 [s, s+D]、电池区间 [s, s+D+R] 为可选区间，按机型做累计约束（容量 = 该型无人机数 / 电池数）。
  同型资源等价，所需资源数等于最大重叠数，事后按开始时刻贪心着色恢复具体编号（Dantzig–Fulkerson 区间情形）；
- 需求精确覆盖：Σ load·x = 需求（按服务区 × 物资类）；
- 硬时限：对每个 (a,k)，Σ load·h_cr ≥ 硬箱数，其中 h_cr ⇒ x_cr 且 s_cr + 交付偏移 ≤ 截止时间；
- on_time=True：全部交付不晚于期望时间（问题二已证可达）；否则引入延误变量；
- 目标按字典序分阶段求解，每阶段把上一阶段最优值（可带容差）固定为约束，并以上一阶段解热启动。
可选目标：tardiness（加权延误）、makespan（完成时间）、energy（能耗，单位 1e-4 kWh）、sorties（架次）、
wdelivery（加权送达时刻之和 Σ w·n·t）。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from ortools.sat.python import cp_model

from .model import NK, Q2Instance, Template

ENERGY_SCALE = 1e4


@dataclass
class CPResult:
    chosen: list[tuple[Template, float]]         # (模板, 开始时刻)
    status: list[dict] = field(default_factory=list)
    objective: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    n_candidates: int = 0
    n_intervals: int = 0

    @property
    def ok(self) -> bool:
        return bool(self.chosen)


def _ceil(x: float) -> int:
    return int(math.ceil(x - 1e-9))


def copy_bound(inst: Q2Instance, tpl: Template) -> int:
    u = 10 ** 9
    for a, ld in zip(tpl.route, tpl.loads, strict=True):
        for k, n in enumerate(ld):
            if n:
                u = min(u, int(inst.demand[a, k]) // n)
    return max(u, 0)


def snap_hint(inst: Q2Instance, hint: list[tuple[Template, float]]) -> list[tuple[Template, int]]:
    """把连续时间的调度按 CP-SAT 的取整口径（时长、充电向上取整，整数秒）重排成整数调度，保证热启动可行。

    按原开始时刻的先后做同型列表调度：开始 = max(原开始向下取整, 最早空闲无人机, 最早充满电池)。
    """
    order = sorted(range(len(hint)), key=lambda i: (hint[i][1], i))
    free = {g: [0] * p.n_drones for g, p in inst.tp.items()}
    ready = {g: [0] * p.n_batt for g, p in inst.tp.items()}
    out: list[tuple[Template, int] | None] = [None] * len(hint)
    for i in order:
        tpl, st = hint[i]
        fd, rb = free[tpl.type_id], ready[tpl.type_id]
        s = max(int(math.floor(st)), min(fd), min(rb))
        d = max((k for k in range(len(fd)) if fd[k] <= s), key=lambda k: fd[k])
        b = max((k for k in range(len(rb)) if rb[k] <= s), key=lambda k: rb[k])
        D, R = _ceil(tpl.duration_s), _ceil(tpl.charge_s)
        fd[d], rb[b] = s + D, s + D + R
        out[i] = (tpl, s)
    return out  # type: ignore[return-value]


def solve_cpsat(inst: Q2Instance, pool: list[Template], horizon: int = 16000, on_time: bool = True,
                stages: tuple[str, ...] = ("makespan", "energy", "sorties"), time_limits=(120, 60, 30),
                hint: list[tuple[Template, float]] | None = None, workers: int = 8, tol: dict | None = None,
                caps: dict | None = None, log: bool = False, seed: int = 0) -> CPResult:
    """caps：各目标的上限约束（ε-约束），如 {"makespan": 6600}；tol：各阶段固定时允许的相对容差。"""
    t_start = time.perf_counter()
    pool = [t for t in pool if t.feasible]
    m = cp_model.CpModel()
    X, S = [], []
    drone_iv = {g: [] for g in inst.tp}
    batt_iv = {g: [] for g in inst.tp}
    ends, cover, hard_terms = [], {}, {}
    tard_terms, wdel_terms = [], []
    for ci, tpl in enumerate(pool):
        u = copy_bound(inst, tpl)
        if u == 0:
            continue
        D, R = _ceil(tpl.duration_s), _ceil(tpl.charge_s)
        latest = horizon - D
        if on_time:
            for a, ld, dn in zip(tpl.route, tpl.loads, tpl.done_s, strict=True):
                for k, n in enumerate(ld):
                    if n:
                        latest = min(latest, int(math.floor(inst.exp_t[a, k] - dn + 1e-9)))
        if latest < 0:
            continue
        prev_x = prev_s = None
        for r in range(u):
            x = m.NewBoolVar(f"x{ci}_{r}")
            s = m.NewIntVar(0, latest, f"s{ci}_{r}")
            drone_iv[tpl.type_id].append(m.NewOptionalFixedSizeIntervalVar(s, D, x, f"d{ci}_{r}"))
            batt_iv[tpl.type_id].append(m.NewOptionalFixedSizeIntervalVar(s, D + R, x, f"b{ci}_{r}"))
            m.Add(s == 0).OnlyEnforceIf(x.Not())
            if prev_x is not None:                                     # 同模板副本对称破除
                m.AddImplication(x, prev_x)
                m.Add(prev_s <= s).OnlyEnforceIf(x)
            prev_x, prev_s = x, s
            X.append((ci, r, x))
            S.append(s)
            e = m.NewIntVar(0, horizon, f"e{ci}_{r}")
            m.Add(e == s + D).OnlyEnforceIf(x)
            m.Add(e == 0).OnlyEnforceIf(x.Not())
            ends.append(e)
            for j, (a, ld) in enumerate(zip(tpl.route, tpl.loads, strict=True)):
                dn = _ceil(tpl.done_s[j])
                for k, n in enumerate(ld):
                    if not n:
                        continue
                    cover.setdefault((a, k), []).append((n, x))
                    w = int(round(inst.prio[a, k]))
                    wdel_terms.append((w * n, s, w * n * dn, x))
                    if not on_time:
                        tv = m.NewIntVar(0, w * n * horizon, f"t{ci}_{r}_{a}_{k}")
                        m.Add(tv >= w * n * (s + dn - int(inst.exp_t[a, k]))).OnlyEnforceIf(x)
                        tard_terms.append(tv)
                    if inst.hard_n[a, k]:
                        lim = int(math.floor(inst.hard_d[a, k] - tpl.done_s[j] + 1e-9))
                        if lim < 0:
                            continue
                        h = m.NewBoolVar(f"h{ci}_{r}_{a}_{k}")
                        m.AddImplication(h, x)
                        m.Add(s <= lim).OnlyEnforceIf(h)
                        hard_terms.setdefault((a, k), []).append((n, h))
    for a in range(inst.n_area):
        for k in range(NK):
            d = int(inst.demand[a, k])
            if d == 0:
                continue
            terms = cover.get((a, k), [])
            if not terms:
                return CPResult([], [{"stage": "build", "status": f"候选池不能覆盖 ({inst.areas[a]}, {k})"}])
            m.Add(sum(n * x for n, x in terms) == d)
            if inst.hard_n[a, k]:
                m.Add(sum(n * h for n, h in hard_terms.get((a, k), [])) >= int(inst.hard_n[a, k]))
    for g, p in inst.tp.items():
        if drone_iv[g]:
            m.AddCumulative(drone_iv[g], [1] * len(drone_iv[g]), p.n_drones)
            m.AddCumulative(batt_iv[g], [1] * len(batt_iv[g]), p.n_batt)
    mk = m.NewIntVar(0, horizon, "makespan")
    m.AddMaxEquality(mk, ends)
    objs = {
        "makespan": mk,
        "energy": sum(int(round(pool[ci].energy_kwh * ENERGY_SCALE)) * x for ci, _, x in X),
        "sorties": sum(x for _, _, x in X),
        "wdelivery": sum(c * s + c0 * x for c, s, c0, x in wdel_terms),
        "tardiness": sum(tard_terms) if tard_terms else 0,
    }
    for key, val in (caps or {}).items():
        m.Add(objs[key] <= int(val))
    if hint:
        used: dict = {}
        for tpl, st in snap_hint(inst, hint):
            used.setdefault(tpl.key(), []).append(st)
        for (ci, r, x), s in zip(X, S, strict=True):
            lst = sorted(used.get(pool[ci].key(), []))
            if r < len(lst):
                m.AddHint(x, 1)
                m.AddHint(s, int(lst[r]))
            else:
                m.AddHint(x, 0)
                m.AddHint(s, 0)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = workers
    solver.parameters.log_search_progress = log
    solver.parameters.random_seed = seed
    status_log, best_vals, have = [], {}, False
    sol_x, sol_s = None, None
    for stage, tl in zip(stages, time_limits, strict=False):
        if stage == "tardiness" and not tard_terms:
            best_vals[stage] = 0
            continue
        solver.parameters.max_time_in_seconds = float(tl)
        m.Minimize(objs[stage])
        st = solver.Solve(m)
        ok = st in (cp_model.OPTIMAL, cp_model.FEASIBLE)
        status_log.append({"stage": stage, "status": solver.StatusName(st),
                           "objective": solver.ObjectiveValue() if ok else None,
                           "bound": solver.BestObjectiveBound(), "wall_s": round(solver.WallTime(), 2)})
        if not ok:
            break
        have = True
        val = int(round(solver.ObjectiveValue()))
        best_vals[stage] = val
        sol_x = [solver.Value(x) for _, _, x in X]
        sol_s = [solver.Value(s) for s in S]
        rel = (tol or {}).get(stage, 0.0)
        m.Add(objs[stage] <= val + int(math.floor(rel * val)))
        m.ClearHints()
        for (_, _, x), v in zip(X, sol_x, strict=True):
            m.AddHint(x, v)
        for s, v in zip(S, sol_s, strict=True):
            m.AddHint(s, v)
    chosen = []
    if have:
        for (ci, _r, _x), xv, sv in zip(X, sol_x, sol_s, strict=True):
            if xv:
                chosen.append((pool[ci], float(sv)))
    return CPResult(chosen, status_log, best_vals, time.perf_counter() - t_start, len(pool), len(X))
