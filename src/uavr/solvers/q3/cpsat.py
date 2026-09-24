"""问题三：运输 + 中继的时空一体化 CP-SAT（区间变量 + 区间包含同步）。

运输部分与问题二相同（候选模板副本的存在性与开始时刻、按型累计的无人机与电池、需求覆盖、硬时限、准时）。
新增中继部分：J 个中继槽位 q（J ≤ 能源组件数，因此每个槽位可独占一个组件，组件约束自然满足），
  y_q 存在，z_{qσ} 站点选择（W/E/N），U_q 出发，A_q = U_q + t_ready(σ) 建链完成，V_q 服务结束，
  F_q = V_q + t_back(σ) 落地；服务时长 ≤ 该站最长服务时长（能量 ≤ (1−20%)×3.2 kWh 反解）；
  中继机占用 [U_q, F_q + 300 s 周转]，同时占用 ≤ 中继机数（2 架）。
区间包含同步：运输副本 (c,r) 的每个覆盖组 g 必须由某个槽位 q 整段保障：
  λ_{crgq} ⇒ y_q ∧ station(q) ∈ S_g ∧ A_q ≤ s_cr + t0_g ∧ s_cr + t1_g ≤ V_q，且 Σ_q λ_{crgq} = x_cr。
目标（字典序）：加权延误 → 联合完成时间（运输机与中继机最后落地）→ 总能耗（运输 + 中继）→ 总架次（运输 + 中继）。
能耗在模型中以 1/360000 kWh 为单位取整：中继服务能耗 1.1 kW × t / 3600 × 360000 = 110·t，恰为整数。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from ortools.sat.python import cp_model

from ..q2.cpsat import copy_bound
from ..q2.model import NK, Template
from .model import Q3Instance, ceil_i, floor_i

ESCALE = 360000


@dataclass
class RelayPlan:
    station_id: str
    start_s: float
    link_ready_s: float
    service_end_s: float
    return_s: float
    slot: int


@dataclass
class JointResult:
    chosen: list[tuple[Template, float]]
    relays: list[RelayPlan]
    cover: dict = field(default_factory=dict)         # (运输下标, 组下标) → 槽位
    status: list[dict] = field(default_factory=list)
    objective: dict = field(default_factory=dict)
    runtime_s: float = 0.0
    n_candidates: int = 0
    n_intervals: int = 0

    @property
    def ok(self) -> bool:
        return bool(self.chosen)


def solve_joint(q3: Q3Instance, pool: list[Template], J: int = 6, horizon: int = 20000, on_time: bool = True,
                stages: tuple[str, ...] = ("makespan", "energy", "sorties"), time_limits=(180, 90, 45),
                hint: dict | None = None, fixed: list[tuple[Template, int]] | None = None, workers: int = 8,
                caps: dict | None = None, tol: dict | None = None, seed: int = 0, log: bool = False,
                fix_relays: list[RelayPlan] | None = None,
                fix_starts: list[tuple[Template, float]] | None = None) -> JointResult:
    """pool：候选模板；fixed：若给出 [(模板, 份数)]，则只在这些架次上重排时刻（序贯法）。
    hint：{"transport": [(模板, 开始)], "relays": [RelayPlan...]}。
    fix_relays：固定中继计划（站点、出发、服务结束），只优化运输（交替法的"运输步"）；
    fix_starts：固定运输架次及其开始时刻（与 fixed 同用），只优化中继（交替法的"中继步"）。"""
    t_start = time.perf_counter()
    inst = q3.q2
    stations = list(q3.stations)
    m = cp_model.CpModel()
    # ---------------- 中继槽位
    J = min(J, len(q3.module_ids))
    Y, Z, U, A, V, F = [], [], [], [], [], []
    relay_iv, relay_e = [], []
    for q in range(J):
        y = m.NewBoolVar(f"y{q}")
        z = {s: m.NewBoolVar(f"z{q}_{s}") for s in stations}
        m.Add(sum(z.values()) == y)
        u = m.NewIntVar(0, horizon, f"U{q}")
        a = m.NewIntVar(0, horizon, f"A{q}")
        v = m.NewIntVar(0, horizon, f"V{q}")
        f = m.NewIntVar(0, horizon, f"F{q}")
        m.Add(a == u + sum(ceil_i(q3.stations[s].t_ready) * z[s] for s in stations))
        m.Add(f == v + sum(ceil_i(q3.stations[s].t_back) * z[s] for s in stations))
        m.Add(v >= a)
        m.Add(v - a <= sum(floor_i(q3.stations[s].max_service) * z[s] for s in stations))
        for var in (u, a, v, f):
            m.Add(var == 0).OnlyEnforceIf(y.Not())
        end = m.NewIntVar(0, horizon + 1000, f"Fe{q}")
        m.Add(end == f + int(q3.turnaround_s)).OnlyEnforceIf(y)
        m.Add(end == 0).OnlyEnforceIf(y.Not())
        size = m.NewIntVar(0, horizon + 1000, f"sz{q}")
        relay_iv.append(m.NewOptionalIntervalVar(u, size, end, y, f"r{q}"))
        p_serv = q3.stations[stations[0]].p_service                      # 悬停 + 通信功率与站点无关
        relay_e.append(sum(int(round(q3.stations[st].e_fix * ESCALE)) * z[st] for st in stations)
                       + int(round(p_serv * ESCALE / 3600)) * (v - a))
        if q > 0:
            m.AddImplication(y, Y[-1])
            m.Add(U[-1] <= u).OnlyEnforceIf(y)
        Y.append(y)
        Z.append(z)
        U.append(u)
        A.append(a)
        V.append(v)
        F.append(f)
    m.AddCumulative(relay_iv, [1] * J, len(q3.relay_ids))
    if fix_relays is not None:
        for q in range(J):
            if q < len(fix_relays):
                rp = fix_relays[q]
                m.Add(Y[q] == 1)
                m.Add(Z[q][rp.station_id] == 1)
                m.Add(U[q] == int(round(rp.start_s)))
                m.Add(V[q] == int(round(rp.service_end_s)))
            else:
                m.Add(Y[q] == 0)
    # ---------------- 运输
    if fixed is not None:
        items = [(t, n) for t, n in fixed]
    else:
        items = [(t, copy_bound(inst, t)) for t in pool if q3.feasible(t)]
    fixed_start_map: dict = {}
    for tpl_, st_ in fix_starts or []:
        fixed_start_map.setdefault(tpl_.key(), []).append(int(round(st_)))
    for v_ in fixed_start_map.values():
        v_.sort()
    X, S = [], []
    drone_iv = {g: [] for g in inst.tp}
    batt_iv = {g: [] for g in inst.tp}
    ends, cover, hard_terms, tard_terms = [], {}, {}, []
    lam_index = []
    for ci, (tpl, u_max) in enumerate(items):
        if u_max <= 0:
            continue
        groups = q3.groups(tpl)
        D, R = ceil_i(tpl.duration_s), ceil_i(tpl.charge_s)
        latest = horizon - D
        if on_time:
            for a_, ld, dn in zip(tpl.route, tpl.loads, tpl.done_s, strict=True):
                for k, n in enumerate(ld):
                    if n:
                        latest = min(latest, floor_i(inst.exp_t[a_, k] - dn))
        if latest < 0:
            continue
        prev_x = prev_s = None
        for r in range(u_max):
            x = m.NewBoolVar(f"x{ci}_{r}")
            if fixed is not None:
                m.Add(x == 1)
            s = m.NewIntVar(0, latest, f"s{ci}_{r}")
            drone_iv[tpl.type_id].append(m.NewOptionalFixedSizeIntervalVar(s, D, x, f"d{ci}_{r}"))
            batt_iv[tpl.type_id].append(m.NewOptionalFixedSizeIntervalVar(s, D + R, x, f"b{ci}_{r}"))
            m.Add(s == 0).OnlyEnforceIf(x.Not())
            if prev_x is not None:
                m.AddImplication(x, prev_x)
                m.Add(prev_s <= s).OnlyEnforceIf(x)
            prev_x, prev_s = x, s
            X.append((ci, r, x))
            S.append(s)
            if fix_starts is not None:
                st_list = fixed_start_map.get(tpl.key(), [])
                if r < len(st_list):
                    m.Add(s == st_list[r])
            e = m.NewIntVar(0, horizon, f"e{ci}_{r}")
            m.Add(e == s + D).OnlyEnforceIf(x)
            m.Add(e == 0).OnlyEnforceIf(x.Not())
            ends.append(e)
            for j, (a_, ld) in enumerate(zip(tpl.route, tpl.loads, strict=True)):
                dn = ceil_i(tpl.done_s[j])
                for k, n in enumerate(ld):
                    if not n:
                        continue
                    cover.setdefault((a_, k), []).append((n, x))
                    if not on_time:
                        w = int(round(inst.prio[a_, k]))
                        tv = m.NewIntVar(0, w * n * horizon, f"t{ci}_{r}_{a_}_{k}")
                        m.Add(tv >= w * n * (s + dn - int(inst.exp_t[a_, k]))).OnlyEnforceIf(x)
                        tard_terms.append(tv)
                    if inst.hard_n[a_, k]:
                        lim = floor_i(inst.hard_d[a_, k] - tpl.done_s[j])
                        if lim < 0:
                            continue
                        h = m.NewBoolVar(f"h{ci}_{r}_{a_}_{k}")
                        m.AddImplication(h, x)
                        m.Add(s <= lim).OnlyEnforceIf(h)
                        hard_terms.setdefault((a_, k), []).append((n, h))
            # 区间包含同步
            for gi, g in enumerate(groups):
                lams = []
                t0, t1 = floor_i(g.t0), ceil_i(g.t1)
                for q in range(J):
                    lam = m.NewBoolVar(f"l{ci}_{r}_{gi}_{q}")
                    m.AddImplication(lam, Y[q])
                    for st in stations:
                        if st not in g.stations:
                            m.AddImplication(lam, Z[q][st].Not())
                    m.Add(A[q] <= s + t0).OnlyEnforceIf(lam)
                    m.Add(s + t1 <= V[q]).OnlyEnforceIf(lam)
                    lams.append(lam)
                    lam_index.append((len(X) - 1, gi, q, lam))
                m.Add(sum(lams) == x)
    for a_ in range(inst.n_area):
        for k in range(NK):
            d = int(inst.demand[a_, k])
            if d == 0:
                continue
            terms = cover.get((a_, k), [])
            if not terms:
                return JointResult([], [], status=[{"stage": "build", "status": f"候选不能覆盖 ({inst.areas[a_]},{k})"}])
            m.Add(sum(n * x for n, x in terms) == d)
            if inst.hard_n[a_, k]:
                m.Add(sum(n * h for n, h in hard_terms.get((a_, k), [])) >= int(inst.hard_n[a_, k]))
    for g, p in inst.tp.items():
        if drone_iv[g]:
            m.AddCumulative(drone_iv[g], [1] * len(drone_iv[g]), p.n_drones)
            m.AddCumulative(batt_iv[g], [1] * len(batt_iv[g]), p.n_batt)
    mk = m.NewIntVar(0, horizon + 2000, "makespan")
    m.AddMaxEquality(mk, ends + F)
    objs = {
        "makespan": mk,
        "energy": sum(int(round(items[ci][0].energy_kwh * ESCALE)) * x for ci, _, x in X) + sum(relay_e),
        "sorties": sum(x for _, _, x in X) + sum(Y),
        "relay_sorties": sum(Y),
        "tardiness": sum(tard_terms) if tard_terms else 0,
    }
    for key, val in (caps or {}).items():
        m.Add(objs[key] <= int(val))
    if hint:
        _apply_hint(m, q3, items, X, S, Y, Z, U, V, lam_index, hint)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = workers
    solver.parameters.log_search_progress = log
    solver.parameters.random_seed = seed
    status_log, best_vals, sol = [], {}, None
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
        val = int(round(solver.ObjectiveValue()))
        best_vals[stage] = val
        sol = {"x": [solver.Value(x) for _, _, x in X], "s": [solver.Value(s) for s in S],
               "y": [solver.Value(y) for y in Y], "z": [{k: solver.Value(v) for k, v in z.items()} for z in Z],
               "U": [solver.Value(v) for v in U], "A": [solver.Value(v) for v in A], "V": [solver.Value(v) for v in V],
               "F": [solver.Value(v) for v in F], "lam": [(i, gi, q) for i, gi, q, lam in lam_index if solver.Value(lam)]}
        rel = (tol or {}).get(stage, 0.0)
        m.Add(objs[stage] <= val + int(math.floor(rel * val)))
        m.ClearHints()
        for (_, _, x), v in zip(X, sol["x"], strict=True):
            m.AddHint(x, v)
        for s_, v in zip(S, sol["s"], strict=True):
            m.AddHint(s_, v)
        for y, v in zip(Y, sol["y"], strict=True):
            m.AddHint(y, v)
        for z, zv in zip(Z, sol["z"], strict=True):
            for k in z:
                m.AddHint(z[k], zv[k])
        for var, v in zip(U + V, sol["U"] + sol["V"], strict=True):
            m.AddHint(var, v)
    if sol is None:
        return JointResult([], [], status=status_log, runtime_s=time.perf_counter() - t_start)
    chosen, idx_map = [], {}
    for n_, ((ci, _r, _x), xv, sv) in enumerate(zip(X, sol["x"], sol["s"], strict=True)):
        if xv:
            idx_map[n_] = len(chosen)
            chosen.append((items[ci][0], float(sv)))
    relays = []
    for q in range(J):
        if sol["y"][q]:
            st = next(k for k, v in sol["z"][q].items() if v)
            relays.append(RelayPlan(st, float(sol["U"][q]), float(sol["A"][q]), float(sol["V"][q]), float(sol["F"][q]), q))
    cover_map = {(idx_map[i], gi): q for i, gi, q in sol["lam"] if i in idx_map}
    return JointResult(chosen, relays, cover_map, status_log, best_vals, time.perf_counter() - t_start,
                       len(items), len(X))


def _apply_hint(m, q3, items, X, S, Y, Z, U, V, lam_index, hint):
    """热启动：给出运输架次（模板, 开始）与中继计划；未给出的变量不提示。"""
    used: dict = {}
    for tpl, st in hint.get("transport", []):
        used.setdefault(tpl.key(), []).append(int(round(st)))
    for (ci, r, x), s in zip(X, S, strict=True):
        lst = sorted(used.get(items[ci][0].key(), []))
        if r < len(lst):
            m.AddHint(x, 1)
            m.AddHint(s, lst[r])
        else:
            m.AddHint(x, 0)
            m.AddHint(s, 0)
    rel = hint.get("relays", [])
    for q in range(len(Y)):
        if q < len(rel):
            rp = rel[q]
            m.AddHint(Y[q], 1)
            for k, var in Z[q].items():
                m.AddHint(var, 1 if k == rp.station_id else 0)
            m.AddHint(U[q], int(round(rp.start_s)))
            m.AddHint(V[q], int(round(rp.service_end_s)))
        else:
            m.AddHint(Y[q], 0)
