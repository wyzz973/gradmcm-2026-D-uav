"""思路一：全模板列生成下界 + 价格与分支（price-and-branch）。

在 enum.py 枚举的全部可行模板（≤3 站）上做列生成，给出问题二各指标的**有效下界**：

1. 不含时间的容量松弛（对任何可行调度都成立）：
   - (a) 架次数：min Σx，s.t. 需求精确覆盖 A·x = d，x ≥ 0；
   - (b) 总能耗：min ΣE·x，同上；
   - (c) 完成时间：min C，s.t. 覆盖；每型无人机 Σ_{c∈g} D_c x_c ≤ n_g·C（同一架无人机的架次区间互不重叠且都在 [0, C] 内）；
     每型电池 Σ_{c∈g} (D_c+R_c) x_c ≤ b_g·(C + R̄_g)（电池占用 [s, s+D+R] 互不重叠，且都在 [0, C + R̄_g] 内，
     R̄_g 为该型模板的最大充电时间）。
2. 字典序版本：问题二的最优解零延误（启发式已找到零延误可行解），因此最优解的每个箱都在
   due(a,k) = min(期望时间, 硬截止) 之前送达。由此得到两类对最优解成立的约束：
   - 模板筛选：模板在开始时刻 0 时各站交付偏移 ≤ 该站所载各类的 due（否则任何开始时刻都会迟到）；
   - 截止时刻运力约束：对每个 due 水平 T 与机型 g，Σ_c τ_c(T)·x_c ≤ n_g·T，其中 τ_c(T) 是模板 c 中
     "所载物资 due ≤ T 的最后一站"的交付偏移——这样的架次必在 [s, s+τ] ⊂ [0, T] 内占用一架无人机。
   在此基础上求完成时间下界，以及"完成时间 ≤ 当前最好值"时的能耗、架次下界。
3. 整数加强（约化成本固定）：LP 最优对偶给出全部模板的约化成本 rc ≥ 0；已知可行解的目标值 UB 是
   整数松弛最优值的上界，任何优于 UB 的整数解只能使用 rc ≤ UB − z_LP 的模板。在这些模板上求 MILP，
   得到整数松弛的最优值（或 MILP 的对偶界），取 min(该值, UB) 作为整数下界。
4. 价格与分支：在列生成过程中产生的列上求整数组批（MILP），再用 schedule.py 的列表调度解码器排出
   时刻，得到一个完整可行方案，作为与 ALNS、CP-SAT 对照的独立方法。
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix, csc_matrix, hstack, identity

from .enum import TemplateSet, all_templates
from .model import INF, NK, Q2Instance, Template
from .schedule import Metrics, decode, improve_order, metrics, rule_order

BIG = 1e7            # 人工变量的代价（保证受限主问题可行；最终必须为 0）


# ---------------------------------------------------------------------------
# 模板池（三型合并）
# ---------------------------------------------------------------------------
@dataclass
class Pool:
    types: list[str]
    tcode: np.ndarray          # (N,) int8，机型序号
    route: np.ndarray          # (N, 3) int8
    loads: np.ndarray          # (N, 3, 4) int8
    n_stops: np.ndarray
    energy: np.ndarray
    duration: np.ndarray
    charge: np.ndarray
    done: np.ndarray           # (N, 3)
    n_boxes: np.ndarray
    sets: dict[str, TemplateSet] = field(repr=False, default_factory=dict)
    offset: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.energy)

    def template(self, inst: Q2Instance, j: int) -> Template:
        g = self.types[int(self.tcode[j])]
        return self.sets[g].template(inst, j - self.offset[g])

    def type_of(self, j: int) -> str:
        return self.types[int(self.tcode[j])]


def build_pool(inst: Q2Instance, sets: dict[str, TemplateSet] | None = None) -> Pool:
    sets = sets or all_templates(inst)
    types = list(inst.types)
    parts = [sets[g] for g in types]
    off, acc = {}, 0
    for g in types:
        off[g] = acc
        acc += len(sets[g])
    return Pool(types, np.concatenate([np.full(len(s), i, np.int8) for i, s in enumerate(parts)]),
                np.concatenate([s.route for s in parts]), np.concatenate([s.loads for s in parts]),
                np.concatenate([s.n_stops for s in parts]), np.concatenate([s.energy for s in parts]),
                np.concatenate([s.duration for s in parts]), np.concatenate([s.charge for s in parts]),
                np.concatenate([s.done for s in parts]), np.concatenate([s.n_boxes for s in parts]),
                sets, off)


def due_matrix(inst: Q2Instance) -> np.ndarray:
    """零延误且满足硬时限时，(a,k) 每箱的最晚交付时刻。

    数据结构（已核对）：同一 (a,k) 的期望时间相同；有硬时限的 (a,k) 若只含部分硬箱（如首批饮用水），
    其硬截止等于期望时间；硬截止早于期望时间的只有 S012、S014 的医疗箱，而这两处各只有 1 箱。
    因此"全部准时 + 硬时限"等价于每箱在 min(期望, 硬截止) 前送达。
    """
    due = np.full((inst.n_area, NK), INF)
    for a in range(inst.n_area):
        for k in range(NK):
            if inst.demand[a, k] == 0:
                continue
            due[a, k] = inst.exp_t[a, k]
            if inst.hard_n[a, k]:
                if inst.hard_n[a, k] == inst.demand[a, k]:
                    due[a, k] = min(inst.exp_t[a, k], inst.hard_d[a, k])
                elif inst.hard_d[a, k] < inst.exp_t[a, k] - 1e-9:
                    raise ValueError("出现部分硬箱且硬截止早于期望时间的类别，需要细分建模")
    return due


def stop_due(pool: Pool, due: np.ndarray) -> np.ndarray:
    """(N, 3)：各站所载物资 due 的最小值；空站为 inf。"""
    r = np.where(pool.route >= 0, pool.route, 0).astype(np.int64)
    d = due[r]                                           # (N, 3, 4)
    d = np.where(pool.loads > 0, d, INF)
    return d.min(axis=2)


def ontime_mask(pool: Pool, due: np.ndarray) -> np.ndarray:
    sd = stop_due(pool, due)
    dn = np.where(np.isnan(pool.done), -INF, pool.done)
    return np.all(dn <= sd + 1e-9, axis=1)


def tau(pool: Pool, due: np.ndarray, T: float, sd: np.ndarray | None = None) -> np.ndarray:
    sd = stop_due(pool, due) if sd is None else sd
    dn = np.where(np.isnan(pool.done), 0.0, pool.done)
    return np.where(sd <= T + 1e-9, dn, 0.0).max(axis=1)


# ---------------------------------------------------------------------------
# 覆盖矩阵
# ---------------------------------------------------------------------------
def row_index(inst: Q2Instance) -> tuple[np.ndarray, list[tuple[int, int]]]:
    rid = np.full((inst.n_area, NK), -1, dtype=np.int64)
    rows = []
    for a in range(inst.n_area):
        for k in range(NK):
            if inst.demand[a, k] > 0:
                rid[a, k] = len(rows)
                rows.append((a, k))
    return rid, rows


def cover_matrix(pool: Pool, cols: np.ndarray, rid: np.ndarray, n_rows: int) -> csc_matrix:
    ld = pool.loads[cols].astype(np.float64)             # (m, 3, 4)
    r = np.where(pool.route[cols] >= 0, pool.route[cols], 0).astype(np.int64)
    rr = rid[r]                                          # (m, 3, 4) 行号
    m = len(cols)
    cc = np.broadcast_to(np.arange(m)[:, None, None], ld.shape)
    mask = ld > 0
    return coo_matrix((ld[mask], (rr[mask], cc[mask])), shape=(n_rows, m)).tocsc()


def cover_dual(pool: Pool, duals_ak: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
    """Σ π(a,k)·load，对 idx 指定的模板（默认全部）向量化计算。"""
    if idx is None:
        route, loads = pool.route, pool.loads
    else:
        route, loads = pool.route[idx], pool.loads[idx]
    r = np.where(route >= 0, route, 0).astype(np.int64)
    out = np.zeros(len(r))
    for j in range(3):
        out += (loads[:, j, :] * duals_ak[r[:, j]]).sum(axis=1)
    return out


# ---------------------------------------------------------------------------
# 规格与结果
# ---------------------------------------------------------------------------
@dataclass
class LPSpec:
    name: str
    objective: str                     # sorties | energy | makespan
    zero_tardy: bool = False           # 模板筛选 + 截止时刻运力约束
    c_cap: float | None = None         # 完成时间上限（objective 不是 makespan 时使用）
    note: str = ""


@dataclass
class LPResult:
    spec: LPSpec
    status: str
    objective: float
    n_iter: int
    n_cols: int
    runtime_s: float
    artificial: float
    cols: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0, np.int64))
    x: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    c_value: float | None = None
    y_eq: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    y_ub: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))
    history: list = field(default_factory=list)


class CG:
    """列生成：受限主问题（HiGHS 对偶单纯形）+ 全模板向量化定价。"""

    def __init__(self, inst: Q2Instance, pool: Pool):
        self.inst = inst
        self.pool = pool
        self.rid, self.rows = row_index(inst)
        self.d = np.array([inst.demand[a, k] for a, k in self.rows], dtype=np.float64)
        self.due = due_matrix(inst)
        self.sd = stop_due(pool, self.due)
        self.ontime = ontime_mask(pool, self.due)
        self.levels = sorted({float(self.due[a, k]) for a, k in self.rows})
        self.tau = {T: tau(pool, self.due, T, self.sd) for T in self.levels}
        self.n_d = np.array([inst.tp[g].n_drones for g in pool.types], dtype=np.float64)
        self.n_b = np.array([inst.tp[g].n_batt for g in pool.types], dtype=np.float64)

    # -------------------------------------------------------------- 合格模板与各行系数
    def eligible(self, spec: LPSpec) -> np.ndarray:
        return self.ontime.copy() if spec.zero_tardy else np.ones(len(self.pool), bool)

    def rbar(self, spec: LPSpec) -> np.ndarray:
        el = self.eligible(spec)
        return np.array([self.pool.charge[el & (self.pool.tcode == i)].max() for i in range(len(self.pool.types))])

    def ub_rows(self, spec: LPSpec):
        """返回 [(机型序号, 系数数组(N,), 右端常数, C 的系数)]。"""
        rows = []
        rb = self.rbar(spec)
        p = self.pool
        for i in range(len(p.types)):
            if spec.objective == "makespan":
                rows.append((i, p.duration, 0.0, -self.n_d[i]))
                rows.append((i, p.duration + p.charge, self.n_b[i] * rb[i], -self.n_b[i]))
            elif spec.c_cap is not None:
                rows.append((i, p.duration, self.n_d[i] * spec.c_cap, 0.0))
                rows.append((i, p.duration + p.charge, self.n_b[i] * (spec.c_cap + rb[i]), 0.0))
            if spec.zero_tardy:
                for T in self.levels:
                    rows.append((i, self.tau[T], self.n_d[i] * T, 0.0))
        return rows

    def cost(self, spec: LPSpec) -> np.ndarray:
        if spec.objective == "sorties":
            return np.ones(len(self.pool))
        if spec.objective == "energy":
            return self.pool.energy
        return np.zeros(len(self.pool))

    # -------------------------------------------------------------- 主问题
    def _master(self, spec: LPSpec, cols: np.ndarray, integer: bool = False, time_limit: float = 600.0,
                with_art: bool = True):
        p = self.pool
        m = len(cols)
        nr = len(self.rows)
        has_c = spec.objective == "makespan"
        cost = self.cost(spec)[cols]
        A_cov = cover_matrix(p, cols, self.rid, nr)
        ub = self.ub_rows(spec)
        rows_ub, b_ub = [], []
        for i, coef, rhs, ccoef in ub:
            v = np.where(p.tcode[cols] == i, coef[cols], 0.0)
            row = v if not has_c else np.concatenate([v, [ccoef]])
            rows_ub.append(row)
            b_ub.append(rhs)
        nvar = m + (1 if has_c else 0) + (nr if with_art else 0)
        c = np.concatenate([cost, [1.0] if has_c else [], np.full(nr, BIG) if with_art else []])
        blocks = [A_cov]
        if has_c:
            blocks.append(csc_matrix((nr, 1)))
        if with_art:
            blocks.append(identity(nr, format="csc"))
        A_eq = hstack(blocks, format="csc")
        A_ub = None
        if rows_ub:
            U = np.vstack(rows_ub)
            if with_art:
                U = np.hstack([U, np.zeros((len(rows_ub), nr))])
            A_ub = csc_matrix(U)
        if not integer:
            res = linprog(c, A_ub=A_ub, b_ub=np.array(b_ub) if rows_ub else None, A_eq=A_eq, b_eq=self.d,
                          bounds=(0, None), method="highs-ds")
            return res, nvar
        cons = [LinearConstraint(A_eq, self.d, self.d)]
        if rows_ub:
            cons.append(LinearConstraint(A_ub, -np.inf, np.array(b_ub)))
        integrality = np.zeros(nvar)
        integrality[:m] = 1
        res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(0, np.inf),
                   options={"time_limit": time_limit, "disp": False, "mip_rel_gap": 1e-9})
        return res, nvar

    def reduced_costs(self, spec: LPSpec, y_eq: np.ndarray, y_ub: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """rc = c − Σ y_eq·A_cov − Σ y_ub·A_ub（HiGHS 的 marginals 符号约定：rc = c − Aᵀy）。"""
        p = self.pool
        pi = np.zeros((self.inst.n_area, NK))
        for r, (a, k) in enumerate(self.rows):
            pi[a, k] = y_eq[r]
        rc = self.cost(spec)[idx] - cover_dual(p, pi, idx)
        for u, (i, coef, _rhs, _cc) in enumerate(self.ub_rows(spec)):
            if y_ub[u] != 0.0:
                rc -= np.where(p.tcode[idx] == i, coef[idx], 0.0) * y_ub[u]
        return rc

    def initial_cols(self, spec: LPSpec) -> np.ndarray:
        """初始列：全部单站模板（问题一的装载模式）中合格的。"""
        el = self.eligible(spec)
        return np.nonzero(el & (self.pool.n_stops == 1))[0]

    def solve(self, spec: LPSpec, max_iter: int = 400, k_add: int = 400, tol: float = 1e-9,
              verbose: bool = False) -> LPResult:
        t0 = time.perf_counter()
        el_idx = np.nonzero(self.eligible(spec))[0]
        cols = self.initial_cols(spec)
        in_master = np.zeros(len(self.pool), bool)
        in_master[cols] = True
        hist = []
        res = None
        it = 0
        for it in range(1, max_iter + 1):
            res, _ = self._master(spec, cols)
            if res.status != 0:
                raise RuntimeError(f"{spec.name} 主问题求解失败：{res.message}")
            y_eq = res.eqlin.marginals
            y_ub = res.ineqlin.marginals if res.ineqlin is not None and len(res.ineqlin.marginals) else np.zeros(0)
            rc = self.reduced_costs(spec, y_eq, y_ub, el_idx)
            rc[in_master[el_idx]] = np.inf
            neg = rc < -tol * max(1.0, abs(res.fun))
            n_neg = int(neg.sum())
            hist.append({"lp": spec.name, "iter": it, "objective": float(res.fun), "min_rc": float(rc.min()),
                         "n_negative": n_neg, "n_cols": int(len(cols)), "t_s": round(time.perf_counter() - t0, 3)})
            if verbose and (it % 10 == 0 or n_neg == 0):
                print(f"[{spec.name}] it {it} obj {res.fun:.6f} min_rc {rc.min():.3g} neg {n_neg} cols {len(cols)}")
            if n_neg == 0:
                break
            add = []
            cand = el_idx[neg]
            rcn = rc[neg]
            tc = self.pool.tcode[cand]
            for i in range(len(self.pool.types)):
                sel = np.nonzero(tc == i)[0]
                if len(sel) == 0:
                    continue
                if len(sel) > k_add:
                    sel = sel[np.argpartition(rcn[sel], k_add)[:k_add]]
                add.append(cand[sel])
            new = np.concatenate(add)
            cols = np.concatenate([cols, new])
            in_master[new] = True
        nx = len(cols)
        has_c = spec.objective == "makespan"
        art = float(res.x[nx + (1 if has_c else 0):].sum())
        status = "optimal" if hist and hist[-1]["n_negative"] == 0 else "iteration_limit"
        if art > 1e-6:
            status = "infeasible"
        y_ub = res.ineqlin.marginals if res.ineqlin is not None and len(res.ineqlin.marginals) else np.zeros(0)
        obj = float(res.fun) - BIG * art
        return LPResult(spec, status, obj, it, nx, time.perf_counter() - t0, art, cols, res.x[:nx].copy(),
                        float(res.x[nx]) if has_c else None, res.eqlin.marginals.copy(), np.asarray(y_ub).copy(),
                        hist)

    # -------------------------------------------------------------- 整数加强
    def integer_bound(self, lp: LPResult, ub: float, time_limit: float = 120.0, max_cols: int = 30_000) -> dict:
        """约化成本固定：rc > UB − z_LP 的模板不可能出现在优于 UB 的整数解中。

        保留列过多时（MILP 内存与耗时不可控）不求整数问题，下界取 LP 值；架次数目标另可向上取整。
        """
        spec = lp.spec
        el_idx = np.nonzero(self.eligible(spec))[0]
        rc = self.reduced_costs(spec, lp.y_eq, lp.y_ub, el_idx)
        gap = ub - lp.objective
        keep = el_idx[rc <= gap + 1e-9]
        out = {"lp": spec.name, "ub": ub, "z_lp": lp.objective, "rc_threshold": gap, "n_kept": int(len(keep)),
               "n_eligible": int(len(el_idx))}
        base = float(np.ceil(lp.objective - 1e-6)) if spec.objective == "sorties" else lp.objective
        if len(keep) > max_cols:
            out.update(status="too_many_columns" + ("（取整）" if spec.objective == "sorties" else ""), bound=base)
            return out
        t0 = time.perf_counter()
        res, _ = self._master(spec, keep, integer=True, time_limit=time_limit, with_art=False)
        out["runtime_s"] = round(time.perf_counter() - t0, 2)
        if res.x is not None and res.status in (0, 1):
            val = float(res.fun)
            dual = float(getattr(res, "mip_dual_bound", val) or val)
            proven = res.status == 0
            out.update(status="optimal" if proven else "time_limit", z_ip=val, mip_dual_bound=dual,
                       bound=min(ub, val if proven else dual))
            out["x"] = {int(keep[i]): int(round(v)) for i, v in enumerate(res.x[:len(keep)]) if v > 0.5}
        elif res.status == 2:
            out.update(status="infeasible_below_ub", bound=ub)      # 没有优于 UB 的整数解 ⇒ 整数最优 = UB
        else:
            out.update(status=f"milp_status_{res.status}", bound=lp.objective)
        return out


# ---------------------------------------------------------------------------
# 价格与分支：整数组批 + 列表调度
# ---------------------------------------------------------------------------
def price_and_branch(cg: CG, cols: np.ndarray, spec: LPSpec, time_limit: float = 120.0,
                     polish: int = 3) -> dict:
    t0 = time.perf_counter()
    res, _ = cg._master(spec, cols, integer=True, time_limit=time_limit, with_art=False)
    out = {"variant": spec.name, "objective": spec.objective, "c_cap": spec.c_cap, "n_cols": int(len(cols)),
           "milp_status": int(res.status)}
    if res.x is None:
        out["feasible_schedule"] = False
        return out
    xs = np.rint(res.x[:len(cols)]).astype(int)
    tpls: list[Template] = []
    for j, n in zip(cols, xs, strict=True):
        tpls += [cg.pool.template(cg.inst, int(j))] * int(n)
    order = rule_order(cg.inst, tpls)
    order, m = improve_order(cg.inst, tpls, order, passes=polish)
    sch = decode(cg.inst, tpls, order)
    m = metrics(cg.inst, sch)
    out.update({"milp_objective": float(res.fun), "milp_c": float(res.x[len(cols)]) if spec.objective == "makespan"
                else None, "runtime_s": round(time.perf_counter() - t0, 2), **_mrow(m),
                "feasible_schedule": bool(m.hard_viol_s <= 1e-6)})
    out["_schedule"] = sch
    return out


def _mrow(m: Metrics) -> dict:
    return {"hard_viol_s": float(m.hard_viol_s), "tardiness": float(m.tardiness), "makespan_s": float(m.makespan_s),
            "energy_kwh": float(m.energy_kwh), "sorties": int(m.sorties), "on_time_boxes": int(m.on_time_boxes),
            "wmean_delivery_s": float(m.wmean_delivery_s)}


# ---------------------------------------------------------------------------
# 一键运行
# ---------------------------------------------------------------------------
@dataclass
class BestKnown:
    """与之比较的当前最好可行解（主会话 ALNS + CP-SAT 结果），用于间隙与约化成本固定。"""
    makespan_s: float = 6238.0
    energy_kwh: float = 64.98
    sorties: int = 23


def run_bounds(inst: Q2Instance, out_dir: Path, best: BestKnown | None = None, verbose: bool = True,
               cap_scan: tuple[float, ...] = (5400, 5600, 5800, 6000, 6238, 6500, 7000, 7500, 8000, 9000),
               pb_time_limit: float = 60.0, pb_extra_per_type: int = 800) -> dict:
    best = best or BestKnown()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    def say(*a):
        if verbose:
            print(*a, flush=True)

    sets = all_templates(inst)
    pool = build_pool(inst, sets)
    cg = CG(inst, pool)
    counts = [{"type_id": g, "n_templates": len(s), "n_1stop": int((s.n_stops == 1).sum()),
               "n_2stop": int((s.n_stops == 2).sum()), "n_3stop": int((s.n_stops == 3).sum()),
               "n_ontime": int(cg.ontime[pool.offset[g]:pool.offset[g] + len(s)].sum()),
               "enum_time_s": round(s.enum_time_s, 2)} for g, s in sets.items()]
    pd.DataFrame(counts).to_csv(out_dir / "templates_count.csv", index=False, encoding="utf-8-sig")
    say("模板数", counts)

    specs = [
        LPSpec("a_sorties", "sorties", note="容量松弛：架次数"),
        LPSpec("b_energy", "energy", note="容量松弛：总能耗"),
        LPSpec("c_makespan", "makespan", note="容量松弛：完成时间（无人机、电池总占用）"),
        LPSpec("c0_makespan_ontime", "makespan", zero_tardy=True, note="零延误：完成时间（加截止时刻运力约束）"),
        LPSpec("b0_energy_ontime_cap", "energy", zero_tardy=True, c_cap=best.makespan_s,
               note=f"零延误且完成时间 ≤ {best.makespan_s:.0f} s：总能耗"),
        LPSpec("a0_sorties_ontime_cap", "sorties", zero_tardy=True, c_cap=best.makespan_s,
               note=f"零延误且完成时间 ≤ {best.makespan_s:.0f} s：架次数"),
    ]
    ubs = {"a_sorties": best.sorties, "b_energy": best.energy_kwh, "c_makespan": best.makespan_s,
           "c0_makespan_ontime": best.makespan_s, "b0_energy_ontime_cap": best.energy_kwh,
           "a0_sorties_ontime_cap": best.sorties}
    rows, hist, ints, lps = [], [], [], {}
    for sp in specs:
        lp = cg.solve(sp)
        lps[sp.name] = lp
        hist += lp.history
        ib = cg.integer_bound(lp, ubs[sp.name])
        ints.append({k: v for k, v in ib.items() if k != "x"})
        rows.append({"bound": sp.name, "objective": sp.objective, "zero_tardy": sp.zero_tardy, "c_cap": sp.c_cap,
                     "note": sp.note, "status": lp.status, "lp_value": lp.objective,
                     "int_bound": ib.get("bound"), "int_status": ib.get("status"), "best_known": ubs[sp.name],
                     "gap_lp_pct": 100 * (ubs[sp.name] - lp.objective) / ubs[sp.name],
                     "gap_int_pct": 100 * (ubs[sp.name] - ib["bound"]) / ubs[sp.name],
                     "iterations": lp.n_iter, "columns": lp.n_cols, "runtime_s": round(lp.runtime_s, 2),
                     "c_value": lp.c_value, "binding_ub_rows": int((np.abs(lp.y_ub) > 1e-9).sum())})
        say("下界", {k: rows[-1][k] for k in ("bound", "lp_value", "int_bound", "int_status", "gap_int_pct",
                                              "iterations", "columns", "runtime_s")})
    pd.DataFrame(rows).to_csv(out_dir / "lp_bounds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ints).to_csv(out_dir / "integer_bounds.csv", index=False, encoding="utf-8-sig")

    # 完成时间上限扫描：能耗、架次的下界曲线（与 ε-约束 Pareto 前沿对照）
    scan = []
    for cap in cap_scan:
        rec = {"c_cap_s": float(cap)}
        for obj in ("energy", "sorties"):
            sp = LPSpec(f"scan_{obj}_{int(cap)}", obj, zero_tardy=True, c_cap=float(cap))
            try:
                lp = cg.solve(sp)
                val = lp.objective if lp.status == "optimal" else float("nan")
                rec[f"{obj}_lb"] = val if obj == "energy" else float(np.ceil(val - 1e-6))
                rec[f"{obj}_lp"] = val
                rec[f"{obj}_status"] = lp.status
                hist += lp.history
                lps[sp.name] = lp
            except RuntimeError as e:
                rec[f"{obj}_status"] = f"error: {e}"
        scan.append(rec)
        say("扫描", rec)
    pd.DataFrame(scan).to_csv(out_dir / "cap_scan_lb.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(hist).to_csv(out_dir / "cg_history.csv", index=False, encoding="utf-8-sig")

    # 价格与分支：列生成产生的列 ∪ 各零延误 LP 中约化成本最小的若干列
    parts = [lp.cols for lp in lps.values() if lp.spec.zero_tardy and lp.status == "optimal"]
    for name in ("c0_makespan_ontime", "b0_energy_ontime_cap", "a0_sorties_ontime_cap"):
        lp = lps[name]
        el_idx = np.nonzero(cg.eligible(lp.spec))[0]
        rc = cg.reduced_costs(lp.spec, lp.y_eq, lp.y_ub, el_idx)
        for i in range(len(pool.types)):
            sel = np.nonzero(pool.tcode[el_idx] == i)[0]
            k = min(pb_extra_per_type, len(sel))
            parts.append(el_idx[sel[np.argpartition(rc[sel], k - 1)[:k]]])
    union = np.unique(np.concatenate(parts))
    say("价格与分支列池", len(union))
    pb_specs = [LPSpec("pb_makespan", "makespan", zero_tardy=True),
                LPSpec("pb_sorties_cap", "sorties", zero_tardy=True, c_cap=best.makespan_s)]
    for cap in (1.0, 0.95, 0.9, 0.88, 0.86):
        pb_specs.append(LPSpec(f"pb_energy_cap{int(round(cap * 100))}", "energy", zero_tardy=True,
                               c_cap=best.makespan_s * cap))
    pbs = []
    for sp in pb_specs:
        r = price_and_branch(cg, union, sp, time_limit=pb_time_limit)
        pbs.append(r)
        say("价格与分支", {k: v for k, v in r.items() if k != "_schedule"})
    pb_df = pd.DataFrame([{k: v for k, v in r.items() if k != "_schedule"} for r in pbs])
    pb_df.to_csv(out_dir / "price_and_branch.csv", index=False, encoding="utf-8-sig")
    feas = [r for r in pbs if r.get("feasible_schedule")]
    best_pb = min(feas, key=lambda r: (round(r["tardiness"], 6), round(r["makespan_s"], 6),
                                       round(r["energy_kwh"], 9), r["sorties"])) if feas else None
    if best_pb is not None:
        sch = best_pb["_schedule"]
        pd.DataFrame([{"type_id": x.tpl.type_id, "route": ",".join(inst.areas[a] for a in x.tpl.route),
                       "loads": ";".join(",".join(str(n) for n in ld) for ld in x.tpl.loads),
                       "start_s": x.start_s, "end_s": x.end_s, "ready_s": x.ready_s, "drone": x.drone,
                       "battery": x.battery, "energy_kwh": x.tpl.energy_kwh, "duration_s": x.tpl.duration_s}
                      for x in sorted(sch, key=lambda z: z.start_s)]).to_csv(
            out_dir / "price_and_branch_best_schedule.csv", index=False, encoding="utf-8-sig")
    summary = {"templates": counts, "bounds": rows, "integer_bounds": ints, "cap_scan": scan,
               "price_and_branch": [{k: v for k, v in r.items() if k != "_schedule"} for r in pbs],
               "price_and_branch_best": ({k: v for k, v in best_pb.items() if k != "_schedule"} if best_pb else None),
               "pb_pool_size": int(len(union)), "best_known": asdict(best),
               "runtime_s": round(time.perf_counter() - t_all, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=_json_default),
                                          encoding="utf-8")
    return summary


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)

