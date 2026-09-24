"""思路三：ALNS（自适应大邻域搜索）+ 资源感知的列表调度解码器。

解 = 一组架次（机型、访问顺序 ≤ max_stops 站、各站各类箱数）。处理顺序由解码器按紧迫度规则生成，
精修阶段再做同型内交换。邻域在"箱单位"（服务区 a 的一箱 k 类物资）上操作：
- 破坏：随机移除、按服务区移除、按延误贡献移除、拆散整个架次、按机型拆散；
- 修复：贪心插入、regret-2 插入（候选位置先用代理成本粗筛，再对前 M 个做完整解码评估）。
接受准则为模拟退火，算子权重按 Ropke & Pisinger (2006) 的方式自适应更新。
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field

from .model import INF, NK, Q2Instance, Template
from .schedule import Metrics, decode, improve_order, metrics, rule_order

Spec = list  # [type_id, route: list[int], loads: list[list[int]]]


def _tpl(inst: Q2Instance, sp: Spec) -> Template:
    return inst.evaluate(sp[0], sp[1], sp[2])


def specs_to_tpls(inst: Q2Instance, specs: list[Spec]) -> list[Template]:
    return [_tpl(inst, sp) for sp in specs]


def evaluate_specs(inst: Q2Instance, specs: list[Spec], polish: int = 0) -> tuple[Metrics, list[int]]:
    tpls = specs_to_tpls(inst, specs)
    order = rule_order(inst, tpls)
    if polish:
        order, m = improve_order(inst, tpls, order, passes=polish)
        return m, order
    return metrics(inst, decode(inst, tpls, order)), order


def _clone(specs: list[Spec]) -> list[Spec]:
    return [[sp[0], sp[1][:], [ld[:] for ld in sp[2]]] for sp in specs]


def _remove_unit(sp: Spec, a: int, k: int) -> None:
    j = sp[1].index(a)
    sp[2][j][k] -= 1
    if sum(sp[2][j]) == 0:
        del sp[1][j]
        del sp[2][j]


def _units(specs: list[Spec]) -> list[tuple[int, int, int]]:
    """(架次下标, 服务区, 物资类) 的全部箱单位。"""
    out = []
    for i, sp in enumerate(specs):
        for a, ld in zip(sp[1], sp[2], strict=True):
            for k in range(NK):
                out += [(i, a, k)] * ld[k]
    return out


@dataclass
class ALNSConfig:
    iters: int = 4000
    seed: int = 0
    max_stops: int = 3
    q_min: int = 2
    q_max: int = 10
    top_m: int = 6
    t0: float = 300.0           # 初始温度（量纲同 scalar 目标；默认权重下 1 单位 ≈ 1 s 完成时间）
    t_end: float = 1.0
    polish_every: int = 200
    time_limit_s: float = 600.0
    # 目标权重：硬约束 / 加权延误 / 完成时间 / 能耗 / 架次（默认近似字典序）
    weights: tuple = (1e9, 1e4, 1.0, 1e-2, 1e-3)
    types: tuple[str, ...] | None = None


@dataclass
class ALNSResult:
    specs: list[Spec]
    metrics: Metrics
    order: list[int]
    history: list[tuple[int, float, float]] = field(default_factory=list)   # (迭代, 当前, 最优)
    op_stats: dict = field(default_factory=dict)
    runtime_s: float = 0.0


class ALNS:
    def __init__(self, inst: Q2Instance, cfg: ALNSConfig | None = None):
        self.inst = inst
        self.cfg = cfg or ALNSConfig()
        self.rng = random.Random(self.cfg.seed)
        self.types = self.cfg.types or inst.types
        self.destroy_ops = [self.d_random, self.d_area, self.d_worst, self.d_sortie, self.d_type]
        self.repair_ops = [self.r_greedy, self.r_regret]
        self.dw = [1.0] * len(self.destroy_ops)
        self.rw = [1.0] * len(self.repair_ops)
        self.ds = [[0, 0.0] for _ in self.destroy_ops]
        self.rs = [[0, 0.0] for _ in self.repair_ops]
        self.archive: dict[tuple, Template] = {}      # 被接受过的解中出现的全部模板（供候选池）

    # ------------------------------------------------------------------ 目标
    def F(self, m: Metrics) -> float:
        return m.scalar(self.cfg.weights)

    # ------------------------------------------------------------------ 插入候选
    def _candidates(self, specs: list[Spec], starts: list[float], a: int, k: int):
        """返回 (代理成本, 操作) 列表；操作为 ('add', i, None) / ('ins', i, pos) / ('new', g, None)。"""
        inst = self.inst
        ex, w = inst.exp_t[a, k], inst.prio[a, k]
        hd = inst.hard_d[a, k] if inst.hard_n[a, k] else INF
        out = []

        def unit_cost(t_done):
            c = w * max(0.0, t_done - ex)
            if t_done > hd:
                c += 1e5 * (t_done - hd)
            return c

        for i, sp in enumerate(specs):
            old = _tpl(inst, sp)
            s0 = starts[i] if i < len(starts) else 0.0
            if a in sp[1]:
                j = sp[1].index(a)
                loads = [ld[:] for ld in sp[2]]
                loads[j][k] += 1
                new = inst.evaluate(sp[0], sp[1], loads)
                if new.feasible:
                    d = new.duration_s - old.duration_s
                    out.append((unit_cost(s0 + new.done_s[j]) + 0.02 * w * d * old.n_boxes
                                + 50 * (new.energy_kwh - old.energy_kwh), ("add", i, None)))
            elif len(sp[1]) < self.cfg.max_stops:
                for pos in range(len(sp[1]) + 1):
                    route = sp[1][:pos] + [a] + sp[1][pos:]
                    ld0 = [0] * NK
                    ld0[k] = 1
                    loads = [ld[:] for ld in sp[2]]
                    loads.insert(pos, ld0)
                    new = inst.evaluate(sp[0], route, loads)
                    if new.feasible:
                        d = new.duration_s - old.duration_s
                        out.append((unit_cost(s0 + new.done_s[pos]) + 0.02 * w * d * old.n_boxes
                                    + 50 * (new.energy_kwh - old.energy_kwh), ("ins", i, pos)))
        for g in self.types:
            ld0 = [0] * NK
            ld0[k] = 1
            new = inst.evaluate(g, [a], [ld0])
            if new.feasible:
                est = self._type_ready.get(g, 0.0)
                out.append((unit_cost(est + new.done_s[0]) + 50 * new.energy_kwh + 300.0, ("new", g, None)))
        out.sort(key=lambda x: x[0])
        return out

    def _apply(self, specs: list[Spec], a: int, k: int, op) -> None:
        kind, x, pos = op
        if kind == "add":
            sp = specs[x]
            sp[2][sp[1].index(a)][k] += 1
        elif kind == "ins":
            sp = specs[x]
            ld0 = [0] * NK
            ld0[k] = 1
            sp[1].insert(pos, a)
            sp[2].insert(pos, ld0)
        else:
            ld0 = [0] * NK
            ld0[k] = 1
            specs.append([x, [a], [ld0]])

    def _full(self, specs: list[Spec]) -> tuple[float, Metrics, list[float]]:
        tpls = specs_to_tpls(self.inst, specs)
        order = rule_order(self.inst, tpls)
        sch = decode(self.inst, tpls, order)
        m = metrics(self.inst, sch)
        return self.F(m), m, [x.start_s for x in sch]

    def _refresh_ready(self, specs: list[Spec], starts: list[float]) -> None:
        """估计各机型"再加一个架次"最早能开始的时刻：取该型资源的第 1 小空闲时刻（粗略代理）。"""
        inst = self.inst
        self._type_ready = {}
        for g, p in inst.tp.items():
            ends = sorted(starts[i] + _tpl(inst, sp).duration_s for i, sp in enumerate(specs) if sp[0] == g)
            n = p.n_drones
            self._type_ready[g] = ends[-n] if len(ends) >= n else 0.0

    def _insert_units(self, specs: list[Spec], units: list[tuple[int, int]], regret: bool) -> None:
        f, m, starts = self._full(specs)
        self._refresh_ready(specs, starts)
        pending = units[:]
        while pending:
            if regret:
                best_u, best_reg, best_cands = None, -INF, None
                for u in pending:
                    c = self._candidates(specs, starts, *u)
                    if not c:
                        continue
                    reg = (c[1][0] - c[0][0]) if len(c) > 1 else INF
                    if reg > best_reg:
                        best_u, best_reg, best_cands = u, reg, c
                if best_u is None:
                    raise RuntimeError("无可行插入位置")
                u, cands = best_u, best_cands
            else:
                u = pending[0]
                cands = self._candidates(specs, starts, *u)
                if not cands:
                    raise RuntimeError(f"箱单位 {u} 无可行插入位置")
            # 对代理成本最小的前 M 个做完整评估
            best = None
            for _, op in cands[: self.cfg.top_m]:
                trial = _clone(specs)
                self._apply(trial, u[0], u[1], op)
                ft, _, st = self._full(trial)
                if best is None or ft < best[0]:
                    best = (ft, op, st)
            self._apply(specs, u[0], u[1], best[1])
            starts = best[2]
            self._refresh_ready(specs, starts)
            pending.remove(u)

    # ------------------------------------------------------------------ 破坏算子
    def d_random(self, specs, q):
        us = _units(specs)
        pick = self.rng.sample(us, min(q, len(us)))
        return [(a, k) for _, a, k in pick]

    def d_area(self, specs, q):
        a = self.rng.randrange(self.inst.n_area)
        return [(aa, k) for _, aa, k in _units(specs) if aa == a]

    def d_worst(self, specs, q):
        inst = self.inst
        _, _, starts = self._full(specs)
        scored = []
        for i, sp in enumerate(specs):
            t = _tpl(inst, sp)
            for a, ld, dn in zip(t.route, t.loads, t.done_s, strict=True):
                for k, n in enumerate(ld):
                    for _ in range(n):
                        late = max(0.0, starts[i] + dn - inst.exp_t[a, k]) * inst.prio[a, k]
                        scored.append((late * (0.7 + 0.6 * self.rng.random()), a, k))
        scored.sort(reverse=True)
        return [(a, k) for _, a, k in scored[:q]]

    def d_sortie(self, specs, q):
        if not specs:
            return []
        n = 1 if self.rng.random() < 0.6 else 2
        idx = self.rng.sample(range(len(specs)), min(n, len(specs)))
        out = []
        for i in idx:
            sp = specs[i]
            for a, ld in zip(sp[1], sp[2], strict=True):
                for k in range(NK):
                    out += [(a, k)] * ld[k]
        return out

    def d_type(self, specs, q):
        g = self.rng.choice(self.types)
        idx = [i for i, sp in enumerate(specs) if sp[0] == g]
        if not idx:
            return self.d_random(specs, q)
        sp = specs[self.rng.choice(idx)]
        out = []
        for a, ld in zip(sp[1], sp[2], strict=True):
            for k in range(NK):
                out += [(a, k)] * ld[k]
        return out

    # ------------------------------------------------------------------ 修复算子
    def r_greedy(self, specs, units):
        inst = self.inst
        units.sort(key=lambda u: (inst.hard_d[u] if inst.hard_n[u] else INF, inst.exp_t[u], -inst.prio[u],
                                  self.rng.random()))
        self._insert_units(specs, units, regret=False)

    def r_regret(self, specs, units):
        self._insert_units(specs, units, regret=True)

    # ------------------------------------------------------------------ 主循环
    def construct(self) -> list[Spec]:
        inst = self.inst
        units = [(a, k) for a in range(inst.n_area) for k in range(NK) for _ in range(int(inst.demand[a, k]))]
        specs: list[Spec] = []
        self.r_greedy(specs, units)
        return specs

    def run(self, init: list[Spec] | None = None) -> ALNSResult:
        cfg = self.cfg
        t_start = time.perf_counter()
        cur = _clone(init) if init else self.construct()
        f_cur, _, _ = self._full(cur)
        best, f_best = _clone(cur), f_cur
        temp = cfg.t0
        cooling = (cfg.t_end / cfg.t0) ** (1.0 / max(cfg.iters, 1))
        hist = []
        for it in range(cfg.iters):
            if time.perf_counter() - t_start > cfg.time_limit_s:
                break
            di = self.rng.choices(range(len(self.destroy_ops)), self.dw)[0]
            ri = self.rng.choices(range(len(self.repair_ops)), self.rw)[0]
            q = self.rng.randint(cfg.q_min, cfg.q_max)
            trial = _clone(cur)
            removed = self.destroy_ops[di](trial, q)
            for a, k in removed:
                for sp in trial:
                    if a in sp[1] and sp[2][sp[1].index(a)][k] > 0:
                        _remove_unit(sp, a, k)
                        break
            trial = [sp for sp in trial if sp[1]]
            try:
                self.repair_ops[ri](trial, list(removed))
            except RuntimeError:
                continue
            f_t, _, _ = self._full(trial)
            score = 0.0
            accepted_before = f_cur
            if f_t < f_best - 1e-9:
                best, f_best = _clone(trial), f_t
                cur, f_cur = trial, f_t
                score = 3.0
            elif f_t < f_cur - 1e-9:
                cur, f_cur = trial, f_t
                score = 2.0
            elif self.rng.random() < math.exp(-(f_t - f_cur) / max(temp, 1e-9)):
                cur, f_cur = trial, f_t
                score = 0.5
            if score > 0 or f_cur != accepted_before:
                for t in specs_to_tpls(self.inst, cur):
                    self.archive[t.key()] = t
            self.ds[di][0] += 1
            self.ds[di][1] += score
            self.rs[ri][0] += 1
            self.rs[ri][1] += score
            if (it + 1) % 50 == 0:
                for ws, st in ((self.dw, self.ds), (self.rw, self.rs)):
                    for j in range(len(ws)):
                        if st[j][0]:
                            ws[j] = 0.8 * ws[j] + 0.2 * max(st[j][1] / st[j][0], 0.05)
                        st[j] = [0, 0.0]
            temp *= cooling
            if (it + 1) % 25 == 0:
                hist.append((it + 1, f_cur, f_best))
        m_final, order = evaluate_specs(self.inst, best, polish=3)
        return ALNSResult(best, m_final, order, hist,
                          {"destroy_weights": dict(zip([o.__name__ for o in self.destroy_ops], self.dw, strict=True)),
                           "repair_weights": dict(zip([o.__name__ for o in self.repair_ops], self.rw, strict=True))},
                          time.perf_counter() - t_start)
