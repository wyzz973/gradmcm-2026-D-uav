"""思路 3：按箱指派的紧凑 MILP（不枚举装载模式，用于交叉验证，也是问题二的建模起点）。

单区 i，货箱集合 B，架次槽 k = 1..K，机型 g ∈ G：
  变量  x[b,k] ∈ {0,1}  箱 b 放入第 k 架次
        y[k,g] ∈ {0,1}  第 k 架次用机型 g
        w_k, e_k, t_k ≥ 0  载重、往返能耗、往返时长
  约束  Σ_k x[b,k] = 1                         每箱恰好一次
        Σ_g y[k,g] ≤ 1                         每架次至多一个机型
        x[b,k] ≤ Σ_g y[k,g]                    只能装入启用的架次
        w_k = Σ_b w_b x[b,k]
        w_k ≤ Σ_g ⌊q*_{g,i}⌋ y[k,g]            返航能量约束（能耗随载重单调 ⇔ 载重上限 q*）
        Σ_b v_b x[b,k] ≤ Σ_g V_g y[k,g]        容积
        e_k ≥ E_g(w0) + E_g'(w0)(w_k − w0) − M(1 − y[k,g])   ∀g, ∀ 整数 w0 ∈ [0, ⌊q*⌋]
        t_k ≥ T⁰_g + τ_g Σ_b x[b,k] − M(1 − y[k,g])
  能耗 E_g(w) 关于 w 严格凸，货箱重量均为整数 kg ⇒ 载重只取整数，整数点切线外逼近在全部可行载重上**零误差**。
  对称破除：启用的架次排前（Σ_g y 非增）、载重非增；同类货箱按编号依次放入（槽号非减）。
  目标按字典序：架次数 Σ y → 能耗 Σ e → 时间 Σ t。
"""
from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ...io.schema import KIND_ORDER
from ...physics.energy import d_arc_energy_dq, direct_trip_energy
from .model import OBJECTIVES, AreaPlan, Q1Instance, direct_trip_duration, make_pattern

_REL = 1e-9
_ABS = 1e-7


def solve_area_compact(inst: Q1Instance, area: str, order: Sequence[str] = OBJECTIVES,
                       types: Sequence[str] | None = None, k_max: int | None = None,
                       time_limit: float = 60.0) -> tuple[AreaPlan, dict]:
    t_start = time.perf_counter()
    scn, arcs = inst.scn, inst.arcs
    out, back = arcs[(scn.depot_id, area)], arcs[(area, scn.depot_id)]
    boxes = sorted(scn.boxes_by_area[area], key=lambda b: (KIND_ORDER.index(b.kind), b.seq))
    nb = len(boxes)
    types = tuple(types or inst.types)
    K = int(k_max or nb)
    G = len(types)

    # 机型参数
    cap = {}
    for g in types:
        qs = inst.qstar[(area, g)]
        cap[g] = -1 if (qs is None or math.isnan(qs)) else math.floor(qs + 1e-9)
    w_b = np.array([b.weight_kg for b in boxes])
    v_b = np.array([b.volume_m3 for b in boxes])
    wmax = max(max(cap.values()), 0)

    # 变量编号：x[b,k] | y[k,g] | w_k | e_k | t_k
    nx, ny = nb * K, K * G
    ix = lambda b, k: b * K + k                 # noqa: E731
    iy = lambda k, gi: nx + k * G + gi         # noqa: E731
    iw = lambda k: nx + ny + k                 # noqa: E731
    ie = lambda k: nx + ny + K + k             # noqa: E731
    it = lambda k: nx + ny + 2 * K + k         # noqa: E731
    nv = nx + ny + 3 * K

    rows_A, lb, ub = [], [], []

    def add(coefs: dict[int, float], lo: float, hi: float) -> None:
        rows_A.append(coefs)
        lb.append(lo)
        ub.append(hi)

    for b in range(nb):                                   # 每箱恰好一次
        add({ix(b, k): 1.0 for k in range(K)}, 1.0, 1.0)
    for k in range(K):
        add({iy(k, gi): 1.0 for gi in range(G)}, -np.inf, 1.0)          # 至多一个机型
        for b in range(nb):                                              # x ≤ Σy
            add({ix(b, k): 1.0, **{iy(k, gi): -1.0 for gi in range(G)}}, -np.inf, 0.0)
        c = {iw(k): 1.0}                                                 # w_k = Σ w_b x
        for b in range(nb):
            c[ix(b, k)] = -w_b[b]
        add(c, 0.0, 0.0)
        c = {iw(k): 1.0, **{iy(k, gi): -float(max(cap[g], 0)) for gi, g in enumerate(types)}}
        add(c, -np.inf, 0.0)                                             # w_k ≤ Σ cap_g y
        c = {ix(b, k): v_b[b] for b in range(nb)}                        # 体积
        for gi, g in enumerate(types):
            c[iy(k, gi)] = -scn.drone_types[g].max_volume_m3
        add(c, -np.inf, 1e-9)                                           # 与模式枚举的容差一致
        for gi, g in enumerate(types):                                   # 能耗切线
            if cap[g] < 0:
                continue
            dt = scn.drone_types[g]
            for w0 in range(0, cap[g] + 1):
                E0 = direct_trip_energy(dt, out, back, float(w0), scn.const)
                s0 = d_arc_energy_dq(dt, out, float(w0), scn.const)
                M = E0 + s0 * (wmax - w0) + 1.0
                # e_k − s0·w_k − M·y ≥ E0 − s0·w0 − M
                add({ie(k): 1.0, iw(k): -s0, iy(k, gi): -M}, E0 - s0 * w0 - M, np.inf)
            # 时长：t_k − τ_g Σx − M y ≥ T⁰_g − M
            T0 = direct_trip_duration(dt, out, back, 0)
            tau = dt.load_per_box_s + dt.handover_per_box_s
            Mt = T0 + tau * nb + 1.0
            c = {it(k): 1.0, iy(k, gi): -Mt}
            for b in range(nb):
                c[ix(b, k)] = -tau
            add(c, T0 - Mt, np.inf)
    for k in range(K - 1):                                               # 对称破除
        add({**{iy(k, gi): 1.0 for gi in range(G)}, **{iy(k + 1, gi): -1.0 for gi in range(G)}}, 0.0, np.inf)
        add({iw(k): 1.0, iw(k + 1): -1.0}, 0.0, np.inf)
    for b in range(nb - 1):                                              # 同类箱槽号非减
        if boxes[b].kind == boxes[b + 1].kind:
            c = {ix(b, k): float(k) for k in range(K)}
            for k in range(K):
                c[ix(b + 1, k)] = c.get(ix(b + 1, k), 0.0) - float(k)
            add(c, -np.inf, 0.0)

    A = lil_matrix((len(rows_A), nv))
    for r, coefs in enumerate(rows_A):
        for j, v in coefs.items():
            A[r, j] = v
    A = A.tocsr()
    lo_b = np.zeros(nv)
    hi_b = np.full(nv, np.inf)
    hi_b[:nx + ny] = 1.0
    for k in range(K):
        for gi, g in enumerate(types):
            if cap[g] < 0:
                hi_b[iy(k, gi)] = 0.0
    integrality = np.zeros(nv)
    integrality[:nx + ny] = 1

    cost = {"sorties": np.zeros(nv), "energy": np.zeros(nv), "time": np.zeros(nv)}
    cost["sorties"][nx:nx + ny] = 1.0
    cost["energy"][nx + ny + K:nx + ny + 2 * K] = 1.0
    cost["time"][nx + ny + 2 * K:] = 1.0

    cons = [LinearConstraint(A, np.array(lb), np.array(ub))]
    stages = []
    res = None
    for obj in order:
        c = cost[obj]
        res = milp(c=c, constraints=cons, integrality=integrality, bounds=Bounds(lo_b, hi_b),
                   options={"disp": False, "time_limit": time_limit})
        retried = False
        if res.x is None:
            # HiGHS 预求解偶尔在大 M 约束上误判不可行（扩展实例"需求 ×2 的 S002"时间阶段复现）；
            # 关闭预求解重试一次，模型不变，只换求解路径
            res = milp(c=c, constraints=cons, integrality=integrality, bounds=Bounds(lo_b, hi_b),
                       options={"disp": False, "time_limit": time_limit, "presolve": False})
            retried = True
        stages.append({"objective": obj, "status": int(res.status), "message": str(res.message),
                       "value": float(res.fun) if res.x is not None else None, "presolve_off_retry": retried})
        if res.x is None:
            raise RuntimeError(f"{area} 紧凑 MILP 在目标 {obj} 失败：{res.message}")
        slack = 0.5 if obj == "sorties" else max(_ABS, abs(res.fun) * _REL)
        cons.append(LinearConstraint(c[None, :], -np.inf, res.fun + slack))

    x = res.x
    items: Counter = Counter()
    for k in range(K):
        used = [gi for gi in range(G) if x[iy(k, gi)] > 0.5]
        if not used:
            continue
        g = types[used[0]]
        counts = [0, 0, 0, 0]
        for b in range(nb):
            if x[ix(b, k)] > 0.5:
                counts[KIND_ORDER.index(boxes[b].kind)] += 1
        if sum(counts) == 0:
            continue
        items[make_pattern(scn, arcs, area, g, counts, inst.unit_w, inst.unit_v)] += 1
    ap = AreaPlan(area, list(items.items()))
    info = {"area_id": area, "n_vars": nv, "n_int_vars": nx + ny, "n_cons": len(rows_A), "k_slots": K,
            "stages": stages, "runtime_s": time.perf_counter() - t_start}
    return ap, info
