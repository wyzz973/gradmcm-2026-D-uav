"""组内具体指派：按开始时刻贪心区间着色，给各组的运输机、电池、中继机、能源组件分配具体编号。

区间图是完美图，按开始时刻依次处理、每次取任一已空闲单位（否则启用新单位），用到的单位数恰好等于
最大重叠数，即子集表给出的需求 v_r(G_k)。编号按组依次从库存编号中划拨；超出库存的部分用
"缺口占位编号"（如 UC-缺1）标出，便于在甘特图与说明中指出缺在哪里。

备选口径"保留问题三原编号"：各组直接沿用问题三指派的机号、电池号、组件号，统计各组用到的不同编号数，
并列出被多个组同时用到的编号（此口径下这些编号不能归属单一组，需另配）。
"""
from __future__ import annotations

import heapq

import pandas as pd

from .data import EPS_S, RELAY_RES, RES, Q4Instance, Task
from .subsets import SubsetTables


def group_tasks(tb: SubsetTables, mask: int) -> tuple[list[Task], list[Task]]:
    """组内的运输架次与（按引用复制的）中继架次。"""
    inst = tb.inst
    tr = [inst.transport[k] for i in range(tb.n) if mask >> i & 1 for k in tb.node_tasks[i]]
    rel = inst.relay_by_id()
    rs = [rel[x] for x in tb.relay_mask_ids(int(tb.refmask[mask]))]
    return tr, rs


def greedy_coloring(inst: Q4Instance, tasks: list[Task], res: str) -> list[tuple[Task, int]]:
    """返回 (任务, 组内单位序号)；单位数 = 最大重叠数。"""
    items = sorted(tasks, key=lambda t: (inst.interval(t, res)[0], t.task_id))
    free: list[tuple[float, int]] = []         # (可用时刻, 单位序号)
    n_units = 0
    out = []
    for t in items:
        s, e = inst.interval(t, res)
        if free and free[0][0] <= s + EPS_S:
            _, u = heapq.heappop(free)
        else:
            u = n_units
            n_units += 1
        out.append((t, u))
        heapq.heappush(free, (e, u))
    return out


def assign_units(tb: SubsetTables, masks: list[int], k_label: int) -> pd.DataFrame:
    """对一个划分做单位级指派，返回逐任务的指派表。"""
    inst = tb.inst
    pools = {r: list(inst.unit_ids[r]) for r in RES}
    gap_ctr = {r: 0 for r in RES}
    rows = []
    for g, m in enumerate(masks, 1):
        tr, rs = group_tasks(tb, m)
        for res in RES:
            tasks = rs if res in RELAY_RES else [t for t in tr if t.type_id == res[1]]
            if not tasks:
                continue
            col = greedy_coloring(inst, tasks, res)
            n_units = 1 + max(u for _, u in col)
            ids = []
            for _ in range(n_units):
                if pools[res]:
                    ids.append(pools[res].pop(0))
                else:
                    gap_ctr[res] += 1
                    ids.append(f"{res}-缺{gap_ctr[res]}")
            for t, u in col:
                s, e = inst.interval(t, res)
                rows.append({"K": k_label, "group": g, "res": res, "unit_id": ids[u], "shortage": ids[u].find("缺") >= 0,
                             "task_id": t.task_id, "kind": t.kind, "type_id": t.type_id, "start_s": t.start_s,
                             "return_s": t.return_s, "busy_until_s": e, "occupy_start_s": s,
                             "orig_unit": t.unit_id if res[0] in "UR" else t.energy_unit_id})
    return pd.DataFrame(rows)


def keep_original_ids(tb: SubsetTables, masks: list[int], k_label: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """备选口径：沿用问题三的具体编号。返回 (各组各类不同编号数, 跨组共用的编号)。"""
    per_group, owners = [], {}
    for g, m in enumerate(masks, 1):
        tr, rs = group_tasks(tb, m)
        row = {"K": k_label, "group": g}
        for res in RES:
            tasks = rs if res in RELAY_RES else [t for t in tr if t.type_id == res[1]]
            ids = {t.unit_id if res[0] in "UR" else t.energy_unit_id for t in tasks} - {None}
            row[res] = len(ids)
            for x in ids:
                owners.setdefault((res, x), set()).add(g)
        per_group.append(row)
    shared = [{"K": k_label, "res": r, "unit_id": x, "groups": ",".join(map(str, sorted(gs)))}
              for (r, x), gs in sorted(owners.items()) if len(gs) > 1]
    return pd.DataFrame(per_group), pd.DataFrame(shared, columns=["K", "res", "unit_id", "groups"])
