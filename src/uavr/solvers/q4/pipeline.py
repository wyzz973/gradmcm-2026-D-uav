"""问题四一键流程：读取问题三方案 → 子集表 → 精确枚举（主）→ MILP 与启发式交叉验证 → 缺口归因
→ 组内单位指派 → 独立校验 → 导出全部结果表与运行摘要。

输出（out_dir 下）：
  q4_partition_config.csv    模板 Q4_分区配置（K = 2、3 的推荐方案）
  q4_groups_detail.csv       各组服务区、任务数、工作量、中继引用、各类需求
  q4_plans.csv               每个 K 的推荐方案、资源最省方案、最均衡方案
  q4_pareto.csv              精确 Pareto 前沿（β = 0 与 β = 推荐值两套）
  q4_sensitivity.csv         均衡门槛 β、资源权重、工作量口径的敏感性
  q4_compare_K.csv           K = 2 与 K = 3 在资源规模、冗余、均衡、缺口上的比较
  q4_xval_milp.csv           一体化 MILP 与枚举的逐项对照
  q4_xval_heuristic.csv      谱聚类 / 地理 K-Means / 随机起点 + 局部搜索与精确最优的对照
  q4_supernodes.csv          超节点、单独执行需求、Shapley 值
  q4_synergy_edges.csv       资源协同增益图的边
  q4_gap_decomposition.csv   逐类资源：冗余 = 峰值错位 + 共享复制；缺口 = max(0, 冗余 − 富余)；原因
  q4_group_excess.csv        组超额归因
  q4_shared_pool.csv         消除缺口所需的最小共享机动池（扩展 b）
  q4_unit_assignment.csv     组内具体单位指派（贪心区间着色）
  q4_keep_original_ids.csv   备选口径：沿用问题三原编号时各组的编号数；q4_shared_original_ids.csv 跨组共用的编号
  q4_occupancy_profiles.csv  各组各类资源的占用剖面（出图用）
  q4_check.json / .md        独立校验报告
  q4_summary.json / .md      运行摘要（关键数值、耗时、告警）
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ...checker.q4 import check_q4, write_report
from ...domain.solution import Solution
from . import enumerate as EN
from .assign import assign_units, group_tasks, keep_original_ids
from .attribution import cause_text, decompose, group_excess, identity_checks, shapley
from .data import RES, RES_CN, build_instance
from .heuristic import objective_key, run_heuristics, synergy_matrix
from .milp import pool_table, solve_partition_milp
from .subsets import WORKLOADS, SubsetTables, build_tables

TEMPLATE_COLS = ["K（2或3）", "任务组编号", "服务区列表", "A型运输无人机数", "B型运输无人机数", "C型运输无人机数",
                 "A型电池组数", "B型电池组数", "C型电池组数", "中继无人机数", "中继能源组件数"]
BETAS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def _js(x):
    if isinstance(x, dict):
        return {str(k): _js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_js(v) for v in x]
    if isinstance(x, np.ndarray):
        return _js(x.tolist())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _groups_str(tb: SubsetTables, masks) -> str:
    return " | ".join(",".join(tb.areas_of(int(m))) for m in masks)


def _plan_row(tb: SubsetTables, ev: EN.Evaluated, i: int, K: int, rule: str, beta, wkind: str,
              workload: str) -> dict:
    return {"K": K, "rule": rule, "beta": beta, "weights": wkind, "workload": workload,
            "groups": _groups_str(tb, ev.masks[i]),
            "f_gap": float(ev.f_gap[i]), "f_tot": float(ev.f_tot[i]),
            "max_share": float(ev.f_bal[i]), "min_share": float(ev.min_share[i]),
            **{f"need_{r}": int(ev.need[i, ri]) for ri, r in enumerate(RES)},
            **{f"gap_{r}": int(ev.gap_vec[i, ri]) for ri, r in enumerate(RES)},
            "redundancy_total": int(ev.redundancy[i].sum())}


def _save(df: pd.DataFrame, out: Path, name: str) -> None:
    df.to_csv(out / name, index=False, encoding="utf-8-sig")


def run(q3_path: str | Path, out_dir: str | Path, beta: float = 0.5, wkind: str = "unit",
        workload: str = "busy_h", orphan_policy: str = "drop", n_random: int = 30,
        do_milp: bool = True, do_heur: bool = True) -> dict:
    t_all = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sol = Solution.from_json(Path(q3_path))
    inst = build_instance(sol, str(q3_path), orphan_policy)
    t0 = time.perf_counter()
    tb = build_tables(inst)
    timing: dict[str, float] = {"tables_s": time.perf_counter() - t0}
    c_unit = EN.weights(tb, wkind)

    # ---------------- 超节点、Shapley、协同图 ----------------
    t0 = time.perf_counter()
    phi = shapley(tb)
    timing["shapley_s"] = time.perf_counter() - t0
    cs = EN.weights(tb, "stock")
    sn = []
    for i, g in enumerate(tb.nodes):
        m = 1 << i
        sn.append({"node": i + 1, "areas": ",".join(g), "n_transport": len(tb.node_tasks[i]),
                   "relay_refs": ",".join(tb.node_refs[i]),
                   **{f"wl_{k}": float(v[i]) for k, v in tb.node_wl.items()},
                   **{f"alone_{r}": int(tb.req[m, ri]) for ri, r in enumerate(RES)},
                   **{f"shapley_{r}": float(phi[i, ri]) for ri, r in enumerate(RES)},
                   "shapley_stock_norm": float(phi[i] @ cs)})
    _save(pd.DataFrame(sn), out, "q4_supernodes.csv")
    S = synergy_matrix(tb)
    edges = [{"i": i + 1, "j": j + 1, "areas_i": ",".join(tb.nodes[i]), "areas_j": ",".join(tb.nodes[j]),
              "synergy_stock_norm": float(S[i, j]),
              **{f"save_{r}": int(tb.req[1 << i, ri] + tb.req[1 << j, ri] - tb.req[(1 << i) | (1 << j), ri])
                 for ri, r in enumerate(RES)}}
             for i in range(tb.n) for j in range(i + 1, tb.n)]
    _save(pd.DataFrame(edges), out, "q4_synergy_edges.csv")

    cfg_rows, detail, plans, pareto, sens, cmpk, xm, xh = [], [], [], [], [], [], [], []
    decs, excs, pools, asgs, keeps, shares_orig, profs = [], [], [], [], [], [], []
    per_k: dict[int, dict] = {}
    for K in (2, 3):
        if tb.n < K:
            per_k[K] = {"feasible": False, "reason": f"超节点只有 {tb.n} 个，无法分成 {K} 组"}
            continue
        t0 = time.perf_counter()
        P = EN.enumerate_partitions(tb.n, K)
        assert len(P) == EN.stirling2(tb.n, K)
        ev = EN.evaluate(tb, P, wkind, workload)
        t_enum = time.perf_counter() - t0
        timing[f"enumerate_K{K}_s"] = t_enum

        for b in sorted({0.0, beta}):
            front, cnt, rep = EN.pareto_front(ev, b)
            for q in range(len(front)):
                i = int(rep[q])
                pareto.append({"K": K, "beta": b, "f_gap": float(front[q, 0]), "f_tot": float(front[q, 1]),
                               "max_share": float(front[q, 2]), "min_share": float(ev.min_share[i]),
                               "n_partitions_same_value": int(cnt[q]), "groups": _groups_str(tb, ev.masks[i]),
                               **{f"need_{r}": int(ev.need[i, ri]) for ri, r in enumerate(RES)}})

        idx = {"main": EN.select(ev, "main", beta), "min_resource": EN.select(ev, "min_resource"),
               "most_balanced": EN.select(ev, "most_balanced")}
        for rule, i in idx.items():
            if i >= 0:
                b = beta if rule == "main" else (0.0 if rule == "min_resource" else None)
                plans.append(_plan_row(tb, ev, i, K, rule, b, wkind, workload))

        for b in BETAS:
            i = EN.select(ev, "main", b)
            row = {"dimension": "beta", "value": b}
            sens.append({**row, **(_plan_row(tb, ev, i, K, "main", b, wkind, workload) if i >= 0 else
                                   {"K": K, "feasible": False})})
        ev_s = EN.evaluate(tb, P, "stock", workload)
        i = EN.select(ev_s, "main", beta)
        if i >= 0:
            sens.append({"dimension": "weights", "value": "stock",
                         **_plan_row(tb, ev_s, i, K, "main", beta, "stock", workload)})
        for wk in WORKLOADS:
            if wk == workload:
                continue
            ev_w = EN.evaluate(tb, P, wkind, wk)
            i = EN.select(ev_w, "main", beta)
            if i >= 0:
                sens.append({"dimension": "workload", "value": wk, **_plan_row(tb, ev_w, i, K, "main", beta, wkind, wk)})

        if do_milp:
            for b in sorted({0.0, beta}):
                r = solve_partition_milp(tb, K, b, wkind, workload)
                i = EN.select(ev, "main", b)
                if i < 0:
                    xm.append({"K": K, "beta": b, "match": r.status != "optimal", "milp_status": r.status,
                               "enum_groups": "（无可行划分）"})
                    continue
                xm.append({"K": K, "beta": b, "enum_f_gap": float(ev.f_gap[i]), "milp_f_gap": r.f_gap,
                           "enum_f_tot": float(ev.f_tot[i]), "milp_f_tot": r.f_tot,
                           "enum_max_share": float(ev.f_bal[i]), "milp_max_share": r.f_bal,
                           "match": bool(abs(ev.f_gap[i] - r.f_gap) < 1e-6 and abs(ev.f_tot[i] - r.f_tot) < 1e-6
                                         and abs(ev.f_bal[i] - r.f_bal) < 1e-6),
                           "same_partition": _groups_str(tb, ev.masks[i]) == _groups_str(tb, sorted(r.masks, key=lambda m: m & -m)),
                           "enum_groups": _groups_str(tb, ev.masks[i]),
                           "milp_groups": _groups_str(tb, sorted(r.masks, key=lambda m: m & -m)),
                           "enum_time_s": t_enum, "milp_time_s": r.runtime_s, "milp_status": r.status})

        i_main = idx["main"]
        if i_main < 0:
            per_k[K] = {"feasible": False, "reason": f"β = {beta} 下没有满足均衡门槛的划分"}
            continue
        masks = [int(m) for m in ev.masks[i_main]]

        if do_heur:
            opt_key = objective_key(tb, masks, beta, c_unit, workload)
            t0 = time.perf_counter()
            hs = run_heuristics(tb, K, beta, wkind, workload, n_random)
            timing[f"heuristic_K{K}_s"] = time.perf_counter() - t0
            for h in hs:
                xh.append({"K": K, "start": h.start, "groups": _groups_str(tb, h.masks),
                           "violation": h.key[0], "f_gap": h.key[1] if len(h.key) > 1 else np.nan,
                           "f_tot": h.key[2] if len(h.key) > 2 else np.nan,
                           "max_share": h.key[3] if len(h.key) > 3 else np.nan,
                           "optimal": bool(h.key == opt_key), "moves": h.moves, "time_s": h.runtime_s})

        dec = decompose(tb, masks)
        dec["cause"] = dec.apply(cause_text, axis=1)
        dec.insert(0, "K", K)
        decs.append(dec)
        exc = group_excess(tb, masks, phi)
        exc.insert(0, "K", K)
        excs.append(exc)
        idc = identity_checks(tb, masks, phi, dec, exc)
        for p in pool_table(tb, masks):
            pools.append({"K": K, "res": p.res, "res_cn": RES_CN[p.res], "pool": p.pool,
                          "dedicated": ",".join(map(str, p.dedicated)), "total": p.total, "stock": p.stock,
                          "status": p.status})
        asg = assign_units(tb, masks, K)
        asgs.append(asg)
        kp, sh = keep_original_ids(tb, masks, K)
        keeps.append(kp)
        shares_orig.append(sh)

        Wn = float(tb.wl[workload][tb.full])
        need_sum = np.zeros(len(RES), dtype=int)
        for g, m in enumerate(masks, 1):
            need = tb.req[m]
            need_sum += need
            cfg_rows.append({TEMPLATE_COLS[0]: K, TEMPLATE_COLS[1]: g, TEMPLATE_COLS[2]: ",".join(tb.areas_of(m)),
                             **{col: int(need[ri]) for col, ri in zip(TEMPLATE_COLS[3:], range(len(RES)), strict=True)}})
            tr, rs = group_tasks(tb, m)
            detail.append({"K": K, "group": g, "areas": ",".join(tb.areas_of(m)),
                           "supernodes": "; ".join("+".join(tb.nodes[i]) for i in range(tb.n) if m >> i & 1),
                           "n_transport": len(tr), "n_relay_refs": len(rs),
                           "relay_sorties": ",".join(t.task_id for t in rs),
                           "stations": ",".join(sorted({t.station_id or "" for t in rs})),
                           "busy_h": float(tb.wl["busy_h"][m]), "share": float(tb.wl[workload][m] / Wn) if Wn else np.nan,
                           "boxes": int(tb.wl["boxes"][m]), "weight_kg": float(tb.wl["weight_kg"][m]),
                           "energy_kwh": float(tb.wl["energy_kwh"][m]), "population": float(tb.wl["population"][m]),
                           "last_return_s": max((t.return_s for t in tr + rs), default=0.0),
                           **{f"need_{r}": int(need[ri]) for ri, r in enumerate(RES)}})
            for res in RES:
                ev_t = tb.events[res]
                prof = tb.profile(m, res)
                profs += [{"K": K, "group": g, "res": res, "t_s": float(t), "count": int(v)}
                          for t, v in zip(ev_t, prof, strict=True)]
        for res in RES:
            prof = tb.profile(tb.full, res)
            profs += [{"K": K, "group": 0, "res": res, "t_s": float(t), "count": int(v)}
                      for t, v in zip(tb.events[res], prof, strict=True)]

        shares = tb.wl[workload][np.array(masks)] / Wn if Wn else np.zeros(K)
        dup = sum(bin(int(tb.refmask[m])).count("1") for m in masks) - bin(int(tb.refmask[tb.full])).count("1")
        cmpk.append({"K": K, "groups": _groups_str(tb, masks), "need_total": int(need_sum.sum()),
                     "joint_total": int(tb.joint.sum()), "stock_total": int(tb.stock.sum()),
                     "redundancy_total": int(need_sum.sum() - tb.joint.sum()),
                     "gap_total": int(np.maximum(need_sum - tb.stock, 0).sum()),
                     "max_share": float(shares.max()), "min_share": float(shares.min()),
                     "spread": float((shares.max() - shares.min()) / shares.mean()) if len(shares) else np.nan,
                     "relay_duplicated_sorties": int(dup),
                     **{f"need_{r}": int(need_sum[ri]) for ri, r in enumerate(RES)},
                     **{f"gap_{r}": int(max(0, need_sum[ri] - tb.stock[ri])) for ri, r in enumerate(RES)},
                     **{f"idle_{r}": int(max(0, tb.stock[ri] - need_sum[ri])) for ri, r in enumerate(RES)}})
        per_k[K] = {"feasible": True, "n_partitions": int(len(P)), "groups": [tb.areas_of(m) for m in masks],
                    "need": {r: int(need_sum[ri]) for ri, r in enumerate(RES)},
                    "gap": {r: int(max(0, need_sum[ri] - tb.stock[ri])) for ri, r in enumerate(RES)},
                    "max_share": float(shares.max()), "min_share": float(shares.min()),
                    "causes": [x for x in dec["cause"] if x], "identities": idc}

    # ---------------- 写出 ----------------
    cfg_df = pd.DataFrame(cfg_rows, columns=TEMPLATE_COLS)
    _save(cfg_df, out, "q4_partition_config.csv")
    _save(pd.DataFrame(detail), out, "q4_groups_detail.csv")
    _save(pd.DataFrame(plans), out, "q4_plans.csv")
    _save(pd.DataFrame(pareto), out, "q4_pareto.csv")
    _save(pd.DataFrame(sens), out, "q4_sensitivity.csv")
    _save(pd.DataFrame(cmpk), out, "q4_compare_K.csv")
    _save(pd.DataFrame(xm), out, "q4_xval_milp.csv")
    _save(pd.DataFrame(xh), out, "q4_xval_heuristic.csv")
    if decs:
        d = pd.concat(decs, ignore_index=True)
        d["group_need"] = d["group_need"].map(lambda v: ",".join(map(str, v)))
        _save(d, out, "q4_gap_decomposition.csv")
        _save(pd.concat(excs, ignore_index=True), out, "q4_group_excess.csv")
    _save(pd.DataFrame(pools), out, "q4_shared_pool.csv")
    asg_df = pd.concat(asgs, ignore_index=True) if asgs else pd.DataFrame()
    _save(asg_df, out, "q4_unit_assignment.csv")
    if keeps:
        _save(pd.concat(keeps, ignore_index=True), out, "q4_keep_original_ids.csv")
        _save(pd.concat(shares_orig, ignore_index=True), out, "q4_shared_original_ids.csv")
    _save(pd.DataFrame(profs), out, "q4_occupancy_profiles.csv")

    rep = check_q4(sol, cfg_df, asg_df) if len(cfg_df) else {"passed": False, "checks": {}, "issues": ["无方案"],
                                                            "gaps": []}
    write_report(rep, out)

    xm_df = pd.DataFrame(xm)
    xh_df = pd.DataFrame(xh)
    summary = {
        "created": datetime.now().isoformat(timespec="seconds"), "source": str(q3_path),
        "mock": bool(sol.meta.get("mock", False)),
        "params": {"beta": beta, "weights": wkind, "workload": workload, "orphan_policy": orphan_policy,
                   "random_starts": n_random},
        "instance": {"transport_sorties": len(inst.transport), "relay_sorties": len(inst.relays),
                     "orphans": inst.orphans, "supernodes": [list(g) for g in tb.nodes],
                     "joint_need": {r: int(tb.joint[ri]) for ri, r in enumerate(RES)},
                     "stock": {r: int(tb.stock[ri]) for ri, r in enumerate(RES)},
                     "surplus": {r: int(tb.stock[ri] - tb.joint[ri]) for ri, r in enumerate(RES)}},
        "K": per_k,
        "xval": {"milp_all_match": bool(xm_df.match.all()) if len(xm_df) else None,
                 "heuristic_optimal_rate": {int(k): float(g.optimal.mean()) for k, g in xh_df.groupby("K")}
                 if len(xh_df) else {},
                 "optimal_rate_by_method": {int(k): {m: float(g[g.start.str.endswith(m)].optimal.mean())
                                                     for m in ("+局部搜索", "+迭代局部搜索")}
                                            for k, g in xh_df.groupby("K")} if len(xh_df) else {},
                 "spectral_ls_optimal": {int(k): bool(g[g.start == "谱聚类+局部搜索"].optimal.any())
                                         for k, g in xh_df.groupby("K")} if len(xh_df) else {},
                 "spectral_ils_optimal": {int(k): bool(g[g.start == "谱聚类+迭代局部搜索"].optimal.any())
                                          for k, g in xh_df.groupby("K")} if len(xh_df) else {}},
        "check_passed": rep["passed"], "warnings": inst.warnings,
        "timing_s": {k: round(v, 4) for k, v in timing.items()},
    }
    summary["timing_s"]["total_s"] = round(time.perf_counter() - t_all, 3)
    (out / "q4_summary.json").write_text(json.dumps(_js(summary), ensure_ascii=False, indent=1), encoding="utf-8")
    _write_summary_md(summary, cfg_df, out)
    return summary


def _write_summary_md(s: dict, cfg: pd.DataFrame, out: Path) -> None:
    L = ["# 问题四 运行摘要", ""]
    if s["mock"]:
        L += ["> **注意：输入是替身时刻表，结果只用于方法开发与测试，不是正式结论。**", ""]
    ins = s["instance"]
    L += [f"- 输入：`{s['source']}`（运输 {ins['transport_sorties']} 架次、中继 {ins['relay_sorties']} 架次）",
          f"- 超节点 {len(ins['supernodes'])} 个：" + "；".join("+".join(g) for g in ins["supernodes"]),
          "- 联合需求 / 库存 / 富余：" + "，".join(f"{r} {ins['joint_need'][r]}/{ins['stock'][r]}/{ins['surplus'][r]}"
                                              for r in RES),
          f"- 参数：β = {s['params']['beta']}，权重 {s['params']['weights']}，工作量口径 {s['params']['workload']}", ""]
    for K, v in s["K"].items():
        L.append(f"## K = {K}")
        if not v.get("feasible"):
            L += ["", f"不可行：{v.get('reason')}", ""]
            continue
        L += ["", f"- 划分数 {v['n_partitions']}；最大/最小组工作量份额 {v['max_share']:.3f} / {v['min_share']:.3f}",
              "- 各组：" + " | ".join(",".join(g) for g in v["groups"]),
              "- 分组合计需求：" + "，".join(f"{r} {v['need'][r]}" for r in RES),
              "- 缺口：" + ("，".join(f"{r} {x}" for r, x in v["gap"].items() if x) or "无"), ""]
        if v["causes"]:
            L += ["缺口原因：", ""] + [f"- {c}" for c in v["causes"]] + [""]
        L += ["恒等式自检：" + "，".join(f"{k} {'✓' if ok else '✗'}" for k, ok in v["identities"].items()), ""]
    L += ["## 分区配置（模板 Q4_分区配置）", "", cfg.to_markdown(index=False), "",
          "## 交叉验证与校验", "",
          f"- 一体化 MILP 与枚举一致：{s['xval']['milp_all_match']}",
          f"- 启发式（全部起点）达到精确最优的比例：{s['xval']['heuristic_optimal_rate']}",
          f"- 分方法达到精确最优的比例（LS / ILS）：{s['xval']['optimal_rate_by_method']}",
          f"- 谱聚类起点 + LS / + ILS 达到精确最优：{s['xval']['spectral_ls_optimal']} / "
          f"{s['xval']['spectral_ils_optimal']}",
          f"- 独立校验：{'全部通过' if s['check_passed'] else '存在不合格项（见 q4_check.md）'}",
          f"- 耗时（s）：{s['timing_s']}", ""]
    if s["warnings"]:
        L += ["## 告警", ""] + [f"- {w}" for w in s["warnings"]]
    (out / "q4_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
