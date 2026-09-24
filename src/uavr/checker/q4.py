"""问题四独立校验器：只读问题三 Solution 与问题四输出表，自行重算占用区间与峰值，不调用 solvers.q4。

检查项：
  P1 分区：每个 K 的各组非空、服务区恰好各属一组、组数等于 K；
  P2 同一运输架次访问的服务区同组；
  P3 任务覆盖：各组的运输类任务恰为本组服务区的全部运输架次；中继类任务恰为本组运输架次引用的中继架次；
  P4 单位不重叠：组内同一单位的占用区间不重叠（运输机 [开始, 返回)；电池 [开始, 返回 + 充满)；
     中继机 [开始, 返回 + 周转)；组件 [开始, 返回 + 充满)），充满时间按口径 §4.1 独立重算；
  P5 类型匹配：运输机、电池编号与机型一致；中继机、组件编号属于中继类；
  P6 组间不共用单位编号；
  P7 配置表数量 = 组内用到的不同单位数 = 独立扫描线求得的占用峰值；
  另报告与库存的缺口（不作为不合格项）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..config import get_paths
from ..domain.solution import Solution

_TOL = 1e-3
_COLS = {"UA": "A型运输无人机数", "UB": "B型运输无人机数", "UC": "C型运输无人机数", "BA": "A型电池组数",
         "BB": "B型电池组数", "BC": "C型电池组数", "R": "中继无人机数", "M": "中继能源组件数"}
_NAMES = {"P1": "分区合法（非空、恰好覆盖、组数）", "P2": "同架次服务区同组", "P3": "各组任务集合正确（含中继复制）",
          "P4": "组内同一单位占用不重叠（电池/组件充满后复用）", "P5": "单位编号与类型匹配",
          "P6": "组间不共用单位编号", "P7": "配置数量 = 指派单位数 = 独立扫描峰值"}


def _charge(soc: float, t_full: float) -> float:
    s = min(max(soc, 0.0), 1.0)
    return t_full * (0.65 * (0.90 - s) / 0.90 + 0.35) if s < 0.90 else t_full * 0.35 * (1.0 - s) / 0.10


def _inventory():
    pr = get_paths().processed
    rd = lambda n: pd.read_csv(pr / n, encoding="utf-8-sig")  # noqa: E731
    dr, bt, rl, md = rd("drones.csv"), rd("batteries.csv"), rd("relays.csv"), rd("energy_modules.csv")
    rt = rd("relay_types.csv").iloc[0]
    ty = rd("drone_types.csv").set_index("type_id")
    owner: dict[str, str] = {}
    for r in dr.itertuples():
        owner[r.drone_id] = f"U{r.type_id}"
    for r in bt.itertuples():
        owner[r.battery_id] = f"B{r.type_id}"
    for r in rl.itertuples():
        owner[r.relay_id] = "R"
    for r in md.itertuples():
        owner[r.module_id] = "M"
    stock = {k: sum(1 for v in owner.values() if v == k) for k in _COLS}
    t_full = {g: float(ty.loc[g, "t_full_s"]) for g in ("A", "B", "C")}
    return owner, stock, t_full, float(rt.turnaround_s), float(rt.t_full_s)


def _peak(ivs: list[tuple[float, float]]) -> int:
    """区间 [s, e) 的最大重叠数（扫描线；同一时刻先处理结束再处理开始，首尾相接不算重叠）。"""
    ev = sorted([(s, 1) for s, _ in ivs] + [(e - _TOL, -1) for _, e in ivs], key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def check_q4(sol: Solution, config: pd.DataFrame, assignment: pd.DataFrame) -> dict:
    owner, stock, t_full, turnaround, t_full_r = _inventory()
    areas_all = sorted({st.area_id for s in sol.sorties for st in s.stops})
    refs: dict[str, set[str]] = {}
    for c in sol.comm:
        if c.mode == "中继" and c.relay_sortie_id:
            refs.setdefault(c.sortie_id, set()).add(c.relay_sortie_id)
    tr = {s.sortie_id: s for s in sol.sorties}
    rl = {r.relay_sortie_id: r for r in sol.relays}

    def interval(task_id: str, res: str) -> tuple[float, float]:
        if task_id in tr:
            s = tr[task_id]
            end = s.return_s if res.startswith("U") else s.return_s + _charge(s.soc_end, t_full[s.type_id])
            return s.start_s, end
        r = rl[task_id]
        end = r.return_s + (turnaround if res == "R" else _charge(r.soc_end, t_full_r))
        return r.start_s, end

    issues: list[str] = []
    gaps: list[dict] = []
    checks = {f"P{i}": True for i in range(1, 8)}
    for K, cfg in config.groupby("K（2或3）"):
        K = int(K)
        groups = {int(r["任务组编号"]): set(str(r["服务区列表"]).split(",")) for _, r in cfg.iterrows()}
        if len(groups) != K or any(not g for g in groups.values()):
            checks["P1"] = False
            issues.append(f"K={K}：组数或非空检查失败")
        seen = [a for g in groups.values() for a in g]
        if len(seen) != len(set(seen)) or not set(areas_all) <= set(seen):
            checks["P1"] = False
            issues.append(f"K={K}：服务区未恰好各属一组")
        grp_of = {a: g for g, s in groups.items() for a in s}
        for s in sol.sorties:
            gs = {grp_of.get(st.area_id) for st in s.stops}
            if len(gs) != 1:
                checks["P2"] = False
                issues.append(f"K={K}：{s.sortie_id} 访问的服务区跨组 {sorted(map(str, gs))}")
        asg = assignment[assignment.K == K]
        unit_groups: dict[str, set[int]] = {}
        for g, areas in groups.items():
            my_tr = {s.sortie_id for s in sol.sorties if {st.area_id for st in s.stops} <= areas}
            my_rl = {x for t in my_tr for x in refs.get(t, ())}
            a_g = asg[asg.group == g]
            row = cfg[cfg["任务组编号"] == g].iloc[0]
            for res, col in _COLS.items():
                a_r = a_g[a_g.res == res]
                expect = my_rl if res in ("R", "M") else {t for t in my_tr if tr[t].type_id == res[1]}
                if set(a_r.task_id) != expect or len(a_r) != len(expect):
                    checks["P3"] = False
                    issues.append(f"K={K} 组{g} {res}：任务集合不符（缺 {sorted(expect - set(a_r.task_id))[:3]}，"
                                  f"多 {sorted(set(a_r.task_id) - expect)[:3]}）")
                for uid, sub in a_r.groupby("unit_id"):
                    ivs = sorted(interval(t, res) for t in sub.task_id)
                    for (_, e1), (s2, _) in zip(ivs[:-1], ivs[1:], strict=True):
                        if s2 < e1 - _TOL:
                            checks["P4"] = False
                            issues.append(f"K={K} 组{g} {res} {uid}：{s2:.1f} s 开始时上一任务至 {e1:.1f} s 才释放")
                    if "缺" not in str(uid) and owner.get(uid) != res:
                        checks["P5"] = False
                        issues.append(f"K={K} 组{g}：{uid} 不属于 {res}")
                    unit_groups.setdefault(str(uid), set()).add(g)
                n_units = a_r.unit_id.nunique()
                peak = _peak([interval(t, res) for t in expect])
                if not (int(row[col]) == n_units == peak):
                    checks["P7"] = False
                    issues.append(f"K={K} 组{g} {res}：配置 {int(row[col])}，指派 {n_units}，峰值 {peak}")
        for uid, gs in unit_groups.items():
            if len(gs) > 1:
                checks["P6"] = False
                issues.append(f"K={K}：{uid} 被多个组使用 {sorted(gs)}")
        for res, col in _COLS.items():
            tot = int(cfg[col].sum())
            if tot > stock[res]:
                gaps.append({"K": K, "res": res, "need": tot, "stock": stock[res], "gap": tot - stock[res]})
    return {"passed": all(checks.values()), "checks": checks, "check_names": _NAMES, "issues": issues[:200],
            "gaps": gaps}


def write_report(rep: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "q4_check.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 问题四 校验报告", "", f"结论：{'全部通过' if rep['passed'] else '存在不合格项'}", "",
             "| 检查项 | 结果 |", "|---|---|"]
    lines += [f"| {k} {_NAMES[k]} | {'通过' if v else '不通过'} |" for k, v in rep["checks"].items()]
    lines += ["", "与库存比较的缺口（不是不合格项，是问题四要报告的结论）：", ""]
    if rep["gaps"]:
        lines += ["| K | 资源 | 分组合计 | 库存 | 缺口 |", "|---|---|---|---|---|"]
        lines += [f"| {g['K']} | {g['res']} | {g['need']} | {g['stock']} | {g['gap']} |" for g in rep["gaps"]]
    else:
        lines.append("无缺口。")
    if rep["issues"]:
        lines += ["", "问题明细：", ""] + [f"- {x}" for x in rep["issues"]]
    (out_dir / "q4_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
