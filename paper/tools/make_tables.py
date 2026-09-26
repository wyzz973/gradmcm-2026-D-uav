"""从 results/ 生成论文表格（paper/tables/*.tex），避免手抄数字。

运行：在 uav_rescue/ 下 `uv run python paper/tools/make_tables.py`，或在 paper/ 下 `make tables`。
每张表只写 tabular 主体（\\toprule…\\bottomrule），标题、标签与注释写在正文里。
"""
from __future__ import annotations

import csv
import re
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "paper" / "tables"
KIND_ORDER = ["MED", "WAT", "FOD", "HYG"]


def rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def num(x: float, nd: int = 1) -> str:
    """数字：五位及以上整数部分每三位加细空格；负号用 $-$。"""
    s = f"{abs(x):.{nd}f}"
    ip, _, fp = s.partition(".")
    if len(ip) >= 5:
        ip = "{,}".join([ip[max(0, i - 3):i] for i in range(len(ip), 0, -3)][::-1]).replace("{,}", "\\,")
    s = ip + ("." + fp if fp else "")
    return ("$-$" if x < 0 and float(s.replace("\\,", "")) != 0 else "") + s


def pct(x: float, nd: int = 1) -> str:
    return num(100 * x, nd) + "\\%"


def compress_boxes(ids: list[str]) -> str:
    """S001-MED-01,S001-MED-02,S001-WAT-01… → MED-01–02、WAT-01–03。"""
    by = OrderedDict()
    for b in ids:
        _, k, n = b.split("-")
        by.setdefault(k, []).append(int(n))
    parts = []
    for k in KIND_ORDER:
        if k not in by:
            continue
        ns = sorted(by[k])
        runs, start, prev = [], ns[0], ns[0]
        for n in ns[1:] + [None]:
            if n is not None and n == prev + 1:
                prev = n
                continue
            runs.append(f"{start:02d}" if start == prev else f"{start:02d}–{prev:02d}")
            if n is not None:
                start = prev = n
        parts.append(f"{k}-" + "、".join(runs))
    return "，".join(parts)


def write(name: str, body: str, env: str) -> None:
    """env 为环境开头，如 r"\\begin{tabular}{cc}"；结尾按环境名自动补齐。"""
    OUT.mkdir(parents=True, exist_ok=True)
    kind = "tabularx" if env.startswith(r"\begin{tabularx}") else "tabular"
    (OUT / f"{name}.tex").write_text(env + "\n" + body + f"\\end{{{kind}}}\n", encoding="utf-8")
    print("wrote", name)


# ---------------------------------------------------------------------------
# 问题一
# ---------------------------------------------------------------------------
def q1_qstar() -> None:
    r = rows(RES / "q1" / "q1_qstar.csv")
    by = {(x["area_id"], x["type_id"]): x for x in r}
    areas = sorted({x["area_id"] for x in r})
    lines = [r"\toprule",
             r"\multirow{2}{*}{服务区} & \multirow{2}{*}{\makecell{去程距离\\/km}} & \multirow{2}{*}{\makecell{巡航海拔\\/m}}"
             r" & \multicolumn{3}{c}{最大安全载荷 $q^*$ / kg} & \multirow{2}{*}{\makecell{C 型满载\\返航 SOC}}"
             r" & \multicolumn{3}{c}{可实现最大装载 / kg} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){8-10}",
             r" & & & A & B & C & & A & B & C \\", r"\midrule"]
    for a in areas:
        A, B, C = (by[(a, g)] for g in "ABC")
        q = []
        for x in (A, B, C):
            v = float(x["q_star_kg"])
            s = num(v, 2) if abs(v - round(v)) > 1e-6 else f"{v:.0f}"
            q.append(s if x["q_star_is_Q"] == "True" else r"\textbf{" + s + "}")
        rz = [f"{float(x['realizable_max_kg']):.0f}" for x in (A, B, C)]
        lines.append(f"{a} & {float(A['d_out_m'])/1000:.3f} & {float(A['cruise_alt_m']):.1f} & "
                     f"{q[0]} & {q[1]} & {q[2]} & {pct(float(C['soc_full_pct'])/100)} & "
                     f"{rz[0]} & {rz[1]} & {rz[2]} \\\\")
    lines.append(r"\bottomrule")
    write("q1_qstar", "\n".join(lines) + "\n", r"\begin{tabular}{cccccccccc}")


def q1_plan() -> None:
    r = rows(RES / "q1" / "q1_plan_mixed_lex.csv")
    lines = [r"\toprule",
             r"架次 & 服务区 & 机型 & 货箱 & \makecell{质量\\/kg} & \makecell{体积\\/m$^3$} & \makecell{往返时间\\/s}"
             r" & \makecell{能耗\\/kWh} & \makecell{返航\\SOC} \\", r"\midrule"]
    tot_w = tot_t = tot_e = 0.0
    for x in r:
        boxes = compress_boxes(x["box_ids"].split(","))
        w, v, t, e = (float(x[k]) for k in ("weight_kg", "volume_m3", "duration_s", "energy_kwh"))
        tot_w += w
        tot_t += t
        tot_e += e
        lines.append(f"{x['sortie_id']} & {x['areas']} & {x['type_id']} & {boxes} & {w:.0f} & {v:.3f} & "
                     f"{num(t, 1)} & {e:.4f} & {pct(float(x['soc_end']))} \\\\")
    nB = sum(x["type_id"] == "B" for x in r)
    nC = sum(x["type_id"] == "C" for x in r)
    lines += [r"\midrule",
              f"合计 & & B{nB} + C{nC} & 80 箱 & {tot_w:.0f} & & {num(tot_t, 1)} & {tot_e:.4f} & \\\\",
              r"\bottomrule"]
    write("q1_plan", "\n".join(lines) + "\n", r"\begin{tabularx}{\textwidth}{lccLccccc}")


def q1_rho_critical() -> None:
    r = rows(RES / "q1" / "q1_rho_critical.csv")
    by = {(x["area_id"], x["type_id"]): x for x in r}
    far = ["S008", "S004", "S012", "S003", "S002"]
    lines = [r"\toprule",
             r"服务区 & C 型满载 80 kg & B 型满载 30 kg & A 型满载 25 kg & 任一机型送 1 箱饮用水（14 kg） \\",
             r"\midrule"]
    for a in far:
        c, b, aa = (float(by[(a, g)]["rho_full"]) for g in "CBA")
        w = max(float(by[(a, g)]["rho_14kg"]) for g in "ABC")
        lines.append(f"{a} & {pct(c)} & {pct(b)} & {pct(aa)} & {pct(w)} \\\\")
    lines.append(r"\bottomrule")
    write("q1_rho_critical", "\n".join(lines) + "\n", r"\begin{tabularx}{\textwidth}{cCCCC}")


# ---------------------------------------------------------------------------
# 问题二
# ---------------------------------------------------------------------------
def q2_sorties() -> None:
    r = rows(RES / "q2" / "q2_sorties.csv")
    r.sort(key=lambda x: (float(x["start_s"]), x["sortie_id"]))
    lines = [r"\toprule",
             r"架次 & 机型 & 无人机 & 电池 & 访问顺序 & \makecell{箱数} & \makecell{开始\\时刻/s} & \makecell{返回\\时刻/s}"
             r" & \makecell{能耗\\/kWh} & \makecell{返航\\SOC} \\", r"\midrule"]
    for x in r:
        route = x["route"].replace("→", "$\\to$")
        lines.append(f"{x['sortie_id'].split('-', 1)[-1]} & {x['type_id']} & {x['drone_id']} & {x['battery_id']} & {route} & "
                     f"{x['n_boxes']} & {num(float(x['start_s']))} & {num(float(x['return_s']))} & "
                     f"{float(x['energy_kwh']):.4f} & {pct(float(x['soc_end']))} \\\\")
    e = sum(float(x["energy_kwh"]) for x in r)
    mk = max(float(x["return_s"]) for x in r)
    lines += [r"\midrule", f"合计 & & & & 25 个架次 & 80 & & {num(mk)} & {e:.4f} & \\\\", r"\bottomrule"]
    write("q2_sorties", "\n".join(lines) + "\n", r"\begin{tabularx}{\textwidth}{cccc>{\raggedright\arraybackslash}Xccccc}")


def q2_methods() -> None:
    r = rows(RES / "q2" / "q2_matheuristic_history.csv")
    lb = 5362.1
    lines = [r"\toprule", r"方法 & \makecell{候选池\\模板数} & \makecell{完成时间\\/s} & \makecell{与下界\\间隙} & \makecell{总能耗\\/kWh} & \makecell{架次\\（A/B/C）} \\",
             r"\midrule"]
    for x in r:
        name = x["method"].replace("价格与分支", "分支定价") if x["round"] == "0" else f"CP-SAT 第 {x['round']} 轮"
        if x["round"] == "3":
            name = r"\textbf{CP-SAT 第 3 轮（本文方案）}"
        pool = num(float(x["pool"]), 0) if x["pool"] else "—"
        mk = float(x["makespan_s"])
        gap = (mk - lb) / mk
        lines.append(f"{name} & {pool} & {num(mk)} & {pct(gap, 2)} & {float(x['energy_kwh']):.2f} & "
                     f"{x['sorties']}（{x['n_A']}/{x['n_B']}/{x['n_C']}） \\\\")
    lines.append(r"\bottomrule")
    write("q2_methods", "\n".join(lines) + "\n", r"\begin{tabular}{lccccc}")


def q2_tradeoff() -> None:
    r = rows(RES / "q2" / "q2_tradeoffs.csv")
    main = {"makespan_s": 5929.7, "energy_kwh": 66.7965, "sorties": 25, "wmean_delivery_s": 2950.3,
            "n_A": 13, "n_B": 6, "n_C": 6}
    pts = [("本文方案", main)]
    names = {"min_wdelivery": "加权平均送达时刻最小", "min_sorties": "架次最少（限时求解）", "min_energy": "能耗最少"}
    eps = [x for x in r if x["status"] == "FEASIBLE" and x["case"] == "makespan_cap→min_energy"]
    # 只保留 ε-约束点中的非支配点（完成时间、能耗都不劣于其他点）
    def dom(y, x):
        ty, ey, tx, ex = (float(y["makespan_s"]), float(y["energy_kwh"]), float(x["makespan_s"]), float(x["energy_kwh"]))
        return ty <= tx and ey <= ex + 1e-9 and (ty < tx or ey < ex - 1e-9)
    nd = [x for x in eps if not any(dom(y, x) for y in eps)]
    for x in nd:
        pts.append((f"完成时间 $\\le$ {float(x['cap_makespan_s']):.0f} s 时能耗最少", x))
    for x in r:
        if x["status"] != "FEASIBLE" or x["case"] == "makespan_cap→min_energy":
            continue
        if False:
            pass
        elif x["case"] in names:
            pts.append((names[x["case"]], x))
    lines = [r"\toprule", r"方案 & \makecell{完成时间\\/s} & \makecell{总能耗\\/kWh} & 架次 & \makecell{机型构成\\A/B/C} & \makecell{加权平均\\送达时刻/s} \\", r"\midrule"]
    for name, x in pts:
        lines.append(f"{name} & {num(float(x['makespan_s']))} & {float(x['energy_kwh']):.2f} & {int(float(x['sorties']))} & "
                     f"{int(float(x['n_A']))}/{int(float(x['n_B']))}/{int(float(x['n_C']))} & {num(float(x['wmean_delivery_s']))} \\\\")
    lines.append(r"\bottomrule")
    write("q2_tradeoff", "\n".join(lines) + "\n", r"\begin{tabular}{lccccc}")


def deliveries_table(q: str, name: str) -> None:
    """逐箱交付（附录）：80 行排成两栏。"""
    fn = RES / q / f"{q}_deliveries.csv"
    r = rows(fn)
    r.sort(key=lambda x: x["box_id"])
    half = (len(r) + 1) // 2
    left, right = r[:half], r[half:]
    lines = [r"\toprule", r"货箱 & 架次 & 交付时刻/s & 货箱 & 架次 & 交付时刻/s \\", r"\midrule"]
    for k in range(half):
        a = left[k]
        cells = f"{a['box_id']} & {a['sortie_id'].split('-', 1)[-1]} & {num(float(a['done_s']))}"
        if k < len(right):
            b = right[k]
            cells += f" & {b['box_id']} & {b['sortie_id'].split('-', 1)[-1]} & {num(float(b['done_s']))}"
        else:
            cells += " & & &"
        lines.append(cells + r" \\")
    lines.append(r"\bottomrule")
    write(name, "\n".join(lines) + "\n", r"\begin{tabular}{lcr|lcr}")


# ---------------------------------------------------------------------------
# 问题三
# ---------------------------------------------------------------------------
def q3_links() -> None:
    r = rows(ROOT / "data" / "processed" / "link_budgets.csv")
    name = {"UAV-G01": "运输无人机—G01（直连）", "UAV-RELAY_ACCESS": "运输无人机—中继（接入）",
            "RELAY_BACKHAUL-G01": "中继—G01（回传）"}
    lines = [r"\toprule", r"链路 & \makecell{两个方向的\\允许损耗/dB} & \makecell{双向门限\\$L^{\max}$/dB}"
             r" & \makecell{视距最远\\$D^{\mathrm{los}}$/km} & \makecell{遮挡最远\\$D^{\mathrm{obs}}$/km} \\", r"\midrule"]
    for x in r:
        lines.append(f"{name[x['link']]} & {float(x['L_ab_db']):.0f} / {float(x['L_ba_db']):.0f} & "
                     f"{float(x['L_max_db']):.0f} & {float(x['d_max_los_km']):.2f} & {float(x['d_max_obstructed_km']):.2f} \\\\")
    lines.append(r"\bottomrule")
    write("q3_links", "\n".join(lines) + "\n", r"\begin{tabular}{lcccc}")


def q3_relays() -> None:
    r = rows(RES / "q3" / "q3_relays.csv")
    lines = [r"\toprule",
             r"中继架次 & 中继机 & 能源组件 & 站 & \makecell{出发\\时刻/s} & \makecell{建链完成\\时刻/s} & \makecell{服务结束\\时刻/s}"
             r" & \makecell{返回\\时刻/s} & \makecell{能耗\\/kWh} & \makecell{返航\\SOC} \\", r"\midrule"]
    for x in r:
        lines.append(f"{x['relay_sortie_id'].replace('Q3-', '')} & {x['relay_id']} & {x['module_id']} & {x['station_id']} & "
                     f"{num(float(x['start_s']))} & {num(float(x['link_ready_s']))} & {num(float(x['service_end_s']))} & "
                     f"{num(float(x['return_s']))} & {float(x['energy_kwh']):.4f} & {pct(float(x['soc_end']))} \\\\")
    lines.append(r"\bottomrule")
    write("q3_relays", "\n".join(lines) + "\n", r"\begin{tabular}{cccccccccc}")


def q3_methods() -> None:
    r = rows(RES / "q3" / "q3_methods.csv")
    nm = {"M1 序贯法": "序贯法", "M2 一体化 CP-SAT": r"\textbf{一体化模型（本文方案）}", "M3 交替法": "交替法（由序贯法出发）"}
    lines = [r"\toprule",
             r"方法 & \makecell{联合完成\\时间/s} & \makecell{运输完成\\时间/s} & \makecell{总能耗\\/kWh} & \makecell{中继能耗\\/kWh}"
             r" & \makecell{架次\\运输+中继} & 中继值守时段（站[建链完成, 服务结束]/s） \\", r"\midrule"]
    for x in r:
        if x["method"] not in nm:
            continue
        plan = x["relay_plan"].replace(" | ", "，").replace("-", "，")
        plan = re.sub(r"([WEN])\[", r"\1[", plan)
        lines.append(f"{nm[x['method']]} & {num(float(x['makespan_s']))} & {num(float(x['transport_makespan_s']))} & "
                     f"{float(x['energy_kwh']):.2f} & {float(x['relay_energy_kwh']):.2f} & "
                     f"{x['transport_sorties']}+{x['relay_sorties']} & {plan} \\\\")
    lines.append(r"\bottomrule")
    write("q3_methods", "\n".join(lines) + "\n", r"\begin{tabularx}{\textwidth}{lcccccL}")


def q3_tradeoff() -> None:
    r = rows(RES / "q3" / "q3_tradeoffs.csv")
    lines = [r"\toprule",
             r"设置 & \makecell{联合完成\\时间/s} & \makecell{总能耗\\/kWh} & \makecell{运输/中继\\能耗/kWh} & \makecell{架次\\运输+中继}"
             r" & \makecell{机型构成\\A/B/C} \\", r"\midrule"]
    for x in r:
        if x["case"] == "relay_cap":
            label = f"中继架次 $\\le$ {float(x['cap_relay_sorties']):.0f}"
        elif x["case"] == "makespan_cap→min_energy":
            label = f"联合完成时间 $\\le$ {float(x['cap_makespan_s']):.0f} s"
        else:
            label = "放开准时约束"
        if x["status"] != "FEASIBLE":
            lines.append(f"{label} & \\multicolumn{{5}}{{c}}{{无准时可行解}} \\\\")
            continue
        lines.append(f"{label} & {num(float(x['makespan_s']))} & {float(x['energy_kwh']):.2f} & "
                     f"{float(x['transport_energy_kwh']):.2f} / {float(x['relay_energy_kwh']):.2f} & "
                     f"{int(float(x['transport_sorties']))}+{int(float(x['relay_sorties']))} & "
                     f"{int(float(x['n_A']))}/{int(float(x['n_B']))}/{int(float(x['n_C']))} \\\\")
    lines.append(r"\bottomrule")
    write("q3_tradeoff", "\n".join(lines) + "\n", r"\begin{tabular}{lccccc}")


def q3_stations() -> None:
    import math
    prof = {x["station_id"]: x for x in rows(RES / "q3" / "comm" / "relay_profiles.csv")}
    lines = [r"\toprule",
             r"站 & \makecell{悬停点\\经度/°E, 纬度/°N} & \makecell{悬停\\海拔/m} & \makecell{距 O01\\/km}"
             r" & \makecell{出发至\\建链完成/s} & \makecell{服务结束\\至落地/s} & \makecell{固定能耗\\/kWh}"
             r" & \makecell{最长服务\\/min} & \makecell{回传\\（余量/dB）} \\", r"\midrule"]
    for sid in ("W", "E", "N"):
        x = prof[sid]
        d_km = float(x["backhaul_d_m"]) / 1000
        vis = x["backhaul_visible"] == "True"
        loss = 32.45 + 20 * math.log10(2400) + 20 * math.log10(d_km) + (0 if vis else 10)
        lines.append(f"{sid} & {float(x['lon']):.5f}, {float(x['lat']):.5f} & {float(x['hover_alt_m']):.1f} & "
                     f"{float(x['d_m']) / 1000:.2f} & {float(x['t_ready_s']):.0f} & {float(x['t_back_s']):.0f} & "
                     f"{float(x['e_fix_kwh']):.3f} & {float(x['max_service_s']) / 60:.1f} & "
                     f"{'视距' if vis else '非视距'}（{126 - loss:.2f}） \\\\")
    lines.append(r"\bottomrule")
    write("q3_stations", "\n".join(lines) + "\n", r"\begin{tabular}{ccccccccc}")


def q3_cover() -> None:
    import json
    sel = json.loads((RES / "q3" / "comm" / "station_selection.json").read_text(encoding="utf-8"))
    cover = sel["full_cover_areas"]
    lines = [r"\toprule", r"站 & 整区覆盖的服务区 & 只能由该站整区覆盖的服务区 \\", r"\midrule"]
    for sid in ("W", "E", "N"):
        own = [a for a in cover[sid] if all(a not in cover[o] for o in cover if o != sid)]
        lines.append(f"{sid} & {'、'.join(cover[sid])} & {'、'.join(own)} \\\\")
    lines.append(r"\bottomrule")
    write("q3_cover", "\n".join(lines) + "\n", r"\begin{tabular}{cll}")


def q3_sorties() -> None:
    r = rows(RES / "q3" / "q3_transport.csv")
    comm = rows(RES / "q3" / "q3_comm.csv")
    st = {x["relay_sortie_id"]: x["station_id"] for x in rows(RES / "q3" / "q3_relays.csv")}
    used: dict[str, list[str]] = {}
    for c in comm:
        if c["relay_sortie_id"]:
            s_ = st[c["relay_sortie_id"]]
            used.setdefault(c["sortie_id"], [])
            if s_ not in used[c["sortie_id"]]:
                used[c["sortie_id"]].append(s_)
    r.sort(key=lambda x: (float(x["start_s"]), x["sortie_id"]))
    lines = [r"\toprule",
             r"架次 & 机型 & 无人机 & 电池 & 访问顺序 & \makecell{箱数} & \makecell{开始\\时刻/s} & \makecell{返回\\时刻/s}"
             r" & \makecell{能耗\\/kWh} & \makecell{返航\\SOC} & 中继 \\", r"\midrule"]
    for x in r:
        route = x["route"].replace("→", "$\\to$")
        relay = "$\\to$".join(used.get(x["sortie_id"], [])) or "—"
        lines.append(f"{x['sortie_id'].replace('Q3-', '')} & {x['type_id']} & {x['drone_id']} & {x['battery_id']} & {route} & "
                     f"{x['n_boxes']} & {num(float(x['start_s']))} & {num(float(x['return_s']))} & "
                     f"{float(x['energy_kwh']):.4f} & {pct(float(x['soc_end']))} & {relay} \\\\")
    e = sum(float(x["energy_kwh"]) for x in r)
    mk = max(float(x["return_s"]) for x in r)
    lines += [r"\midrule", f"合计 & & & & {len(r)} 个架次 & 80 & & {num(mk)} & {e:.4f} & & \\\\", r"\bottomrule"]
    write("q3_sorties", "\n".join(lines) + "\n", r"\begin{tabularx}{\textwidth}{cccc>{\raggedright\arraybackslash}Xcccccc}")


# ---------------------------------------------------------------------------
# 问题四
# ---------------------------------------------------------------------------
RES_KEYS = ["UA", "UB", "UC", "BA", "BB", "BC", "R", "M"]
STOCK = {"UA": 4, "UB": 2, "UC": 2, "BA": 6, "BB": 4, "BC": 4, "R": 2, "M": 6}
JOINT = {"UA": 4, "UB": 2, "UC": 2, "BA": 6, "BB": 4, "BC": 4, "R": 2, "M": 2}


def q4_config() -> None:
    det = rows(RES / "q4" / "q4_groups_detail.csv")
    head = (r"$K$ & 组 & 服务区 & \makecell{工作量\\份额} & A & B & C & A & B & C & \makecell{中继\\无人机} & \makecell{能源\\组件} \\")
    lines = [r"\toprule",
             r"\multirow{2}{*}{$K$} & \multirow{2}{*}{组} & \multirow{2}{*}{服务区} & \multirow{2}{*}{\makecell{工作量\\份额}}"
             r" & \multicolumn{3}{c}{\makecell{运输\\无人机/架}} & \multicolumn{3}{c}{\makecell{电池\\/组}} & \multirow{2}{*}{\makecell{中继\\无人机/架}}"
             r" & \multirow{2}{*}{\makecell{能源\\组件/个}} \\",
             r"\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
             r" & & & & A & B & C & A & B & C & & \\", r"\midrule"]
    del head
    for K in ("2", "3"):
        g = [x for x in det if x["K"] == K]
        for x in g:
            areas = "、".join(x["areas"].split(","))
            lines.append(f"{K} & {x['group']} & {areas} & {float(x['share']):.3f} & " +
                         " & ".join(x[f"need_{r}"] for r in RES_KEYS) + r" \\")
        tot = {r: sum(int(x[f"need_{r}"]) for x in g) for r in RES_KEYS}
        gap = {r: max(0, tot[r] - STOCK[r]) for r in RES_KEYS}
        lines.append(r"\cmidrule(lr){2-12}")
        lines.append(f" & \\multicolumn{{3}}{{l}}{{合计（{sum(tot.values())}）}} & " +
                     " & ".join(str(tot[r]) for r in RES_KEYS) + r" \\")
        lines.append(f" & \\multicolumn{{3}}{{l}}{{缺口（{sum(gap.values())}）}} & " +
                     " & ".join((f"\\textbf{{{gap[r]}}}" if gap[r] else "0") for r in RES_KEYS) + r" \\")
        lines.append(r"\midrule")
    lines.append(r" & \multicolumn{3}{l}{不分组时的需求（26）} & " + " & ".join(str(JOINT[r]) for r in RES_KEYS) + r" \\")
    lines.append(r" & \multicolumn{3}{l}{库存（30）} & " + " & ".join(str(STOCK[r]) for r in RES_KEYS) + r" \\")
    lines.append(r"\bottomrule")
    write("q4_config", "\n".join(lines) + "\n",
          r"\begin{tabularx}{\textwidth}{cc>{\raggedright\arraybackslash}Xccccccccc}")


def q4_gap() -> None:
    r = rows(RES / "q4" / "q4_gap_decomposition.csv")
    name = {"UA": "A 型无人机", "UB": "B 型无人机", "UC": "C 型无人机", "BA": "A 型电池", "BB": "B 型电池",
            "BC": "C 型电池", "R": "中继无人机", "M": "能源组件"}
    lines = [r"\toprule",
             r"$K$ & 资源 & 各组需求 & \makecell{分组合计\\/联合/库存} & 冗余 & 峰值错位 & 共享复制 & 库存富余 & 缺口 \\",
             r"\midrule"]
    last = None
    for x in r:
        if x["redundancy"] == "0":
            continue
        if last is not None and x["K"] != last:
            lines.append(r"\midrule")
        last = x["K"]
        need = x["group_need"].replace(",", ", ")
        gap = r"\textbf{" + x["gap"] + "}" if x["gap"] != "0" else "0"
        lines.append(f"{x['K']} & {name[x['res']]} & {need} & {x['need_sum']} / {x['joint_need']} / {x['stock']} & "
                     f"{x['redundancy']} & {x['peak_misalignment']} & {x['sharing_duplication']} & {x['surplus']} & "
                     f"{gap} \\\\")
    lines.append(r"\bottomrule")
    write("q4_gap", "\n".join(lines) + "\n", r"\begin{tabular}{cllcccccc}")


def q4_plans() -> None:
    r = rows(RES / "q4" / "q4_plans.csv")
    rule = {"main": r"\textbf{本文方案}（$\beta=0.5$）", "min_resource": "资源最省（不设门槛）", "most_balanced": "最均衡"}
    lines = [r"\toprule",
             r"$K$ & 方案 & 分区 & 缺口 & 资源合计 & \makecell{最大/最小\\工作量份额} \\", r"\midrule"]
    last = None
    for x in r:
        if last is not None and x["K"] != last:
            lines.append(r"\midrule")
        last = x["K"]
        gs = [g.strip().split(",") for g in x["groups"].split("|")]
        txt = r"\newline ".join(f"\\ding{{{172 + j}}}\\,{'、'.join(g)}" for j, g in enumerate(gs))
        lines.append(f"{x['K']} & {rule[x['rule']]} & {txt} & {float(x['f_gap']):.0f} & {float(x['f_tot']):.0f} & "
                     f"{float(x['max_share']):.3f} / {float(x['min_share']):.3f} \\\\")
    lines.append(r"\bottomrule")
    write("q4_plans", "\n".join(lines) + "\n", r"\begin{tabularx}{\textwidth}{cl>{\raggedright\arraybackslash}Xccc}")


def main() -> None:
    q1_qstar()
    q1_plan()
    q1_rho_critical()
    q2_sorties()
    q2_methods()
    q2_tradeoff()
    deliveries_table("q2", "q2_deliveries")
    q3_links()
    q3_stations()
    q3_cover()
    q3_sorties()
    q3_relays()
    q3_methods()
    q3_tradeoff()
    deliveries_table("q3", "q3_deliveries")
    q4_config()
    q4_gap()
    q4_plans()


if __name__ == "__main__":
    main()
