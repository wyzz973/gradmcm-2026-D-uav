"""从 results/ 生成论文表格（paper/tables/*.tex），避免手抄数字。

运行：在 uav_rescue/ 下 `uv run python paper/tools/make_tables.py`，或在 paper/ 下 `make tables`。
每张表只写 tabular 主体（\\toprule…\\bottomrule），标题、标签与注释写在正文里。
"""
from __future__ import annotations

import csv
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
        lines.append(f"{x['sortie_id']} & {x['type_id']} & {x['drone_id']} & {x['battery_id']} & {route} & "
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
        name = x["method"] if x["round"] == "0" else f"CP-SAT 第 {x['round']} 轮"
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
        cells = f"{a['box_id']} & {a['sortie_id']} & {num(float(a['done_s']))}"
        if k < len(right):
            b = right[k]
            cells += f" & {b['box_id']} & {b['sortie_id']} & {num(float(b['done_s']))}"
        else:
            cells += " & & &"
        lines.append(cells + r" \\")
    lines.append(r"\bottomrule")
    write(name, "\n".join(lines) + "\n", r"\begin{tabular}{lcr|lcr}")


def main() -> None:
    q1_qstar()
    q1_plan()
    q1_rho_critical()
    q2_sorties()
    q2_methods()
    q2_tradeoff()
    deliveries_table("q2", "q2_deliveries")


if __name__ == "__main__":
    main()
