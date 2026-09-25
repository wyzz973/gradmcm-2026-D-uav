"""问题三 E 组：方法与权衡（Q3-29 ~ Q3-36）。

口径：本文方案 = 一体化 CP-SAT 在候选池（通信可覆盖的模板）内的结果；序贯法、交替法是对照。
权衡点为限时求解的上包络；中继架次 ≤ 2 时 CP-SAT 判定无准时可行解。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import io
from common import plot as P
from q3 import calc_b as B
from q3 import data as D
from q3.draw_b import (
    INK,
    MUTED,
    NEUTRAL,
    STATION_ORDER,
    fmt_s,
    matrix_legend,
    relay_colors,
    relay_phase_energy,
    relay_segments,
    short,
    time_axis,
)

METHOD_ROWS = {"seq": "M1 序贯法", "alt": "M3 交替法", "joint": "M2 一体化 CP-SAT"}
METHOD_STYLE = {"seq": ("alt", "s"), "alt": ("base", "o"), "joint": ("ours", "D")}


def _methods() -> pd.DataFrame:
    m = D.table("q3_methods.csv").set_index("method")
    return pd.DataFrame({k: m.loc[v] for k, v in METHOD_ROWS.items()}).T


def _sign(v: float, nd: int = 1) -> str:
    return (f"{v:+.{nd}f}").replace("-", "−")


def _break_mark(ax, y=0.02):
    """纵轴折断号（纵轴不从 0 开始时）。"""
    kw = dict(transform=ax.transAxes, color=INK, lw=0.6, clip_on=False, zorder=6)
    for dy in (0.0, 0.022):
        ax.plot([-0.022, 0.022], [y + dy, y + 0.025 + dy], **kw)


# ---------------------------------------------------------------------------
# Q3-29 三种方法间隙图
# ---------------------------------------------------------------------------
def q3_29():
    """行 = 四项指标（联合完成时间、总能耗、总架次、加权平均送达时刻），横轴 = 相对一体化 CP-SAT（本文方案）的差距；
    方块 = 序贯法、圆 = 交替法、菱形 = 一体化 CP-SAT（0 线），细线把各方法连到 0 线。"""
    mt = _methods()
    main = D.solution("main").metrics
    ref = {"makespan_s": float(mt.loc["joint", "makespan_s"]), "energy_kwh": float(mt.loc["joint", "energy_kwh"]),
           "sorties": float(mt.loc["joint", "sorties"]), "wmean_delivery_s": float(main["wmean_delivery_s"])}
    rows = [("makespan_s", "联合完成时间"), ("energy_kwh", "总能耗"), ("sorties", "总架次"),
            ("wmean_delivery_s", "加权平均送达时刻")]
    fig, ax, pal = P.figure("q3", (107, 70))
    dodge = {"seq": 0.17, "alt": -0.17}
    gaps = {}
    for i, (k, _lab) in enumerate(rows):
        y = len(rows) - 1 - i
        gaps[k] = {}
        for mth in ("seq", "alt"):
            role, mk = METHOD_STYLE[mth]
            v = float(mt.loc[mth, k])
            g = 100 * (v - ref[k]) / ref[k]
            gaps[k][mth] = round(g, 2)
            yy = y + dodge[mth]
            ax.plot([0, g], [yy, yy], color=pal.fill[role] if role != "base" else "#CFCAC2", lw=1.2, zorder=2,
                    solid_capstyle="butt")
            ax.plot(g, yy, ls="", marker=mk, ms=5.2, mfc=pal.fill[role], mec=pal.line[role], mew=0.8, zorder=4)
            ax.text(g + (0.7 if g >= 0 else -0.7), yy, f"{_sign(g)}%", ha="left" if g >= 0 else "right",
                    va="center", fontsize=7, color=pal.line[role])
        ax.plot(0, y, ls="", marker="D", ms=5.2, mfc=pal.fill["ours"], mec=pal.line["ours"], mew=0.8, zorder=5)
    ax.axvline(0, color=pal.line["ours"], lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    lo = min(min(v.values()) for v in gaps.values())
    hi = max(max(v.values()) for v in gaps.values())
    ax.set_xlim(np.floor(lo / 5) * 5 - 2.6, np.ceil(hi / 5) * 5 + 2)
    ax.set_xticks(np.arange(np.floor(lo / 5) * 5, np.ceil(hi / 5) * 5 + 0.1, 5))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}".replace("-", "−") if v else "0")
    ax.set_xlabel("相对一体化 CP-SAT 的差距 / %")
    P.light_grid(ax, axis="x")
    hs = [Line2D([], [], ls="", marker=METHOD_STYLE[m][1], ms=5.2, mfc=pal.fill[METHOD_STYLE[m][0]],
                 mec=pal.line[METHOD_STYLE[m][0]], mew=0.8, label=D.METHOD_CN[m]) for m in ("seq", "alt")]
    hs.append(Line2D([], [], ls=(0, (4, 2)), color=pal.line["ours"], lw=0.8, marker="D", ms=5.2,
                     mfc=pal.fill["ours"], mec=pal.line["ours"], mew=0.8, label="一体化 CP-SAT"))
    P.legend_top(ax, ncol=3, handles=hs, labels=[x.get_label() for x in hs], fontsize=7.5, columnspacing=1.2)
    stats = {"gap_pct": gaps, "reference": ref,
             "values": {m: {k: float(mt.loc[m, k]) for k in ("makespan_s", "energy_kwh", "sorties", "wmean_delivery_s",
                                                             "transport_makespan_s", "relay_energy_kwh")}
                        for m in mt.index}}
    P.save(fig, "q3", "Q3-29_三种方法间隙图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-30 中继计划对比甘特
# ---------------------------------------------------------------------------
def q3_30():
    """序贯法与本文方案的中继计划上下对照：每种方法两行（中继机 R01、R02），中继架次按准备、转场、建链、值守分段
    （站点色，同 Q3-18）；竖短线 = 该方法的联合完成时刻；箭头 = W 站建链完成时刻的前移。"""
    plans = [("seq", "序贯法"), ("main", "本文方案")]
    fig, ax, pal = P.figure("q3", (160, 66))
    rows, y = {}, 0.0
    for pid, _ in plans:
        for rid in ("R01", "R02"):
            rows[(pid, rid)] = y
            y += 1
        y += 0.7
    info = {}
    for pid, _name in plans:
        sol = D.solution(pid)
        for r in sol.relays:
            yy = rows[(pid, r.relay_id)]
            col = relay_colors(pal, r.station_id)
            for k, a, b in relay_segments(r):
                P.gantt_bar(ax, yy, a, b, col[k], ec="white", lw=0.5 if k != "link" else 0.0)
        mk = float(sol.metrics["makespan_s"])
        y0, y1 = rows[(pid, "R01")] - 0.45, rows[(pid, "R02")] + 0.45
        ax.plot([mk, mk], [y0, y1], color=INK, lw=0.9, zorder=5)
        ax.text(mk + 50, (y0 + y1) / 2, f"联合完成\n{fmt_s(mk)} s", ha="left", va="center", fontsize=7, color=INK,
                linespacing=1.15)
        info[pid] = {"makespan_s": round(mk, 1),
                     "relays": {r.station_id: {"relay": r.relay_id, "module": r.module_id,
                                               "start_s": round(r.start_s, 1), "link_ready_s": round(r.link_ready_s, 1),
                                               "service_end_s": round(r.service_end_s, 1),
                                               "return_s": round(r.return_s, 1), "energy_kwh": round(r.energy_kwh, 4)}
                                for r in sol.relays}}
    # W 站建链前移
    wa, wb = info["seq"]["relays"]["W"]["link_ready_s"], info["main"]["relays"]["W"]["link_ready_s"]
    ya, yb = rows[("seq", "R02")] + 0.36, rows[("main", "R02")] - 0.36
    ax.annotate("", (wb, yb), (wa, ya), arrowprops=dict(arrowstyle="-|>", color=pal.line["W"], lw=0.9,
                                                        mutation_scale=7, shrinkA=0, shrinkB=0), zorder=6)
    ym = (rows[("seq", "R02")] + rows[("main", "R01")]) / 2
    xm = wa + (wb - wa) * (ym - ya) / (yb - ya)
    ax.text(xm + 70, ym, f"W 站建链提前 {wa - wb:.0f} s", ha="left", va="center", fontsize=7, color=pal.line["W"])
    ticks, labels = [], []
    for pid, _name in plans:
        for rid in ("R01", "R02"):
            ticks.append(rows[(pid, rid)])
            labels.append(rid)
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0, labelsize=7.5, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y - 0.7 - 0.4, -0.6)
    from matplotlib.transforms import blended_transform_factory as btf
    tr = btf(ax.transAxes, ax.transData)
    for pid, name in plans:
        a, b = rows[(pid, "R01")] - 0.4, rows[(pid, "R02")] + 0.4
        ax.plot([-0.058, -0.064, -0.064, -0.058], [a, a, b, b], color="#8C867C", lw=0.6, transform=tr, clip_on=False)
        ax.text(-0.072, (a + b) / 2, name, rotation=90, ha="right", va="center", fontsize=7.5, transform=tr)
    time_axis(ax, 7000.0)
    P.light_grid(ax, axis="x")
    sty = {"转场": lambda s: {"fc": relay_colors(pal, s)["transit"]}, "建链": lambda s: {"fc": pal.line[s]},
           "值守": lambda s: {"fc": pal.fill[s]}}
    hs = [Rectangle((0, 0), 1, 1, fc=NEUTRAL["prep"], ec="none", label="准备"),
          Line2D([], [], color=INK, lw=0.9, label="联合完成时刻")]
    ax.legend(hs, [x.get_label() for x in hs], loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=2,
              borderaxespad=0, fontsize=7.5, handlelength=1.3, columnspacing=1.2)
    matrix_legend(ax, STATION_ORDER, list(sty), lambda r, c: sty[c](r), bbox=(0.62, 1.02, 0.3, 0.36),
                  row_labels={s: f"{s} 站" for s in STATION_ORDER}, fontsize=7.5, cell=(0.62, 0.62))
    stats = {"plans": info, "W_link_ready_shift_s": round(wa - wb, 1),
             "makespan_gain_s": round(info["seq"]["makespan_s"] - info["main"]["makespan_s"], 1),
             "relay_energy_kwh": {pid: round(sum(v["energy_kwh"] for v in info[pid]["relays"].values()), 4)
                                  for pid in info}}
    P.save(fig, "q3", "Q3-30_中继计划对比甘特", stats=stats)


# ---------------------------------------------------------------------------
# Q3-31 交替法收敛轨迹
# ---------------------------------------------------------------------------
def q3_31():
    """交替法（从序贯法出发）：横轴 = 交替步（固定中继优化运输 / 固定运输优化中继），纵轴 = 完成时间；
    实线 = 联合完成时间（运输机与中继机都落地），虚线 = 运输完成时间；金色虚线 = 一体化 CP-SAT（本文方案）。"""
    h = D.table("q3_alternate_history.csv")
    fig, ax, pal = P.figure("q3", (107, 70))
    x = np.arange(len(h))
    labels = []
    for r in h.itertuples():
        labels.append("起点" if r.iter == 0 else f"{'运输' if '运输' in r.step else '中继'}步 {r.iter}")
    ax.plot(x, h.transport_makespan_s, color=pal.line["base"], lw=0.9, ls=(0, (3, 1.8)), zorder=2)
    ax.plot(x, h.makespan_s, color=pal.line["base"], lw=1.3, zorder=3)
    for i, r in enumerate(h.itertuples()):
        if r.iter == 0:
            fc, ec, mk = pal.fill["alt"], pal.line["alt"], "s"
        else:
            fc, ec, mk = pal.fill["base"], pal.line["base"], "o" if "运输" in r.step else "^"
        ax.plot(i, r.makespan_s, ls="", marker=mk, ms=5.5, mfc=fc, mec=ec, mew=0.8, zorder=5)
        ax.plot(i, r.transport_makespan_s, ls="", marker=mk, ms=4.0, mfc="white", mec=ec, mew=0.7, zorder=4)
    ours = float(D.solution("main").metrics["makespan_s"])
    ax.axhline(ours, color=pal.line["ours"], lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.text(-0.3, ours + 18, f"一体化 CP-SAT {fmt_s(ours)} s", ha="left", va="bottom", fontsize=7,
            color=pal.line["ours"])
    last = h.iloc[-1]
    ax.text(x[-1] + 0.12, last.makespan_s, f"{fmt_s(last.makespan_s)} s", ha="left", va="center", fontsize=7,
            color=pal.line["base"])
    first = h.iloc[0]
    ax.text(0.12, first.makespan_s + 12, f"{fmt_s(first.makespan_s)} s", ha="left", va="bottom", fontsize=7,
            color=pal.line["alt"])
    xa = len(h) - 1.5
    ax.annotate("", (xa, ours), (xa, float(last.makespan_s)),
                arrowprops=dict(arrowstyle="<|-|>", color=MUTED, lw=0.7, mutation_scale=6, shrinkA=0, shrinkB=0))
    gap = float(last.makespan_s) - ours
    ax.text(xa + 0.07, (ours + float(last.makespan_s)) / 2, f"相差 {gap:.1f} s\n即 {100 * gap / ours:.1f}%", ha="left",
            va="center", fontsize=7, color=MUTED, linespacing=1.25)
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.4, len(h) - 0.2)
    lo = 100 * np.floor((ours - 60) / 100)
    hi = 100 * np.ceil((h.makespan_s.max() + 40) / 100)
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(lo, hi + 1, 200))
    ax.set_ylabel("完成时间 / s")
    P.light_grid(ax, axis="y")
    hs = [Line2D([], [], color=pal.line["base"], lw=1.3, label="联合完成时间"),
          Line2D([], [], color=pal.line["base"], lw=0.9, ls=(0, (3, 1.8)), label="运输完成时间"),
          Line2D([], [], ls="", marker="s", ms=5, mfc=pal.fill["alt"], mec=pal.line["alt"], label="序贯法起点"),
          Line2D([], [], ls="", marker="o", ms=5, mfc=pal.fill["base"], mec=pal.line["base"], label="运输步"),
          Line2D([], [], ls="", marker="^", ms=5, mfc=pal.fill["base"], mec=pal.line["base"], label="中继步")]
    P.legend_top(ax, ncol=3, handles=hs, labels=[x_.get_label() for x_ in hs], fontsize=7.5, columnspacing=1.2)
    stats = {"steps": labels, "makespan_s": h.makespan_s.round(1).tolist(),
             "transport_makespan_s": h.transport_makespan_s.round(1).tolist(),
             "energy_kwh": h.energy_kwh.round(4).tolist(), "relay_plan": h.relay_plan.tolist(),
             "rounds": int(h.iter.max()), "final_makespan_s": round(float(last.makespan_s), 1),
             "ours_makespan_s": round(ours, 1),
             "gap_to_ours_pct": round(100 * (float(last.makespan_s) - ours) / ours, 2),
             "improvement_from_start_s": round(float(first.makespan_s - last.makespan_s), 1)}
    P.save(fig, "q3", "Q3-31_交替法收敛轨迹", stats=stats)


# ---------------------------------------------------------------------------
# Q3-32 中继架次上限阶梯
# ---------------------------------------------------------------------------
def q3_32():
    """横轴 = 中继架次上限，纵轴 = 联合完成时间；上限 2 为斜线灰柱（CP-SAT 判定无准时可行解），
    上限 3–5 的解相同（菱形）；灰色虚线 = 问题二（无通信约束）的完成时间。"""
    tr = D.table("q3_tradeoffs.csv")
    tr = tr[tr.case == "relay_cap"].copy()
    tr["cap"] = tr.cap_relay_sorties.astype(int)
    q2 = B.q2_summary()
    fig, ax, pal = P.figure("q3", (78, 62))
    feas = tr[tr.status == "FEASIBLE"].sort_values("cap")
    inf = tr[tr.status != "FEASIBLE"]
    lo, hi = 5900.0, 5960.0
    for c in inf.cap:
        ax.add_patch(Rectangle((c - 0.35, lo), 0.7, hi - lo, fc="white", ec=pal.line["infeasible"], lw=0.6,
                               hatch=pal.extra["hatches"]["infeasible"], zorder=1))
        ax.text(c, (lo + hi) / 2, "无准时\n可行解", ha="center", va="center", fontsize=7, color=INK,
                bbox=dict(fc="white", ec="none", pad=1.0), zorder=3, linespacing=1.2)
    xs = feas.cap.values
    ys = feas.makespan_s.values
    ax.step(np.r_[xs, xs[-1] + 0.4], np.r_[ys, ys[-1]], where="post", color=pal.line["ours"], lw=1.1, zorder=3)
    ax.plot(xs, ys, ls="", marker="D", ms=5.2, mfc=pal.fill["ours"], mec=pal.line["ours"], mew=0.8, zorder=4)
    x_lo = (max(inf.cap) + 0.5) if len(inf) else 1.5
    ax.plot([x_lo, 5.5], [q2["makespan_s"]] * 2, color=pal.line["base"], lw=0.8, ls=(0, (4, 2)), zorder=2)
    ax.text(xs[-1] + 0.4, q2["makespan_s"] - 1.2, f"问题二 {q2['makespan_s']:.1f} s", ha="right", va="top",
            fontsize=7, color=pal.line["base"])
    ax.text(xs[0], ys[0] + 1.6, f"{fmt_s(ys[0])} s", ha="center", va="bottom", fontsize=7, color=pal.line["ours"])
    ax.set_xlim(1.5, 5.5)
    ax.set_xticks(sorted(tr.cap.unique()))
    ax.set_ylim(lo, hi)
    ax.set_yticks(np.arange(lo, hi + 1, 20))
    ax.set_xlabel("中继架次上限")
    ax.set_ylabel("联合完成时间 / s")
    _break_mark(ax)
    P.light_grid(ax, axis="y")
    hs = [Line2D([], [], ls="-", color=pal.line["ours"], lw=1.1, marker="D", ms=5, mfc=pal.fill["ours"],
                 mec=pal.line["ours"], label="一体化 CP-SAT"),
          Line2D([], [], color=pal.line["base"], lw=0.8, ls=(0, (4, 2)), label="问题二完成时间"),
          Rectangle((0, 0), 1, 1, fc="white", ec=pal.line["infeasible"], lw=0.6,
                    hatch=pal.extra["hatches"]["infeasible"], label="不可行")]
    P.legend_top(ax, ncol=2, handles=hs, labels=[x.get_label() for x in hs], fontsize=7.5, columnspacing=1.0)
    stats = {"caps": {int(r.cap): (r.status if r.status != "FEASIBLE" else
                                   {"makespan_s": r.makespan_s, "energy_kwh": r.energy_kwh,
                                    "relay_sorties": int(r.relay_sorties), "relay_plan": r.relay_plan})
                      for r in tr.itertuples()},
             "q2_makespan_s": q2["makespan_s"], "min_feasible_cap": int(feas.cap.min()),
             "diff_vs_q2_s": round(float(ys[0]) - q2["makespan_s"], 1)}
    P.save(fig, "q3", "Q3-32_中继架次上限阶梯", stats=stats)


# ---------------------------------------------------------------------------
# Q3-33 问题二、三前沿对照
# ---------------------------------------------------------------------------
def _front_q2():
    t = io.table("q2", "q2_tradeoffs.csv")
    s = B.q2_summary()
    eps = t[(t.case == "makespan_cap→min_energy") & (t.status == "FEASIBLE")][["makespan_s", "energy_kwh"]]
    me = t[(t.case == "min_energy") & (t.status == "FEASIBLE")][["makespan_s", "energy_kwh"]]
    pts = pd.concat([pd.DataFrame([{"makespan_s": s["makespan_s"], "energy_kwh": s["energy_kwh"]}]), eps, me])
    relax = t[t.case.str.startswith("relax")][["makespan_s", "energy_kwh", "tardiness"]]
    return pts, relax


def _front_q3():
    t = D.table("q3_tradeoffs.csv")
    s = B.q3_summary()
    eps = t[(t.case == "makespan_cap→min_energy") & (t.status == "FEASIBLE")][["makespan_s", "energy_kwh"]]
    pts = pd.concat([pd.DataFrame([{"makespan_s": s["makespan_s"], "energy_kwh": s["energy_kwh"]}]), eps])
    relax = t[t.case.str.startswith("relax")][["makespan_s", "energy_kwh", "tardiness"]]
    cap_max = float(t.cap_makespan_s.max())
    return pts, relax, cap_max


def q3_33():
    """完成时间—能耗平面：问题二（灰，圆）与问题三（金，菱形）的非支配阶梯；空心小点 = 限时求解下被支配的点；
    空心大标记 = 放开准时约束后的最短完成时间方案（有延误）；标注为完成时间放宽约 300 s 时的能耗降幅。"""
    p2, r2 = _front_q2()
    p3, r3, cap3 = _front_q3()
    f2, f3 = B.pareto(p2), B.pareto(p3)
    fig, ax, pal = P.figure("q3", (107, 84))
    sty = {"q2": ("base", "o", "问题二"), "q3": ("ours", "D", "问题三")}
    for key, pts, front, relax, x_end in (("q2", p2, f2, r2, None), ("q3", p3, f3, r3, cap3)):
        role, mk, _ = sty[key]
        xs, ys = front.makespan_s.values, front.energy_kwh.values
        xe = x_end if x_end else xs[-1]
        ax.step(np.r_[xs, xe], np.r_[ys, ys[-1]], where="post", color=pal.line[role], lw=1.1, zorder=3)
        ax.plot(xs, ys, ls="", marker=mk, ms=5.2 if key == "q3" else 4.8, mfc=pal.fill[role], mec=pal.line[role],
                mew=0.8, zorder=5)
        dom = pts[~pts.set_index(["makespan_s", "energy_kwh"]).index.isin(
            front.set_index(["makespan_s", "energy_kwh"]).index)]
        ax.plot(dom.makespan_s, dom.energy_kwh, ls="", marker="o", ms=3.2, mfc="white", mec=pal.line[role], mew=0.6,
                zorder=4)
        for r in relax.itertuples():
            ax.plot(r.makespan_s, r.energy_kwh, ls="", marker=mk, ms=6.5, mfc="white", mec=pal.line[role], mew=1.0,
                    zorder=5)
    # 放宽约 300 s 的能耗降幅
    d = {}
    for key, front in (("q2", f2), ("q3", f3)):
        a, b = front.iloc[0], front.iloc[1]
        d[key] = {"dt_s": round(float(b.makespan_s - a.makespan_s), 1), "de_kwh": round(float(b.energy_kwh - a.energy_kwh), 2)}
        role = sty[key][0]
        ax.annotate("", (b.makespan_s, b.energy_kwh), (b.makespan_s, a.energy_kwh),
                    arrowprops=dict(arrowstyle="-|>", color=pal.line[role], lw=0.8, mutation_scale=6, shrinkA=0,
                                    shrinkB=2.5), zorder=6)
        ax.text(b.makespan_s + 40, (a.energy_kwh + b.energy_kwh) / 2, f"{_sign(b.energy_kwh - a.energy_kwh, 2)} kWh",
                ha="left", va="center", fontsize=7, color=pal.line[role])
    a3 = f3.iloc[0]
    ax.text(a3.makespan_s + 70, a3.energy_kwh + 0.22, "本文方案", ha="left", va="bottom", fontsize=7,
            color=pal.line["ours"])
    ax.set_xlabel("联合完成时间 / s")
    ax.set_ylabel("总能耗 / kWh")
    xmax = max(p2.makespan_s.max(), p3.makespan_s.max())
    ax.set_xlim(5700, 500 * np.ceil((xmax + 150) / 500))
    ax.set_xticks(np.arange(6000, 500 * np.ceil((xmax + 150) / 500) + 1, 500))
    ymin = min(p2.energy_kwh.min(), p3.energy_kwh.min())
    ymax = max(r3.energy_kwh.max(), p3.energy_kwh.max())
    ax.set_ylim(np.floor(ymin) - 0.5, np.ceil(ymax) + 0.5)
    P.light_grid(ax, axis="both")
    hs = [Line2D([], [], color=pal.line[sty[k][0]], lw=1.1, marker=sty[k][1], ms=5, mfc=pal.fill[sty[k][0]],
                 mec=pal.line[sty[k][0]], label=sty[k][2]) for k in ("q2", "q3")]
    from matplotlib.legend_handler import HandlerTuple
    labs = [x.get_label() for x in hs] + ["放开准时约束", "被支配点"]
    hs += [(Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=pal.line["base"], mew=1.0),
            Line2D([], [], ls="", marker="D", ms=6, mfc="white", mec=pal.line["ours"], mew=1.0)),
           (Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=pal.line["base"], mew=0.6),
            Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=pal.line["ours"], mew=0.6))]
    P.legend_top(ax, ncol=2, handles=hs, labels=labs, fontsize=7.5, columnspacing=1.2, handlelength=2.2,
                 handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})
    stats = {"q2_front": f2.round(4).to_dict("records"), "q3_front": f3.round(4).to_dict("records"),
             "q2_relax": r2.round(4).to_dict("records"), "q3_relax": r3.round(4).to_dict("records"),
             "first_step": d, "q3_cap_max_s": cap3,
             "shift_at_start": {"dt_s": round(float(f3.iloc[0].makespan_s - f2.iloc[0].makespan_s), 1),
                                "de_kwh": round(float(f3.iloc[0].energy_kwh - f2.iloc[0].energy_kwh), 2)}}
    P.save(fig, "q3", "Q3-33_问题二三前沿对照", stats=stats)


# ---------------------------------------------------------------------------
# Q3-34 通信代价瀑布图（a 能耗、b 完成时间、c 架次）
# ---------------------------------------------------------------------------
def _waterfall(ax, pal, start, d_tr, d_rel, end, base, fmt, unit):
    w = 0.58
    bars = [(0, base, start, pal.fill["base"], pal.line["base"]),
            (1, start, start + d_tr, pal.fill["pos"], pal.line["pos"]),
            (2, start + d_tr, start + d_tr + d_rel, pal.fill["pos"], pal.line["pos"]),
            (3, base, end, pal.fill["ours"], pal.line["ours"])]
    for x, lo, hi, fc, ec in bars:
        h = hi - lo
        if abs(h) < 1e-9:
            ax.plot([x - w / 2, x + w / 2], [lo, lo], color=ec, lw=1.0, zorder=3)
        else:
            ax.add_patch(Rectangle((x - w / 2, min(lo, hi)), w, abs(h), fc=fc, ec=ec, lw=0.7, zorder=3))
    for x, yv in ((0, start), (1, start + d_tr), (2, start + d_tr + d_rel)):
        ax.plot([x + w / 2, x + 1 - w / 2], [yv, yv], color="#9A9489", lw=0.6, ls=(0, (2, 1.5)), zorder=2)
    lab = dict(ha="center", va="bottom", fontsize=7.5, color=INK)
    rng = ax.get_ylim()[1] - ax.get_ylim()[0]
    pad = 0.015 * rng
    ax.text(0, start + pad, fmt(start), **lab)
    ax.text(1, max(start, start + d_tr) + pad, ("±0" if abs(d_tr) < 1e-9 else _sign(d_tr, fmt.nd)), **lab)
    ax.text(2, max(start + d_tr, start + d_tr + d_rel) + pad, _sign(d_rel, fmt.nd), **lab)
    ax.text(3, end + pad, fmt(end), **lab)
    ax.set_xlim(-0.55, 3.55)
    ax.set_xticks(range(4), ["问题二", "运输变化", "中继", "问题三"])
    ax.tick_params(axis="x", length=0)


class _Fmt:
    def __init__(self, nd):
        self.nd = nd

    def __call__(self, v):
        return f"{v:.{self.nd}f}"


def q3_34():
    """问题二 → 问题三的变化分解：a 总能耗、b 联合完成时间、c 总架次。灰柱 = 问题二方案，金柱 = 问题三方案，
    珊瑚色 = 增加量（运输部分的变化、中继自身）；a、b 纵轴不从 0 开始（轴上有折断号）。"""
    q2, q3 = B.q2_summary(), B.q3_summary()
    items = [("a", "总能耗 / kWh", q2["energy_kwh"], q3["transport_energy_kwh"] - q2["energy_kwh"],
              q3["relay_energy_kwh"], q3["energy_kwh"], 2, "能耗"),
             ("b", "联合完成时间 / s", q2["makespan_s"], q3["transport_makespan_s"] - q2["makespan_s"],
              q3["makespan_s"] - q3["transport_makespan_s"], q3["makespan_s"], 1, "完成时间"),
             ("c", "总架次", float(q2["sorties"]), float(q3["transport_sorties"] - q2["sorties"]),
              float(q3["relay_sorties"]), float(q3["sorties"]), 0, "架次")]
    stats_all = {}
    for tag, ylab, start, d_tr, d_rel, end, nd, name in items:
        fig, ax, pal = P.figure("q3", (78, 62))
        top = max(start, start + d_tr, end)
        if tag == "a":
            base = 5 * np.floor((start - 6) / 5)
            ax.set_ylim(base, np.ceil(top + 1.5))
            ax.set_yticks(np.arange(base, np.ceil(top + 1.5) + 0.1, 5))
        elif tag == "b":
            base = 2 * np.floor((start - 3) / 2)
            ax.set_ylim(base, np.ceil(top + 1.5))
            ax.set_yticks(np.arange(base, np.ceil(top + 1.5) + 0.1, 2))
        else:
            base = 0.0
            ax.set_ylim(0, 5 * np.ceil((top + 3) / 5))
            ax.set_yticks(np.arange(0, 5 * np.ceil((top + 3) / 5) + 0.1, 5))
        _waterfall(ax, pal, start, d_tr, d_rel, end, base, _Fmt(nd), ylab)
        ax.set_ylabel(ylab)
        if tag != "c":
            _break_mark(ax)
        P.light_grid(ax, axis="y")
        total = end - start
        stats = {"q2": round(start, 4), "transport_change": round(d_tr, 4), "relay": round(d_rel, 4),
                 "q3": round(end, 4), "total_change": round(total, 4),
                 "relay_share_of_change_pct": round(100 * d_rel / total, 1) if abs(total) > 1e-9 else None,
                 "total_change_pct": round(100 * total / start, 2)}
        stats_all[tag] = stats
        P.save(fig, "q3", f"Q3-34{tag}_通信代价瀑布图_{name}", stats=stats)


# ---------------------------------------------------------------------------
# Q3-35 中继能耗子弹图
# ---------------------------------------------------------------------------
def q3_35():
    """3 个中继架次一行一个：条按去程转场、建链与值守（建链 30 s 只占约 0.01 kWh，并入值守）、返程转场分段（站点色，
    同 Q3-18）；浅灰底 = 单架次可用能量
    （≤ (1 − 20%) × 3.2 kWh），斜线 = 返航余量（不可用），竖线 = 2.56 kWh 上限；右侧标能耗与占上限的比例。"""
    sol = D.solution("main")
    cap, full = B.relay_energy_cap_kwh()
    rel = sorted(sol.relays, key=lambda r: r.relay_sortie_id)
    fig, ax, pal = P.figure("q3", (107, 52))
    h = 0.5
    out = {}
    for i, r in enumerate(rel):
        y = len(rel) - 1 - i
        ax.add_patch(Rectangle((0, y - 0.36), cap, 0.72, fc="#F2F0EC", ec="none", zorder=0.5))
        ax.add_patch(Rectangle((cap, y - 0.36), full - cap, 0.72, fc="white", ec="#CFCAC2", lw=0.5,
                               hatch=pal.extra["hatches"]["infeasible"], zorder=0.5))
        e = relay_phase_energy(r)
        col = relay_colors(pal, r.station_id)
        x = 0.0
        parts = (("out", e["out"], col["transit"]), ("service", e["link"] + e["service"], col["service"]),
                 ("back", e["back"], col["transit"]))
        for _k, v, c in parts:
            ax.add_patch(Rectangle((x, y - h / 2), v, h, fc=c, ec="white", lw=0.5, zorder=3))
            x += v
        ax.text(x + 0.04, y, f"{r.energy_kwh:.2f} kWh · {100 * r.energy_kwh / cap:.0f}%", ha="left", va="center",
                fontsize=7.5, color=INK)
        out[short(r.relay_sortie_id)] = {"station": r.station_id, "energy_kwh": round(r.energy_kwh, 4),
                                         "share_of_cap_pct": round(100 * r.energy_kwh / cap, 1),
                                         "parts_kwh": {k: round(v, 4) for k, v in e.items()},
                                         "service_s": round(r.service_end_s - r.link_ready_s, 1),
                                         "soc_end": round(r.soc_end, 3)}
    ax.plot([cap, cap], [-0.55, len(rel) - 0.45], color=INK, lw=1.0, zorder=4)
    ax.text(cap, len(rel) - 0.4, f"上限 {cap:.2f} kWh", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_yticks(range(len(rel)), [short(r.relay_sortie_id) for r in rel][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, full)
    ax.set_ylim(-0.6, len(rel) - 0.15)
    ax.set_xticks(np.arange(0, full + 0.01, 0.4))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
    ax.set_xlabel("中继架次能耗 / kWh")
    sty = {"转场": lambda s: {"fc": relay_colors(pal, s)["transit"]}, "建链与值守": lambda s: {"fc": pal.fill[s]}}
    used = [s for s in STATION_ORDER if any(r.station_id == s for r in rel)]
    matrix_legend(ax, used, list(sty), lambda r_, c: sty[c](r_), bbox=(0.0, 1.06, 0.42, 0.5),
                  row_labels={s: f"{s} 站" for s in used}, fontsize=7.5, cell=(0.62, 0.62))
    hs = [Rectangle((0, 0), 1, 1, fc="#F2F0EC", ec="none", label="可用能量"),
          Rectangle((0, 0), 1, 1, fc="white", ec="#CFCAC2", lw=0.5, hatch=pal.extra["hatches"]["infeasible"],
                    label="返航余量 20%")]
    ax.legend(hs, [x_.get_label() for x_ in hs], loc="lower right", bbox_to_anchor=(1.0, 1.08), ncol=1,
              borderaxespad=0, fontsize=7.5, handlelength=1.3)
    stats = {"cap_kwh": round(cap, 3), "battery_kwh": full, "relays": out,
             "max_share_pct": max(v["share_of_cap_pct"] for v in out.values()),
             "total_kwh": round(sum(r.energy_kwh for r in rel), 4)}
    P.save(fig, "q3", "Q3-35_中继能耗子弹图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-36 问题二 / 问题三逐箱送达散点
# ---------------------------------------------------------------------------
def q3_36():
    """每箱一点：横轴 = 问题二方案的送达时刻，纵轴 = 问题三方案的送达时刻，颜色 = 物资；同一时刻送达的多箱
    围绕真实位置紧凑排布；虚线 y = x，线下方 = 问题三更早送达；黑色十字 = 按优先级加权的平均送达时刻。"""
    q2 = io.table("q2", "q2_deliveries.csv")[["box_id", "done_s"]].rename(columns={"done_s": "q2_s"})
    d = D.deliveries().merge(q2, on="box_id")
    fig, ax, pal = P.figure("q3", (80, 82))
    lim = (0.0, 1000 * np.ceil(max(d.done_s.max(), d.q2_s.max()) / 1000))
    ax.plot(lim, lim, color=pal.ref, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    fig.canvas.draw()
    bb = ax.get_window_extent()
    mm_per_unit = bb.width / (fig.dpi / 25.4) / (lim[1] - lim[0])
    d_mm = 1.35
    step = d_mm / mm_per_unit
    kinds = ["MED", "WAT", "FOD", "HYG"]
    d["kr"] = d.kind.map({k: i for i, k in enumerate(kinds)})
    d = d.sort_values(["q2_s", "done_s", "kr"]).reset_index(drop=True)
    xs, ys = np.zeros(len(d)), np.zeros(len(d))
    for (a, b), g in d.groupby([d.q2_s.round(3), d.done_s.round(3)]):
        n = len(g)
        # 六角紧密排布：第 1 点在中心，其余逐圈排布
        pos = [(0.0, 0.0)]
        ring = 1
        while len(pos) < n:
            for j in range(6 * ring):
                ang = 2 * np.pi * j / (6 * ring)
                pos.append((ring * np.cos(ang), ring * np.sin(ang)))
            ring += 1
        for (i, _), (px, py) in zip(g.iterrows(), pos[:n], strict=False):
            xs[i], ys[i] = a + px * step, b + py * step
    ms = d_mm / 25.4 * 72
    for k in kinds:
        sel = d.kind == k
        ax.scatter(xs[sel], ys[sel], s=ms ** 2, c=pal.fill[k], edgecolors=pal.line[k], lw=0.5, zorder=3,
                   label=d.loc[sel, "kind_cn"].iloc[0] if sel.any() else k)
    w = d.priority
    wm2, wm3 = float((d.q2_s * w).sum() / w.sum()), float((d.done_s * w).sum() / w.sum())
    ax.plot(wm2, wm3, ls="", marker="+", ms=9, mew=1.4, color=INK, zorder=6)
    ax.annotate(f"加权平均\n({wm2:.0f}, {wm3:.0f})", (wm2, wm3), xytext=(-24, 16), textcoords="offset points",
                ha="right", va="bottom", fontsize=7, color=INK, linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=0, shrinkB=3))
    ax.text(lim[1] * 0.97, lim[1] * 0.05, "问题三更早", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.text(lim[1] * 0.03, lim[1] * 0.95, "问题三更晚", ha="left", va="top", fontsize=7.5, color=MUTED)
    ax.set_xticks(np.arange(0, lim[1] + 1, 1000))
    ax.set_yticks(np.arange(0, lim[1] + 1, 1000))
    ax.set_xlabel("问题二送达时刻 / s")
    ax.set_ylabel("问题三送达时刻 / s")
    P.light_grid(ax, axis="both")
    hs = [Line2D([], [], ls="", marker="o", ms=4.2, mfc=pal.fill[k], mec=pal.line[k], mew=0.5,
                 label=d.loc[d.kind == k, "kind_cn"].iloc[0]) for k in kinds]
    hs += [Line2D([], [], color=pal.ref, lw=0.8, ls=(0, (4, 2)), label="y = x"),
           Line2D([], [], ls="", marker="+", ms=7, mew=1.3, color=INK, label="加权平均")]
    P.legend_top(ax, ncol=3, handles=hs, labels=[x_.get_label() for x_ in hs], fontsize=7.5, columnspacing=1.0,
                 handlelength=1.2)
    diff = d.done_s - d.q2_s
    by_area = d.assign(dd=diff).groupby("area_id")["dd"].agg(["min", "max", "mean"]).round(1)
    stats = {"boxes": int(len(d)), "earlier": int((diff < -1e-6).sum()), "later": int((diff > 1e-6).sum()),
             "cluster_step_s": round(float(step), 1), "max_group": int(d.groupby([d.q2_s.round(3), d.done_s.round(3)]).size().max()),
             "by_area_change_s": {a: {"min": float(r["min"]), "max": float(r["max"]), "mean": float(r["mean"])}
                                  for a, r in by_area.iterrows()},
             "same": int((diff.abs() <= 1e-6).sum()),
             "wmean_q2_s": round(wm2, 1), "wmean_q3_s": round(wm3, 1), "wmean_change_s": round(wm3 - wm2, 1),
             "max_earlier_s": round(float(-diff.min()), 1), "max_later_s": round(float(diff.max()), 1),
             "max_earlier_box": d.loc[diff.idxmin(), "box_id"], "max_later_box": d.loc[diff.idxmax(), "box_id"],
             "by_kind_mean_change_s": d.assign(dd=diff).groupby("kind")["dd"].mean().round(1).to_dict(),
             "hard_slack_min_s": round(float(d[d.hard_deadline_s.notna()].slack_s.min()), 1)
             if "hard_deadline_s" in d else None}
    P.save(fig, "q3", "Q3-36_问题二三逐箱送达散点", stats=stats)


FIGS = [("Q3-29", q3_29), ("Q3-30", q3_30), ("Q3-31", q3_31), ("Q3-32", q3_32), ("Q3-33", q3_33),
        ("Q3-34", q3_34), ("Q3-35", q3_35), ("Q3-36", q3_36)]
