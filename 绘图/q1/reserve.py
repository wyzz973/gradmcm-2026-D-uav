"""问题一 E 组：1.4 返航余量的影响（Q1-33 ~ Q1-42）。"""
from __future__ import annotations

import re

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from common import plot as P
from q1 import data as D

_STYLE = {"only_A": ("A", "^"), "only_B": ("B", "s"), "only_C": ("C", "o"), "mixed": ("ours", "D")}


def q1_33():
    """ρ 阶梯图：四种机队所需架次随返航安全余量的分段常数变化（串珠标记），标当前值、首个断点与可行上限。"""
    fig, ax, pal = P.figure("q1", (160, 84))
    st = D.rho_steps()
    lim = 100 * st[(st.fleet == "mixed") & ~st.feasible].rho_lo.min()
    first_break = 100 * st[(st.fleet == "mixed") & st.feasible].rho_hi.iloc[0]
    ax.axvspan(lim, 40, fc=pal.fill["band"], ec="none", zorder=0)
    ax.axvspan(lim, 40, fc="none", hatch="////", ec=pal.line["infeasible"], lw=0, zorder=0.5, alpha=0.55)
    label_y = {}
    # 混合机队与只用 C 型的架次曲线完全重合：混合画成宽的浅金色带，C 型画成压在上面的细虚线，
    # 两者的串珠标记错开半个间距（◆ 在奇数、● 在偶数百分点），读者能同时认出两条线
    phase = {"only_A": 1.0, "only_B": 1.0, "mixed": 1.0, "only_C": 2.0}
    for fleet in ["only_A", "only_B", "mixed", "only_C"]:
        key, mk = _STYLE[fleet]
        sub = st[(st.fleet == fleet) & st.feasible]
        xs, ys = [], []
        for r in sub.itertuples():
            xs += [100 * r.rho_lo, 100 * r.rho_hi]
            ys += [r.sorties, r.sorties]
        if fleet == "mixed":
            ax.plot(xs, ys, color=pal.fill[key], lw=2.8, zorder=3, solid_joinstyle="miter", solid_capstyle="butt")
        elif fleet == "only_C":
            ax.plot(xs, ys, color=pal.line[key], lw=0.9, ls=(0, (3.5, 2.2)), zorder=3.2)
        else:
            ax.plot(xs, ys, color=pal.line[key], lw=1.1, zorder=3, solid_joinstyle="miter")
        beads = np.arange(phase[fleet], min(lim, xs[-1]) - 0.2, 2.0)
        yb = [D.step_value(fleet, b / 100) for b in beads]
        ax.plot(beads, yb, ls="", marker=mk, ms=4.8 if fleet == "mixed" else 4.4, mfc=pal.fill[key],
                mec=pal.line[key], mew=0.8, zorder=5)
        label_y[fleet] = ys[0]
    for fleet in ["only_A", "only_B", "mixed"]:           # 当前 ρ 下的架次数（C 型与混合相同，不重复标）
        v = D.step_value(fleet, 0.2)
        ax.text(20.35, v + 0.7, f"{v:.0f}", color=pal.line[_STYLE[fleet][0]], fontsize=7, ha="left", va="bottom",
                zorder=6)
    a_end = 100 * st[(st.fleet == "only_A") & ~st.feasible].rho_lo.min()
    ax.plot(a_end, D.step_value("only_A", a_end / 100 - 1e-6), ls="", marker="x", ms=5, mec=pal.line["A"], mew=1.0,
            zorder=5)
    ax.text(a_end, D.step_value("only_A", a_end / 100 - 1e-6) + 1.3, f"ρ > {a_end:.2f}% 时\n只用 A 型不可行",
            fontsize=7, color=pal.line["A"], va="bottom", ha="center", linespacing=1.15)
    ax.text(0.6, label_y["only_A"] + 1.6, "只用 A 型", color=pal.line["A"], fontsize=8, va="bottom")
    ax.text(0.6, label_y["only_B"] + 1.6, "只用 B 型", color=pal.line["B"], fontsize=8, va="bottom")
    ax.text(0.6, label_y["mixed"] + 1.6, "混合机队（推荐）", color=pal.line["ours"], fontsize=8, va="bottom")
    ax.text(0.6, label_y["only_C"] - 1.6, "只用 C 型（与混合机队架次相同）", color=pal.line["C"], fontsize=8, va="top")
    ax.axvline(20, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=2)
    ax.text(20.35, 60.2, "当前 ρ = 20%", fontsize=7.5, color="#555555", va="top")
    ax.annotate(f"首个断点 {first_break:.2f}%", xy=(first_break, 18.4), xytext=(first_break + 1.2, 26.5),
                fontsize=7.5, color="#555555", ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6, shrinkA=2, shrinkB=2, mutation_scale=6,
                                connectionstyle="arc3,rad=0.15"))
    ax.text((lim + 40) / 2, 44, f"整题不可行\nρ > {lim:.2f}%", ha="center", va="center", fontsize=7.5, color="#555555",
            bbox=dict(fc="white", ec="none", pad=1.2), linespacing=1.15, zorder=6)
    ax.set_xlim(0, 40)
    ax.set_ylim(10, 61)
    ax.set_xticks(np.arange(0, 41, 5))
    ax.set_xlabel("返航安全余量 ρ / %")
    ax.set_ylabel("所需架次数")
    P.light_grid(ax, axis="y")
    stats = {"first_break_pct": round(first_break, 2), "infeasible_from_pct": round(lim, 2),
             "only_A_infeasible_from_pct": round(a_end, 2),
             "at_20pct": {f: D.step_value(f, 0.2) for f in _STYLE},
             "segments": st.groupby("fleet").size().to_dict(),
             "mixed_sorties_at": {f"{r}%": D.step_value("mixed", r / 100) for r in (10, 20, 25, 30, 34, 35)}}
    P.save(fig, "q1", "Q1-33_返航余量阶梯图", stats=stats)


def _mix_counts(mix: str) -> dict[str, int]:
    return {g: int(k) for g, k in re.findall(r"([ABC])(\d+)", mix or "")}


def _mixed_segments():
    """混合机队可行区间逐段的机型构成，合并构成相同的相邻区间。返回 [(lo%, hi%, nB, nC, 总架次)]。"""
    st = D.rho_steps()
    segs = []
    for r in st[(st.fleet == "mixed") & st.feasible].itertuples():
        m = _mix_counts(r.mix)
        row = [100 * r.rho_lo, 100 * r.rho_hi, m.get("B", 0), m.get("C", 0), int(r.sorties)]
        if segs and segs[-1][2:] == row[2:]:
            segs[-1][1] = row[1]
        else:
            segs.append(row)
    return segs


def _phases(segs):
    """由数据识别三个阶段的分界：Ⅰ 首个断点起（B 增、C 不变）；Ⅱ 自 B 首次减少起（C 替换 B、总数不变）；
    Ⅲ 自其后总架次再次增加起；终点为整题不可行。"""
    first = segs[0][1]
    t12 = next(s[0] for p, s in zip(segs, segs[1:], strict=False) if s[2] < p[2])
    t23 = next(s[0] for p, s in zip(segs, segs[1:], strict=False) if s[0] > t12 and s[4] > p[4])
    return first, t12, t23, segs[-1][1]


def q1_34():
    """机型构成阶梯面积图：混合机队 B、C 架次数随 ρ 的堆叠阶梯；右栏放大 Ⅲ 阶段（断轴），背景浅带标三个阶段。"""
    segs = _mixed_segments()
    first, t12, t23, lim = _phases(segs)
    cut, right_end = t23 - 0.15, lim + 0.35
    fig, (ax, bx), pal = P.subplots("q1", (160, 88), 1, 2, sharey=True,
                                    gridspec_kw={"width_ratios": [1.75, 1.0], "wspace": 0.03})
    edges = np.array([s[0] for s in segs] + [segs[-1][1]])
    nB = np.array([s[2] for s in segs] + [segs[-1][2]], float)
    nC = np.array([s[3] for s in segs] + [segs[-1][3]], float)
    top = 28.5
    bands = [(first, t12, "Ⅰ", "增派 B 型"), (t12, t23, "Ⅱ", "C 型替换 B 型"), (t23, lim, "Ⅲ", "拆分并加派 B 型")]
    for a in (ax, bx):
        for k, (lo, hi, _, _) in enumerate(bands):
            if k != 1:
                a.axvspan(lo, hi, fc="#F6F4F1", ec="none", zorder=0)
        a.axvspan(lim, 40, fc=pal.fill["band"], ec="none", zorder=0)
        a.axvspan(lim, 40, fc="none", hatch="////", ec=pal.line["infeasible"], lw=0, zorder=0.5, alpha=0.55)
        a.fill_between(edges, 0, nB, step="post", fc=pal.fill["B"], ec="none", zorder=2)
        a.fill_between(edges, nB, nB + nC, step="post", fc=pal.fill["C"], ec="none", zorder=2)
        a.step(edges, nB, where="post", color=pal.line["B"], lw=0.9, zorder=3)
        a.step(edges, nB + nC, where="post", color=pal.line["C"], lw=0.9, zorder=3)
        a.plot([edges[-1], edges[-1]], [0, nB[-1]], color=pal.line["B"], lw=0.9, zorder=3)
        a.plot([edges[-1], edges[-1]], [nB[-1], nB[-1] + nC[-1]], color=pal.line["C"], lw=0.9, zorder=3)
        a.axvline(20, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=4)
        a.set_ylim(0, top + 2.2)
        a.set_yticks(np.arange(0, 26, 5))
        P.light_grid(a, axis="y")
    ax.set_xlim(18, cut)
    bx.set_xlim(cut, right_end)
    for lo, hi, num, txt in bands:                 # 阶段标签放在该阶段在图上可见部分的中间
        a = bx if lo >= cut - 1e-9 else ax
        x0, x1 = a.get_xlim()
        xm = 0.5 * (max(lo, x0) + min(hi, x1))
        a.text(xm, top, num, ha="center", va="bottom", fontsize=8.5, color="#555555")
        a.text(xm, top - 0.35, txt, ha="center", va="top", fontsize=7, color="#6B6B6B")
    ax.set_xticks(np.arange(18, cut, 2))
    bx.set_xticks(np.round(np.arange(np.ceil(cut * 2) / 2, right_end, 0.5), 1))
    ax.set_ylabel("所需架次数")
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0)
    # 断轴记号
    d = dict(transform=ax.transAxes, color=pal.ink, clip_on=False, lw=0.6)
    ax.plot([1 - 0.008, 1 + 0.008], [-0.018, 0.018], **d)
    d["transform"] = bx.transAxes
    bx.plot([-0.014, 0.014], [-0.018, 0.018], **d)
    fig.supxlabel("返航安全余量 ρ / %（右栏为 Ⅲ 阶段放大）", fontsize=9)
    handles = [Patch(fc=pal.fill["B"], ec=pal.line["B"], lw=0.8, label="B 型架次"),
               Patch(fc=pal.fill["C"], ec=pal.line["C"], lw=0.8, label="C 型架次"),
               Patch(fc=pal.fill["band"], ec=pal.line["infeasible"], hatch="////", lw=0, label="整题不可行"),
               Line2D([], [], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), label="当前 ρ = 20%")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4)
    at = {f"{v:.2f}": (int(b), int(c)) for v, b, c in zip(edges[:-1], nB[:-1], nC[:-1], strict=True)}
    stats = {"phase_bounds_pct": [round(first, 2), round(t12, 2), round(t23, 2), round(lim, 2)],
             "segments_BC": at,
             "phase1": {"B": [int(segs[0][2]), int(max(s[2] for s in segs if s[0] < t12))], "C": int(segs[0][3])},
             "phase2_end_BC": [int(s[2]) for s in segs if abs(s[1] - t23) < 1e-6] + [int(s[3]) for s in segs
                                                                                    if abs(s[1] - t23) < 1e-6],
             "max_B": int(max(s[2] for s in segs)), "max_total": int(max(s[4] for s in segs))}
    P.save(fig, "q1", "Q1-34_机型构成阶梯面积图", stats=stats)


def _area_pieces(fleet: str = "mixed"):
    """逐区分段方案，合并"可行性、架次、机型构成"都相同的相邻区间。返回 {区: [(lo%, hi%, 可行, 架次, 构成)]}。"""
    from common import io

    det = io.q1_table("q1_rho_steps_by_area.csv")
    det = det[det.fleet == fleet]
    out = {}
    for a, g in det.groupby("area_id"):
        rows = []
        for r in g.sort_values("rho_lo").itertuples():
            key = (bool(r.feasible), int(r.sorties) if r.feasible else 0, r.mix if r.feasible else "")
            if rows and rows[-1][2:] == list(key):
                rows[-1][1] = 100 * r.rho_hi
            else:
                rows.append([100 * r.rho_lo, 100 * r.rho_hi, *key])
        out[a] = rows
    return out


def q1_35():
    """服务区 × ρ 千层面图：行 = 服务区（由近到远），横轴 = ρ，色块 = 该区所需架次（混合机队），
    白色细线 = 架次不变但机型构成改变的位置，斜线 = 该区不可行。"""
    from matplotlib.patches import Rectangle

    fig, ax, pal = P.figure("q1", (160, 86))
    pieces = _area_pieces("mixed")
    order = D.areas_by_distance()
    kmax = max(p[3] for rows in pieces.values() for p in rows)
    idx = np.linspace(0.14, 0.98, kmax)
    colors = {k: pal.seq[int(round(t * (len(pal.seq) - 1)))] for k, t in zip(range(1, kmax + 1), idx, strict=True)}
    h = 0.84
    first_jump, dead = {}, {}
    for i, a in enumerate(order):
        y = len(order) - 1 - i
        rows = pieces[a]
        for k, (lo, hi, ok, n, _mix) in enumerate(rows):
            if ok:
                ax.add_patch(Rectangle((lo, y - h / 2), hi - lo, h, fc=colors[n], ec="none", zorder=2))
            else:
                ax.add_patch(Rectangle((lo, y - h / 2), hi - lo, h, fc=pal.fill["infeasible"], ec="none", zorder=2))
                ax.add_patch(Rectangle((lo, y - h / 2), hi - lo, h, fc="none", ec=pal.line["infeasible"], lw=0,
                                       hatch="////", zorder=2.1))
                dead.setdefault(a, lo)
            if k and ok and rows[k - 1][2] and rows[k - 1][3] == n:      # 架次不变、构成改变
                ax.plot([lo, lo], [y - h / 2, y + h / 2], color="white", lw=0.9, zorder=3)
            if k and rows[k - 1][2] and (not ok or rows[k - 1][3] != n):
                first_jump.setdefault(a, lo)
    ax.axvline(20, color="#4A4A4A", lw=0.8, ls=(0, (4, 2.5)), zorder=4)
    ax.set_yticks(range(len(order)), order[::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    x0 = 15.0                                      # ρ < 15% 时各区方案均不变，左侧从 15% 起画
    ax.set_xlim(x0, 40)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xticks(np.arange(x0, 41, 5))
    ax.set_xlabel("返航安全余量 ρ / %")
    ax.text(20.3, len(order) - 1, "当前 ρ = 20%", ha="left", va="center", fontsize=7, color="#4A4A4A", zorder=5)
    # 两个关键位置：最先跳变的服务区、最先不可行的服务区
    a1 = min(first_jump, key=first_jump.get)
    a2 = min(dead, key=dead.get)
    for a, x in [(a1, first_jump[a1]), (a2, dead[a2])]:
        y = len(order) - 1 - order.index(a)
        ax.plot(x, y + h / 2 + 0.02, ls="", marker="v", ms=5, mfc=pal.fill["ours"], mec=pal.line["ours"], mew=0.7,
                zorder=6, clip_on=False)
    handles = [Patch(fc=colors[k], ec="none", label=f"{k}") for k in range(1, kmax + 1)]
    handles += [Patch(fc=pal.fill["infeasible"], ec=pal.line["infeasible"], hatch="////", lw=0, label="不可行"),
                Line2D([], [], color="white", lw=2.2, label="构成改变",
                       path_effects=[pe.withStroke(linewidth=3.4, foreground=colors[3])]),
                Line2D([], [], ls="", marker="v", ms=5, mfc=pal.fill["ours"], mec=pal.line["ours"], mew=0.7,
                       label=f"{a1} 最先增加架次 / {a2} 最先不可行")]
    leg = P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=len(handles),
                       handlelength=1.2, columnspacing=0.8, fontsize=7.5, title="该区所需架次", title_fontsize=7.5)
    leg._legend_box.align = "left"
    stats = {"first_jump_pct": {a: round(v, 2) for a, v in sorted(first_jump.items(), key=lambda kv: kv[1])},
             "infeasible_from_pct": {a: round(v, 2) for a, v in sorted(dead.items(), key=lambda kv: kv[1])},
             "never_change_areas": [a for a in order if a not in first_jump], "max_sorties_per_area": int(kmax),
             "no_change_below_pct": round(min(first_jump.values()), 2),
             "first_area": a1, "first_dead_area": a2}
    P.save(fig, "q1", "Q1-35_服务区余量千层面图", stats=stats)


def q1_36():
    """最大安全载荷—余量曲线族 q*(ρ)：C 型 15 区为浅色背景曲线，ρ = 20% 时受能量限制的 5 个 C 型与 S008 的 B 型加粗，
    并在 ρ = 20% 处画切线（弹性）、标出降到一箱饮用水（14 kg）的临界点。"""
    from common import io

    fig, ax, pal = P.figure("q1", (160, 88))
    cur = io.q1_table("q1_qstar_rho_curve.csv")
    el = io.q1_table("q1_elasticity.csv")
    crit = io.q1_table("q1_rho_critical.csv").set_index(["area_id", "type_id"])
    lim = el[~el.capped_by_Q].sort_values("q_star_kg", ascending=False)
    hl = [(r.area_id, r.type_id) for r in lim.itertuples()]
    # 近乎重合的曲线归为一组（ρ = 20% 处载荷相差 < 1.5 kg 的同型曲线），用同一线型
    groups: list[list[tuple[str, str]]] = []
    for a, t in hl:
        q = float(lim[(lim.area_id == a) & (lim.type_id == t)].q_star_kg.iloc[0])
        for g in groups:
            a0, t0 = g[0]
            q0 = float(lim[(lim.area_id == a0) & (lim.type_id == t0)].q_star_kg.iloc[0])
            if t0 == t and abs(q0 - q) < 1.5:
                g.append((a, t))
                break
        else:
            groups.append([(a, t)])
    styles = ["-", (0, (5, 2)), (0, (1.2, 1.3)), (0, (6, 1.6, 1.2, 1.6))]
    for a in D.areas_by_distance():                       # 背景：其余 C 型曲线
        if (a, "C") in hl:
            continue
        c = cur[(cur.area_id == a) & (cur.type_id == "C")]
        ax.plot(100 * c.rho, c.q_star_kg, color=pal.fill["C"], lw=0.7, alpha=0.75, zorder=2)
    ax.axhline(14, color=pal.ref, lw=0.7, ls=(0, (1.5, 1.5)), zorder=1.5)
    ax.axvline(20, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1.5)
    handles, labels = [], []
    k_style = {"C": 0, "B": 0}
    for g in groups:
        t = g[0][1]
        ls = styles[k_style[t] % len(styles)]
        k_style[t] += 1
        for a, _ in g:
            c = cur[(cur.area_id == a) & (cur.type_id == t)]
            ax.plot(100 * c.rho, c.q_star_kg, color=pal.line[t], lw=1.3, ls=ls, zorder=3)
            r = lim[(lim.area_id == a) & (lim.type_id == t)].iloc[0]
            slope = r.dq_drho_kg_per_pct
            xs = np.array([16.5, 23.5])
            ax.plot(xs, r.q_star_kg + slope * (xs - 20), color="#3A3A3A", lw=0.8, zorder=4, solid_capstyle="round")
            ax.plot(20, r.q_star_kg, ls="", marker=pal.extra["markers"][t], ms=4.6, mfc=pal.fill[t], mec=pal.line[t],
                    mew=0.8, zorder=5)
            x14 = 100 * crit.loc[(a, t), "rho_14kg"]
            ax.plot(x14, 14, ls="", marker="o", ms=3.6, mfc="white", mec=pal.line[t], mew=0.8, zorder=5)
        names = "、".join(a for a, _ in g)
        handles.append(Line2D([], [], color=pal.line[t], lw=1.3, ls=ls))
        labels.append(f"{t} 型 {names}")
    handles += [Line2D([], [], color=pal.fill["C"], lw=0.7), Line2D([], [], color="#3A3A3A", lw=0.8),
                Line2D([], [], ls="", marker="o", ms=3.6, mfc="white", mec="#6B6B6B", mew=0.8),
                Line2D([], [], color=pal.ref, lw=0.7, ls=(0, (1.5, 1.5)))]
    # 同一服务区两型同时降到 14 kg 的点即整题可行上限（数据中为 S008）
    x14 = {(a, t): 100 * crit.loc[(a, t), "rho_14kg"] for a, t in hl}
    pair = next(((a, x14[(a, "B")], x14[(a, "C")]) for a, _ in hl if (a, "B") in x14 and (a, "C") in x14), None)
    if pair is not None:
        a, xb, xc = pair
        ax.annotate(f"{a} 两型同在 {min(xb, xc):.2f}% 降到 14 kg\n一箱水也运不了 → 整题不可行",
                    xy=(min(xb, xc), 14), xytext=(min(xb, xc) - 1.2, 5.0), ha="right", va="center", fontsize=7.5,
                    color="#555555", linespacing=1.2,
                    arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6, shrinkA=2, shrinkB=3,
                                    mutation_scale=6, connectionstyle="arc3,rad=-0.2"))
    labels += ["C 型 其余服务区", "ρ = 20% 处切线", "降到 14 kg 的临界点", "一箱饮用水 14 kg"]
    P.legend_top(ax, handles=handles, labels=labels, ncol=4, center=True, fontsize=7.5, columnspacing=1.0,
                 handlelength=1.9)
    ax.set_xlim(0, 45)
    ax.set_ylim(0, 84)
    ax.set_xticks(np.arange(0, 46, 5))
    ax.set_yticks(np.arange(0, 81, 20))
    ax.set_xlabel("返航安全余量 ρ / %")
    ax.set_ylabel("最大安全载荷 q* / kg")
    P.light_grid(ax, axis="y")
    stats = {"limited_at_20pct": {f"{a}-{t}": {"q_star_kg": round(float(r.q_star_kg), 2),
                                               "dq_drho_kg_per_pct": round(float(r.dq_drho_kg_per_pct), 3),
                                               "rho_14kg_pct": round(100 * crit.loc[(a, t), "rho_14kg"], 2),
                                               "rho_empty_pct": round(100 * crit.loc[(a, t), "rho_empty"], 2)}
                                  for a, t, r in ((r.area_id, r.type_id, r) for r in lim.itertuples())},
             "groups": [[f"{a}-{t}" for a, t in g] for g in groups],
             "same_area_both_types_14kg_pct": None if pair is None else
             {"area": pair[0], "B": round(pair[1], 4), "C": round(pair[2], 4)}}
    P.save(fig, "q1", "Q1-36_最大安全载荷余量曲线族", stats=stats)


def q1_37():
    """临界余量刻度尺：每区三行（A/B/C），线段从满载临界 ρ_full（实心）到空载临界 ρ_empty（空心），
    竖刻线为只装一箱饮用水（14 kg）的临界；行按 C 型满载临界由小到大排列（越靠上越紧）。"""
    from common import io

    crit = io.q1_table("q1_rho_critical.csv")
    cc = crit[crit.type_id == "C"].sort_values("rho_full")
    order = cc.area_id.tolist()
    fig, ax, pal = P.figure("q1", (160, 128))
    off = {"A": 0.27, "B": 0.0, "C": -0.27}
    mk = pal.extra["markers"]
    for i, a in enumerate(order):
        y0 = len(order) - 1 - i
        if i % 2 == 0:
            ax.axhspan(y0 - 0.46, y0 + 0.46, fc="#F7F5F2", ec="none", zorder=0)
        for t in D.TYPES:
            r = crit[(crit.area_id == a) & (crit.type_id == t)].iloc[0]
            y = y0 + off[t]
            xf, x14, xe = 100 * r.rho_full, 100 * r.rho_14kg, 100 * r.rho_empty
            ax.plot([xf, xe], [y, y], color=pal.line[t], lw=1.1, zorder=2, solid_capstyle="butt")
            ax.plot([x14, x14], [y - 0.11, y + 0.11], color=pal.line[t], lw=1.1, zorder=3)
            ax.plot(xf, y, ls="", marker=mk[t], ms=3.8, mfc=pal.line[t], mec=pal.line[t], mew=0.6, zorder=4)
            ax.plot(xe, y, ls="", marker=mk[t], ms=3.8, mfc="white", mec=pal.line[t], mew=0.8, zorder=4)
    ax.axvline(20, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    ax.set_yticks(range(len(order)), order[::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(order) - 0.4)
    xmin = min(-2.0, 100 * crit.rho_full.min() - 1.5)
    ax.set_xlim(xmin, 80)
    ax.set_xticks(np.arange(0, 81, 10))
    ax.spines["bottom"].set_bounds(0, 80)
    ax.set_xlabel("临界返航安全余量 / %")
    P.light_grid(ax, axis="x")
    handles = [Line2D([], [], color=pal.line[t], lw=1.1, marker=mk[t], ms=3.8, mfc=pal.line[t], mec=pal.line[t],
                      label=f"{t} 型") for t in D.TYPES]
    grey = "#5A5A5A"
    handles += [Line2D([], [], ls="", marker="o", ms=3.8, mfc=grey, mec=grey, label="满载临界（以下可满载）"),
                Line2D([], [], ls="", marker="|", ms=6, mec=grey, mew=1.1, label="一箱饮用水 14 kg 临界"),
                Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec=grey, mew=0.8, label="空载临界（以上到不了）"),
                Line2D([], [], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), label="当前 ρ = 20%")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True, fontsize=7.5,
                 columnspacing=1.2)
    below = crit[crit.rho_full < 0.2]
    stats = {"order": order,
             "full_load_limited_at_20pct": [f"{r.area_id}-{r.type_id}" for r in below.itertuples()],
             "min_rho_14kg": {f"{r.area_id}-{r.type_id}": round(100 * r.rho_14kg, 2)
                              for r in crit.nsmallest(4, "rho_14kg").itertuples()},
             "min_rho_empty": {f"{r.area_id}-{r.type_id}": round(100 * r.rho_empty, 2)
                               for r in crit.nsmallest(4, "rho_empty").itertuples()},
             "negative_rho_full": {f"{r.area_id}-{r.type_id}": round(100 * r.rho_full, 2)
                                   for r in crit[crit.rho_full < 0].itertuples()},
             "range_pct": [round(100 * crit.rho_full.min(), 2), round(100 * crit.rho_empty.max(), 2)]}
    P.save(fig, "q1", "Q1-37_临界余量刻度尺", stats=stats)


# 蒲福风级（m/s，各级下界）：2 级 1.6、3 级 3.4、4 级 5.5、5 级 8.0、6 级 10.8、7 级 13.9
BEAUFORT = [(2, 1.6), (3, 3.4), (4, 5.5), (5, 8.0), (6, 10.8), (7, 13.9), (8, 17.2)]


def q1_38():
    """抗风极坐标包线（仿舰载直升机 SHOL 图）：角度 = 风的来向相对去程航迹，半径 = 可承受的最大稳定风速。
    包线左右对称，右半圆画 C 型架次、左半圆画 B 型架次；金色区域为全部架次都能安全往返的风况；环带为蒲福风级。"""
    from q1 import calc_reserve as CR

    env = CR.wind_envelope(1.0)
    fig, ax, pal = P.figure("q1", (160, 112), projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    rmax = 15.0
    # 蒲福风级环带（交替浅底）
    ring = np.linspace(0, 2 * np.pi, 361)
    for k, (_lv, lo) in enumerate(BEAUFORT[:-1]):
        hi = BEAUFORT[k + 1][1]
        if k % 2 == 0 and lo < rmax:
            ax.fill_between(ring, lo, min(hi, rmax), fc="#F3F1ED", ec="none", zorder=0)
    th = np.radians(np.arange(0, 361, 1.0))
    wide = env.pivot(index="theta_deg", columns="sortie_id", values="w_max_ms")
    wide.loc[360.0] = wide.loc[0.0]
    types = env.drop_duplicates("sortie_id").set_index("sortie_id").type_id
    plan_env = wide.min(axis=1).values
    worst = wide.min(axis=0).idxmin()
    ax.fill(th, plan_env, fc=pal.fill["ours"], ec="none", alpha=0.45, zorder=2)
    ax.plot(th, plan_env, color=pal.line["ours"], lw=1.2, zorder=4)
    half = np.arange(0, 181, 1.0)
    for sid, t in types.items():
        if sid == worst:                            # 最紧架次即金色包线的边界，不再重复画
            continue
        r = wide.loc[half, sid].values
        ang = np.radians(half) if t == "C" else np.radians(360 - half)
        ax.plot(ang, r, color=pal.line[t], lw=0.8, alpha=0.85, zorder=3)
    ax.plot([0, 0], [0, rmax], color="#A39B90", lw=0.7, zorder=1.5)          # 左右两半的分界
    ax.plot([np.pi, np.pi], [0, rmax], color="#A39B90", lw=0.7, zorder=1.5)
    ax.set_ylim(0, rmax)
    ax.set_yticks([lo for _, lo in BEAUFORT if lo < rmax])
    ax.set_yticklabels([])
    ax.grid(color="#D9D5CE", lw=0.5)
    ax.set_thetagrids([0, 45, 90, 135, 180, 225, 270, 315],
                      ["去程逆风", "45°", "侧风", "135°", "去程顺风", "225°", "侧风", "315°"], fontsize=7.5)
    ax.spines["polar"].set_color("#BDB7AD")
    ax.spines["polar"].set_linewidth(0.6)
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    # 风速刻度沿 157.5° 方向，风级名称沿 202.5° 方向（左右对称地放在下方两侧）
    for k, (lv, lo) in enumerate(BEAUFORT[:-1]):
        if lo >= rmax:
            continue
        hi = min(BEAUFORT[k + 1][1], rmax)
        ax.text(np.radians(157.5), lo, f"{lo:g}", ha="center", va="center", fontsize=6.8, color="#5A5A5A",
                zorder=6, path_effects=halo)
        ax.text(np.radians(202.5), 0.5 * (lo + hi), f"{lv}级", ha="center", va="center", fontsize=6.8,
                color="#8A8277", zorder=6, path_effects=halo)
    ax.text(np.radians(160), rmax * 1.15, "风速 / (m/s)", fontsize=7, color="#5A5A5A", ha="center", va="center")
    handles = [Line2D([], [], color=pal.line["C"], lw=0.8, label="C 型架次（右半圆）"),
               Line2D([], [], color=pal.line["B"], lw=0.8, label="B 型架次（左半圆）"),
               Patch(fc=pal.fill["ours"], alpha=0.45, ec=pal.line["ours"], lw=1.0,
                     label=f"全部架次都能安全往返\n（边界即最紧架次 {worst.replace('Q1-', '')}）"),
               Patch(fc="#F3F1ED", ec="#D9D5CE", lw=0.5, label="蒲福风级分带")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.12, 0.5), fontsize=7.5, borderaxespad=0,
              labelspacing=0.9)
    head = wide.loc[0.0]
    stats = {"worst_sortie": worst, "plan_envelope_ms": {"head_out_0deg": round(float(plan_env[0]), 3),
                                                        "cross_90deg": round(float(plan_env[90]), 3),
                                                        "tail_out_180deg": round(float(plan_env[180]), 3)},
             "min_over_theta_all_at_0deg": bool((wide.idxmin(axis=0) == 0.0).all()),
             "head_out_range_ms": [round(float(head.min()), 3), round(float(head.max()), 3)],
             "max_cross_ms": round(float(wide.loc[90.0].max()), 3),
             "worst_is_min_everywhere": bool((wide.idxmin(axis=1) == worst).all())}
    P.save(fig, "q1", "Q1-38_抗风极坐标包线", stats=stats)


def _beaufort_bands(ax, xmax, color="#F3F1ED"):
    """竖直的蒲福风级分带（交替浅底）与顶部风级刻度。"""
    for k, (_lv, lo) in enumerate(BEAUFORT[:-1]):
        hi = BEAUFORT[k + 1][1]
        if lo >= xmax:
            break
        if k % 2 == 0:
            ax.axvspan(lo, min(hi, xmax), fc=color, ec="none", zorder=0)
    top = ax.secondary_xaxis("top")
    cen = [(0.5 * (lo + min(BEAUFORT[k + 1][1], xmax)), lv) for k, (lv, lo) in enumerate(BEAUFORT[:-1]) if lo < xmax]
    top.set_xticks([c for c, _ in cen], [f"{lv}级" for _, lv in cen])
    top.tick_params(length=0, labelsize=7.5, colors="#8A8277")
    top.spines["top"].set_visible(False)
    return top


def q1_39():
    """各架次抗风能力棒棒糖图：按可承受的最大稳定风速（最不利风向）由小到大排列，机型分色分标记，背景为蒲福风级分带。"""
    from common import io

    w = io.q1_table("q1_robust_wind.csv").sort_values("w_max_ms").reset_index(drop=True)
    fig, ax, pal = P.figure("q1", (160, 100))
    xmax = 15.0
    _beaufort_bands(ax, xmax)
    mk = pal.extra["markers"]
    n = len(w)
    for i, r in w.iterrows():
        y = n - 1 - i
        ax.plot([0, r.w_max_ms], [y, y], color=pal.line[r.type_id], lw=1.0, zorder=2)
        ax.plot(r.w_max_ms, y, ls="", marker=mk[r.type_id], ms=4.8, mfc=pal.fill[r.type_id], mec=pal.line[r.type_id],
                mew=0.8, zorder=3)
    ax.set_yticks(range(n), [s.replace("Q1-", "") for s in w.sortie_id[::-1]])
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xticks([0] + [lo for _, lo in BEAUFORT if lo < xmax] + [xmax])
    ax.set_xticklabels([f"{v:g}" for v in [0] + [lo for _, lo in BEAUFORT if lo < xmax] + [xmax]])
    ax.set_xlabel("可承受的最大稳定风速（最不利风向：去程逆风）/ (m/s)")
    first = w.iloc[0]
    ax.annotate(f"方案整体只能承受 {first.w_max_ms:.2f} m/s 的去程逆风（{first.beaufort.replace('<3级', '2级')}）",
                xy=(first.w_max_ms, n - 1), xytext=(first.w_max_ms + 1.2, n - 1), ha="left", va="center",
                fontsize=7.5, color="#555555",
                arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6, shrinkA=1, shrinkB=4, mutation_scale=6))
    handles = [Line2D([], [], color=pal.line[t], lw=1.0, marker=mk[t], ms=4.8, mfc=pal.fill[t], mec=pal.line[t],
                      label=f"{t} 型架次") for t in ("B", "C")]
    handles += [Patch(fc="#F3F1ED", ec="none", label="蒲福风级分带（顶部为级别）")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, pad=0.07)
    lv = w.beaufort.replace("<3级", "2级").value_counts().to_dict()
    stats = {"min": {"sortie": first.sortie_id, "w_ms": round(float(first.w_max_ms), 3)},
             "max": {"sortie": w.iloc[-1].sortie_id, "w_ms": round(float(w.iloc[-1].w_max_ms), 3)},
             "level_counts": lv, "binding_direction_all_head_out":
             bool((w.w_max_ms == w[["w_head_out_ms", "w_head_back_ms", "w_cross_ms"]].min(axis=1)).all()
                  and (w.w_head_out_ms <= w.w_head_back_ms).all()),
             "median_ms": round(float(w.w_max_ms.median()), 2)}
    P.save(fig, "q1", "Q1-39_各架次抗风能力棒棒糖图", stats=stats)


def q1_40():
    """能耗裕度条带图：各架次可承受的能耗相对偏差 δ_i = (1−ρ)E/E_i − 1（对数横轴，由小到大），最小值即方案鲁棒半径；
    顶轴换算为等效返航余量阈值 1 − (1−ρ)/(1+δ)（恰等于该架次的返航 SOC）；虚线为能耗变异系数 cv 在 95% 置信水平下
    要求的偏差 z·cv。"""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    from scipy.stats import norm

    from common import io

    rows = D.plan_rows("mixed_lex")
    E = D.types().energy_kwh
    rho = float(D.types().return_soc_min.iloc[0])
    rows = rows.assign(delta=lambda d: 100 * ((1 - rho) * d.type.map(E) / d.energy - 1)).sort_values("delta")
    rows = rows.reset_index(drop=True)
    n = len(rows)
    fig, ax, pal = P.figure("q1", (160, 100))
    ax.set_xscale("log")
    x0, x1 = 2.0, 300.0
    mk = pal.extra["markers"]
    for i, r in rows.iterrows():
        y = n - 1 - i
        ax.plot([x0, r.delta], [y, y], color=pal.line[r.type], lw=1.0, zorder=2)
        ax.plot(r.delta, y, ls="", marker=mk[r.type], ms=4.8, mfc=pal.fill[r.type], mec=pal.line[r.type], mew=0.8,
                zorder=3)
    dstar = float(rows.delta.iloc[0])
    ax.axvline(dstar, color=pal.line["ours"], lw=0.9, ls=(0, (4, 2.5)), zorder=1.5)
    ax.text(dstar * 1.06, n - 1.0, f"方案鲁棒半径 δ* = {dstar:.2f}%（由 {rows.sortie.iloc[0].replace('Q1-', '')} 决定）",
            ha="left", va="center", fontsize=7.5, color=pal.line["ours"])
    cvs = io.q1_table("q1_robust_chance.csv").cv.unique()
    z95 = float(norm.ppf(0.95))
    for cv in cvs:
        d = 100 * z95 * cv
        ax.axvline(d, color=pal.ref, lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
        ax.text(d, -1.05, f"{100 * cv:g}%", ha="center", va="top", fontsize=6.8, color="#7A7A7A")
    ax.text(x0 * 1.02, -1.05, "cv =", ha="left", va="top", fontsize=6.8, color="#7A7A7A")
    ax.set_xlim(x0, x1)
    ax.set_ylim(-1.6, n - 0.4)
    ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50, 100, 200]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("可承受的能耗相对偏差 δ / %（对数轴）")
    ax.set_yticks(range(n), [s.replace("Q1-", "") for s in rows.sortie[::-1]])
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    fwd = lambda x: 100 * (1 - (1 - rho) / (1 + np.asarray(x) / 100))          # noqa: E731
    inv = lambda y: 100 * ((1 - rho) / (1 - np.asarray(y) / 100) - 1)          # noqa: E731
    top = ax.secondary_xaxis("top", functions=(fwd, inv))
    top.xaxis.set_major_locator(FixedLocator([22, 25, 30, 40, 50, 60, 70]))
    top.xaxis.set_minor_locator(NullLocator())
    top.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    top.set_xlabel("等效返航余量阈值 / %（即该架次返航 SOC）", fontsize=8.5, color="#555555")
    top.tick_params(labelsize=7.5, colors="#555555")
    P.light_grid(ax, axis="x")
    handles = [Line2D([], [], color=pal.line[t], lw=1.0, marker=mk[t], ms=4.8, mfc=pal.fill[t], mec=pal.line[t],
                      label=f"{t} 型架次") for t in ("B", "C")]
    handles += [Line2D([], [], color=pal.ref, lw=0.7, ls=(0, (1.5, 1.5)), label="95% 置信下 cv 对应的偏差 z·cv")]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 0.97), fontsize=7.5, framealpha=1.0)
    stats = {"delta_star_pct": round(dstar, 3), "binding_sortie": rows.sortie.iloc[0],
             "delta_pct": {r.sortie: round(float(r.delta), 2) for r in rows.itertuples()},
             "z95_cv_pct": {f"{100 * cv:g}%": round(100 * z95 * cv, 2) for cv in cvs},
             "sorties_below_z95cv": {f"{100 * cv:g}%": int((rows.delta < 100 * z95 * cv).sum()) for cv in cvs},
             "rho_eff_at_delta_star_pct": round(float(fwd(dstar)), 3)}
    P.save(fig, "q1", "Q1-40_能耗裕度条带图", stats=stats)


def q1_41():
    """机会约束相图：横轴能耗变异系数 cv，纵轴置信水平 1−α（概率刻度），颜色为保证 P(不越限) ≥ 1−α 时所需架次。
    等效余量 ρ_eff = 1 − (1−ρ)/(1 + z_{1−α}·cv)，各区边界是 z·cv = 常数 的双曲线；白点为结果表中的 12 个情景。"""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from scipy.ndimage import distance_transform_edt
    from scipy.stats import norm

    from common import io

    rho = float(D.types().return_soc_min.iloc[0])
    st = D.rho_steps()
    mx = st[(st.fleet == "mixed")]
    lim = float(mx[~mx.feasible].rho_lo.min())
    cv = np.linspace(0.0, 0.10, 500)
    conf = np.array([0.80, 0.999])
    z = np.linspace(norm.ppf(conf[0]), norm.ppf(conf[1]), 400)
    CV, Z = np.meshgrid(cv, z)
    reff = 1 - (1 - rho) / (1 + Z * CV)
    feas = mx[mx.feasible]
    hi, n = feas.rho_hi.values, feas.sorties.values
    k = np.searchsorted(hi, reff.ravel(), side="left").reshape(reff.shape)
    field = np.where(reff <= lim + 1e-12, n[np.minimum(k, len(n) - 1)], np.nan)
    # 分级：18（原方案仍可行）、19、20、21–25、不可行
    lev = np.where(np.isnan(field), 4, np.select([field <= 18, field <= 19, field <= 20], [0, 1, 2], 3))
    fig, ax, pal = P.figure("q1", (160, 90))
    seq = pal.seq
    cols = ["#FDE7A3", seq[70], seq[140], seq[215], pal.fill["infeasible"]]
    cmap = ListedColormap(cols)
    ax.contourf(CV * 100, Z, lev, levels=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap=cmap,
                norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], 5), zorder=1)
    ax.contourf(CV * 100, Z, lev, levels=[3.5, 4.5], colors="none", hatches=["////"], zorder=1.1)
    # 精确边界：z·cv = δ_k，δ_k = (1−ρ)/(1−ρ_k) − 1（ρ_k 为架次变化的断点）
    breaks = [float(r.rho_lo) for p_, r in zip(feas.itertuples(), feas.iloc[1:].itertuples(), strict=False)
              if r.sorties != p_.sorties] + [lim]
    zz = np.linspace(z.min(), z.max(), 200)
    deltas = [(1 - rho) / (1 - b) - 1 for b in breaks]
    for d in deltas:
        ax.plot(100 * d / zz, zz, color="white", lw=0.8, zorder=2)
    ax.plot(100 * deltas[0] / zz, zz, color=pal.line["ours"], lw=1.1, zorder=2.1)
    # 结果表中的 12 个情景
    ch = io.q1_table("q1_robust_chance.csv")
    ax.plot(100 * ch.cv, norm.ppf(1 - ch.alpha), ls="", marker="o", ms=4.2, mfc="white", mec="#3A3A3A", mew=0.7,
            zorder=4)
    # 区内标注：放在距区边界最远的格点处
    names = {0: "18 架次\n原方案仍可行", 1: "19 架次", 2: "20 架次", 3: "21–25 架次", 4: "不可行"}
    px_x, px_y = (cv[1] - cv[0]) * 100 / 10.0, (z[1] - z[0]) / (z[-1] - z[0])      # 归一化像素尺度
    zn = (Z - z.min()) / (z.max() - z.min())
    xn = CV / cv.max()
    blocked = np.zeros_like(lev, bool)                    # 情景点周围不放文字
    for c_, a_ in zip(ch.cv, ch.alpha, strict=True):
        zn0 = (norm.ppf(1 - a_) - z.min()) / (z.max() - z.min())
        blocked |= ((xn - c_ / cv.max()) / 0.06) ** 2 + ((zn - zn0) / 0.09) ** 2 < 1
    for v, txt in names.items():
        mask = (lev == v) & ~blocked
        if not mask.any():
            continue
        if v == 3:                                # 21–25 是一条窄带：在带左侧的 20 架次区里用引线标注
            ys, xs = np.nonzero(lev == 3)
            row = np.argmin(np.abs(z - 2.95))
            xs_row = xs[ys == row]
            xa, ya = 100 * cv[int(np.median(xs_row))], z[row]
            ax.annotate(txt, xy=(xa, ya), xytext=(xa - 2.2, ya), ha="center", va="center", fontsize=7.5,
                        color="#3A3A3A", bbox=dict(fc="white", ec="none", pad=1.0),
                        arrowprops=dict(arrowstyle="-", color="#3A3A3A", lw=0.6, shrinkA=0, shrinkB=0), zorder=6)
            continue
        # 外圈补一圈 False：到坐标区边缘的距离也算，标注不会贴边
        dist = distance_transform_edt(np.pad(mask, 1), sampling=(px_y, px_x))[1:-1, 1:-1]
        iy, ix = np.unravel_index(np.argmax(dist), dist.shape)
        ax.text(100 * cv[ix], z[iy], txt, ha="center", va="center", fontsize=7.5 if v else 8,
                color="white" if v in (2, 3) else "#3A3A3A", linespacing=1.15, zorder=5,
                bbox=dict(fc="white", ec="none", pad=1.0) if v == 4 else None)
    ticks = [0.80, 0.90, 0.95, 0.99, 0.999]
    ax.set_yticks(norm.ppf(ticks), [f"{100 * t:g}%" for t in ticks])
    ax.set_ylim(z.min(), z.max())
    ax.set_xlim(0, 10)
    ax.set_xlabel("能耗变异系数 cv / %")
    ax.set_ylabel("置信水平 1 − α（概率刻度）")
    handles = [Line2D([], [], color=pal.line["ours"], lw=1.1, label=f"z·cv = δ* = {100 * deltas[0]:.2f}%"),
               Line2D([], [], color="#BDBDBD", lw=0.8, label="架次跳变边界（z·cv = 常数）"),
               Line2D([], [], ls="", marker="o", ms=4.2, mfc="white", mec="#3A3A3A", mew=0.7, label="结果表中的 12 个情景"),
               Patch(fc=pal.fill["infeasible"], ec=pal.line["infeasible"], hatch="////", lw=0, label="整题不可行")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True, fontsize=7.5)
    tab = {f"cv{100 * r.cv:g}%_conf{100 * (1 - r.alpha):g}%": int(r.sorties) for r in ch.itertuples()}
    stats = {"delta_bounds_pct": [round(100 * d, 3) for d in deltas], "rho_breaks_pct": [round(100 * b, 3) for b in breaks],
             "table_points": tab, "plan_feasible_points": int(ch.plan_feasible.sum())}
    P.save(fig, "q1", "Q1-41_机会约束相图", stats=stats)


# 刻度标签不用 mathtext：mathtext 串里的中文会落到数学字体上而缺字，这里用 Unicode 希腊字母与普通字母
_PARAM_TEX = {"rho": "返航安全余量 ρ", "eta": "爬升效率 η", "L0": "空载等效航程 L0", "LF": "满载等效航程 LF",
              "m0": "空载质量 m0", "clear": "巡航净空 50 m"}


def q1_42():
    """龙卷风图：逐个参数乘以 (1 ± 10%)（深色）与 (1 ± 20%)（浅色）后重解推荐口径，横轴为总能耗相对基准的变化；
    架次数变化直接标在条端。按 ±10% 下的最大影响排序。"""
    from q1 import calc_reserve as CR

    tor = CR.tornado((0.10, 0.20))
    base = tor[tor.param == "base"].iloc[0]
    tor = tor[tor.param != "base"].assign(de=lambda d: 100 * (d.energy_kwh / base.energy_kwh - 1))
    rank = (tor[tor.frac == 0.10].groupby("param").de.apply(lambda v: v.abs().max())
            .sort_values(ascending=True))
    order = rank.index.tolist()                        # 自下而上：影响由小到大
    fig, ax, pal = P.figure("q1", (160, 82))
    h10, h20 = 0.46, 0.72
    for y, prm in enumerate(order):
        sub = tor[tor.param == prm]
        for r in sub.itertuples():
            key = "neg" if r.factor < 1 else "pos"
            if r.frac == 0.20:
                ax.barh(y, r.de, h20, color=pal.fill[key], alpha=0.42, ec="none", zorder=2)
            else:
                ax.barh(y, r.de, h10, color=pal.fill[key], ec=pal.line[key], lw=0.6, zorder=3)
            if r.sorties != base.sorties:
                x = r.de
                ax.text(x + (0.6 if x >= 0 else -0.6), y + (0.0 if r.frac == 0.10 else 0.26), f"{r.sorties:.0f} 架次",
                        ha="left" if x >= 0 else "right", va="center", fontsize=7,
                        color=pal.line[key], zorder=5)
        if sub[sub.frac == 0.10].de.abs().max() < 1e-9:
            ax.text(-0.6, y, "±10% 时方案不变", ha="right", va="center", fontsize=7, color="#6B6B6B", zorder=5)
    ax.axvline(0, color=pal.ink, lw=0.7, zorder=4)
    ax.set_yticks(range(len(order)), [_PARAM_TEX[p] for p in order])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    lo = min(tor.de.min(), -1) * 1.15
    hi = max(tor.de.max(), 1) * 1.15
    ax.set_xlim(lo - 3, hi + 3)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(f"总能耗相对基准（{base.energy_kwh:.2f} kWh、{base.sorties:.0f} 架次）的变化 / %")
    P.light_grid(ax, axis="x")
    handles = [Patch(fc=pal.fill["neg"], ec=pal.line["neg"], lw=0.6, label="参数 −10%"),
               Patch(fc=pal.fill["pos"], ec=pal.line["pos"], lw=0.6, label="参数 +10%"),
               Patch(fc=pal.fill["neg"], alpha=0.42, ec="none", label="参数 −20%"),
               Patch(fc=pal.fill["pos"], alpha=0.42, ec="none", label="参数 +20%")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4)
    stats = {"base": {"sorties": int(base.sorties), "energy_kwh": round(float(base.energy_kwh), 4)},
             "order_top_to_bottom": order[::-1],
             "variants": {f"{r.param}{'-' if r.factor < 1 else '+'}{100 * r.frac:g}%":
                          {"sorties": int(r.sorties), "dE_pct": round(float(r.de), 2), "mix": r.mix}
                          for r in tor.itertuples()}}
    P.save(fig, "q1", "Q1-42_参数敏感性龙卷风图", stats=stats)


FIGS = [("Q1-33", q1_33), ("Q1-34", q1_34), ("Q1-35", q1_35), ("Q1-36", q1_36), ("Q1-37", q1_37),
        ("Q1-38", q1_38), ("Q1-39", q1_39), ("Q1-40", q1_40), ("Q1-41", q1_41), ("Q1-42", q1_42)]
