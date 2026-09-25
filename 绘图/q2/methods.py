"""问题二 F 组：算法与验证（Q2-27 ~ Q2-34）。

方法配色（见 draw_b.METHOD）：ALNS = 暖灰 ⬢；列生成 / 价格与分支 = 玫瑰 ⬟；ALNS ↔ CP-SAT 迭代 = 金黄 ◆；下界 = 深色虚线。
Q2-32 ~ Q2-34 用 calc_b.alns_traces()：按正式配置重跑 8 个种子并逐次迭代记账（结果与 q2_alns_runs.csv 逐项一致）。
口径：CP-SAT 只在候选池内精确；全局最优性用列生成 LP 下界衡量；下界是 LP 松弛。
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, NullFormatter

from common import plot as P
from q2 import calc_b as K
from q2 import data as D
from q2.draw_b import INK, LB_COLOR, LB_LS, SUB, handle, mk, mstyle, num, thousands


def _hist():
    return D.table("q2_matheuristic_history.csv")


def _runs():
    return D.table("q2_alns_runs.csv")


def _pb():
    return D.table("bounds/price_and_branch.csv").set_index("variant")


# ---------------------------------------------------------------------------
# Q2-27 上下界间隙漏斗
# ---------------------------------------------------------------------------
def q2_27():
    """同一把尺上的交叉验证：纵轴为完成时间；自左向右为 LP 下界、ALNS 16 次运行、价格与分支（整数组批 → 排程）、
    CP-SAT 三轮重组。浅底为 LP 下界与当前最好可行解之间的间隙，格内为相对间隙。"""
    fig, ax, pal = P.figure("q2", (160, 88))
    lb = K.lp_value("c_makespan")
    runs, mh, pb = _runs(), _hist(), _pb()
    cp = mh[mh.method.str.startswith("CP-SAT")].sort_values("round")
    fa, ea, ma = mstyle("alns", pal)
    fp, ep, mp = mstyle("pb", pal)
    fo, eo, mo = mstyle("cpsat", pal)
    xs = {"lb": 0, "alns": 1, "pb": 2}
    for i, r in enumerate(cp.itertuples()):
        xs[f"r{r.round}"] = 3 + i
    # 最好可行解（上界）随方法推进的阶梯
    ub = [("alns", float(runs[runs.start == "construct"].makespan_s.min())),
          ("pb", min(float(runs[runs.start == "construct"].makespan_s.min()), float(pb.loc["pb_makespan", "makespan_s"])))]
    for r in cp.itertuples():
        ub.append((f"r{r.round}", min(ub[-1][1], float(r.makespan_s))))
    ux = np.array([xs[k] for k, _ in ub], float)
    uy = np.array([v for _, v in ub])
    ax.fill_between(np.r_[ux - 0.5, ux[-1] + 0.5], lb, np.r_[uy, uy[-1]], step="post", fc=pal.fill["band"], ec="none",
                    zorder=0.5)
    ax.step(np.r_[ux - 0.5, ux[-1] + 0.5], np.r_[uy, uy[-1]], where="post", color=pal.line["ours"], lw=1.0,
            ls=(0, (3, 1.6)), zorder=2)
    ax.axhline(lb, color=LB_COLOR, lw=1.1, ls=LB_LS, zorder=2)
    ax.plot([-0.28, 0.28], [lb, lb], color=LB_COLOR, lw=3.2, solid_capstyle="butt", zorder=3)
    ax.text(0, lb + 40, f"{lb:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    for x, v in zip(ux, uy, strict=True):                  # 相对间隙（价格与分支一列让出右侧给排程箭头）
        xt = x - 0.26 if x == xs["pb"] else x
        ax.text(xt, (lb + v) / 2 - 6, f"{100 * (v - lb) / v:.2f}%",
                ha="center", va="center", fontsize=7.5, color="#A0757A", zorder=4)
    # ALNS：16 次运行（实心 = 从构造解出发，空心 = 从 CP-SAT 解出发、用于扩充候选池）
    rng = np.random.default_rng(5)
    fa = "#B8B1A6"                                         # 实心用中灰，与空心拉开
    for start, fc in (("construct", fa), ("given", "white")):
        v = runs[runs.start == start].makespan_s.to_numpy()
        jx = xs["alns"] + (-0.12 if start == "construct" else 0.12) + rng.uniform(-0.07, 0.07, len(v))
        ax.plot(jx, v, ls="", marker=ma, ms=5.6, mfc=fc, mec=ea, mew=0.8, zorder=5)
    best_alns = float(runs[runs.start == "construct"].makespan_s.min())
    ax.text(xs["alns"] + 0.3, best_alns + 22, f"{best_alns:.1f}", ha="left", va="bottom", fontsize=7.5, color=INK)
    # 价格与分支：整数组批（容量松弛，未排程）→ 排程后
    c_int, c_sch = float(pb.loc["pb_makespan", "milp_c"]), float(pb.loc["pb_makespan", "makespan_s"])
    ax.annotate("", xy=(xs["pb"], c_sch - 18), xytext=(xs["pb"], c_int + 18),
                arrowprops=dict(arrowstyle="-|>", color=ep, lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=4)
    mk(ax, xs["pb"], c_int, "white", ep, mp, ms=7, z=5)
    mk(ax, xs["pb"], c_sch, fp, ep, mp, ms=7, z=5)
    ax.text(xs["pb"] + 0.12, (c_int + c_sch) / 2, f"排程\n+{100 * (c_sch / c_int - 1):.2f}%", ha="left", va="center",
            fontsize=7.2, color=ep, linespacing=1.15)
    ax.text(xs["pb"] + 0.2, c_int, f"{c_int:.1f}", ha="left", va="center", fontsize=7.5, color=INK)
    ax.text(xs["pb"] + 0.2, c_sch + 8, f"{c_sch:.1f}", ha="left", va="bottom", fontsize=7.5, color=INK)
    # CP-SAT 三轮
    last = int(cp["round"].max())
    for r in cp.itertuples():
        x = xs[f"r{r.round}"]
        mk(ax, x, r.makespan_s, fo, eo, mo, ms=8.5 if r.round == last else 6.8, z=6)
        ax.text(x, r.makespan_s + 50, f"{r.makespan_s:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    labels = ["列生成\nLP 下界", f"ALNS\n{len(runs)} 次运行", "价格与分支"] + \
             [f"CP-SAT 第 {r.round} 轮" + ("\n本文方案" if r.round == last else f"\n候选池 {thousands(r.pool)}")
              for r in cp.itertuples()]
    ax.set_xticks(range(len(labels)), labels)
    ax.tick_params(axis="x", length=0, labelsize=7.8)
    ax.set_xlim(-0.55, len(labels) - 0.45)
    ax.set_ylim(5250, 7050)
    ax.set_yticks([5400, 5800, 6200, 6600, 7000])
    ax.set_ylabel("完成时间 / s")
    P.light_grid(ax, axis="y")
    handles = [handle(fa, ea, ma, 5.6, label="ALNS：从构造解出发"),
               handle("white", ea, ma, 5.6, label="ALNS：从 CP-SAT 解出发，扩充候选池"),
               handle("white", ep, mp, 6.4, label="整数组批的容量松弛值，未排程"),
               Line2D([], [], color=LB_COLOR, lw=1.1, ls=LB_LS, label="LP 下界"),
               Line2D([], [], color=pal.line["ours"], lw=1.0, ls=(0, (3, 1.6)), label="当前最好可行解"),
               Patch(fc=pal.fill["band"], ec="none", label="上下界间隙")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True, fontsize=7.5,
                 columnspacing=1.3)
    stats = {"lp_lb_s": round(lb, 1), "alns": {"construct": runs[runs.start == "construct"].makespan_s.tolist(),
                                               "given": runs[runs.start == "given"].makespan_s.tolist()},
             "pb_milp_c_s": round(c_int, 1), "pb_schedule_s": round(c_sch, 1),
             "pb_schedule_increase_pct": round(100 * (c_sch / c_int - 1), 2),
             "cpsat": {int(r.round): {"pool": int(r.pool), "makespan_s": float(r.makespan_s)} for r in cp.itertuples()},
             "gap_pct": {k: round(100 * (v - lb) / v, 2) for k, v in ub}}
    P.save(fig, "q2", "Q2-27_上下界间隙漏斗", stats=stats)


# ---------------------------------------------------------------------------
# Q2-28 候选池—目标连接散点
# ---------------------------------------------------------------------------
def q2_28():
    """横轴 = 候选池规模，纵轴 = CP-SAT 重组后的完成时间；箭头按轮次连接，起点为第 1 轮的热启动解（价格与分支）。"""
    mh = _hist()
    cp = mh[mh.method.str.startswith("CP-SAT")].sort_values("round").reset_index(drop=True)
    pb = mh[mh.method.str.contains("价格与分支")].iloc[0]
    fig, ax, pal = P.figure("q2", (107, 72))
    fp, ep, mp = mstyle("pb", pal)
    fo, eo, mo = mstyle("cpsat", pal)
    x0 = float(cp.pool.iloc[0])
    arr = dict(arrowstyle="-|>", color="#8A8A8A", lw=0.8, mutation_scale=8, shrinkA=6, shrinkB=6)
    ax.annotate("", xy=(x0, cp.makespan_s.iloc[0]), xytext=(x0, pb.makespan_s), arrowprops=arr, zorder=3)
    for i in range(1, len(cp)):
        ax.annotate("", xy=(cp.pool.iloc[i], cp.makespan_s.iloc[i]), xytext=(cp.pool.iloc[i - 1], cp.makespan_s.iloc[i - 1]),
                    arrowprops=arr, zorder=3)
    mk(ax, x0, pb.makespan_s, fp, ep, mp, ms=7.5, z=5)
    last = len(cp) - 1
    for i, r in cp.iterrows():
        mk(ax, r.pool, r.makespan_s, fo, eo, mo, ms=9 if i == last else 7, z=6)
    ax.text(x0 + 70, pb.makespan_s, f"热启动：价格与分支\n{pb.makespan_s:.1f} s", ha="left", va="center", fontsize=7.5,
            color=ep, linespacing=1.2)
    d0 = cp.makespan_s.iloc[0] - pb.makespan_s
    ax.text(x0 - 70, (cp.makespan_s.iloc[0] + pb.makespan_s) / 2, f"{num(d0, 1, sign=True)} s", ha="right",
            va="center", fontsize=7.5, color=INK)
    for i, r in cp.iterrows():
        tag = ("本文方案：" if i == last else "") + f"第 {r['round']} 轮"
        dy = -9
        ax.text(r.pool, r.makespan_s + dy, f"{tag}\n{r.makespan_s:.1f} s", ha="center",
                va="top" if dy < 0 else "bottom", fontsize=7.5, color=INK, linespacing=1.2)
        if i:
            p0 = cp.iloc[i - 1]
            mx, my = (p0.pool + r.pool) / 2, (p0.makespan_s + r.makespan_s) / 2
            ax.text(mx, my + 4, f"+{int(r.pool - p0.pool)} 个模板\n{num(r.makespan_s - p0.makespan_s, 1, sign=True)} s",
                    ha="center", va="bottom", fontsize=7, color=SUB, linespacing=1.2)
    ax.set_xlim(4300, 6800)
    ax.set_ylim(5905, 6025)
    ax.set_xticks([4500, 5000, 5500, 6000, 6500])
    ax.set_xlabel("候选池模板数")
    ax.set_ylabel("完成时间 / s")
    P.light_grid(ax, axis="y")
    stats = {"warm_start_s": float(pb.makespan_s),
             "rounds": [{"round": int(r["round"]), "pool": int(r.pool), "makespan_s": float(r.makespan_s),
                         "energy_kwh": float(r.energy_kwh)} for _, r in cp.iterrows()],
             "improvements_s": [round(float(d0), 1)] + [round(float(cp.makespan_s.iloc[i] - cp.makespan_s.iloc[i - 1]), 1)
                                                        for i in range(1, len(cp))]}
    P.save(fig, "q2", "Q2-28_候选池目标连接散点", stats=stats)


# ---------------------------------------------------------------------------
# Q2-29 全部模板的时长—能耗密度
# ---------------------------------------------------------------------------
def _gray_cmap():
    from style.palettes import smooth_seq

    return LinearSegmentedColormap.from_list("gray", smooth_seq("#867E6F", L_light=94, L_dark=30, chroma=9,
                                                                 power=0.9))


def q2_29():
    """六边形分箱：全部 ≤ 3 站可行模板的往返时长与能耗（颜色 = 每格模板数，对数）；叠加本文方案的 25 个架次（机型标记）。"""
    T = K.templates()
    allx = np.concatenate([d.duration_s.to_numpy() for d in T.values()])
    ally = np.concatenate([d.energy_kwh.to_numpy() for d in T.values()])
    fig, ax, pal = P.figure("q2", (107, 90))
    hb = ax.hexbin(allx, ally, gridsize=(62, 36), extent=(1000, 3600, 0.7, 6.6), bins=None, norm=LogNorm(1, 1e5),
                   cmap=_gray_cmap(), mincnt=1, linewidths=0.15, edgecolors="face", zorder=1)
    s = D.sorties()
    for g in D.TYPES:
        x = s[s.type_id == g]
        for ns, mfc in ((1, pal.fill[g]), (2, "white")):
            y = x[x.n_stops == ns]
            ax.plot(y.duration_s, y.energy_kwh, ls="", marker=pal.extra["markers"][g], ms=6.2, mfc=mfc,
                    mec=pal.line[g], mew=1.0, zorder=4)
    ax.set_xlim(1000, 3600)
    ax.set_ylim(0.6, 6.7)
    ax.set_xticks([1000, 1500, 2000, 2500, 3000, 3500])
    ax.set_yticks([1, 2, 3, 4, 5, 6])
    ax.set_xlabel("往返时长 / s")
    ax.set_ylabel("架次能耗 / kWh")
    cb = P.colorbar(fig, hb, ax, label="每格模板数", pad=0.02)
    cb.set_ticks([1, 10, 100, 1000, 10000, 100000])
    cb.ax.set_yticklabels(["1", "10", "$10^2$", "$10^3$", "$10^4$", "$10^5$"])
    cb.ax.tick_params(labelsize=7.5)
    handles = [handle(pal.fill[g], pal.line[g], pal.extra["markers"][g], 5.6, label=f"{g} 型") for g in D.TYPES]
    hollow = handle("white", "#6B6B6B", "o", 5.2, label="空心：多点架次")
    P.legend_top(ax, handles=handles + [hollow], labels=[h.get_label() for h in handles] + [hollow.get_label()],
                 ncol=4, center=True, fontsize=7.5, columnspacing=1.3)
    from q2.draw_b import HALO
    nC, nAB = len(T["C"]), len(T["A"]) + len(T["B"])
    ax.text(2930, 5.72, f"C 型模板\n{nC / 1e4:.0f} 万个", ha="center", va="center", fontsize=7.5, color="white",
            linespacing=1.2, zorder=5)
    ax.text(2780, 1.85, f"A、B 型模板 {nAB / 1e4:.1f} 万个", ha="center", va="center", fontsize=7.5, color=INK,
            zorder=5, path_effects=HALO)
    n = {g: len(d) for g, d in T.items()}
    qd = {g: [round(float(v), 1) for v in d.duration_s.quantile([0.05, 0.5, 0.95])] for g, d in T.items()}
    pct_dur = float((allx < s.duration_s.median()).mean())
    stats = {"n_templates": n, "total": int(sum(n.values())), "duration_q05_50_95": qd,
             "energy_q05_50_95": {g: [round(float(v), 2) for v in d.energy_kwh.quantile([0.05, 0.5, 0.95])]
                                  for g, d in T.items()},
             "selected_duration_range_s": [round(float(s.duration_s.min()), 1), round(float(s.duration_s.max()), 1)],
             "selected_median_duration_s": round(float(s.duration_s.median()), 1),
             "share_templates_shorter_than_selected_median": round(pct_dur, 4),
             "selected_multi_stop": int((s.n_stops > 1).sum()),
             "template_3stop_share": round(float(sum((d.n_stops == 3).sum() for d in T.values()) / sum(n.values())), 4)}
    P.save(fig, "q2", "Q2-29_模板时长能耗密度图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-30 模板空间漏斗
# ---------------------------------------------------------------------------
def q2_30():
    """嵌套对数条形：每行一种（机型 × 站数），外层浅条 = 全部可行模板，中层 = 候选池，内层深条 = 本文方案入选的架次。"""
    from style.palettes import KIND_SHADES

    T = K.templates()
    pool = D.table("q2_pool.csv")
    s = D.sorties()
    rows = [("合计", None, None)] + [(f"{ns} 站", g, ns) for g in D.TYPES for ns in (1, 2, 3)]
    cnt = []
    for _, g, ns in rows:
        if g is None:
            cnt.append((sum(len(d) for d in T.values()), len(pool), len(s)))
        else:
            cnt.append((int((T[g].n_stops == ns).sum()), int(((pool.type_id == g) & (pool.n_stops == ns)).sum()),
                        int(((s.type_id == g) & (s.n_stops == ns)).sum())))
    fig, ax, pal = P.figure("q2", (160, 92))
    gap = 0.55
    ys, y = [], 0.0
    for i, (_, g, ns) in enumerate(rows):
        if i == 1 or (g is not None and ns == 1 and i > 1):
            y -= gap
        ys.append(y)
        y -= 1
    hs = (0.76, 0.48, 0.22)
    for (_lab, g, _ns), yy, c in zip(rows, ys, cnt, strict=True):
        cols = ((KIND_SHADES[g]["HYG"], pal.fill[g], pal.line[g]) if g is not None
                else ("#ECEAE6", "#C9C3BA", "#6B6B6B"))
        for k, (n, h, fc) in enumerate(zip(c, hs, cols, strict=True)):
            if n > 0:
                ax.barh(yy, n - 0.8, left=0.8, height=h, color=fc, ec="none", zorder=2 + k)
        # 计数：外层写在条外（与候选池相同时不重复写），候选池写在中层条内的末端，入选数写在深色条右侧
        if c[0] != c[1]:
            ax.text(c[0] * 1.2, yy, thousands(c[0]), ha="left", va="center", fontsize=7, color=SUB, zorder=6)
        ax.text(c[1] / 1.15, yy, thousands(c[1]), ha="right", va="center", fontsize=7, color=INK, zorder=7)
        ax.text(max(c[2], 1.0) * 1.22 if c[2] else 1.0, yy, f"{c[2]}", ha="left", va="center", fontsize=7,
                color=INK, zorder=7, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.8, 2e7)
    ax.set_xticks([1, 10, 100, 1e3, 1e4, 1e5, 1e6])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "1" if v == 1 else ("10" if v == 10 else f"$10^{{{int(round(np.log10(v)))}}}$")))
    ax.xaxis.set_minor_locator(__import__("matplotlib.ticker", fromlist=["NullLocator"]).NullLocator())
    ax.spines["bottom"].set_bounds(1, 1e6)
    ax.set_yticks(ys, [lab for lab, _, _ in rows])
    ax.tick_params(axis="y", length=0, labelsize=7.8)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.6)
    ax.set_xlabel("模板数")
    P.light_grid(ax, axis="x")
    for g in D.TYPES:                                       # 机型分组：左侧色条 + 组名
        yy = [y for (_, gg, _), y in zip(rows, ys, strict=True) if gg == g]
        ax.plot([-0.062, -0.062], [min(yy) - 0.36, max(yy) + 0.36], color=pal.line[g], lw=2.0,
                transform=ax.get_yaxis_transform(), clip_on=False, solid_capstyle="butt")
    for g in D.TYPES:
        yy = [y for (_, gg, _), y in zip(rows, ys, strict=True) if gg == g]
        ax.text(-0.095, np.mean(yy), f"{g} 型", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8, color=pal.line[g])
    handles = [Patch(fc="#ECEAE6", ec="none", label=f"全部可行模板 {thousands(cnt[0][0])}"),
               Patch(fc="#C9C3BA", ec="none", label=f"候选池 {thousands(cnt[0][1])}"),
               Patch(fc="#6B6B6B", ec="none", label=f"本文方案的架次 {cnt[0][2]}")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True, fontsize=7.5,
                 columnspacing=1.6)
    stats = {lab if g is None else f"{g}{ns}": {"templates": c[0], "pool": c[1], "selected": c[2]}
             for (lab, g, ns), c in zip(rows, cnt, strict=True)}
    stats["C_share_templates"] = round(sum(len(d) for g, d in T.items() if g == "C") / cnt[0][0], 4)
    stats["pool_share"] = round(cnt[0][1] / cnt[0][0], 6)
    stats["type_share_pool"] = {g: round(float((pool.type_id == g).mean()), 4) for g in D.TYPES}
    stats["type_share_selected"] = {g: round(float((s.type_id == g).mean()), 4) for g in D.TYPES}
    P.save(fig, "q2", "Q2-30_模板空间漏斗", stats=stats)


# ---------------------------------------------------------------------------
# Q2-31 列生成收敛图
# ---------------------------------------------------------------------------
_MAIN_LP = [("c_makespan", "完成时间 LP", "#9E4570", "-"), ("b_energy", "能耗 LP", "#B4608B", (0, (4, 2))),
            ("a_sorties", "架次 LP", "#D38AAE", (0, (1.2, 1.4)))]


def _size(n):
    return 3.0 + 7.0 * np.log10(1.0 + np.asarray(n, float))


def q2_31():
    """26 个 LP 的列生成过程：纵轴为受限主问题目标与该 LP 最终值的相对差（对称对数刻度，0 即已达最终值），
    点大小 = 该轮全模板定价中约化成本为负的列数（对数）。粗线为三个主 LP，细线为其余 23 个带准时或完成时间上限的 LP。"""
    h = D.table("bounds/cg_history.csv")
    fin = h.groupby("lp").objective.last()
    h = h.assign(gap=100 * (h.objective - h.lp.map(fin)) / h.lp.map(fin).abs())
    h["gap"] = h.gap.clip(lower=0)
    fig, ax, pal = P.figure("q2", (160, 86))
    top = 300.0
    main = [k for k, *_ in _MAIN_LP]
    for lp, g in h.groupby("lp", sort=False):
        if lp in main:
            continue
        y = np.minimum(g.gap, top)
        ax.plot(g["iter"], y, color="#CFC9C0", lw=0.7, zorder=2)
        ax.scatter(g["iter"], y, s=_size(g.n_negative), fc="#E3DFD8", ec="#B8B1A6", lw=0.4, zorder=2.5)
        over = g[g.gap > top]
        if len(over):
            ax.plot(over["iter"], np.full(len(over), top), ls="", marker="^", ms=4, mfc="#B8B1A6", mec="none",
                    zorder=3, clip_on=False)
    for lp, _name, col, ls in _MAIN_LP:
        g = h[h.lp == lp]
        ax.plot(g["iter"], g.gap, color=col, lw=1.4, ls=ls, zorder=4)
        ax.scatter(g["iter"], g.gap, s=_size(g.n_negative), fc=col, ec="white", lw=0.5, zorder=5)
    art = h[h.gap > top]
    if len(art):
        ax.annotate(f"{art.lp.nunique()} 个 LP 首轮含人工变量，\n相对差超出纵轴", xy=(1.0, top), xytext=(1.55, 150),
                    ha="left", va="center", fontsize=7, color=SUB, linespacing=1.2,
                    arrowprops=dict(arrowstyle="-", color="#B8B1A6", lw=0.6, shrinkA=1, shrinkB=3))
    ax.set_yscale("symlog", linthresh=1e-4, linscale=0.6)
    ax.set_ylim(-3.5e-5, top * 1.02)
    ax.set_yticks([0, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100])
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "0" if v == 0 else (f"{v:g}" if v >= 1 else f"$10^{{{int(round(np.log10(v)))}}}$")))
    ax.yaxis.set_minor_locator(__import__("matplotlib.ticker", fromlist=["NullLocator"]).NullLocator())
    ax.set_xlim(0.5, h["iter"].max() + 0.5)
    ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15, 17])
    ax.set_xlabel("列生成迭代次数")
    ax.set_ylabel("与最终 LP 值的相对差 / %")
    P.light_grid(ax, axis="y")
    handles = [Line2D([], [], color=col, lw=1.4, ls=ls, marker="o", ms=4.5, mfc=col, mec="white", label=name)
               for _, name, col, ls in _MAIN_LP]
    handles.append(Line2D([], [], color="#CFC9C0", lw=0.7, marker="o", ms=4, mfc="#E3DFD8", mec="#B8B1A6",
                          label="其余 23 个 LP"))
    for n in (10, 1000, 100000):
        handles.append(Line2D([], [], ls="", marker="o", ms=np.sqrt(_size(n)), mfc="#D9D4CC", mec="#8A8A8A", mew=0.5))
    labs = [h_.get_label() for h_ in handles[:4]] + ["负约化成本 10 列", "1000 列", "10 万列"]
    P.legend_top(ax, handles=handles, labels=labs, ncol=7, center=True, fontsize=7.5, columnspacing=1.0,
                 handlelength=1.8)
    per = h.groupby("lp").agg(iters=("iter", "max"), cols=("n_cols", "max"), t=("t_s", "max"))
    stats = {"n_lp": int(h.lp.nunique()), "total_iterations": int(len(h)), "iters_range": [int(per.iters.min()), int(per.iters.max())],
             "main": {lp: {"iters": int(per.loc[lp, "iters"]), "final": float(fin[lp]), "cols": int(per.loc[lp, "cols"])}
                      for lp, *_ in _MAIN_LP},
             "max_negative_cols": int(h.n_negative.max()), "artificial_phase_lps": h[h.gap > top].lp.unique().tolist(),
             "final_min_rc": {lp: float(g.min_rc.iloc[-1]) for lp, g in h.groupby("lp")}}
    P.save(fig, "q2", "Q2-31_列生成收敛图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-32 ALNS 多种子收敛带
# ---------------------------------------------------------------------------
def _bsf_matrix(tr):
    """8 × 3001：各种子第 0..3000 次迭代时的最好目标（标量目标；可行且零延误时 ≈ 完成时间 + 0.8）。"""
    rows = []
    for x in tr.values():
        _, _, fb = K.best_so_far(x)
        rows.append(fb)
    n = min(len(r) for r in rows)
    return np.vstack([r[:n] for r in rows])


def q2_32():
    """横轴为迭代次数（对数），纵轴为截至该次迭代的最好目标：中位线、四分位带（深）与 8 个种子的范围带（浅）；
    右侧"精修"列为 3000 次迭代后同型内交换精修得到的最终结果（即 q2_alns_runs.csv 的值）。"""
    tr = K.alns_traces()
    M = _bsf_matrix(tr)
    it = np.arange(M.shape[1])
    fig, ax, pal = P.figure("q2", (160, 86))
    fa, ea, ma = mstyle("alns", pal)
    ytop = 10400.0
    Mc = np.minimum(M, 1e6)
    x = it[1:]
    lo, q1, med, q3, hi = (np.percentile(Mc[:, 1:], q, axis=0) for q in (0, 25, 50, 75, 100))
    ax.fill_between(x, lo, hi, step="post", fc="#ECEAE6", ec="none", zorder=1)
    ax.fill_between(x, q1, q3, step="post", fc="#D6D1C9", ec="none", zorder=1.5)
    for r in Mc:
        ax.step(x, r[1:], where="post", color="#B8B1A6", lw=0.5, alpha=0.8, zorder=2)
    ax.step(x, med, where="post", color=ea, lw=1.6, zorder=3)
    # 参考线：LP 下界、本文方案
    lb = K.lp_value("c_makespan")
    ours = float(_hist().query("method.str.startswith('CP-SAT')", engine="python").makespan_s.min())
    ax.axhline(lb, color=LB_COLOR, lw=1.0, ls=LB_LS, zorder=2)
    ax.axhline(ours, color=pal.line["ours"], lw=1.0, ls=(0, (6, 2, 1.2, 2)), zorder=2)
    ax.text(1.15, lb + 45, f"LP 下界 {lb:.1f} s", ha="left", va="bottom", fontsize=7.5, color=INK)
    ax.text(1.15, ours + 45, f"本文方案 {ours:.1f} s", ha="left", va="bottom", fontsize=7.5, color=pal.line["ours"])
    # 精修后的最终结果
    xp = 5600.0
    fin = np.array([v["final"]["scalar"] for v in tr.values()])            # 精修后的标量目标（与纵轴同一口径）
    fin_ms = np.array([v["final"]["makespan_s"] for v in tr.values()])     # 精修后的完成时间（q2_alns_runs.csv）
    pre = M[:, -1]
    rng = np.random.default_rng(2)
    jx = xp * np.exp(np.linspace(-0.16, 0.16, len(fin))[rng.permutation(len(fin))])
    for a, b, xx in zip(pre, fin, jx, strict=True):
        if a - b > 5:
            ax.annotate("", xy=(xx, b + 10), xytext=(3050, a), arrowprops=dict(arrowstyle="-|>", color="#8A8A8A", lw=0.6,
                        mutation_scale=6, shrinkA=0, shrinkB=2), zorder=3)
    ax.plot(jx, fin, ls="", marker=ma, ms=5.6, mfc="#B8B1A6", mec=ea, mew=0.8, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(0.9, 8200)
    ax.set_ylim(5150, ytop)
    ax.set_xticks([1, 10, 100, 1000, 3000, xp], ["1", "10", "100", "1000", "3000", "精修后"])
    ax.xaxis.set_minor_locator(__import__("matplotlib.ticker", fromlist=["NullLocator"]).NullLocator())
    ax.spines["bottom"].set_bounds(1, 3000)
    ax.set_yticks([5500, 6500, 7500, 8500, 9500])
    ax.set_xlabel("ALNS 迭代次数")
    ax.set_ylabel("截至当前的最好目标 / s")
    P.light_grid(ax, axis="y")
    tardy_it = [int(np.flatnonzero(M[i] < 1e5)[0]) for i in range(len(M)) if M[i, 0] >= 1e5]
    if tardy_it:
        ax.text(1.15, 8760, f"↑ {len(tardy_it)} 个种子的构造解有延误，\n前 {min(tardy_it)}–{max(tardy_it)} 次迭代的目标超出纵轴",
                ha="left", va="top", fontsize=7, color=SUB, linespacing=1.25)
    handles = [Line2D([], [], color=ea, lw=1.6, label="中位数"),
               Patch(fc="#D6D1C9", ec="none", label="四分位范围"),
               Patch(fc="#ECEAE6", ec="none", label="8 个种子的范围"),
               Line2D([], [], color="#B8B1A6", lw=0.6, label="单个种子"),
               handle("#B8B1A6", ea, ma, 5.4, label="精修后的最终结果")]
    P.legend_top(ax, handles=handles, labels=[h_.get_label() for h_ in handles], ncol=5, center=True, fontsize=7.5,
                 columnspacing=1.3)
    marks = [1, 10, 100, 500, 1000, 2000, 3000]
    stats = {"seeds": list(tr), "iterations": int(M.shape[1] - 1),
             "median_at": {str(k): round(float(np.median(M[:, k])), 1) for k in marks},
             "range_at_3000": [round(float(M[:, -1].min()), 1), round(float(M[:, -1].max()), 1)],
             "final_after_polish_makespan_s": [round(float(v), 1) for v in fin_ms],
             "final_after_polish_objective": [round(float(v), 1) for v in fin],
             "objective_minus_makespan": [round(float(a - b), 2) for a, b in zip(fin, fin_ms, strict=True)],
             "polish_gain": [round(float(a - b), 1) for a, b in zip(pre, fin, strict=True)],
             "matches_q2_alns_runs": bool(np.allclose(np.sort(fin_ms),
                                                      np.sort(_runs().query("start == 'construct'").makespan_s), atol=0.05)),
             "tardy_construct_until_iter": tardy_it, "runtime_s": [round(v["final"]["runtime_s"], 1) for v in tr.values()],
             "gap_to_lb_best_pct": round(100 * (fin_ms.min() - lb) / fin_ms.min(), 2)}
    P.save(fig, "q2", "Q2-32_ALNS多种子收敛带", stats=stats)


# ---------------------------------------------------------------------------
# Q2-33 TTT 图
# ---------------------------------------------------------------------------
_TTT_TARGETS = (7500, 7000, 6800, 6500)
_TTT_COLS = ("#C9C3BA", "#A9A397", "#867E6F", "#4F493F")


def _ttt(tr, target):
    """各种子首次达到"目标 ≤ target"的时刻（s）；3000 次迭代内未达到、精修后才达到的记为运行结束时刻，始终未达到记为 inf。"""
    out = []
    for x in tr.values():
        _, t, fb = K.best_so_far(x)
        hit = np.flatnonzero(fb <= target)
        if len(hit):
            out.append(float(t[hit[0]]))
        elif x["final"]["scalar"] <= target:
            out.append(float(x["final"]["runtime_s"]))
        else:
            out.append(np.inf)
    return np.asarray(out)


def q2_33():
    """达到目标的用时（TTT）：横轴为运行时间（对数），纵轴为 8 个 ALNS 种子中已达到该目标的比例，每条阶梯线一个目标值。
    金色竖线为 ALNS ↔ CP-SAT 流程（单次运行，按记录的各阶段耗时累加）产出各轮结果的时刻。"""
    tr = K.alns_traces()
    fig, ax, pal = P.figure("q2", (160, 84))
    t_end = max(v["final"]["runtime_s"] for v in tr.values())
    n = len(tr)
    res = {}
    for T, col in zip(_TTT_TARGETS, _TTT_COLS, strict=True):
        tt = np.sort(_ttt(tr, T))
        fin = tt[np.isfinite(tt)]
        xs = np.r_[0.3, fin, t_end]
        ys = np.r_[0, np.arange(1, len(fin) + 1) / n, len(fin) / n]
        ax.step(xs, ys, where="post", color=col, lw=1.6, zorder=3)
        ax.plot(fin, np.arange(1, len(fin) + 1) / n, ls="", marker="o", ms=3.2, mfc=col, mec="white", mew=0.5, zorder=4)
        res[T] = {"reached": int(len(fin)), "times_s": [round(float(v), 2) if np.isfinite(v) else None for v in tt]}
    ax.axvline(t_end, color="#B8B1A6", lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(t_end * 1.07, 0.5, "ALNS 3000 次\n迭代结束", ha="left", va="center", fontsize=7, color=SUB,
            linespacing=1.2)
    # ALNS ↔ CP-SAT：按记录的耗时累加（第 0 轮 8 次 ALNS → CP-SAT 第 1 轮 → 4 次 ALNS → 第 2 轮 → 4 次 ALNS → 第 3 轮）
    runs, cps = _runs(), D.table("q2_cpsat_runs.csv").sort_values("round")
    mh = _hist()
    t, marks = float(runs[runs["round"].isna()].runtime_s.sum()), []
    for r in cps.itertuples():
        t += float(r.runtime_s)
        m = float(mh[(mh["round"] == r.round) & mh.method.str.startswith("CP-SAT")].makespan_s.iloc[0])
        marks.append((t, m, int(r.round)))
        t += float(runs[runs["round"] == r.round].runtime_s.sum())
    for tm, m, rd in marks:
        ax.axvline(tm, color=pal.line["ours"], lw=1.0, ls=(0, (4, 2)), zorder=2)
        ax.text(tm * 0.955, 0.5, f"第 {rd} 轮：{m:.1f} s", ha="right", va="center", fontsize=7.2,
                color=pal.line["ours"], rotation=90)
    ax.set_xscale("log")
    ax.set_xlim(0.3, 2600)
    ax.set_ylim(-0.02, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25%", "50%", "75%", "100%"])
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("运行时间 / s")
    ax.set_ylabel("已达到目标的种子比例")
    P.light_grid(ax, axis="y")
    handles = [Line2D([], [], color=c, lw=1.6, marker="o", ms=3.2, mfc=c, mec="white",
                      label=f"{'ALNS ' if i == 0 else ''}≤ {T} s")
               for i, (T, c) in enumerate(zip(_TTT_TARGETS, _TTT_COLS, strict=True))]
    handles.append(Line2D([], [], color=pal.line["ours"], lw=1.0, ls=(0, (4, 2)), label="ALNS ↔ CP-SAT 单次运行"))
    P.legend_top(ax, handles=handles, labels=[h_.get_label() for h_ in handles], ncol=5, center=True, fontsize=7.5,
                 columnspacing=1.3, handlelength=1.8)
    stats = {"targets": res, "alns_run_end_s": round(float(t_end), 2),
             "matheuristic_rounds": [{"round": rd, "t_s": round(tm, 1), "makespan_s": m} for tm, m, rd in marks],
             "note": "目标为 ALNS 标量目标（零延误时 ≈ 完成时间 + 0.01·能耗 + 0.001·架次）"}
    P.save(fig, "q2", "Q2-33_TTT图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-34 ALNS 算子选择概率（a 移除算子，b 修复算子）
# ---------------------------------------------------------------------------
def _op_share(key: str, names: list[str], cn: dict, fname: str, size, order: list[int]):
    tr = K.alns_traces()
    W = np.stack([x[key] / x[key].sum(1, keepdims=True) for x in tr.values()])      # 种子 × 迭代 × 算子
    mean = W.mean(0)
    it = np.arange(1, mean.shape[0] + 1)
    fig, ax, pal = P.figure("q2", size)
    cmap = pal.cmap_seq()
    k = len(order)
    cols = [cmap(v) for v in np.linspace(0.22, 0.86, k)] if k > 2 else [cmap(0.3), cmap(0.72)]
    base = np.zeros(len(it))
    for op, c in zip(order, cols, strict=True):
        top = base + mean[:, op]
        ax.fill_between(np.r_[it, it[-1] + 1], np.r_[base, base[-1]], np.r_[top, top[-1]], step="post", fc=c,
                        ec="white", lw=0.6, zorder=2)
        yl = (base[-1] + top[-1]) / 2
        ax.text(it[-1] + 60, yl, f"{100 * mean[-1, op]:.1f}%", ha="left", va="center", fontsize=7.5, color=INK)
        base = top
    eq = np.arange(1, k) / k                               # 初始等概率的分界（虚线）
    for v in eq:
        ax.axhline(v, color="#3A3A3A", lw=0.6, ls=(0, (2, 2.5)), alpha=0.55, zorder=3)
    ax.set_xlim(0, it[-1] + 1)
    ax.set_ylim(0, 1)
    tk = np.r_[0, eq, 1]
    ax.set_yticks(tk, [f"{100 * v:.0f}%" if v else "0" for v in tk])
    ax.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    ax.set_xlabel("ALNS 迭代次数")
    ax.set_ylabel("平均选中概率")
    handles = [Patch(fc=c, ec="none", label=cn[names[op]]) for op, c in zip(order, cols, strict=True)]
    handles.append(Line2D([], [], color="#3A3A3A", lw=0.6, ls=(0, (2, 2.5)), alpha=0.7, label="初始等概率分界"))
    P.legend_top(ax, handles=handles, labels=[h_.get_label() for h_ in handles], ncol=len(handles), center=True,
                 fontsize=7.5, columnspacing=1.5)
    stats = {cn[names[op]]: {"start": round(float(mean[0, op]), 4), "end": round(float(mean[-1, op]), 4),
                             "min": round(float(mean[:, op].min()), 4), "max": round(float(mean[:, op].max()), 4),
                             "end_seed_range": [round(float(W[:, -1, op].min()), 4), round(float(W[:, -1, op].max()), 4)],
                             "empirical_freq": round(float(np.mean([np.mean(x["di" if key == "dw" else "ri"] == op)
                                                                   for x in tr.values()])), 4)}
             for op in order}
    P.save(fig, "q2", fname, stats=stats)


def q2_34a():
    """移除算子：自下而上按移除粒度由细到粗（随机箱 → 按延误贡献的箱 → 整个服务区 → 整个架次 → 某机型的一个架次）。"""
    _op_share("dw", K.DESTROY, K.DESTROY_CN, "Q2-34a_ALNS移除算子概率", (160, 72), [0, 2, 1, 3, 4])


def q2_34b():
    """修复算子：贪心插入与 regret-2 插入。"""
    _op_share("rw", K.REPAIR, K.REPAIR_CN, "Q2-34b_ALNS修复算子概率", (160, 54), [0, 1])


FIGS = [("Q2-27", q2_27), ("Q2-28", q2_28), ("Q2-29", q2_29), ("Q2-30", q2_30), ("Q2-31", q2_31),
        ("Q2-32", q2_32), ("Q2-33", q2_33), ("Q2-34", q2_34a), ("Q2-34", q2_34b)]
