"""问题二 C 组：逐箱送达与及时性（Q2-13 ~ Q2-19）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import plot as P
from q2 import calc_a as CA
from q2 import data as D
from q2 import draw_a as DA

KIND_FULL = {"MED": "医疗物资", "WAT": "饮用水", "FOD": "应急食品", "HYG": "卫生用品"}
LEVELS = [3600, 7200, 10800, 14400, 18000]


def _cum(times):
    """累计阶梯：返回 (t, n)，在每个时刻跳升（where="post"）。"""
    t = np.sort(np.asarray(times, float))
    u, c = np.unique(t, return_counts=True)
    return np.r_[0.0, u], np.r_[0, np.cumsum(c)]


# ---------------------------------------------------------------------------
# Q2-13 累积送达 N 曲线
# ---------------------------------------------------------------------------
def q2_13():
    """累积曲线（Newell N 曲线）：实到 = 按送达时刻累计的箱数，应到 = 按期望送达时刻累计，必须到 = 按硬时限累计；
    实线为全部 80 箱，虚线为 31 个硬时限箱。同一箱数水平上两条曲线的水平距离即按先后配对的时间余量。"""
    d = D.deliveries()
    h = d[d.hard_deadline_s.notna()]
    fig, ax, pal = P.figure("q2", (160, 80))
    t_end = 18000 + 600
    act, req = pal.line["ours"], pal.line["base"]
    ta, na = _cum(d.done_s)
    te, ne = _cum(d.expected_s)
    th, nh = _cum(h.done_s)
    tr, nr = _cum(h.hard_deadline_s)
    ext = lambda t, n: (np.r_[t, t_end], np.r_[n, n[-1]])   # noqa: E731  延伸到右端
    # 领先区：全部 80 箱的实到与应到之间（阶梯值在密网格上取样）
    grid = np.linspace(0, t_end, 4000)
    fa = na[np.searchsorted(ta, grid, side="right") - 1]
    fe = ne[np.searchsorted(te, grid, side="right") - 1]
    ax.fill_between(grid, fe, fa, where=fa >= fe, color=pal.fill["ours"], alpha=0.13, lw=0, zorder=0.8)
    ax.step(*ext(ta, na), where="post", color=act, lw=1.5, zorder=3, label="实到（全部 80 箱）")
    ax.step(*ext(te, ne), where="post", color=req, lw=1.3, zorder=2.5, label="应到（期望送达时刻）")
    ax.step(*ext(th, nh), where="post", color=act, lw=1.2, ls=(0, (4, 2)), zorder=3, label="实到（硬时限 31 箱）")
    ax.step(*ext(tr, nr), where="post", color=req, lw=1.1, ls=(0, (4, 2)), zorder=2.5, label="必须到（硬时限）")
    # 最小水平间距（按先后配对）：全部箱与硬时限箱各一处
    gaps = {}
    for key, (dn, rq) in {"all": (np.sort(d.done_s.values), np.sort(d.expected_s.values)),
                          "hard": (np.sort(h.done_s.values), np.sort(h.hard_deadline_s.values))}.items():
        g = rq - dn
        k = int(np.argmin(g))
        gaps[key] = {"rank": k + 1, "done_s": round(float(dn[k]), 1), "req_s": float(rq[k]), "gap_s": round(float(g[k]), 1)}
        yk = k + 0.5
        ax.annotate("", xy=(rq[k], yk), xytext=(dn[k], yk),
                    arrowprops=dict(arrowstyle="<|-|>", color="#555555", lw=0.7, mutation_scale=5, shrinkA=0,
                                    shrinkB=0), zorder=4)
        ax.text(rq[k] + 150, yk - 1.6, f"{g[k]:.0f} s", ha="left", va="center", fontsize=7.5,
                color="#555555", zorder=4)
    P.light_grid(ax, axis="y")
    ax.set_xlim(0, t_end)
    ax.set_xticks(np.arange(0, 18001, 2000))
    from matplotlib.ticker import MultipleLocator
    ax.xaxis.set_minor_locator(MultipleLocator(1000))
    ax.spines["bottom"].set_bounds(0, 18000)
    ax.set_xlabel("时刻 / s")
    ax.set_ylim(0, 84)
    ax.set_yticks(np.arange(0, 81, 20))
    ax.spines["left"].set_bounds(0, 80)
    ax.set_ylabel("累计箱数 / 箱")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Rectangle((0, 0), 1, 1, fc=pal.fill["ours"], alpha=0.13, ec="none"))
    labels.append("实到领先应到的部分")
    handles.append(Line2D([], [], color="#555555", lw=0.7, marker="<", ms=3, markevery=[0]))
    labels.append("按先后配对的最小水平间距")
    handles[-1].set_data([0, 1], [0, 0])
    P.legend_top(ax, handles=handles, labels=labels, ncol=3, fontsize=7.5, handlelength=2.2, columnspacing=1.6)
    stats = {"at_s": {int(t): {"delivered": int((d.done_s <= t).sum()), "expected": int((d.expected_s <= t).sum()),
                               "hard_delivered": int((h.done_s <= t).sum()),
                               "hard_required": int((h.hard_deadline_s <= t).sum())} for t in (1800, 3600, 5400, 7200)},
             "min_horizontal_gap": gaps, "last_delivery_s": round(float(d.done_s.max()), 1),
             "first_delivery_s": round(float(d.done_s.min()), 1),
             "expected_steps": {int(t): int((d.expected_s <= t).sum()) for t in LEVELS},
             "hard_steps": {int(t): int((h.hard_deadline_s <= t).sum()) for t in sorted(h.hard_deadline_s.unique())}}
    P.save(fig, "q2", "Q2-13_累积送达曲线", stats=stats)


# ---------------------------------------------------------------------------
# Q2-14 送达—要求散点（蜂群）
# ---------------------------------------------------------------------------
def _req(d: pd.DataFrame) -> pd.Series:
    """每箱的送达要求：硬时限箱取时限（≤ 期望），其余取期望送达时刻。"""
    return d.hard_deadline_s.fillna(d.expected_s).clip(upper=d.expected_s)


def q2_14():
    """横轴为每箱的送达要求（5 档：硬时限箱取时限，其余取期望送达时刻），档内按蜂群排开；纵轴为送达时刻
    （6000 s 以上按 1:4 压缩，纵轴折断号标出）。每档的灰色横线即该档要求，点到横线的竖直距离就是余量。
    颜色 = 物资，面积 = 优先系数，实心 = 硬时限箱。"""
    d = D.deliveries().copy()
    d["req"] = _req(d)
    fig, ax, pal = P.figure("q2", (160, 92))
    kb, cz = 6000.0, 0.25                                          # 折断点与压缩比

    def fwd(v):
        v = np.asarray(v, float)
        return np.where(v <= kb, v, kb + (v - kb) * cz)

    def inv(v):
        v = np.asarray(v, float)
        return np.where(v <= kb, v, kb + (v - kb) / cz)
    ax.set_yscale("function", functions=(fwd, inv))
    ax.set_xlim(1300, 19700)
    ax.set_ylim(0, 18600)
    half = 1500
    for lv in LEVELS:
        ax.plot([lv - half, lv + half], [lv, lv], color="#9A9186", lw=1.1, zorder=1, solid_capstyle="butt",
                label="_legend_ceiling")
    ax.set_xticks(LEVELS)
    ax.spines["bottom"].set_bounds(LEVELS[0] - half, LEVELS[-1] + half)
    ax.set_yticks([0, 1000, 2000, 3000, 4000, 5000, 7200, 10800, 14400, 18000])
    ax.yaxis.set_minor_locator(__import__("matplotlib.ticker", fromlist=["x"]).NullLocator())
    ax.spines["left"].set_bounds(0, 18000)
    ax.set_xlabel("送达要求 / s")
    ax.set_ylabel("送达时刻 / s")
    P.light_grid(ax, axis="y")
    ms = lambda p: 2.4 + 0.15 * p                                  # noqa: E731  标记直径（pt）
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=pal.fill[k], mec=pal.line[k], mew=0.8, label=KIND_FULL[k])
               for k in D.KINDS]
    handles += [Line2D([], [], ls="", marker="o", ms=5, mfc="#9A9186", mec="#6B6B6B", mew=0.8, label="硬时限箱"),
                Line2D([], [], color="#9A9186", lw=1.1, label="该档送达要求")]
    handles += [Line2D([], [], ls="", marker="o", ms=ms(p), mfc="white", mec="#6B6B6B", mew=0.7,
                       label=(f"优先系数 {p}" if p == 4 else f"{p}")) for p in (4, 12, 24)]
    handles += [Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec="#6B6B6B", mew=0.8, label="其余货箱")]
    P.legend_fig(fig, handles, ncol=5, fontsize=7.5, handletextpad=0.4, columnspacing=1.3)
    fig.canvas.draw()                                             # 布局定稿后按显示尺寸排蜂群
    tr = ax.transData
    for lv in LEVELS:
        g = d[d.req == lv].sort_values("priority", ascending=False)
        if not len(g):
            continue
        yp = tr.transform(np.c_[np.full(len(g), lv), g.done_s.values])[:, 1]
        r = ms(g.priority.values) / 2 * fig.dpi / 72 + 0.7
        off_px = DA.swarm(yp, r)
        x_px = tr.transform([[lv, 0]])[0, 0] + off_px
        xs = tr.inverted().transform(np.c_[x_px, yp])[:, 0]
        for (_, b), xx in zip(g.iterrows(), xs, strict=True):
            hard = bool(np.isfinite(b.hard_deadline_s))
            ax.plot(xx, b.done_s, ls="", marker="o", ms=ms(b.priority), mfc=pal.fill[b.kind] if hard else "white",
                    mec=pal.line[b.kind], mew=0.8, zorder=3)
        ax.text(lv, lv * 1.0 + (180 if lv <= kb else 500), f"{len(g)} 箱", ha="center", va="bottom", fontsize=7,
                color="#6B6B6B")
    # 纵轴折断号（6000 s 处，其上为 1:4 压缩）：两道短斜线跨在左轴线上
    for yc in (kb - 230, kb - 60):
        ln = ax.plot([-0.012, 0.012], [yc - 70, yc + 70], transform=ax.get_yaxis_transform(), color="#333333",
                     lw=0.7, clip_on=False, label="_legend_break")[0]
        ln.set_in_layout(False)
    stats = {"per_level": {int(lv): {"n": int((d.req == lv).sum()),
                                     "done_range_s": [round(float(d[d.req == lv].done_s.min()), 1),
                                                      round(float(d[d.req == lv].done_s.max()), 1)],
                                     "min_slack_s": round(float((lv - d[d.req == lv].done_s).min()), 1)}
                           for lv in LEVELS if (d.req == lv).any()},
             "hard_below_expected": d[d.req < d.expected_s].box_id.tolist(),
             "all_on_time": bool((d.done_s <= d.req).all()), "priority_levels": sorted(d.priority.unique().tolist()),
             "y_break_s": kb, "y_compress": cz}
    P.save(fig, "q2", "Q2-14_送达要求散点", stats=stats)


# ---------------------------------------------------------------------------
# Q2-15 余量排序棒棒糖图
# ---------------------------------------------------------------------------
def q2_15():
    """80 箱按余量（期望送达时刻 − 送达时刻）升序排列；颜色 = 物资，硬时限箱为实心、粗茎；
    硬时限早于期望的箱另用菱形标出其时限余量。标出全部箱与硬时限箱的最小余量。"""
    d = D.deliveries().sort_values(["slack_s", "box_id"]).reset_index(drop=True)
    fig, ax, pal = P.figure("q2", (160, 72))
    x = np.arange(1, len(d) + 1)
    for xi, (_, b) in zip(x, d.iterrows(), strict=True):
        hard = bool(np.isfinite(b.hard_deadline_s))
        ax.plot([xi, xi], [0, b.slack_s], color=pal.line[b.kind], lw=1.2 if hard else 0.6, zorder=2,
                solid_capstyle="butt", label="_legend_stem")
        ax.plot(xi, b.slack_s, ls="", marker="o", ms=4.2 if hard else 3.6, mfc=pal.fill[b.kind] if hard else "white",
                mec=pal.line[b.kind], mew=0.8, zorder=3)
        if hard and b.hard_slack_s < b.slack_s - 1:
            ax.plot(xi, b.hard_slack_s, ls="", marker="D", ms=3.6, mfc=DA.INK, mec="white", mew=0.5, zorder=4)
    i_all = int(d.slack_s.idxmin())
    hs = d.hard_slack_s
    i_hard = int(hs.idxmin())
    ax.annotate(f"最小余量 {d.slack_s[i_all]:.1f} s", (x[i_all], d.slack_s[i_all]), xytext=(x[i_all] + 2.5, 5900),
                fontsize=7.5, color="#555555", ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#9A9186", lw=0.6, shrinkA=1, shrinkB=3, relpos=(0, 0.5)))
    ax.annotate(f"硬时限最小余量 {hs[i_hard]:.1f} s", (x[i_hard], hs[i_hard]), xytext=(x[i_all] + 5.5, 4600),
                fontsize=7.5, color="#555555", ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color="#9A9186", lw=0.6, shrinkA=1, shrinkB=3, relpos=(0, 0.5)))
    med = float(d.slack_s.median())
    ax.axhline(med, color=pal.ref, lw=0.7, ls=(0, (4, 2.5)), zorder=1)
    ax.text(13, med + 180, f"中位数 {med:.1f} s", ha="left", va="bottom", fontsize=7.5, color="#555555")
    ax.set_xlim(0, len(d) + 1)
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80])
    ax.spines["bottom"].set_bounds(1, 80)
    ymax = 2000 * np.ceil(d.slack_s.max() / 2000)
    ax.set_ylim(0, ymax + 300)
    ax.set_yticks(np.arange(0, ymax + 1, 2000))
    ax.spines["left"].set_bounds(0, ymax)
    ax.set_xlabel("按余量升序的货箱序号")
    ax.set_ylabel("余量 / s")
    P.light_grid(ax, axis="y")
    handles = [Line2D([], [], color=pal.line[k], lw=0.8, marker="o", ms=4, mfc=pal.fill[k], mec=pal.line[k],
                      mew=0.8, label=KIND_FULL[k]) for k in D.KINDS]
    handles += [Line2D([], [], color="#6B6B6B", lw=1.2, marker="o", ms=4.2, mfc="#BDB6AC", mec="#6B6B6B", mew=0.8,
                       label="硬时限箱"),
                Line2D([], [], color="#6B6B6B", lw=0.6, marker="o", ms=3.6, mfc="white", mec="#6B6B6B", mew=0.8,
                       label="其余货箱"),
                Line2D([], [], ls="", marker="D", ms=3.6, mfc=DA.INK, mec="white", mew=0.5, label="硬时限余量"),
                Line2D([], [], color=pal.ref, lw=0.7, ls=(0, (4, 2.5)), label="余量中位数")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, fontsize=7.5,
                 handlelength=1.8, columnspacing=1.2)
    q = d.slack_s.quantile([0.25, 0.5, 0.75])
    stats = {"slack_min_s": round(float(d.slack_s.min()), 1), "slack_min_box": d.box_id[i_all],
             "slack_median_s": round(med, 1), "slack_max_s": round(float(d.slack_s.max()), 1),
             "slack_quartiles_s": [round(float(v), 1) for v in q],
             "skew": round(float(d.slack_s.skew()), 2),
             "hard_slack_min_s": round(float(hs.min()), 1), "hard_slack_min_boxes": d[hs <= hs.min() + 1e-6].box_id.tolist(),
             "hard_slack_median_s": round(float(hs.median()), 1),
             "lt_1000s": int((d.slack_s < 1000).sum()), "hard_lt_1000s": int((hs < 1000).sum())}
    P.save(fig, "q2", "Q2-15_余量排序棒棒糖图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-16 逐箱单元图
# ---------------------------------------------------------------------------
def q2_16():
    """80 箱一格一箱，按架次成列（按出发时刻排序，列下数字与 Q2-06 准备块内的架次编号一致）；同一架次内各站自下而上、
    站间留缝，列顶写访问的服务区。格色：色相 = 机型、明度 = 物资；深色描边 = 硬时限箱。"""
    sol = D.solution()
    bx = D.boxes()
    order = sorted(sol.sorties, key=lambda s: (s.start_s, s.drone_id))
    fig, ax, pal = P.figure("q2", (160, 78))
    ks = pal.extra["kind_shades"]
    sz, gap = 0.80, 0.32
    kord = {k: i for i, k in enumerate(D.KINDS)}
    tops = []
    for xi, s in enumerate(order):
        yb = 0.0
        for j, st in enumerate(s.stops):
            if j:
                yb += gap
            ids = sorted(st.box_ids, key=lambda b: (kord[bx.loc[b, "kind"]], b))
            for b in ids:
                hard = bool(np.isfinite(bx.loc[b, "hard_deadline_s"]))
                ax.add_patch(Rectangle((xi - sz / 2, yb + (1 - sz) / 2), sz, sz, fc=ks[s.type_id][bx.loc[b, "kind"]],
                                       ec=pal.line[s.type_id] if hard else "white", lw=1.0 if hard else 0.4, zorder=3))
                yb += 1.0
        tops.append(yb)
        ax.text(xi, yb + 0.25, "→".join(st.area_id for st in s.stops), rotation=90, ha="center", va="bottom",
                fontsize=6.5, color="#3A3A3A")
    ax.set_xlim(-0.8, len(order) - 0.2)
    ax.set_ylim(0, max(tops) + 3.9)
    ax.set_xticks(range(len(order)), [str(int(CA.sortie_short(s.sortie_id)[1:])) for s in order])
    ax.tick_params(axis="x", length=0, labelsize=7)
    ax.set_yticks(range(0, 8))
    ax.spines["left"].set_bounds(0, 7)
    ax.set_ylabel("箱数")
    ax.set_xlabel("架次编号")
    ax.spines["bottom"].set_visible(False)
    types = D.TYPES
    DA.matrix_legend(ax, types, D.KINDS, lambda t, k: ks[t][k], bbox=(0.02, 1.02, 0.40, 0.25),
                     col_labels={k: D.KIND_CN[k] for k in D.KINDS}, fontsize=7)
    handles = [Rectangle((0, 0), 1, 1, fc="#E4DED6", ec="#555555", lw=1.0, label="硬时限箱")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.02), fontsize=7.5, borderaxespad=0,
              handlelength=1.2, handleheight=1.0)
    s = D.sorties()
    stats = {"columns": [s_.sortie_id for s_ in order], "boxes_per_sortie": [int(sum(len(st.box_ids) for st in s_.stops))
                                                                        for s_ in order],
             "boxes_range": [int(s.n_boxes.min()), int(s.n_boxes.max())], "max_stops": int(s.n_stops.max()),
             "multi_stop": s[s.n_stops > 1].sortie_id.tolist(),
             "hard_per_sortie": {s_.sortie_id: int(sum(np.isfinite(bx.loc[b, "hard_deadline_s"]) for st in s_.stops
                                                       for b in st.box_ids)) for s_ in order}}
    P.save(fig, "q2", "Q2-16_逐箱单元图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-17 物资流向冲积图
# ---------------------------------------------------------------------------
def q2_17():
    """冲积图：物资类别 → 机型 → 服务区，流宽 = 质量（kg）；流的色相 = 机型、明度 = 物资（医疗最深 → 卫生用品最浅）。"""
    d = D.deliveries()
    paths = d.groupby(["kind", "type_id", "area_id"], as_index=False).weight_kg.sum().rename(
        columns={"type_id": "type", "area_id": "area", "weight_kg": "w"})
    # 服务区顺序：按主要机型（A、B、C）分块，块内按质量从大到小，减少交叉
    main_t = paths.groupby(["area", "type"]).w.sum().unstack(fill_value=0)
    area_order = sorted(main_t.index, key=lambda a: (D.TYPES.index(main_t.loc[a].idxmax()), -main_t.loc[a].sum()))
    axes_nodes = [D.KINDS, D.TYPES, area_order]
    cols = ["kind", "type", "area"]
    gap = 10.0
    fig, ax, pal = P.figure("q2", (160, 112))
    shades = pal.extra["kind_shades"]
    X = [0.0, 1.0, 2.0]
    W = [0.07, 0.21, 0.10]
    lay = [DA.stack(nodes, paths.groupby(cols[k]).w.sum().to_dict(), gap if k != 2 else 5.5)
           for k, nodes in enumerate(axes_nodes)]
    rank = [{n: i for i, n in enumerate(nodes)} for nodes in axes_nodes]

    def side(k, which):
        pos, other = {}, (k - 1 if which == "in" else k + 1)
        far = k + 1 if which == "in" else k - 1
        for node, grp in paths.groupby(cols[k]):
            keys = sorted(((rank[other][r[cols[other]]] if 0 <= other < 3 else 0,
                            rank[far][r[cols[far]]] if 0 <= far < 3 else 0, rank[0][r["kind"]]), i)
                          for i, r in grp.iterrows())
            top = lay[k][node][1]
            for _, i in keys:
                pos[i] = (top - paths.loc[i, "w"], top)
                top -= paths.loc[i, "w"]
        return pos

    outs = [side(k, "out") for k in range(2)]
    ins = [None] + [side(k, "in") for k in range(1, 3)]
    for k in range(2):
        for i, r in paths.iterrows():
            (a0, b0), (a1, b1) = outs[k][i], ins[k + 1][i]
            DA.band(ax, X[k] + W[k] / 2, X[k + 1] - W[k + 1] / 2, a0, b0, a1, b1, shades[r["type"]][r["kind"]],
                    alpha=0.82, zorder=1 + 0.001 * i)
    grey = {"MED": "#6F675E", "WAT": "#9A9186", "FOD": "#C3BBB0", "HYG": "#DDD7CE"}
    for k, nodes in enumerate(axes_nodes):
        for nd in nodes:
            lo, hi = lay[k][nd]
            if k == 0:
                fc, ec = grey[nd], "none"
            elif k == 1:
                fc, ec = pal.fill[nd], pal.line[nd]
            else:
                fc, ec = "#EFEDEA", "#B3ABA0"
            ax.add_patch(Rectangle((X[k] - W[k] / 2, lo), W[k], hi - lo, fc=fc, ec=ec, lw=0.6, zorder=3))
            mid = (lo + hi) / 2
            if k == 0:
                ax.text(X[k] - W[k] / 2 - 0.04, mid, f"{KIND_FULL[nd]}\n{hi - lo:.0f} kg", ha="right", va="center",
                        fontsize=7.5, linespacing=1.15)
            elif k == 1:
                n = int((D.sorties().type_id == nd).sum())
                ax.text(X[k], mid, f"{nd} 型\n{hi - lo:.0f} kg\n{n} 架次", ha="center", va="center", fontsize=7.5,
                        zorder=4, linespacing=1.2, gid="inside")
            else:
                ax.text(X[k] + W[k] / 2 + 0.035, mid, f"{nd}  {hi - lo:.0f} kg", ha="left", va="center", fontsize=7)
    ys = [v for lk in lay for v in sum(lk.values(), ())]
    for k, name in enumerate(["物资类别", "机型", "服务区"]):
        ax.text(X[k], max(ys) + 12, name, ha="center", va="bottom", fontsize=8, color="#555555")
    ax.set_xlim(-0.52, 2.55)
    ax.set_ylim(min(ys) - 6, max(ys) + 46)
    ax.set_axis_off()
    DA.matrix_legend(ax, D.TYPES, D.KINDS, lambda t, k: shades[t][k], bbox=(0.0, 1.0, 0.36, 0.12),
                     col_labels={k: D.KIND_CN[k] for k in D.KINDS}, fontsize=7)
    kt = d.groupby(["type_id", "kind"]).weight_kg.sum()
    stats = {"total_kg": float(d.weight_kg.sum()), "kg_by_type": d.groupby("type_id").weight_kg.sum().to_dict(),
             "share_by_type_pct": (100 * d.groupby("type_id").weight_kg.sum() / d.weight_kg.sum()).round(1).to_dict(),
             "kg_by_type_kind": {f"{t}-{k}": float(v) for (t, k), v in kt.items()},
             "kg_by_kind": d.groupby("kind").weight_kg.sum().to_dict(),
             "areas_by_types": {a: "".join(sorted(g.type_id.unique())) for a, g in d.groupby("area_id")},
             "area_order": area_order, "paths": int(len(paths))}
    P.save(fig, "q2", "Q2-17_物资流向冲积图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-18 服务区 × 时段千层面图
# ---------------------------------------------------------------------------
def q2_18():
    """千层面图：行 = 服务区（按该区最紧的硬时限分组，组内按首次送达时刻），列 = 10 min 时段，颜色 = 该时段送达箱数；
    右侧括号标出各组的硬时限。"""
    d = D.deliveries()
    g = d.groupby("area_id").agg(dl=("hard_deadline_s", "min"), first=("done_s", "min"))
    order = g.sort_values(["dl", "first"]).index.tolist()
    bins = np.arange(0, 6001, 600)
    m = np.zeros((len(order), len(bins) - 1), int)
    for i, a in enumerate(order):
        m[i] = np.histogram(d[d.area_id == a].done_s, bins=bins)[0]
    fig, ax, pal = P.figure("q2", (160, 92))
    from matplotlib.colors import LinearSegmentedColormap
    vmax = int(m.max())
    cmap = LinearSegmentedColormap.from_list("q", pal.seq[24:])
    mm = np.ma.masked_equal(m, 0)
    cmap.set_bad("white")
    im = ax.imshow(mm, cmap=cmap, vmin=0.5, vmax=vmax + 0.5, aspect="auto", interpolation="nearest",
                   extent=(bins[0], bins[-1], len(order) - 0.5, -0.5))
    ax.set_facecolor("white")
    for i in range(len(order)):
        for j in range(len(bins) - 1):
            if m[i, j]:
                c = cmap((m[i, j] - 0.5) / vmax)
                lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
                ax.text((bins[j] + bins[j + 1]) / 2, i, str(m[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if lum < 0.55 else "#333333", gid="inside")
    # 网格：白色细线分隔单元格；组间加粗
    for x in bins:
        ax.axvline(x, color="white", lw=0.8, zorder=2)
    for i in range(len(order) + 1):
        ax.axhline(i - 0.5, color="#ECE9E4", lw=0.6, zorder=1.5)
    grp = g.loc[order].dl.values
    for i in range(1, len(order)):
        if grp[i] != grp[i - 1]:
            ax.axhline(i - 0.5, color="#8C857A", lw=0.9, zorder=2.5)
    # 硬时限 3600 s 竖线（只画在该组的行上）
    for dl in sorted(set(grp)):
        rows = [i for i in range(len(order)) if grp[i] == dl]
        if dl <= bins[-1]:
            ax.plot([dl, dl], [min(rows) - 0.5, max(rows) + 0.5], color=DA.INK, lw=1.1, ls=(0, (3, 1.8)),
                    zorder=3, label="_legend_dl")
        y0, y1 = min(rows) - 0.4, max(rows) + 0.4
        xb = bins[-1] + 120
        ax.plot([xb, xb + 60, xb + 60, xb], [y0, y0, y1, y1], color="#8C857A", lw=0.7, clip_on=False,
                label="_legend_brace")
        ax.text(xb + 120, (y0 + y1) / 2, f"硬时限\n{dl:.0f} s", ha="left", va="center", fontsize=7,
                linespacing=1.15, clip_on=False)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xticks(bins[::1])
    ax.set_xticklabels([str(b) if b % 1200 == 0 else "" for b in bins])
    ax.set_yticks(range(len(order)), order)
    ax.tick_params(length=0, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("时刻 / s")
    cb = P.colorbar(fig, im, ax, ticks=list(range(1, vmax + 1, 2)), label="送达箱数 / 箱", match_axes=True,
                    shrink=0.72, pad=0.16, width=0.022)
    cb.ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], color=DA.INK, lw=1.1, ls=(0, (3, 1.8)), label="硬时限 3600 s")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.5, borderaxespad=0,
              handlelength=2.0)
    stats = {"order": order, "deadline_group_s": {a: float(g.loc[a, "dl"]) for a in order},
             "first_delivery_s": g.loc[order, "first"].round(1).to_dict(), "max_cell": vmax,
             "boxes_before_3600_in_3600_group": int(sum(m[i, :6].sum() for i in range(len(order)) if grp[i] == 3600)),
             "boxes_in_3600_group": int(sum(m[i].sum() for i in range(len(order)) if grp[i] == 3600)),
             "early_but_loose": [a for a in order if g.loc[a, "dl"] > 3600 and g.loc[a, "first"] < 3600]}
    P.save(fig, "q2", "Q2-18_服务区时段千层面图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-19 期望时间日历华夫图
# ---------------------------------------------------------------------------
def q2_19():
    """80 箱按期望送达档（列）× 服务区（行）摆放，一格一箱；颜色 = 物资，深色描边 = 硬时限箱，圆点 = 首批箱。
    列宽随该档最大箱数变化，列底写该档箱数与其中的硬时限箱数。"""
    b = D.boxes().reset_index()
    kord = {k: i for i, k in enumerate(D.KINDS)}
    b["ko"] = b.kind.map(kord)
    areas = sorted(b.area_id.unique())
    width = {lv: max(2, int(b[b.expected_s == lv].groupby("area_id").size().max())) for lv in LEVELS}
    x0, cur = {}, 0.0
    for lv in LEVELS:
        x0[lv] = cur
        cur += width[lv] + 0.9
    fig, ax, pal = P.figure("q2", (160, 104))
    s = 0.80
    for i, a in enumerate(areas):
        y = -i
        for lv in LEVELS:
            ax.add_patch(Rectangle((x0[lv] - 0.12, y - 0.5 + 0.06), width[lv] + 0.24, 0.88, fc="#F6F4F1", ec="none",
                                   zorder=1))
            g = b[(b.area_id == a) & (b.expected_s == lv)].sort_values(["ko", "seq"])
            for j, r in enumerate(g.itertuples()):
                hard = bool(np.isfinite(r.hard_deadline_s))
                ax.add_patch(Rectangle((x0[lv] + j + (1 - s) / 2, y - s / 2), s, s, fc=pal.fill[r.kind],
                                       ec=pal.line[r.kind] if hard else "none", lw=1.1 if hard else 0, zorder=2))
                if r.is_first:
                    ax.plot(x0[lv] + j + 0.5, y, ls="", marker="o", ms=2.4, mfc="#3A3A3A", mec="none", zorder=3)
    ax.set_xlim(-0.4, cur - 0.5)
    ax.set_ylim(-len(areas) + 0.4, 0.62)
    ax.set_aspect("equal")
    ax.set_yticks(-np.arange(len(areas)), areas)
    cnt = b.groupby("expected_s").size()
    hard = b[b.hard_deadline_s.notna()].groupby("expected_s").size()
    ax.set_xticks([x0[lv] + width[lv] / 2 for lv in LEVELS], [f"{lv} s\n{cnt.get(lv, 0)} 箱" for lv in LEVELS])
    ax.tick_params(axis="both", length=0, labelsize=7.5)
    ax.tick_params(axis="x", pad=3)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("期望送达时刻")
    handles = [Rectangle((0, 0), 1, 1, fc=pal.fill[k], ec="none", label=KIND_FULL[k]) for k in D.KINDS]
    handles += [Line2D([], [], ls="", marker="o", ms=3.0, mfc="#3A3A3A", mec="none", label="首批箱"),
                Rectangle((0, 0), 1, 1, fc="white", ec="#4A4A4A", lw=1.1, label="有硬时限")]
    fig.legend(handles=handles, labels=[h.get_label() for h in handles], loc="outside upper center", ncol=6,
               fontsize=7.5, handlelength=1.2, handleheight=1.0, columnspacing=1.2, borderaxespad=0.2)
    hd = b[b.hard_deadline_s.notna()]
    stats = {"per_level": {int(lv): int(cnt.get(lv, 0)) for lv in LEVELS},
             "hard_per_expected_level": {int(lv): int(hard.get(lv, 0)) for lv in LEVELS},
             "hard_deadline_counts": {int(k): int(v) for k, v in hd.groupby("hard_deadline_s").size().items()},
             "first_boxes": int(b.is_first.sum()), "hard_boxes": int(len(hd)),
             "levels_per_area": {a: sorted(int(v) for v in g.expected_s.unique()) for a, g in b.groupby("area_id")},
             "col_width": {int(k): v for k, v in width.items()}}
    P.save(fig, "q2", "Q2-19_期望时间日历华夫图", stats=stats)


FIGS = [("Q2-13", q2_13), ("Q2-14", q2_14), ("Q2-15", q2_15), ("Q2-16", q2_16), ("Q2-17", q2_17),
        ("Q2-18", q2_18), ("Q2-19", q2_19)]
