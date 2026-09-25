"""问题四 C 组：缺口原因（Q4-10 ~ Q4-15）。"""
from __future__ import annotations

import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from common import plot as P
from q4 import calc_a as CA
from q4 import data as D
from q4 import draw_a as DA

# 有缺口的资源类（Q4-10 逐类出图；正文用 K = 2 的 B 型机）
GAP_RES = {2: ["UB", "UC", "BC", "R"], 3: ["UA", "UB", "UC", "BA", "R"]}


# ---------------------------------------------------------------------------
# Q4-10 占用剖面峰值错位图
# ---------------------------------------------------------------------------
def _profile_figure(k: int, res: str):
    """主图：各组在用数量按组堆叠（阶梯面积），黑线 = 不分组的联合剖面，虚线 = 库存；
    横轴下方色条 = 各组取到自身峰值的时段。右侧边栏：各组峰值逐组堆叠 = 分组后所需数量，超出库存部分加斜线。"""
    pr = CA.profiles(k, res)
    t, groups, joint = pr["grid"], pr["groups"], pr["joint"]
    fig, (ax, bx), pal = P.subplots("q4", (107, 66), 1, 2, sharey=True,
                                    gridspec_kw={"width_ratios": [6.2, 1.0], "wspace": 0.03})
    unit = CA.UNIT[res]
    hatch = pal.extra["hatches"]["shortage"]
    tend = float(np.ceil((pr["t_end"] + 1) / 500) * 500)
    tt = np.r_[t, tend]
    base = np.zeros(len(t))
    for g, y in enumerate(groups, 1):
        top = base + y
        ax.fill_between(tt, np.r_[base, base[-1]], np.r_[top, top[-1]], step="post", color=DA.gfill(pal, g),
                        alpha=0.9, lw=0, zorder=2)
        if y.any():
            ax.step(tt, np.r_[top, top[-1]], where="post", color="white", lw=0.6, zorder=2.5, label="_legend_sep")
        base = top
    ax.step(tt, np.r_[joint, joint[-1]], where="post", color="#1F1F1F", lw=1.2, zorder=4)
    stock = pr["stock"]
    for a in (ax, bx):
        a.axhline(stock, color=DA.STOCK_C, lw=0.9, ls=(0, (4, 2)), zorder=3.5)
    # 横轴下方：各组取到自身峰值的时段（峰值错位 = 这些时段互不重合）
    ymax = max(pr["need"], int(pr["peak_of_sum"])) + 0.7
    sc = ymax / 4.7                                      # 色条按纵轴范围缩放，各图中的实际尺寸一致
    rug_h, rug_gap, rug0 = 0.15 * sc, 0.07 * sc, -0.36 * sc
    used = [g for g, y in enumerate(groups, 1) if y.any()]
    for j, g in enumerate(used):
        yy = rug0 - j * (rug_h + rug_gap)
        for a0, a1 in CA.peak_windows(tt, np.r_[groups[g - 1], 0]):
            ax.add_patch(Rectangle((a0, yy - rug_h / 2), a1 - a0, rug_h, fc=DA.gfill(pal, g), ec=DA.gline(pal, g),
                                   lw=0.5, zorder=3))
    ymin = rug0 - (len(used) - 1) * (rug_h + rug_gap) - rug_h / 2 - 0.1 * sc
    ax.text(-0.012, rug0 - (len(used) - 1) * (rug_h + rug_gap) / 2, "峰值时段", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=6.8, color="#555555")
    need = pr["need"]
    ax.set_xlim(0, tend)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(range(0, int(ymax) + 1))
    ax.spines["left"].set_bounds(0, int(ymax))
    ax.set_xlabel("时刻 / s")
    ax.set_ylabel(f"在用数量 / {unit}")
    ax.axhline(0, color="#3A3A3A", lw=0.6, zorder=3.6)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.grid(axis="y", color="#EEEBE7", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    # 右侧边栏：各组峰值之和
    b0, w = 0.0, 0.62
    for g, p in enumerate(pr["peaks"], 1):
        if p <= 0:
            continue
        bx.add_patch(Rectangle((-w / 2, b0), w, p, fc=DA.gfill(pal, g), ec="white", lw=0.8, zorder=2))
        bx.text(0, b0 + p / 2 if not (b0 < stock < b0 + p and abs(b0 + p / 2 - stock) < 0.3) else b0 + (stock - b0) / 2,
                f"{p}", ha="center", va="center", fontsize=7, zorder=5,
                path_effects=[pe.withStroke(linewidth=1.8, foreground=DA.gfill(pal, g))])
        b0 += p
    if need > stock:
        bx.add_patch(Rectangle((-w / 2, stock), w, need - stock, fc="none", ec="none", hatch=hatch, lw=0, zorder=3))
        mech = "峰值错位" if pr["misalign"] >= pr["dup"] else "共享复制"
        bx.text(w / 2 + 0.12, 0.5 * (stock + need), f"缺 {need - stock}\n{mech}", ha="left", va="center", fontsize=6.8,
                linespacing=1.15)
    bx.set_xlim(-0.55, 1.9)
    bx.set_xticks([0], ["各组\n峰值"])
    bx.tick_params(axis="x", length=0, labelsize=7, pad=2)
    bx.tick_params(axis="y", left=False)
    for sp in ("left", "bottom"):
        bx.spines[sp].set_visible(False)
    handles = [Patch(fc=DA.gfill(pal, g), ec="none") for g in used]
    labels = [DA.gname(g) for g in used]
    handles += [Line2D([], [], color="#1F1F1F", lw=1.2), Line2D([], [], color=DA.STOCK_C, lw=0.9, ls=(0, (4, 2))),
                Patch(fc="white", ec=DA.INK, lw=0.5, hatch=hatch)]
    labels += ["不分组", "库存", "缺口"]
    P.legend_fig(fig, handles, labels, ncol=len(handles), fontsize=7.5, handlelength=1.5, columnspacing=1.1)
    win = {g: [[round(a, 1), round(b, 1)] for a, b in CA.peak_windows(tt, np.r_[y, 0])]
           for g, y in enumerate(groups, 1) if y.any()}
    stats = {"K": k, "res": res, "peaks": pr["peaks"], "need": need, "joint_peak": pr["joint_peak"],
             "peak_of_sum": pr["peak_of_sum"], "stock": stock, "misalignment": pr["misalign"],
             "sharing_duplication": pr["dup"], "gap": pr["gap"], "peak_windows_s": win, "t_end_s": pr["t_end"]}
    P.save(fig, "q4", f"Q4-10_占用剖面峰值错位图_K{k}_{res}", stats=stats)


def _q4_10_factory(k, res):
    def f():
        _profile_figure(k, res)
    f.__name__ = f"q4_10_K{k}_{res}"
    return f


Q4_10 = [("Q4-10", _q4_10_factory(k, r)) for k in (2, 3) for r in GAP_RES[k]]



# ---------------------------------------------------------------------------
# Q4-11 冗余分解瀑布图
# ---------------------------------------------------------------------------
def q4_11():
    """以不分组（联合需求 = 库存，冗余为 0）为起点：加峰值错位、加共享复制得到冗余，减去库存富余能吸收的部分得到缺口；
    每根条按资源类堆叠（色相 = 机型，明度区分运输机与电池，中继类为暖灰）。左 K = 2，右 K = 3。"""
    fig, ax, pal = P.figure("q4", (160, 80))
    col = DA.res_colors(pal)
    order = list(D.RES)
    steps = ["峰值错位", "共享复制", "冗余", "富余吸收", "缺口"]
    x0, bw = 0.0, 0.62
    xt, xl, heads, stats = [], [], [], {}
    for k in (2, 3):
        dec = CA.decomposition(k)
        mis = dec.peak_misalignment.astype(int)
        dup = dec.sharing_duplication.astype(int)
        red = dec.redundancy.astype(int)
        gap = dec.gap.astype(int)
        absb = red - gap
        M, U, R_, G = int(mis.sum()), int(dup.sum()), int(red.sum()), int(gap.sum())
        spec = [(mis, 0.0, "+"), (dup, float(M), "+"), (red, 0.0, ""), (absb, float(G), "−"), (gap, 0.0, "")]
        xs = [x0 + i for i in range(len(steps))]
        for i, (vals, base, sign) in enumerate(spec):
            b = base
            for r in order:
                v = int(vals[r])
                if v <= 0:
                    continue
                fc = col[r][0]
                if sign == "−":                      # 被库存富余吸收的冗余：虚线框、浅填充
                    ax.add_patch(Rectangle((xs[i] - bw / 2, b), bw, v, fc=fc, ec=pal.line["base"], lw=0.8,
                                           ls=(0, (2.5, 1.5)), alpha=0.6, zorder=3))
                else:
                    ax.add_patch(Rectangle((xs[i] - bw / 2, b), bw, v, fc=fc, ec="white", lw=0.8, zorder=3))
                if steps[i] == "缺口":
                    ax.add_patch(Rectangle((xs[i] - bw / 2, b), bw, v, fc="none", ec="none",
                                           hatch=pal.extra["hatches"]["shortage"], lw=0, zorder=3.2))
                b += v
            tot = int(vals.sum())
            top = base + tot
            ax.text(xs[i], top + 0.25, f"{sign}{tot}", ha="center", va="bottom", fontsize=7.5, color="#2F2F2F")
        # 台阶连线
        for i, yv in enumerate([M, M + U, R_, G]):
            ax.plot([xs[i] + bw / 2, xs[i + 1] - bw / 2], [yv, yv], color="#9A9489", lw=0.6, ls=(0, (2, 1.5)),
                    zorder=2)
        xt += xs
        xl += steps
        heads.append((0.5 * (xs[0] + xs[-1]), k, G, R_))
        stats[k] = {"misalignment": {r: int(mis[r]) for r in order if mis[r]},
                    "duplication": {r: int(dup[r]) for r in order if dup[r]},
                    "redundancy": R_, "absorbed_by_surplus": {r: int(absb[r]) for r in order if absb[r]},
                    "gap": {r: int(gap[r]) for r in order if gap[r]}, "gap_total": G,
                    "mis_total": M, "dup_total": U}
        x0 += len(steps) + 0.9
    ymax = max(v["redundancy"] for v in stats.values())
    for xc, k, _G, _R in heads:
        ax.text(xc, ymax + 2.0, f"K = {k}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xt, xl)
    ax.tick_params(axis="x", length=0, labelsize=7.5)
    ax.set_xlim(xt[0] - 0.6, xt[-1] + 0.6)
    ax.set_ylim(0, ymax + 3.2)
    ytop = int(np.ceil(ymax / 2) * 2)
    ax.set_yticks(range(0, ytop + 1, 2))
    ax.spines["left"].set_bounds(0, ytop)
    ax.set_ylabel("件数 / 件")
    P.light_grid(ax, "y")
    seen = {r for v in stats.values() for d in ("misalignment", "duplication") for r in v[d]}
    blank = Line2D([], [], color="none")

    def item(r):                                         # 未出现的资源类留空位，保持"上行机体、下行电池"的排布
        return (Patch(fc=col[r][0], ec="white", lw=0.5), D.RES_SHORT[r]) if r in seen else (blank, "")
    rows = [item(r) for r in ("UA", "UB", "UC", "R")]
    rows.append((Patch(fc=col["M"][0], ec=pal.line["base"], lw=0.8, ls=(0, (2.5, 1.5)), alpha=0.6), "被富余吸收"))
    rows += [item(r) for r in ("BA", "BB", "BC", "M")]
    rows.append((Patch(fc="white", ec=DA.INK, lw=0.5, hatch=pal.extra["hatches"]["shortage"]), "缺口"))
    P.legend_fig(fig, [h for h, _ in rows], [lb for _, lb in rows], ncol=5, fontsize=7.5, handlelength=1.5,
                 columnspacing=1.3)
    P.save(fig, "q4", "Q4-11_冗余分解瀑布图", stats=stats)




# ---------------------------------------------------------------------------
# Q4-12 Shapley 归因堆叠条
# ---------------------------------------------------------------------------
def q4_12():
    """每行一个超节点（同架次服务区合并），按 Shapley 值合计降序；横向堆叠 8 类资源的 Shapley 值（各除以该类库存）；
    空心菱形 = 该超节点单独执行所需（同样按库存归一化）。各行合计 = 联合需求按库存归一化之和。"""
    st = CA.shapley_table().sort_values("norm_total", ascending=False)
    fig, ax, pal = P.figure("q4", (160, 92))
    col = DA.res_colors(pal)
    order = ["UA", "UB", "UC", "BA", "BB", "BC", "R", "M"]
    y = np.arange(len(st))[::-1].astype(float)
    for yi, (_i, r) in zip(y, st.iterrows(), strict=True):
        left = 0.0
        for res in order:
            v = float(r[f"norm_{res}"])
            if v <= 1e-9:
                continue
            ax.barh(yi, v, 0.62, left=left, color=col[res][0], ec="white", lw=0.6, zorder=3)
            left += v
        ax.text(left + 0.04, yi, f"{r.norm_total:.2f}", ha="left", va="center", fontsize=7.2, color="#2F2F2F")
        ax.plot(r.alone_norm, yi, ls="", marker="D", ms=4.6, mfc="white", mec="#5B544C", mew=0.9, zorder=4)
        ax.plot([left + 0.42, r.alone_norm - 0.07], [yi, yi], color="#CFC8BE", lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
    ax.set_yticks(y, ["、".join(a) for a in st.areas])
    ax.tick_params(axis="y", length=0, labelsize=7.2)
    ax.spines["left"].set_visible(False)
    xmax = float(np.ceil(st.alone_norm.max() * 2) / 2)
    ax.set_xlim(0, xmax + 0.1)
    ax.set_xticks(np.arange(0, xmax + 0.01, 0.5))
    ax.spines["bottom"].set_bounds(0, xmax)
    ax.set_ylim(-0.6, len(st) - 0.4)
    ax.set_xlabel("按库存归一化的资源量")
    ax.grid(axis="x", color="#EEEBE7", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    tb = D.tables()
    tot = float((tb.joint / tb.stock).sum())
    ax.text(0.985, 0.04, f"各行 Shapley 值合计 {st.norm_total.sum():.2f} = 联合需求（按库存归一化）",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#555555")
    handles = [Patch(fc=col[r][0], ec="white", lw=0.5) for r in ("UA", "UB", "UC", "R", "BA", "BB", "BC", "M")]
    labels = [D.RES_SHORT[r] for r in ("UA", "UB", "UC", "R", "BA", "BB", "BC", "M")]
    handles.insert(4, Line2D([], [], ls="", marker="D", ms=4.6, mfc="white", mec="#5B544C", mew=0.9))
    labels.insert(4, "单独执行所需")
    handles.append(Line2D([], [], color="white"))
    labels.append("")
    P.legend_fig(fig, handles, labels, ncol=5, fontsize=7.5, handlelength=1.5, columnspacing=1.3)
    stats = {"order": ["+".join(a) for a in st.areas], "shapley_norm": {"+".join(a): round(float(v), 4)
                                                                        for a, v in zip(st.areas, st.norm_total, strict=True)},
             "alone_norm": {"+".join(a): round(float(v), 4) for a, v in zip(st.areas, st.alone_norm, strict=True)},
             "sum_shapley_norm": round(float(st.norm_total.sum()), 4), "joint_norm": round(tot, 4),
             "shapley_raw": {"+".join(a): {res: round(float(r[f"phi_{res}"]), 4) for res in order}
                             for a, (_, r) in zip(st.areas, st.iterrows(), strict=True)}}
    P.save(fig, "q4", "Q4-12_Shapley归因堆叠条", stats=stats)




# ---------------------------------------------------------------------------
# Q4-13 组超额热图
# ---------------------------------------------------------------------------
def q4_13():
    """行 = 本文方案各组（上 K = 2、下 K = 3），列 = 8 类资源，格色 = 组超额 e = v(G) − Σ_{i∈G} φ_i
    （冗余在各组间的精确分摊，同一 K 下各组之和 = 该类冗余）；右列为各组合计。"""
    from matplotlib.colors import LinearSegmentedColormap

    ge = D.table("q4_group_excess.csv")
    order = ["UA", "UB", "UC", "BA", "BB", "BC", "R", "M"]
    rows = [(2, 1), (2, 2), None, (3, 1), (3, 2), (3, 3)]
    mat = np.full((len(rows), len(order)), np.nan)
    for i, kg in enumerate(rows):
        if kg is None:
            continue
        r = ge[(ge.K == kg[0]) & (ge.group == kg[1])].iloc[0]
        mat[i] = [max(float(r[f"excess_{c}"]), 0.0) for c in order]
    fig, ax, pal = P.figure("q4", (107, 66))
    cmap = LinearSegmentedColormap.from_list("w", pal.extra["seq_warm"])
    vmax = float(np.ceil(np.nanmax(mat) * 4) / 4)
    im = ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    P.clean_heatmap(ax, lw=1.0)
    ax.set_yticks([])
    for i, kg in enumerate(rows):
        if kg is None:
            continue
        for j in range(len(order)):
            v = mat[i, j]
            ax.text(j, i, DA.fmt_num(v), ha="center", va="center", fontsize=7,
                    color="white" if v > 0.62 * vmax else "#2F2F2F")
        ax.add_patch(Rectangle((-0.94, i - 0.18), 0.28, 0.36, fc=DA.gfill(pal, kg[1]), ec=DA.gline(pal, kg[1]),
                               lw=0.6, clip_on=False))
        ax.text(-1.05, i, DA.gname(kg[1]), ha="right", va="center", fontsize=7.5)
        ax.text(len(order) - 0.35, i, DA.fmt_num(float(np.nansum(mat[i]))), ha="left", va="center", fontsize=7.5)
    cmp = CA.compare_k()
    for k, (i0, i1) in ((2, (0, 1)), (3, (3, 5))):
        ax.text(-2.35, 0.5 * (i0 + i1), f"K = {k}\n冗余 {int(cmp.loc[k, 'redundancy_total'])}", ha="right",
                va="center", fontsize=7.5, linespacing=1.2)
    ax.text(len(order) - 0.35, -0.85, "合计", ha="left", va="center", fontsize=7.5)
    # 列标题：两层（大类 / 机型）
    tick = {"UA": "A", "UB": "B", "UC": "C", "BA": "A", "BB": "B", "BC": "C", "R": "机体", "M": "能源"}
    ax.set_xticks(range(len(order)), [tick[c] for c in order])
    ax.xaxis.set_ticks_position("top")
    ax.tick_params(axis="x", labelsize=7.5, pad=2)
    for (x0, x1), nm in (((0, 2), "运输机"), ((3, 5), "电池"), ((6, 7), "中继")):
        ax.annotate(nm, (0.5 * (x0 + x1), 1.0), xycoords=("data", "axes fraction"), xytext=(0, 14),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
        ax.annotate("", (x0 - 0.4, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 12.5),
                    textcoords="offset points", arrowprops=dict(arrowstyle="-", lw=0))
    cb = P.colorbar(fig, im, ax, label="组超额 / 件", orientation="horizontal", pad=0.06, shrink=0.7)
    cb.ax.tick_params(labelsize=7.5)
    stats = {f"K{kg[0]}-G{kg[1]}": {c: round(float(mat[i, j]), 4) for j, c in enumerate(order)}
             for i, kg in enumerate(rows) if kg is not None}
    for i, kg in enumerate(rows):
        if kg is not None:
            stats[f"K{kg[0]}-G{kg[1]}"]["total"] = round(float(np.nansum(mat[i])), 4)
    stats["redundancy"] = {k: int(cmp.loc[k, "redundancy_total"]) for k in (2, 3)}
    P.save(fig, "q4", "Q4-13_组超额热图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-14 子集超额图
# ---------------------------------------------------------------------------
def q4_14():
    """1 023 个非空超节点子集：横轴 = 子集包含的超节点数（加抖动），纵轴 = 超额 e(S) = v(S) − Σ_{i∈S} φ_i（8 类相加，件）。
    灰点为全部子集；本文方案各组：实心 = K = 2，空心 = K = 3（颜色 = 组）。任一划分的冗余 = 各组超额之和。"""
    se = CA.subset_excess()
    fig, ax, pal = P.figure("q4", (107, 80))
    rng = np.random.default_rng(7)
    xj = se["size"].values + rng.uniform(-0.3, 0.3, len(se))
    ax.scatter(xj, se.excess, s=6, c="#B3ABA0", alpha=0.45, lw=0, zorder=2)
    marks, text = {}, {}
    for k in (2, 3):
        vals = []
        for g, m in enumerate(CA.masks(k), 1):
            r = se[se["mask"] == m].iloc[0]
            same = se[se["size"] == r["size"]]
            pct = float((same.excess < r.excess - 1e-9).mean() * 100)
            vals.append(float(r.excess))
            marks[f"K{k}-G{g}"] = {"size": int(r["size"]), "excess": round(float(r.excess), 4),
                                   "pct_lower_same_size": round(pct, 1), "n_same_size": int(len(same))}
            dx = {2: -0.12, 3: 0.12}[k]
            ax.plot(r["size"] + dx, r.excess, ls="", marker="o", ms=6.5,
                    mfc=DA.gfill(pal, g) if k == 2 else "white", mec=DA.gline(pal, g), mew=1.2, zorder=5)
        text[k] = vals
    ax.set_xlim(0.4, 10.6)
    ax.set_xticks(range(1, 11))
    ymax = float(np.ceil(se.excess.max()))
    ax.set_ylim(-0.3, ymax + 0.5)
    ax.spines["left"].set_bounds(0, ymax)
    ax.set_xlabel("子集包含的超节点数")
    ax.set_ylabel("子集超额 / 件")
    P.light_grid(ax, "y")
    lines = []
    for k in (2, 3):
        cmpk = int(CA.compare_k().loc[k, "redundancy_total"])
        lines.append(f"K = {k}：" + " + ".join(f"{v:.2f}" for v in text[k]) + f" = {cmpk}")
    ax.text(0.99, 0.955, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=7,
            linespacing=1.35, color="#3A3A3A")
    handles = [Line2D([], [], ls="", marker="o", ms=4, mfc="#B3ABA0", mec="none", alpha=0.7)]
    labels = ["全部子集"]
    for g in (1, 2, 3):
        handles.append(Line2D([], [], ls="", marker="o", ms=6, mfc=DA.gfill(pal, g), mec=DA.gline(pal, g), mew=1.1))
        labels.append(DA.gname(g))
    handles += [Line2D([], [], ls="", marker="o", ms=6, mfc="#8C857B", mec="#5B544C", mew=1.1),
                Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec="#5B544C", mew=1.1)]
    labels += ["实心 K = 2", "空心 K = 3"]
    P.legend_fig(fig, handles, labels, ncol=6, fontsize=7.2, handlelength=1.0, columnspacing=0.9)
    stats = {"groups": marks, "n_subsets": int(len(se)),
             "excess_range": [round(float(se.excess.min()), 4), round(float(se.excess.max()), 4)],
             "median_by_size": {int(s_): round(float(v), 3) for s_, v in se.groupby("size").excess.median().items()},
             "min_by_size": {int(s_): round(float(v), 3) for s_, v in se.groupby("size").excess.min().items()}}
    P.save(fig, "q4", "Q4-14_子集超额图", stats=stats)


# ---------------------------------------------------------------------------
# Q4-15 协同增益网络
# ---------------------------------------------------------------------------
def _synergy_net(k: int, name: str):
    """节点 = 超节点（放在所含服务区的形心），面积 ∝ Shapley 值（按库存归一化），填色 = 本文方案的组；
    边 = 两两合并为一组可省的资源（按库存归一化），边越粗越深可省越多；只画可省量 > 0 的边。"""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import FancyArrowPatch, Polygon

    from common import geo

    tb = D.tables()
    st = CA.shapley_table()
    gon = CA.group_of_node(k)
    xy = CA.area_xy()
    fig, ax, pal = P.figure("q4", (107, 96))
    b = geo.boundary_xy()
    ax.add_patch(Polygon(b, closed=True, fc="#F6F4F1", ec="#B8B0A4", lw=0.8, zorder=0))
    ed = D.table("q4_synergy_edges.csv")
    ed = ed[ed.synergy_stock_norm > 1e-9].sort_values("synergy_stock_norm")
    smax = float(ed.synergy_stock_norm.max())
    cmap = LinearSegmentedColormap.from_list("gray_seq", ["#E2DDD6", "#8C857B", "#2F2B26"])
    norm = Normalize(0, smax)
    cen = {i: CA.node_centroid(i) for i in range(tb.n)}
    for e in ed.itertuples():
        i, j = int(e.i) - 1, int(e.j) - 1
        v = float(e.synergy_stock_norm)
        ax.add_patch(FancyArrowPatch(cen[i], cen[j], connectionstyle="arc3,rad=0.14", arrowstyle="-",
                                     lw=0.5 + 3.4 * v / smax, color=cmap(norm(v)), zorder=1 + v / smax,
                                     shrinkA=0, shrinkB=0, capstyle="round"))
    for i in range(tb.n):                                   # 多区超节点：成员服务区与形心的连线
        g = gon[i]
        if len(tb.nodes[i]) > 1:
            for a in tb.nodes[i]:
                ax.plot([cen[i][0], xy.loc[a, "lon"]], [cen[i][1], xy.loc[a, "lat"]], color=DA.gline(pal, g), lw=0.6,
                        ls=(0, (2, 1.2)), zorder=4, solid_capstyle="round")
                ax.plot(xy.loc[a, "lon"], xy.loc[a, "lat"], ls="", marker="o", ms=2.8, mfc="white",
                        mec=DA.gline(pal, g), mew=0.8, zorder=4.5)
    size = lambda v: 300 * v                                # noqa: E731  圈面积（磅²）∝ Shapley 值
    for i in range(tb.n):
        g = gon[i]
        ax.scatter([cen[i][0]], [cen[i][1]], s=size(st.loc[i, "norm_total"]), fc=DA.gfill(pal, g), ec=DA.gline(pal, g),
                   lw=1.0, zorder=5)
    lab_off = {0: (0.0045, -0.004), 1: (0.006, 0.004), 2: (-0.006, 0.0045), 3: (0.004, 0.004), 4: (-0.005, 0.0038),
               5: (-0.004, -0.0048), 6: (-0.004, -0.0052), 7: (-0.0045, 0.004), 8: (0.0045, 0.0035),
               9: (0.0045, -0.004)}
    for i in range(tb.n):
        names = tb.nodes[i]
        txt = names[0] if len(names) == 1 else names[0] + "/" + "/".join(a[-2:] for a in names[1:])
        dx, dy = lab_off.get(i, (0.004, 0.004))
        ax.text(cen[i][0] + dx, cen[i][1] + dy, txt, ha="left" if dx > 0 else "right", va="center", fontsize=7,
                zorder=6, path_effects=geo.HALO)
    hub = geo.nodes_table().loc["O01"]
    ax.plot(hub.lon, hub.lat, ls="", marker="*", ms=10, mfc=geo.HUB_DARK, mec="white", mew=0.6, zorder=6)
    ax.text(hub.lon - 0.0035, hub.lat + 0.0005, "O01", fontsize=7, ha="right", va="center", zorder=6,
            path_effects=geo.HALO)
    lon = np.r_[xy.lon.values, hub.lon]
    lat = np.r_[xy.lat.values, hub.lat]
    ext = (lon.min() - 0.018, lon.max() + 0.018, lat.min() - 0.014, lat.max() + 0.012)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    geo.geo_aspect(ax, ext)
    ax.set_axis_off()
    geo.scale_bar(ax, km=2, loc=(0.72, 0.04))
    cb = P.colorbar(fig, ScalarMappable(norm=norm, cmap=cmap), ax, label="两两同组可省资源（按库存归一化）",
                    orientation="horizontal", pad=0.03, shrink=0.62)
    cb.ax.tick_params(labelsize=7.5)
    handles = [Line2D([], [], ls="", marker="o", ms=6, mfc=DA.gfill(pal, g), mec=DA.gline(pal, g), mew=1.0)
               for g in range(1, k + 1)]
    labels = [DA.gname(g) for g in range(1, k + 1)]
    handles += [Line2D([], [], ls="", marker="o", ms=3.2, mfc="white", mec="#5B544C", mew=0.8)]
    labels += ["多区超节点的成员服务区"]
    P.legend_fig(fig, handles, labels, ncol=len(handles), fontsize=7.5, handlelength=1.2, columnspacing=1.2)
    # 圈面积图例（左上角空白处）：Shapley 值（按库存归一化）
    kx, ky = 0.03, 0.965
    ax.text(kx, ky, "圈面积 = Shapley 值", transform=ax.transAxes, ha="left", va="top", fontsize=7,
            path_effects=geo.HALO)
    for j, v in enumerate((0.5, 1.0, 1.5)):
        xx = kx + 0.035 + 0.085 * j
        ax.scatter([xx], [ky - 0.1], s=size(v), fc="#EFECE7", ec="#8C857B", lw=0.8, transform=ax.transAxes,
                   zorder=7, clip_on=False)
        ax.text(xx, ky - 0.16, f"{v:.1f}", transform=ax.transAxes, ha="center", va="top", fontsize=7,
                path_effects=geo.HALO)
    top = ed.sort_values("synergy_stock_norm", ascending=False).head(6)
    same = {f"{r.areas_i} | {r.areas_j}": bool(gon[int(r.i) - 1] == gon[int(r.j) - 1]) for r in top.itertuples()}
    stats = {"edges_positive": int(len(ed)), "edges_total": int(len(D.table("q4_synergy_edges.csv"))),
             "max_synergy": round(smax, 4),
             "top_edges": {f"{r.areas_i} | {r.areas_j}": round(float(r.synergy_stock_norm), 4) for r in top.itertuples()},
             "top_edges_same_group": same,
             "within_group_synergy": round(float(sum(r.synergy_stock_norm for r in ed.itertuples()
                                                     if gon[int(r.i) - 1] == gon[int(r.j) - 1])), 4),
             "between_group_synergy": round(float(sum(r.synergy_stock_norm for r in ed.itertuples()
                                                      if gon[int(r.i) - 1] != gon[int(r.j) - 1])), 4)}
    P.save(fig, "q4", name, stats=stats)


def q4_15a():
    _synergy_net(2, "Q4-15a_协同增益网络K2")


def q4_15b():
    _synergy_net(3, "Q4-15b_协同增益网络K3")


FIGS = Q4_10 + [("Q4-11", q4_11), ("Q4-12", q4_12), ("Q4-13", q4_13), ("Q4-14", q4_14), ("Q4-15", q4_15a),
                ("Q4-15", q4_15b)]
