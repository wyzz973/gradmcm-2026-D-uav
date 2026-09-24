"""问题一 C 组：1.2 组批方案（Q1-15 ~ Q1-23）。"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import plot as P
from q1 import data as D
from q1.draw import kind_type_legend

KIND_FULL = {"MED": "医疗物资", "WAT": "饮用水", "FOD": "应急食品", "HYG": "卫生用品"}


# ---------------------------------------------------------------------------
# Q1-15 需求华夫图
# ---------------------------------------------------------------------------
def q1_15():
    """华夫图：80 箱一格一箱，每行一个服务区，颜色 = 物资；圆点 = 首批箱，描边 = 带硬时限；右侧边栏为各区需求质量。"""
    bx_all = D.boxes().reset_index()
    order = {k: i for i, k in enumerate(D.KINDS)}
    bx_all["ko"] = bx_all.kind.map(order)
    areas = sorted(bx_all.area_id.unique())
    fig, (ax, mx), pal = P.subplots("q1", (160, 104), 1, 2, sharey=True, gridspec_kw={"width_ratios": [1.55, 1.0]})
    s = 0.82                                                      # 格子边长（格距 1）
    nmax = int(bx_all.groupby("area_id").size().max())
    for i, a in enumerate(areas):
        g = bx_all[bx_all.area_id == a].sort_values(["ko", "seq"])
        y = -i
        for j, r in enumerate(g.itertuples()):
            hard = bool(np.isfinite(r.hard_deadline_s))
            ax.add_patch(Rectangle((j + (1 - s) / 2, y - s / 2), s, s, fc=pal.fill[r.kind],
                                   ec=pal.line[r.kind] if hard else "none", lw=1.1 if hard else 0, zorder=2))
            if r.is_first:
                ax.plot(j + 0.5, y, ls="", marker="o", ms=2.6, mfc="#3A3A3A", mec="none", zorder=3)
        # 边栏：该区需求质量（按物资分段，与华夫格同色）
        left = 0.0
        for k in D.KINDS:
            w = float(g[g.kind == k].weight_kg.sum())
            if w > 0:
                mx.barh(y, w, 0.62, left=left, color=pal.fill[k], ec="white", lw=0.5, zorder=2)
                left += w
    ax.set_xlim(0, nmax + 0.2)
    ax.set_ylim(-len(areas) + 0.4, 0.6)
    ax.set_aspect("equal")
    ax.set_yticks(-np.arange(len(areas)), areas)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(0, nmax + 1, 5))
    ax.spines["bottom"].set_bounds(0, nmax)
    ax.set_xlabel("箱数")
    mx.spines["left"].set_visible(False)
    mx.tick_params(axis="y", length=0, labelleft=False)
    wmax = float(bx_all.groupby("area_id").weight_kg.sum().max())
    mx.set_xlim(0, np.ceil(wmax / 40) * 40)
    mx.set_xticks(np.arange(0, np.ceil(wmax / 40) * 40 + 1, 40))
    mx.set_xlabel("需求质量 / kg")
    P.light_grid(mx, axis="x")
    handles = [Rectangle((0, 0), 1, 1, fc=pal.fill[k], ec="none", label=KIND_FULL[k]) for k in D.KINDS]
    handles += [Line2D([], [], ls="", marker="o", ms=3.0, mfc="#3A3A3A", mec="none", label="首批箱"),
                Rectangle((0, 0), 1, 1, fc="white", ec="#4A4A4A", lw=1.1, label="带硬时限（首批或医疗）")]
    fig.legend(handles=handles, labels=[h.get_label() for h in handles], loc="outside upper center", ncol=6,
               fontsize=7.5, handlelength=1.2, handleheight=1.0, columnspacing=1.2, borderaxespad=0.2)
    by_area = bx_all.groupby("area_id").agg(n=("box_id", "size"), kg=("weight_kg", "sum"))
    by_kind = bx_all.groupby("kind").agg(n=("box_id", "size"), kg=("weight_kg", "sum"), m3=("volume_m3", "sum"))
    stats = {"boxes": len(bx_all), "total_kg": float(bx_all.weight_kg.sum()), "total_m3": round(bx_all.volume_m3.sum(), 3),
             "boxes_per_area": [int(by_area.n.min()), int(by_area.n.max())],
             "kg_per_area": [float(by_area.kg.min()), float(by_area.kg.max())],
             "S001_share_kg_pct": round(100 * by_area.kg["S001"] / by_area.kg.sum(), 1),
             "by_kind": {k: {"n": int(v.n), "kg": float(v.kg), "kg_pct": round(100 * v.kg / by_kind.kg.sum(), 1)}
                         for k, v in by_kind.iterrows()},
             "first_boxes": int(bx_all.is_first.sum()), "hard_deadline_boxes": int(np.isfinite(bx_all.hard_deadline_s).sum()),
             "medical_boxes": int(bx_all.is_medical.sum()),
             "box_weights_kg": sorted(bx_all.weight_kg.unique().tolist())}
    P.save(fig, "q1", "Q1-15_需求华夫图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-16 需求构成 Marimekko 图
# ---------------------------------------------------------------------------
def q1_16():
    """Marimekko 图：列宽 = 各区需求质量，段高 = 四类物资的质量占比；最右一列为全部 80 箱的合计构成。"""
    bx_all = D.boxes().reset_index()
    wk = bx_all.pivot_table(index="area_id", columns="kind", values="weight_kg", aggfunc="sum", fill_value=0)
    wk = wk[D.KINDS]
    tot = wk.sum(axis=1)
    order = sorted(wk.index, key=lambda a: (-tot[a], a))
    fig, ax, pal = P.figure("q1", (160, 88))
    gap_total = 30.0                                              # 合计列与各区之间的留空（kg 单位）
    x = 0.0
    centers = {}
    for a in order + ["合计"]:
        if a == "合计":
            x += gap_total
            col = wk.sum(axis=0)
            width = 55.0                                          # 合计列只看构成，宽度固定
        else:
            col = wk.loc[a]
            width = float(tot[a])
        share = 100 * col / col.sum()
        bottom = 0.0
        for k in D.KINDS:
            if share[k] > 0:
                ax.add_patch(Rectangle((x, bottom), width, share[k], fc=pal.fill[k], ec="white", lw=0.8, zorder=2))
                bottom += share[k]
        centers[a] = x + width / 2
        x += width
    total = float(tot.sum())
    for a, cx in centers.items():
        ax.text(cx, 101.5, a, rotation=90 if a != "合计" else 0, ha="center", va="bottom", fontsize=7.2)
    ax.set_xlim(0, x)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("物资质量占比 / %")
    ticks = np.arange(0, total + 1e-9, 100)
    ax.set_xticks(ticks)
    ax.spines["bottom"].set_bounds(0, total)
    ax.set_xlabel("各区需求质量（按列宽累计）/ kg")
    handles = [Rectangle((0, 0), 1, 1, fc=pal.fill[k], ec="none", label=KIND_FULL[k]) for k in D.KINDS]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7.5, handlelength=1.2,
              handleheight=1.0, labelspacing=0.6, borderaxespad=0)
    share_all = 100 * wk.sum(axis=0) / total
    stats = {"total_kg": total, "order": order, "area_kg": {a: float(tot[a]) for a in order},
             "kind_share_pct": {k: round(float(share_all[k]), 1) for k in D.KINDS},
             "share_range_pct": {k: [round(float((100 * wk[k] / tot).min()), 1), round(float((100 * wk[k] / tot).max()), 1)]
                                 for k in D.KINDS},
             "areas_without_HYG": [a for a in order if wk.loc[a, "HYG"] == 0]}
    P.save(fig, "q1", "Q1-16_需求构成Marimekko图", stats=stats)


def _row_positions(rows) -> np.ndarray:
    """行位置：同一服务区的架次紧挨，不同服务区之间留空。"""
    y, cur, prev = [], 0.0, None
    for r in rows.itertuples():
        if prev is not None:
            cur -= 1.0 if r.area == prev else 1.45
        y.append(cur)
        prev = r.area
    return np.array(y)


def q1_17():
    """装箱条带图：18 架次逐行，色相表示机型、明度表示物资；行末刻线为最大载货质量与（能量受限时的）最大安全载荷；
    右侧边栏为各架次返航 SOC（棒棒糖，自 ρ = 20% 起画）。"""
    rows = D.plan_rows("mixed_lex")
    n = len(rows)
    fig, (ax, bx), pal = P.subplots("q1", (160, 124), 1, 2, sharey=True, gridspec_kw={"width_ratios": [4.3, 1.0]})
    shades = pal.extra["kind_shades"]
    y = _row_positions(rows)
    h = 0.66
    for yi, r in zip(y, rows.itertuples(), strict=True):
        left = 0.0
        for k in D.KINDS:
            w = getattr(r, f"w_{k}")
            if w > 0:
                ax.barh(yi, w, h, left=left, color=shades[r.type][k], ec="white", lw=0.6, zorder=3)
                left += w
        tick = dict(color=pal.line[r.type], lw=1.1, zorder=4, solid_capstyle="butt")
        ax.plot([r.Q, r.Q], [yi - h / 2 - 0.1, yi + h / 2 + 0.1], **tick)
        if r.q_star < r.Q - 1e-6:
            ax.plot([r.q_star, r.q_star], [yi - h / 2 - 0.1, yi + h / 2 + 0.1], ls=(0, (1.6, 1.2)), **tick)
        # 返航 SOC 边栏：自安全余量 ρ = 20% 起的棒棒糖，长度即剩余的余量
        bx.plot([20, 100 * r.soc_end], [yi, yi], color=pal.line[r.type], lw=0.9, zorder=3)
        bx.plot(100 * r.soc_end, yi, ls="", marker=pal.extra["markers"][r.type], ms=4.4, mfc=pal.fill[r.type],
                mec=pal.line[r.type], mew=0.8, zorder=4)
    ax.set_yticks(y, [s.replace("Q1-", "") for s in rows.sortie])
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 82)
    ax.set_ylim(y.min() - 0.8, y.max() + 0.8)
    ax.spines["bottom"].set_bounds(0, 80)
    ax.set_xticks(np.arange(0, 81, 10))
    ax.set_xlabel("架次装载质量 / kg")
    P.light_grid(ax, axis="x")
    # 边栏
    bx.axvspan(0, 20, fc=pal.fill["band"], ec="none", zorder=0)
    bx.axvline(20, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    bx.set_xlim(0, 80)
    bx.set_xticks([0, 20, 40, 60, 80])
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0, labelleft=False)
    bx.spines["bottom"].set_bounds(0, 80)
    bx.set_xlabel("返航 SOC / %")
    P.light_grid(bx, axis="x")
    bx.text(10, y.mean(), "低于返航安全余量 ρ = 20%", rotation=90, ha="center", va="center", fontsize=7,
            color="#9A7F80")
    # 图例：左上为机型 × 物资矩阵；右上为刻线与边栏标记
    types = [t for t in D.TYPES if t in set(rows.type)]
    kind_type_legend(ax, pal, types=types, bbox=(0.0, 1.02, 0.47, 0.035 * (len(types) + 1)))
    handles = [Line2D([], [], color="#4A4A4A", lw=1.1, label="最大载货质量"),
               Line2D([], [], color="#4A4A4A", lw=1.1, ls=(0, (1.6, 1.2)), label="最大安全载荷（受能量限制）")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.02), fontsize=7.5, borderaxespad=0,
              handlelength=1.6, labelspacing=0.35)
    stats = {"sorties": n, "total_kg": float(rows.weight.sum()), "mix": rows.type.value_counts().to_dict(),
             "energy_limited_sorties": rows[rows.q_star < rows.Q - 1e-6].sortie.tolist(),
             "weight_range": [float(rows.weight.min()), float(rows.weight.max())],
             "soc_range_pct": [round(100 * rows.soc_end.min(), 1), round(100 * rows.soc_end.max(), 1)],
             "min_soc_sortie": rows.loc[rows.soc_end.idxmin(), "sortie"],
             "load_rate_pct": {r.sortie: round(100 * r.weight / min(r.Q, r.q_star), 1) for r in rows.itertuples()}}
    P.save(fig, "q1", "Q1-17_装箱条带图", stats=stats)


# ---------------------------------------------------------------------------
# Q1-18 载重—容积利用率散点
# ---------------------------------------------------------------------------
def _utilization(plan_ids=("only_A", "only_B", "only_C")):
    rows = []
    for pid in plan_ids:
        r = D.plan_rows(pid).copy()
        r["plan"] = pid
        rows.append(r)
    r = __import__("pandas").concat(rows, ignore_index=True)
    r["q_eff"] = np.minimum(r.Q, r.q_star)
    r["xu"] = 100 * r.weight / r.q_eff
    r["yu"] = 100 * r.volume / r.V
    r["elim"] = r.q_star < r.Q - 1e-6
    return r


def q1_18():
    """载重利用率—容积利用率散点：三种单机型方案的全部架次（同位置合并，面积 = 架次数）；
    对角线以上容积先到上限、以下载重先到上限；空心点为能量受限区（载重按最大安全载荷计）。"""
    r = _utilization()
    g = r.groupby(["type", "xu", "yu", "elim"]).size().reset_index(name="n")
    fig, ax, pal = P.figure("q1", (107, 100))
    lo = 20
    ax.fill_between([lo, 100], [lo, 100], [100, 100], color="#F6F4F1", lw=0, zorder=0)
    ax.plot([lo, 100], [lo, 100], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    ax.text(lo + 3, 96, "容积先到上限", fontsize=7.5, color="#6B645C", va="top")
    ax.text(97, lo + 3, "载重先到上限", fontsize=7.5, color="#6B645C", ha="right", va="bottom")
    area = lambda n: 16 + 6.5 * n  # noqa: E731  点面积（pt²）随架次数线性增长
    for k, x in enumerate(g.sort_values("n", ascending=False).itertuples()):   # 大点先画，小点压在上面
        ax.scatter([x.xu], [x.yu], s=area(x.n), marker=pal.extra["markers"][x.type],
                   fc="white" if x.elim else pal.fill[x.type], ec=pal.line[x.type], lw=0.9, zorder=3 + 0.01 * k)
    ax.set_xlim(lo, 101)
    ax.set_ylim(lo, 101)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(lo, 101, 20))
    ax.set_yticks(np.arange(lo, 101, 20))
    ax.set_xlabel("载重利用率 / %")
    ax.set_ylabel("容积利用率 / %")
    handles = [Line2D([], [], ls="", marker=pal.extra["markers"][t], ms=5.5, mfc=pal.fill[t], mec=pal.line[t],
                      label=f"只用 {t} 型") for t in D.TYPES]
    handles.append(Line2D([], [], ls="", marker="o", ms=5.5, mfc="white", mec="#6B6B6B", label="能量受限区（按 q* 计）"))
    for n in (1, 10, 20):
        handles.append(Line2D([], [], ls="", marker="o", ms=np.sqrt(area(n)), mfc="#D9D5CE", mec="#9A9186", mew=0.6,
                              label=f"{n} 架次"))
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=4, center=True, fontsize=7,
                 columnspacing=1.0, handletextpad=0.5, handlelength=1.6)
    full = r[(r.xu >= 80) | (r.yu >= 80)]
    stats = {"sorties": int(len(r)), "unique_points": int(len(g)),
             "by_type": {t: {"sorties": int((r.type == t).sum()),
                             "volume_bound": int(((r.type == t) & (r.yu > r.xu)).sum()),
                             "weight_bound": int(((r.type == t) & (r.yu <= r.xu)).sum()),
                             "max_xu": round(float(r[r.type == t].xu.max()), 1),
                             "max_yu": round(float(r[r.type == t].yu.max()), 1)} for t in D.TYPES},
             "near_full_sorties": int(len(full)),
             "points": [{"type": x.type, "xu": round(x.xu, 1), "yu": round(x.yu, 1), "elim": bool(x.elim), "n": int(x.n)}
                        for x in g.itertuples()]}
    P.save(fig, "q1", "Q1-18_载重容积利用率散点", stats=stats)


# ---------------------------------------------------------------------------
# Q1-19 装载模式云图
# ---------------------------------------------------------------------------
def q1_19():
    """装载模式云图：732 个可行装载模式在质量—体积平面上的位置（同坐标合并）；三机型容量框与其对角线；
    远区 C 型能量上限带；推荐方案所用模式用金色圆环标出（环大小 = 使用次数）。右上内嵌 A/B 区域放大。"""
    import pandas as pd
    from matplotlib.patches import Rectangle as Rect

    pat = io_q1("q1_patterns.csv")
    ty = D.types()
    plan = D.plan_rows("mixed_lex")
    used = pd.Series([_pattern_key(x) for x in plan.itertuples()]).value_counts()
    pts = pat.groupby(["type_id", "weight_kg", "volume_m3"]).size().reset_index(name="n_areas")
    qs = io_q1("q1_qstar.csv")
    qlim = qs[(qs.type_id == "C") & ~qs.q_star_is_Q].q_star_kg
    fig, ax, pal = P.figure("q1", (160, 104))

    def draw(axx, ms_scale=1.0, ring=True):
        for t in ["C", "B", "A"]:
            Q, V = ty.loc[t, "max_payload_kg"], ty.loc[t, "max_volume_m3"]
            axx.add_patch(Rect((0, 0), Q, V, fc="none", ec=pal.line[t], lw=1.0, ls=(0, (5, 2)) if t != "C" else "-",
                               zorder=2))
            axx.plot([0, Q], [0, V], color=pal.line[t], lw=0.6, ls=(0, (1.2, 1.6)), zorder=1.5)
        for t in ["C", "B", "A"]:
            ss = pts[pts.type_id == t]
            axx.scatter(ss.weight_kg, ss.volume_m3, s=13 * ms_scale, marker=pal.extra["markers"][t],
                        fc=pal.fill[t], ec=pal.line[t], lw=0.5, alpha=0.9, zorder=3)
        if ring:
            for (_t, w, v), n in used.items():
                axx.scatter([w], [v], s=(60 + 45 * n) * ms_scale, marker="o", fc="none", ec=pal.line["ours"], lw=1.3,
                            zorder=4)

    ax.axvspan(qlim.min(), ty.loc["C", "max_payload_kg"], ymax=ty.loc["C", "max_volume_m3"] / 0.265,
               fc=pal.fill["band"], ec="none", zorder=0)
    draw(ax)
    ax.text((qlim.min() + 80) / 2, 0.012, f"远区 C 型能量上限\n{qlim.min():.1f}–{qlim.max():.1f} kg", ha="center",
            va="bottom", fontsize=7, color="#8A6F70", linespacing=1.15)
    ax.set_xlim(0, 84)
    ax.set_ylim(0, 0.265)
    ax.set_xlabel("装载质量 / kg")
    ax.set_ylabel("装载体积 / m³")
    ax.spines["bottom"].set_bounds(0, 80)
    # 内嵌放大：A、B 型的小容量区域
    ins = ax.inset_axes([0.065, 0.575, 0.27, 0.40])
    draw(ins, ms_scale=1.0, ring=True)
    ins.set_xlim(0, 32)
    ins.set_ylim(0, 0.08)
    ins.set_xticks([0, 10, 20, 30])
    ins.set_yticks([0, 0.04, 0.08])
    ins.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(True)
        ins.spines[sp].set_linewidth(0.5)
    ax.indicate_inset_zoom(ins, edgecolor="#9A9186", lw=0.6, alpha=0.9)
    allpts = pts[["weight_kg", "volume_m3"]].to_numpy()
    _count_labels(ax, [(w, v, n) for (t, w, v), n in used.items() if t == "C"], allpts, pal)
    _count_labels(ins, [(w, v, n) for (t, w, v), n in used.items() if t != "C"], allpts, pal)
    handles = [Line2D([], [], ls="", marker=pal.extra["markers"][t], ms=4.5, mfc=pal.fill[t], mec=pal.line[t],
                      label=f"{t} 型可行模式") for t in D.TYPES]
    handles += [Line2D([], [], color="#6B6B6B", lw=1.0, label="容量框（最大载货质量 × 最大容积）"),
                Line2D([], [], color="#6B6B6B", lw=0.6, ls=(0, (1.2, 1.6)), label="对角线（其上容积先满）"),
                Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=pal.line["ours"], mew=1.3,
                       label="推荐方案所用模式（×使用次数）")]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=3, center=True, fontsize=7.5,
                 columnspacing=1.2)
    stats = {"patterns": int(len(pat)), "by_type": pat.groupby("type_id").size().to_dict(),
             "unique_points": pts.groupby("type_id").size().to_dict(),
             "patterns_per_area": [int(pat.groupby("area_id").size().min()), int(pat.groupby("area_id").size().max())],
             "used_patterns": {f"{t}:{w:g}kg/{v:.3f}m3": int(n) for (t, w, v), n in used.items()},
             "C_energy_limit_kg": [round(float(qlim.min()), 2), round(float(qlim.max()), 2)],
             "slope_V_over_Q_m3_per_t": {t: round(1000 * ty.loc[t, "max_volume_m3"] / ty.loc[t, "max_payload_kg"], 3)
                                          for t in D.TYPES}}
    P.save(fig, "q1", "Q1-19_装载模式云图", stats=stats)


def _count_labels(ax, items, pts, pal):
    """给推荐模式圆环标使用次数：在圆环外 8 个方位中挑一个不压数据点、不压其他标签的位置（白色描边）。

    items = [(w, v, n), ...]；pts = 该坐标区全部数据点的 (x, y) 数组。
    """
    from common import geo
    fig = ax.figure
    fig.canvas.draw()
    r_ = fig.canvas.get_renderer()
    disp = ax.transData.transform(np.asarray(pts, float))
    k = fig.dpi / 72
    rings = []                                                   # 各圆环的显示外接框（其他标签不得压上）
    for w, v, n in items:
        cx, cy = ax.transData.transform((w, v))
        rr = k * np.sqrt(60 + 45 * n) / 2
        rings.append(((w, v), (cx - rr, cy - rr, cx + rr, cy + rr)))
    placed = []
    for w, v, n in items:
        rad = np.sqrt(60 + 45 * n) / 2 + 1.5
        best, best_cost = None, None
        for ang in (45, -45, 0, 135, -135, 90, -90, 180):
            dx, dy = rad * np.cos(np.radians(ang)), rad * np.sin(np.radians(ang))
            ha = "left" if dx > 1 else "right" if dx < -1 else "center"
            va = "bottom" if dy > 1 else "top" if dy < -1 else "center"
            t = ax.annotate(f"×{n}", (w, v), xytext=(dx, dy), textcoords="offset points", fontsize=7,
                            color=pal.line["ours"], ha=ha, va=va, zorder=6, path_effects=geo.HALO)
            bb = t.get_window_extent(r_).expanded(1.1, 1.15)
            inside = ((disp[:, 0] > bb.x0) & (disp[:, 0] < bb.x1) & (disp[:, 1] > bb.y0) & (disp[:, 1] < bb.y1)).sum()
            clash = sum(bb.overlaps(o) for o in placed)
            clash += sum(1 for c, (x0, y0, x1, y1) in rings if c != (w, v)
                         and bb.x0 < x1 and bb.x1 > x0 and bb.y0 < y1 and bb.y1 > y0)
            out = not ax.bbox.contains(bb.x0, bb.y0) or not ax.bbox.contains(bb.x1, bb.y1)
            cost = inside + 10 * clash + 10 * out
            if best_cost is None or cost < best_cost:
                if best is not None:
                    best.remove()
                best, best_cost = t, cost
            else:
                t.remove()
            if cost == 0:
                break
        placed.append(best.get_window_extent(r_))


def io_q1(name):
    from common import io
    return io.q1_table(name)


def _pattern_key(r):
    return (r.type, float(r.weight), round(float(r.volume), 3))


# ---------------------------------------------------------------------------
# 流带（冲积图、桑基图共用）
# ---------------------------------------------------------------------------
def _band(ax, x0, x1, a0, b0, a1, b1, color, alpha=0.72, zorder=1.0, n=64):
    """从 x0 处的竖直区间 [a0, b0] 平滑过渡到 x1 处的 [a1, b1]（smoothstep 曲线）。"""
    t = np.linspace(0.0, 1.0, n)
    sm = t * t * (3 - 2 * t)
    xs = x0 + (x1 - x0) * t
    ax.fill_between(xs, a0 + (a1 - a0) * sm, b0 + (b1 - b0) * sm, color=color, alpha=alpha, lw=0, zorder=zorder)


def _stack(nodes, sizes, gap, center=0.0):
    """节点自上而下排列：返回 {node: (下沿, 上沿)}，整体以 center 为中心。"""
    total = sum(sizes[n] for n in nodes) + gap * (len(nodes) - 1)
    top = center + total / 2
    out = {}
    for n in nodes:
        out[n] = (top - sizes[n], top)
        top -= sizes[n] + gap
    return out


# ---------------------------------------------------------------------------
# Q1-20 箱子去向冲积图
# ---------------------------------------------------------------------------
def q1_20():
    """冲积图：物资类别 → 服务区 → 机型 → 架次，流宽 = 质量（kg）；流的色相表示机型、明度表示物资（与 Q1-17 一致）。"""
    import pandas as pd

    plan = D.plan_rows("mixed_lex")
    bx = D.boxes()
    sol = io_q1_solution("mixed_lex")
    rec = []
    for s_ in sol.sorties:
        for st in s_.stops:
            for b in st.box_ids:
                rec.append({"kind": bx.loc[b, "kind"], "area": st.area_id, "type": s_.type_id,
                            "sortie": s_.sortie_id.replace("Q1-", ""), "w": float(bx.loc[b, "weight_kg"])})
    df = pd.DataFrame(rec)
    paths = df.groupby(["kind", "area", "type", "sortie"], as_index=False).w.sum()
    mix = df.groupby("area").type.agg(lambda x: "".join(sorted(set(x))))
    area_order = sorted(mix.index, key=lambda a: ({"C": 0, "BC": 1, "B": 2}[mix[a]], a))
    type_order = ["C", "B"]
    sorties = plan.assign(sortie=plan.sortie.str.replace("Q1-", ""))
    sortie_order = sorted(sorties.sortie, key=lambda x: (type_order.index(sorties.set_index("sortie").loc[x, "type"]),
                                                         area_order.index(x.split("-")[0]), x))
    axes_nodes = [D.KINDS, area_order, type_order, sortie_order]
    cols = ["kind", "area", "type", "sortie"]
    gap = 9.0
    fig, ax, pal = P.figure("q1", (160, 128))
    shades = pal.extra["kind_shades"]
    X = [0.0, 1.0, 2.0, 3.0]
    W = [0.09, 0.19, 0.25, 0.07]                               # 节点块宽（横轴单位）
    lay = []
    for k, nodes in enumerate(axes_nodes):
        sizes = paths.groupby(cols[k]).w.sum().to_dict()
        lay.append(_stack(nodes, sizes, gap))
    rank = [{n: i for i, n in enumerate(nodes)} for nodes in axes_nodes]

    def side_positions(k, side):
        """第 k 轴各节点在 side（'in' 左侧 / 'out' 右侧）上的路径排列：按对端节点顺序排，减少交叉。"""
        pos = {}
        other = k - 1 if side == "in" else k + 1
        far = k + 1 if side == "in" else k - 1
        for node, grp in paths.groupby(cols[k]):
            keys = []
            for i, r in grp.iterrows():
                key = (rank[other][r[cols[other]]] if 0 <= other < 4 else 0,
                       rank[far][r[cols[far]]] if 0 <= far < 4 else 0, rank[0][r["kind"]])
                keys.append((key, i))
            top = lay[k][node][1]
            for _, i in sorted(keys):
                pos[i] = (top - paths.loc[i, "w"], top)
                top -= paths.loc[i, "w"]
        return pos

    outs = [side_positions(k, "out") for k in range(3)]
    ins = [None] + [side_positions(k, "in") for k in range(1, 4)]
    for k in range(3):
        for i, r in paths.iterrows():
            (a0, b0), (a1, b1) = outs[k][i], ins[k + 1][i]
            _band(ax, X[k] + W[k] / 2, X[k + 1] - W[k + 1] / 2, a0, b0, a1, b1, shades[r["type"]][r["kind"]],
                  alpha=0.78, zorder=1 + 0.001 * i)
    # 节点块与标签
    grey = {"MED": "#6F675E", "WAT": "#9A9186", "FOD": "#C3BBB0", "HYG": "#DDD7CE"}   # 物资明度（与色相无关）
    from matplotlib.patches import Rectangle as Rect
    for k, nodes in enumerate(axes_nodes):
        for nd in nodes:
            lo, hi = lay[k][nd]
            if k == 0:
                fc, ec = grey[nd], "none"
            elif k == 1:
                fc, ec = "#EFEDEA", "#B3ABA0"
            else:
                t = nd if k == 2 else sorties.set_index("sortie").loc[nd, "type"]
                fc, ec = pal.fill[t], pal.line[t]
            ax.add_patch(Rect((X[k] - W[k] / 2, lo), W[k], hi - lo, fc=fc, ec=ec, lw=0.6, zorder=3))
            mid = (lo + hi) / 2
            if k == 0:
                ax.text(X[k] - W[k] / 2 - 0.04, mid, f"{KIND_FULL[nd]}\n{hi - lo:.0f} kg", ha="right", va="center",
                        fontsize=7.5, linespacing=1.15)
            elif k == 1:
                ax.text(X[k], mid, nd, ha="center", va="center", fontsize=6.8, zorder=4)
            elif k == 2:
                ax.text(X[k], mid, f"{nd} 型\n{hi - lo:.0f} kg", ha="center", va="center", fontsize=7.5, zorder=4,
                        linespacing=1.2)
            else:
                ax.text(X[k] + W[k] / 2 + 0.04, mid, nd, ha="left", va="center", fontsize=6.8)
    for k, name in enumerate(["物资类别", "服务区", "机型", "架次"]):
        ax.text(X[k], lay[k][axes_nodes[k][0]][1] + 22, name, ha="center", va="bottom", fontsize=8, color="#555555")
    ax.set_xlim(-0.55, 3.45)
    ys = [v for lay_k in lay for v in sum(lay_k.values(), ())]
    ax.set_ylim(min(ys) - 6, max(ys) + 60)
    ax.set_axis_off()
    types = [t for t in D.TYPES if t in set(df.type)]
    kind_type_legend(ax, pal, types=types, bbox=(0.0, 1.0, 0.36, 0.028 * (len(types) + 1)))
    stats = {"paths": int(len(paths)), "total_kg": float(df.w.sum()),
             "kg_by_type": df.groupby("type").w.sum().to_dict(),
             "share_by_type_pct": {t: round(100 * v / df.w.sum(), 1) for t, v in df.groupby("type").w.sum().items()},
             "kg_by_type_kind": {f"{t}-{k}": float(v) for (t, k), v in df.groupby(["type", "kind"]).w.sum().items()},
             "area_order": area_order, "mixed_areas": [a for a in area_order if mix[a] == "BC"]}
    P.save(fig, "q1", "Q1-20_箱子去向冲积图", stats=stats)


def io_q1_solution(plan_id):
    from common import io
    return io.q1_solution(plan_id)


# ---------------------------------------------------------------------------
# Q1-21 能量桑基图
# ---------------------------------------------------------------------------
def q1_21():
    """能量桑基图：两种机型的电池总能量 → 消耗 / 返航储备 / 未用余量 → 去程、回程的水平飞行与爬升。流的颜色表示机型。"""
    sol = io_q1_solution("mixed_lex")
    ty = D.types()
    rho = float(sol.meta["rho"]) if isinstance(sol.meta, dict) else 0.2
    cap, used, parts = {}, {}, {}
    for s_ in sol.sorties:
        t = s_.type_id
        cap[t] = cap.get(t, 0.0) + float(ty.loc[t, "energy_kwh"])
        for j, lg in enumerate(s_.legs):
            d = "out" if j == 0 else "back"
            for comp, e in (("hor", lg.e_hor_kwh), ("up", lg.e_up_kwh)):
                parts[(t, d, comp)] = parts.get((t, d, comp), 0.0) + float(e)
        used[t] = used.get(t, 0.0) + float(s_.energy_kwh)
    types = [t for t in ["C", "B"] if t in cap]
    reserve = {t: rho * cap[t] for t in types}
    spare = {t: cap[t] - used[t] - reserve[t] for t in types}
    total = sum(cap.values())
    fig, ax, pal = P.figure("q1", (160, 100))
    gap = 3.2
    L0 = _stack(types, cap, gap)
    mid_nodes = ["use", "reserve", "spare"]
    mid_size = {"use": sum(used.values()), "reserve": sum(reserve.values()), "spare": sum(spare.values())}
    L1 = _stack(mid_nodes, mid_size, gap * 1.6)
    right = [("out", "hor"), ("out", "up"), ("back", "hor"), ("back", "up")]
    r_size = {k: sum(parts.get((t, *k), 0.0) for t in types) for k in right}
    L2 = _stack(right, r_size, gap * 1.6, center=(L1["use"][0] + L1["use"][1]) / 2)
    X, W = [0.0, 1.0, 2.0], 0.06
    # 第一段：机型 → 三类去向（每个机型的出侧按 消耗/储备/余量 顺序；每个去向的入侧按机型顺序）
    out_top = {t: L0[t][1] for t in types}
    in_top = {m: L1[m][1] for m in mid_nodes}
    for m in mid_nodes:
        for t in types:
            v = {"use": used, "reserve": reserve, "spare": spare}[m][t]
            _band(ax, X[0] + W / 2, X[1] - W / 2, out_top[t] - v, out_top[t], in_top[m] - v, in_top[m],
                  pal.fill[t], alpha=0.8)
            out_top[t] -= v
            in_top[m] -= v
    # 第二段：消耗 → 去程/回程 × 水平/爬升（按机型分股）
    out_top = L1["use"][1]
    in_top = {k: L2[k][1] for k in right}
    for k in right:
        for t in types:
            v = parts.get((t, *k), 0.0)
            _band(ax, X[1] + W / 2, X[2] - W / 2, out_top - v, out_top, in_top[k] - v, in_top[k], pal.fill[t],
                  alpha=0.8)
            out_top -= v
            in_top[k] -= v
    from matplotlib.patches import Rectangle as Rect
    for t in types:
        lo, hi = L0[t]
        ax.add_patch(Rect((X[0] - W / 2, lo), W, hi - lo, fc=pal.fill[t], ec=pal.line[t], lw=0.7, zorder=3))
        n = sum(1 for s_ in sol.sorties if s_.type_id == t)
        ax.text(X[0] - W / 2 - 0.05, (lo + hi) / 2, f"{t} 型电池\n{n} 架次 × {ty.loc[t, 'energy_kwh']:.0f} kWh\n"
                f"= {cap[t]:.1f} kWh", ha="right", va="center", fontsize=7.5, linespacing=1.2)
    names = {"use": "飞行消耗", "reserve": f"返航储备（{rho:.0%}）", "spare": "未用余量"}
    for m in mid_nodes:
        lo, hi = L1[m]
        kw = dict(fc="#D9D4CC", ec="#9A9186") if m == "use" else \
            dict(fc="#F1EFEC", ec=pal.line["infeasible"], hatch="////") if m == "reserve" else dict(fc="#F7F6F4", ec="#B3ABA0")
        ax.add_patch(Rect((X[1] - W / 2, lo), W, hi - lo, lw=0.7, zorder=3, **kw))
        label = f"{names[m]}\n{mid_size[m]:.1f} kWh · 占电池总能量 {100 * mid_size[m] / total:.1f}%"
        if m == "use":
            ax.text(X[1], hi + 1.2, label, ha="center", va="bottom", fontsize=7.5, linespacing=1.2)
        else:
            ax.text(X[1] + W / 2 + 0.05, (lo + hi) / 2, label, ha="left", va="center", fontsize=7.5, linespacing=1.2)
    rnames = {("out", "hor"): "去程水平飞行（载货）", ("out", "up"): "去程爬升", ("back", "hor"): "回程水平飞行（空载）",
              ("back", "up"): "回程爬升"}
    for k in right:
        lo, hi = L2[k]
        ax.add_patch(Rect((X[2] - W / 2, lo), W, max(hi - lo, 0.25), fc="#D9D4CC", ec="#9A9186", lw=0.7, zorder=3))
        ax.text(X[2] + W / 2 + 0.05, (lo + hi) / 2,
                f"{rnames[k]}\n{r_size[k]:.2f} kWh · 占飞行消耗 {100 * r_size[k] / mid_size['use']:.1f}%",
                ha="left", va="center", fontsize=7.5, linespacing=1.2)
    ax.set_xlim(-0.62, 3.05)
    ys = [v for lv in (L0, L1, L2) for v in sum(lv.values(), ())]
    ax.set_ylim(min(ys) - 2, max(ys) + 9)
    ax.set_axis_off()
    handles = [Rect((0, 0), 1, 1, fc=pal.fill[t], ec=pal.line[t], lw=0.7, label=f"{t} 型架次的能量流") for t in types]
    P.legend_top(ax, handles=handles, labels=[h.get_label() for h in handles], ncol=2, center=False, fontsize=7.5,
                 pad=-0.04)
    stats = {"capacity_kwh": {t: round(cap[t], 2) for t in types}, "total_capacity_kwh": round(total, 2),
             "used_kwh": {t: round(used[t], 4) for t in types}, "used_total_kwh": round(sum(used.values()), 4),
             "reserve_kwh": round(sum(reserve.values()), 2), "spare_kwh": round(sum(spare.values()), 2),
             "shares_of_capacity_pct": {m: round(100 * mid_size[m] / total, 1) for m in mid_nodes},
             "parts_kwh": {f"{d}-{c}": round(r_size[(d, c)], 3) for d, c in right},
             "parts_share_of_use_pct": {f"{d}-{c}": round(100 * r_size[(d, c)] / mid_size["use"], 1) for d, c in right},
             "climb_share_of_use_pct": round(100 * (r_size[("out", "up")] + r_size[("back", "up")]) / mid_size["use"], 1)}
    P.save(fig, "q1", "Q1-21_能量桑基图", stats=stats)


# ---------------------------------------------------------------------------
# 架次阶段（Q1-22、Q1-23 共用）：色相 = 机型，明度 = 阶段组（准备最深 → 飞行最浅），突出固定开销
# ---------------------------------------------------------------------------
PHASE_GROUP = {"prep": "prep", "load": "load", "climb": "fly", "cruise": "fly", "descent": "fly", "handover": "hand"}
PHASE_ORDER = ["prep", "load", "hand", "fly"]                      # 明度由深到浅
PHASE_CN = {"prep": "准备", "load": "装载", "hand": "交接", "fly": "飞行"}


def _phase_shades(pal):
    from style.palettes import kind_shades
    chroma = {"A": 40, "B": 46, "C": 56}
    return {t: dict(zip(PHASE_ORDER, kind_shades(pal.fill[t], chroma=chroma[t]), strict=True)) for t in D.TYPES}


def _matrix_legend(ax, rows, cols, color, bbox, fontsize=7.5, col_labels=None):
    """行 × 列的色块矩阵图例（画在坐标区外上方的内嵌坐标区里）。color(row, col) 返回颜色。"""
    lg = ax.inset_axes(list(bbox))
    lg.set_axis_off()
    lg.set_xlim(0, len(cols) + 1.0)
    lg.set_ylim(0, len(rows) + 1.0)
    for j, c in enumerate(cols):
        lg.text(1.5 + j, len(rows) + 0.5, (col_labels or {}).get(c, c), ha="center", va="center", fontsize=fontsize)
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        lg.text(0.9, y + 0.5, f"{r} 型", ha="right", va="center", fontsize=fontsize)
        for j, c in enumerate(cols):
            lg.add_patch(Rectangle((1.12 + j, y + 0.2), 0.76, 0.6, fc=color(r, c), ec="white", lw=0.5))
    return lg


# ---------------------------------------------------------------------------
# Q1-22 架次时间线组件（可上下拼接）
# ---------------------------------------------------------------------------
_TL = dict(width_mm=160, left_mm=17, right_mm=36, bottom_mm=10, top_mm=3)   # 两个组件共用的画布与边距


def _terrain_vs_time(s_, prof):
    """把沿线地形映射到时间轴：巡航段按匀速换算水平位置，其余阶段地面高程取所在节点。"""
    ts, zs = [], []
    cruise = [p for p in s_.phases if p.kind == "cruise"]
    cells = np.c_[prof["s_in"], prof["s_out"]]
    for p in s_.phases:
        if p.kind == "cruise":
            back = p is cruise[-1] and len(cruise) > 1
            edges = np.r_[cells[:, 0], cells[-1, 1]]
            frac = edges / prof["d_km"]
            if back:
                frac = 1 - frac
            t = p.t0_s + frac * (p.t1_s - p.t0_s)
            z = np.r_[prof["z"], prof["z"][-1]]
            order = np.argsort(t)
            ts += list(np.repeat(t[order], 2)[1:])
            zz = np.repeat(z[order] if not back else np.r_[prof["z"][0], prof["z"]][order], 2)[:-1]
            zs += list(zz)
        else:
            ground = min(p.alt0_m, p.alt1_m) if p.kind in ("climb", "descent") else p.alt0_m
            ts += [p.t0_s, p.t1_s]
            zs += [ground, ground]
    return np.asarray(ts) / 60, np.asarray(zs)


def q1_22():
    """两个等宽、左右边距相同的组件，上下拼接即共享时间轴：
    a 返航 SOC 最低架次的高度—时间剖面（顶部色带为阶段，与 Q1-23 同色）；b 全部 18 架次的 SOC—时间曲线（该架次突出）。"""
    sol = io_q1_solution("mixed_lex")
    key = min(sol.sorties, key=lambda x: x.soc_end)
    area = key.stops[0].area_id
    prof = D.profiles()[area]
    tmax = max(x.duration_s for x in sol.sorties) / 60
    xmax = np.ceil(tmax / 5) * 5
    # ---------------- a：高度—时间 ----------------
    fig, ax, pal = P.fixed_figure("q1", 62, **_TL)
    sh = _phase_shades(pal)[key.type_id]
    tt, zz = _terrain_vs_time(key, prof)
    base = 50 * np.floor((min(zz) - 60) / 50)
    ax.fill_between(tt, base, zz, color="#E5DFD7", lw=0, zorder=1)
    ax.plot(tt, zz, color="#9A9186", lw=0.5, zorder=1.1)
    ft = [key.phases[0].t0_s / 60] + [p.t1_s / 60 for p in key.phases]
    fz = [key.phases[0].alt0_m] + [p.alt1_m for p in key.phases]
    ax.plot(ft, fz, color=pal.line[key.type_id], lw=1.4, zorder=3, solid_joinstyle="round")
    top = 50 * np.ceil((max(fz) + 60) / 50)
    rib0, rib1 = top + 0.06 * (top - base), top + 0.14 * (top - base)
    for p in key.phases:
        ax.add_patch(Rectangle((p.t0_s / 60, rib0), (p.t1_s - p.t0_s) / 60, rib1 - rib0,
                               fc=sh[PHASE_GROUP[p.kind]], ec="white", lw=0.5, zorder=3))
    ax.set_xlim(0, xmax)
    ax.set_ylim(base, rib1 + 0.01 * (top - base))
    ax.set_yticks(np.arange(100 * np.ceil(base / 100), top + 1, 100))
    ax.spines["left"].set_bounds(base, top)
    ax.set_ylabel("海拔 / m")
    ax.set_xlabel("自架次开始的时间 / min")
    ax.set_xticks(np.arange(0, xmax + 1, 5))
    handles = [Rectangle((0, 0), 1, 1, fc=sh[g], ec="none", label=PHASE_CN[g]) for g in PHASE_ORDER]
    handles += [Line2D([], [], color=pal.line[key.type_id], lw=1.4, label="飞行剖面"),
                Rectangle((0, 0), 1, 1, fc="#E5DFD7", ec="#9A9186", lw=0.5, label="沿线地形")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5, handlelength=1.4,
              handleheight=0.9, labelspacing=0.45, borderaxespad=0, title=f"{key.sortie_id.replace('Q1-', '')}（{key.type_id} 型）",
              title_fontsize=7.5)
    stats_a = {"sortie": key.sortie_id, "type": key.type_id, "area": area, "duration_min": round(key.duration_s / 60, 2),
               "cruise_alt_m": round(max(fz), 1), "ground_O01_m": round(fz[0], 1), "ground_area_m": round(prof["z1"], 1),
               "phase_s": {g: round(sum(p.t1_s - p.t0_s for p in key.phases if PHASE_GROUP[p.kind] == g), 1)
                           for g in PHASE_ORDER}}
    P.save(fig, "q1", "Q1-22a_架次高度时间剖面", stats=stats_a, tight=False)
    # ---------------- b：SOC—时间 ----------------
    fig, ax, pal = P.fixed_figure("q1", 54, **_TL)
    rho = float(sol.meta.get("rho", 0.2))
    ax.axhspan(0, 100 * rho, fc=pal.fill["band"], ec="none", zorder=0)
    ax.axhline(100 * rho, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    for x in sorted(sol.sorties, key=lambda x: x.type_id):
        if x is key:
            continue
        t = [x.phases[0].t0_s / 60] + [p.t1_s / 60 for p in x.phases]
        soc = [100 * x.phases[0].soc0] + [100 * p.soc1 for p in x.phases]
        ax.plot(t, soc, color=pal.fill[x.type_id], lw=0.8, alpha=0.9, zorder=2)
    t = [key.phases[0].t0_s / 60] + [p.t1_s / 60 for p in key.phases]
    soc = [100 * key.phases[0].soc0] + [100 * p.soc1 for p in key.phases]
    ax.plot(t, soc, color=pal.line[key.type_id], lw=1.5, zorder=4)
    ax.plot(t[-1], soc[-1], ls="", marker=pal.extra["markers"][key.type_id], ms=4.5, mfc=pal.fill[key.type_id],
            mec=pal.line[key.type_id], mew=0.8, zorder=5)
    ax.annotate(f"{soc[-1]:.1f}%", (t[-1], soc[-1]), xytext=(5, 0), textcoords="offset points", fontsize=7.5,
                color=pal.line[key.type_id], va="center", ha="left", annotation_clip=False)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("电池 SOC / %")
    ax.set_xlabel("自架次开始的时间 / min")
    ax.set_xticks(np.arange(0, xmax + 1, 5))
    P.light_grid(ax, axis="y")
    handles = [Line2D([], [], color=pal.line[key.type_id], lw=1.5, label=f"{key.sortie_id.replace('Q1-', '')}\n（返航 SOC 最低）"),
               Line2D([], [], color=pal.fill["C"], lw=0.8, label="其余 C 型架次"),
               Line2D([], [], color=pal.fill["B"], lw=0.8, label="其余 B 型架次"),
               Rectangle((0, 0), 1, 1, fc=pal.fill["band"], ec=pal.ref, lw=0.6, ls=(0, (4, 2.5)),
                         label=f"低于返航余量 ρ = {rho:.0%}")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7, handlelength=1.4,
              labelspacing=0.5, borderaxespad=0)
    ends = {x.sortie_id: round(100 * x.soc_end, 1) for x in sol.sorties}
    stats_b = {"rho_pct": 100 * rho, "key_sortie": key.sortie_id, "key_soc_end_pct": round(100 * key.soc_end, 1),
               "soc_end_range_pct": [min(ends.values()), max(ends.values())],
               "margin_above_rho_pct": round(100 * (key.soc_end - rho), 1),
               "max_duration_min": round(tmax, 2)}
    P.save(fig, "q1", "Q1-22b_架次SOC时间曲线", stats=stats_b, tight=False)


# ---------------------------------------------------------------------------
# Q1-23 往返时间构成
# ---------------------------------------------------------------------------
def q1_23():
    """往返时间构成条：每架次按时间顺序拆成准备、装载、飞行（爬升—巡航—下降，细白线分隔）、交接、返程飞行；
    色相 = 机型、明度 = 阶段（准备最深 → 飞行最浅）；右侧边栏为地面作业（准备 + 装载 + 交接）占往返时间的比例。"""
    sol = io_q1_solution("mixed_lex")
    rows = D.plan_rows("mixed_lex")
    by_id = {x.sortie_id: x for x in sol.sorties}
    y = _row_positions(rows)
    fig, (ax, bx), pal = P.subplots("q1", (160, 124), 1, 2, sharey=True, gridspec_kw={"width_ratios": [4.3, 1.0]})
    shades = _phase_shades(pal)
    h = 0.66
    share = {}
    for yi, r in zip(y, rows.itertuples(), strict=True):
        s_ = by_id[r.sortie]
        for p in s_.phases:
            g = PHASE_GROUP[p.kind]
            ax.barh(yi, (p.t1_s - p.t0_s) / 60, h, left=p.t0_s / 60, color=shades[s_.type_id][g], ec="white",
                    lw=0.35 if g == "fly" else 0.6, zorder=3)
        ground = sum(p.t1_s - p.t0_s for p in s_.phases if PHASE_GROUP[p.kind] != "fly")
        share[r.sortie] = 100 * ground / s_.duration_s
        bx.plot([0, share[r.sortie]], [yi, yi], color=pal.line[s_.type_id], lw=0.9, zorder=3)
        bx.plot(share[r.sortie], yi, ls="", marker=pal.extra["markers"][s_.type_id], ms=4.4, mfc=pal.fill[s_.type_id],
                mec=pal.line[s_.type_id], mew=0.8, zorder=4)
    tmax = max(x.duration_s for x in sol.sorties) / 60
    xmax = np.ceil(tmax / 5) * 5
    ax.set_yticks(y, [s.replace("Q1-", "") for s in rows.sortie])
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, xmax)
    ax.set_ylim(y.min() - 0.8, y.max() + 0.8)
    ax.set_xticks(np.arange(0, xmax + 1, 5))
    ax.set_xlabel("自架次开始的时间 / min")
    P.light_grid(ax, axis="x")
    tot = sum(x.duration_s for x in sol.sorties)
    ground_all = sum(p.t1_s - p.t0_s for x in sol.sorties for p in x.phases if PHASE_GROUP[p.kind] != "fly")
    bx.axvline(100 * ground_all / tot, color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    bx.set_xlim(0, 80)
    bx.set_xticks([0, 20, 40, 60, 80])
    bx.spines["left"].set_visible(False)
    bx.tick_params(axis="y", length=0, labelleft=False)
    bx.spines["bottom"].set_bounds(0, 80)
    bx.set_xlabel("地面作业占比 / %")
    P.light_grid(bx, axis="x")
    types = [t for t in D.TYPES if t in set(rows.type)]
    _matrix_legend(ax, types, PHASE_ORDER, lambda t, g: shades[t][g],
                   bbox=(0.0, 1.02, 0.42, 0.035 * (len(types) + 1)), col_labels=PHASE_CN)
    handles = [Line2D([], [], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), label="全部架次合计的地面作业占比")]
    bx.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.02), fontsize=7, borderaxespad=0,
              handlelength=1.6)
    phase_tot = {g: sum(p.t1_s - p.t0_s for x in sol.sorties for p in x.phases if PHASE_GROUP[p.kind] == g)
                 for g in PHASE_ORDER}
    stats = {"total_time_s": round(tot, 1), "total_time_h": round(tot / 3600, 3),
             "phase_total_s": {g: round(v, 1) for g, v in phase_tot.items()},
             "phase_share_pct": {g: round(100 * v / tot, 1) for g, v in phase_tot.items()},
             "ground_share_pct": round(100 * ground_all / tot, 1),
             "ground_share_range_pct": [round(min(share.values()), 1), round(max(share.values()), 1)],
             "duration_range_min": [round(min(x.duration_s for x in sol.sorties) / 60, 1), round(tmax, 1)],
             "fixed_per_sortie_s": {t: {"prep": float(D.types().loc[t, "prep_s"]),
                                        "handover_base": float(D.types().loc[t, "handover_base_s"])} for t in types}}
    P.save(fig, "q1", "Q1-23_往返时间构成条", stats=stats)


FIGS = [("Q1-15", q1_15), ("Q1-16", q1_16), ("Q1-17", q1_17), ("Q1-18", q1_18), ("Q1-19", q1_19),
        ("Q1-20", q1_20), ("Q1-21", q1_21), ("Q1-22", q1_22), ("Q1-23", q1_23)]
