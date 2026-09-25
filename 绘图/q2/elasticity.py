"""问题二 E 组：资源弹性（Q2-25、Q2-26）。

资源弹性的 12 种情形（各型无人机、电池各增减 1）取自 results/q2/q2_resource_sensitivity.csv：在同一候选池上以本文方案热启动、限时重解
（完成时间 → 能耗），是该资源条件下可达完成时间的上包络；增配时热启动仍可行，结果不会差于本文方案。
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Patch, Polygon, Rectangle

from common import io
from common import plot as P
from q2 import data as D
from q2.draw_b import INK, SUB, handle, minus_axis, num

_RES_CN = {"无人机": "无人机", "电池": "电池"}


# ---------------------------------------------------------------------------
# Q2-25 资源弹性龙卷风图
# ---------------------------------------------------------------------------
def q2_25():
    """每行一种资源（机型 × 无人机 / 电池），左侧条为增配 1 个、右侧条为减配 1 个时的完成时间变化；
    色相 = 机型，实心 = 无人机，斜线 = 电池；按最大变化幅度自上而下排序。顶部副轴为相对变化（%）。"""
    rs = D.table("q2_resource_sensitivity.csv")
    base = float(io.result_json("q2", "q2_summary.json")["main"]["makespan_s"])
    rs = rs.assign(d=rs.makespan_s - base)
    tp = D.types()
    groups = rs.groupby(["type_id", "resource"])
    rank = groups.d.apply(lambda v: v.abs().max()).sort_values(ascending=True)       # 自下而上：影响由小到大
    fig, ax, pal = P.figure("q2", (160, 84))
    h = 0.58
    hatch = pal.extra["hatches"]["charge"]
    for y, (g, res) in enumerate(rank.index):
        sub = rs[(rs.type_id == g) & (rs.resource == res)]
        for r in sub.itertuples():
            kw = dict(fc=pal.fill[g], ec=pal.line[g], lw=0.7, zorder=3)
            if res == "电池":
                kw.update(hatch=hatch, hatchcolor=pal.line[g])
            ax.add_patch(Rectangle((0, y - h / 2), r.d, h, **kw))
            unit = "架" if res == "无人机" else "组"
            lab = f"{int(r.count)} {unit}：{num(r.d, 1, sign=True)} s"
            ax.text(r.d + (-18 if r.d < 0 else 18), y, lab, ha="right" if r.d < 0 else "left", va="center",
                    fontsize=7.5, color=pal.line[g], zorder=5)
        if not (sub.delta > 0).any():
            ax.text(-18, y, "未计算", ha="right", va="center", fontsize=6.8, color="#A39C90", zorder=5)
        if not (sub.delta < 0).any():
            ax.text(18, y, "未计算", ha="left", va="center", fontsize=6.8, color="#A39C90", zorder=5)
    ax.axvline(0, color=pal.ink, lw=0.7, zorder=4)
    now = {(g, res): int(tp.loc[g, "n_drones" if res == "无人机" else "n_batteries"]) for g, res in rank.index}
    ax.set_yticks(range(len(rank)), [f"{g} 型{_RES_CN[res]}：现有 {now[(g, res)]} {'架' if res == '无人机' else '组'}"
                                     for g, res in rank.index])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    lo, hi = rs.d.min(), rs.d.max()
    ax.set_xlim(lo - 720, hi + 620)
    ax.set_ylim(-0.6, len(rank) - 0.25)
    top = 500 * np.ceil(hi / 500)
    ax.set_xticks(np.arange(-500, top + 1, 500))
    minus_axis(ax.xaxis)
    ax.spines["bottom"].set_bounds(-500, top)
    ax.set_xlabel("完成时间变化 / s")
    P.light_grid(ax, axis="x")
    sec = ax.secondary_xaxis("top", functions=(lambda s: 100 * s / base, lambda p: p * base / 100))
    ptop = 10 * np.floor(100 * hi / base / 10)
    sec.set_xticks(np.arange(-10, ptop + 1, 10))
    sec.xaxis.set_major_formatter(__import__("matplotlib.ticker", fromlist=["FuncFormatter"]).FuncFormatter(
        lambda v, _: f"{v:+.0f}%".replace("-", "−").replace("+0%", "0%")))
    sec.tick_params(labelsize=7.5, length=2.5)
    sec.spines["top"].set_bounds(-10, ptop)
    sec.set_xlabel("相对本文方案的变化", fontsize=8, labelpad=3)
    ax.text(-30, len(rank) - 0.42, "← 增配 1 个", ha="right", va="center", fontsize=7.5, color=INK)
    ax.text(30, len(rank) - 0.42, "减配 1 个 →", ha="left", va="center", fontsize=7.5, color=INK)
    handles = [Patch(fc=pal.fill[g], ec=pal.line[g], lw=0.7, label=f"{g} 型") for g in D.TYPES]
    handles += [Patch(fc="white", ec="#6B6B6B", lw=0.7, label="无人机"),
                Patch(fc="white", ec="#6B6B6B", lw=0.7, hatch=hatch, label="电池")]
    ax.legend(handles=handles, loc="lower right", ncol=1, fontsize=7.5, borderaxespad=0.3, handlelength=1.6,
              handleheight=1.0)
    stats = {"base_makespan_s": base,
             "cases": [{"type": r.type_id, "resource": r.resource, "delta": int(r.delta), "count": int(r.count),
                        "makespan_s": float(r.makespan_s), "d_s": round(float(r.d), 1),
                        "d_pct": round(100 * float(r.d) / base, 2), "energy_kwh": round(float(r.energy_kwh), 4),
                        "sorties": int(r.sorties), "tardiness": float(r.tardiness)} for r in rs.itertuples()],
             "order_top_to_bottom": [f"{g}{res}" for g, res in rank.index[::-1]],
             "all_on_time": bool((rs.tardiness <= 1e-9).all() and (rs.hard_viol_s <= 1e-9).all())}
    P.save(fig, "q2", "Q2-25_资源弹性龙卷风图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-26 电池—无人机配比图
# ---------------------------------------------------------------------------
def q2_26():
    """横轴 = 架次的电池占用 / 无人机占用（(往返 + 充满) / 往返，小点为各架次，大标记为机型平均），
    纵轴 = 库存电池数 / 无人机数；对角线下方表示电池不够让每架无人机连续出动。竖线为与对角线的差距。"""
    s = D.sorties()
    tp = D.types()
    s = s.assign(r=(s.duration_s + s.charge_s) / s.duration_s)
    fig, ax, pal = P.figure("q2", (107, 84))
    lo, hi = 1.40, 2.25
    ax.add_patch(Polygon([(lo, lo), (hi, hi), (hi, lo)], closed=True, fc=pal.fill["band"], ec="none", zorder=0))
    ax.plot([lo, hi], [lo, hi], color=pal.ref, lw=0.9, ls=(0, (4, 2.5)), zorder=1)
    ax.text(2.215, 1.455, "电池不足以\n连续出动", ha="right", va="bottom", fontsize=7.5, color="#A0757A",
            linespacing=1.2)
    ax.text(1.435, 2.20, "无人机为瓶颈", ha="left", va="top", fontsize=7.5, color=SUB)
    ax.text(1.87, 1.905, "y = x", ha="right", va="bottom", fontsize=7.5, color=SUB, rotation=0)
    rng = np.random.default_rng(3)
    stats = {}
    offs = {"A": 0.0, "B": -0.032, "C": 0.032}
    for g in D.TYPES:
        x = s[s.type_id == g]
        n_d, n_b = int(tp.loc[g, "n_drones"]), int(tp.loc[g, "n_batteries"])
        y = n_b / n_d
        mr = float(x.r.mean())
        jy = y + offs[g] + rng.uniform(-0.012, 0.012, len(x))
        ax.plot(x.r, jy, ls="", marker=pal.extra["markers"][g], ms=3.4, mfc=pal.fill[g], mec=pal.line[g], mew=0.5,
                alpha=0.75, zorder=3)
        ax.plot([mr, mr], [y, mr], color=pal.line[g], lw=1.1, zorder=4, solid_capstyle="butt")
        ax.plot(mr, y, ls="", marker=pal.extra["markers"][g], ms=8, mfc=pal.fill[g], mec=pal.line[g], mew=1.0,
                zorder=6)
        need = n_d * mr
        diff = n_b - need
        lab = f"{g} 型：需 {need:.1f} 组，有 {n_b} 组"
        stats[g] = {"n_drones": n_d, "n_batteries": n_b, "stock_ratio": round(y, 4), "mean_ratio": round(mr, 4),
                    "agg_ratio": round(float((x.duration_s + x.charge_s).sum() / x.duration_s.sum()), 4),
                    "ratio_range": [round(float(x.r.min()), 4), round(float(x.r.max()), 4)],
                    "batteries_needed": round(need, 2), "surplus": round(diff, 2), "sorties": int(len(x))}
        pos = {"A": (mr + 0.035, (y + mr) / 2, "left"), "B": (mr - 0.05, y + 0.075, "right"),
               "C": (2.24, 1.925, "right")}[g]
        if g == "C":
            lab = f"{g} 型：需 {need:.1f} 组\n有 {n_b} 组"
        ax.text(pos[0], pos[1], lab, ha=pos[2], va="center", fontsize=7.5, color=pal.line[g], zorder=7,
                linespacing=1.2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xticks([1.4, 1.6, 1.8, 2.0, 2.2])
    ax.set_yticks([1.4, 1.6, 1.8, 2.0, 2.2])
    ax.set_xlabel("电池占用 / 无人机占用")
    ax.set_ylabel("库存电池数 / 无人机数")
    from matplotlib.legend_handler import HandlerTuple
    handles = [handle(pal.fill[g], pal.line[g], pal.extra["markers"][g], 6.5, label=f"{g} 型") for g in D.TYPES]
    small = tuple(handle(pal.fill[g], pal.line[g], pal.extra["markers"][g], 3.4, mew=0.5) for g in D.TYPES)
    labels = [h.get_label() for h in handles] + ["小标记为单个架次，大标记为平均"]
    P.legend_top(ax, handles=handles + [small], labels=labels, ncol=4, center=True, fontsize=7.5,
                 columnspacing=1.0, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)})
    P.save(fig, "q2", "Q2-26_电池无人机配比图", stats=stats)


FIGS = [("Q2-25", q2_25), ("Q2-26", q2_26)]
