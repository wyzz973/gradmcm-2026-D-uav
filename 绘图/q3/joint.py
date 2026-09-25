"""问题三 C 组：联合调度时序与通信保障（Q3-17 ~ Q3-24）。"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import plot as P
from q3 import calc_b as B
from q3 import data as D
from q3.draw_b import (
    GROUND_LINE,
    INK,
    KIND_GROUP,
    MUTED,
    NEUTRAL,
    PHASE_CN,
    STATION_ORDER,
    TURN_FC,
    fmt_s,
    matrix_legend,
    mix,
    mode_handles,
    relay_colors,
    relay_segments,
    short,
    switch_handle,
    time_axis,
)


# ---------------------------------------------------------------------------
# Q3-17 通信保障泳道
# ---------------------------------------------------------------------------
def q3_17():
    """25 个运输架次一行一个：段色 = 保障方式（直连 / W / E / N），白色细分隔 = 通信阶段边界，
    细线 = 地面准备与装载，倒三角 = 途中切换；顶部三行为三站的值守时段，虚线把值守起止延伸到下方各行。"""
    sol = D.solution("main")
    comm = D.comm()
    rel = {r.station_id: r for r in sol.relays}
    sw = B.switches()
    fig, ax, pal = P.figure("q3", (160, 132))
    h = P.GANTT_H
    st_y = {s: i for i, s in enumerate(STATION_ORDER)}
    y0 = len(STATION_ORDER) + 0.9
    sorties = sorted(sol.sorties, key=lambda s: s.sortie_id)
    ty = {s.sortie_id: y0 + i for i, s in enumerate(sorties)}
    y_end = y0 + len(sorties) - 1
    # 值守时段（顶部）与虚线引导
    for s in STATION_ORDER:
        r = rel[s]
        P.gantt_bar(ax, st_y[s], r.link_ready_s, r.service_end_s, pal.fill[s], ec="white", lw=0.4)
        for t in (r.link_ready_s, r.service_end_s):
            ax.plot([t, t], [st_y[s] + h / 2, y_end + 0.5], color=pal.line[s], lw=0.5, ls=(0, (2.5, 2)),
                    alpha=0.75, zorder=1)
    # 运输架次
    for s in sorties:
        y = ty[s.sortie_id]
        ax.plot([s.start_s, s.takeoff_s], [y, y], color=GROUND_LINE, lw=1.0, solid_capstyle="butt", zorder=2)
        for c in comm[comm.sortie_id == s.sortie_id].itertuples():
            P.gantt_bar(ax, y, c.t0_s, c.t1_s, pal.fill[c.mode_key], ec="white", lw=0.3)
    for x in sw.itertuples():
        ax.plot(x.t_s, ty[x.sortie_id] - h / 2 - 0.12, ls="", marker="v", ms=4.2, mfc=INK, mec="white", mew=0.4,
                zorder=6)
    ax.axhline(y0 - 0.95, color="#D9D5CF", lw=0.6, zorder=0.5)
    ax.set_yticks([st_y[s] for s in STATION_ORDER] + [ty[s.sortie_id] for s in sorties],
                  [f"{s} 站值守" for s in STATION_ORDER] + [short(s.sortie_id) for s in sorties])
    ax.tick_params(axis="y", length=0, labelsize=7.5, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y_end + 0.6, -0.6)
    t_max = 6000.0
    time_axis(ax, t_max)
    P.light_grid(ax, axis="x")
    handles = mode_handles(pal) + [Line2D([], [], color=GROUND_LINE, lw=1.0, label="地面准备与装载"),
                                   switch_handle()]
    P.legend_top(ax, ncol=len(handles), handles=handles, labels=[h_.get_label() for h_ in handles], fontsize=7.5,
                 columnspacing=1.1, handlelength=1.3)
    # 统计
    by = comm.groupby("mode_key").dur_s.agg(["size", "sum"])
    tot = comm.groupby("sortie_id").dur_s.sum()
    relay_s = comm[comm.mode_key != "direct"].groupby("sortie_id").dur_s.sum()
    share = (relay_s / tot).dropna()
    stats = {"segments": int(len(comm)), "sorties": len(sorties),
             "by_mode": {k: {"segments": int(v["size"]), "seconds": round(float(v["sum"]), 1)} for k, v in by.iterrows()},
             "direct_s": round(float(by.loc["direct", "sum"]), 1),
             "relay_s": round(float(by.drop("direct")["sum"].sum()), 1),
             "relay_segments": int(by.drop("direct")["size"].sum()),
             "sorties_using_relay": int(len(share)),
             "relay_share_mean_used_pct": round(100 * float(share.mean()), 1),
             "relay_share_mean_all_pct": round(100 * float(share.sum() / len(sorties)), 1),
             "relay_share_max_pct": round(100 * float(share.max()), 1),
             "relay_share_max_sortie": str(share.idxmax()),
             "switches": [{"sortie": x.sortie_id, "t_s": round(x.t_s, 1), "from": x["from"], "to": x["to"]}
                          for _, x in sw.iterrows()],
             "duty_s": {s: [round(rel[s].link_ready_s, 1), round(rel[s].service_end_s, 1)] for s in STATION_ORDER},
             "direct_only_sorties": sorted(set(comm.sortie_id) - set(share.index))}
    P.save(fig, "q3", "Q3-17_通信保障泳道", stats=stats)


# ---------------------------------------------------------------------------
# Q3-18 联合资源甘特图
# ---------------------------------------------------------------------------
def _bracket(ax, y0, y1, label, x=-0.085, fontsize=7.5):
    """左侧分组括号（坐标区比例横坐标 x，数据纵坐标 y0–y1）与组名。"""
    from matplotlib.transforms import blended_transform_factory as btf
    tr = btf(ax.transAxes, ax.transData)
    d = 0.006
    ax.plot([x + d, x, x, x + d], [y0, y0, y1, y1], color="#8C867C", lw=0.6, transform=tr, clip_on=False, zorder=5)
    ax.text(x - 0.008, (y0 + y1) / 2, label, rotation=90, ha="right", va="center", fontsize=fontsize, transform=tr,
            color=INK)


def q3_18():
    """运输机 8 行、中继机 2 行、能源组件 6 行，共享时间轴。
    运输架次按作业阶段用中性暖灰的明度区分（准备最深 → 飞行最浅），架次号写在准备段上；中继架次：准备同运输机，
    转场 = 站点色浅调、建链 = 站点深色、值守 = 站点色，落地后的周转为虚线框；能源组件：站点色虚线框 = 随该站中继架次在用，
    斜线 = 充电。"""
    sol = D.solution("main")
    tr = D.transport()
    rl = D.relays()
    fig, ax, pal = P.figure("q3", (160, 120))
    h = P.GANTT_H
    drones = sorted(tr.drone_id.unique())
    dtype = tr.groupby("drone_id").type_id.first().to_dict()
    modules = B.module_ids()
    relays_ = sorted(rl.relay_id.unique())
    gap = 0.9
    y, rows, labels, groups = 0.0, {}, [], []
    type_groups = [[d for d in drones if dtype[d] == t] for t in D.TYPES if any(dtype[d] == t for d in drones)]
    for gi, grp in enumerate(type_groups + [relays_, modules]):
        ys = []
        for k in grp:
            rows[k] = y
            labels.append(k)
            ys.append(y)
            y += 1
        groups.append((ys[0], ys[-1]))
        y += gap if gi >= len(type_groups) - 1 else 0.25
    t_end = 7000.0
    # 运输架次
    by_id = {s.sortie_id: s for s in sol.sorties}
    for s in tr.itertuples():
        so = by_id[s.sortie_id]
        yy = rows[s.drone_id]
        for ph in so.phases:
            g = KIND_GROUP[ph.kind]
            P.gantt_bar(ax, yy, ph.t0_s, ph.t1_s, NEUTRAL[g], ec="white", lw=0.35 if g == "fly" else 0.5)
        prep = so.phases[0]
        ax.text((prep.t0_s + prep.t1_s) / 2, yy, short(s.sortie_id), ha="center", va="center", fontsize=6.5,
                color="white", zorder=6, gid="inside")
    # 中继架次
    for r in sol.relays:
        yy = rows[r.relay_id]
        col = relay_colors(pal, r.station_id)
        for k, a, b in relay_segments(r):
            P.gantt_bar(ax, yy, a, b, col[k], ec="white", lw=0.5 if k != "link" else 0.0)
        ax.add_patch(Rectangle((r.return_s, yy - h / 2), B.turnaround_s(), h, fc=TURN_FC, ec="#A9A397", lw=0.5,
                               ls=(0, (2, 1.2)), zorder=2.5))
        ax.text((r.link_ready_s + r.service_end_s) / 2, yy, short(r.relay_sortie_id), ha="center", va="center",
                fontsize=6.5, color=INK, zorder=6, gid="inside")
    # 能源组件
    for r in rl.itertuples():
        yy = rows[r.module_id]
        ax.add_patch(Rectangle((r.start_s, yy - h / 2), r.return_s - r.start_s, h, fc="white",
                               ec=pal.line[r.station_id], lw=0.7, ls=(0, (2.5, 1.2)), zorder=3))
        P.gantt_bar(ax, yy, r.return_s, r.return_s + r.charge_s, "white", ec="#A9A397", lw=0.5,
                    hatch=pal.extra["hatches"]["charge"])
    used = sorted(set(rl.module_id))
    idle = [m for m in modules if m not in used]
    if idle:
        for m in idle:
            ax.plot([0, t_end], [rows[m], rows[m]], color="#E4E1DC", lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.text(t_end / 2, (rows[idle[0]] + rows[idle[-1]]) / 2, "未使用", ha="center", va="center", fontsize=7.5,
                color=MUTED, bbox=dict(fc="white", ec="none", pad=1.2))
    # 联合完成时刻
    mk = float(sol.metrics["makespan_s"])
    ax.axvline(mk, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=1.5)
    ax.text(mk - 60, rows[modules[-1]], f"联合完成 {fmt_s(mk)} s", ha="right", va="center", fontsize=7.5, color=INK,
            bbox=dict(fc="white", ec="none", pad=1.0), zorder=5)
    ax.set_yticks([rows[k] for k in labels], labels)
    ax.tick_params(axis="y", length=0, labelsize=7.5, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y - gap - 0.4, -0.6)
    time_axis(ax, t_end)
    P.light_grid(ax, axis="x")
    names = [f"{dtype[g[0]]} 型" for g in type_groups] + ["中继机", "能源组件"]
    for (a, b), lab in zip(groups, names, strict=True):
        _bracket(ax, a - 0.4, b + 0.4, lab)
    # 图例：左为中性阶段与状态，右为站点色矩阵（建链、值守、组件在用）
    hs = [Rectangle((0, 0), 1, 1, fc=NEUTRAL[g], ec="none", label=PHASE_CN[g]) for g in ("prep", "load", "hand", "fly")]
    hs += [Rectangle((0, 0), 1, 1, fc=TURN_FC, ec="#A9A397", lw=0.5, ls=(0, (2, 1.2)), label="中继机周转"),
           Rectangle((0, 0), 1, 1, fc="white", ec="#A9A397", lw=0.5, hatch=pal.extra["hatches"]["charge"],
                     label="组件充电")]
    ax.legend(hs, [x.get_label() for x in hs], loc="lower left", bbox_to_anchor=(0.0, 1.03), ncol=3,
              borderaxespad=0, fontsize=7.5, columnspacing=1.2, handlelength=1.4)
    sty = {"转场": lambda s: {"fc": relay_colors(pal, s)["transit"]}, "建链": lambda s: {"fc": pal.line[s]},
           "值守": lambda s: {"fc": pal.fill[s]},
           "组件在用": lambda s: {"fc": "white", "ec": pal.line[s], "lw": 0.7, "ls": (0, (2.5, 1.2))}}
    matrix_legend(ax, STATION_ORDER, list(sty), lambda r, c: sty[c](r), bbox=(0.55, 1.015, 0.42, 0.135),
                  row_labels={s: f"{s} 站" for s in STATION_ORDER}, fontsize=7.5, cell=(0.62, 0.62))
    busy = {d: float(tr[tr.drone_id == d].eval("return_s - start_s").sum()) for d in drones}
    reuse = {}
    for m, g in rl.sort_values("start_s").groupby("module_id"):
        g = g.reset_index(drop=True)
        reuse[m] = [round(float(g.start_s[i] - g.module_ready_s[i - 1]), 1) for i in range(1, len(g))]
    r01 = rl[rl.relay_id == "R01"].sort_values("start_s").reset_index(drop=True)
    stats = {"makespan_s": round(mk, 1), "drones": drones, "drone_type": dtype,
             "sorties_per_drone": tr.groupby("drone_id").size().to_dict(),
             "drone_busy_s": {d: round(v, 1) for d, v in busy.items()},
             "relay_sorties": {short(r.relay_sortie_id): {"relay": r.relay_id, "module": r.module_id,
                                                          "station": r.station_id, "start_s": round(r.start_s, 1),
                                                          "link_ready_s": round(r.link_ready_s, 1),
                                                          "service_end_s": round(r.service_end_s, 1),
                                                          "return_s": round(r.return_s, 1),
                                                          "charge_s": round(r.charge_s, 1),
                                                          "module_ready_s": round(r.module_ready_s, 1)}
                               for r in rl.itertuples()},
             "modules_used": used, "modules_total": len(modules),
             "R01_idle_between_s": round(float(r01.start_s[1] - r01.free_s[0]), 1) if len(r01) > 1 else None,
             "module_ready_to_reuse_s": reuse}
    P.save(fig, "q3", "Q3-18_联合资源甘特图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-19 区间包含同步示意（E 站：RS001 与它保障的 4 个运输架次）
# ---------------------------------------------------------------------------
def _lanes_q319(ax, pal, rel, rows, comm, sorties, h):
    """Q3-19 主图与放大图共用：中继架次一行 + 所保障运输架次各一行。"""
    col = relay_colors(pal, rel.station_id)
    for k, a, b in relay_segments(rel):
        P.gantt_bar(ax, rows[rel.relay_sortie_id], a, b, col[k], ec="white", lw=0.5 if k != "link" else 0.0)
    for so in sorties:
        y = rows[so.sortie_id]
        ax.plot([so.start_s, so.takeoff_s], [y, y], color=GROUND_LINE, lw=1.0, solid_capstyle="butt", zorder=2)
        for c in comm[comm.sortie_id == so.sortie_id].itertuples():
            P.gantt_bar(ax, y, c.t0_s, c.t1_s, pal.fill[c.mode_key], ec="white", lw=0.3)
    for t in (rel.link_ready_s, rel.service_end_s):
        ax.axvline(t, color=pal.line[rel.station_id], lw=0.7, ls=(0, (3, 2)), zorder=4)


def _slack_arrow(ax, y, a, b, label, side, color=INK, fs=7.0):
    """[a, b] 之间的双向箭头（行中心）与松弛标注（side = "left" / "right" 写在箭头外侧）。"""
    ax.annotate("", (a, y), (b, y), arrowprops=dict(arrowstyle="<->", color=color, lw=0.6, shrinkA=0, shrinkB=0,
                                                    mutation_scale=5), zorder=7)
    x = min(a, b) if side == "left" else max(a, b)
    off = -0.25 if side == "left" else 0.25
    ax.text(x + off, y, label, ha="right" if side == "left" else "left", va="center", fontsize=fs, color=color,
            zorder=7)


def q3_19():
    """E 站中继架次 RS001 的值守时段 [建链完成, 值守结束]（两条虚线）必须整段包含它所保障的每个覆盖组（运输架次的
    盲区窗，E 站色段）。右侧两个放大窗给出两端的松弛：最早的盲区窗只比建链完成晚约 1 s，最晚的盲区窗只比值守结束早约 1 s。"""
    sol = D.solution("main")
    comm = D.comm()
    runs = B.relay_runs()
    rel = next(r for r in sol.relays if r.station_id == "E")
    served = sorted(runs[runs.relay_sortie_id == rel.relay_sortie_id].sortie_id.unique())
    by_id = {x.sortie_id: x for x in sol.sorties}
    sorties = [by_id[x] for x in served]
    rows = {rel.relay_sortie_id: 0.0}
    rows.update({sid: 1.25 + i for i, sid in enumerate(served)})
    y_last = rows[served[-1]]
    h = P.GANTT_H
    W_, H_ = 160, 76
    L, R, Bm, T = 17.0, 55.0, 10.0, 11.0
    fig, ax, pal = P.fixed_figure("q3", H_, width_mm=W_, left_mm=L, right_mm=R, bottom_mm=Bm, top_mm=T)
    _lanes_q319(ax, pal, rel, rows, comm, sorties, h)
    grp = runs[runs.relay_sortie_id == rel.relay_sortie_id]
    first = grp.loc[grp.slack_left_s.idxmin()]
    last = grp.loc[grp.slack_right_s.idxmin()]
    ecol = pal.line[rel.station_id]
    y_top = -0.62
    ax.text(rel.link_ready_s - 18, y_top, f"建链完成 {rel.link_ready_s:.1f} s", ha="right", va="center", fontsize=7,
            color=ecol)
    ax.text(rel.service_end_s + 18, y_top, f"值守结束 {rel.service_end_s:.1f} s", ha="left", va="center", fontsize=7,
            color=ecol)
    # 值守时长
    yb = y_last + 0.72
    ax.annotate("", (rel.link_ready_s, yb), (rel.service_end_s, yb),
                arrowprops=dict(arrowstyle="<->", color=ecol, lw=0.6, shrinkA=0, shrinkB=0, mutation_scale=6))
    ax.text((rel.link_ready_s + rel.service_end_s) / 2, yb - 0.08, f"值守 {rel.service_end_s - rel.link_ready_s:.0f} s",
            ha="center", va="bottom", fontsize=7, color=ecol, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_yticks(list(rows.values()), [short(k) for k in rows])
    ax.tick_params(axis="y", length=0, labelsize=7.5, pad=2)
    ax.spines["left"].set_visible(False)
    ylim = (y_last + 1.05, -0.95)
    ax.set_ylim(*ylim)
    t_max = 500 * np.ceil((rel.return_s + 60) / 500)
    time_axis(ax, t_max, step=500)
    P.light_grid(ax, axis="x")
    # 放大窗
    zw = 10.0
    windows = [(rel.link_ready_s - 4.0, rel.link_ready_s - 4.0 + zw), (rel.service_end_s - 6.5, rel.service_end_s + 3.5)]
    x0 = W_ - R + 5.0
    zwid, zgap = 21.0, 6.0
    zaxes = []
    for k, (a, b) in enumerate(windows):
        zx = fig.add_axes([(x0 + k * (zwid + zgap)) / W_, Bm / H_, zwid / W_, 1 - (Bm + T) / H_])
        _lanes_q319(zx, pal, rel, rows, comm, sorties, h)
        zx.set_xlim(a, b)
        zx.set_ylim(*ylim)
        zx.set_yticks([])
        zx.xaxis.set_major_locator(__import__("matplotlib.ticker", fromlist=["MultipleLocator"]).MultipleLocator(5))
        zx.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
        for sp in ("left", "top", "right"):
            zx.spines[sp].set_visible(True)
            zx.spines[sp].set_color("#CFCAC2")
            zx.spines[sp].set_linewidth(0.5)
        zx.spines["bottom"].set_color("#CFCAC2")
        zx.tick_params(axis="x", labelsize=7.5)
        zaxes.append(zx)
    zl, zr = zaxes
    for _, g in grp.iterrows():
        if g.slack_left_s < zw - 4.0:
            _slack_arrow(zl, rows[g.sortie_id], rel.link_ready_s, g.t0_s, f"{g.slack_left_s:.1f} s", "left")
        if g.slack_right_s < 6.5:
            _slack_arrow(zr, rows[g.sortie_id], g.t1_s, rel.service_end_s, f"{g.slack_right_s:.1f} s", "right")
    zl.text(0.5, 1.0, "放大", transform=zl.transAxes, ha="center", va="bottom", fontsize=7, color=MUTED)
    zr.text(0.5, 1.0, "放大", transform=zr.transAxes, ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_xlabel("")
    fig.text((L + (W_ - R - L) / 2) / W_, 1.2 / H_, "时刻 / s", ha="center", va="bottom", fontsize=9)
    fig.text((x0 + zwid + zgap / 2) / W_, 1.2 / H_, "时刻 / s", ha="center", va="bottom", fontsize=9)
    col = relay_colors(pal, rel.station_id)
    hs = [Rectangle((0, 0), 1, 1, fc=pal.fill["direct"], ec=pal.line["direct"], lw=0.4, label="直连"),
          Rectangle((0, 0), 1, 1, fc=col["service"], ec="none", label=f"{rel.station_id} 站值守 / 中继"),
          Rectangle((0, 0), 1, 1, fc=col["prep"], ec="none", label="中继准备"),
          Rectangle((0, 0), 1, 1, fc=col["transit"], ec="none", label="转场"),
          Rectangle((0, 0), 1, 1, fc=col["link"], ec="none", label="建链"),
          Line2D([], [], color=GROUND_LINE, lw=1.0, label="地面准备与装载")]
    fig.legend(hs, [x.get_label() for x in hs], loc="upper left", bbox_to_anchor=(L / W_, 1 - 0.8 / H_), ncol=6,
               fontsize=7.5, columnspacing=1.1, handlelength=1.3, borderaxespad=0, frameon=False)
    stats = {"relay_sortie": rel.relay_sortie_id, "station": rel.station_id,
             "link_ready_s": round(rel.link_ready_s, 2), "service_end_s": round(rel.service_end_s, 2),
             "service_s": round(rel.service_end_s - rel.link_ready_s, 1), "served": served,
             "groups": [{"sortie": g.sortie_id, "t0_s": round(g.t0_s, 2), "t1_s": round(g.t1_s, 2),
                         "slack_left_s": round(g.slack_left_s, 2), "slack_right_s": round(g.slack_right_s, 2)}
                        for _, g in grp.iterrows()],
             "binding_left": {"sortie": first.sortie_id, "slack_s": round(float(first.slack_left_s), 2)},
             "binding_right": {"sortie": last.sortie_id, "slack_s": round(float(last.slack_right_s), 2)},
             "union_s": [round(float(grp.t0_s.min()), 2), round(float(grp.t1_s.max()), 2)],
             "all_groups_min_slack_s": {st: {"left": round(float(g.slack_left_s.min()), 2),
                                             "right": round(float(g.slack_right_s.min()), 2)}
                                        for st, g in runs.groupby("station")}}
    P.save(fig, "q3", "Q3-19_区间包含同步示意", stats=stats, tight=False)


# ---------------------------------------------------------------------------
# Q3-20 Marey 时—距图
# ---------------------------------------------------------------------------
def q3_20():
    """横轴 = 时刻，纵轴 = 运输机到 G01 的水平距离；细灰线 = 直连，粗色线 = 由某站中继（盲区段）；
    三站的值守画成悬停点距离处的同色浅带（横向范围 = 值守时段）；虚线 = 遮挡时直连的最远距离。"""
    from matplotlib.legend_handler import HandlerTuple

    sol = D.solution("main")
    comm = D.comm()
    rel = {r.station_id: r for r in sol.relays}
    sd = B.station_dist_m()
    lim = B.link_limits_m()
    fig, ax, pal = P.figure("q3", (160, 92))
    bw = 0.11
    band = {s: mix(pal.fill[s], 0.5) for s in STATION_ORDER}
    for s in STATION_ORDER:
        r = rel[s]
        y = sd[s] / 1000
        ax.add_patch(Rectangle((r.link_ready_s, y - bw), r.service_end_s - r.link_ready_s, 2 * bw, fc=band[s],
                               ec="none", zorder=1))
    d_obs = lim["direct"][1] / 1000
    ax.axhline(d_obs, color=pal.ref, lw=0.7, ls=(0, (4, 2.5)), zorder=0.8)
    by_id = {x.sortie_id: x for x in sol.sorties}
    dmax = 0.0
    for sid, g in comm.groupby("sortie_id"):
        so = by_id[sid]
        tk = B.track(so, so.takeoff_s, so.return_s, step_s=2.0)
        dmax = max(dmax, tk.d_m.max())
        ax.plot(tk.t, tk.d_m / 1000, color=pal.line["direct"], lw=0.55, alpha=0.85, zorder=2, solid_joinstyle="round")
        for c in g.itertuples():
            if c.mode_key == "direct":
                continue
            seg = tk[(tk.t >= c.t0_s - 1e-6) & (tk.t <= c.t1_s + 1e-6)]
            ax.plot(seg.t, seg.d_m / 1000, color=pal.fill[c.mode_key], lw=1.9, zorder=3, solid_capstyle="butt",
                    solid_joinstyle="round")
    sw = B.switches()
    for x in sw.itertuples():
        so = by_id[x.sortie_id]
        tk = B.track(so, x.t_s, x.t_s + 1e-6, step_s=1.0)
        ax.plot(x.t_s, tk.d_m.iloc[0] / 1000 + 0.3, ls="", marker="v", ms=4.2, mfc=INK, mec="white", mew=0.4,
                zorder=6)
    time_axis(ax, 6000.0)
    top = float(np.ceil(dmax / 1000))
    ax.set_ylim(0, top + 0.3)
    ax.set_yticks(np.arange(0, top + 0.1, 2))
    ax.spines["left"].set_bounds(0, top)
    ax.set_ylabel("到 G01 的水平距离 / km")
    hs, labs = [], []
    for s in STATION_ORDER:
        hs.append((Rectangle((0, 0), 1, 1, fc=band[s], ec="none"), Line2D([], [], color=pal.fill[s], lw=1.9)))
        labs.append(f"{s} 站中继 / 值守")
    hs += [Line2D([], [], color=pal.line["direct"], lw=0.8), Line2D([], [], color=pal.ref, lw=0.7, ls=(0, (4, 2.5))),
           switch_handle()]
    labs += ["直连", f"遮挡时直连最远 {d_obs:.2f} km", "途中切换"]
    P.legend_top(ax, ncol=3, handles=hs, labels=labs, fontsize=7.5, columnspacing=1.6, handlelength=1.8,
                 handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
    runs = B.relay_runs()
    d_start = []
    for x in runs.itertuples():
        so = by_id[x.sortie_id]
        tk = B.track(so, x.t0_s, x.t0_s + 1e-6, step_s=1.0)
        d_start.append(float(tk.d_m.iloc[0]))
    stats = {"station_dist_km": {s: round(v / 1000, 2) for s, v in sd.items()},
             "direct_obs_limit_km": round(d_obs, 3), "direct_los_limit_km": round(lim["direct"][0] / 1000, 3),
             "max_dist_km": round(dmax / 1000, 2),
             "relay_group_start_dist_km": [round(min(d_start) / 1000, 2), round(max(d_start) / 1000, 2)],
             "relay_group_start_dist_median_km": round(float(np.median(d_start)) / 1000, 2),
             "n_groups": int(len(runs))}
    P.save(fig, "q3", "Q3-20_Marey时距图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-21 中继并发服务剖面
# ---------------------------------------------------------------------------
def q3_21():
    """各站中继同时保障的运输架次数（阶梯线，站点色，浅色填充，只画值守时段内）；灰色细阶梯 = 在飞运输架次总数；
    横轴下方的同色细条为各站值守时段；峰值处标数值。"""
    sol = D.solution("main")
    rel = {r.station_id: r for r in sol.relays}
    conc = B.concurrency()
    ta, va = B.airborne()
    fig, ax, pal = P.figure("q3", (160, 70))
    ax.step(ta, va, where="post", color=pal.line["direct"], lw=0.8, zorder=2)
    peaks = {}
    for s in STATION_ORDER:
        t, v = conc[s]
        r = rel[s]
        keep = (t >= r.link_ready_s - 1e-6) & (t <= r.service_end_s + 1e-6)
        tt = np.r_[r.link_ready_s, t[keep], r.service_end_s]
        vv = np.r_[0, v[keep], 0]
        P.step_profile(ax, tt, vv, pal.line[s], lw=1.1, fill=pal.fill[s], alpha=0.35,
                       zorder=3 + STATION_ORDER.index(s) * 0.1)
        k = int(np.argmax(v))
        peaks[s] = {"n": int(v[k]), "t0_s": round(float(t[k]), 1), "t1_s": round(float(t[k + 1]), 1),
                    "dur_s": round(float(t[k + 1] - t[k]), 1)}
        ax.text((t[k] + t[k + 1]) / 2, v[k] + 0.18, f"{int(v[k])}", ha="center", va="bottom", fontsize=7.5,
                color=pal.line[s], zorder=6)
    # 值守时段（横轴上方的细条，直接标注）
    lane = {"E": -0.62, "W": -0.62, "N": -1.02}
    for s in STATION_ORDER:
        r = rel[s]
        y = lane[s]
        ax.add_patch(Rectangle((r.link_ready_s, y - 0.12), r.service_end_s - r.link_ready_s, 0.24, fc=pal.fill[s],
                               ec="none", zorder=2))
        ax.text(r.link_ready_s - 40, y, f"{s} 站值守", ha="right", va="center", fontsize=7, color=pal.line[s])
    ymax = int(max(va.max(), max(p["n"] for p in peaks.values())))
    ax.set_ylim(-1.3, ymax + 0.9)
    ax.set_yticks(range(0, ymax + 1, 2))
    ax.spines["left"].set_bounds(0, ymax)
    ax.set_ylabel("架次数")
    time_axis(ax, 6000.0)
    P.light_grid(ax, axis="y")
    ax.axhline(0, color="#D9D5CF", lw=0.5, zorder=1)
    hs = [Line2D([], [], color=pal.line["direct"], lw=0.8, label="在飞运输架次")]
    hs += [Rectangle((0, 0), 1, 1, fc=mix(pal.fill[s], 0.5), ec=pal.line[s], lw=1.0, label=f"{s} 站同时保障")
           for s in STATION_ORDER]
    P.legend_top(ax, ncol=len(hs), handles=hs, labels=[x.get_label() for x in hs], fontsize=7.5, columnspacing=1.4)
    runs = B.relay_runs()
    busy = {}
    for s in STATION_ORDER:
        t, v = conc[s]
        dt = np.diff(np.r_[t, rel[s].service_end_s])
        busy[s] = round(float(np.sum(dt[v > 0]) / (rel[s].service_end_s - rel[s].link_ready_s) * 100), 1)
    over = {}
    for cap_ in (3, 4, 5):
        over[cap_] = {}
        for s_ in STATION_ORDER:
            t, v = conc[s_]
            dt = np.diff(np.r_[t, rel[s_].service_end_s])
            over[cap_][s_] = round(float(np.sum(dt[v > cap_])), 1)
    stats = {"peak": peaks, "airborne_max": int(va.max()), "over_cap_s": over,
             "sorties_per_station": runs.groupby("station").sortie_id.nunique().to_dict(),
             "groups_per_station": runs.groupby("station").size().to_dict(),
             "duty_busy_pct": busy,
             "mean_concurrency_during_duty": {s: round(float(np.sum(np.diff(np.r_[conc[s][0], rel[s].service_end_s])
                                                                   * conc[s][1])
                                                            / (rel[s].service_end_s - rel[s].link_ready_s)), 2)
                                              for s in STATION_ORDER}}
    P.save(fig, "q3", "Q3-21_中继并发服务剖面", stats=stats)


# ---------------------------------------------------------------------------
# Q3-22 通信保障冲积图
# ---------------------------------------------------------------------------
def q3_22():
    """服务区 → 保障方式 → 通信阶段，带宽 = 保障秒数，流的颜色 = 保障方式。
    记录所属服务区：去程与区间航段记到目的服务区，返程记到出发服务区，投送记到所在服务区。"""

    from q3.draw_b import band, stack

    c = D.comm().copy()
    c["area"] = c.phase.map(B.segment_area)
    paths = c.groupby(["area", "mode_key", "kind"], as_index=False).dur_s.sum()
    mode_order = ["E", "N", "W", "direct"]
    kind_order = list(B.KINDS)
    by_area = c.pivot_table(index="area", columns="mode_key", values="dur_s", aggfunc="sum", fill_value=0.0)
    for m in mode_order:
        if m not in by_area:
            by_area[m] = 0.0

    def area_key(a):
        r = by_area.loc[a]
        relay = r[["E", "N", "W"]]
        if relay.sum() <= 0:
            return (len(mode_order), a)
        return (mode_order.index(relay.idxmax()), a)
    area_order = sorted(by_area.index, key=area_key)
    axes_nodes = [area_order, mode_order, kind_order]
    cols = ["area", "mode_key", "kind"]
    total = float(paths.dur_s.sum())
    gaps = [0.012 * total, 0.075 * total, 0.05 * total]
    fig, ax, pal = P.figure("q3", (160, 112))
    X = [0.0, 1.0, 2.0]
    Wd = [0.07, 0.40, 0.07]
    lay = [stack(nodes, paths.groupby(cols[k]).dur_s.sum().to_dict(), gaps[k]) for k, nodes in enumerate(axes_nodes)]
    rank = [{n: i for i, n in enumerate(nodes)} for nodes in axes_nodes]

    def side(k, which):
        pos = {}
        other = k - 1 if which == "in" else k + 1
        far = k + 1 if which == "in" else k - 1
        for node, grp in paths.groupby(cols[k]):
            keys = []
            for i, r in grp.iterrows():
                key = (rank[other][r[cols[other]]] if 0 <= other < 3 else 0,
                       rank[far][r[cols[far]]] if 0 <= far < 3 else 0)
                keys.append((key, i))
            top = lay[k][node][1]
            for _, i in sorted(keys):
                pos[i] = (top - paths.loc[i, "dur_s"], top)
                top -= paths.loc[i, "dur_s"]
        return pos
    outs = [side(k, "out") for k in range(2)]
    ins = [None] + [side(k, "in") for k in range(1, 3)]
    for k in range(2):
        for i, r in paths.iterrows():
            (a0, b0), (a1, b1) = outs[k][i], ins[k + 1][i]
            m = r["mode_key"]
            band(ax, X[k] + Wd[k] / 2, X[k + 1] - Wd[k + 1] / 2, a0, b0, a1, b1, pal.fill[m],
                 alpha=0.9 if m == "direct" else 0.72, zorder=1 + (0.5 if m != "direct" else 0) + 0.0001 * i)
    kind_cn = D.PHASE_KIND_CN
    for k, nodes in enumerate(axes_nodes):
        for nd in nodes:
            lo, hi = lay[k][nd]
            if k == 1:
                fc, ec = pal.fill[nd], pal.line[nd]
            else:
                fc, ec = "#EFEDEA", "#B3ABA0"
            ax.add_patch(Rectangle((X[k] - Wd[k] / 2, lo), Wd[k], hi - lo, fc=fc, ec=ec, lw=0.6, zorder=3))
            mid = (lo + hi) / 2
            if k == 0:
                ax.text(X[k] - Wd[k] / 2 - 0.03, mid, nd, ha="right", va="center", fontsize=7)
            elif k == 1:
                inside = hi - lo >= 0.045 * total
                ax.text(X[k], mid if inside else hi + 0.012 * total, f"{D.MODE_CN[nd]} {hi - lo:.0f} s",
                        ha="center", va="center" if inside else "bottom", fontsize=7.5, zorder=5,
                        gid="inside" if inside else None)
            else:
                ax.text(X[k] + Wd[k] / 2 + 0.03, mid, f"{kind_cn[nd]}\n{hi - lo:.0f} s", ha="left", va="center",
                        fontsize=7.5, linespacing=1.15)
    y_top = max(v[1] for lay_k in lay for v in lay_k.values())
    for k, name in enumerate(["服务区", "保障方式", "通信阶段"]):
        ax.text(X[k], y_top + 0.065 * total, name, ha="center", va="bottom", fontsize=8, color="#555555")
    ys = [v for lay_k in lay for v in sum(lay_k.values(), ())]
    ax.set_ylim(min(ys) - 0.01 * total, y_top + 0.1 * total)
    ax.set_xlim(-0.3, 2.42)
    ax.set_axis_off()
    by_mode = c.groupby("mode_key").dur_s.sum()
    by_kind_mode = c.pivot_table(index="kind", columns="mode_key", values="dur_s", aggfunc="sum", fill_value=0.0)
    relay_kind = by_kind_mode[["E", "N", "W"]].sum(axis=1)
    stats = {"total_s": round(total, 1), "by_mode_s": by_mode.round(1).to_dict(),
             "by_mode_share_pct": (100 * by_mode / total).round(1).to_dict(),
             "by_kind_s": c.groupby("kind").dur_s.sum().round(1).to_dict(),
             "relay_share_by_kind_pct": (100 * relay_kind / by_kind_mode.sum(axis=1)).round(1).to_dict(),
             "area_order": area_order,
             "direct_only_areas": [a for a in area_order if by_area.loc[a, ["E", "N", "W"]].sum() <= 0],
             "area_relay_s": {a: round(float(by_area.loc[a, ["E", "N", "W"]].sum()), 1) for a in area_order}}
    P.save(fig, "q3", "Q3-22_通信保障冲积图", stats=stats)


# ---------------------------------------------------------------------------
# Q3-23 代表架次航迹剖面（与 Q3-27 同宽同横轴，可上下拼接）
# ---------------------------------------------------------------------------
def q3_23():
    """Q3-T020（C 型，O01→S004→O01）：沿航迹的地形（阶梯填充）与飞行高度，线色 = 该时刻的保障方式，
    倒三角 = 途中由 W 站切换到 N 站。横轴与 Q3-27 相同，两图可上下拼接。"""
    from q3.draw_b import PAIR, PAIR_SORTIE, TERRAIN_EC, TERRAIN_FC, pair_time_axis, pair_xlim

    sol = D.solution("main")
    so = next(x for x in sol.sorties if x.sortie_id == PAIR_SORTIE)
    comm = D.comm()
    cs = comm[comm.sortie_id == PAIR_SORTIE].sort_values("t0_s")
    fig, ax, pal = P.fixed_figure("q3", 62, **PAIR)
    tt, zz = B.terrain_vs_time(so)
    x0, x1 = pair_xlim(so)
    base = 50 * np.floor((min(zz) - 40) / 50)
    ax.fill_between(tt, base, zz, color=TERRAIN_FC, lw=0, zorder=1)
    ax.plot(tt, zz, color=TERRAIN_EC, lw=0.45, zorder=1.1)
    tk = B.track(so, so.takeoff_s, so.return_s, step_s=1.0)
    used = []
    for c in cs.itertuples():
        seg = tk[(tk.t >= c.t0_s - 1e-6) & (tk.t <= c.t1_s + 1e-6)]
        colr = pal.line["direct"] if c.mode_key == "direct" else pal.fill[c.mode_key]
        ax.plot(seg.t, seg.alt, color=colr, lw=1.3 if c.mode_key == "direct" else 2.0, zorder=3,
                solid_capstyle="butt", solid_joinstyle="round")
        used.append(c.mode_key)
    sw = B.switches()
    sw = sw[sw.sortie_id == PAIR_SORTIE]
    for x in sw.itertuples():
        a = float(np.interp(x.t_s, tk.t, tk.alt))
        ax.plot(x.t_s, a + 28, ls="", marker="v", ms=4.4, mfc=INK, mec="white", mew=0.4, zorder=6)
    top = 50 * np.ceil((tk.alt.max() + 60) / 50)
    ax.set_ylim(base, top)
    ax.set_yticks(np.arange(100 * np.ceil(base / 100), top + 1, 100))
    ax.set_ylabel("海拔 / m")
    pair_time_axis(ax, so)
    modes = [m for m in ["direct", "W", "E", "N"] if m in used]
    hs = [Line2D([], [], color=pal.line["direct"] if m == "direct" else pal.fill[m], lw=1.3 if m == "direct" else 2.0,
                 label=D.MODE_CN[m]) for m in modes]
    hs += [switch_handle(4.4), Rectangle((0, 0), 1, 1, fc=TERRAIN_FC, ec=TERRAIN_EC, lw=0.45, label="沿线地形")]
    route = "→".join(so.route)
    ax.legend(handles=hs, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7.5, handlelength=1.6,
              labelspacing=0.5, borderaxespad=0, title=f"{short(so.sortie_id)} · {so.type_id} 型", title_fontsize=7.5)
    by = cs.groupby("mode_key").dur_s.sum()
    runs = B.relay_runs()
    rr = runs[runs.sortie_id == PAIR_SORTIE]
    stats = {"sortie": so.sortie_id, "type": so.type_id, "route": route,
             "takeoff_s": round(so.takeoff_s, 1), "return_s": round(so.return_s, 1),
             "cruise_alt_m": round(float(tk.alt.max()), 1),
             "comm_s": by.round(1).to_dict(),
             "relay_share_pct": round(100 * float(by.drop("direct", errors="ignore").sum() / by.sum()), 1),
             "groups": [{"station": g.station, "t0_s": round(g.t0_s, 1), "t1_s": round(g.t1_s, 1)} for g in rr.itertuples()],
             "switch_t_s": [round(x, 1) for x in sw.t_s],
             "switch_alt_m": [round(float(np.interp(x, tk.t, tk.alt)), 1) for x in sw.t_s]}
    P.save(fig, "q3", "Q3-23_代表架次航迹剖面", stats=stats, tight=False)


# ---------------------------------------------------------------------------
# Q3-24 三维轨迹与地形（备选）
# ---------------------------------------------------------------------------
VE_3D = 2.0                               # 竖向夸张倍数（≤ 2，图注写明）


def q3_24():
    """平行投影三维图：淡雅分层设色晕渲地形（竖向夸张 2 倍），25 个运输架次的航迹按保障方式着色（细灰 = 直连，
    粗色 = 由该站中继），倒三角 = 中继悬停点（竖直虚线落到地面），五角星 = O01 / G01，白点 = 服务区。
    三维遮挡较多，结论以 Q3-17、Q3-23 为准。"""
    import math

    from matplotlib.colors import LightSource

    from common import geo

    sol = D.solution("main")
    comm = D.comm()
    st = D.stations()
    nd = geo.nodes_table()
    lon_all = list(nd.lon) + list(st.lon)
    lat_all = list(nd.lat) + list(st.lat)
    pad = 0.012
    ext = (min(lon_all) - pad, max(lon_all) + pad, min(lat_all) - pad, max(lat_all) + pad)
    z, e = geo.dem_crop(ext)
    k = max(1, int(round(max(z.shape) / 300)))
    ny, nx = z.shape[0] // k, z.shape[1] // k
    z = z[:ny * k, :nx * k].astype(float).reshape(ny, k, nx, k).mean(axis=(1, 3))     # 块平均降采样
    from scipy.ndimage import gaussian_filter
    z = gaussian_filter(z, 0.8)                                                        # 轻微平滑，晕渲更柔和
    px = io_dem_px()
    lon = e[0] + (np.arange(nx) * k + k / 2) * px                                     # 块中心经纬度
    lat = e[3] - (np.arange(ny) * k + k / 2) * px
    lat0 = 0.5 * (lat.min() + lat.max())
    lon0, la0 = lon.min(), lat.min()
    kx, ky = 111.32 * math.cos(math.radians(lat0)), 110.574

    def to_xy(lo, la):
        return (np.asarray(lo) - lon0) * kx, (np.asarray(la) - la0) * ky

    X, Y = np.meshgrid(*to_xy(lon, lat))
    ls = LightSource(azdeg=315, altdeg=40)
    shade = ls.hillshade(z, vert_exag=1.6, dx=k * io_px_m()[0], dy=k * io_px_m()[1])
    tint = geo.HYPSO(np.clip((z - geo.ELEV_RANGE[0]) / (geo.ELEV_RANGE[1] - geo.ELEV_RANGE[0]), 0, 1))[..., :3]
    rgb = np.clip(tint * (0.60 + 0.46 * shade[..., None] ** 1.15), 0, 1)
    fig = __import__("matplotlib.pyplot", fromlist=["figure"]).figure(figsize=(160 / 25.4, 84 / 25.4))
    pal = __import__("style.theme", fromlist=["use"]).use("q3")
    ax = fig.add_axes([-0.02, -0.17, 1.04, 1.30], projection="3d", computed_zorder=False)
    ax.set_proj_type("ortho")
    ax.plot_surface(X, Y, z / 1000, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False,
                    shade=False, rasterized=True, zorder=1)
    by_id = {x.sortie_id: x for x in sol.sorties}
    for sid, g in comm.groupby("sortie_id"):
        so = by_id[sid]
        tk = B.track(so, so.takeoff_s, so.return_s, step_s=4.0)
        x_, y_ = to_xy(tk.lon.values, tk.lat.values)
        ax.plot(x_, y_, tk.alt.values / 1000, color=pal.line["direct"], lw=0.5, alpha=0.9, zorder=3)
        for c in g.itertuples():
            if c.mode_key == "direct":
                continue
            m = (tk.t >= c.t0_s - 1e-6) & (tk.t <= c.t1_s + 1e-6)
            ax.plot(x_[m], y_[m], tk.alt.values[m] / 1000, color=pal.fill[c.mode_key], lw=1.8, zorder=4,
                    solid_capstyle="butt")
    for sid, r in st.iterrows():
        x_, y_ = to_xy(r.lon, r.lat)
        ax.plot([x_, x_], [y_, y_], [r.ground_m / 1000, r.hover_alt_m / 1000], color=pal.line[sid], lw=0.8,
                ls=(0, (2, 1.5)), zorder=5)
        ax.plot([x_], [y_], [r.hover_alt_m / 1000], ls="", marker="v", ms=7, mfc=pal.fill[sid], mec=pal.line[sid],
                mew=0.8, zorder=6)
        ax.text(x_, y_, r.hover_alt_m / 1000 + 0.07, f"{sid} 站", fontsize=7.5, ha="center", va="bottom", zorder=7,
                path_effects=geo.HALO)
    areas = nd[nd.index.str.startswith("S")]
    ax_, ay_ = to_xy(areas.lon.values, areas.lat.values)
    ax.plot(ax_, ay_, areas.op_alt_m.values / 1000, ls="", marker="o", ms=3.4, mfc="white", mec="#2F2F2F", mew=0.6,
            zorder=5)
    o = nd.loc["O01"]
    ox, oy = to_xy(o.lon, o.lat)
    ax.plot([ox], [oy], [o.elev_m / 1000], ls="", marker="*", ms=10, mfc=geo.HUB_DARK, mec="white", mew=0.6, zorder=6)
    ax.text(ox + 0.35, oy - 0.2, o.elev_m / 1000, "O01 / G01", fontsize=7.5, ha="left", va="top", zorder=7,
            path_effects=geo.HALO)
    xr, yr = float(X.max()), float(Y.max())
    zr = (float(z.max()) / 1000 + 0.15)
    ax.set_xlim(0, xr)
    ax.set_ylim(0, yr)
    ax.set_zlim(0, zr)
    ax.set_box_aspect((xr, yr, zr * VE_3D), zoom=1.28)
    ax.view_init(elev=34, azim=-68)
    ax.set_axis_off()
    hs = [Line2D([], [], color=pal.line["direct"], lw=0.8, label="直连")]
    hs += [Line2D([], [], color=pal.fill[s_], lw=1.8, label=D.MODE_CN[s_]) for s_ in STATION_ORDER]
    hs += [Line2D([], [], ls="", marker="v", ms=6, mfc="#8C867C", mec="#5E574E", mew=0.8, label="中继悬停点"),
           Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec="#2F2F2F", mew=0.6, label="服务区"),
           Line2D([], [], ls="", marker="*", ms=8, mfc=geo.HUB_DARK, mec="white", mew=0.6, label="O01 / G01")]
    fig.legend(hs, [h_.get_label() for h_ in hs], loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=7,
               fontsize=7.5, columnspacing=1.0, handlelength=1.4, frameon=False)
    fig.text(0.985, 0.03, f"竖向夸张 {VE_3D:g} 倍", ha="right", va="bottom", fontsize=7, color=MUTED)
    stats = {"vertical_exaggeration": VE_3D, "extent_km": [round(xr, 2), round(yr, 2)],
             "dem_step_px": k, "grid": [ny, nx], "elev_range_m": [round(float(z.min()), 1), round(float(z.max()), 1)],
             "view": {"elev": 34, "azim": -68}}
    P.save(fig, "q3", "Q3-24_三维轨迹与地形", stats=stats, tight=False)


def io_dem_px() -> float:
    """DEM 像元大小（度）。"""
    from common import io
    return float(io.scenario().dem.px)


def io_px_m() -> tuple[float, float]:
    """DEM 像元的东西、南北向边长（m）。"""
    import math

    from common import io
    dem = io.scenario().dem
    lat0 = dem.y0 - dem.z.shape[0] * dem.px / 2
    return dem.px * 111320 * math.cos(math.radians(lat0)), dem.px * 110574


FIGS = [("Q3-17", q3_17), ("Q3-18", q3_18), ("Q3-19", q3_19), ("Q3-20", q3_20), ("Q3-21", q3_21),
        ("Q3-22", q3_22), ("Q3-23", q3_23),
        ("Q3-24", q3_24)]
