"""问题二 B 组：调度时序与资源占用（Q2-06 ~ Q2-12）。"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import plot as P
from q2 import calc_a as CA
from q2 import data as D
from q2 import draw_a as DA
from style.palettes import smooth_seq

HATCH_C = "#867E6F"                         # 斜线纹理色（与 rc hatch.color 一致）


def _makespan() -> float:
    return float(D.sorties().return_s.max())


def _tmax() -> float:
    return 1000 * np.ceil(_makespan() / 1000)


def _makespan_line(ax, pal, y0, y1, label: bool = True, y_text=None, **kw):
    mk = _makespan()
    ax.plot([mk, mk], [y0, y1], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1.5, label="_legend_ref")
    if label:
        ax.text(mk - 40, y1 if y_text is None else y_text, f"全部完成 {mk:.1f} s", ha="right", va="bottom",
                fontsize=7, color="#555555", **kw)


# ---------------------------------------------------------------------------
# Q2-06 无人机泳道甘特图（与 Q2-07 同宽、同左右边距、同横轴，可上下拼接）
# ---------------------------------------------------------------------------
def _drone_rows():
    """行位置（上 → 下）：U01–U04（A）、U05–U06（B）、U07–U08（C），机型之间空半行。"""
    s = D.sorties()
    drones = s.groupby("drone_id").type_id.first().sort_index()
    y, cur, prev = {}, 0.0, None
    for d, t in drones.items():
        if prev is not None and t != prev:
            cur += 0.55
        y[d] = cur
        cur += 1.0
        prev = t
    top = max(y.values())
    return {d: top - v for d, v in y.items()}, drones


def q2_06():
    """每架无人机一行（按机型分块）：色块为作业阶段（色相 = 机型，明度 = 阶段：准备最深 → 飞行最浅），
    准备块内的数字为架次编号，▼ 为各站交付时刻（交接结束），虚线为全部任务完成时刻。"""
    fig, ax, pal = P.fixed_figure("q2", 64, bottom_mm=10, **DA.TL_67)
    rows, drones = _drone_rows()
    sh = pal.extra["phase_shades"]
    sol = D.solution()
    h = P.GANTT_H
    for s in sol.sorties:
        y = rows[s.drone_id]
        for g, a0, a1 in CA.merged_phases(s):
            P.gantt_bar(ax, y, a0, a1, sh[s.type_id][g], ec="white", lw=0.45)
        prep = CA.merged_phases(s)[0]
        ax.text((prep[1] + prep[2]) / 2, y, str(int(CA.sortie_short(s.sortie_id)[1:])), ha="center", va="center",
                fontsize=6.5, color="white", zorder=4, gid="inside")
        for st in s.stops:
            ax.plot(st.done_s, y + h / 2 + 0.13, ls="", marker="v", ms=3.4, mfc=DA.INK, mec="none", zorder=5)
    ytop = max(rows.values()) + 0.62
    _makespan_line(ax, pal, min(rows.values()) - 0.45, ytop, label=False)
    DA.time_axis(ax, _tmax())
    ax.set_ylim(min(rows.values()) - 0.55, ytop + 0.32)
    ax.set_yticks(list(rows.values()), list(rows.keys()))
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    P.light_grid(ax, axis="x")
    # 右侧边距内的图例：机型 × 阶段矩阵 + 符号
    DA.matrix_legend(ax, D.TYPES, D.PHASE_ORDER, lambda t, g: sh[t][g], bbox=(1.035, 0.50, 0.27, 0.50),
                     col_labels=DA.PHASE_CN, fontsize=7)
    handles = [Line2D([], [], ls="", marker="v", ms=3.6, mfc=DA.INK, mec="none", label="交付时刻"),
               Line2D([], [], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), label=f"全部完成 {_makespan():.1f} s")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.045, 0.44), fontsize=7, borderaxespad=0,
              handlelength=1.6, labelspacing=0.6)
    s = D.sorties()
    du = CA.drone_breakdown()
    stats = {"rows": {d: int(n) for d, n in s.groupby("drone_id").size().items()},
             "first_wave": int((s.start_s < 1e-6).sum()),
             "last_return_by_type_s": s.groupby("type_id").return_s.max().round(1).to_dict(),
             "utilization_pct": (100 * du.utilization).round(1).to_dict(),
             "deliveries": int(sum(len(x.stops) for x in sol.sorties)), "makespan_s": round(_makespan(), 1),
             "back_to_back_turnarounds": int(sum(
                 (abs(b.start_s - a.return_s) < 1e-6) for _, g in s.sort_values("start_s").groupby("drone_id")
                 for a, b in zip(g.iloc[:-1].itertuples(), g.iloc[1:].itertuples(), strict=True)))}
    P.save(fig, "q2", "Q2-06_无人机泳道甘特图", stats=stats, tight=False)


# ---------------------------------------------------------------------------
# Q2-07 资源占用剖面（与 Q2-06 同宽、同边距、同横轴）
# ---------------------------------------------------------------------------
def _touch_spans(t, n, cap, t_end):
    """阶梯剖面 (t, n) 中 n == cap 的时段 [(a, b), ...]。"""
    out = []
    for i in range(len(t)):
        if n[i] == cap:
            b = t[i + 1] if i + 1 < len(t) else t_end
            if out and abs(out[-1][1] - t[i]) < 1e-9:
                out[-1] = (out[-1][0], b)
            else:
                out.append((t[i], b))
    return out


def q2_07():
    """三型各一条带：实心阶梯 = 正在执行架次的无人机数（每架带一块电池），斜线阶梯 = 其余在充电的电池数，
    二者之和即在用电池数；虚线为无人机库存，点线为电池库存，库存线上的加粗段为触顶时段。"""
    fig, ax, pal = P.fixed_figure("q2", 64, bottom_mm=10, **DA.TL_67)
    ty = D.types()
    occ_d, occ_b = D.occupancy("drone"), D.occupancy("battery")
    tmax = _tmax()
    gap = 1.25
    base, cur = {}, 0.0
    for t in D.TYPES[::-1]:                                   # C 在下，A 在上（与 Q2-06 行序一致）
        base[t] = cur
        cur += float(ty.loc[t, "n_batteries"]) + gap
    touch, peak = {}, {}
    yt, ylab = [], []
    for t in D.TYPES:
        b0 = base[t]
        nd, nb = int(ty.loc[t, "n_drones"]), int(ty.loc[t, "n_batteries"])
        tb, vb = occ_b[t]
        td, vd = occ_d[t]
        tb_, vb_ = np.r_[tb, tmax], np.r_[vb, vb[-1]]
        td_, vd_ = np.r_[td, tmax], np.r_[vd, vd[-1]]
        ax.fill_between(tb_, b0, b0 + vb_, step="post", fc=pal.fill[t], alpha=0.30, ec=HATCH_C, lw=0,
                        hatch=pal.extra["hatches"]["charge"], zorder=1.0)
        ax.fill_between(td_, b0, b0 + vd_, step="post", color=pal.fill[t], lw=0, zorder=1.2)
        ax.step(tb_, b0 + vb_, where="post", color=pal.line[t], lw=0.7, zorder=2)
        ax.step(td_, b0 + vd_, where="post", color=pal.line[t], lw=0.9, zorder=2.1)
        for cap, series, ls in ((nd, (td, vd), (0, (4, 2.2))), (nb, (tb, vb), (0, (1, 1.6)))):
            ax.plot([0, tmax], [b0 + cap, b0 + cap], color="#6B6B6B", lw=0.7, ls=ls, zorder=2.5, label="_legend_cap")
            spans = _touch_spans(series[0], series[1], cap, tmax)
            for a, b in spans:
                ax.plot([a, min(b, tmax)], [b0 + cap, b0 + cap], color=pal.line[t], lw=2.4, solid_capstyle="butt",
                        zorder=3, label="_legend_touch")
            touch[f"{t}_{'drone' if cap == nd else 'battery'}"] = [[round(a, 1), round(b, 1)] for a, b in spans]
        peak[t] = {"drones": int(vd.max()), "drone_stock": nd, "batteries": int(vb.max()), "battery_stock": nb}
        yt += [b0, b0 + nd, b0 + nb]
        ylab += ["0", str(nd), str(nb)]
    top = max(base[t] + ty.loc[t, "n_batteries"] for t in D.TYPES)
    _makespan_line(ax, pal, -0.3, top + 0.45, label=False)
    DA.time_axis(ax, tmax)
    ax.set_ylim(-0.45, top + 0.55)
    ax.set_yticks(yt, ylab)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=2)
    ax.set_ylabel("同时在用数量")
    DA.matrix_legend(ax, D.TYPES, ["run", "chg"],
                     lambda t, c: pal.fill[t] if c == "run" else _alpha_mix(pal.fill[t], 0.30),
                     bbox=(1.035, 0.50, 0.21, 0.50), col_labels={"run": "执行", "chg": "充电"}, fontsize=7,
                     hatch=lambda t, c: None if c == "run" else pal.extra["hatches"]["charge"])
    handles = [Line2D([], [], color="#6B6B6B", lw=0.7, ls=(0, (4, 2.2)), label="无人机库存"),
               Line2D([], [], color="#6B6B6B", lw=0.7, ls=(0, (1, 1.6)), label="电池库存"),
               tuple(Line2D([], [], color=pal.line[t], lw=2.4) for t in D.TYPES),
               Line2D([], [], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)))]
    ax.legend(handles=handles, labels=["无人机库存", "电池库存", "触顶时段", f"全部完成 {_makespan():.1f} s"],
              loc="upper left",
              bbox_to_anchor=(1.045, 0.44), fontsize=7, borderaxespad=0, handlelength=2.2, labelspacing=0.6,
              handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)})
    s = D.sorties()
    ratio = {t: round(float(((g.ready_s - g.start_s) / (g.return_s - g.start_s)).mean()), 2)   # 逐架次比值的平均
             for t, g in s.groupby("type_id")}
    ratio_sum = {t: round(float((g.ready_s - g.start_s).sum() / (g.return_s - g.start_s).sum()), 3)
                 for t, g in s.groupby("type_id")}
    stats = {"peak": peak, "touch_spans_s": touch,
             "touch_total_s": {k: round(sum(b - a for a, b in v), 1) for k, v in touch.items()},
             "battery_to_drone_occupancy_ratio": ratio, "occupancy_ratio_of_sums": ratio_sum,
             "makespan_s": round(_makespan(), 1),
             "last_ready_s": round(float(s.ready_s.max()), 1)}
    P.save(fig, "q2", "Q2-07_资源占用剖面", stats=stats, tight=False)


def _alpha_mix(c, a):
    """颜色 c 以不透明度 a 叠在白底上的效果色。"""
    from matplotlib.colors import to_hex, to_rgb
    r = np.array(to_rgb(c))
    return to_hex(a * r + (1 - a))


# ---------------------------------------------------------------------------
# Q2-08 电池状态条带
# ---------------------------------------------------------------------------
def _soc_cmaps(pal):
    """各机型的 SOC 色图：满电最浅 → 电量越低越深（同一机型色相，CIELAB 平滑插值）。"""
    return {t: LinearSegmentedColormap.from_list(f"soc_{t}", smooth_seq(pal.fill[t], L_light=90, L_dark=42,
                                                                       chroma={"A": 40, "B": 46, "C": 56}[t]))
            for t in D.TYPES}


def _battery_rows():
    u = CA.battery_uses()
    bats = u.groupby("battery_id").type_id.first().sort_index()
    y, cur, prev = {}, 0.0, None
    for b, t in bats.items():
        if prev is not None and t != prev:
            cur += 0.6
        y[b] = cur
        cur += 1.0
        prev = t
    top = max(y.values())
    return {b: top - v for b, v in y.items()}, bats


def q2_08():
    """14 块电池一行一块：执行架次时按 SOC 由浅到深渐变（满电最浅），充电段为浅色斜线，满电闲置留白。"""
    fig, ax, pal = P.figure("q2", (160, 84))
    rows, bats = _battery_rows()
    cm = _soc_cmaps(pal)
    sol = {x.sortie_id: x for x in D.solution().sorties}
    h = P.GANTT_H
    u = CA.battery_uses()
    t_end = 500 * np.ceil(u.ready_s.max() / 500)
    for r in u.itertuples():
        y = rows[r.battery_id]
        ft, fs = CA.flight_soc(sol[r.sortie_id])
        tt = np.linspace(r.start_s, r.return_s, 400)
        soc = np.interp(tt, ft, fs)
        rgba = cm[r.type_id](np.clip((1 - soc) / 0.8, 0, 1))
        ax.imshow(rgba[None, :, :], extent=(r.start_s, r.return_s, y - h / 2, y + h / 2), aspect="auto",
                  interpolation="bilinear", zorder=2)
        ax.add_patch(Rectangle((r.start_s, y - h / 2), r.return_s - r.start_s, h, fc="none", ec="white", lw=0.5,
                               zorder=2.1))
        ax.add_patch(Rectangle((r.return_s, y - h / 2), r.ready_s - r.return_s, h, fc=_alpha_mix(pal.fill[r.type_id], 0.28),
                               ec="white", lw=0.5, hatch=pal.extra["hatches"]["charge"], zorder=2))
    for y in rows.values():
        ax.plot([0, t_end], [y, y], color="#EDEAE6", lw=0.5, zorder=0.5, label="_legend_row")
    _makespan_line(ax, pal, min(rows.values()) - 0.5, max(rows.values()) + 0.5, label=False)
    ax.set_aspect("auto")
    DA.time_axis(ax, t_end)
    ax.set_xticks(np.arange(0, t_end + 1, 1000))
    ax.set_ylim(min(rows.values()) - 0.6, max(rows.values()) + 0.6)
    ax.set_yticks(list(rows.values()), list(rows.keys()))
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    # 图例：三条 SOC 渐变（机型色相，刻度与轴名在上方）+ 充电斜线 + 满电闲置
    lg = ax.inset_axes([0.045, 1.04, 0.26, 0.17])
    lg.set_xlim(0, 1)
    lg.set_ylim(-0.5, 2.5)
    for i, t in enumerate(D.TYPES):
        g = np.linspace(0, 1, 256)
        lg.imshow(cm[t](g)[None, :, :], extent=(0, 1, 2 - i - 0.36, 2 - i + 0.36), aspect="auto")
        lg.text(-0.03, 2 - i, f"{t} 型", ha="right", va="center", fontsize=7)
    lg.xaxis.set_ticks_position("top")
    lg.xaxis.set_label_position("top")
    lg.set_xticks([0, 0.5, 1.0], ["100", "60", "20"])
    lg.tick_params(axis="x", length=2, labelsize=7, pad=1.2)
    lg.set_yticks([])
    for sp in lg.spines.values():
        sp.set_visible(False)
    lg.set_xlabel("执行架次时的 SOC / %", fontsize=7, labelpad=1.5)
    handles = [Rectangle((0, 0), 1, 1, fc=_alpha_mix(pal.fill["B"], 0.28), ec=HATCH_C, lw=0.4,
                         hatch=pal.extra["hatches"]["charge"], label="充电"),
               Rectangle((0, 0), 1, 1, fc="white", ec="#CFC9C0", lw=0.6, label="满电闲置"),
               Line2D([], [], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), label=f"全部完成 {_makespan():.1f} s")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.04), ncol=3, fontsize=7.5,
              borderaxespad=0, handlelength=1.6, columnspacing=1.2)
    bu = D.table("q2_battery_usage.csv").set_index("battery_id")
    idle = {}
    for b, g in u.groupby("battery_id"):
        gaps = g.idle_before_s.dropna()
        idle[b] = [round(float(x), 1) for x in gaps]
    stats = {"uses": bu.uses.to_dict(), "uses_by_type": bu.groupby("type_id").uses.sum().to_dict(),
             "single_use": bu[bu.uses == 1].index.tolist(), "idle_between_uses_s": idle,
             "min_soc_end_pct": (100 * bu.min_soc_end).round(1).to_dict(),
             "last_ready_s": round(float(u.ready_s.max()), 1),
             "charge_s_range": [round(float(u.charge_s.min()), 1), round(float(u.charge_s.max()), 1)]}
    P.save(fig, "q2", "Q2-08_电池状态条带", stats=stats)


# ---------------------------------------------------------------------------
# Q2-09 放电深度地平线图（Q2-08 的紧凑版）
# ---------------------------------------------------------------------------
BANDS = 3
BAND_W = 0.30                              # 每层 30 个百分点


def _band_shades(pal):
    from style.palettes import kind_shades
    ch = {"A": 40, "B": 46, "C": 56}
    return {t: kind_shades(pal.fill[t], Ls=(84.0, 68.0, 52.0), chroma=ch[t]) for t in D.TYPES}


def q2_09():
    """地平线图：每块电池一条窄带，画放电深度 1 − SOC（满电闲置 = 空白）。放电深度按 30 个百分点分三层折叠，
    层越高颜色越深（色相 = 机型）；充电时按两阶段模型回升。"""
    fig, ax, pal = P.figure("q2", (160, 70))
    rows, bats = _battery_rows()
    sh = _band_shades(pal)
    u = CA.battery_uses()
    t_end = 500 * np.ceil(u.ready_s.max() / 500)
    t = np.arange(0, t_end + 1e-9, 2.0)
    hh = 0.86
    peak = {}
    for b, y in rows.items():
        dod = 1 - CA.soc_series(b, t)
        peak[b] = round(float(dod.max()) * 100, 1)
        base = y - hh / 2
        for k in range(BANDS):
            v = np.clip((dod - k * BAND_W) / BAND_W, 0, 1) * hh
            if v.max() <= 0:
                continue
            ax.fill_between(t, base, base + v, color=sh[bats[b]][k], lw=0, zorder=2 + k)
        ax.plot([0, t_end], [base, base], color="#E3DFD9", lw=0.5, zorder=1, label="_legend_base")
    _makespan_line(ax, pal, min(rows.values()) - 0.5, max(rows.values()) + 0.5, label=False)
    DA.time_axis(ax, t_end)
    ax.set_xticks(np.arange(0, t_end + 1, 1000))
    ax.set_ylim(min(rows.values()) - 0.55, max(rows.values()) + 0.55)
    ax.set_yticks(list(rows.values()), list(rows.keys()))
    ax.tick_params(axis="y", length=0, labelsize=7)
    ax.spines["left"].set_visible(False)
    DA.matrix_legend(ax, D.TYPES, list(range(BANDS)), lambda tt, k: sh[tt][k], bbox=(0.03, 1.03, 0.34, 0.27),
                     col_labels={k: f"{int(100 * k * BAND_W)}–{int(100 * (k + 1) * BAND_W)}%" for k in range(BANDS)},
                     fontsize=7, corner="放电深度")
    handles = [Line2D([], [], color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), label=f"全部完成 {_makespan():.1f} s")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.03), fontsize=7.5, borderaxespad=0,
              handlelength=1.6)
    stats = {"peak_dod_pct": peak, "bands_pct": [int(100 * k * BAND_W) for k in range(BANDS + 1)],
             "max_dod_pct": max(peak.values())}
    P.save(fig, "q2", "Q2-09_放电深度地平线图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-10 充电时长—放电深度
# ---------------------------------------------------------------------------
def q2_10():
    """两阶段充电模型：放电深度 x = 1 − SOC_end（%）与充满时间的关系（x ≤ 10% 为第二阶段，过原点；x > 10% 为仿射，
    外推到 x = 0 的截距为 T_full × 5/18），三型各一条；点为 25 个架次的实际放电深度与充电时间。"""
    from uavr.physics.charging import charge_time_s
    fig, ax, pal = P.figure("q2", (107, 76))
    ty = D.types()
    s = D.sorties()
    x = np.linspace(0, 0.8, 321)
    rho = float(ty.return_soc_min.iloc[0])
    icpt = {}
    for t in D.TYPES:
        tf = float(ty.loc[t, "t_full_s"])
        y = np.array([charge_time_s(1 - v, tf) for v in x])
        ax.plot(100 * x, y, color=pal.line[t], lw=1.2, zorder=2)
        # 仿射段外推到放电深度 0：截距 = T_full × (0.35 − 0.65 × 0.1 / 0.9)
        b = tf * (0.35 - 0.65 * 0.1 / 0.9)
        icpt[t] = b
        ax.plot([0, 10], [b, charge_time_s(0.9, tf)], color=pal.line[t], lw=0.8, ls=(0, (2.5, 1.8)), zorder=1.8)
        ax.plot(0, b, ls="", marker="o", ms=3.0, mfc="white", mec=pal.line[t], mew=0.8, zorder=3, clip_on=False)
        g = s[s.type_id == t]
        ax.plot(100 * (1 - g.soc_end), g.charge_s, ls="", marker=pal.extra["markers"][t], ms=4.6, mfc=pal.fill[t],
                mec=pal.line[t], mew=0.8, zorder=4)
    ax.axvline(100 * (1 - rho), color=pal.ref, lw=0.8, ls=(0, (4, 2.5)), zorder=1)
    ax.text(100 * (1 - rho) - 1.2, 3080, f"放电深度上限 {100 * (1 - rho):.0f}%", ha="right", va="top", fontsize=7,
            color="#555555")
    ax.set_xlim(0, 84)
    ax.set_ylim(0, 3200)
    ax.set_xticks(np.arange(0, 81, 10))
    ax.spines["bottom"].set_bounds(0, 80)
    ax.set_yticks(np.arange(0, 3001, 500))
    ax.spines["left"].set_bounds(0, 3000)
    ax.set_xlabel("放电深度 1 − SOC / %")
    ax.set_ylabel("充满所需时间 / s")
    P.light_grid(ax, axis="y")
    handles = [Line2D([], [], color=pal.line[t], lw=1.2, marker=pal.extra["markers"][t], ms=4.6, mfc=pal.fill[t],
                      mec=pal.line[t], mew=0.8,
                      label=f"{t} 型：满充 {ty.loc[t, 't_full_s']:.0f} s，截距 {icpt[t]:.0f} s") for t in D.TYPES]
    handles += [Line2D([], [], color="#6B6B6B", lw=0.8, ls=(0, (2.5, 1.8)), marker="o", ms=3, mfc="white",
                       mec="#6B6B6B", label="仿射段外推到放电深度 0")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=7.5, handlelength=2.2,
              labelspacing=0.45, borderaxespad=0.2)
    ratio = {t: round(float(((g.ready_s - g.start_s) / (g.return_s - g.start_s)).mean()), 2)   # 逐架次比值的平均
             for t, g in s.groupby("type_id")}
    ratio_sum = {t: round(float((g.ready_s - g.start_s).sum() / (g.return_s - g.start_s).sum()), 3)
                 for t, g in s.groupby("type_id")}
    share = {t: round(float((icpt[t] / g.charge_s).mean()) * 100, 1) for t, g in s.groupby("type_id")}
    stats = {"intercept_s": {t: round(v, 1) for t, v in icpt.items()},
             "t_full_s": ty.t_full_s.to_dict(),
             "dod_range_pct": {t: [round(100 * (1 - g.soc_end.max()), 1), round(100 * (1 - g.soc_end.min()), 1)]
                               for t, g in s.groupby("type_id")},
             "charge_s_range": {t: [round(float(g.charge_s.min()), 1), round(float(g.charge_s.max()), 1)]
                                for t, g in s.groupby("type_id")},
             "battery_to_drone_occupancy_ratio": ratio, "occupancy_ratio_of_sums": ratio_sum,
             "intercept_share_of_charge_pct": share,
             "slope_s_per_pct": {t: round(float(ty.loc[t, "t_full_s"]) * 0.65 / 0.9 / 100, 2) for t in D.TYPES}}
    P.save(fig, "q2", "Q2-10_充电时长放电深度图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-11 关键链甘特图
# ---------------------------------------------------------------------------
def q2_11():
    """每个架次一行（按无人机分组、组内按开始时刻）：关键链上的架次用机型色，其余淡化为暖灰；
    细线为总浮动时间（该架次最多可推迟多久而不延长完成时间）；箭头为关键链上的紧前约束。"""
    nodes, edges = CA.precedence()
    s = D.sorties().set_index("sortie_id")
    order = s.sort_values(["drone_id", "start_s"]).index.tolist()
    y, cur, prev = {}, 0.0, None
    for sid in order:
        d = s.loc[sid, "drone_id"]
        if prev is not None and d != prev:
            cur += 0.45
        y[sid] = cur
        cur += 1.0
        prev = d
    top = max(y.values())
    y = {k: top - v for k, v in y.items()}
    fig, ax, pal = P.figure("q2", (160, 116))
    h = 0.62
    crit = set(nodes.index[nodes.critical])
    grey_f, grey_e = "#E7E3DD", "#C9C2B8"
    for sid in order:
        r = s.loc[sid]
        yy = y[sid]
        c = sid in crit
        ax.add_patch(Rectangle((r.start_s, yy - h / 2), r.return_s - r.start_s, h,
                               fc=pal.fill[r.type_id] if c else grey_f, ec=pal.line[r.type_id] if c else grey_e,
                               lw=0.8 if c else 0.5, zorder=3))
        tf = float(nodes.loc[sid, "TF"])
        if tf > 1.0:
            ax.plot([r.return_s, r.return_s + tf], [yy, yy], color="#9A9186", lw=0.8, zorder=2.5)
            ax.plot([r.return_s + tf] * 2, [yy - 0.2, yy + 0.2], color="#9A9186", lw=0.8, zorder=2.5)
    # 关键链：紧约束（前驱放行时刻 = 后继开始时刻）画成竖直箭头；电池"充满后再用"段画成斜线条
    ce = edges[edges.critical]
    for e in ce.itertuples():
        a, b = s.loc[e.pred], s.loc[e.succ]
        if e.kind == "battery":
            ax.add_patch(Rectangle((a.return_s, y[e.pred] - h / 2), a.ready_s - a.return_s, h,
                                   fc=_alpha_mix(pal.fill[a.type_id], 0.30), ec=pal.line[a.type_id], lw=0.6,
                                   hatch=pal.extra["hatches"]["charge"], zorder=3))
            ax.text(a.ready_s - 70, y[e.pred] + h / 2 + 0.07, f"{e.res} 充电 {a.ready_s - a.return_s:.0f} s",
                    ha="right", va="bottom", fontsize=7, color=pal.line[a.type_id])
        x0 = float(e.release_s)
        up = y[e.succ] > y[e.pred]
        y0 = y[e.pred] + (h / 2 if up else -h / 2)
        y1 = y[e.succ] + (-h / 2 if up else h / 2)
        ax.annotate("", xy=(x0, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=DA.INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=7),
                    zorder=5)
    # 关键链上"无人机已返回、但该型没有满电电池"的等待
    waits = []
    for e in edges[(edges.kind == "drone") & (edges.gap_s > 1.0)].itertuples():
        if e.succ in crit:
            a, b = s.loc[e.pred], s.loc[e.succ]
            yy = y[e.succ]
            ax.plot([a.return_s, b.start_s], [yy, yy], color=pal.line[b.type_id], lw=1.1, ls=(0, (1, 1.3)), zorder=3)
            ax.text(a.return_s - 30, yy, f"等电池 {b.start_s - a.return_s:.0f} s", ha="right", va="center",
                    fontsize=7, color=pal.line[b.type_id])
            waits.append({"drone": e.res, "pred": e.pred, "succ": e.succ, "wait_s": round(b.start_s - a.return_s, 1)})
    mk = _makespan()
    _makespan_line(ax, pal, min(y.values()) - 0.6, max(y.values()) + 0.7, y_text=max(y.values()) + 0.72)
    DA.time_axis(ax, _tmax())
    ax.set_ylim(min(y.values()) - 0.7, max(y.values()) + 1.3)
    ax.set_yticks([y[k] for k in order], [CA.sortie_short(k) for k in order])
    ax.tick_params(axis="y", length=0, labelsize=7)
    ax.spines["left"].set_visible(False)
    P.light_grid(ax, axis="x")
    for d, g in s.loc[order].groupby("drone_id"):
        ys = [y[k] for k in g.index]
        ax.text(-0.085, np.mean(ys), d, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5,
                color=pal.line[g.type_id.iloc[0]], clip_on=False)
        if len(ys) > 1:
            ax.plot([-0.072, -0.072], [min(ys) - 0.3, max(ys) + 0.3], transform=ax.get_yaxis_transform(),
                    color="#BDB6AC", lw=0.6, clip_on=False, label="_legend_brace")
    t_crit = [k for k in order if k in crit]
    tc = s.loc[t_crit].type_id.iloc[0] if t_crit else "A"
    handles = [Rectangle((0, 0), 1, 1, fc=pal.fill[tc], ec=pal.line[tc], lw=0.8, label="关键链架次"),
               Rectangle((0, 0), 1, 1, fc=grey_f, ec=grey_e, lw=0.5, label="其余架次"),
               Rectangle((0, 0), 1, 1, fc=_alpha_mix(pal.fill[tc], 0.30), ec=pal.line[tc], lw=0.6,
                         hatch=pal.extra["hatches"]["charge"], label="电池充满前不可再用"),
               Line2D([], [], color="#9A9186", lw=0.8, marker="|", ms=5, markevery=[1], label="总浮动时间"),
               Line2D([], [], color=DA.INK, lw=0.9, marker=">", ms=3.5, markevery=[1], label="关键链衔接"),
               Line2D([], [], color=pal.line[tc], lw=1.0, ls=(0, (1, 1.3)), label="等电池")]
    for hd in handles[3:5]:
        hd.set_xdata([0, 1])
        hd.set_ydata([0, 0])
    P.legend_fig(fig, handles, ncol=3, fontsize=7.5, handlelength=1.8, columnspacing=1.6)
    near = nodes[(nodes.TF > 1e-3) & (nodes.TF < 60)].TF.round(1).to_dict()
    stats = {"critical_chain": sorted(t_crit, key=lambda k: float(nodes.loc[k, "ES"])), "critical_edges": [f"{e.pred}→{e.succ}（{e.kind}）" for e in ce.itertuples()],
             "chain_parts_s": {k: round(float(s.loc[k, "duration_s"]), 1) for k in t_crit},
             "battery_charge_on_chain_s": {e.res: round(float(s.loc[e.pred, "charge_s"]), 1)
                                           for e in ce.itertuples() if e.kind == "battery"},
             "waits_on_chain": waits, "makespan_s": round(mk, 1),
             "float_s": nodes.TF.round(1).to_dict(), "near_critical_lt60s": near,
             "left_shifted": bool((nodes.shift_s.abs() < 1e-6).all()),
             "tight_edges": int(edges.tight.sum()), "edges": int(len(edges))}
    P.save(fig, "q2", "Q2-11_关键链甘特图", stats=stats)


# ---------------------------------------------------------------------------
# Q2-12 机时分解条
# ---------------------------------------------------------------------------
def q2_12():
    """每架无人机一条横条（按利用率排序），把 [0, 完成时间] 分解为准备、装载、交接、飞行（色相 = 机型、明度 = 阶段）
    以及等电池（斜线）与空闲（留白）；右侧数字为利用率。"""
    du = CA.drone_breakdown().sort_values("utilization", ascending=True)
    mk = float(du.makespan_s.iloc[0])
    fig, ax, pal = P.figure("q2", (160, 66))
    sh = pal.extra["phase_shades"]
    yy = np.arange(len(du), dtype=float)
    h = P.GANTT_H
    for yi, (_, r) in zip(yy, du.iterrows(), strict=True):
        left = 0.0
        for g in D.PHASE_ORDER:
            w = 100 * r[g] / mk
            ax.barh(yi, w, h, left=left, color=sh[r.type_id][g], ec="white", lw=0.5, zorder=3)
            left += w
        w = 100 * r.wait / mk
        if w > 0:
            ax.barh(yi, w, h, left=left, color=_alpha_mix(pal.fill[r.type_id], 0.28), ec=HATCH_C, lw=0,
                    hatch=pal.extra["hatches"]["charge"], zorder=3)
            left += w
        w = 100 * r.idle / mk
        if w > 0:
            ax.barh(yi, w, h, left=left, color="white", ec="#CFC9C0", lw=0.6, zorder=3)
        ax.text(101.5, yi, f"{100 * r.utilization:.1f}%", ha="left", va="center", fontsize=7.5,
                color=pal.line[r.type_id])
    ax.set_yticks(yy, du.index)
    ax.tick_params(axis="y", length=0, labelsize=7.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 110)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xlabel("占全部完成时间的比例 / %")
    ax.set_ylim(-0.6, len(du) - 0.4)
    P.light_grid(ax, axis="x")
    DA.matrix_legend(ax, D.TYPES, D.PHASE_ORDER, lambda t, g: sh[t][g], bbox=(0.0, 1.03, 0.38, 0.30),
                     col_labels=DA.PHASE_CN, fontsize=7)
    handles = [Rectangle((0, 0), 1, 1, fc=_alpha_mix(pal.fill["A"], 0.28), ec=HATCH_C, lw=0.4,
                         hatch=pal.extra["hatches"]["charge"], label="等电池"),
               Rectangle((0, 0), 1, 1, fc="white", ec="#CFC9C0", lw=0.6, label="空闲")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.03), ncol=1, fontsize=7.5,
              borderaxespad=0, handlelength=1.6, labelspacing=0.5)
    stats = {d: {k: round(float(r[k]), 1) for k in D.PHASE_ORDER + ["wait", "idle"]} |
             {"utilization_pct": round(100 * float(r.utilization), 2), "type": r.type_id}
             for d, r in du.iterrows()}
    tot = du[D.PHASE_ORDER + ["wait", "idle"]].sum()
    stats["_total_share_pct"] = (100 * tot / tot.sum()).round(1).to_dict()
    stats["_wait_total_s"] = round(float(du.wait.sum()), 1)
    stats["_util_range_pct"] = [round(100 * float(du.utilization.min()), 1), round(100 * float(du.utilization.max()), 1)]
    P.save(fig, "q2", "Q2-12_机时分解条", stats=stats)


FIGS = [("Q2-06", q2_06), ("Q2-07", q2_07), ("Q2-08", q2_08), ("Q2-09", q2_09), ("Q2-10", q2_10),
        ("Q2-11", q2_11), ("Q2-12", q2_12)]
