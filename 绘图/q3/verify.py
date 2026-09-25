"""问题三 D 组：通信保障的验证（Q3-25 ~ Q3-28）。

链路余量按链路预算模型计算（自由空间损耗，遮挡另加 10 dB；DEM 为含植被的 DSM，视距判定偏保守），不是实测。
校验采样点与独立校验器一一对应（0.5 s 步长，q3/calc_margins.py）。
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import plot as P
from q3 import calc_b as B
from q3 import calc_margins as M
from q3 import data as D
from q3.draw_b import INK, MUTED, NEUTRAL, STATION_ORDER, mix, switch_handle

MODES = ["direct", "W", "E", "N"]


# ---------------------------------------------------------------------------
# Q3-25 链路余量分布（ECDF）
# ---------------------------------------------------------------------------
def _ecdf(v):
    v = np.sort(np.asarray(v, float))
    return np.r_[v[0], v], np.r_[0.0, np.arange(1, len(v) + 1) / len(v)]


def q3_25():
    """70 107 个校验采样点（0.5 s 步长）在实际所用保障方式下的链路余量的经验累积分布：直连取 G01 直连余量，
    中继取接入与回传的较小值；竖虚线为门限 0 dB（左侧浅粉 = 不可用，无采样点落入）；右下为 0–3 dB 的放大。"""
    m = M.margins()
    fig, ax, pal = P.figure("q3", (107, 78))
    col = {k: (pal.line[k] if k == "direct" else pal.fill[k]) for k in MODES}
    lo, hi = -1.5, 40.0
    ax.axvspan(lo, 0, fc=pal.fill["band"], ec="none", alpha=0.8, zorder=0)
    ax.axvline(0, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    stats = {"samples": int(len(m)), "allowed_db": M.allowed_db(), "by_mode": {}}
    curves = {}
    for k in MODES:
        v = m.loc[m.mode_key == k, "m_used_db"].values
        x, y = _ecdf(v)
        curves[k] = (x, y)
        ax.step(np.r_[x, hi + 5], 100 * np.r_[y, 1.0], where="post", color=col[k], lw=1.4, zorder=3,
                label=D.MODE_CN[k])
        stats["by_mode"][k] = {"n": int(len(v)), "min_db": round(float(v.min()), 4),
                               "median_db": round(float(np.median(v)), 2), "max_db": round(float(v.max()), 2),
                               "share_lt1_pct": round(100 * float((v < 1).mean()), 2),
                               "share_lt3_pct": round(100 * float((v < 3).mean()), 2)}
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_xlabel("链路余量 / dB")
    ax.set_ylabel("累计比例 / %")
    P.light_grid(ax, axis="y")
    dmax = stats["by_mode"]["direct"]["max_db"]
    ax.annotate(f"直连最大 {dmax:.1f} dB", (hi, 100 * float(np.interp(hi, *curves["direct"]))), xytext=(-2, 9),
                textcoords="offset points", ha="right", va="bottom", fontsize=7, color=MUTED,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.5, shrinkA=1, shrinkB=1))
    # 放大 0–3 dB
    zx = ax.inset_axes([0.535, 0.075, 0.445, 0.35])
    zx.axvspan(-0.2, 0, fc=pal.fill["band"], ec="none", alpha=0.8, zorder=0)
    zx.axvline(0, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    for k in MODES:
        x, y = curves[k]
        zx.step(np.r_[x, 10], 100 * np.r_[y, 1.0], where="post", color=col[k], lw=1.2, zorder=3)
    zx.set_xlim(-0.2, 3.0)
    zx.set_ylim(0, 35)
    zx.set_xticks([0, 1, 2, 3])
    zx.set_yticks([0, 10, 20, 30])
    zx.tick_params(labelsize=7, length=2, pad=1.5)
    for sp in ("top", "right"):
        zx.spines[sp].set_visible(False)
    zx.set_facecolor("white")
    for k, (xt, yt, ha) in {"E": (0.06, 26, "left"), "N": (-0.05, 4, "right")}.items():
        v = stats["by_mode"][k]["min_db"]
        zx.text(v + xt, yt, f"{v:.2f} dB", fontsize=6.5, color=pal.line[k], ha=ha, va="center")
    hs = [Line2D([], [], color=col[k], lw=1.4, label=D.MODE_CN[k]) for k in MODES]
    hs += [Line2D([], [], color=INK, lw=0.7, ls=(0, (4, 2)), label="门限 0 dB")]
    P.legend_top(ax, ncol=5, handles=hs, labels=[x.get_label() for x in hs], fontsize=7.5, columnspacing=0.9,
                 handlelength=1.3)
    # 余量 < 1 dB 的采样点出现在哪里：直连看离最近一次保障方式切换的时间；W 站看所在阶段与架次
    c = D.comm().sort_values(["sortie_id", "t0_s"])
    sw_t = {}
    for sid, g in c.groupby("sortie_id"):
        g = g.reset_index(drop=True)
        sw_t[sid] = np.array([g.t0_s[i] for i in range(1, len(g)) if g.mode_key[i] != g.mode_key[i - 1]])
    dl = m[(m.mode_key == "direct") & (m.m_used_db < 1)]
    dd = np.array([np.min(np.abs(sw_t[x.sortie_id] - x.t_s)) if len(sw_t.get(x.sortie_id, [])) else np.inf
                   for x in dl.itertuples()])
    wl = m[(m.mode_key == "W") & (m.m_used_db < 1)]
    stats["direct_lt1_within_60s_of_switch_pct"] = round(100 * float((dd <= 60).mean()), 1) if len(dd) else None
    stats["W_lt1_by_kind"] = wl.groupby("kind").size().to_dict()
    stats["W_lt1_by_sortie"] = wl.groupby("sortie_id").size().to_dict()
    stats["W_lt1_handover_margin_db"] = round(float(wl[wl.kind == "handover"].m_used_db.median()), 3) if len(wl) else None
    r = m[m.mode_key.isin(STATION_ORDER)]
    stats["access_min_db"] = round(float(r.m_access_db.min()), 4)
    stats["backhaul_min_db"] = round(float(r.m_backhaul_db.min()), 4)
    stats["violations"] = int((m.m_used_db < 0).sum())
    P.save(fig, "q3", "Q3-25_链路余量分布", stats=stats)


# ---------------------------------------------------------------------------
# Q3-26 两跳可行域散点
# ---------------------------------------------------------------------------
def q3_26():
    """中继保障的 25 719 个校验采样点：横轴 = 接入损耗（运输机↔中继），纵轴 = 回传损耗（中继↔G01），点色 = 站。
    两条虚线为门限 116 / 126 dB，浅粉 = 任一跳超限（不可用）；点划线为两跳余量相等线，线上方回传是瓶颈、下方接入是瓶颈。
    每站悬停点固定，回传损耗为常数，所以同站的点落在一条水平线上；顶部为各站接入损耗的分布；空心圈 = 各站余量最小的采样点。"""
    m = M.margins()
    r = m[m.mode_key.isin(STATION_ORDER)].copy()
    A = M.allowed_db()
    r["loss_bh"] = A["backhaul"] - r.m_backhaul_db
    fig, ax, pal = P.figure("q3", (107, 92))
    x0, x1, y0, y1 = 94.0, 119.0, 111.0, 128.5
    ax.fill_between([A["access"], x1], y0, y1, fc=pal.fill["band"], ec="none", alpha=0.8, zorder=0)
    ax.fill_between([x0, A["access"]], A["backhaul"], y1, fc=pal.fill["band"], ec="none", alpha=0.8, zorder=0)
    ax.axvline(A["access"], color=INK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    ax.axhline(A["backhaul"], color=INK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    d = A["backhaul"] - A["access"]
    ax.plot([x0, x1], [x0 + d, x1 + d], color=MUTED, lw=0.6, ls=(0, (5, 1.5, 1, 1.5)), zorder=1)
    ax.text(A["access"] + 0.35, (y0 + A["backhaul"]) / 2 + 1.5, f"接入门限 {A['access']:.0f} dB", rotation=90,
            ha="left", va="center", fontsize=7, color=INK)
    ax.text(x0 + 0.4, A["backhaul"] + 0.25, f"回传门限 {A['backhaul']:.0f} dB", ha="left", va="bottom", fontsize=7,
            color=INK)
    xe = y0 + 0.6 - d
    ax.text(xe + 0.35, y0 + 0.6, "两跳余量相等", rotation=0, ha="left", va="center", fontsize=7, color=MUTED)
    mins = {}
    for k in STATION_ORDER:
        g = r[r.mode_key == k]
        ax.scatter(g.loss_access_db, g.loss_bh, s=5, c=pal.fill[k], alpha=0.12, lw=0, zorder=3, rasterized=True)
        i = g.m_used_db.idxmin()
        mins[k] = {"access_loss_db": round(float(g.loc[i, "loss_access_db"]), 2),
                   "backhaul_loss_db": round(float(g.loc[i, "loss_bh"]), 3),
                   "margin_db": round(float(g.loc[i, "m_used_db"]), 4),
                   "bottleneck": "access" if g.loc[i, "m_access_db"] <= g.loc[i, "m_backhaul_db"] else "backhaul",
                   "sortie": g.loc[i, "sortie_id"], "t_s": float(g.loc[i, "t_s"])}
        if g.m_used_db.max() - g.m_used_db.min() > 1e-6:          # 余量不是常数时才有"最小点"
            ax.plot(g.loc[i, "loss_access_db"], g.loc[i, "loss_bh"], ls="", marker="o", ms=6.5, mfc="none",
                    mec=pal.line[k], mew=1.0, zorder=5)

    def fmt(v):
        return f"{v:.3f}" if v < 0.01 else f"{v:.2f}"
    for k, (dx, dy, ha, text) in {"W": (-0.35, -0.8, "right", "余量 {} dB"), "N": (-0.4, 0.8, "right", "余量 {} dB"),
                                  "E": (0.0, -0.8, "left", "回传余量 {} dB")}.items():
        v = mins[k]
        x = v["access_loss_db"] if k != "E" else float(r[r.mode_key == "E"].loss_access_db.min())
        ax.text(x + dx, v["backhaul_loss_db"] + dy, text.format(fmt(v["margin_db"])), ha=ha, va="center",
                fontsize=7, color=pal.line[k], zorder=6)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel("接入损耗 / dB")
    ax.set_ylabel("回传损耗 / dB")
    # 顶部边际：各站接入损耗分布
    from matplotlib.ticker import MaxNLocator
    hx = ax.inset_axes([0, 1.03, 1, 0.2])
    bins = np.arange(x0, x1 + 0.25, 0.5)
    for k in STATION_ORDER:
        g = r[r.mode_key == k]
        hx.hist(g.loss_access_db, bins=bins, histtype="stepfilled", fc=mix(pal.fill[k], 0.55), ec=pal.line[k],
                lw=0.6, alpha=0.9, zorder=2 + STATION_ORDER.index(k) * 0.1)
    hx.axvline(A["access"], color=INK, lw=0.7, ls=(0, (4, 2)), zorder=1)
    hx.set_xlim(x0, x1)
    hx.set_xticks([])
    hx.spines["bottom"].set_visible(False)
    hx.set_ylabel("采样点", fontsize=8)
    hx.tick_params(axis="y", labelsize=7)
    hx.yaxis.set_major_locator(MaxNLocator(2, integer=True))
    hs = [Line2D([], [], ls="", marker="o", ms=5, mfc=pal.fill[k], mec="none", label=f"{k} 站") for k in STATION_ORDER]
    hs += [Line2D([], [], ls="", marker="o", ms=6, mfc="none", mec=MUTED, mew=1.0, label="该站余量最小点"),
           Rectangle((0, 0), 1, 1, fc=pal.fill["band"], ec="none", label="超限")]
    hx.legend(hs, [x.get_label() for x in hs], loc="lower left", bbox_to_anchor=(0, 1.05), ncol=5, borderaxespad=0,
              fontsize=7.5, columnspacing=1.0, handlelength=1.0, handletextpad=0.4)
    share_bh = {k: round(100 * float((g.m_backhaul_db < g.m_access_db).mean()), 1) for k, g in r.groupby("mode_key")}
    stats = {"samples": int(len(r)), "allowed_db": A,
             "backhaul_loss_db": r.groupby("mode_key").loss_bh.first().round(3).to_dict(),
             "access_loss_range_db": {k: [round(float(g.loss_access_db.min()), 2), round(float(g.loss_access_db.max()), 2)]
                                      for k, g in r.groupby("mode_key")},
             "backhaul_bottleneck_share_pct": share_bh, "min_point": mins,
             "backhaul_los": r.groupby("mode_key").los_backhaul.first().astype(bool).to_dict(),
             "backhaul_d_km": (r.groupby("mode_key").d_backhaul_m.first() / 1000).round(2).to_dict()}
    P.save(fig, "q3", "Q3-26_两跳可行域散点", stats=stats)


def _intervals(t, ok):
    """布尔序列为真的连续时段 [[t0, t1], ...]（取采样点时刻，保留 1 位小数）。"""
    out, s0 = [], None
    for i, o in enumerate(ok):
        if o and s0 is None:
            s0 = t[i]
        if s0 is not None and (not o or i == len(ok) - 1):
            out.append([round(float(s0), 1), round(float(t[i - 1] if not o else t[i]), 1)])
            s0 = None
    return out


# ---------------------------------------------------------------------------
# Q3-27 单架次余量时间序列（与 Q3-23 同宽同横轴，可上下拼接）
# ---------------------------------------------------------------------------
def q3_27():
    """Q3-T020 四个通信阶段内每 0.5 s 的链路余量：直连（灰）、W 站两跳、N 站两跳（接入与回传取小）；
    线色 = 链路，粗线 = 该时刻实际使用的保障方式，细线 = 该方式能提供的余量；0 dB 为门限，其下浅粉 = 不可用；
    背景浅灰带 = 升降与投送阶段（白底为巡航）；倒三角 = W→N 切换。纵轴 20 dB 以上按比例压缩（轴上折断号处），
    以便同时容下 O01 附近很大的直连余量和门限附近的细节。"""
    from q3.draw_b import PAIR, PAIR_SORTIE, pair_time_axis

    m = B.sortie_margins(PAIR_SORTIE)
    used = M.margins()
    used = used[used.sortie_id == PAIR_SORTIE][["t_s", "mode_key", "m_used_db"]]
    m = m.merge(used, on="t_s", how="left")
    sol = D.solution("main")
    so = next(x for x in sol.sorties if x.sortie_id == PAIR_SORTIE)
    fig, ax, pal = P.fixed_figure("q3", 58, **PAIR)
    dmax = float(m.m_direct_db.max())
    y_brk, ratio = 20.0, 0.16                         # 20 dB 以上压缩为 0.16 倍
    lo, hi = -12.0, 5 * np.ceil((dmax + 2) / 5)

    def fwd(v):
        v = np.asarray(v, float)
        return np.where(v <= y_brk, v, y_brk + (v - y_brk) * ratio)

    def inv(v):
        v = np.asarray(v, float)
        return np.where(v <= y_brk, v, y_brk + (v - y_brk) / ratio)
    ax.set_yscale("function", functions=(fwd, inv))
    shade = {"climb": mix(NEUTRAL["hand"], 0.35), "descent": mix(NEUTRAL["hand"], 0.35),
             "handover": mix(NEUTRAL["load"], 0.35)}
    for ph in so.phases:
        if ph.kind in shade and ph.t1_s > ph.t0_s:
            ax.axvspan(ph.t0_s, ph.t1_s, fc=shade[ph.kind], ec="none", zorder=0)
    ax.axhspan(lo, 0, fc=pal.fill["band"], ec="none", alpha=0.7, zorder=0.2)
    ax.axhline(0, color=INK, lw=0.7, ls=(0, (4, 2)), zorder=2)
    ax.axhline(y_brk, color="#CFCAC2", lw=0.5, ls=(0, (1, 1.5)), zorder=0.3)
    cols = {"direct": pal.line["direct"], "W": pal.fill["W"], "N": pal.fill["N"]}
    series = {"direct": "m_direct_db", "W": "m_W_db", "N": "m_N_db"}
    t = m.t_s.values
    gaps = np.r_[False, np.diff(t) > 0.51]
    for k, colname in series.items():
        y = m[colname].values.astype(float)
        yy = y.copy()
        yy[gaps] = np.nan
        ax.plot(t, yy, color=cols[k], lw=0.7, alpha=0.95, zorder=3)
        yu = np.where(m.mode_key.values == k, y, np.nan)
        yu[gaps] = np.nan
        ax.plot(t, yu, color=cols[k], lw=2.0, zorder=4, solid_capstyle="butt")
    sw = B.switches()
    sw = sw[sw.sortie_id == PAIR_SORTIE]
    for x in sw.itertuples():
        yv = float(np.interp(x.t_s, m.t_s, m.m_N_db))
        ax.plot(x.t_s, yv + 3.0, ls="", marker="v", ms=4.4, mfc=INK, mec="white", mew=0.4, zorder=6)
        wb = m[m.t_s < x.t_s].m_W_db.iloc[-1]
        ax.text(x.t_s + 14, wb, f"{wb:.1f} dB", ha="left", va="center", fontsize=7, color=pal.line["W"], zorder=6)
    ax.set_ylim(lo, hi)
    ax.set_yticks([-10, 0, 10, 20] + list(np.arange(40, hi + 0.1, 20)))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}".replace("-", "−"))
    ax.yaxis.set_minor_locator(__import__("matplotlib.ticker", fromlist=["NullLocator"]).NullLocator())
    fb = float((fwd(y_brk) - fwd(lo)) / (fwd(hi) - fwd(lo)))          # 折断号的位置（坐标区比例）
    kw = dict(transform=ax.transAxes, color=INK, lw=0.6, clip_on=False, zorder=7)
    for dy in (-0.012, 0.012):
        ax.plot([-0.012, 0.012], [fb + dy - 0.012, fb + dy + 0.012], **kw)
    ax.set_ylabel("链路余量 / dB")
    pair_time_axis(ax, so)
    hs = [Line2D([], [], color=cols[k], lw=1.4, label=D.MODE_CN[k]) for k in ("direct", "W", "N")]
    hs += [Line2D([], [], color=INK, lw=2.0, label="粗线：实际使用"), Line2D([], [], color=INK, lw=0.7,
                                                                        label="细线：可提供"),
           Line2D([], [], color=INK, lw=0.7, ls=(0, (4, 2)), label="门限 0 dB"),
           Rectangle((0, 0), 1, 1, fc=pal.fill["band"], ec="none", label="不可用"),
           Rectangle((0, 0), 1, 1, fc=shade["climb"], ec="none", label="升降"),
           Rectangle((0, 0), 1, 1, fc=shade["handover"], ec="none", label="投送"), switch_handle(4.4)]
    ax.legend(handles=hs, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7, handlelength=1.5,
              labelspacing=0.28, borderaxespad=0)
    near = m[(m.t_s > sw.t_s.iloc[0] - 30) & (m.t_s < sw.t_s.iloc[0])] if len(sw) else m.iloc[:0]
    stats = {"sortie": PAIR_SORTIE, "samples": int(len(m)),
             "switch_t_s": [round(v, 2) for v in sw.t_s],
             "W_margin_before_switch_db": round(float(near.m_W_db.iloc[-1]), 2) if len(near) else None,
             "N_margin_at_switch_db": round(float(np.interp(sw.t_s.iloc[0], m.t_s, m.m_N_db)), 2) if len(sw) else None,
             "W_margin_after_switch_db": round(float(m[m.t_s > sw.t_s.iloc[0] + 1].m_W_db.iloc[0]), 2) if len(sw) else None,
             "used_min_db": {k: round(float(g.m_used_db.min()), 2) for k, g in m.groupby("mode_key")},
             "direct_max_db": round(dmax, 2), "ylim_db": [lo, float(hi)], "axis_break_db": y_brk,
             "compress_ratio_above_break": ratio,
             "available_intervals_s": {k: _intervals(m.t_s.values, m[c].values >= 0)
                                       for k, c in (("direct", "m_direct_db"), ("W", "m_W_db"), ("N", "m_N_db"))},
             "N_available_from_s": round(float(m[m.m_N_db >= 0].t_s.min()), 1),
             "W_available_s": round(float((m.m_W_db >= 0).sum() * 0.5), 1),
             "E_max_db": round(float(m.m_E_db.max()), 2)}
    P.save(fig, "q3", "Q3-27_单架次余量时间序列", stats=stats, tight=False)


# ---------------------------------------------------------------------------
# Q3-28 最低可见海拔两种实现的交叉验证
# ---------------------------------------------------------------------------
def _swarm(x_mm, d_mm, limit_mm):
    """一维蜂群排布（毫米坐标）：按 x 排序后逐点放置，与已放点重叠时在纵向交替外移，返回纵向偏移（mm）。"""
    order = np.argsort(x_mm)
    placed, off = [], np.zeros(len(x_mm))
    for i in order:
        cands = [0.0] + [s * k * d_mm * 0.5 for k in range(1, 400) for s in (1, -1)]
        for c in cands:
            if abs(c) > limit_mm:
                continue
            if all((x_mm[i] - px) ** 2 + (c - py) ** 2 >= (0.98 * d_mm) ** 2 for px, py in placed
                   if abs(x_mm[i] - px) < d_mm):
                break
        off[i] = c
        placed.append((x_mm[i], c))
    return off


def q3_28():
    """通信库（方法 A：巡航线 1 m 采样 + 二分细化；竖直段 MVA 闭式解）与暴力采样（方法 B：巡航 0.25 m、竖直 0.05 m 逐点）
    求得的可用区间端点之差：每点一条巡航线（120 条）或一个服务区的竖直段（15 段），横轴 = 端点最大误差（蜂群排布）；
    同行短竖虚线 = 该组暴力采样步长；误差为 0 的线合并为 0 处的一个点并标条数（实心 = 端点恰在线段两端，空心 = 全程无可用区间）。"""
    xc = D.comm_table("xval_cruise.csv")
    xv = D.comm_table("xval_vertical.csv")
    step = {"cruise": 0.25, "vertical": 0.05}
    fig, ax, pal = P.figure("q3", (107, 64))
    rows = [("cruise", xc, f"巡航线 {len(xc)} 条", 1.0), ("vertical", xv, f"竖直段 {len(xv)} 段", 0.0)]
    xlim = (-0.034, 0.3)
    ylim = (-0.55, 1.55)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_yticks([r[3] for r in rows], [r[2] for r in rows])
    fig.canvas.draw()
    bb = ax.get_window_extent()
    px_mm = fig.dpi / 25.4
    wmm, hmm = bb.width / px_mm, bb.height / px_mm
    to_mm = wmm / (xlim[1] - xlim[0])
    row_mm = hmm / (ylim[1] - ylim[0])
    d_mm = 1.5
    ms_pt = d_mm / 25.4 * 72 * 0.92
    stats = {}
    for key, df, _lab, y in rows:
        e = df.max_endpoint_err_m.values.astype(float)
        n_int = (df.n_intervals_lib if "n_intervals_lib" in df else df.n_intervals_closed).values
        nz = e > 0
        off = _swarm((e[nz] - xlim[0]) * to_mm, d_mm, 0.42 * row_mm) / row_mm
        ax.scatter(e[nz], y + off, s=ms_pt ** 2, c=pal.fill["base"], edgecolors=pal.line["base"], lw=0.6, zorder=3)
        z_full = int(((~nz) & (n_int > 0)).sum())
        z_none = int(((~nz) & (n_int == 0)).sum())
        unit = "条" if key == "cruise" else "段"
        for k, (cnt, fc) in enumerate(((z_full, pal.fill["base"]), (z_none, "white"))):
            if cnt == 0:
                continue
            yy = y + (0.14 if k == 0 else -0.14)
            ax.scatter([0.0], [yy], s=ms_pt ** 2, c=fc, edgecolors=pal.line["base"], lw=0.6, zorder=3)
            ax.text(-0.005, yy, f"{cnt} {unit}", ha="right", va="center", fontsize=7, color=INK)
        ax.plot([step[key], step[key]], [y - 0.45, y + 0.45], color=INK, lw=0.8, ls=(0, (3, 1.6)), zorder=2)
        ax.text(step[key] + 0.004, y + 0.38, f"步长 {step[key]:g} m", ha="left", va="center", fontsize=7, color=INK)
        stats[key] = {"n": int(len(df)), "max_err_m": round(float(e.max()), 4), "step_m": step[key],
                      "max_err_over_step": round(float(e.max() / step[key]), 3),
                      "count_match": int(df.count_match.sum()), "no_interval": z_none,
                      "zero_err_with_interval": z_full, "nonzero": int(nz.sum()),
                      "intervals_total": int(n_int.sum())}
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(0, 0.31, 0.05))
    ax.spines["bottom"].set_bounds(0, 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
    ax.set_xlabel("可用区间端点最大误差 / m")
    P.light_grid(ax, axis="x")
    hs = [Line2D([], [], ls="", marker="o", ms=4, mfc=pal.fill["base"], mec=pal.line["base"], mew=0.6, label="有可用区间"),
          Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=pal.line["base"], mew=0.6, label="全程无可用区间"),
          Line2D([], [], color=INK, lw=0.8, ls=(0, (3, 1.6)), label="暴力采样步长")]
    P.legend_top(ax, ncol=3, handles=hs, labels=[x.get_label() for x in hs], fontsize=7.5)
    P.save(fig, "q3", "Q3-28_最低可见海拔交叉验证", stats=stats)


FIGS = [("Q3-25", q3_25), ("Q3-26", q3_26), ("Q3-27", q3_27), ("Q3-28", q3_28)]
