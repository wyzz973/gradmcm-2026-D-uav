"""问题四 A 组：分区方案（Q4-01 ~ Q4-05）。"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from common import geo
from common import plot as P
from q4 import calc_a as CA
from q4 import data as D
from q4 import draw_a as DA

VOR_ALPHA = {1: 0.36, 2: 0.27, 3: 0.27}        # 片区填色透明度（三色明度不同，按观感拉平）
LABEL_OFF = {"S013": (-0.0042, -0.0012),        # 避开 E 站
             "S001": (-0.004, -0.0042)}         # 与 S013 的标签错开


# ---------------------------------------------------------------------------
# Q4-01 / Q4-02 分区地图
# ---------------------------------------------------------------------------
def _partition_map(k: int, name: str, label_offsets=None, station_offsets=None, size=(160, 140)):
    fig, ax, pal = P.figure("q4", size)
    ext = geo.basemap(ax, roads=False, settlements=False)
    groups = D.groups(k)
    gof = D.group_of_area(k)
    cells = CA.voronoi_cells()
    # 片区（Voronoi 示意）：按组淡色填充，片区之间白色细线，组与组之间白色粗线
    for a, ring in cells.items():
        g = gof[a]
        ax.add_patch(Polygon(ring, closed=True, fc=DA.gfill(pal, g), ec="none", alpha=VOR_ALPHA[g], zorder=1.2))
        ax.add_patch(Polygon(ring, closed=True, fc="none", ec="white", lw=0.45, alpha=0.9, zorder=1.25))
    for parts in CA.group_regions(k):
        for ring in parts:
            ax.add_patch(Polygon(ring, closed=True, fc="none", ec="white", lw=1.6, zorder=1.3))
    # 同一架次访问的服务区（超节点）
    xy = CA.area_xy()
    for a, b in CA.sortie_links():
        g = gof[a]
        xs, ys = [xy.loc[a, "lon"], xy.loc[b, "lon"]], [xy.loc[a, "lat"], xy.loc[b, "lat"]]
        ax.plot(xs, ys, color="white", lw=3.2, solid_capstyle="round", zorder=5.4)
        ax.plot(xs, ys, color=DA.gline(pal, g), lw=1.5, solid_capstyle="round", zorder=5.5)
    geo.draw_areas(ax, face={a: DA.gfill(pal, gof[a]) for a in gof}, edge={a: DA.gline(pal, gof[a]) for a in gof},
                   ms=6.2, offsets={**LABEL_OFF, **(label_offsets or {})})
    geo.draw_hub(ax, face=geo.HUB_DARK, label="O01", ms=11.5)
    # 中继站：倒三角按使用该站中继架次的组竖向分色
    st = geo.stations()
    sg = CA.station_groups(k)
    off = {"W": (0.0038, 0.0042), "E": (0.0042, -0.0045), "N": (0.0042, 0.0042), **(station_offsets or {})}
    for sid, r in st.iterrows():
        DA.split_triangle(ax, r.lon, r.lat, [DA.gfill(pal, g) for g in sg[sid]], size_pt=10.5)
        dx, dy = off[sid]
        ax.text(r.lon + dx, r.lat + dy, f"{sid} 站", fontsize=7.5, ha="left" if dx > 0 else "right", va="center",
                zorder=7.6, path_effects=geo.HALO)
    geo.lonlat_ticks(ax, step=0.05)
    ax.tick_params(labelsize=7.5)
    geo.scale_bar(ax, km=4, loc=(0.80, 0.035))
    geo.north_arrow(ax, loc=(0.955, 0.86))
    share = CA.shares(k)
    handles = [DA.GroupKey(DA.gfill(pal, g), DA.gline(pal, g), VOR_ALPHA[g] + 0.2) for g in range(1, k + 1)]
    labels = [f"{DA.gname(g)}　工作量份额 {DA.fmt_share(share[g - 1])}" for g in range(1, k + 1)]
    handles += [Line2D([], [], color="#6B6B6B", lw=1.5, label="同一架次访问的服务区"),
                DA.SplitTriangle([DA.gfill(pal, g) for g in range(1, k + 1)]),
                Line2D([], [], ls="", marker="*", ms=9.5, mfc=geo.HUB_DARK, mec="white", mew=0.7),
                Line2D([], [], color=geo.BOUNDARY, lw=1.0), Line2D([], [], color=geo.WATER_LINE, lw=0.8)]
    labels += ["同一架次访问的服务区", "中继站（按使用组分色）", "调度中心 O01", "镇龙乡边界", "河流"]
    ax.legend(handles, labels, loc="upper left", fontsize=7.5, borderpad=0.5, labelspacing=0.42, handlelength=1.9,
              framealpha=0.92, handler_map={DA.GroupKey: DA.HandlerGroupKey(),
                                            DA.SplitTriangle: DA.HandlerSplitTriangle()})
    tb = D.tables()
    ms = CA.masks(k)
    stats = {"groups": groups, "shares": [round(s, 4) for s in share],
             "supernodes": [[CA.node_label(i) for i in CA.members(m)] for m in ms],
             "need": [CA.group_need(m) for m in ms], "stations_used": sg,
             "relay_sorties": [CA.group_relays(m) for m in ms],
             "n_areas": [len(g) for g in groups], "extent": [round(v, 4) for v in ext],
             "voronoi_note": "片区为服务区 Voronoi 多边形裁到乡界，仅示意",
             "joint_need": {r: int(v) for r, v in zip(D.RES, tb.joint, strict=True)}}
    P.save(fig, "q4", name, stats=stats)


def q4_01():
    """K = 2 分区地图：淡雅地形上服务区按组着色，Voronoi 片区（示意）淡色填充，同架次服务区连线，中继站按使用组分色。"""
    _partition_map(2, "Q4-01_分区地图K2")


def q4_02():
    """K = 3 分区地图（编码同 Q4-01）。"""
    _partition_map(3, "Q4-02_分区地图K3")





# ---------------------------------------------------------------------------
# Q4-03 分区演变树（K = 1 → 2 → 3）
# ---------------------------------------------------------------------------
def _bezier_v(x0, y0, x1, y1, n=48):
    """上下两层之间的平滑连线（三次贝塞尔，端点处竖直）。"""
    t = np.linspace(0, 1, n)[:, None]
    ym = (y0 + y1) / 2
    p = np.array([[x0, y0], [x0, ym], [x1, ym], [x1, y1]])
    b = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]
    return b[:, 0], b[:, 1]


def q4_03():
    """分区演变树：三层依次为不分组、K = 2、K = 3 的本文方案；圈面积 ∝ 服务区数，填色 = 组；
    连线宽 ∝ 上下两层的共同服务区数，细线旁注明换组的服务区；右侧为各层资源合计与缺口。"""
    fig, ax, pal = P.figure("q4", (107, 86))
    tb = D.tables()
    lev = {1: [tb.full], 2: CA.masks(2), 3: CA.masks(3)}
    Y = {1: 2.0, 2: 1.0, 3: 0.0}
    X = {1: [0.5], 2: [0.27, 0.73], 3: [0.16, 0.5, 0.84]}
    areas = {kk: [tb.areas_of(m) for m in ms] for kk, ms in lev.items()}
    s_per_area = 128.0                                   # 圈面积（磅²）/ 服务区
    edge_c = "#CFC8BE"
    edges = []
    for kk in (1, 2):
        for i, a in enumerate(areas[kk]):
            for j, b in enumerate(areas[kk + 1]):
                com = sorted(set(a) & set(b))
                if not com:
                    continue
                edges.append((kk, i, j, com))
                xs, ys = _bezier_v(X[kk][i], Y[kk], X[kk + 1][j], Y[kk + 1])
                ax.plot(xs, ys, color=edge_c, lw=0.95 * len(com), solid_capstyle="butt", zorder=1)
    # 连线标注：换组的少数服务区（≤ 2 个）写编号，其余写个数；标注放在连线右侧，位置避开交叉处
    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    for kk, i, j, com in edges:
        if kk == 1:
            continue
        xs, ys = _bezier_v(X[kk][i], Y[kk], X[kk + 1][j], Y[kk + 1], n=101)
        dxe = X[kk + 1][j] - X[kk][i]
        t = 0.3 if dxe > 0 else (0.22 if dxe < -0.3 else 0.5)      # 跨越较远的连线标在上端（避开交叉）
        m = int(round(t * 100))
        txt = "、".join(com) if len(com) <= 2 else f"{len(com)} 区"
        off = 0.016 + 0.0026 * 0.95 * len(com)          # 让开半个线宽（约 0.0051 横轴单位 / 磅）
        if dxe < -0.3:
            off += 0.014
        if (len(com) > 2 and dxe < 0) or dxe < -0.3:       # 向左的主干连线、跨越较远的连线标在左侧
            ax.text(xs[m] - off, ys[m], txt, fontsize=7, ha="right", va="center", color="#5B544C", zorder=4,
                    path_effects=halo)
        else:
            ax.text(xs[m] + off, ys[m], txt, fontsize=7, ha="left", va="center", color="#5B544C", zorder=4,
                    path_effects=halo)
    # 节点
    for kk in lev:
        for i, a in enumerate(areas[kk]):
            if kk == 1:
                fc, ec = "#E4E0DA", "#867E6F"
            else:
                fc, ec = DA.gfill(pal, i + 1), DA.gline(pal, i + 1)
            ax.scatter([X[kk][i]], [Y[kk]], s=s_per_area * len(a), fc=fc, ec=ec, lw=0.9, zorder=3)
            ax.text(X[kk][i], Y[kk], f"{len(a)} 区", ha="center", va="center", fontsize=7.2, zorder=4, color="#2F2F2F", gid="inside")
    # 左侧层名、右侧各层资源合计与缺口
    cmp = CA.compare_k()
    joint = int(tb.joint.sum())
    info = {1: (joint, 0), 2: (int(cmp.loc[2, "need_total"]), int(cmp.loc[2, "gap_total"])),
            3: (int(cmp.loc[3, "need_total"]), int(cmp.loc[3, "gap_total"]))}
    for kk in (1, 2, 3):
        ax.text(-0.03, Y[kk], "不分组" if kk == 1 else f"K = {kk}", ha="right", va="center", fontsize=8.5)
        need, gap = info[kk]
        ax.text(1.03, Y[kk] + 0.03, f"资源 {need} 件", ha="left", va="bottom", fontsize=7.5)
        ax.text(1.03, Y[kk] - 0.03, f"缺口 {gap} 件", ha="left", va="top", fontsize=7.5,
                color=pal.line["pos"] if gap else "#3A3A3A")
    ax.set_xlim(-0.2, 1.25)
    ax.set_ylim(-0.32, 2.3)
    ax.set_axis_off()
    from matplotlib.lines import Line2D as L2
    handles = [L2([], [], ls="", marker="o", ms=7, mfc=DA.gfill(pal, g), mec=DA.gline(pal, g), mew=0.9)
               for g in (1, 2, 3)]
    handles += [L2([], [], color=edge_c, lw=3)]
    labels = [DA.gname(g) for g in (1, 2, 3)] + ["共同服务区（线宽 ∝ 个数）"]
    P.legend_top(ax, handles=handles, labels=labels, ncol=4, center=True, handlelength=1.6, columnspacing=1.2)
    stats = {"levels": {kk: [{"areas": a, "n": len(a)} for a in areas[kk]] for kk in lev},
             "edges": [{"from": f"K{kk}-{i + 1}" if kk > 1 else "K1", "to": f"K{kk + 1}-{j + 1}", "areas": com}
                       for kk, i, j, com in edges],
             "need_gap": {kk: {"need": v[0], "gap": v[1]} for kk, v in info.items()}}
    P.save(fig, "q4", "Q4-03_分区演变树", stats=stats)


# ---------------------------------------------------------------------------
# Q4-04 方案冲积图（平行集）
# ---------------------------------------------------------------------------
def _band(ax, x0, x1, a0, b0, a1, b1, color, alpha=0.75, zorder=1.0, n=64):
    """从 x0 处的竖直区间 [a0, b0] 平滑过渡到 x1 处的 [a1, b1]（smoothstep 曲线）。"""
    t = np.linspace(0.0, 1.0, n)
    sm = t * t * (3 - 2 * t)
    xs = x0 + (x1 - x0) * t
    lo, hi = a0 + (a1 - a0) * sm, b0 + (b1 - b0) * sm
    ax.fill_between(xs, lo, hi, color=color, alpha=alpha, lw=0, zorder=zorder)
    for yy in (lo, hi):                                  # 带与带之间的白色细分隔线
        ax.plot(xs, yy, color="white", lw=0.45, alpha=0.9, zorder=zorder + 0.001, label="_legend_sep")


def _plan_columns(k: int):
    """冲积图的各竖轴：(名称, 划分掩码列表)。启发式取协同增益谱聚类与地理 K-Means 的直接聚类结果。"""
    hx = D.table("q4_xval_heuristic.csv")
    hx = hx[hx.K == k].set_index("start")
    cols = [("本文方案", CA.masks(k)), ("资源最省", CA.plan_masks(k, "min_resource")),
            ("最均衡", CA.plan_masks(k, "most_balanced")),
            ("谱聚类", CA.masks_of_groups(CA.parse_groups(hx.loc["谱聚类（起点）", "groups"]))),
            ("地理 K-Means", CA.masks_of_groups(CA.parse_groups(hx.loc["地理K-Means（起点）", "groups"])))]
    return cols


def _evaluate(ms: list[int]) -> tuple[int, int, float]:
    """(缺口, 资源合计, 最大组工作量份额)，直接由子集表计算。"""
    tb = D.tables()
    need = tb.req[ms].sum(axis=0)
    gap = int(np.maximum(need - tb.stock, 0).sum())
    wl = tb.wl["busy_h"]
    return gap, int(need.sum()), float(max(wl[m] for m in ms) / wl[tb.full])


def _alluvial(k: int, name: str):
    tb = D.tables()
    wl = tb.node_wl["busy_h"]
    cols = _plan_columns(k)
    gof = CA.group_of_node(k)
    n = tb.n
    gap_h = 0.42                                        # 组块之间的间隔（h）
    fig, ax, pal = P.figure("q4", (160, 96))
    X = np.arange(len(cols), dtype=float) * 1.0
    W = 0.075
    grps = [[CA.members(m) for m in ms] for _, ms in cols]

    def layout(c, ref, fix_blocks):
        """第 c 竖轴的排布：组块按参照竖轴（相邻轴）上成员中心的加权平均排序，块内成员按参照中心排序（重心法减少交叉）。"""
        grp = grps[c]
        if fix_blocks:                                   # 本文方案：组块顺序固定为组 1、2、3
            order_g = list(range(len(grp)))
        else:
            order_g = sorted(range(len(grp)), key=lambda g: -np.average([ref[i] for i in grp[g]],
                                                                         weights=[wl[i] for i in grp[g]]))
        top = float(wl.sum() + gap_h * (len(grp) - 1))
        cur, blk = {}, []
        for g in order_g:
            members = sorted(grp[g], key=lambda i: -ref[i])
            hi = top
            for i in members:
                cur[i] = (top - wl[i], top)
                top -= wl[i]
            blk.append((hi, top, members))
            top -= gap_h
        return cur, blk

    center = lambda lay: {i: 0.5 * (lay[i][0] + lay[i][1]) for i in range(n)}   # noqa: E731
    init = {i: -(gof[i] * 100 + (-wl[i])) for i in range(n)}                    # 起始：按本文组号、工作量
    pos, blocks = [None] * len(cols), [None] * len(cols)
    pos[0], blocks[0] = layout(0, init, True)
    for c in range(1, len(cols)):                        # 正向一遍
        pos[c], blocks[c] = layout(c, center(pos[c - 1]), False)
    for _ in range(2):                                   # 反向、正向各再扫两遍
        for c in range(len(cols) - 2, -1, -1):
            pos[c], blocks[c] = layout(c, center(pos[c + 1]), c == 0)
        for c in range(1, len(cols)):
            pos[c], blocks[c] = layout(c, center(pos[c - 1]), False)
    for c in range(len(cols) - 1):
        for i in range(n):
            (a0, b0), (a1, b1) = pos[c][i], pos[c + 1][i]
            _band(ax, X[c] + W / 2, X[c + 1] - W / 2, a0, b0, a1, b1, DA.gfill(pal, gof[i]), alpha=0.72,
                  zorder=1 + 0.01 * i)
    from matplotlib.patches import Rectangle
    for c, blk in enumerate(blocks):
        for hi, lo, _members in blk:
            ax.add_patch(Rectangle((X[c] - W / 2, lo), W, hi - lo, fc="#E9E6E1", ec="#9A958C", lw=0.6, zorder=3))
    # 第一竖轴左侧：超节点（服务区）标签
    for i in range(n):
        lo, hi = pos[0][i]
        ax.text(X[0] - W / 2 - 0.04, 0.5 * (lo + hi), "、".join(tb.nodes[i]), ha="right", va="center", fontsize=6.8,
                color="#3A3A3A")
    # 竖轴名称与目标值
    ytop = float(wl.sum() + gap_h * (max(len(ms) for _, ms in cols) - 1))
    evals = []
    for c, (nm, ms) in enumerate(cols):
        gap, tot, mx = _evaluate(ms)
        evals.append({"name": nm, "gap": gap, "total": tot, "max_share": round(mx, 3),
                      "groups": [tb.areas_of(m) for m in ms]})
        ax.text(X[c], ytop + 0.95, nm, ha="center", va="bottom", fontsize=8.5, color="#2F2F2F")
        ax.text(X[c], ytop + 0.3, f"缺口 {gap}　资源 {tot}", ha="center", va="bottom", fontsize=7, color="#5B544C")
    ax.set_xlim(X[0] - 1.05, X[-1] + 0.12)
    ax.set_ylim(-0.3, ytop + 2.1)
    ax.set_axis_off()
    from matplotlib.patches import Patch
    handles = [Patch(fc=DA.gfill(pal, g), ec="none", alpha=0.85) for g in range(1, k + 1)]
    labels = [f"本文方案{DA.gname(g)}" for g in range(1, k + 1)]
    handles.append(Patch(fc="#E9E6E1", ec="#9A958C", lw=0.6))
    labels.append("各方案的组")
    P.legend_top(ax, handles=handles, labels=labels, ncol=k + 1, center=True, handlelength=1.4, pad=0.0)
    stats = {"columns": evals, "workload_h": {"、".join(tb.nodes[i]): round(float(wl[i]), 3) for i in range(n)},
             "band": "带宽 = 超节点运输机忙碌时长（h）"}
    P.save(fig, "q4", name, stats=stats)


def q4_04a():
    """K = 2 方案冲积图：竖轴依次为本文方案、资源最省、最均衡、谱聚类、地理 K-Means，每条带是一个超节点（同架次服务区），
    带宽 = 运输机忙碌时长，颜色 = 本文方案中的组。"""
    _alluvial(2, "Q4-04a_方案冲积图K2")


def q4_04b():
    """K = 3 方案冲积图（编码同 Q4-04a）。"""
    _alluvial(3, "Q4-04b_方案冲积图K3")




# ---------------------------------------------------------------------------
# Q4-05 中继共享二部图
# ---------------------------------------------------------------------------
def _relay_bipartite(k: int, name: str):
    """左列 3 个中继架次（站点、占用时段），右列各组，连线 = 该组的运输架次要用这个中继架次；
    最右一列为各组所需中继机逐架堆叠，虚线为库存，超出库存的部分加斜线（缺口）。"""
    from matplotlib.patches import FancyBboxPatch, Rectangle

    fig, ax, pal = P.figure("q4", (107, 66))
    inst = D.instance()
    relays = sorted(inst.relays, key=lambda t: t.task_id)                    # 自上而下按问题三中继架次编号
    ms = CA.masks(k)
    uses = {g: CA.group_relays(m) for g, m in enumerate(ms, 1)}
    needR = [CA.group_need(m)["R"] for m in ms]
    stockR = int(D.tables().stock[D.RES.index("R")])
    jointR = int(D.tables().joint[D.RES.index("R")])
    yL = {t.task_id: y for t, y in zip(relays, np.linspace(2.0, 0.0, len(relays)), strict=True)}
    yR = dict(zip(range(1, k + 1), np.linspace(1.75, 0.25, k) if k > 1 else [1.0], strict=True))
    xL, xR, bw, bh = 0.0, 1.55, 0.62, 0.36
    for g in range(1, k + 1):                                                # 连线（组色）
        for rid in uses[g]:
            x0, y0, x1, y1 = xL + bw / 2, yL[rid], xR - bw / 2, yR[g]
            t = np.linspace(0, 1, 60)
            sm = t * t * (3 - 2 * t)
            ax.plot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * sm, color=DA.gline(pal, g), lw=1.4, alpha=0.9, zorder=1,
                    solid_capstyle="round")
    turn = inst.relay_turnaround_s
    for t in relays:                                                         # 左列：中继架次
        y = yL[t.task_id]
        ax.add_patch(FancyBboxPatch((xL - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="#EFECE7", ec=DA.NEUTRAL, lw=0.7, zorder=3))
        ax.text(xL, y + 0.06, f"{t.station_id} 站中继", ha="center", va="center", fontsize=7.5, zorder=4)
        ax.text(xL, y - 0.085, f"{t.start_s:.0f}–{t.return_s + turn:.0f} s", ha="center", va="center", fontsize=6.5,
                color="#6B6B6B", zorder=4)
    for g in range(1, k + 1):                                                # 右列：各组
        y = yR[g]
        ax.add_patch(FancyBboxPatch((xR - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=DA.gfill(pal, g), ec=DA.gline(pal, g), lw=0.8, zorder=3))
        ax.text(xR, y, f"{DA.gname(g)}　需 {needR[g - 1]} 架", ha="center", va="center", fontsize=7.5, zorder=4)
    # 最右：所需中继机逐架堆叠（自下而上按组），库存线与缺口
    xu, uw, uh, ug = 2.55, 0.3, 0.24, 0.04
    y0 = 1.0 - (sum(needR) * (uh + ug) - ug) / 2                            # 与左侧两列竖直居中
    j = 0
    for g in range(1, k + 1):
        for _ in range(needR[g - 1]):
            yy = y0 + j * (uh + ug)
            short = j >= stockR
            ax.add_patch(Rectangle((xu - uw / 2, yy), uw, uh, fc=DA.gfill(pal, g), ec=DA.gline(pal, g), lw=0.7,
                                   zorder=3))
            if short:
                ax.add_patch(Rectangle((xu - uw / 2, yy), uw, uh, fc="none", ec="none",
                                       hatch=pal.extra["hatches"]["shortage"], lw=0, zorder=3.1))
            j += 1
    ys = y0 + stockR * (uh + ug) - ug / 2
    ax.plot([xu - uw / 2 - 0.08, xu + uw / 2 + 0.08], [ys, ys], color=DA.STOCK_C, lw=0.9, ls=(0, (3, 2)), zorder=4)
    ax.text(xu + uw / 2 + 0.12, ys, f"库存 {stockR} 架", ha="left", va="center", fontsize=7)
    ytop = y0 + j * (uh + ug) - ug
    ax.text(xu + uw / 2 + 0.12, (ys + ytop) / 2, f"缺口 {j - stockR} 架", ha="left", va="center", fontsize=7,
            color=pal.line["pos"])
    ax.text(xu, y0 - 0.1, f"合计 {j} 架", ha="center", va="top", fontsize=7)
    ax.text(xL, 2.0 + bh / 2 + 0.14, "中继架次", ha="center", va="bottom", fontsize=8, color="#555555")
    ax.text(xR, 2.0 + bh / 2 + 0.14, "任务组", ha="center", va="bottom", fontsize=8, color="#555555")
    ax.text(xu, 2.0 + bh / 2 + 0.14, "所需中继机", ha="center", va="bottom", fontsize=8, color="#555555")
    ax.set_xlim(xL - bw / 2 - 0.05, xu + 0.95)
    ax.set_ylim(-bh / 2 - 0.08, 2.0 + bh / 2 + 0.42)
    ax.set_axis_off()
    stats = {"uses": uses, "need_R": needR, "stock_R": stockR, "joint_R": jointR, "total_R": j,
             "gap_R": j - stockR, "relay_windows_s": {t.task_id: [round(t.start_s, 1), round(t.return_s + turn, 1)]
                                                    for t in relays},
             "stations": {t.task_id: t.station_id for t in relays}}
    P.save(fig, "q4", name, stats=stats)


def q4_05a():
    """K = 2 中继共享二部图。"""
    _relay_bipartite(2, "Q4-05a_中继共享二部图K2")


def q4_05b():
    """K = 3 中继共享二部图。"""
    _relay_bipartite(3, "Q4-05b_中继共享二部图K3")


FIGS = [("Q4-01", q4_01), ("Q4-02", q4_02), ("Q4-03", q4_03), ("Q4-04", q4_04a), ("Q4-04", q4_04b),
        ("Q4-05", q4_05a), ("Q4-05", q4_05b)]
