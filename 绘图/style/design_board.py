"""配色样张：用问题一的真实数据，按选定方案画 8 个典型面板，供第 2 步和用户讨论配色与版式。

样张只用于讨论，所以拼成一张大图（论文插图仍然一图一文件）。
版式参照用户样图：四边闭合坐标框、刻度朝内、图例放在图内且无框、线旁直接标注；
字体为英文 Times New Roman、中文宋体；连续色图在 CIELAB 空间插值，过渡平滑。

运行（在 绘图/ 下）：uv run --project .. python -m style.design_board [方案名 ...]
输出：output/配色样张_<方案名>.png / .pdf
"""
from __future__ import annotations

import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import config as C
from common import io
from common import plot as P
from style import palettes, theme  # noqa: F401  导入 palettes 以注册全部方案

MM = 1 / 25.4
TYPES = ["A", "B", "C"]
KINDS = ["MED", "WAT", "FOD", "HYG"]
KIND_CN = {"MED": "医疗", "WAT": "饮用水", "FOD": "食品", "HYG": "卫生用品"}
FLEET_CN = {"mixed": "混合（推荐）", "only_A": "只用 A", "only_B": "只用 B", "only_C": "只用 C"}


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def c_payload_field(d_km: np.ndarray, climb_m: np.ndarray) -> np.ndarray:
    """C 型单点往返最大安全载荷（参考地形：服务区与 O01 同高程，回程爬升 = 去程爬升 − 30 m）。"""
    t = io.processed("drone_types.csv").set_index("type_id").loc["C"]
    E, m0, Q, L0, LF, eta = t.energy_kwh, t.empty_mass_kg, t.max_payload_kg, t.range_empty_m, t.range_full_m, t.eta_climb
    cap = (1 - t.return_soc_min) * E
    d = d_km * 1000.0
    hb = np.maximum(climb_m - 30.0, 0.0)

    def energy(q):
        L = L0 - (L0 - LF) * (q / Q) ** 1.5
        return E * d / L + (m0 + q) * 9.81 * climb_m / (eta * 3.6e6) + E * d / L0 + m0 * 9.81 * hb / (eta * 3.6e6)

    lo, hi = np.zeros_like(d), np.full_like(d, Q)
    for _ in range(50):
        mid = (lo + hi) / 2
        ok = energy(mid) <= cap
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    q = np.where(energy(np.full_like(d, Q)) <= cap, Q, lo)
    return np.where(energy(np.zeros_like(d)) <= cap, q, np.nan)


def c_empty_margin(d_km: np.ndarray, climb_m: np.ndarray) -> np.ndarray:
    """C 型空载往返能耗与可用能量之比 − 1（≤ 0 为空载可达）；连续函数，等值线光滑。"""
    t = io.processed("drone_types.csv").set_index("type_id").loc["C"]
    E, m0, L0, eta = t.energy_kwh, t.empty_mass_kg, t.range_empty_m, t.eta_climb
    cap = (1 - t.return_soc_min) * E
    d = d_km * 1000.0
    hb = np.maximum(climb_m - 30.0, 0.0)
    e0 = 2 * E * d / L0 + m0 * 9.81 * (climb_m + hb) / (eta * 3.6e6)
    return e0 / cap - 1


def real_data() -> dict:
    plans = io.q1_table("q1_plans_summary.csv").set_index("plan_id")
    main = io.q1_table("q1_plan_mixed_lex.csv")
    boxes = io.processed("boxes.csv").set_index("box_id")
    comp = []
    for r in main.itertuples():
        w = boxes.loc[r.box_ids.split(",")].groupby("kind").weight_kg.sum()
        comp.append({"sortie": r.sortie_id.replace("Q1-", ""), "type": r.type_id,
                     **{k: float(w.get(k, 0.0)) for k in KINDS}})
    types = io.processed("drone_types.csv").set_index("type_id")
    qs = io.q1_table("q1_qstar.csv")
    arcs = io.q1_table("q1_arcs.csv")
    out = arcs[arcs.i == "O01"].set_index("j")
    cq = qs[qs.type_id == "C"].set_index("area_id")
    areas = [{"id": a, "d_km": out.loc[a, "d_m"] / 1000, "climb": out.loc[a, "climb_m"],
              "limited": bool(not cq.loc[a, "q_star_is_Q"])} for a in out.index]
    return dict(plans=plans, energy_by_type=main.groupby("type_id").energy_kwh.sum(),
                steps=io.q1_table("q1_rho_steps.csv"), patterns=io.q1_table("q1_patterns.csv"), comp=comp,
                qstar=qs, areas=areas,
                cap={t: (types.loc[t, "max_payload_kg"], types.loc[t, "max_volume_m3"]) for t in TYPES})


# ---------------------------------------------------------------------------
# 面板
# ---------------------------------------------------------------------------
def panel_swatches(ax, spec):
    ax.set_axis_off()
    sw, names = spec["extra"]["swatches"], spec["extra"].get("swatch_names")
    ax.set_xlim(0, len(sw))
    ax.set_ylim(0, 1)
    for i, h in enumerate(sw):
        ax.add_patch(Rectangle((i + 0.1, 0.42), 0.8, 0.5, color=h, ec="#D9D6D0", lw=0.4))
        ax.text(i + 0.5, 0.15, f"{names[i]}  {h.upper()}", ha="center", va="center", fontsize=6.5, color="#555555")


def panel_plans(ax, pal, d):
    """方案总能耗：单机型为纯色柱，混合方案按机型堆叠；柱顶直接标架次与能耗。"""
    order = ["only_A", "only_B", "only_C", "mixed_lex"]
    for i, pid in enumerate(order):
        if pid == "mixed_lex":
            bottom = 0.0
            for t in ("B", "C"):
                e = float(d["energy_by_type"].get(t, 0.0))
                ax.bar(i, e, 0.6, bottom=bottom, color=pal.fill[t], ec=pal.line[t], lw=0.8, zorder=2)
                bottom += e
            top, col = bottom, pal.line["ours"]
            ax.bar(i, top, 0.6, fc="none", ec=pal.line["ours"], lw=1.4, zorder=3)
        else:
            t = pid[-1]
            top, col = float(d["plans"].loc[pid, "energy_kwh"]), pal.line[t]
            ax.bar(i, top, 0.6, color=pal.fill[t], ec=pal.line[t], lw=0.8, zorder=2)
        ax.text(i, top + 3, f"{top:.1f}\n{int(d['plans'].loc[pid, 'sorties'])} 架次", ha="center", va="bottom",
                fontsize=7, color=col, linespacing=1.1)
    ax.set_xticks(range(4), ["只用 A", "只用 B", "只用 C", "混合"])
    ax.set_ylabel("总能耗 / kWh")
    ax.set_ylim(0, 138)
    ax.set_xlim(-0.6, 3.6)
    handles = [Patch(fc=pal.fill[t], ec=pal.line[t], lw=0.8, label=f"{t} 型") for t in TYPES]
    ax.legend(handles=handles, loc="upper right", ncol=3, handlelength=1.2, columnspacing=0.8)


def panel_steps(ax, pal, d):
    """ρ 阶梯：各机队所需架次，阶梯线 + 串珠标记（仿样图倍率性能图），线旁直接标注。"""
    st = d["steps"]
    style = {"only_A": ("A", "^"), "only_B": ("B", "s"), "only_C": ("C", "o"), "mixed": ("ours", "D")}
    lim = 100 * st[(st.fleet == "mixed") & ~st.feasible].rho_lo.min()
    ax.axvspan(lim, 40, fc=pal.fill["band"], ec="none", zorder=0)
    ax.axvspan(lim, 40, fc="none", hatch="////", ec=pal.line["infeasible"], lw=0, zorder=1, alpha=0.5)
    for fleet in ["only_A", "only_B", "only_C", "mixed"]:
        key, mk = style[fleet]
        sub = st[(st.fleet == fleet) & st.feasible]
        xs, ys = [], []
        for r in sub.itertuples():
            xs += [100 * r.rho_lo, 100 * r.rho_hi]
            ys += [r.sorties, r.sorties]
        ax.plot(xs, ys, color=pal.line[key], lw=1.4 if fleet == "mixed" else 1.0,
                ls=(0, (3, 2)) if fleet == "only_C" else "-", zorder=4 if fleet == "only_C" else 3)
        beads = np.arange(0.5, min(lim, xs[-1]), 1.5)
        yb = [next(r.sorties for r in sub.itertuples() if 100 * r.rho_lo <= x <= 100 * r.rho_hi) for x in beads]
        ax.plot(beads, yb, ls="", marker=mk, ms=4.2, mfc=pal.fill[key], mec=pal.line[key], mew=0.7, zorder=5)
        lab_y = {"only_A": 55.5, "only_B": 38.5, "only_C": 14.8, "mixed": 21.5}[fleet]
        ax.text(1.0, lab_y, FLEET_CN[fleet], color=pal.line[key], fontsize=7.5, va="center")
    ax.axvline(20, color=pal.ref, lw=0.8, ls="--", zorder=2)
    ax.text(20.5, 58, "ρ = 20%", fontsize=7.5, color="#555555")
    ax.text((lim + 40) / 2, 46, "不可行", ha="center", fontsize=7.5, color="#555555",
            bbox=dict(fc="white", ec="none", pad=0.8))
    ax.set_xlim(0, 40)
    ax.set_ylim(10, 62)
    ax.set_xlabel("返航安全余量 ρ / %")
    ax.set_ylabel("所需架次数")


def panel_field(fig, ax, pal, d):
    """距离 × 爬升平面上的 C 型载荷缺口（平滑等值线场）+ 15 个服务区。"""
    dd, hh = np.meshgrid(np.linspace(0.5, 11.5, 320), np.linspace(0, 700, 260))
    q = c_payload_field(dd, hh)
    margin = c_empty_margin(dd, hh)
    deficit = np.where(np.isfinite(q), 80 - q, 80.0)
    cmap = LinearSegmentedColormap.from_list("warm", pal.extra["seq_warm"])
    cf = ax.contourf(dd, hh, deficit, levels=np.linspace(0, 80, 81), cmap=cmap, zorder=1)
    cf.set_rasterized(True)
    ax.contourf(dd, hh, margin, levels=[0, 10], colors=[pal.fill["infeasible"]], zorder=2)
    ax.contourf(dd, hh, margin, levels=[0, 10], colors="none", hatches=["////"], zorder=2)
    cs = ax.contour(dd, hh, q, levels=[20, 40, 60, 79.9], colors="#5E5E5E", linewidths=0.6,
                    linestyles=[(0, (4, 3))], zorder=3)
    ax.clabel(cs, fmt={20: "20 kg", 40: "40 kg", 60: "60 kg", 79.9: "80 kg"}, fontsize=6.5, inline=True)
    ax.contour(dd, hh, margin, levels=[0], colors="#3F3F3F", linewidths=0.9, zorder=3)
    for a in d["areas"]:
        ax.plot(a["d_km"], a["climb"], ls="", marker="o", ms=4.6,
                mfc=pal.fill["C"] if a["limited"] else "white", mec=pal.line["C"] if a["limited"] else "#444444",
                mew=0.8, zorder=4)
        ax.text(a["d_km"] + 0.12, a["climb"] + 8, a["id"][-2:], fontsize=6, color="#333333", zorder=5)
    ax.text(0.9, 30, "C 型可满载区", fontsize=7.5, color="#555555")
    ax.text(10.9, 350, "空载也\n无法往返", fontsize=7, color="#555555", ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=0.8), zorder=6)
    ax.set_xlabel("单程水平距离 / km")
    ax.set_ylabel("去程爬升高度 / m")
    handles = [Line2D([], [], ls="", marker="o", ms=4.5, mfc=pal.fill["C"], mec=pal.line["C"], label="C 型受能量限制"),
               Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec="#444444", label="C 型可满载"),
               Line2D([], [], ls=(0, (4, 3)), color="#5E5E5E", lw=0.6, label="最大安全载荷等值线"),
               Line2D([], [], ls="-", color="#3F3F3F", lw=0.9, label="空载可达边界")]
    ax.legend(handles=handles, loc="upper left", fontsize=7)
    P.colorbar(fig, cf, ax, ticks=[0, 20, 40, 60, 80], label="C 型载荷缺口 / kg")


def panel_violin(ax, pal, d):
    pat = d["patterns"]
    data = [pat[pat.type_id == t].energy_kwh.values for t in TYPES]
    P.violin_box(ax, data, range(3), [pal.fill[t] for t in TYPES], [pal.line[t] for t in TYPES])
    ax.set_xticks(range(3), [f"{t} 型" for t in TYPES])
    for i, x in enumerate(data):
        ax.text(i, x.max() + 0.35, f"n = {len(x)}", ha="center", fontsize=7, color=pal.line[TYPES[i]])
    ax.set_ylabel("单架次往返能耗 / kWh")
    ax.set_ylim(0, 8.2)


def panel_scatter(ax, pal, d):
    pat = d["patterns"]
    for t in TYPES:
        s = pat[pat.type_id == t]
        mk = pal.extra["markers"][t]
        ax.scatter(s.weight_kg, s.volume_m3, s=13, marker=mk, color=pal.fill[t], ec=pal.line[t], lw=0.5,
                   alpha=0.95, zorder=3)
        Q, V = d["cap"][t]
        ax.add_patch(Rectangle((0, 0), Q, V, fill=False, ec=pal.line[t], lw=0.9, ls=(0, (4, 2)), zorder=2))
        ax.text(Q + 0.8, V, f"{t} 型上限", ha="left", va="center", fontsize=6.5, color=pal.line[t],
                bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_xlim(0, 86)
    ax.set_ylim(0, 0.27)
    ax.set_xlabel("装载质量 / kg")
    ax.set_ylabel("装载体积 / m³")
    handles = [Line2D([], [], ls="", marker=pal.extra["markers"][t], ms=5, mfc=pal.fill[t], mec=pal.line[t],
                      label=f"{t} 型可行模式") for t in TYPES]
    ax.legend(handles=handles, loc="lower right", fontsize=7)


def panel_composition(ax, pal, d):
    comp = d["comp"]
    y = np.arange(len(comp))[::-1]
    for yi, c in zip(y, comp, strict=False):
        left = 0.0
        for k in KINDS:
            if c[k] > 0:
                ax.barh(yi, c[k], 0.66, left=left, color=pal.fill[k], ec="white", lw=0.5, zorder=2)
                left += c[k]
        ax.text(left + 1.2, yi, f"{c['type']} 型", va="center", fontsize=6.5, color="#444444")
    ax.set_yticks(y, [c["sortie"] for c in comp], fontsize=6.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("架次装载质量 / kg")
    ax.set_xlim(0, 92)
    ax.set_ylim(-0.7, len(comp) - 0.3)
    handles = [Patch(fc=pal.fill[k], ec="white", label=KIND_CN[k]) for k in KINDS]
    ax.legend(handles=handles, loc="lower right", fontsize=7)


def panel_qstar(fig, ax, pal, d):
    """载荷缺口 = 最大载货质量 − 最大安全载荷：满载格为白，受能量限制的格用柔和红色突出；格内写最大安全载荷。"""
    m = d["qstar"].pivot(index="type_id", columns="area_id", values="q_star_kg").loc[TYPES]
    cap = np.array([[d["cap"][t][0]] for t in TYPES])
    gap = cap - m.values
    cmap = LinearSegmentedColormap.from_list("warm", pal.extra["seq_warm"])
    im = ax.imshow(gap, cmap=cmap, vmin=0, vmax=25, aspect="auto")
    for i in range(3):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.0f}" if gap[i, j] < 1e-6 else f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if gap[i, j] > 17 else "#333333")
    ax.set_xticks(range(m.shape[1]), [c[-2:] for c in m.columns])
    ax.set_yticks(range(3), [f"{t} 型" for t in TYPES])
    ax.set_xlabel("服务区（S0xx）；格内为最大安全载荷 / kg")
    ax.tick_params(length=0)
    P.clean_heatmap(ax, grid_color="#E6E3DE")
    P.colorbar(fig, im, ax, ticks=[0, 5, 10, 15, 20, 25], label="载荷缺口 / kg")


def panel_roles(ax, pal):
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    rows = [("机型", [(f"{t} 型", t) for t in TYPES]),
            ("物资", [(KIND_CN[k], k) for k in KINDS]),
            ("方案", [("本文/推荐", "ours"), ("对照/替代", "alt"), ("基线/启发式", "base")]),
            ("状态", [("不可行", "infeasible"), ("强调浅底", "band")])]
    for i, (title, items) in enumerate(rows):
        yy = 4.6 - 1.05 * i
        ax.text(0, yy, title, va="center", fontsize=7.5)
        step = 2.9 if len(items) <= 3 else 2.1
        for j, (lab, key) in enumerate(items):
            x0 = 1.3 + step * j
            ax.add_patch(Rectangle((x0, yy - 0.26), 0.5, 0.52, fc=pal.fill[key], ec=pal.line[key], lw=0.9,
                                   hatch="////" if key == "infeasible" else ""))
            ax.text(x0 + 0.65, yy, lab, va="center", fontsize=7)
    grad = np.linspace(0, 1, 256)[None, :]
    for x0, cols, lab in ((1.3, pal.seq, "顺序·钢蓝"), (4.2, pal.extra["seq_warm"], "顺序·珊瑚"), (7.1, None, "发散")):
        cm = LinearSegmentedColormap.from_list(lab, cols) if cols else pal.cmap_div()
        ax.imshow(grad, extent=(x0, x0 + 2.6, 0.05, 0.4), cmap=cm, aspect="auto")
        ax.text(x0 + 1.3, -0.3, lab, ha="center", fontsize=6.5)
    ax.text(0, 0.22, "色图", va="center", fontsize=7.5)
    ax.set_ylim(-0.6, 5.1)


def board(name: str):
    spec = theme.SCHEMES[name]
    pal = theme.use("q1", name)
    d = real_data()
    fig = plt.figure(figsize=(180 * MM, 300 * MM), layout="constrained")
    gs = fig.add_gridspec(6, 2, height_ratios=[0.12, 1, 1, 1.2, 1.25, 0.62])
    panel_swatches(fig.add_subplot(gs[0, :]), spec)
    panel_plans(fig.add_subplot(gs[1, 0]), pal, d)
    panel_steps(fig.add_subplot(gs[1, 1]), pal, d)
    panel_violin(fig.add_subplot(gs[2, 0]), pal, d)
    panel_scatter(fig.add_subplot(gs[2, 1]), pal, d)
    panel_composition(fig.add_subplot(gs[3, 0]), pal, d)
    panel_roles(fig.add_subplot(gs[3, 1]), pal)
    panel_field(fig, fig.add_subplot(gs[4, :]), pal, d)
    panel_qstar(fig, fig.add_subplot(gs[5, :]), pal, d)
    fig.suptitle(f"配色样张：{spec['title']}（{name}）", fontsize=10)
    C.OUTPUT.mkdir(parents=True, exist_ok=True)
    out = C.OUTPUT / f"配色样张_{name}"
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(out.with_suffix(".png"))


if __name__ == "__main__":
    for n in sys.argv[1:] or [theme.ACTIVE_SCHEME]:
        board(n)
