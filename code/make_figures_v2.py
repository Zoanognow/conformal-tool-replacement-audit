# -*- coding: utf-8 -*-
"""Redesigned publication figures for the major revision.

Figure 1  faceted stage-conditional PICP heatmap with n
Figure 2  faceted mean upper-margin point plot with per-tool points
Figure 3  coverage-cost plane + policy cost bars
Figure 4  per-case recalibration dumbbell
Figure 5  quantile reach + c4/c6 trajectories + residual distributions
Figure 6  alpha robustness (supplementary-ready)
Figure 7  cost-parameter sensitivity
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.renewal_cost import DEFAULT_COST, evaluate_policy, first_cross  # noqa: E402

from config import PUBLIC_RESULTS, STAGE, REVISION, FIGURES, RESULTS
PUB = PUBLIC_RESULTS
RUN = STAGE
REV = REVISION
OUT = FIGURES
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7.5,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20,
    "grid.linewidth": 0.4,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})
METHODS = ["relative", "cvplus", "split", "cqr", "gauss"]
LABELS = {"relative": "Relative", "cvplus": "CV+", "split": "Split",
          "cqr": "CQR", "gauss": "Gaussian"}
COLORS = {"relative": "#0072B2", "cvplus": "#009E73", "split": "#D55E00",
          "cqr": "#CC79A7", "gauss": "#8C564B"}
MARKERS = {"relative": "o", "cvplus": "s", "split": "^", "cqr": "D",
           "gauss": "v"}
TOOL_COLORS = {"c1": "#0072B2", "c4": "#009E73", "c6": "#D55E00"}
STAGE = ["Early", "Near", "Tail"]
STAGE_KEYS = [0, 1, 2]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight",
                facecolor="white")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig1():
    d = pd.read_csv(RUN / "audit_long.csv")
    d = d[(d.scope == "true") & np.isclose(d.alpha, 0.10) & (d.limit == 138)].copy()
    d["stage"] = d["stage"].astype(int)
    d = d[d.stage.isin(STAGE_KEYS)]
    n_map = (d[d.method == "relative"].set_index(["cutter", "stage"])["n"]
             .astype(int).to_dict())
    cmap = LinearSegmentedColormap.from_list(
        "audit", ["#B2182B", "#F7F7F7", "#2166AC"])
    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.90, vmax=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True)
    im = None
    for ax, tool in zip(axes, ("c1", "c4", "c6")):
        sub = d[d.cutter == tool]
        p = sub.pivot_table(index="method", columns="stage", values="picp")
        p = p.reindex(index=METHODS, columns=STAGE_KEYS)
        im = ax.imshow(p.to_numpy(), cmap=cmap, norm=norm, aspect="auto")
        for i, m in enumerate(METHODS):
            for j, s in enumerate(STAGE_KEYS):
                v = p.loc[m, s]
                n = n_map.get((tool, s), 0)
                ax.text(j, i, f"{v:.2f}\n({n})", ha="center", va="center",
                        fontsize=6.9,
                        color="black" if 0.28 < v < 0.93 else "white")
        ax.set_title(tool, pad=4)
        ax.set_xticks(range(3), STAGE, fontsize=6.5)
        ax.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
        if tool != "c1":
            ax.tick_params(labelleft=False)
        ax.add_patch(Rectangle((1.5, -0.5), 1.0, len(METHODS), fill=False,
                               edgecolor="black", lw=1.2, zorder=5))
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(METHODS), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=axes, orientation="horizontal",
                        fraction=0.045, pad=0.10)
    cbar.set_label("PICP (blue = over-coverage; red = under-coverage; "
                   "white = nominal 0.90)", fontsize=6.5)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.9, 1.0])
    cbar.set_ticklabels(["0.0", "0.2", "0.4", "0.6", "0.90 nominal", "1.0"])
    cbar.ax.tick_params(labelsize=6.1)
    fig.suptitle("Stage-conditional PICP at L = 138 μm, α = 0.10 "
                 "(cells: PICP, n)", fontsize=8.5, y=1.02)
    save(fig, "fig1_coverage_heatmap")


def fig2():
    d = pd.read_csv(RUN / "audit_long.csv")
    d = d[(d.scope == "true") & np.isclose(d.alpha, 0.10) & (d.limit == 138)].copy()
    d["stage"] = d["stage"].astype(int)
    d = d[d.stage.isin(STAGE_KEYS)]
    s = pd.read_csv(RUN / "audit_summary.csv")
    s = s[(np.isclose(s.alpha, 0.10)) & (s.limit == 138)]
    s = s[s.stage.astype(str).isin(["0", "1", "2"])].copy()
    s["stage"] = s.stage.astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3), sharey=True)
    axes = axes.ravel()
    ymin, ymax = -20, 55
    for k, m in enumerate(METHODS):
        ax = axes[k]
        ax.axhspan(ymin, 0, color="#F4A582", alpha=0.12, lw=0)
        ax.axhline(0, color="black", ls="--", lw=0.8)
        sub = d[d.method == m]
        pooled = s[s.method == m].set_index("stage")["margin_mean"].reindex(STAGE_KEYS)
        for tool in ("c1", "c4", "c6"):
            vals = (sub[sub.cutter == tool].set_index("stage")["margin_mean"]
                    .reindex(STAGE_KEYS))
            ax.plot(STAGE_KEYS, vals, ls="none", marker="o", ms=4.2,
                    color=TOOL_COLORS[tool], label=tool, alpha=0.9)
        for stage in STAGE_KEYS:
            vals = [sub[(sub.cutter == t) & (sub.stage == stage)]["margin_mean"].iloc[0]
                    for t in ("c1", "c4", "c6")]
            ax.vlines(stage, min(vals), max(vals), color="#555555", lw=0.8, zorder=1)
        ax.plot(STAGE_KEYS, pooled, ls="none", marker="D", ms=5.5,
                color="black", label="Pooled mean", zorder=4)
        ax.set_title(LABELS[m], pad=3, fontsize=9.2)
        ax.tick_params(axis="both", labelsize=8.2)
        ax.set_xticks(STAGE_KEYS, ["Early\n(n=477)", "Near\n(n=190)",
                                   "Tail\n(n=278)"] if k >= 3 else ["Early", "Near", "Tail"])
        ax.set_ylim(ymin, ymax)
        if m == "gauss":
            ax.text(0.02, 0.02, "negative = bound below true wear",
                    transform=ax.transAxes, fontsize=5.8, color="#555555")
        if k % 3 == 0:
            ax.set_ylabel("U − VB (μm)", fontsize=8.8)
    axes[5].axis("off")
    handles = [Line2D([0], [0], marker="o", ls="none", color=TOOL_COLORS[t],
                      label=t, ms=4.5) for t in ("c1", "c4", "c6")]
    handles.append(Line2D([0], [0], marker="D", ls="none", color="black",
                          label="Pooled mean", ms=4.5))
    axes[5].legend(handles=handles, loc="center", frameon=False, ncol=1, fontsize=7.8)
    axes[5].text(0.5, 0.12, "Bars = min–max across tools" + chr(10)
                 + "(not a confidence interval)" + chr(10) + "Shaded = negative margin",
                 ha="center", va="center", fontsize=7.0, transform=axes[5].transAxes)
    fig.suptitle("One-sided upper margin (U − VB) by true wear stage",
                 fontsize=8.5, y=1.02)
    fig.tight_layout()
    save(fig, "fig2_margin_by_stage")


def cost_excess():
    pol = pd.read_csv(PUB / "policies.csv")
    oracle = pol[pol.policy == "oracle"][["L", "test", "cpc"]].rename(
        columns={"cpc": "cpc_oracle"})
    rows = []
    for method in ("gauss", "split", "cvplus", "cqr", "relative"):
        sub = pol[(pol.policy == method) & np.isclose(pol.alpha, 0.10)]
        sub = sub.merge(oracle, on=["L", "test"], how="left")
        rows.append((method, float(((sub.cpc / sub.cpc_oracle) - 1).mean())))
    return dict(rows)


def fig3():
    audit = pd.read_csv(RUN / "audit_summary.csv")
    tail = audit[(np.isclose(audit.alpha, 0.10)) & (audit.limit == 138)
                 & (audit.stage.astype(str) == "2")].set_index("method")["picp"]
    t5 = pd.read_csv(REV / "table5_summary.csv")
    unused = dict(zip(t5.label, t5.mean_unused))
    ce = cost_excess()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4),
                             gridspec_kw={"width_ratios": [1.05, 1.0]})
    ax = axes[0]
    for m in METHODS:
        x = ce[m] * 100
        y = tail[m]
        ax.scatter(x, y, s=48, color=COLORS[m],
                   marker=MARKERS[m], edgecolor="white", lw=0.7, zorder=3)
        ax.annotate(f"{LABELS[m]}\n({x:.0f}%, {y:.3f})", (x, y),
                    textcoords="offset points", xytext=(5, 5), fontsize=6.0)
    ax.scatter(0, 1.0, s=45, marker="P", color="black", zorder=4)
    ax.annotate("Oracle (0%, 1.000)", (0, 1.0), textcoords="offset points",
                xytext=(5, -10), fontsize=6.0)
    ax.axhline(0.90, color="black", ls="--", lw=0.7)
    ax.text(2, 0.905, "nominal 0.90", fontsize=6.0)
    ax.set_xlim(-3, 125)
    ax.set_ylim(0.50, 1.04)
    ax.set_xlabel("Mean cost excess over oracle (%)")
    ax.set_ylabel("Tail PICP at L = 138 μm")
    ax.set_title("(a) Score-level coverage–cost plane", loc="left")


    ax = axes[1]
    order = [
        ("Oracle", "Oracle", 0.38, 0, 0.0),
        ("Fixed interval", "Fixed interval", 1.71, 3, 37.6),
        ("Point prediction", "Point prediction", 1.09, 4, 9.1),
        ("Gaussian (alpha=0.05)", "Gaussian α=0.05", 0.42, 0, 28.8),
        ("Gaussian (alpha=0.10)", "Gaussian α=0.10", 0.41, 1, 23.8),
        ("Relative (alpha=0.10)", "Relative α=0.10", 0.61, 0, 77.6),
        ("Relative (cost-tuned)", "Relative cost-tuned", 0.50, 0, 52.9),
    ]
    ys = np.arange(len(order))
    costs = [x[2] for x in order]
    colors = ["#0072B2" if x[3] == 0 else "#D55E00" for x in order]
    ax.barh(ys, costs, color=colors, height=0.62, alpha=0.88)
    ax.set_yticks(ys, [x[1] for x in order], fontsize=6.4)
    ax.invert_yaxis()
    ax.axvline(0.38, color="black", ls=":", lw=0.7)
    for i, (_, _, c, over, un) in enumerate(order):
        ax.text(c + 0.02, i, f"{c:.2f}  |  {un:.1f} unused"
                + (f"  |  {over} over" if over else ""),
                va="center", fontsize=5.8)
    ax.set_xlim(0, 2.15)
    ax.set_xlabel("Cost per good cut (EUR)")
    ax.set_title("(b) Policy costs (blue = zero exceedance, red = >0)", loc="left")
    fig.tight_layout()
    save(fig, "fig3_coverage_cost")


def fig4():
    d = pd.read_csv(REV / "recalibration_all_cases.csv")
    y = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), sharey=True)
    ax = axes[0]
    for i, r in enumerate(d.itertuples()):
        color = "#D55E00" if r.feasible else "#999999"
        ax.plot([r.rel_cost, r.pro_cost], [i, i], color=color, lw=1.6,
                zorder=2)
        ax.scatter(r.rel_cost, i, marker="o", s=16, color="#0072B2", zorder=3)
        ax.scatter(r.pro_cost, i, marker="D", s=18, color=color, zorder=4)

    ax.set_yticks(y, [f"{r.outer}-{r.limit}" for r in d.itertuples()])
    ax.invert_yaxis()
    ax.set_xlabel("Cost per good cut (EUR)", fontsize=9)
    ax.tick_params(labelsize=8.5)
    ax.set_title("(a) Cost: relative α=0.10 → guarded", loc="left", fontsize=9.5)
    ax = axes[1]
    for i, r in enumerate(d.itertuples()):
        color = "#D55E00" if r.feasible else "#999999"
        ax.plot([r.rel_tail, r.pro_tail], [i, i], color=color, lw=1.6,
                zorder=2)
        ax.scatter(r.rel_tail, i, marker="o", s=16, color="#0072B2", zorder=3)
        ax.scatter(r.pro_tail, i, marker="D", s=18, color=color, zorder=4)
    ax.axvline(0.90, color="black", ls="--", lw=0.7)
    ax.set_xlabel("Tail PICP", fontsize=9)
    ax.tick_params(labelsize=8.5)
    ax.set_title("(b) Tail PICP: relative α=0.10 → guarded", loc="left", fontsize=9.5)
    ax.set_xlim(0.28, 1.02)
    handles = [
        Line2D([0], [0], marker="o", ls="none", color="#0072B2", label="Relative α=0.10"),
        Line2D([0], [0], marker="D", ls="none", color="#D55E00", label="Guarded (feasible)"),
        Line2D([0], [0], marker="D", ls="none", color="#999999", label="Fallback (no change)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.0,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "fig4_negative_recalibration")


def fig5():
    bands = pd.read_csv(PUB / "bands.csv")
    p2b = pd.read_csv(RESULTS / "p2b" / "p2b_predictions.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))

    ax = axes[0]
    labels = ["q05", "mean", "q95"]
    source = [-10.069, 7.199, 22.359]
    target = [8.717, 28.671, 50.237]
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, source, w, color="#56B4E9", label="Source c1+c6")
    ax.bar(x + w / 2, target, w, color="#D55E00", label="Target c4 high")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Residual (μm)")
    ax.set_title("(a) Residual quantiles", loc="left")
    ax.legend(frameon=False, fontsize=6.0)
    ax.annotate("reach gap (+28.0 μm)", xy=(2, 36), xytext=(0.95, 45),
                fontsize=6.0, arrowprops=dict(arrowstyle="->", lw=0.6))

    ax = axes[1]
    q = p2b[(p2b.test_tool == "c4") & (p2b.method == "seg_norm_sym")
            & np.isclose(p2b.alpha, 0.10)].sort_values("cut")
    ax.plot(q.cut, q.y_true, color="black", lw=1.5, label="True VB")
    ax.plot(q.cut, q.upper, color="#D55E00", lw=1.2, label="Upper bound")
    ax.axhline(200, color="grey", ls="--", lw=0.7)
    ax.set_xlabel("Cut")
    ax.set_ylabel("VB (μm)")
    ax.set_title("(b) c4 upper bound vs truth", loc="left")
    ax.legend(frameon=False, fontsize=6.0)

    ax = axes[2]
    b = bands[bands.cutter == "c6"].sort_values("cut")
    tail = b[b.cut >= 170]
    ax.plot(tail.cut, tail.wear, color="black", lw=1.8, label="True VB")
    for m in METHODS:
        ax.plot(tail.cut, tail[f"U_{m}_0.1"], color=COLORS[m],
                lw=1.1, label=LABELS[m], alpha=0.95)
    ax.axhline(138, color="grey", ls="--", lw=0.7)
    ax.set_xlabel("Cut")
    ax.set_ylabel("VB (μm)")
    ax.set_title("(c) c6 tail: U vs true VB", loc="left")
    ax.legend(frameon=False, fontsize=5.3, ncol=2, loc="upper left")
    fig.tight_layout()
    save(fig, "fig5_quantile_reach")


def fig6_residual():
    bands = pd.read_csv(PUB / "bands.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True)
    for ax, mode in zip(axes, ("abs", "rel")):
        for tool in ("c1", "c4", "c6"):
            d = bands[bands.cutter == tool].sort_values("cut")
            stage = np.digitize(d.wear.to_numpy(float) / 138, [0.80, 0.95])
            y = (d.wear - d.pred).to_numpy(float)
            if mode == "rel":
                y = y / np.maximum(d.pred.to_numpy(float), 1.0)
            for s, color in zip((0, 1, 2), ("#56B4E9", "#009E73", "#D55E00")):
                mask = stage == s
                ax.scatter(d.pred.to_numpy(float)[mask] / 138, y[mask],
                           s=3.0, color=color, alpha=0.55, linewidths=0)
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xlabel("Predicted wear / L")
        ax.set_ylabel("y − ŷ (μm)" if mode == "abs" else "(y − ŷ) / ŷ")
        ax.set_title("(a) Signed residual" if mode == "abs" else "(b) Relative residual",
                     loc="left")
    handles = [Line2D([0], [0], marker="o", ls="none", color=c, label=l, ms=4)
               for c, l in zip(("#56B4E9", "#009E73", "#D55E00"),
                               ("Early", "Near", "Tail"))]
    axes[0].legend(handles=handles, frameon=False, fontsize=6.0, loc="upper left")
    fig.tight_layout()
    save(fig, "fig6_residual_distribution")


def fig7():
    d = pd.read_csv(RUN / "audit_summary.csv")
    q = d[(d.limit == 138) & (d.stage.astype(str) == "2")].copy()
    q["nominal"] = 1.0 - q.alpha
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for m in METHODS:
        s = q[q.method == m].sort_values("nominal")
        ax.plot(s.nominal, s.picp, marker=MARKERS[m], color=COLORS[m],
                lw=1.4, ms=5, label=LABELS[m])
    ax.plot([0.78, 0.97], [0.78, 0.97], color="black", lw=0.8, ls="--",
            label="Ideal")
    ax.set_xlabel("Nominal coverage 1 − α")
    ax.set_ylabel("Tail PICP at L = 138 μm")
    ax.set_title("Tail coverage across nominal levels")
    ax.set_xlim(0.78, 0.97)
    ax.set_ylim(0.50, 1.03)
    ax.legend(frameon=False, ncol=2, fontsize=6.5)
    save(fig, "fig7_alpha_robustness")


def fig8():
    d = pd.read_csv(REV / "cost_sensitivity.csv")
    params = ["c_tool", "c_change", "c_def", "c_fail", "c_cut"]
    titles = {"c_tool": "c_tool (EUR)", "c_change": "c_change (EUR)",
              "c_def": "c_def (EUR/cut)", "c_fail": "c_fail (EUR)",
              "c_cut": "c_cut (EUR/cut)"}
    pols = ["Relative (alpha=0.10)", "Relative (retuned alpha)",
            "Gaussian (alpha=0.05)", "Fixed interval (retuned)",
            "Point prediction"]
    plabel = {"Relative (alpha=0.10)": "Relative α=0.10",
              "Relative (retuned alpha)": "Relative (single-α retuned)",
              "Gaussian (alpha=0.05)": "Gaussian α=0.05",
              "Fixed interval (retuned)": "Fixed interval",
              "Point prediction": "Point prediction"}
    pcol = {"Relative (alpha=0.10)": "#0072B2",
            "Relative (retuned alpha)": "#009E73",
            "Gaussian (alpha=0.05)": "#E69F00",
            "Fixed interval (retuned)": "#D55E00",
            "Point prediction": "#7570B3"}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), sharey=True)
    axes = axes.ravel()
    for ax, p in zip(axes, params):
        sub = d[d.param == p]
        for pol in pols:
            x = sub[sub.policy == pol].sort_values("value")
            ax.plot(x.value, x.mean_excess * 100, marker="o", ms=3.2,
                    lw=1.2, color=pcol[pol], label=plabel[pol])
        ax.set_title(titles[p], fontsize=8.2)
        ax.set_xlabel("Parameter value", fontsize=7.8)
        ax.set_yscale("log")
        ax.set_ylim(6, 600)
        ax.axhline(10, color="black", lw=0.6)
    axes[0].set_ylabel("Mean excess over oracle (%)", fontsize=8.2)
    axes[0].set_yticks([10, 20, 50, 100, 200, 400])
    axes[0].set_yticklabels(["10", "20", "50", "100", "200", "400"])
    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, labels, loc="center", frameon=False, fontsize=7.2)
    fig.tight_layout()
    save(fig, "fig8_cost_sensitivity")


if __name__ == "__main__":
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6_residual, fig7, fig8):
        fn()
    print("figures v2 ->", OUT)
