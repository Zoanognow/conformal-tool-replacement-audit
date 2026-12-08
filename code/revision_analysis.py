# -*- coding: utf-8 -*-
"""Revision analyses requested by the SCI review.

Outputs (manuscript/revision_tables):
  table5_per_case.csv / table5_summary.csv
  table4_nk_wilson.csv
  recalibration_all_cases.csv
  cost_sensitivity.csv
  stage_nk.csv
  quantile_reach.csv
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils.renewal_cost import DEFAULT_COST, evaluate_policy, first_cross  # noqa: E402
from utils.stage_conformal import conformal_quantile_upper  # noqa: E402

from config import PUBLIC_RESULTS, STAGE, REVISION, RESULTS, ROOT
PUB = PUBLIC_RESULTS
RUN = STAGE
OUT = REVISION
OUT.mkdir(parents=True, exist_ok=True)

ALPHAS = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
LIMITS = (121, 138, 155)
CUTTERS = ("c1", "c4", "c6")

pol = pd.read_csv(PUB / "policies.csv")
bands = pd.read_csv(PUB / "bands.csv")
cal = pd.read_csv(RUN / "baseline_calibration.csv")
prop = pd.read_csv(RUN / "proposed_bounds.csv")
sel = pd.read_csv(RUN / "proposed_selection.csv")
audit = pd.read_csv(RUN / "audit_long.csv")


def oracle_table(cost: dict | None = None) -> pd.DataFrame:
    cost = DEFAULT_COST if cost is None else cost
    rows = []
    for L in LIMITS:
        for t in CUTTERS:
            y = bands[bands.cutter == t].sort_values("cut")["wear"].to_numpy(float)
            tau = first_cross(y, L)
            r = evaluate_policy(y, None if tau is None else tau - 1, L, cost)
            rows.append(dict(L=L, test=t, oracle_cpc=r["cpc"]))
    return pd.DataFrame(rows)


def table5() -> None:
    orc = oracle_table()
    specs = [
        ("Fixed interval", pol.policy == "fixed_interval", None),
        ("Point prediction", pol.policy == "point", None),
        ("Gaussian (alpha=0.05)", (pol.policy == "gauss") & np.isclose(pol.alpha, 0.05), 0.05),
        ("Gaussian (alpha=0.10)", (pol.policy == "gauss") & np.isclose(pol.alpha, 0.10), 0.10),
        ("Relative (alpha=0.10)", (pol.policy == "relative") & np.isclose(pol.alpha, 0.10), 0.10),
        ("Relative (cost-tuned)", pol.policy == "relative_tuned", None),
    ]
    parts, summ = [], []
    for label, mask, a in specs:
        sub = pol[mask].merge(orc, on=["L", "test"], how="left")
        sub["label"] = label
        sub["excess"] = sub.cpc / sub.oracle_cpc - 1.0
        parts.append(sub[["label", "L", "test", "alpha", "cpc", "oracle_cpc", "excess",
                          "overrun", "unused"]])
        e = sub.excess.to_numpy(float)
        summ.append(dict(label=label, mean=float(np.mean(e)), median=float(np.median(e)),
                         q05=float(np.quantile(e, 0.05)), q95=float(np.quantile(e, 0.95)),
                         min=float(np.min(e)), max=float(np.max(e)),
                         mean_cpc=float(sub.cpc.mean()),
                         ratio_of_means=float(sub.cpc.mean() / sub.oracle_cpc.mean() - 1.0),
                         overruns=int(sub.overrun.sum()),
                         mean_unused=float(sub.unused.mean())))
    pd.concat(parts, ignore_index=True).to_csv(OUT / "table5_per_case.csv", index=False,
                                               encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(OUT / "table5_summary.csv", index=False, encoding="utf-8-sig")
    print("Table 5 summary")
    print(pd.DataFrame(summ).to_string(index=False))


def table4() -> None:
    q = audit[(audit.scope == "true") & (audit.limit == 138)
              & np.isclose(audit.alpha, 0.10) & (audit.stage.astype(str) == "2")]
    q = q.copy()
    q["stage_label"] = "tail"
    q[["method", "cutter", "stage_label", "n", "k", "picp", "wilson_lo",
       "wilson_hi"]].to_csv(OUT / "table4_nk_wilson.csv", index=False,
                            encoding="utf-8-sig")
    print("\nTable 4 n/k/Wilson")
    print(q[["method", "cutter", "n", "k", "picp", "wilson_lo",
             "wilson_hi"]].to_string(index=False))


def stage_nk() -> None:
    q = audit[(audit.scope == "true") & (audit.limit == 138)
              & np.isclose(audit.alpha, 0.10) & (audit.method == "relative")]
    q = q[q.stage.astype(str).isin(["0", "1", "2"])].copy()
    q["stage_label"] = q.stage.astype(int).map({0: "early", 1: "near", 2: "tail"})
    q[["cutter", "stage_label", "n", "k", "picp"]].to_csv(
        OUT / "stage_nk.csv", index=False, encoding="utf-8-sig")
    print("\nPer-tool stage n/k")
    print(q[["cutter", "stage_label", "n", "k", "picp"]].to_string(index=False))


def recalibration() -> None:
    rows = []
    for outer in CUTTERS:
        b = bands[bands.cutter == outer].sort_values("cut")
        y = b["wear"].to_numpy(float)
        rel = b["U_relative_0.1"].to_numpy(float)
        for L in LIMITS:
            s = sel[(sel.outer == outer) & (sel.limit == L)].iloc[0]
            p = prop[(prop.cutter == outer) & (prop.limit == L)].sort_values("cut")
            pro = p["upper"].to_numpy(float)
            rel_r = evaluate_policy(y, first_cross(rel, L), L, DEFAULT_COST)
            pro_r = evaluate_policy(y, first_cross(pro, L), L, DEFAULT_COST)
            tail = y / L >= 0.95
            rows.append(dict(
                case=f"{outer}-{L}", outer=outer, limit=L,
                method=s["method"], feasible=bool(s["feasible"]),
                fallback=bool(s["fallback_relative"]),
                lam=s["lam"], alpha_early=s["alpha_early"],
                alpha_near=s["alpha_near"], alpha_tail=s["alpha_tail"],
                mean_stage_min=s["mean_stage_min"], mean_tail=s["mean_tail"],
                met_guard=bool(s["met_guard"]),
                rel_cost=rel_r["cpc"], pro_cost=pro_r["cpc"],
                rel_unused=rel_r["unused"], pro_unused=pro_r["unused"],
                rel_tail=float(np.mean(y[tail] <= rel[tail])),
                pro_tail=float(np.mean(y[tail] <= pro[tail])),
                rel_overrun=rel_r["overrun"], pro_overrun=pro_r["overrun"],
                delta_cost_pct=(pro_r["cpc"] / rel_r["cpc"] - 1.0) * 100.0,
            ))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "recalibration_all_cases.csv", index=False, encoding="utf-8-sig")
    print("\nRecalibration all cases")
    print(d.to_string(index=False))


def trigger_from_pol(policy: str, alpha, L: int, test: str):
    q = pol[(pol.policy == policy) & (pol.L == L) & (pol.test == test)]
    if alpha is None:
        q = q[q.alpha.isna()]
    else:
        q = q[np.isclose(q.alpha, alpha)]
    if q.empty:
        raise ValueError((policy, alpha, L, test))
    return int(q.iloc[0]["replace_after"]) - 1


def retune_fixed(outer: str, L: int, cost: dict) -> int:
    inner = [c for c in CUTTERS if c != outer]
    grid = np.arange(20, 316, 5)
    scores = []
    for N in grid:
        vals = [evaluate_policy(
            bands[bands.cutter == c].sort_values("cut")["wear"].to_numpy(float),
            int(N) - 1, L, cost)["cpc"] for c in inner]
        scores.append(float(np.mean(vals)))
    return int(grid[int(np.argmin(scores))]) - 1


def relative_bound(outer: str, alpha: float) -> np.ndarray:
    """Finite-sample relative upper bound for one outer tool, using both calibration tools."""
    if f"U_relative_{alpha:g}" in bands.columns:
        b = bands[bands.cutter == outer].sort_values("cut")
        return b[f"U_relative_{alpha:g}"].to_numpy(float)
    sub = cal[cal.outer_test == outer]
    q = conformal_quantile_upper(sub["rel_resid"].to_numpy(float), alpha)
    b = bands[bands.cutter == outer].sort_values("cut")
    return b["pred"].to_numpy(float) * (1.0 + q)


def retune_relative(outer: str, L: int, cost: dict) -> float:
    sub = cal[cal.outer_test == outer]
    tools = sorted(sub.cal_tool.unique())
    best = None
    for a in ALPHAS:
        vals = []
        for k in tools:
            src = [t for t in tools if t != k][0]
            q = conformal_quantile_upper(
                sub[sub.cal_tool == src]["rel_resid"].to_numpy(float), a)
            dk = sub[sub.cal_tool == k].sort_values("cut")
            u = dk["pred"].to_numpy(float) * (1.0 + q)
            vals.append(evaluate_policy(dk["y_true"].to_numpy(float),
                                        first_cross(u, L), L, cost)["cpc"])
        mc = float(np.mean(vals))
        if best is None or mc < best[0]:
            best = (mc, a)
    return float(best[1])


def cost_sensitivity() -> None:
    settings = []
    for v in (22.5, 45.0, 90.0):
        c = dict(DEFAULT_COST); c["tool"] = v
        settings.append(("c_tool", v, c))
    for v in (10.0, 20.0, 40.0):
        c = dict(DEFAULT_COST); c["change"] = v
        settings.append(("c_change", v, c))
    for v in (4.0, 8.0, 16.0):
        c = dict(DEFAULT_COST); c["defect"] = v
        settings.append(("c_def", v, c))
    for v in (200.0, 400.0, 800.0):
        c = dict(DEFAULT_COST); c["fail"] = v
        settings.append(("c_fail", v, c))
    for v in (0.05, 0.10, 0.20):
        c = dict(DEFAULT_COST); c["cut"] = v
        settings.append(("c_cut", v, c))

    rows = []
    for param, value, cost in settings:
        orc = oracle_table(cost)
        cases = [(L, t) for L in LIMITS for t in CUTTERS]
        for label in ("Fixed interval (retuned)", "Point prediction",
                      "Gaussian (alpha=0.05)", "Gaussian (alpha=0.10)",
                      "Relative (retuned alpha)", "Relative (alpha=0.10)"):
            cpc, over, un = [], [], []
            for L, t in cases:
                y = bands[bands.cutter == t].sort_values("cut")["wear"].to_numpy(float)
                if label.startswith("Fixed"):
                    trig = retune_fixed(t, L, cost)
                elif label.startswith("Point"):
                    trig = trigger_from_pol("point", None, L, t)
                elif label == "Gaussian (alpha=0.05)":
                    trig = trigger_from_pol("gauss", 0.05, L, t)
                elif label == "Gaussian (alpha=0.10)":
                    trig = trigger_from_pol("gauss", 0.10, L, t)
                elif label.startswith("Relative (retuned"):
                    a = retune_relative(t, L, cost)
                    u = relative_bound(t, a)
                    trig = first_cross(u, L)
                else:
                    u = bands[bands.cutter == t].sort_values("cut")[
                        "U_relative_0.1"].to_numpy(float)
                    trig = first_cross(u, L)
                r = evaluate_policy(y, trig, L, cost)
                cpc.append(r["cpc"]); over.append(r["overrun"]); un.append(r["unused"])
            orc_map = {(r.L, r.test): r.oracle_cpc for r in orc.itertuples()}
            exc = np.array([cpc[i] / orc_map[cases[i]] - 1.0 for i in range(len(cases))])
            rows.append(dict(param=param, value=value, policy=label,
                             mean_excess=float(exc.mean()),
                             median_excess=float(np.median(exc)),
                             mean_cpc=float(np.mean(cpc)),
                             overruns=int(np.sum(over)),
                             mean_unused=float(np.mean(un))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "cost_sensitivity.csv", index=False, encoding="utf-8-sig")
    print("\nCost sensitivity")
    print(d.to_string(index=False))


def quantile_reach() -> None:
    d = pd.read_csv(RESULTS / "p2b" / "p2b_bias_decomposition.csv")
    q = d[(d.tool == "c4") & (d.segment == "high") & (d.method == "split")
          & np.isclose(d.alpha, 0.10)]
    q = q.copy()
    q.to_csv(OUT / "quantile_reach.csv", index=False, encoding="utf-8-sig")
    print("\nQuantile reach c4 high")
    print(q.to_string(index=False))


def hashes() -> None:
    files = [
        "code/utils/stage_conformal.py", "code/step7_stage_calibration.py",
        "code/step7_audit.py", "code/utils/stage_audit.py",
        "code/utils/renewal_cost.py", "code/config.py",
        "results/p2b/p2b_config_frozen.json",
    ]
    lines = ["# Frozen analysis protocol (revision)", ""]
    for rel in files:
        p = ROOT / rel
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"- `{rel}`: `{h}`")
    (OUT / "file_hashes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nHashes written")


if __name__ == "__main__":
    table5()
    table4()
    stage_nk()
    recalibration()
    cost_sensitivity()
    quantile_reach()
    hashes()
