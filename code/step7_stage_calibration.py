# -*- coding: utf-8 -*-
"""Apply stage-conditional calibration to the public ensemble with a
relative-CP fallback for infeasible (outer, limit) cases."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import PUBLIC_RESULTS, STAGE
from utils.renewal_cost import DEFAULT_COST
from utils.stage_conformal import (choose_stage_alphas,
                                   stage_quantiles_multi,
                                   upper_bounds_multi)

DATA = PUBLIC_RESULTS
OUT = STAGE
OUT.mkdir(parents=True, exist_ok=True)
LIMITS = (121, 138, 155)


def apply_to_outer(cal, test, limit: int, cost: dict | None = None,
                   fallback_upper=None) -> pd.DataFrame:
    """Apply guarded stage calibration, or the relative-CP fallback.

    Precondition: ``test`` must be sorted by ``cut`` because the stage
    bounds (and the fallback, see below) are made monotone with
    ``np.maximum.accumulate``. ``cal`` must contain exactly the two inner
    calibration tools; the outer test tool's labels are never read here.

    Where the mean guard selects a candidate (``feasible=True``) bounds
    come from ``stage_quantiles_multi``/``upper_bounds_multi`` and
    ``method="stage"``. Otherwise ``fallback_upper`` (the public relative
    CP bound at alpha 0.1) is used, ``method="relative_cp"``, and the
    lam/alpha columns are left NaN rather than placeholders. The fallback
    bound is also accumulated with ``np.maximum.accumulate`` so it is
    monotone even if the supplied public bands are not. A missing
    ``fallback_upper`` on the infeasible path raises ``ValueError``.
    """
    cost = DEFAULT_COST if cost is None else cost
    sel = choose_stage_alphas(cal, limit, cost)
    out = test.copy()
    feasible = bool(sel["feasible"])
    out["limit"] = int(limit)
    out["feasible"] = feasible
    out["fallback_relative"] = not feasible
    out["method"] = "stage" if feasible else "relative_cp"
    out["mean_cov"] = sel.get("mean_cov", np.nan)
    out["mean_tail"] = sel.get("mean_tail", np.nan)
    out["mean_stage_min"] = sel.get("mean_stage_min", np.nan)
    out["met_guard"] = bool(sel.get("met_guard", False))
    if feasible:
        out["lam"] = sel["lam"]
        alphas = sel["alphas"]
        out["alpha_early"] = alphas[0]
        out["alpha_near"] = alphas[1]
        out["alpha_tail"] = alphas[2]
        qg, qs, fb = stage_quantiles_multi(cal, limit, alphas)
        out["upper"] = upper_bounds_multi(
            test["pred"].to_numpy(float), limit, qg, qs, sel["lam"])
        out["fallback_bins"] = int(fb)
    else:
        out["lam"] = np.nan
        out["alpha_early"] = np.nan
        out["alpha_near"] = np.nan
        out["alpha_tail"] = np.nan
        if fallback_upper is None:
            raise ValueError("infeasible case requires fallback_upper")
        out["upper"] = np.maximum.accumulate(
            np.asarray(fallback_upper, float))
        out["fallback_bins"] = np.nan
    return out


def main() -> None:
    cal_all = pd.read_csv(OUT / "baseline_calibration.csv")
    bands = pd.read_csv(DATA / "bands.csv")
    frames, selections = [], []
    for outer in sorted(bands["cutter"].unique()):
        cal = cal_all[cal_all.outer_test == outer]
        test = bands[bands.cutter == outer].sort_values("cut")[
            ["cutter", "cut", "wear", "pred", "U_relative_0.1"]]
        for L in LIMITS:
            out = apply_to_outer(
                cal, test, L, DEFAULT_COST,
                fallback_upper=test["U_relative_0.1"].to_numpy(float))
            frames.append(out)
            selections.append({
                "outer": outer, "limit": L,
                "method": out["method"].iloc[0],
                "feasible": bool(out["feasible"].iloc[0]),
                "fallback_relative": bool(out["fallback_relative"].iloc[0]),
                "lam": out["lam"].iloc[0],
                "alpha_early": out["alpha_early"].iloc[0],
                "alpha_near": out["alpha_near"].iloc[0],
                "alpha_tail": out["alpha_tail"].iloc[0],
                "mean_cov": out["mean_cov"].iloc[0],
                "mean_tail": out["mean_tail"].iloc[0],
                "mean_stage_min": out["mean_stage_min"].iloc[0],
                "met_guard": bool(out["met_guard"].iloc[0]),
                "fallback_bins": out["fallback_bins"].iloc[0],
            })
    pd.concat(frames, ignore_index=True).to_csv(
        OUT / "proposed_bounds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selections).to_csv(
        OUT / "proposed_selection.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(selections).to_string(index=False))


if __name__ == "__main__":
    main()
