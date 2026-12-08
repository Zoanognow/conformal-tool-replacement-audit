# -*- coding: utf-8 -*-
"""Wear-stage conditional relative conformal bounds."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from utils.renewal_cost import evaluate_policy, first_cross

STAGE_EDGES = (0.80, 0.95)
STAGE_LABELS = ("early", "near", "tail")


def wear_stage(values, limit: float, edges=STAGE_EDGES) -> np.ndarray:
    if limit <= 0:
        raise ValueError("limit must be positive")
    ratio = np.asarray(values, float) / float(limit)
    return np.digitize(ratio, np.asarray(edges, float))


def conformal_quantile_upper(scores, alpha: float) -> float:
    s = np.asarray(scores, float)
    n = len(s)
    if n == 0:
        raise ValueError("empty calibration scores")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(s)[k - 1])


def shrink_quantile(q_global: float, q_stage: float, lam: float) -> float:
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    if lam == 0.0:
        return float(q_global)
    if not np.isfinite(q_global) or not np.isfinite(q_stage):
        return float("inf")
    return float((1.0 - lam) * q_global + lam * q_stage)


def stage_quantiles_multi(cal: pd.DataFrame, limit: float, alphas,
                          stage_col: str = "pred",
                          score_col: str = "rel_resid",
                          edges=STAGE_EDGES, min_n: int = 30):
    """Return (q_global_by_stage, q_stage_by_stage, fallback_count).

    A stage quantile is only finite when the stage has at least
    ``ceil(1/alpha) - 1`` observations, so the effective minimum sample
    size is ``max(min_n, ceil(1/alpha) - 1)``; otherwise the stage falls
    back to the global quantile for that stage's alpha.
    """
    n_stages = len(edges) + 1
    if len(alphas) != n_stages:
        raise ValueError("alphas length must equal len(edges)+1")
    g = wear_stage(cal[stage_col].to_numpy(float), limit, edges)
    score = cal[score_col].to_numpy(float)
    qg, qs, fallback = {}, {}, 0
    for s in range(n_stages):
        qg[s] = conformal_quantile_upper(score, alpha=alphas[s])
        vals = score[g == s]
        required = max(int(min_n), int(np.ceil(1.0 / alphas[s])) - 1)
        if len(vals) >= required:
            qs[s] = conformal_quantile_upper(vals, alpha=alphas[s])
        else:
            qs[s] = qg[s]
            fallback += 1
    return qg, qs, fallback


def upper_bounds_multi(pred, limit: float, q_global, q_stage, lam: float,
                       edges=STAGE_EDGES, floor_zero: bool = True,
                       monotone: bool = True):
    """Relative-score bounds. Assumes ``pred`` is in chronological cut
    order: the ``cummax`` used when ``monotone=True`` is only valid then."""
    p = np.asarray(pred, float)
    g = wear_stage(p, limit, edges)
    q = np.array([
        shrink_quantile(q_global[int(s)], q_stage[int(s)], lam)
        for s in g
    ])
    if floor_zero:
        q = np.maximum(q, 0.0)
    u = p * (1.0 + q)
    return np.maximum.accumulate(u) if monotone else u


def upper_bounds_abs(pred, limit: float, q_global, q_stage, lam: float,
                     edges=STAGE_EDGES, floor_zero: bool = True,
                     monotone: bool = True):
    """Absolute-score variant: U = pred + q. Assumes ``pred`` is in
    chronological cut order: the ``cummax`` used when ``monotone=True`` is
    only valid then."""
    p = np.asarray(pred, float)
    g = wear_stage(p, limit, edges)
    q = np.array([
        shrink_quantile(q_global[int(s)], q_stage[int(s)], lam)
        for s in g
    ])
    if floor_zero:
        q = np.maximum(q, 0.0)
    u = p + q
    return np.maximum.accumulate(u) if monotone else u


def select_one_se(feasible, one_se: bool = True):
    """Choose the lowest-cost candidate, or the highest-coverage candidate
    within one SE of the best cost (coverage is a safety tie-break)."""
    best = min(feasible, key=lambda f: f["mean_cost"])
    if not one_se:
        return dict(best)
    pool = [f for f in feasible
            if f["mean_cost"] <= best["mean_cost"] + best["se"]]
    return dict(max(pool, key=lambda f: (
        f.get("mean_tail", f.get("min_tail", 0.0)),
        f.get("mean_stage_min", f.get("min_cov", 0.0)),
        sum(f["alphas"]), -f["lam"])))


def choose_stage_alphas(cal: pd.DataFrame, limit: float, cost: dict,
                        alpha_grid=(0.01, 0.02, 0.05, 0.10, 0.20, 0.30),
                        lam_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
                        min_n: int = 30, target: float = 0.90,
                        stage_floor: float = 0.80, one_se: bool = True):
    """Decision-directed inner selection over stage alphas and shrinkage.

    A candidate must pass a mean stage-coverage guard to be selectable:
    for each true stage, PICP is averaged across the two leave-one-out
    inner test tools (the stage mean is NaN unless both tools have points
    in that stage). ``mean_stage_min`` is the minimum of the three stage
    means and ``mean_tail`` the tail-stage mean; the guard requires
    ``mean_stage_min >= stage_floor`` and ``mean_tail >= target``.

    Among guarded candidates selection is cost-driven: within one
    standard error of the lowest inner cost, the candidate with the
    highest mean tail coverage (then mean stage minimum) wins. The inner
    selection uses strict leave-one-inner-tool-out scoring; the final
    Task 8 application instead pools both inner tools into one
    calibration set. This difference is intentional.

    ``min_cov``/``min_tail``/``met_gate`` are retained as per-tool
    diagnostics (old strict gate) and never filter. ``feasible=False`` now
    means no candidate met the guard or the grid was empty; Task 8 should
    fall back to relative CP in that case. ``feasible=True`` means a
    guarded candidate was selected. Test-tool success gates for Task 11
    are unchanged.
    """
    tools = sorted(cal["cal_tool"].unique())
    if len(tools) != 2:
        raise ValueError("expected exactly two inner calibration tools")
    feasible = []
    for lam in lam_grid:
        for alphas in product(alpha_grid, repeat=3):
            per_tool_cost, per_tool_tail, per_tool_cov = [], [], []
            per_tool_stage = []
            for k in tools:
                src = [t for t in tools if t != k][0]
                c_src = cal[cal.cal_tool == src]
                c_k = cal[cal.cal_tool == k]
                qg, qs, _ = stage_quantiles_multi(
                    c_src, limit, alphas, min_n=min_n)
                u = upper_bounds_multi(c_k["pred"].to_numpy(float),
                                       limit, qg, qs, lam)
                trig = first_cross(u, limit)
                r = evaluate_policy(c_k["y_true"].to_numpy(float),
                                    trig, limit, cost)
                per_tool_cost.append(r["cpc"])
                covered = c_k["y_true"].to_numpy(float) <= u
                per_tool_cov.append(float(covered.mean()))
                true_stage = wear_stage(c_k["y_true"].to_numpy(float),
                                        limit)
                stage_cov = []
                for s in range(len(STAGE_LABELS)):
                    mask = true_stage == s
                    stage_cov.append(
                        float(covered[mask].mean()) if mask.any()
                        else float("nan"))
                per_tool_stage.append(stage_cov)
                tail = true_stage == 2
                per_tool_tail.append(
                    float(covered[tail].mean()) if tail.any() else float("nan"))
            mean_cost = float(np.mean(per_tool_cost))
            se = (float(np.std(per_tool_cost, ddof=1) / np.sqrt(len(per_tool_cost)))
                  if len(per_tool_cost) > 1 else 0.0)
            min_cov = float(np.nanmin(per_tool_cov))
            valid_tail = [x for x in per_tool_tail if not np.isnan(x)]
            if len(valid_tail) < len(per_tool_tail):
                min_tail = 0.0
            else:
                min_tail = min(valid_tail) if valid_tail else 0.0
            stage_means = []
            for s in range(len(STAGE_LABELS)):
                vals_s = [st[s] for st in per_tool_stage]
                if any(np.isnan(x) for x in vals_s):
                    stage_means.append(float("nan"))
                else:
                    stage_means.append(float(np.mean(vals_s)))
            mean_cov = float(np.mean(per_tool_cov))
            mean_tail = stage_means[2]
            mean_stage_min = (float(min(stage_means))
                              if not any(np.isnan(x) for x in stage_means)
                              else float("nan"))
            met_guard = bool(
                not np.isnan(mean_stage_min)
                and mean_stage_min >= stage_floor
                and mean_tail >= target)
            feasible.append(dict(
                lam=float(lam), alphas=tuple(float(a) for a in alphas),
                mean_cost=mean_cost, se=se,
                min_cov=min_cov, min_tail=min_tail,
                mean_cov=mean_cov, mean_tail=mean_tail,
                mean_stage_min=mean_stage_min,
                met_gate=bool(min_cov >= target and min_tail >= target),
                met_guard=met_guard,
            ))
    fallback = dict(feasible=False, lam=0.0,
                    alphas=(0.10, 0.10, 0.10),
                    mean_cost=float("nan"), mean_cov=float("nan"),
                    mean_tail=float("nan"), mean_stage_min=float("nan"),
                    min_cov=float("nan"), min_tail=float("nan"))
    if not feasible:
        return dict(fallback)
    guarded = [c for c in feasible if c["met_guard"]]
    if not guarded:
        return dict(fallback)
    chosen = select_one_se(guarded, one_se=one_se)
    chosen["feasible"] = True
    return chosen
