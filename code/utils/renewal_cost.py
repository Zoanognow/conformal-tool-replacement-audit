# -*- coding: utf-8 -*-
"""Renewal-reward tool-replacement cost (port of Raszka et al. analysis.py)."""
from __future__ import annotations

import numpy as np

DEFAULT_COST = dict(tool=45.0, change=20.0, fail=400.0,
                    defect=8.0, cut=0.10)


def first_cross(values, limit: float):
    idx = np.flatnonzero(np.asarray(values, float) >= float(limit))
    return int(idx[0]) if idx.size else None


def evaluate_policy(y_true, trigger, limit: float, cost: dict) -> dict:
    """Evaluate one replacement policy under the renewal-reward cost model.

    `trigger` is the 0-based index of the last cut executed with the tool
    (`None` = the tool is used to the end). A true-wear crossing on that very
    cut counts as an overrun, because the decision is taken after the cut.

    Returned `tau` and `replace_after` are 1-based cut counts; use
    `first_cross` directly for the 0-based crossing index.
    """
    y_true = np.asarray(y_true, float)
    n = len(y_true)
    tau = first_cross(y_true, limit)
    last = n - 1 if trigger is None else int(trigger)
    overrun = tau is not None and last >= tau
    good = tau if overrun else last + 1
    defect = (last - tau + 1) if overrun else 0
    C = cost["tool"] + cost["change"] + cost["cut"] * (last + 1)
    if overrun:
        C += cost["fail"] + cost["defect"] * defect
    unused = (tau - 1 - last) if (tau is not None and not overrun) else 0
    return dict(cost=float(C), good=int(good),
                cpc=float(C / max(good, 1)), overrun=int(overrun),
                defects=int(defect), unused=int(max(unused, 0)),
                replace_after=int(last + 1),
                tau=(tau + 1) if tau is not None else np.nan)
