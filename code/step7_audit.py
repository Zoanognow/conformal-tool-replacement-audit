# -*- coding: utf-8 -*-
"""Conditional coverage audit of public conformal bands and local pipelines."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import PUBLIC_RESULTS, STAGE
from utils.stage_audit import coverage_by_stage
from utils.stage_conformal import wear_stage

DATA = PUBLIC_RESULTS
OUT = STAGE
OUT.mkdir(parents=True, exist_ok=True)
LIMITS = (121, 138, 155)


def load_bands_long(path: Path) -> pd.DataFrame:
    b = pd.read_csv(path)
    rows = []
    for col in b.columns:
        if not col.startswith("U_"):
            continue
        method, alpha = col[2:].rsplit("_", 1)
        rows.append(pd.DataFrame({
            "cutter": b["cutter"], "cut": b["cut"],
            "wear": b["wear"], "pred": b["pred"],
            "method": method, "alpha": float(alpha), "upper": b[col],
        }))
    return pd.concat(rows, ignore_index=True)


def audit_frame(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    df = df.copy()
    df["true_stage"] = wear_stage(df["wear"], limit)
    df["pred_stage"] = wear_stage(df["pred"], limit)
    out = []
    for scope, stage_col in (("marginal", None),
                             ("true", "true_stage"),
                             ("pred", "pred_stage")):
        if stage_col is None:
            g = df.assign(stage=0)
            tab = coverage_by_stage(g, stage_col="stage", y_col="wear")
            tab["stage"] = "all"
        else:
            tab = coverage_by_stage(df, stage_col=stage_col, y_col="wear")
        tab["scope"] = scope
        out.append(tab)
    return pd.concat(out, ignore_index=True)


def summarise(audit: pd.DataFrame) -> pd.DataFrame:
    true = audit[audit.scope == "true"].copy()
    true["margin_sum"] = true["margin_mean"] * true["n"]
    out = (true.groupby(["method", "alpha", "limit", "stage"],
                        as_index=False)
           .agg(n=("n", "sum"), k=("k", "sum"),
                margin_sum=("margin_sum", "sum"),
                picp_macro=("picp", "mean"),
                margin_macro=("margin_mean", "mean")))
    out["picp"] = out["k"] / out["n"]
    out["margin_mean"] = out["margin_sum"] / out["n"]
    return out.drop(columns=["margin_sum"])


def main() -> None:
    long = load_bands_long(DATA / "bands.csv")
    parts = []
    for (method, alpha, cutter), g in long.groupby(
            ["method", "alpha", "cutter"], sort=False):
        for L in LIMITS:
            tab = audit_frame(g, L)
            tab["method"] = method
            tab["alpha"] = alpha
            tab["cutter"] = cutter
            tab["limit"] = L
            parts.append(tab)
    audit = pd.concat(parts, ignore_index=True)
    audit.to_csv(OUT / "audit_long.csv", index=False, encoding="utf-8-sig")

    summary = summarise(audit)
    summary.to_csv(OUT / "audit_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
