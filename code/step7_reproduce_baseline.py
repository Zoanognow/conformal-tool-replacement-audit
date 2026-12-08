# -*- coding: utf-8 -*-
"""Reproduce Raszka et al. headline numbers from the public result files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import PUBLIC_RESULTS, STAGE

DEFAULT_RESULTS_DIR = PUBLIC_RESULTS
OUT = STAGE / "reports"


def reproduce(results_dir: Path) -> dict:
    cov = pd.read_csv(results_dir / "coverage.csv")
    pol = pd.read_csv(results_dir / "policies.csv")

    rel = cov[(cov.method == "relative") & np.isclose(cov.alpha, 0.10)]
    rel_cov = float(rel["coverage"].mean())

    oracle = pol[pol.policy == "oracle"][["L", "test", "cpc"]]
    oracle = oracle.rename(columns={"cpc": "cpc_oracle"})
    tuned = pol[pol.policy == "relative_tuned"].merge(
        oracle, on=["L", "test"], how="left", validate="one_to_one")

    if not tuned["cpc_oracle"].notna().all():
        raise ValueError("relative_tuned cases are missing an oracle match")
    if len(tuned) != 9:
        raise ValueError(f"expected 9 (L, test) cases, found {len(tuned)}")

    excess = float(((tuned["cpc"] / tuned["cpc_oracle"]) - 1.0).mean())
    unused = float(tuned["unused"].mean())

    return {
        "relative_coverage_090": rel_cov,
        "relative_cost_excess": excess,
        "relative_unused": unused,
        "n_cases": int(len(tuned)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = reproduce(DEFAULT_RESULTS_DIR)
    lines = [
        "# Public baseline reproduction",
        "",
        f"- source: `{DEFAULT_RESULTS_DIR}`",
        f"- relative CP coverage at 1-alpha=0.90: {out['relative_coverage_090']:.4f} (paper 0.99)",
        f"- mean cost excess over oracle: {out['relative_cost_excess']:.4f} (paper 0.25)",
        f"- mean unused life (cuts): {out['relative_unused']:.1f} (paper 52.9)",
        f"- cases: {out['n_cases']} (paper 9)",
        "",
        "## Aggregation",
        "",
        "- coverage: mean over the 3 test tools at alpha=0.10.",
        "- cost excess and unused: per-case mean over the 9 (L, test) cases.",
        "- cost-excess rule: mean of per-case ratios `(cpc / cpc_oracle - 1)`, not a ratio of means.",
    ]
    (OUT / "baseline_reproduction.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
