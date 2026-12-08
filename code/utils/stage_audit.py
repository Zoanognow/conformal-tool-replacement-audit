# -*- coding: utf-8 -*-
"""Wear-stage conditional coverage audit and block bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wilson_interval(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
            / denom)
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def coverage_by_stage(df: pd.DataFrame, stage_col: str = "true_stage",
                      y_col: str = "y_true", upper_col: str = "upper"):
    rows = []
    for stage, g in df.groupby(stage_col, sort=True):
        y = g[y_col].to_numpy(float)
        u = g[upper_col].to_numpy(float)
        covered = y <= u
        k = int(covered.sum())
        n = int(len(g))
        lo, hi = wilson_interval(k, n)
        rows.append({
            "stage": int(stage), "n": n, "k": k,
            "picp": float(k / n) if n else float("nan"),
            "wilson_lo": lo, "wilson_hi": hi,
            "margin_mean": float(np.mean(u - y)) if n else float("nan"),
            "margin_covered": (float(np.mean((u - y)[covered]))
                               if k else float("nan")),
        })
    return pd.DataFrame(rows)


def moving_block_indices(n: int, block_len: int, rng: np.random.Generator):
    if block_len < 1 or block_len > n:
        raise ValueError("block_len must be in [1, n]")
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=n_blocks)
    return np.concatenate([np.arange(s, s + block_len) for s in starts])[:n]


def block_bootstrap_ci(values, stat=np.mean, block_len: int = 10,
                       n_boot: int = 2000, seed: int = 42,
                       level: float = 0.95):
    arr = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = moving_block_indices(len(arr), block_len, rng)
        boots[b] = stat(arr[idx])
    alpha = (1.0 - level) / 2.0
    return (float(np.quantile(boots, alpha)),
            float(np.quantile(boots, 1.0 - alpha)))
