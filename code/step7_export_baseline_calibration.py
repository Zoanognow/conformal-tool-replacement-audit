# -*- coding: utf-8 -*-
"""Export public-ensemble calibration residuals for each outer test tool."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import PUBLIC, STAGE
from vendor.raszka_analysis import CUTTERS, Data, calibration_records, load

DATA = PUBLIC / "data/features_PHM2010_c1c4c6.csv"
OUT = STAGE
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    if not DATA.exists():
        raise FileNotFoundError(f"public feature table not found: {DATA}")
    D = Data()
    D.d, D.X, D.Z = load(str(DATA))
    D.y = D.d["wear"].to_numpy()
    frames = [calibration_records(D, t) for t in CUTTERS]
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / "baseline_calibration.csv", index=False,
               encoding="utf-8-sig")
    print(out.groupby(["outer_test", "cal_tool"]).size())


if __name__ == "__main__":
    main()
