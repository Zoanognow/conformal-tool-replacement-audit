# -*- coding: utf-8 -*-
"""Paths for the conformal tool-replacement audit release.

Raw PHM 2010 data and the public Raszka et al. Zenodo package are not
redistributed here. Download them and point the environment variables below
at the extracted directories if you want to rerun the calibration scripts.
The precomputed result tables in ``results/`` are sufficient to rebuild the
manuscript tables and figures.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("PHM_DATA_DIR", ROOT / "data"))
PUBLIC = Path(os.environ.get("PUBLIC_BASELINE_DIR", DATA / "zenodo_23543552"))
PUBLIC_RESULTS = PUBLIC / "results"
RAW = Path(os.environ.get("PHM_RAW_DIR", DATA / "phm2010"))

RESULTS = ROOT / "results"
STAGE = RESULTS / "stage_conformal"
REVISION = RESULTS / "revision_tables"
FIGURES = ROOT / "figures"
REPORTS = RESULTS / "reports"

for _p in (RESULTS, STAGE, REVISION, FIGURES, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

# PHM 2010 constants used by the audit.
TRAIN_TOOLS = ["c1", "c4", "c6"]
LIMITS = (121, 138, 155)
RANDOM_STATE = 42
