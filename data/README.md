# Data acquisition

Raw signals are not redistributed in this release.

## 1. PHM 2010 Data Challenge

Download the PHM 2010 milling data from the PHM Society Data Challenge and
place the labelled tools under `data/phm2010/`:

```text
data/phm2010/
├─ c1/
│  ├─ c1/c_1_001.csv ...
│  └─ c1_wear.csv
├─ c4/
└─ c6/
```

The scripts use `c1`, `c4` and `c6`; `c2`, `c3`, `c5` are the unlabelled
official test tools and are not used by the audit.

Source: PHM Society, 2010 PHM Data Challenge.

## 2. Public baseline package (Raszka et al.)

Download Zenodo record `10.5281/zenodo.23543552` and extract it here:

```text
data/zenodo_23543552/
├─ data/
│  └─ features_PHM2010_c1c4c6.csv
└─ results/
   ├─ bands.csv
   ├─ policies.csv
   ├─ predictions.csv
   └─ coverage.csv
```

The release includes the audit outputs derived from this package, so the
manuscript tables can be rebuilt without rerunning the full calibration.

## 3. NASA Milling

The 14-case external consistency check is included as derived tables under
`results/nasa_milling/`. Raw NASA signals are not redistributed.

Source: Agogino, A.; Goebel, K. Milling Data Set. NASA Prognostics Data
Repository, 2007. The public archive used for the check is linked in the
manuscript appendix.

## Environment overrides

`code/config.py` reads:

- `PHM_DATA_DIR` — root of the `data/` directory (default: `./data`);
- `PUBLIC_BASELINE_DIR` — extracted Raszka package (default:
  `./data/zenodo_23543552`);
- `PHM_RAW_DIR` — PHM 2010 raw-data root (default: `./data/phm2010`).
