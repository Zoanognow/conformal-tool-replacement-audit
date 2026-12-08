"""
Uncertainty-aware, cost-optimal tool replacement on the PHM 2010 milling data.

  1. per-cut features + max flank wear (µm)
  2. leave-one-cutter-out (LOCO) wear regression:
       members  ET (raw features), PLS (baseline-referenced log-ratio features + cut no.),
                ridge (same) ; primary model = equal-weight ensemble of the three
  3. causal monotone smoothing of predictions (online feasible)
  4. one-sided conformal upper bounds from tool-level cross-fitted residuals:
       split (absolute), CV+ (absolute), relative (multiplicative), CQR ; Gaussian in-sample baseline
  5. replacement policies + renewal-reward cost model, alpha tuned by inner cross-fitting,
     sensitivity to cost ratio and wear limit
"""
# Vendored from the public PHM 2010 package:
#   https://zenodo.org/records/23543552  (code/analysis.py)
#
# MIT License
# Copyright (c) 2026 Lukáš Raszka, Ondřej Grycz, Luis Norberto López de Lacalle
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Full license text bundled at code/vendor/LICENSE.
#
# Local change vs. upstream: importing this module no longer creates an output
# directory (upstream read sys.argv and called os.makedirs at import time).
# The output dir is now selected by run(path, out=None). A helper
# `calibration_records()` is appended at the end of the module.
import json, os, sys, warnings
from itertools import product
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
OUT = "results"
CUTTERS = ["c1", "c4", "c6"]
N0 = 10  # cuts used as the tool's own reference (baseline) state

# ------------------------------------------------------------------ data
def load(path):
    d = pd.read_csv(path)
    d = d[d["cutter"].isin(CUTTERS)].copy()
    wc = [c for c in d.columns if c.startswith("wear_f")]
    d["wear"] = d[wc].max(axis=1)
    d = d.dropna(subset=["wear"]).sort_values(["cutter", "cut"]).reset_index(drop=True)
    drop = {"cutter", "cut", "wear", "n_samples", "duration_s", "error", *wc}
    feats = [c for c in d.columns if c not in drop and pd.api.types.is_numeric_dtype(d[c])]
    X = d[feats].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 1e-12]
    # baseline-referenced log-ratio features: each tool relative to its first N0 cuts
    Z = X.copy()
    for c in CUTTERS:
        ii = d.index[d.cutter == c]
        b = X.loc[ii[:N0]].mean()
        Z.loc[ii] = np.log(np.abs(X.loc[ii]) + 1e-9) - np.log(np.abs(b) + 1e-9)
    Z["cut"] = d["cut"].to_numpy(float)
    return d, X, Z

def select_features(F, y, k):
    rho = F.apply(lambda c: abs(stats.spearmanr(c, y).statistic)).fillna(0)
    return list(rho.sort_values(ascending=False).index[:k])

def causal_smooth(p, w=7):
    s = pd.Series(p).rolling(w, min_periods=1).median().to_numpy()
    return np.maximum.accumulate(s)

def per_cutter(d, idx, arr, smooth=True):
    out = np.asarray(arr, float).copy()
    if not smooth:
        return out
    cid = d.loc[idx, "cutter"].to_numpy()
    for c in np.unique(cid):
        ii = cid == c
        out[ii] = causal_smooth(out[ii])
    return out

def conformal_quantile(scores, alpha):
    n = len(scores); k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else np.sort(scores)[k - 1]

# ---------------------------------------------------------------- models
MEMBERS = {
    "et": ("X", 80, lambda: ExtraTreesRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5,
                                                n_jobs=-1, random_state=SEED)),
    "pls": ("Z", 40, lambda: make_pipeline(StandardScaler(), PLSRegression(n_components=2))),
    "ridge": ("Z", 20, lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 30)))),
}

class Data:
    pass

def fit_member(name, D, tr, te):
    src, k, mk = MEMBERS[name]
    F = D.X if src == "X" else D.Z
    f = select_features(F.loc[tr], D.y[tr], k)
    if src == "Z" and "cut" not in f:
        f = f + ["cut"]
    m = mk().fit(F.loc[tr, f], D.y[tr])
    return np.ravel(m.predict(F.loc[te, f]))

def predict(model, D, tr, te, smooth=True):
    if model == "ens":
        p = np.mean([fit_member(n, D, tr, te) for n in MEMBERS], axis=0)
    elif model == "cut_count":
        co = np.polyfit(D.d.loc[tr, "cut"], D.y[tr], 3)
        return np.polyval(co, D.d.loc[te, "cut"].to_numpy())
    else:
        p = fit_member(model, D, tr, te)
    return per_cutter(D.d, te, p, smooth)

def quantile_model(D, tr, te, q):
    f = select_features(D.X.loc[tr], D.y[tr], 80)
    m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=400, learning_rate=0.05,
                                      min_samples_leaf=10, random_state=SEED).fit(D.X.loc[tr, f], D.y[tr])
    return per_cutter(D.d, te, m.predict(D.X.loc[te, f]), True)

# ------------------------------------------------------ conformal bounds
def bounds(D, test, alphas, model="ens"):
    d, y = D.d, D.y
    trc = [c for c in CUTTERS if c != test]
    te = d.index[d.cutter == test]; tr = d.index[d.cutter.isin(trc)]
    p = predict(model, D, tr, te)
    R, RR, plus, cqr_s = [], [], [], {a: [] for a in alphas}
    for k in trc:
        a_idx = d.index[d.cutter.isin([c for c in trc if c != k])]; b_idx = d.index[d.cutter == k]
        pb = predict(model, D, a_idx, b_idx)
        r = y[b_idx] - pb
        R.append(r); RR.append(r / np.maximum(pb, 1.0))
        plus.append((predict(model, D, a_idx, te), r))
        for a in alphas:
            cqr_s[a].append(y[b_idx] - quantile_model(D, a_idx, b_idx, 1 - a))
    R = np.concatenate(R); RR = np.concatenate(RR)
    p_in = predict(model, D, tr, tr); sd_in = np.std(y[tr] - p_in)
    U = {m: {} for m in ["gauss", "split", "cvplus", "relative", "cqr"]}
    for a in alphas:
        U["gauss"][a] = p + stats.norm.ppf(1 - a) * sd_in
        U["split"][a] = p + conformal_quantile(R, a)
        st = np.concatenate([pp[:, None] + rr[None, :] for pp, rr in plus], axis=1)
        n = st.shape[1]; kq = int(np.ceil((n + 1) * (1 - a)))
        U["cvplus"][a] = np.sort(st, axis=1)[:, kq - 1] if kq <= n else np.full(len(te), np.inf)
        U["relative"][a] = p * (1 + conformal_quantile(RR, a))
        U["cqr"][a] = quantile_model(D, tr, te, 1 - a) + conformal_quantile(np.concatenate(cqr_s[a]), a)
    return p, U, dict(R=R, RR=RR, sd_in=sd_in)

# ----------------------------------------------------------- decisions
def first_cross(v, L):
    i = np.flatnonzero(np.asarray(v) >= L)
    return int(i[0]) if i.size else None

def evaluate_policy(y_true, trig, L, cost):
    """trig = 0-based index of the last cut executed with the tool (None = tool used to the end).
    For sensor-based policies this is the cut whose signals first push the bound to L:
    the decision is taken after that cut, so if the true wear already reached L there, it counts as an overrun."""
    n = len(y_true)
    tau = first_cross(y_true, L)
    last = n - 1 if trig is None else int(trig)
    overrun = tau is not None and last >= tau
    good = tau if overrun else last + 1
    defect = (last - tau + 1) if overrun else 0
    C = cost["tool"] + cost["change"] + cost["cut"] * (last + 1)
    if overrun:
        C += cost["fail"] + cost["defect"] * defect
    unused = (tau - 1 - last) if (tau is not None and not overrun) else 0
    return dict(cost=C, good=good, cpc=C / max(good, 1), overrun=int(overrun), defects=defect,
                unused=max(unused, 0), replace_after=last + 1, tau=(tau + 1) if tau is not None else np.nan)

ALPHAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
_CF = {}
def tune_alpha(D, trc, L, cost):
    """choose alpha on the training tools only: each is predicted by a model trained on the other
    and bounded with the other tool's relative residuals (inner split conformal)."""
    d, y = D.d, D.y
    key = tuple(trc)
    if key not in _CF:
        cf = {}
        for k in trc:
            o = [c for c in trc if c != k]; ik = d.index[d.cutter == k]
            cf[k] = (ik, predict("ens", D, d.index[d.cutter.isin(o)], ik))
        _CF[key] = cf
    cf = _CF[key]
    best, bv = None, np.inf
    for a in ALPHAS:
        v = []
        for k in trc:
            j = [c for c in trc if c != k][0]
            ik, pk = cf[k]; ij, pj = cf[j]
            q = conformal_quantile((y[ij] - pj) / np.maximum(pj, 1), a)
            v.append(evaluate_policy(y[ik], first_cross(pk * (1 + q), L), L, cost)["cpc"])
        if np.mean(v) < bv:
            best, bv = a, np.mean(v)
    return best

COST0 = dict(tool=45.0, change=20.0, fail=400.0, defect=8.0, cut=0.10)

def run(path, out=None):
    global OUT
    if out is not None:
        OUT = out
    os.makedirs(OUT, exist_ok=True)
    D = Data(); D.d, D.X, D.Z = load(path); D.y = D.d["wear"].to_numpy(); d, y = D.d, D.y
    S = {"n_cuts": {c: int((d.cutter == c).sum()) for c in CUTTERS}, "n_features": int(D.X.shape[1]),
         "wear_max": {c: float(d.loc[d.cutter == c, "wear"].max()) for c in CUTTERS},
         "wear_start": {c: float(d.loc[d.cutter == c, "wear"].iloc[0]) for c in CUTTERS}}

    # 1) accuracy
    acc, preds = [], []
    for m, t in product(["et", "pls", "ridge", "ens", "cut_count"], CUTTERS):
        tr = d.index[d.cutter != t]; te = d.index[d.cutter == t]
        for sm in ([False, True] if m != "cut_count" else [False]):
            p = predict(m, D, tr, te, smooth=sm); e = y[te] - p
            acc.append(dict(model=m, test=t, smooth=sm, rmse=float(np.sqrt(np.mean(e ** 2))),
                            mae=float(np.mean(np.abs(e))),
                            r2=float(1 - np.sum(e ** 2) / np.sum((y[te] - y[te].mean()) ** 2))))
            if m == "ens" and sm:
                preds.append(pd.DataFrame(dict(cutter=t, cut=d.loc[te, "cut"], wear=y[te], pred=p)))
    acc = pd.DataFrame(acc); acc.to_csv(f"{OUT}/accuracy.csv", index=False)
    pd.concat(preds).to_csv(f"{OUT}/predictions.csv", index=False)
    print(acc.pivot_table(index=["model", "smooth"], columns="test", values="rmse").round(1))
    S["best_model"] = "ens"

    # 2) conformal bounds
    UB, cov, bands = {}, [], []
    for t in CUTTERS:
        te = d.index[d.cutter == t]
        p, U, aux = bounds(D, t, ALPHAS)
        UB[t] = (p, U)
        for m, dd in U.items():
            for a, u in dd.items():
                cov.append(dict(test=t, method=m, alpha=a, coverage=float(np.mean(y[te] <= u)),
                                margin=float(np.mean(u - p))))
        bands.append(pd.DataFrame({"cutter": t, "cut": d.loc[te, "cut"].to_numpy(), "wear": y[te], "pred": p,
                                   **{f"U_{m}_{a}": U[m][a] for m in U for a in (0.05, 0.1, 0.2)}}))
    cov = pd.DataFrame(cov); cov.to_csv(f"{OUT}/coverage.csv", index=False)
    pd.concat(bands).to_csv(f"{OUT}/bands.csv", index=False)
    print(cov.pivot_table(index=["method", "alpha"], columns="test", values="coverage").round(2))

    # 3) policies
    wmin = min(S["wear_max"].values())
    Ls = [int(round(q * wmin)) for q in (0.7, 0.8, 0.9)]; S["wear_limits"] = Ls
    MAIN = "relative"; S["main_method"] = MAIN
    pol = []
    for L, t in product(Ls, CUTTERS):
        trc = [c for c in CUTTERS if c != t]
        te = d.index[d.cutter == t]; yt = y[te]; p, U = UB[t]
        tau = first_cross(yt, L)
        pol.append(dict(L=L, test=t, policy="oracle", alpha=np.nan, **evaluate_policy(yt, None if tau is None else tau - 1, L, COST0)))
        grid = np.arange(20, 316, 5)
        cpc = [np.mean([evaluate_policy(y[d.cutter == c], N - 1, L, COST0)["cpc"] for c in trc]) for N in grid]
        Nst = int(grid[int(np.argmin(cpc))])
        pol.append(dict(L=L, test=t, policy="fixed_interval", alpha=np.nan, param=Nst,
                        **evaluate_policy(yt, Nst - 1, L, COST0)))
        pol.append(dict(L=L, test=t, policy="point", alpha=np.nan,
                        **evaluate_policy(yt, first_cross(p, L), L, COST0)))
        for m in U:
            for a in ALPHAS:
                pol.append(dict(L=L, test=t, policy=m, alpha=a,
                                **evaluate_policy(yt, first_cross(U[m][a], L), L, COST0)))
        a_st = tune_alpha(D, trc, L, COST0)
        pol.append(dict(L=L, test=t, policy=f"{MAIN}_tuned", alpha=a_st,
                        **evaluate_policy(yt, first_cross(U[MAIN][a_st], L), L, COST0)))
    pol = pd.DataFrame(pol); pol.to_csv(f"{OUT}/policies.csv", index=False)

    # 4) sensitivity to cost ratio (all policies re-tuned on training tools for each cost setting)
    sens = []
    for ratio, L, t in product([1, 2, 5, 10, 20, 50, 100], Ls, CUTTERS):
        cst = dict(COST0); cst["fail"] = ratio * (cst["tool"] + cst["change"])
        trc = [c for c in CUTTERS if c != t]
        te = d.index[d.cutter == t]; yt = y[te]; p, U = UB[t]
        tau = first_cross(yt, L); o = evaluate_policy(yt, None if tau is None else tau - 1, L, cst)["cpc"]
        def add(name, trig, a=np.nan):
            r = evaluate_policy(yt, trig, L, cst)
            sens.append(dict(ratio=ratio, L=L, test=t, policy=name, alpha=a, cpc=r["cpc"], oracle=o,
                             overrun=r["overrun"], unused=r["unused"]))
        grid = np.arange(20, 316, 5)
        cpc = [np.mean([evaluate_policy(y[d.cutter == c], N - 1, L, cst)["cpc"] for c in trc]) for N in grid]
        add("fixed_interval", int(grid[int(np.argmin(cpc))]) - 1)
        add("point", first_cross(p, L))
        for a in ALPHAS:
            add("gauss", first_cross(U["gauss"][a], L), a)
            add(MAIN, first_cross(U[MAIN][a], L), a)
        a_st = tune_alpha(D, trc, L, cst)
        add(f"{MAIN}_tuned", first_cross(U[MAIN][a_st], L), a_st)
    pd.DataFrame(sens).to_csv(f"{OUT}/sensitivity.csv", index=False)
    json.dump(S, open(f"{OUT}/summary.json", "w"), indent=1)
    print(json.dumps(S, indent=1))
    print(pol.groupby(["policy", "alpha"], dropna=False)[["cpc", "overrun", "unused"]].mean().round(3))

def calibration_records(D, test):
    """Inner tool-level cross-fitted calibration records for outer `test`."""
    d, y = D.d, D.y
    trc = [c for c in CUTTERS if c != test]
    rows = []
    for k in trc:
        j = [c for c in trc if c != k][0]
        a_idx = d.index[d.cutter == j]
        b_idx = d.index[d.cutter == k]
        pb = predict("ens", D, a_idx, b_idx)
        r = y[b_idx] - pb
        rows.append(pd.DataFrame({
            "outer_test": test, "cal_tool": k, "source_tool": j,
            "cut": d.loc[b_idx, "cut"].to_numpy(),
            "y_true": y[b_idx], "pred": pb, "resid": r,
            "rel_resid": r / np.maximum(pb, 1.0),
        }))
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "results")
