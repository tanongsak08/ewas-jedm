"""Out-of-fold calibrated P(high risk) on the institutional cohort -> Figure 15.
Same model class, hyper-parameters, fold construction and seed as the calibration analysis
behind Table 11 (models.EBM: interactions=10, outer_bags=4, random_state=42; 10 group folds,
seed=100). The read-out differs only in that the isotonic map is fitted from the model's
continuous output to the binary high-risk indicator (consensus >= 4), giving the calibrated
probability a reliability diagram needs.
Run one round at a time (each takes 1-3 minutes):
    python3 make_calibration_oof.py 1
    python3 make_calibration_oof.py 2
    python3 make_calibration_oof.py 3
    python3 make_calibration_oof.py 4
    python3 make_calibration_oof.py combine     # writes calibration_oof_ebm.csv

The CSV keeps only (round, predicted probability, observed high-risk indicator):
no identifiers and no feature values, so the controlled-access records are never
copied out of 01_SHARED. 2_figures/_src/make_charts.py reads that CSV.

Requires: interpret (InterpretML), scikit-learn, numpy.
"""
import numpy as np, os, sys, json, time
from interpret.glassbox import ExplainableBoostingRegressor
from sklearn.isotonic import IsotonicRegression

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "01_SHARED", "ANALYSIS", "phase1", "cache")
OUT   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_calib_parts")
FOLDS, SEED, HIGH = 10, 100, 4
os.makedirs(OUT, exist_ok=True)

def folds_idx(groups, seed):
    rng = np.random.default_rng(seed); uq = np.unique(groups); rng.shuffle(uq)
    fl = [[] for _ in range(FOLDS)]
    for i, g in enumerate(uq): fl[i % FOLDS].append(g)
    return [np.isin(groups, f) for f in fl]

if sys.argv[1] == "combine":
    import csv, random
    rows = []
    for rr in (1, 2, 3, 4):
        dd = np.load(os.path.join(OUT, f"round{rr}.npz"))
        pp, yy = dd["p"], dd["y"]
        # shuffle within round so the CSV cannot be aligned back to source row order
        order = np.random.default_rng(20260815 + rr).permutation(len(pp))
        rows += [(rr, round(float(pp[i]), 6), int(yy[i])) for i in order]
    dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_oof_ebm.csv")
    with open(dest, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["round", "p_high", "y_high"]); w.writerows(rows)
    print(f"wrote {dest}: {len(rows)} rows")
    raise SystemExit

r = int(sys.argv[1])
d = np.load(os.path.join(CACHE, f"round{r}.npz"), allow_pickle=True)
X, y, g = d["X"], d["y"], d["groups"]
p = np.zeros(len(y), float); t0 = time.time()
for k, te in enumerate(folds_idx(g, SEED), 1):
    tr = ~te
    m = ExplainableBoostingRegressor(interactions=10, outer_bags=4,
                                     random_state=42).fit(X[tr], y[tr].astype(float))
    iso = IsotonicRegression(out_of_bounds="clip").fit(
        m.predict(X[tr]), (y[tr] >= HIGH).astype(float))
    p[te] = iso.predict(m.predict(X[te]))
    print(f"  R{r} fold {k}/{FOLDS}  ({time.time()-t0:.0f}s)", flush=True)
np.savez(os.path.join(OUT, f"round{r}.npz"), p=p, y=(y >= HIGH).astype(int))
print(f"R{r} เสร็จ: n={len(y)} high-risk={int((y>=HIGH).sum())} mean_p={p.mean():.3f}", flush=True)
