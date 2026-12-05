#!/usr/bin/env python3
"""JEDM revision: re-run, for the implemented configuration (EBM + training-quantile level decoding),
the analyses whose numbers depend on the level decoding:
  (a) per-round and pooled agreement with consensus, with the rater leave-one-out reference and the paired
      rater-minus-model difference (same bootstrap design as ../r4_model/r4_raters.py, seed 7, 2,000 resamples)
  (b) year-based holdout (as ../r4_model/r4_temporal.py: train on years before the test year; plain and strict),
      with cut-points from the training years only
Probability calibration, AUROC, C-index and the explanations do not depend on the decoding and are unchanged.
usage: python jedm_implemented.py   -> jedm_implemented_results.json"""
import sys, os, json, numpy as np, pandas as pd
MYDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(MYDIR, '..', 'r4_model'))
from r4_lib import *
HERE = MYDIR
Q = np.load(os.path.join(MYDIR, 'ebm_quantile_oof.npz'))
df = load_factors()
def loo_kappa(d, idx=None):
    d = d if idx is None else d.iloc[idx]; ks = []
    for e in RATERS:
        others = [o for o in RATERS if o != e]
        med = np.floor(np.nanmedian(d[others].values.astype(float), axis=1) + 0.5).astype(int)
        ok = ~d[e].isna().values; ks.append(qwk(d[e].values[ok].astype(int), med[ok]))
    return float(np.mean(ks))
def paired(P, Y, G, d, seed=7, B=2000):
    rng = np.random.default_rng(seed); uq = np.unique(G); gd = d['Anon_ID'].values
    wm = {s: np.where(G == s)[0] for s in uq}; wr = {s: np.where(gd == s)[0] for s in uq}; a_, b_, df_ = [], [], []
    for _ in range(B):
        pick = rng.choice(uq, len(uq), replace=True)
        im = np.concatenate([wm[s] for s in pick]); ir = np.concatenate([wr[s] for s in pick])
        a = qwk(P[im], Y[im]); b = loo_kappa(d, ir); a_.append(a); b_.append(b); df_.append(b - a)
    pc = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
    return pc(a_), pc(b_), pc(df_)
res = {'rounds': {}, 'pooled': {}, 'temporal': {}}
Ps, Ys, Gs, Ds = [], [], [], []
for r in (1, 2, 3, 4):
    d = df[df.Round == r].reset_index(drop=True); y = d['y'].values.astype(int); g = d['Anon_ID'].values
    P = np.concatenate([Q[f'EBMq_r{r}_rep{s}'] for s in range(REPEATS)]); Y = np.tile(y, REPEATS); G = np.tile(g, REPEATS)
    kE, kL = qwk(P, Y), loo_kappa(d); ciE, ciL, ciD = paired(P, Y, G, d)
    res['rounds'][r] = {'kappa_model': round(kE, 3), 'kappa_model_boot95': ciE, 'kappa_rater_LOO': round(kL, 3), 'kappa_rater_LOO_boot95': ciL,
                        'rater_minus_model': round(kL - kE, 3), 'rater_minus_model_boot95': ciD, 'model_mean_level': round(float(P.mean()), 2),
                        'consensus_mean_level': round(float(y.mean()), 2)}
    print('R', r, res['rounds'][r], flush=True)
    Ps.append(P); Ys.append(Y); Gs.append(G); Ds.append(d)
P, Y, G = np.concatenate(Ps), np.concatenate(Ys), np.concatenate(Gs); D = pd.concat(Ds).reset_index(drop=True)
kE, kL = qwk(P, Y), loo_kappa(D); ciE, ciL, ciD = paired(P, Y, G, D)
res['pooled'] = {'kappa_model': round(kE, 3), 'kappa_model_boot95': ciE, 'kappa_rater_LOO': round(kL, 3), 'kappa_rater_LOO_boot95': ciL,
                 'rater_minus_model': round(kL - kE, 3), 'rater_minus_model_boot95': ciD}
print('pooled', res['pooled'], flush=True)
# (b) temporal holdout with quantile decoding
def qlev(s_tr, y_tr, s_te):
    cum = np.cumsum(np.bincount(y_tr, minlength=6)[1:5]) / len(y_tr); cuts = np.quantile(s_tr, cum)
    return (1 + (s_te[:, None] > cuts[None, :]).sum(1)).astype(int)
pool = {}
for r in (1, 2, 3, 4):
    d = df[df.Round == r].reset_index(drop=True)
    X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values; yr = d['Academic_Year'].values.astype(int)
    for Yt in (2566, 2567):
        te = yr == Yt
        for v in ('plain', 'strict'):
            tr = yr < Yt
            if v == 'strict': tr = tr & ~np.isin(g, g[te])
            m = fit_ebm(X[tr], y[tr]); lev = qlev(m.predict(X[tr]), y[tr], m.predict(X[te]))
            res['temporal'].setdefault(str(r), {})[f'{Yt}_{v}'] = {'n_train': int(tr.sum()), 'n_test': int(te.sum()), 'EBMq_QWK': round(qwk(lev, y[te]), 3)}
            pool.setdefault(v, []).append((lev, y[te], g[te]))
for v, L in pool.items():
    p = np.concatenate([a for a, _, _ in L]); yy = np.concatenate([b for _, b, _ in L]); gg = np.concatenate([c for _, _, c in L])
    lo, hi, _ = cluster_boot(lambda i: qwk(p[i], yy[i]), gg, B=1000)
    res['temporal'][f'allyears_{v}'] = {'EBMq_QWK': round(qwk(p, yy), 3), 'QWK_boot95': [round(lo, 3), round(hi, 3)], 'n_test_rows': int(len(yy))}
print('temporal', {k: v for k, v in res['temporal'].items() if k.startswith('all')}, flush=True)
json.dump(res, open(os.path.join(MYDIR, 'jedm_implemented_results.json'), 'w'), indent=1)
print('saved')
