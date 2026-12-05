#!/usr/bin/env python3
"""Diagnostic for the year-holdout result: is the drop due to training-set size or to drift?
(a) size-matched random subject-isolated holdouts (same n_train/n_test as the 2567 split), 20 draws;
(b) consensus-level distribution and factor means by academic year."""
import numpy as np, pandas as pd
from r4_lib import *
df = load_factors(); res = {'size_matched': {}, 'by_year': {}}
for r in (1,2,3,4):
    d = df[df.Round == r].reset_index(drop=True)
    X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values; yr = d['Academic_Year'].values.astype(int)
    n_te = int((yr == 2567).sum()); uq = np.unique(g); rng = np.random.default_rng(11); ks = []; kl = []
    for b in range(20):
        # pick students until ~n_te rows in test
        order = rng.permutation(uq); te = np.zeros(len(y), bool); cnt = 0
        for s in order:
            te |= (g == s); 
            if te.sum() >= n_te: break
        tr = ~te
        # match training size to the temporal split (203 rows) by dropping random extra training students
        trs = np.unique(g[tr]); rng.shuffle(trs); keep = np.zeros(len(y), bool); c = 0
        for s in trs:
            keep |= (g == s)
            if keep.sum() >= 163: break
        tr = tr & keep
        ks.append(qwk(clip_round(fit_ebm(X[tr], y[tr]).predict(X[te])), y[te]))
        kl.append(qwk(clip_round(Linear().fit(X[tr], y[tr]).score(X[te])), y[te]))
    res['size_matched'][r] = {'EBM_mean': round(float(np.mean(ks)),3), 'EBM_sd': round(float(np.std(ks)),3), 'Linear_mean': round(float(np.mean(kl)),3), 'n_train': 163, 'n_test': n_te}
    print(f'R{r} size-matched random holdout: EBM {np.mean(ks):.3f} (sd {np.std(ks):.3f}) Linear {np.mean(kl):.3f}', flush=True)
d1 = df[df.Round == 4]
for Y, sub in d1.groupby('Academic_Year'):
    res['by_year'][int(Y)] = {'n': int(len(sub)), 'level_dist': {int(k): int(v) for k, v in sub['y'].value_counts().sort_index().items()},
                              'mean_level': round(float(sub['y'].mean()),2), **{f: round(float(sub[f].mean()),2) for f in FEATURES}}
    print(Y, res['by_year'][int(Y)])
save_json(res, 'temporal_diag.json')
