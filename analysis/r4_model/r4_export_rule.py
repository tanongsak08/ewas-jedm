#!/usr/bin/env python3
"""Export the unit-weight rule as a model-service configuration (rule_round{k}.json), fitted on all
203 cases per round: standardisation constants, fixed signs, level cut-points, and a Platt calibrator
for P(level >= 4) fitted on the out-of-fold rule scores of the CV (baselines_oof.npz, 3 repeats)."""
import json, numpy as np, os
from sklearn.linear_model import LogisticRegression
from r4_lib import *
df = load_factors(); B = np.load(os.path.join(HERE, 'baselines_oof.npz'))
for r in (1,2,3,4):
    d = df[df.Round == r].reset_index(drop=True); X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int)
    R = Rule().fit(X, y)
    s_oof = np.concatenate([B[f'RuleCont_r{r}_rep{s}'] for s in range(REPEATS)]); Y = np.tile(y, REPEATS)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(s_oof.reshape(-1, 1), (Y >= HIGH).astype(int))
    ex = {'model_type': 'rule', 'meta': {'round': r, 'n_train': int(len(y)), 'features': FEATURES, 'high_threshold': HIGH,
          'description': 'unit-weight rule: sum of signed standardised factors; level = 1 + number of cut-points exceeded'},
          'mu': {f: float(m) for f, m in zip(FEATURES, R.mu)}, 'sd': {f: float(s) for f, s in zip(FEATURES, R.sd)},
          'sign': {f: SIGN[f] for f in FEATURES}, 'cuts': [float(c) for c in R.cuts],
          'calibrator': {'type': 'platt', 'coef': float(platt.coef_[0, 0]), 'intercept': float(platt.intercept_[0]),
                         'fitted_on': 'out-of-fold rule scores, 10 subject-isolated folds x 3 repeats'}}
    json.dump(ex, open(os.path.join(HERE, f'rule_round{r}.json'), 'w'), indent=1)
    # verify: served level distribution vs consensus
    lv = R.score(X).astype(int); print(r, 'rule level dist', np.bincount(lv, minlength=6)[1:], 'consensus', np.bincount(y, minlength=6)[1:], 'in-sample qwk', round(qwk(lv, y), 3), 'cuts', np.round(R.cuts, 2))
