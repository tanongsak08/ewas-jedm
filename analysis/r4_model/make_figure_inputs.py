#!/usr/bin/env python3
"""Aggregate inputs for the manuscript figures (no identifiers):
  level_counts_r4.csv      consensus level counts and mean model level counts (over 3 repeats) per round
  calibration_oof_r4.csv   out-of-fold Platt/isotonic probabilities with the binary target, per round and repeat"""
import os, numpy as np, pandas as pd
from r4_lib import *
rows, cal = [], []
for r in (1,2,3,4):
    cons = None; counts = []
    for s in range(REPEATS):
        d = load_oof(r, s); y = d['y']; P = clip_round(d['EBM_score'])
        if cons is None: cons = np.bincount(y, minlength=6)[1:]
        counts.append(np.bincount(P, minlength=6)[1:])
        for p1, p2, yy, ml, cl in zip(d['EBM_p_platt'], d['EBM_p_iso'], (y >= HIGH).astype(int), P, y):
            cal.append(dict(round=r, repeat=s, p_platt=round(float(p1), 6), p_iso=round(float(p2), 6), y_high=int(yy), model_level=int(ml), consensus_level=int(cl)))
    mm = np.mean(counts, axis=0)
    rows.append([r] + [int(c) for c in cons] + [float(m) for m in mm])
cols = pd.MultiIndex.from_tuples([('', 'round')] + [('consensus', i) for i in range(1, 6)] + [('model_mean', i) for i in range(1, 6)], names=[None, 'consensus_level'])
out = pd.DataFrame(rows, columns=cols).set_index(('', 'round')); out.index.name = 'round'
out.to_csv(os.path.join(HERE, 'level_counts_r4.csv'))
pd.DataFrame(cal).to_csv(os.path.join(HERE, 'calibration_oof_r4.csv'), index=False)
print(out); print('calibration rows', len(cal))
