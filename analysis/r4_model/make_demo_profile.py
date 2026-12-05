#!/usr/bin/env python3
"""Aggregate profile of the eight factors (21 quantiles, mean, median, correlation matrix per round)
over the 203 labelled cases of academic years 2564-2567, written to the model service for
scripts/make_demo_data.py. Aggregates only; no student record leaves this folder."""
import json, os, numpy as np, pandas as pd
from r4_lib import *
df = load_factors(); q = np.linspace(0, 1, 21)
prof = {'_comment': 'Aggregate profile of the institutional factors (20 quantiles, mean, median, correlation matrix per round; 203 labelled cases, academic years 2564-2567). Used only by scripts/make_demo_data.py to synthesise the demonstration dataset. No student record is included.',
        'quantile_levels': [float(x) for x in q], 'rounds': {}}
for r in (1,2,3,4):
    d = df[df.Round == r]; R = {}
    for f in FEATURES:
        v = d[f].values.astype(float)
        R[f] = {'quantiles': [float(x) for x in np.quantile(v, q)], 'median': float(np.median(v)), 'mean': float(v.mean())}
    R['corr'] = np.corrcoef(d[FEATURES].values.astype(float).T).round(4).tolist()
    prof['rounds'][str(r)] = R
dest = os.path.join(HERE, '..', '..', '6_system', 'EWAS', 'model_service', 'demo_profile.json')
json.dump(prof, open(dest, 'w'), indent=1); print('wrote', dest)
