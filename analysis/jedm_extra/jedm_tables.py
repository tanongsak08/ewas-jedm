#!/usr/bin/env python3
"""JEDM revision: per-round table values for the implemented configuration (EBM + quantile decoding):
Table 11 (MAE, adjacent accuracy, Spearman), Table 14 (level rule; probability-threshold rule is unchanged),
Table 15 (alert shares by subgroup and round), pooled subgroup kappa with CIs, Fig. 11 volumes.
usage: python jedm_tables.py -> jedm_tables_results.json"""
import sys, os, json, numpy as np, pandas as pd
MYDIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(MYDIR, '..', 'r4_model'))
from r4_lib import *
from scipy.stats import spearmanr
Q = np.load(os.path.join(MYDIR, 'ebm_quantile_oof.npz')); df = load_factors(); dem = load_demographics()
res = {'rounds': {}, 'subgroup_kappa_pooled': {}}
pool = {'y': [], 'p': [], 'g': [], 'case': []}
for r in (1, 2, 3, 4):
    d = df[df.Round == r].reset_index(drop=True); y = d['y'].values.astype(int); g = d['Anon_ID'].values
    reps = [Q[f'EBMq_r{r}_rep{s}'] for s in range(REPEATS)]
    ph = [load_oof(r, s)['EBM_p_platt'] for s in range(REPEATS)]
    R = {'MAE': round(float(np.mean([np.mean(np.abs(p - y)) for p in reps])), 3),
         'adjacent': round(float(np.mean([np.mean(np.abs(p - y) <= 1) for p in reps])), 3),
         'spearman': round(float(np.mean([spearmanr(p, y)[0] for p in reps])), 3),
         'flag_level4': {}, 'volume_consensus_L45': int((y >= HIGH).sum()),
         'volume_model_L45_mean': round(float(np.mean([np.sum(p >= HIGH) for p in reps])), 1)}
    yb = y >= HIGH
    tp = np.mean([np.sum((p >= HIGH) & yb) for p in reps]); fp = np.mean([np.sum((p >= HIGH) & ~yb) for p in reps])
    R['flag_level4'] = {'flagged': round(float(tp + fp), 1), 'sensitivity': round(float(tp / yb.sum()), 3),
                        'specificity': round(float(1 - fp / (~yb).sum()), 3), 'PPV': round(float(tp / (tp + fp)), 3)}
    m = d[['Case_ID']].merge(dem, on='Case_ID', how='left'); sub = {}
    for attr in ('Gender', 'IncomeTier'):
        for grp in sorted(m[attr].unique()):
            k = (m[attr] == grp).values
            sub[f'{attr}={grp}'] = {'n': int(k.sum()), 'consensus': round(float(yb[k].mean()), 2),
                                   'model_level': round(float(np.mean([np.mean(p[k] >= HIGH) for p in reps])), 2),
                                   'model_mean_p': round(float(np.mean([np.mean(q[k]) for q in ph])), 2)}
    R['alert_by_subgroup'] = sub; res['rounds'][r] = R
    for s in range(REPEATS):
        pool['y'].append(y); pool['p'].append(reps[s]); pool['g'].append(g); pool['case'].append(d['Case_ID'].values)
Y, P, G, C = (np.concatenate(pool[k]) for k in ('y', 'p', 'g', 'case'))
m = pd.DataFrame({'Case_ID': C}).merge(dem, on='Case_ID', how='left')
m['GradeBand'] = np.where(m['Grade'] <= 6, 'grades 4-6', 'grades 7-9')
for attr in ('Gender', 'IncomeTier', 'GradeBand'):
    for grp in sorted(m[attr].unique()):
        k = (m[attr] == grp).values; lo, hi, _ = cluster_boot(lambda i: qwk(P[k][i], Y[k][i]), G[k], B=1000)
        res['subgroup_kappa_pooled'][f'{attr}={grp}'] = [round(qwk(P[k], Y[k]), 3), round(lo, 3), round(hi, 3)]
json.dump(res, open(os.path.join(MYDIR, 'jedm_tables_results.json'), 'w'), indent=1); print(json.dumps(res, indent=0)[:3000])
