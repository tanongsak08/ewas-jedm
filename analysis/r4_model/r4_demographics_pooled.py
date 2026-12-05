#!/usr/bin/env python3
"""R4 follow-up: subgroup QWK of the implemented EBM pooled over the four rounds (812 case-rounds x 3 repetitions),
student-level bootstrap 2,000, added to demographics_results.json under 'subgroups_pooled'. Same machinery as
r4_demographics.py (out-of-fold ratings; demographics are grouping variables only). Run on the analysis machine."""
import json, numpy as np
from r4_lib import *
df = load_factors().merge(load_demographics(), on='Case_ID', how='left')
df['Sex'] = df['Gender'].astype(str); df['GradeBand'] = np.where(df['Grade'] <= 6, 'Grades 4-6', 'Grades 7-9')
res = json.load(open(os.path.join(HERE, 'demographics_results.json')))
P_all, Y_all, G_all, A_all = [], [], [], {a: [] for a in ('Sex', 'IncomeTier', 'GradeBand')}
for r in (1, 2, 3, 4):
    d = df[df.Round == r].reset_index(drop=True)   # same order as r4_demographics.py and the OOF files
    S = np.concatenate([load_oof(r, s)['EBM_score'] for s in range(REPEATS)]); P = clip_round(S)
    P_all.append(P); Y_all.append(np.tile(d['y'].values.astype(int), REPEATS)); G_all.append(np.tile(d['Anon_ID'].values, REPEATS))
    for a in A_all: A_all[a].append(np.tile(d[a].values, REPEATS))
P = np.concatenate(P_all); Y = np.concatenate(Y_all); G = np.concatenate(G_all)
pooled = {}
for attr in A_all:
    A = np.concatenate(A_all[attr])
    for lv in sorted(set(A)):
        m = A == lv
        klo, khi, _ = cluster_boot(lambda i: qwk(P[i][m[i]], Y[i][m[i]]), G, B=2000)
        pooled[f'{attr}={lv}'] = {'n_cases': int(m.sum() // (REPEATS * 4)), 'QWK': round(qwk(P[m], Y[m]), 3), 'QWK_boot95': [round(klo, 3), round(khi, 3)],
                                  'signed_error': round(float((P[m] - Y[m]).mean()), 3)}
        print(attr, lv, pooled[f'{attr}={lv}'])
res['subgroups_pooled'] = pooled
res['note'] += ' subgroups_pooled: the four rounds pooled (812 case-rounds x 3 repetitions), student-level bootstrap 2,000 resamples.'
save_json(res, 'demographics_results.json'); print('saved demographics_results.json')
