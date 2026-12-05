#!/usr/bin/env python3
"""Cohort and panel descriptives for the R4 manuscript (years 2564-2567): record counts, labelled-case
structure, Table 9 consensus frequencies, pairwise kappa, ICC(2,k), exact and adjacent pairwise agreement."""
import numpy as np, pandas as pd, itertools, json, collections
from r4_lib import *
m = pd.read_csv(os.path.join(A, 'Master_Dataset_clean.csv'), usecols=['Anon_ID','Academic_Year','Term','Class','Gender'])
m = m[m.Academic_Year <= 2567]
df = load_factors(); d1 = df[df.Round == 1]
cps = collections.Counter(collections.Counter(d1['Anon_ID']).values())
res = {'cohort_records': int(len(m)), 'cohort_students': int(m.Anon_ID.nunique()), 'years': sorted(int(y) for y in m.Academic_Year.unique()),
       'records_by_year': {int(k): int(v) for k, v in m.groupby('Academic_Year').size().items()},
       'records_by_grade': {k: int(v) for k, v in m.groupby('Class').size().items()},
       'labelled_cases': int(d1.Case_ID.nunique()), 'labelled_students': int(d1.Anon_ID.nunique()),
       'cases_per_student': {int(k): int(v) for k, v in sorted(cps.items())},
       'labelled_by_year': {int(k): int(v) for k, v in d1.groupby('Academic_Year').size().items()},
       'labelled_by_grade': {k: int(v) for k, v in d1.merge(m[['Anon_ID','Academic_Year','Term','Class']], on=['Anon_ID','Academic_Year','Term']).groupby('Class').size().items()},
       'unlabelled_records': int(len(m) - d1.Case_ID.nunique()),
       'consensus_freq_all_rounds': {int(k): int(v) for k, v in df['y'].value_counts().sort_index().items()},
       'consensus_freq_by_round': {int(r): {int(k): int(v) for k, v in g['y'].value_counts().sort_index().items()} for r, g in df.groupby('Round')}}
# panel statistics
def icc2k(M):
    """ICC(2,k) average-measures, two-way random, absolute agreement (Shrout & Fleiss); M: n x k with no NaN"""
    n, k = M.shape; gm = M.mean(); rm = M.mean(1); cm = M.mean(0)
    ssr = k * ((rm - gm)**2).sum(); ssc = n * ((cm - gm)**2).sum(); sse = ((M - rm[:, None] - cm[None, :] + gm)**2).sum()
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (msc - mse) / n)
pan = {}
for scope, g in [('all', df)] + [(f'R{r}', df[df.Round == r]) for r in (1,2,3,4)]:
    V = g[RATERS].values.astype(float); ok = ~np.isnan(V).any(1); Vc = V[ok]
    pairs = [qwk(Vc[:, i].astype(int), Vc[:, j].astype(int)) for i, j in itertools.combinations(range(5), 2)]
    exact = np.mean([(Vc[:, i] == Vc[:, j]).mean() for i, j in itertools.combinations(range(5), 2)])
    adj = np.mean([(np.abs(Vc[:, i] - Vc[:, j]) <= 1).mean() for i, j in itertools.combinations(range(5), 2)])
    pan[scope] = {'n': int(ok.sum()), 'pairwise_kappa_mean': round(float(np.mean(pairs)), 3), 'pairwise_kappa_min': round(min(pairs), 3), 'pairwise_kappa_max': round(max(pairs), 3),
                  'ICC2k': round(float(icc2k(Vc)), 3), 'pairwise_exact': round(float(exact), 3), 'pairwise_adjacent': round(float(adj), 3)}
res['panel'] = pan
save_json(res, 'cohort_stats.json'); print(json.dumps(res, indent=1)[:2500])
