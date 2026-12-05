#!/usr/bin/env python3
"""R4 (Reviewer 2 point 1): did the demographic indicators shown to the raters carry information about
the consensus beyond the eight scored factors, and does the model's error differ by subgroup?
(a) per round: OLS of consensus on the 8 factors vs 8 factors + sex, age, household-income tier, grade:
    increment in R^2 and partial F-test p-value; (b) out-of-fold model rating minus consensus (signed
    error) and QWK by subgroup, with student-level bootstrap CIs."""
import numpy as np, pandas as pd
from scipy import stats
from r4_lib import *
df = load_factors().merge(load_demographics(), on='Case_ID', how='left')
assert df[['Gender','Household_Income','Grade']].isna().sum().sum() == 0
df['Sex'] = df['Gender'].astype(str); df['Age'] = pd.to_numeric(df['Age_Year'], errors='coerce')
df['GradeBand'] = np.where(df['Grade'] <= 6, 'Grades 4-6', 'Grades 7-9')
def ols(Xa, y):
    b, *_ = np.linalg.lstsq(Xa, y, rcond=None); res = y - Xa @ b; return 1 - res.var() / y.var(), res
res = {'increment': {}, 'subgroups': {}}
for r in (1,2,3,4):
    d = df[df.Round == r].reset_index(drop=True); y = d['y'].values.astype(float)
    X8 = np.c_[np.ones(len(d)), d[FEATURES].values.astype(float)]
    D = np.c_[(d['Sex'] == 'F').astype(float), d['Age'].values, (d['IncomeTier'] == 'at/below median').astype(float), d['Grade'].values]
    r2a, _ = ols(X8, y); r2b, _ = ols(np.c_[X8, D], y)
    n, k0, k1 = len(y), X8.shape[1], X8.shape[1] + D.shape[1]
    F = ((r2b - r2a) / (k1 - k0)) / ((1 - r2b) / (n - k1)); p = 1 - stats.f.cdf(F, k1 - k0, n - k1)
    res['increment'][r] = {'R2_factors': round(float(r2a), 3), 'R2_factors_plus_demographics': round(float(r2b), 3),
                           'delta_R2': round(float(r2b - r2a), 3), 'partial_F': round(float(F), 2), 'p': round(float(p), 3)}
    # subgroup error of the deployed model (OOF, 3 repeats)
    S = np.concatenate([load_oof(r, s)['EBM_score'] for s in range(REPEATS)]); P = clip_round(S)
    Y = np.tile(d['y'].values.astype(int), REPEATS); G = np.tile(d['Anon_ID'].values, REPEATS)
    sub = {}
    for attr in ('Sex', 'IncomeTier', 'GradeBand'):
        A = np.tile(d[attr].values, REPEATS)
        for lv in sorted(set(A)):
            m = A == lv; err = (P - Y).astype(float)
            lo, hi, _ = cluster_boot(lambda i: float(np.mean(err[i][m[i]])), G, B=1000)
            klo, khi, _ = cluster_boot(lambda i: qwk(P[i][m[i]], Y[i][m[i]]), G, B=1000)
            sub[f'{attr}={lv}'] = {'n_cases': int(m.sum() // REPEATS), 'consensus_mean': round(float(Y[m].mean()), 2), 'model_mean': round(float(P[m].mean()), 2),
                                   'signed_error': round(float(err[m].mean()), 3), 'signed_error_boot95': [round(lo,3), round(hi,3)],
                                   'QWK': round(qwk(P[m], Y[m]), 3), 'QWK_boot95': [round(klo,3), round(khi,3)],
                                   'consensus_high_rate': round(float((Y[m] >= HIGH).mean()), 3), 'model_high_rate': round(float((P[m] >= HIGH).mean()), 3)}
    res['subgroups'][r] = sub
    print(f"R{r}: dR2 {r2b-r2a:.3f} (p={p:.3f}) | " + ' | '.join(f"{k}: err {v['signed_error']:+.2f} k {v['QWK']}" for k, v in sub.items()))
res['note'] = ('Demographics enter only as grouping variables and as regressors in the label analysis; they are not model inputs. '
               'Signed error = out-of-fold model rating minus consensus level (negative = model rates lower than the panel).')
save_json(res, 'demographics_results.json')
