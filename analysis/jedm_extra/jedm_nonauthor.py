#!/usr/bin/env python3
"""JEDM sensitivity analysis (reviewer point R4.2.2): one rater (E1, the director) is also an author.
Agreement of the implemented model (EBM + training-quantile decoding, the stacked out-of-fold predictions of
jedm_implemented.py) with a consensus formed WITHOUT that rater: the median of E2-E5, a half-level median
rounded up (the same rule as the leave-one-out reference). Models are not refitted: they were trained on the
five-rater consensus, so this asks whether the reported agreement depends on the author's ratings.
Also: the author's own agreement with the four-rater median, and the model's agreement with the five-rater
consensus on the same rows, with a paired student-level bootstrap (seed 7, 2,000 resamples).
usage: python jedm_nonauthor.py  -> jedm_nonauthor_results.json"""
import sys, os, json, numpy as np, pandas as pd
MYDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(MYDIR, '..', 'r4_model'))
from r4_lib import *
Q = np.load(os.path.join(MYDIR, 'ebm_quantile_oof.npz'))
df = load_factors()
NA = ['E2', 'E3', 'E4', 'E5']
def med4(d): return np.floor(np.nanmedian(d[NA].values.astype(float), axis=1) + 0.5).astype(int)
pc = lambda v: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
def exact_within(p, y): return round(float(np.mean(p == y)), 3), round(float(np.mean(np.abs(p - y) <= 1)), 3)
Ps, Y5s, Y4s, Gs, Ds = [], [], [], [], []
res = {'rounds': {}, 'pooled': {}}
def block(P, Y5, Y4, G, D, seed=7, B=2000):
    k4, k5 = qwk(P, Y4), qwk(P, Y5)
    e1 = D['E1'].values; ok = ~pd.isna(e1); y4d = med4(D)
    kA = qwk(e1[ok].astype(int), y4d[ok])
    rng = np.random.default_rng(seed); uq = np.unique(G); gd = D['Anon_ID'].values
    wm = {s: np.where(G == s)[0] for s in uq}; wr = {s: np.where(gd == s)[0] for s in uq}
    a_, d_, c_ = [], [], []
    for _ in range(B):
        pick = rng.choice(uq, len(uq), replace=True)
        im = np.concatenate([wm[s] for s in pick]); ir = np.concatenate([wr[s] for s in pick])
        a = qwk(P[im], Y4[im]); b = qwk(P[im], Y5[im]); a_.append(a); d_.append(a - b)
        okr = ok[ir]; c_.append(qwk(e1[ir][okr].astype(int), y4d[ir][okr]))
    ex4, w4 = exact_within(P, Y4)
    return {'kappa_model_vs_4': round(k4, 3), 'kappa_model_vs_4_boot95': pc(a_),
            'kappa_model_vs_5': round(k5, 3), 'diff_4_minus_5': round(k4 - k5, 3), 'diff_4_minus_5_boot95': pc(d_),
            'kappa_author_vs_4': round(kA, 3), 'kappa_author_vs_4_boot95': pc(c_),
            'exact_vs_4': ex4, 'within1_vs_4': w4,
            'consensus_changed_share': round(float(np.mean(y4d != D['y'].values.astype(int))), 3)}
for r in (1, 2, 3, 4):
    d = df[df.Round == r].reset_index(drop=True)
    y5 = d['y'].values.astype(int); y4 = med4(d); g = d['Anon_ID'].values
    P = np.concatenate([Q[f'EBMq_r{r}_rep{s}'] for s in range(REPEATS)])
    Y5, Y4, G = np.tile(y5, REPEATS), np.tile(y4, REPEATS), np.tile(g, REPEATS)
    D = pd.concat([d] * REPEATS).reset_index(drop=True) if False else d
    res['rounds'][r] = block(P, Y5, Y4, G, d)
    print('R', r, res['rounds'][r], flush=True)
    Ps.append(P); Y5s.append(Y5); Y4s.append(Y4); Gs.append(G); Ds.append(d)
res['pooled'] = block(np.concatenate(Ps), np.concatenate(Y5s), np.concatenate(Y4s), np.concatenate(Gs), pd.concat(Ds).reset_index(drop=True))
print('pooled', res['pooled'], flush=True)
res['note'] = 'E1 = director (author). Four-rater median of E2-E5, x.5 rounded up. Models not refitted. Bootstrap over students, seed 7, B=2000.'
json.dump(res, open(os.path.join(MYDIR, 'jedm_nonauthor_results.json'), 'w'), indent=1)
