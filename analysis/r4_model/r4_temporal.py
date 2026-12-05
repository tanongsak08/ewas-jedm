#!/usr/bin/env python3
"""R4 (Reviewer 2 point 4): year-based holdout. For each round: train on academic years <= Y-1, test on
year Y, for Y in 2566, 2567 (Thai years = 2023, 2024); 'strict' variant also removes from the
training set every student who appears in the test year. EBM and the Linear baseline. Resumable per round.
usage: r4_temporal.py <round>   |   r4_temporal.py summarise"""
import sys, os, numpy as np
from r4_lib import *
YEARS = [2566, 2567]
def run(r):
    df = load_factors(); d = df[df.Round == r].reset_index(drop=True)
    X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values; yr = d['Academic_Year'].values.astype(int)
    out = {}
    for Y in YEARS:
        te = yr == Y
        for variant in ('plain', 'strict'):
            tr = yr < Y
            if variant == 'strict': tr = tr & ~np.isin(g, g[te])
            m = fit_ebm(X[tr], y[tr]); L = Linear().fit(X[tr], y[tr]); Rl = Rule().fit(X[tr], y[tr])
            out[f'{Y}_{variant}_EBM'] = m.predict(X[te]); out[f'{Y}_{variant}_Linear'] = L.score(X[te]); out[f'{Y}_{variant}_Rule'] = Rl.score(X[te]); out[f'{Y}_{variant}_RuleCont'] = Rl.continuous(X[te])
            out[f'{Y}_{variant}_y'] = y[te]; out[f'{Y}_{variant}_g'] = g[te]; out[f'{Y}_{variant}_ntrain'] = np.array([tr.sum()])
            print(f'R{r} test {Y} {variant}: train {tr.sum()} test {te.sum()} EBM qwk {qwk(clip_round(out[f"{Y}_{variant}_EBM"]), y[te]):.3f}', flush=True)
    np.savez(os.path.join(HERE, f'temporal_r{r}.npz'), **out)
def summarise():
    res = {'by_round': {}, 'pooled': {}, 'note': 'train on academic years before the test year; strict = students present in the test year removed from training'}
    pool = {}
    for r in (1,2,3,4):
        Z = np.load(os.path.join(HERE, f'temporal_r{r}.npz'), allow_pickle=True); res['by_round'][r] = {}
        for Y in YEARS:
            for v in ('plain','strict'):
                y = Z[f'{Y}_{v}_y']; key = f'{Y}_{v}'
                row = {'n_train': int(Z[f'{Y}_{v}_ntrain'][0]), 'n_test': int(len(y))}
                for M in ('EBM','Linear','Rule'):
                    s = Z[f'{Y}_{v}_{M}']; c = Z[f'{Y}_{v}_RuleCont'] if M == 'Rule' else s; row[f'{M}_QWK'] = round(qwk(clip_round(s), y), 3)
                    row[f'{M}_AUROC'] = round(auroc(c, (y >= HIGH).astype(int)), 3) if 0 < (y >= HIGH).sum() < len(y) else None
                    pool.setdefault((Y, v, M), []).append((s, y, Z[f'{Y}_{v}_g'], c))
                res['by_round'][r][key] = row
    for (Y, v, M), L in pool.items():
        s = np.concatenate([a for a, _, _, _ in L]); y = np.concatenate([b for _, b, _, _ in L]); g = np.concatenate([c for _, _, c, _ in L]); cc = np.concatenate([d for _, _, _, d in L])
        P = clip_round(s); lo, hi, _ = cluster_boot(lambda i: qwk(P[i], y[i]), g, B=1000)
        res['pooled'][f'{Y}_{v}_{M}'] = {'QWK': round(qwk(P, y), 3), 'QWK_boot95': [round(lo,3), round(hi,3)], 'n_test_rows': int(len(y)),
                                         'AUROC': round(auroc(cc, (y >= HIGH).astype(int)), 3)}
    # all three test years pooled (each year predicted by a model that never saw it)
    for v in ('plain','strict'):
        for M in ('EBM','Linear','Rule'):
            L = [x for (Y, vv, MM), lst in pool.items() if vv == v and MM == M for x in lst]
            s = np.concatenate([a for a, _, _, _ in L]); y = np.concatenate([b for _, b, _, _ in L]); g = np.concatenate([c for _, _, c, _ in L]); cc = np.concatenate([d for _, _, _, d in L])
            P = clip_round(s); lo, hi, _ = cluster_boot(lambda i: qwk(P[i], y[i]), g, B=1000)
            res['pooled'][f'allyears_{v}_{M}'] = {'QWK': round(qwk(P, y), 3), 'QWK_boot95': [round(lo,3), round(hi,3)], 'n_test_rows': int(len(y)), 'AUROC': round(auroc(cc, (y >= HIGH).astype(int)), 3)}
    save_json(res, 'temporal_results.json')
    for k, v in res['pooled'].items(): print(k, v)
if __name__ == '__main__': summarise() if sys.argv[1] == 'summarise' else run(int(sys.argv[1]))
