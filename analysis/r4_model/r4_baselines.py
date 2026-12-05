#!/usr/bin/env python3
"""R4 (Reviewer 1, Obs. 1): simple baselines under the SAME subject-isolated folds and seeds as r3_model,
plus paired bootstrap differences EBM minus baseline. Also recomputes the pooled C-index over all
pooled out-of-fold rows (r3 summarise used a 1,000-row subset).
usage: r4_baselines.py run      -> baselines_oof.npz
       r4_baselines.py summarise-> baselines_results.json"""
import sys, numpy as np, pandas as pd, os
from r4_lib import *
def run():
    df = load_factors(); out = {}
    for r in (1,2,3,4):
        d = df[df.Round == r].reset_index(drop=True)
        X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values
        for rep in range(REPEATS):
            seed = 100 + rep
            for M in (Linear, Rule, Prevalence):
                s = np.zeros(len(y))
                for te in folds_idx(g, seed, FOLDS):
                    s[te] = M().fit(X[~te], y[~te]).score(X[te])
                out[f'{M.name}_r{r}_rep{rep}'] = s
            # rule continuous score (for AUROC/C-index): standardisation from the training fold
            s = np.zeros(len(y))
            for te in folds_idx(g, seed, FOLDS):
                s[te] = Rule().fit(X[~te], y[~te]).continuous(X[te])
            out[f'RuleCont_r{r}_rep{rep}'] = s
            oof = load_oof(r, rep); assert (oof['y'] == y).all() and (oof['groups'] == g).all(), 'fold data mismatch'
        print('round', r, 'done', flush=True)
    np.savez(os.path.join(HERE, 'baselines_oof.npz'), **out); print('saved')

def summarise():
    df = load_factors(); B = np.load(os.path.join(HERE, 'baselines_oof.npz'))
    res = {'rounds': {}, 'pooled': {}}
    pooledS = {k: [] for k in ('EBM','Linear','Rule','Prevalence','RuleCont','OrdLogit','RF')}; pooledY = []; pooledG = []
    for r in (1,2,3,4):
        d = df[df.Round == r].reset_index(drop=True); y = d['y'].values.astype(int); g = d['Anon_ID'].values; yb = (y >= HIGH).astype(int)
        R = {}
        S = {k: np.concatenate([(load_oof(r, s)[f'{k}_score'] if k in ('EBM','OrdLogit','RF') else B[f'{k}_r{r}_rep{s}']) for s in range(REPEATS)])
             for k in pooledS}
        Y = np.tile(y, REPEATS); G = np.tile(g, REPEATS); YB = np.tile(yb, REPEATS)
        for k in ('EBM','OrdLogit','RF','Linear','Rule','Prevalence'):
            P = clip_round(S[k]); per = [qwk(clip_round(S[k][i*len(y):(i+1)*len(y)]), y) for i in range(REPEATS)]
            lo, hi, _ = cluster_boot(lambda i: qwk(P[i], Y[i]), G)
            cont = S['RuleCont'] if k == 'Rule' else S[k]
            R[k] = {'QWK_mean': round(float(np.mean(per)), 3), 'QWK_boot95': [round(lo,3), round(hi,3)],
                    'MAE': round(float(np.mean(np.abs(P - Y))), 3), 'AdjAcc': round(float(np.mean(np.abs(P - Y) <= 1)), 3),
                    'AUROC_high': (round(auroc(cont, YB), 3) if k != 'Prevalence' else None),
                    'Cindex': (round(cindex_fast(cont, Y), 3) if k != 'Prevalence' else None)}
        # paired differences EBM - baseline (same students resampled)
        D = {}
        PE = clip_round(S['EBM'])
        for k in ('Linear','Rule','OrdLogit','RF'):
            PK = clip_round(S[k])
            lo, hi, vals = cluster_boot(lambda i: qwk(PE[i], Y[i]) - qwk(PK[i], Y[i]), G)
            D[f'EBM_minus_{k}'] = {'diff': round(R['EBM']['QWK_mean'] - R[k]['QWK_mean'], 3), 'boot95': [round(lo,3), round(hi,3)],
                                   'P_diff_le_0': round(float((vals <= 0).mean()), 3)}
        res['rounds'][r] = {'models': R, 'paired_diff': D, 'prevalence_high': round(float(yb.mean()), 3),
                            'modal_level': int(np.bincount(y).argmax())}
        for k in pooledS: pooledS[k].append(S[k])
        pooledY.append(Y); pooledG.append(G)
        print(f'R{r}: ' + ' | '.join(f"{k} {R[k]['QWK_mean']} {R[k]['QWK_boot95']}" for k in R))
    Y = np.concatenate(pooledY); G = np.concatenate(pooledG); YB = (Y >= HIGH).astype(int)
    for k in ('EBM','OrdLogit','RF','Linear','Rule','Prevalence'):
        S = np.concatenate(pooledS[k]); P = clip_round(S); cont = np.concatenate(pooledS['RuleCont']) if k == 'Rule' else S
        lo, hi, _ = cluster_boot(lambda i: qwk(P[i], Y[i]), G)
        res['pooled'][k] = {'QWK': round(qwk(P, Y), 3), 'QWK_boot95': [round(lo,3), round(hi,3)],
                            'AUROC_high': (round(auroc(cont, YB), 3) if k != 'Prevalence' else None),
                            'Cindex_all_rows': (round(cindex_fast(cont, Y), 3) if k != 'Prevalence' else None)}
    PE = clip_round(np.concatenate(pooledS['EBM']))
    for k in ('Linear','Rule','OrdLogit','RF'):
        PK = clip_round(np.concatenate(pooledS[k]))
        lo, hi, vals = cluster_boot(lambda i: qwk(PE[i], Y[i]) - qwk(PK[i], Y[i]), G)
        res['pooled'][f'EBM_minus_{k}'] = {'diff': round(res['pooled']['EBM']['QWK'] - res['pooled'][k]['QWK'], 3),
                                           'boot95': [round(lo,3), round(hi,3)], 'P_diff_le_0': round(float((vals <= 0).mean()), 3)}
    res['note'] = ('Linear = ordinary least squares on the eight factors, regression-then-round; Rule = unit-weight sum of '
                   'signed standardised factors (signs fixed a priori, no fitted weights) with training-fold quantile cut-points; '
                   'Prevalence = modal training level. All under the r3 folds (10-fold subject-isolated x 3 repeats, seeds 100-102). '
                   'Paired differences: student-level bootstrap of the difference in QWK on identical resamples.')
    save_json(res, 'baselines_results.json'); print('pooled', {k: v for k, v in res['pooled'].items()})
if __name__ == '__main__': run() if sys.argv[1] == 'run' else summarise()
