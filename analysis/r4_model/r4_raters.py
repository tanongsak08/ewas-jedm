#!/usr/bin/env python3
"""R4 (Reviewer 2 points 3 and 5): (a) absolute difference between the model's agreement with consensus
and an individual rater's leave-one-out agreement, with a student-level bootstrap CI on the SAME
resamples (replaces the 'two-thirds' ratio); (b) fuller inter-rater statistics: per-rater LOO kappa,
per-rater mean level, distribution of the five-rater spread per round, exact/adjacent agreement."""
import numpy as np, itertools
from r4_lib import *
df = load_factors()   # one rater value is missing for one case-round; handled per rater below
def loo_kappa(d, idx=None):
    """mean over raters of QWK(rater, median of the other four), rows idx"""
    d = d if idx is None else d.iloc[idx]
    ks = []
    for e in RATERS:
        others = [o for o in RATERS if o != e]
        med = np.floor(np.nanmedian(d[others].values.astype(float), axis=1) + 0.5).astype(int)   # x.5 ties round up, as r3 make_panel_reference (tie='up')
        ok = ~d[e].isna().values
        ks.append(qwk(d[e].values[ok].astype(int), med[ok]))
    return float(np.mean(ks)), ks
res = {'rounds': {}, 'pooled': {}}
pooled = {'EBM_P': [], 'y': [], 'g': [], 'd': []}
for r in (1,2,3,4):
    d = df[df.Round == r].reset_index(drop=True); y = d['y'].values.astype(int); g = d['Anon_ID'].values
    S = np.concatenate([load_oof(r, s)['EBM_score'] for s in range(REPEATS)]); P = clip_round(S)
    Y = np.tile(y, REPEATS); G = np.tile(g, REPEATS)
    kE = qwk(P, Y); kL, per = loo_kappa(d)
    # paired bootstrap over students: resample students, take all their rows for both quantities
    rng = np.random.default_rng(7); uq = np.unique(g)
    where_r = {s: np.where(g == s)[0] for s in uq}; where_m = {s: np.where(G == s)[0] for s in uq}
    diffs = []; kEs = []; kLs = []
    for _ in range(2000):
        pick = rng.choice(uq, len(uq), replace=True)
        im = np.concatenate([where_m[s] for s in pick]); ir = np.concatenate([where_r[s] for s in pick])
        a = qwk(P[im], Y[im]); b = loo_kappa(d, ir)[0]; kEs.append(a); kLs.append(b); diffs.append(b - a)
    diffs = np.array(diffs)
    # inter-rater spread
    V = d[RATERS].values.astype(float); spread = np.nanmax(V,1) - np.nanmin(V,1)
    pair = [qwk(d[a].values[~(d[a].isna()|d[b].isna()).values].astype(int), d[b].values[~(d[a].isna()|d[b].isna()).values].astype(int)) for a, b in itertools.combinations(RATERS, 2)]
    res['rounds'][r] = {
        'kappa_model': round(kE, 3), 'kappa_model_boot95': [round(np.percentile(kEs, 2.5),3), round(np.percentile(kEs, 97.5),3)],
        'kappa_rater_LOO': round(kL, 3), 'kappa_rater_LOO_boot95': [round(np.percentile(kLs, 2.5),3), round(np.percentile(kLs, 97.5),3)],
        'rater_minus_model': round(kL - kE, 3), 'rater_minus_model_boot95': [round(np.percentile(diffs, 2.5),3), round(np.percentile(diffs, 97.5),3)],
        'per_rater_LOO': [round(k,3) for k in per], 'per_rater_mean_level': [round(float(np.nanmean(d[e].values.astype(float))),2) for e in RATERS],
        'consensus_mean_level': round(float(y.mean()),2), 'model_mean_level': round(float(P.mean()),2),
        'pairwise_kappa_mean': round(float(np.mean(pair)),3), 'pairwise_kappa_range': [round(min(pair),3), round(max(pair),3)],
        'spread_dist': {f'range_{k}': int((spread == k).sum()) for k in range(0, 5)},
        'all_five_identical': round(float((spread == 0).mean()),3), 'spread_le_1': round(float((spread <= 1).mean()),3),
        'n_cases': int(len(d))}
    pooled['EBM_P'].append(P); pooled['y'].append(Y); pooled['g'].append(G); pooled['d'].append(d)
    print(f"R{r}: model {kE:.3f} rater LOO {kL:.3f} diff {kL-kE:.3f} [{np.percentile(diffs,2.5):.3f},{np.percentile(diffs,97.5):.3f}] spread0 {(spread==0).mean():.2f}")
# pooled
P = np.concatenate(pooled['EBM_P']); Y = np.concatenate(pooled['y']); G = np.concatenate(pooled['g']); D = pd.concat(pooled['d']).reset_index(drop=True)
kE = qwk(P, Y); kL, per = loo_kappa(D)
rng = np.random.default_rng(7); uq = np.unique(G); gD = D['Anon_ID'].values
where_m = {s: np.where(G == s)[0] for s in uq}; where_r = {s: np.where(gD == s)[0] for s in uq}
diffs = []
for _ in range(2000):
    pick = rng.choice(uq, len(uq), replace=True)
    im = np.concatenate([where_m[s] for s in pick]); ir = np.concatenate([where_r[s] for s in pick])
    diffs.append(loo_kappa(D, ir)[0] - qwk(P[im], Y[im]))
V = D[RATERS].values.astype(float); spread = np.nanmax(V,1) - np.nanmin(V,1)
res['pooled'] = {'kappa_model': round(kE,3), 'kappa_rater_LOO': round(kL,3), 'rater_minus_model': round(kL-kE,3),
                 'rater_minus_model_boot95': [round(float(np.percentile(diffs,2.5)),3), round(float(np.percentile(diffs,97.5)),3)],
                 'per_rater_LOO': [round(k,3) for k in per], 'all_five_identical': round(float((spread==0).mean()),3),
                 'spread_le_1': round(float((spread<=1).mean()),3), 'spread_dist': {f'range_{k}': int((spread==k).sum()) for k in range(5)},
                 'n_case_rounds': int(len(D))}
res['note'] = ('LOO: each rater against the median of the other four (an x.5 median is rounded up, as in the R3 panel reference). '
               'Bootstrap: 2,000 resamples of students; each resample carries all of a student\'s rows for both the '
               'model (out-of-fold, 3 repeats) and the raters, so the difference is paired.')
save_json(res, 'raters_results.json'); print('pooled', res['pooled'])
