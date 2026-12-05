#!/usr/bin/env python3
"""Paper 3 for JEDM (Dec 2026): extra analyses requested by the IEEE Access reviewers.
Same data, folds (10-fold subject-isolated x 3 repeats, seeds 100-102) and helpers as ../r4_model.
Runs on the Mac only (student records stay on the machine).

usage:
  python jedm_extra.py quantile   -> ebm_quantile_oof.npz   (refits EBM per fold, ~10 min)
  python jedm_extra.py summary    -> jedm_extra_results.json (needs ebm_quantile_oof.npz)

Parts of the summary
  0  check: recomputed pooled QWK of EBM and Rule must equal ../r4_model/baselines_results.json
  1  consensus class distribution per round
  2  confusion matrices (mean counts over 3 repeats) for EBM (deployed decoding), EBM with
     quantile decoding, and the unit-weight rule; pooled and per round
  3  per-level agreement (exact, within one level) for models and for raters (leave-one-out)
  4  decoding-matched comparison: EBM scores decoded with the rule's training-fold quantile
     cut-points; QWK with student-cluster bootstrap CI and paired differences vs rule and vs EBM
  5  alert rates by sex and income tier with student-cluster bootstrap CIs
"""
import sys, os, json, numpy as np, pandas as pd
MYDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(MYDIR, '..', 'r4_model'))
from r4_lib import *          # FEATURES, folds_idx, load_factors, load_oof, fit_ebm, Rule, qwk, cluster_boot, clip_round, HIGH, REPEATS, FOLDS, RATERS, load_demographics
HERE = MYDIR                  # r4_lib also defines HERE; keep outputs in this folder

OUT_NPZ = os.path.join(HERE, 'ebm_quantile_oof.npz')

def quantile_levels(train_scores, ytr, test_scores):
    cum = np.cumsum(np.bincount(ytr, minlength=6)[1:5]) / len(ytr)
    cuts = np.quantile(train_scores, cum)
    return (1 + (test_scores[:, None] > cuts[None, :]).sum(1)).astype(int)

def run_quantile():
    df = load_factors(); out = {}
    for r in (1, 2, 3, 4):
        d = df[df.Round == r].reset_index(drop=True)
        X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values
        for rep in range(REPEATS):
            lev = np.zeros(len(y), int); sc = np.zeros(len(y))
            for te in folds_idx(g, 100 + rep, FOLDS):
                m = fit_ebm(X[~te], y[~te])
                s_tr, s_te = m.predict(X[~te]), m.predict(X[te])
                lev[te] = quantile_levels(s_tr, y[~te], s_te); sc[te] = s_te
            oof = load_oof(r, rep); assert (oof['y'] == y).all() and (oof['groups'] == g).all(), 'fold data mismatch'
            out[f'EBMq_r{r}_rep{rep}'] = lev; out[f'EBMscore_refit_r{r}_rep{rep}'] = sc
            print('round', r, 'rep', rep, 'done', flush=True)
    np.savez(OUT_NPZ, **out); print('saved', OUT_NPZ)

def cm(y, p):
    M = np.zeros((5, 5)); 
    for a, b in zip(y, p): M[a-1, b-1] += 1
    return M

def per_level(y, p):
    res = {}
    for L in range(1, 6):
        k = y == L
        res[L] = {'n': int(k.sum()), 'exact': round(float(np.mean(p[k] == L)), 3) if k.any() else None,
                  'within1': round(float(np.mean(np.abs(p[k] - L) <= 1)), 3) if k.any() else None,
                  'mean_pred': round(float(np.mean(p[k])), 2) if k.any() else None}
    return res

def summary():
    df = load_factors(); B = np.load(os.path.join(HERE, '..', 'r4_model', 'baselines_oof.npz')); Q = np.load(OUT_NPZ)
    base = json.load(open(os.path.join(HERE, '..', 'r4_model', 'baselines_results.json')))
    res = {'note': __doc__.strip().splitlines()[0], 'rounds': {}, 'pooled': {}}
    P = {k: [] for k in ('y', 'g', 'case', 'EBM', 'EBMq', 'Rule', 'p_high')}
    for r in (1, 2, 3, 4):
        d = df[df.Round == r].reset_index(drop=True); y = d['y'].values.astype(int); g = d['Anon_ID'].values
        ebm = np.concatenate([clip_round(load_oof(r, s)['EBM_score']) for s in range(REPEATS)])
        ph = np.concatenate([load_oof(r, s)['EBM_p_platt'] for s in range(REPEATS)])
        rule = np.concatenate([B[f'Rule_r{r}_rep{s}'].astype(int) for s in range(REPEATS)])
        ebmq = np.concatenate([Q[f'EBMq_r{r}_rep{s}'] for s in range(REPEATS)])
        Y = np.tile(y, REPEATS); G = np.tile(g, REPEATS); C = np.tile(d['Case_ID'].values, REPEATS)
        R = {'class_counts': {L: int((y == L).sum()) for L in range(1, 6)}}
        for name, p in (('EBM', ebm), ('EBM_quantile', ebmq), ('Rule', rule)):
            R[name] = {'QWK': round(qwk(Y, p), 3), 'confusion_mean_counts': (cm(Y, p) / REPEATS).round(1).tolist(),
                       'per_level': per_level(Y, p), 'pred_level_share': {L: round(float(np.mean(p == L)), 3) for L in range(1, 6)}}
        res['rounds'][r] = R
        for k, v in (('y', Y), ('g', G), ('case', C), ('EBM', ebm), ('EBMq', ebmq), ('Rule', rule), ('p_high', ph)): P[k].append(v)
    P = {k: np.concatenate(v) for k, v in P.items()}
    Y, G = P['y'], P['g']
    # 0 check against the published values
    chk = {'EBM_QWK': round(qwk(Y, P['EBM']), 3), 'Rule_QWK': round(qwk(Y, P['Rule']), 3),
           'published_EBM': base['pooled']['EBM']['QWK'], 'published_Rule': base['pooled']['Rule']['QWK']}
    chk['ok'] = abs(chk['EBM_QWK'] - chk['published_EBM']) < 0.002 and abs(chk['Rule_QWK'] - chk['published_Rule']) < 0.002
    # refit EBM scores must reproduce the published out-of-fold EBM scores (same folds, random_state=42)
    dev = max(float(np.max(np.abs(Q[f'EBMscore_refit_r{r}_rep{s}'] - load_oof(r, s)['EBM_score']))) for r in (1,2,3,4) for s in range(REPEATS))
    chk['max_abs_diff_refit_vs_published_EBM_score'] = round(dev, 6); chk['ok'] = chk['ok'] and dev < 1e-6
    res['check_against_published'] = chk
    if not chk['ok']: print('CHECK FAILED', chk); sys.exit(1)
    # 2-4 pooled
    for name, k in (('EBM', 'EBM'), ('EBM_quantile', 'EBMq'), ('Rule', 'Rule')):
        lo, hi, _ = cluster_boot(lambda idx: qwk(Y[idx], P[k][idx]), G)
        res['pooled'][name] = {'QWK': round(qwk(Y, P[k]), 3), 'QWK_boot95': [round(lo, 3), round(hi, 3)],
                               'confusion_mean_counts': (cm(Y, P[k]) / REPEATS).round(1).tolist(), 'per_level': per_level(Y, P[k])}
    for a, b in (('EBMq', 'Rule'), ('EBMq', 'EBM'), ('EBM', 'Rule')):
        diff = qwk(Y, P[a]) - qwk(Y, P[b]); lo, hi, vals = cluster_boot(lambda idx: qwk(Y[idx], P[a][idx]) - qwk(Y[idx], P[b][idx]), G)
        res['pooled'][f'{a}_minus_{b}'] = {'diff': round(diff, 3), 'boot95': [round(lo, 3), round(hi, 3)], 'P_diff_le_0': round(float(np.mean(vals <= 0)), 3)}
    res['pooled']['class_counts_case_rounds'] = {L: int((Y == L).sum() / REPEATS) for L in range(1, 6)}
    # 3 raters: each rater vs median of the other four (x.5 rounds up), per level of that reference
    rr = {L: {'n': 0, 'exact': 0, 'within1': 0} for L in range(1, 6)}
    for _, row in df.iterrows():
        for e in RATERS:
            if pd.isna(row[e]): continue
            others = [row[o] for o in RATERS if o != e and not pd.isna(row[o])]
            ref = int(np.floor(np.median(others) + 0.5)); v = int(row[e])
            rr[ref]['n'] += 1; rr[ref]['exact'] += int(v == ref); rr[ref]['within1'] += int(abs(v - ref) <= 1)
    res['pooled']['raters_LOO_per_level'] = {L: {'n': x['n'], 'exact': round(x['exact'] / x['n'], 3) if x['n'] else None,
                                                'within1': round(x['within1'] / x['n'], 3) if x['n'] else None} for L, x in rr.items()}
    # 5 alert rates by subgroup
    dem = load_demographics(); m = pd.DataFrame({'Case_ID': P['case']}).merge(dem, on='Case_ID', how='left')
    assert m['Gender'].notna().all(), 'demographic merge failed'
    alerts = {}
    for attr in ('Gender', 'IncomeTier'):
        for grp in sorted(m[attr].unique()):
            k = (m[attr] == grp).values; yk, gk = Y[k], G[k]
            row = {'n_case_rounds': int(k.sum() / REPEATS), 'n_students': int(len(np.unique(gk)))}
            for lab, vec in (('consensus_L45', (yk >= HIGH).astype(float)), ('EBM_flag_L45', (P['EBM'][k] >= HIGH).astype(float)),
                             ('EBM_mean_p_high', P['p_high'][k]), ('Rule_flag_L45', (P['Rule'][k] >= HIGH).astype(float)),
                             ('EBMq_flag_L45', (P['EBMq'][k] >= HIGH).astype(float))):
                lo, hi, _ = cluster_boot(lambda idx: float(np.mean(vec[idx])), gk, B=1000)
                row[lab] = [round(float(np.mean(vec)), 3), round(lo, 3), round(hi, 3)]
            alerts[f'{attr}={grp}'] = row
    res['pooled']['alert_rates_with_CI'] = alerts
    # flagging rule (level >= 4) operating characteristics, pooled, mean over repeats
    yb = Y >= HIGH; ops = {}
    for name, k in (('EBM', 'EBM'), ('EBM_quantile', 'EBMq'), ('Rule', 'Rule')):
        f = P[k] >= HIGH; tp = int((f & yb).sum()); fp = int((f & ~yb).sum()); fn = int((~f & yb).sum()); tn = int((~f & ~yb).sum())
        ops[name] = {'flagged_per_repeat': round((tp + fp) / REPEATS, 1), 'consensus_high_per_repeat': round(int(yb.sum()) / REPEATS, 1),
                     'sensitivity': round(tp / (tp + fn), 3), 'specificity': round(tn / (tn + fp), 3), 'PPV': round(tp / (tp + fp), 3) if tp + fp else None}
    res['pooled']['flagging_level4plus'] = ops
    json.dump(res, open(os.path.join(HERE, 'jedm_extra_results.json'), 'w'), indent=1, default=int)
    print('saved jedm_extra_results.json; check', chk)

if __name__ == '__main__':
    {'quantile': run_quantile, 'summary': summary}[sys.argv[1]]()
