#!/usr/bin/env python3
"""Step 2 (R4 revision: years 2564-2567, 203 cases): evaluate the deployed 8-factor model under subject-isolated repeated
10-fold cross-validation, with nested probability calibration, bootstrap CIs and two
sanity-check baselines on the same eight factors.

Resumable: python3 run_cv_r3.py <round> <repeat>      -> writes oof/round{r}_rep{s}.npz
           python3 run_cv_r3.py summarise             -> cv_results.json + cv_tables.md

Design (identical for all three models)
  folds     : 10 subject-isolated folds (all semesters of a student fall in one fold),
              built from a shuffled student list, seed = 100 + repeat; repeats 0,1,2
  target    : consensus monitoring priority 1-5 (median of five raters)
  decoding  : continuous prediction clipped to [1,5] and rounded to the nearest level
  EBM       : interpret ExplainableBoostingRegressor(interactions=10, outer_bags=4, random_state=42)
  OrdLogit  : mord LogisticAT(alpha=1.0) on standardised inputs (native ordinal baseline)
  RF        : sklearn RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42)
  calibration (EBM only, nested): within each outer training fold an inner 5-fold
              subject-isolated CV produces out-of-fold continuous scores; the calibrator is fitted
              on those scores and applied to the outer test fold, so no test case ever informs
              its own calibrator.
                rating remap : isotonic score -> consensus level, then clip-round  (Table 12)
                p_high       : P(level >= 4) via isotonic, and via Platt (logistic) scaling
"""
import numpy as np, pandas as pd, json, os, sys, time, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
OOF  = os.path.join(HERE, 'oof'); os.makedirs(OOF, exist_ok=True)
FEATURES = ['att_rate','absences','consec_absence','days_late','behavior_score',
            'conduct_incidents','score_avg','failing_subjects']
FOLDS, INNER, REPEATS, HIGH = 10, 5, 3, 4
EBM_PARAMS = dict(interactions=10, outer_bags=4, random_state=42)

def folds_idx(groups, seed, K):
    rng = np.random.default_rng(seed); uq = np.unique(groups); rng.shuffle(uq)
    fl = [[] for _ in range(K)]
    for i, g in enumerate(uq): fl[i % K].append(g)
    return [np.isin(groups, f) for f in fl]

def clip_round(p): return np.clip(np.rint(p), 1, 5).astype(int)

class EBM:
    name = 'EBM'
    def fit(self, X, y):
        from interpret.glassbox import ExplainableBoostingRegressor
        self.m = ExplainableBoostingRegressor(**EBM_PARAMS).fit(X, y.astype(float)); return self
    def score(self, X): return self.m.predict(X)
class OrdLogit:
    name = 'OrdLogit'
    def fit(self, X, y):
        from mord import LogisticAT
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.m = LogisticAT(alpha=1.0).fit((X - self.mu) / self.sd, y.astype(int)); return self
    def score(self, X): return self.m.predict((X - self.mu) / self.sd).astype(float)
class RF:
    name = 'RF'
    def fit(self, X, y):
        from sklearn.ensemble import RandomForestRegressor
        self.m = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X, y.astype(float)); return self
    def score(self, X): return self.m.predict(X)
MODELS = [EBM, OrdLogit, RF]

def nested_scores(M, X, y, g, seed):
    """inner OOF continuous scores on the training fold, for fitting calibrators."""
    s = np.zeros(len(y))
    for te in folds_idx(g, seed, INNER):
        s[te] = M().fit(X[~te], y[~te]).score(X[te])
    return s

def run_round_repeat(r, rep):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    df = pd.read_csv(os.path.join(HERE, 'factors_by_round.csv'))
    d = df[df.Round == r].reset_index(drop=True)
    X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values
    seed = 100 + rep
    out = {'y': y, 'groups': g, 'case': d['Case_ID'].values, 'fold': np.zeros(len(y), int)}
    for M in MODELS: out[f'{M.name}_score'] = np.zeros(len(y))
    out['EBM_iso_level'] = np.zeros(len(y)); out['EBM_p_iso'] = np.zeros(len(y)); out['EBM_p_platt'] = np.zeros(len(y))
    t0 = time.time()
    for k, te in enumerate(folds_idx(g, seed, FOLDS)):
        tr = ~te; out['fold'][te] = k
        for M in MODELS:
            out[f'{M.name}_score'][te] = M().fit(X[tr], y[tr]).score(X[te])
        # nested calibration for the EBM
        s_in = nested_scores(EBM, X[tr], y[tr], g[tr], seed * 10 + k)
        iso_lvl = IsotonicRegression(out_of_bounds='clip').fit(s_in, y[tr].astype(float))
        iso_p   = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(s_in, (y[tr] >= HIGH).astype(float))
        platt   = LogisticRegression(C=1e6, max_iter=1000).fit(s_in.reshape(-1, 1), (y[tr] >= HIGH).astype(int))
        s_te = out['EBM_score'][te]
        out['EBM_iso_level'][te] = iso_lvl.predict(s_te)
        out['EBM_p_iso'][te]     = iso_p.predict(s_te)
        out['EBM_p_platt'][te]   = platt.predict_proba(s_te.reshape(-1, 1))[:, 1]
        print(f'  R{r} rep{rep} fold {k+1}/{FOLDS} ({time.time()-t0:.0f}s)', flush=True)
    np.savez(os.path.join(OOF, f'round{r}_rep{rep}.npz'), **out)
    print(f'saved round{r}_rep{rep}.npz')

# ---------------- metrics ----------------
def qwk(a, b, N=5):
    O = np.zeros((N, N))
    for x, yy in zip(a, b): O[int(x)-1, int(yy)-1] += 1
    w = np.fromfunction(lambda i, j: ((i-j)**2)/((N-1)**2), (N, N))
    e = np.outer(O.sum(1), O.sum(0)) / O.sum(); den = (w*e).sum()
    return float(1 - (w*O).sum()/den) if den > 0 else 0.0
def mae(a, b): return float(np.mean(np.abs(a-b)))
def adj(a, b): return float(np.mean(np.abs(a-b) <= 1))
def spearman(a, b):
    from scipy.stats import spearmanr; return float(spearmanr(a, b).correlation)
def auroc(score, yb):
    from sklearn.metrics import roc_auc_score; return float(roc_auc_score(yb, score))
def cindex(score, y):
    """ordinal concordance: fraction of comparable pairs (y_i != y_j) ordered correctly, ties = 0.5"""
    n = len(y); conc = tot = 0.0
    for i in range(n):
        for j in range(i+1, n):
            if y[i] == y[j]: continue
            tot += 1
            if score[i] == score[j]: conc += 0.5
            elif (score[i] > score[j]) == (y[i] > y[j]): conc += 1
    return float(conc/tot)
def cindex_all(score, y):
    """concordance over ALL pooled rows (rank-based, exact; replaces the 1,000-row subset used in R3)"""
    score = np.asarray(score, float); y = np.asarray(y, int); conc = tot = 0.0
    for a in np.unique(y):
        for b in np.unique(y):
            if a >= b: continue
            sa, sb = np.sort(score[y == a]), score[y == b]; tot += len(sa) * len(sb)
            gt = np.searchsorted(sa, sb, side='left').sum(); ge = np.searchsorted(sa, sb, side='right').sum()
            conc += gt + 0.5 * (ge - gt)
    return float(conc / tot)
def brier(p, yb): return float(np.mean((p-yb)**2))
def ece(p, yb, bins=10):
    edges = np.linspace(0, 1, bins+1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.sum(): e += m.mean() * abs(p[m].mean() - yb[m].mean())
    return float(e)
def cal_slope_intercept(p, yb):
    """logistic recalibration of logit(p): slope 1 & intercept 0 = perfectly calibrated"""
    from sklearn.linear_model import LogisticRegression
    pc = np.clip(p, 1e-4, 1-1e-4); lg = np.log(pc/(1-pc)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lg, yb)
    return float(m.coef_[0, 0]), float(m.intercept_[0])

def cluster_boot(fn, groups, B=2000, seed=7):
    """percentile CI of a statistic over student-level resampling; fn(idx)->value"""
    rng = np.random.default_rng(seed); uq = np.unique(groups)
    where = {g: np.where(groups == g)[0] for g in uq}; vals = []
    for _ in range(B):
        idx = np.concatenate([where[g] for g in rng.choice(uq, len(uq), replace=True)])
        vals.append(fn(idx))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def summarise():
    res = {'design': {'folds': FOLDS, 'inner_folds': INNER, 'repeats': REPEATS, 'seeds': [100+s for s in range(REPEATS)],
                      'features': FEATURES, 'ebm_params': EBM_PARAMS, 'high_threshold': HIGH, 'bootstrap': '2000 student-level resamples'},
           'rounds': {}}
    for r in (1, 2, 3, 4):
        reps = [np.load(os.path.join(OOF, f'round{r}_rep{s}.npz'), allow_pickle=True) for s in range(REPEATS)]
        y = reps[0]['y']; g = reps[0]['groups']; yb = (y >= HIGH).astype(int)
        R = {}
        for M in MODELS:
            per = [qwk(clip_round(d[f'{M.name}_score']), y) for d in reps]
            # bootstrap on the pooled OOF of all repeats (each student resampled with all its rows x repeats)
            S = np.concatenate([d[f'{M.name}_score'] for d in reps]); Y = np.tile(y, REPEATS); G = np.tile(g, REPEATS)
            P = clip_round(S)
            lo, hi = cluster_boot(lambda i: qwk(P[i], Y[i]), G)
            R[M.name] = {'QWK_mean': round(float(np.mean(per)), 3), 'QWK_sd_repeats': round(float(np.std(per, ddof=1)), 3),
                         'QWK_halfwidth_repeats': round(float(1.96*np.std(per, ddof=1)/np.sqrt(REPEATS)), 3),
                         'QWK_repeats': [round(q, 3) for q in per], 'QWK_boot95': [round(lo, 3), round(hi, 3)],
                         'MAE': round(float(np.mean([mae(clip_round(d[f'{M.name}_score']), y) for d in reps])), 3),
                         'AdjAcc': round(float(np.mean([adj(clip_round(d[f'{M.name}_score']), y) for d in reps])), 3),
                         'Spearman': round(float(np.mean([spearman(d[f'{M.name}_score'], y) for d in reps])), 3),
                         'AUROC_high': round(float(np.mean([auroc(d[f'{M.name}_score'], yb) for d in reps])), 3),
                         'Cindex': round(float(np.mean([cindex(d[f'{M.name}_score'], y) for d in reps])), 3)}
        # calibration (EBM)
        kiso = [qwk(clip_round(d['EBM_iso_level']), y) for d in reps]
        C = {'QWK_raw': R['EBM']['QWK_mean'], 'QWK_iso_remap': round(float(np.mean(kiso)), 3),
             'dQWK': round(float(np.mean(kiso)) - R['EBM']['QWK_mean'], 3)}
        for key in ('EBM_p_iso', 'EBM_p_platt'):
            P = np.concatenate([d[key] for d in reps]); Y = np.tile(yb, REPEATS); G = np.tile(g, REPEATS)
            sl, ic = cal_slope_intercept(P, Y)
            blo, bhi = cluster_boot(lambda i: brier(P[i], Y[i]), G)
            C[key.replace('EBM_p_', '')] = {'Brier': round(brier(P, Y), 4), 'Brier_boot95': [round(blo, 4), round(bhi, 4)],
                                            'ECE10': round(ece(P, Y), 4), 'slope': round(sl, 3), 'intercept': round(ic, 3),
                                            'AUROC': round(auroc(P, Y), 3), 'mean_p': round(float(P.mean()), 4)}
        C['prevalence_high'] = round(float(yb.mean()), 4); C['Brier_prevalence_baseline'] = round(float(yb.mean()*(1-yb.mean())), 4)
        C['alerts_pred_L45_mean'] = round(float(np.mean([(clip_round(d['EBM_score']) >= HIGH).sum() for d in reps])), 1)
        C['alerts_consensus_L45'] = int(yb.sum())
        # operating characteristics of three flagging rules against consensus level >= 4
        def opchar(flag):
            tp = float((flag & (yb == 1)).sum()); fp = float((flag & (yb == 0)).sum()); fn = float((~flag & (yb == 1)).sum()); tn = float((~flag & (yb == 0)).sum())
            return {'flagged': int(flag.sum()), 'sens': round(tp/(tp+fn), 3), 'spec': round(tn/(tn+fp), 3), 'PPV': round(tp/max(tp+fp, 1), 3)}
        O = {}
        for name, flags in (('level_ge4', [clip_round(d['EBM_score']) >= HIGH for d in reps]),
                            ('p_platt_ge_0.5', [d['EBM_p_platt'] >= 0.5 for d in reps]),
                            ('p_platt_ge_0.3', [d['EBM_p_platt'] >= 0.3 for d in reps]),
                            ('p_platt_ge_prev', [d['EBM_p_platt'] >= yb.mean() for d in reps])):
            vals = [opchar(f) for f in flags]
            O[name] = {k: round(float(np.mean([v[k] for v in vals])), 3) for k in vals[0]}
        C['operating'] = O
        res['rounds'][r] = {'n': int(len(y)), 'y_dist': {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
                            'models': R, 'calibration': C}
        print(f'R{r}: ' + ' | '.join(f"{m} {R[m]['QWK_mean']} [{R[m]['QWK_boot95'][0]},{R[m]['QWK_boot95'][1]}]" for m in R) +
              f" | iso remap {C['QWK_iso_remap']} | Brier iso {C['iso']['Brier']} platt {C['platt']['Brier']} ECE {C['iso']['ECE10']}/{C['platt']['ECE10']}")
    # pooled EBM (all rounds, all repeats)
    S, Y, G, PI = [], [], [], []
    for r in (1, 2, 3, 4):
        for s in range(REPEATS):
            d = np.load(os.path.join(OOF, f'round{r}_rep{s}.npz'), allow_pickle=True)
            S.append(d['EBM_score']); Y.append(d['y']); G.append(d['groups']); PI.append(d['EBM_p_iso'])
    S, Y, G, PI = map(np.concatenate, (S, Y, G, PI)); P = clip_round(S); YB = (Y >= HIGH).astype(int)
    lo, hi = cluster_boot(lambda i: qwk(P[i], Y[i]), G)
    pooled_rep = [qwk(clip_round(np.concatenate([np.load(os.path.join(OOF, f'round{r}_rep{s}.npz'))['EBM_score'] for r in (1,2,3,4)])),
                      np.concatenate([np.load(os.path.join(OOF, f'round{r}_rep{s}.npz'))['y'] for r in (1,2,3,4)])) for s in range(REPEATS)]
    res['pooled_EBM'] = {'QWK': round(qwk(P, Y), 3), 'QWK_boot95': [round(lo, 3), round(hi, 3)],
                         'QWK_repeats': [round(q, 3) for q in pooled_rep],
                         'AUROC_high': round(auroc(S, YB), 3), 'Cindex': round(cindex_all(S, Y), 3),
                         'Brier_iso': round(brier(PI, YB), 4), 'ECE10_iso': round(ece(PI, YB), 4)}
    json.dump(res, open(os.path.join(HERE, 'cv_results.json'), 'w'), indent=2)
    print('pooled EBM', res['pooled_EBM']); print('wrote cv_results.json')

if __name__ == '__main__':
    if sys.argv[1] == 'summarise': summarise()
    else: run_round_repeat(int(sys.argv[1]), int(sys.argv[2]))
