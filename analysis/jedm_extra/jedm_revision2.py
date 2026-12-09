#!/usr/bin/env python3
"""JEDM pre-submission revision 2 (Dec 2026): analyses requested by the pre-submission reviews.
Same data, folds (10-fold subject-isolated x 3 repeats, seeds 100-102), EBM settings and helpers as ../r4_model.
Runs on the Mac only (student records stay on the machine).

usage:
  python jedm_revision2.py fit <round>     -> rev2_r<round>.npz  (refits all models per fold, 3 repeats)
  python jedm_revision2.py temporal        -> rev2_temporal.npz   (year-based holdout with quantile decoding)
  python jedm_revision2.py summary         -> jedm_revision2_results.json

What it computes
  1 matched decoding: every model with a continuous score decoded both by round-and-clip and by training-fold
    quantile cut-points (cut-points from the model's in-sample scores on the training fold, the procedure used for
    the implemented EBM); the ordinal logistic model's continuous score is its expected level.
  2 severe errors and top-K hit rate (K = number of consensus level-4/5 cases in the round).
  3 four-rater target: the EBM and the rule refitted and evaluated on the median of the four raters who are not
    authors (E2-E5), against the five-rater pipeline evaluated on the same four-rater labels.
  4 subgroup analysis by sex and income tier: flag rates, gap amplification, sensitivity, false-positive rate,
    signed error; student-cluster paired bootstrap.
  5 label analysis with student-cluster-robust Wald test of the demographic block.
  6 year-based holdout with matched (quantile) decoding and paired EBM-minus-rule intervals.
"""
import sys, os, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
MYDIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(MYDIR, '..', 'r4_model'))
from r4_lib import *            # FEATURES, folds_idx, load_factors, load_demographics, load_oof, fit_ebm, Linear, Rule, qwk, cluster_boot, clip_round, HIGH, REPEATS, FOLDS, RATERS
HERE = MYDIR
def qwk(a, b, N=5):
    """vectorised quadratic-weighted kappa (same formula as r4_lib.qwk)"""
    a = np.asarray(a, int) - 1; b = np.asarray(b, int) - 1
    O = np.bincount(a * N + b, minlength=N * N).reshape(N, N).astype(float)
    w = np.fromfunction(lambda i, j: ((i - j) ** 2) / ((N - 1) ** 2), (N, N))
    e = np.outer(O.sum(1), O.sum(0)) / O.sum(); den = (w * e).sum()
    return float(1 - (w * O).sum() / den) if den > 0 else 0.0
NA = ['E2', 'E3', 'E4', 'E5']    # raters who are not authors (E1 is an author)
B = 2000

def med4(d): return np.floor(np.nanmedian(d[NA].values.astype(float), axis=1) + 0.5).astype(int)

def qcuts(train_scores, ytr):
    cum = np.cumsum(np.bincount(ytr, minlength=6)[1:5]) / len(ytr)
    return np.quantile(train_scores, cum)
def qlev(cuts, s): return (1 + (s[:, None] > cuts[None, :]).sum(1)).astype(int)

class RF:
    def fit(self, X, y):
        from sklearn.ensemble import RandomForestRegressor
        self.m = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1).fit(X, y.astype(float)); return self
    def score(self, X): return self.m.predict(X)
class OrdLogit:
    def fit(self, X, y):
        from mord import LogisticAT
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        self.m = LogisticAT(alpha=1.0).fit((X - self.mu) / self.sd, y.astype(int)); return self
    def native(self, X): return self.m.predict((X - self.mu) / self.sd).astype(int)
    def score(self, X):   # expected level
        P = self.m.predict_proba((X - self.mu) / self.sd); return P @ self.m.classes_.astype(float)
class EBMw:
    def fit(self, X, y): self.m = fit_ebm(X, y); return self
    def score(self, X): return self.m.predict(X)
class LinW:
    def fit(self, X, y): self.m = Linear().fit(X, y); return self
    def score(self, X): return self.m.score(X)
class RuleW:
    def fit(self, X, y): self.m = Rule().fit(X, y); return self
    def score(self, X): return self.m.continuous(X)

MODELS5 = {'EBM': EBMw, 'Linear': LinW, 'RF': RF, 'OrdLogit': OrdLogit, 'Rule': RuleW}
MODELS4 = {'EBM': EBMw, 'Rule': RuleW}

def fit_round(r):
    df = load_factors(); d = df[df.Round == r].reset_index(drop=True)
    X = d[FEATURES].values.astype(float); g = d['Anon_ID'].values
    targets = {'c5': d['y'].values.astype(int), 'c4': med4(d)}
    out = {'y5': targets['c5'], 'y4': targets['c4'], 'g': g, 'case': d['Case_ID'].values}
    for rep in range(REPEATS):
        for tname, y in targets.items():
            models = MODELS5 if tname == 'c5' else MODELS4
            for mname in models:
                for k in ('score', 'q', 'rc'): out[f'{tname}_{mname}_{k}_rep{rep}'] = np.zeros(len(y))
            out[f'{tname}_OrdLogit_native_rep{rep}'] = np.zeros(len(y))
            for te in folds_idx(g, 100 + rep, FOLDS):
                tr = ~te
                for mname, M in models.items():
                    m = M().fit(X[tr], y[tr]); s_tr = m.score(X[tr]); s_te = m.score(X[te])
                    out[f'{tname}_{mname}_score_rep{rep}'][te] = s_te
                    out[f'{tname}_{mname}_q_rep{rep}'][te] = qlev(qcuts(s_tr, y[tr]), s_te)
                    out[f'{tname}_{mname}_rc_rep{rep}'][te] = clip_round(s_te) if mname != 'Rule' else np.nan
                    if mname == 'OrdLogit': out[f'{tname}_OrdLogit_native_rep{rep}'][te] = m.native(X[te])
        # reproducibility: refitted EBM scores must equal the published out-of-fold scores
        dev = float(np.max(np.abs(out[f'c5_EBM_score_rep{rep}'] - load_oof(r, rep)['EBM_score'])))
        assert dev < 1e-6, f'EBM refit differs from published scores ({dev})'
        print(f'R{r} rep{rep} done (EBM refit max diff {dev:.1e})', flush=True)
    np.savez(os.path.join(HERE, f'rev2_r{r}.npz'), **out)

def temporal():
    df = load_factors(); out = {}
    for r in (1, 2, 3, 4):
        d = df[df.Round == r].reset_index(drop=True)
        X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values; yr = d['Academic_Year'].values.astype(int)
        for Y in (2566, 2567):
            te = yr == Y
            for v in ('plain', 'strict'):
                tr = yr < Y
                if v == 'strict': tr = tr & ~np.isin(g, g[te])
                for mname, M in (('EBM', EBMw), ('Linear', LinW), ('Rule', RuleW)):
                    m = M().fit(X[tr], y[tr]); out[f'r{r}_{Y}_{v}_{mname}'] = qlev(qcuts(m.score(X[tr]), y[tr]), m.score(X[te]))
                out[f'r{r}_{Y}_{v}_y'] = y[te]; out[f'r{r}_{Y}_{v}_g'] = g[te]
    np.savez(os.path.join(HERE, 'rev2_temporal.npz'), **out); print('temporal saved')

# ------------------------------------------------------------------ summary
r3 = lambda x: round(float(x), 3)
def ci(lo, hi): return [r3(lo), r3(hi)]

def stack(key_fn):
    return np.concatenate([np.concatenate([key_fn(Z, rep) for rep in range(REPEATS)]) for Z in ZS])
def summary():
    global ZS
    ZS = [np.load(os.path.join(HERE, f'rev2_r{r}.npz'), allow_pickle=True) for r in (1, 2, 3, 4)]
    Y5 = stack(lambda Z, rep: Z['y5']); Y4 = stack(lambda Z, rep: Z['y4']); G = stack(lambda Z, rep: Z['g']); C = stack(lambda Z, rep: Z['case'])
    RND = np.concatenate([np.full(REPEATS * len(Z['y5']), r) for r, Z in zip((1, 2, 3, 4), ZS)]); REP = stack(lambda Z, rep: np.full(len(Z['y5']), rep))
    L = lambda key: stack(lambda Z, rep: Z[f'{key}_rep{rep}'])
    res = {'note': 'Pooled over four rounds and three repetitions of subject-isolated 10-fold CV (stacked out-of-fold predictions); '
                   f'95% intervals from {B} bootstrap resamples of students (seed 7); paired intervals use the same resamples.'}
    # ---- 1 matched decoding
    pred = {'EBM_q': L('c5_EBM_q'), 'EBM_rc': L('c5_EBM_rc'), 'Rule_q': L('c5_Rule_q'), 'Linear_q': L('c5_Linear_q'), 'Linear_rc': L('c5_Linear_rc'),
            'RF_q': L('c5_RF_q'), 'RF_rc': L('c5_RF_rc'), 'OrdLogit_q': L('c5_OrdLogit_q'), 'OrdLogit_native': L('c5_OrdLogit_native')}
    pred = {k: v.astype(int) for k, v in pred.items()}
    ref = pred['EBM_q']; m1 = {}
    for k, p in pred.items():
        lo, hi, _ = cluster_boot(lambda i: qwk(p[i], Y5[i]), G, B=B)
        e = {'QWK': r3(qwk(p, Y5)), 'QWK_ci': ci(lo, hi), 'MAE': r3(np.mean(np.abs(p - Y5))), 'exact': r3(np.mean(p == Y5)), 'within1': r3(np.mean(np.abs(p - Y5) <= 1))}
        if k != 'EBM_q':
            dlo, dhi, _ = cluster_boot(lambda i: qwk(p[i], Y5[i]) - qwk(ref[i], Y5[i]), G, B=B)
            e['minus_EBM_q'] = r3(qwk(p, Y5) - qwk(ref, Y5)); e['minus_EBM_q_ci'] = ci(dlo, dhi)
        m1[k] = e
    res['matched_decoding'] = m1
    # published values must be reproduced exactly where the decoding is unchanged
    pub = json.load(open(os.path.join(MYDIR, '..', 'r4_model', 'baselines_results.json')))
    res['check_published'] = {'EBM_rc': m1['EBM_rc']['QWK'], 'EBM_q': m1['EBM_q']['QWK'], 'Rule_q': m1['Rule_q']['QWK'],
                              'Linear_rc': m1['Linear_rc']['QWK'], 'RF_rc': m1['RF_rc']['QWK'], 'OrdLogit_native': m1['OrdLogit_native']['QWK']}
    # per-repetition QWK of the implemented configuration
    res['EBM_q_per_repetition'] = [r3(qwk(ref[REP == s], Y5[REP == s])) for s in range(REPEATS)]
    # pooled MAE, adjacent accuracy and Spearman for the implemented configuration
    from scipy.stats import spearmanr
    res['EBM_q_pooled'] = {'MAE': m1['EBM_q']['MAE'], 'within1': m1['EBM_q']['within1'], 'spearman': r3(spearmanr(L('c5_EBM_score'), Y5).correlation)}
    # ---- 2 severe errors and top-K
    hi_ = Y5 >= HIGH; lo_ = Y5 <= 2; sev = {}
    for k in ('EBM_q', 'EBM_rc', 'Rule_q', 'Linear_q', 'RF_q', 'OrdLogit_q'):
        p = pred[k]
        fu = lambda i, p=p: float(np.mean(p[i][hi_[i]] <= 2)); fo = lambda i, p=p: float(np.mean(p[i][lo_[i]] >= HIGH))
        a1, a2, _ = cluster_boot(fu, G, B=B); b1, b2, _ = cluster_boot(fo, G, B=B)
        sev[k] = {'under_L45_rated_L12': r3(fu(np.arange(len(p)))), 'under_ci': ci(a1, a2),
                  'over_L12_rated_L45': r3(fo(np.arange(len(p)))), 'over_ci': ci(b1, b2),
                  'n_consensus_L45': int(hi_.sum() // REPEATS), 'n_consensus_L12': int(lo_.sum() // REPEATS)}
    # top-K hit rate: within each round and repetition, the K highest continuous scores, K = number of consensus level-4/5 cases
    for k in ('EBM', 'Rule', 'Linear', 'RF', 'OrdLogit'):
        S = L(f'c5_{k}_score')
        def topk(i, S=S):
            hits = tot = 0
            for rr in (1, 2, 3, 4):
                for s in range(REPEATS):
                    m = i[(RND[i] == rr) & (REP[i] == s)]
                    K = int(hi_[m].sum());
                    if K == 0: continue
                    top = m[np.argsort(-S[m], kind='stable')[:K]]; hits += hi_[top].sum(); tot += K
            return hits / tot
        a1, a2, _ = cluster_boot(topk, G, B=500)
        sev[f'{k}_topK'] = {'hit_rate': r3(topk(np.arange(len(S)))), 'ci': ci(a1, a2)}
    res['severe_errors'] = sev
    # ---- 3 four-rater target
    p44 = L('c4_EBM_q').astype(int); p54 = ref; r44 = L('c4_Rule_q').astype(int)
    f = {}
    for name, p in (('EBM_trained4_vs4', p44), ('EBM_trained5_vs4', p54), ('Rule_trained4_vs4', r44)):
        lo, hi, _ = cluster_boot(lambda i: qwk(p[i], Y4[i]), G, B=B); f[name] = {'QWK': r3(qwk(p, Y4)), 'ci': ci(lo, hi)}
    dlo, dhi, _ = cluster_boot(lambda i: qwk(p44[i], Y4[i]) - qwk(ref[i], Y5[i]), G, B=B)
    f['EBM_trained4_vs4_minus_published_trained5_vs5'] = {'diff': r3(qwk(p44, Y4) - qwk(ref, Y5)), 'ci': ci(dlo, dhi)}
    dlo, dhi, _ = cluster_boot(lambda i: qwk(p44[i], Y4[i]) - qwk(r44[i], Y4[i]), G, B=B)
    f['EBM_minus_Rule_on_4rater_target'] = {'diff': r3(qwk(p44, Y4) - qwk(r44, Y4)), 'ci': ci(dlo, dhi)}
    f['consensus_changed_share'] = r3(np.mean(Y4 != Y5))
    res['four_rater_target'] = f
    # ---- 4 subgroups
    dem = load_demographics().set_index('Case_ID')
    SEX = dem.loc[C, 'Gender'].astype(str).values; INC = dem.loc[C, 'IncomeTier'].values
    GB = np.where(dem.loc[C, 'Grade'].values <= 6, 'Grades 4-6', 'Grades 7-9')
    sub = {}
    for attr, A, (a, b) in (('sex', SEX, ('M', 'F')), ('income', INC, ('at/below median', 'above median'))):
        e = {}
        for k in ('EBM_q', 'Rule_q'):
            p = pred[k]
            gap_m = lambda i, p=p: float(np.mean(p[i][A[i] == a] >= HIGH) - np.mean(p[i][A[i] == b] >= HIGH))
            gap_c = lambda i: float(np.mean(Y5[i][A[i] == a] >= HIGH) - np.mean(Y5[i][A[i] == b] >= HIGH))
            amp = lambda i, gm=gap_m: gm(i) - gap_c(i)
            l1, h1, _ = cluster_boot(gap_m, G, B=B); l2, h2, _ = cluster_boot(amp, G, B=B)
            row = {'gap_model': r3(gap_m(np.arange(len(p)))), 'gap_model_ci': ci(l1, h1), 'amplification': r3(amp(np.arange(len(p)))), 'amplification_ci': ci(l2, h2)}
            for lv in (a, b):
                m = A == lv; tp = (p >= HIGH) & hi_ & m; fp = (p >= HIGH) & ~hi_ & m
                sens = lambda i, lv=lv, p=p: float(np.sum((p[i] >= HIGH) & hi_[i] & (A[i] == lv)) / max(1, np.sum(hi_[i] & (A[i] == lv))))
                fpr = lambda i, lv=lv, p=p: float(np.sum((p[i] >= HIGH) & ~hi_[i] & (A[i] == lv)) / max(1, np.sum(~hi_[i] & (A[i] == lv))))
                se = lambda i, lv=lv, p=p: float(np.mean((p[i] - Y5[i])[A[i] == lv]))
                s1, s2, _ = cluster_boot(sens, G, B=1000); f1, f2, _ = cluster_boot(fpr, G, B=1000); e1, e2, _ = cluster_boot(se, G, B=1000)
                I = np.arange(len(p))
                row[lv] = {'sensitivity': r3(sens(I)), 'sensitivity_ci': ci(s1, s2), 'FPR': r3(fpr(I)), 'FPR_ci': ci(f1, f2), 'signed_error': r3(se(I)), 'signed_error_ci': ci(e1, e2)}
            gap_c_all = gap_c(np.arange(len(p))); l3, h3, _ = cluster_boot(gap_c, G, B=B)
            row['gap_consensus'] = r3(gap_c_all); row['gap_consensus_ci'] = ci(l3, h3)
            e[k] = row
        sub[attr] = e
    se_gb = {}
    for lv in ('Grades 4-6', 'Grades 7-9'):
        fn = lambda i, lv=lv: float(np.mean((ref[i] - Y5[i])[GB[i] == lv])); l, h, _ = cluster_boot(fn, G, B=1000)
        se_gb[lv] = {'signed_error': r3(fn(np.arange(len(ref)))), 'ci': ci(l, h)}
    sub['grade_band_signed_error_EBM_q'] = se_gb
    res['subgroups'] = sub
    # ---- 5 cluster-robust label analysis (one fit per round; clusters = students)
    import statsmodels.api as sm
    df = load_factors().merge(load_demographics(), on='Case_ID', how='left'); lab = {}
    for r in (1, 2, 3, 4):
        d = df[df.Round == r].reset_index(drop=True)
        X8 = d[FEATURES].astype(float)
        D = pd.DataFrame({'female': (d['Gender'].astype(str) == 'F').astype(float), 'age': pd.to_numeric(d['Age_Year'], errors='coerce'),
                          'income_low': (d['IncomeTier'] == 'at/below median').astype(float), 'grade': d['Grade'].astype(float)})
        Xf = sm.add_constant(pd.concat([X8, D], axis=1)); y = d['y'].astype(float)
        fit = sm.OLS(y, Xf).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(d['Anon_ID'])[0]})
        w = fit.wald_test(' = 0, '.join(D.columns) + ' = 0', use_f=True, scalar=True)
        r2a = sm.OLS(y, sm.add_constant(X8)).fit().rsquared
        lab[r] = {'R2_factors': r3(r2a), 'R2_plus_demographics': r3(fit.rsquared), 'delta_R2': r3(fit.rsquared - r2a),
                  'cluster_robust_F': round(float(w.statistic), 2), 'p': r3(w.pvalue), 'df': [int(w.df_num), int(w.df_denom)], 'n_cases': int(len(y)), 'n_students': int(d['Anon_ID'].nunique())}
    res['label_analysis_cluster_robust'] = lab
    # ---- 6 temporal with matched decoding
    T = np.load(os.path.join(HERE, 'rev2_temporal.npz'), allow_pickle=True); tem = {}
    for v in ('plain', 'strict'):
        cat = lambda s: np.concatenate([T[f'r{r}_{Y}_{v}_{s}'] for r in (1, 2, 3, 4) for Y in (2566, 2567)])
        y = cat('y'); g = cat('g'); e = {}
        for mname in ('EBM', 'Linear', 'Rule'):
            p = cat(mname).astype(int); lo, hi, _ = cluster_boot(lambda i: qwk(p[i], y[i]), g, B=B); e[mname] = {'QWK': r3(qwk(p, y)), 'ci': ci(lo, hi)}
        pe, pr, pl = cat('EBM').astype(int), cat('Rule').astype(int), cat('Linear').astype(int)
        lo, hi, _ = cluster_boot(lambda i: qwk(pe[i], y[i]) - qwk(pr[i], y[i]), g, B=B); e['EBM_minus_Rule'] = {'diff': r3(qwk(pe, y) - qwk(pr, y)), 'ci': ci(lo, hi)}
        lo, hi, _ = cluster_boot(lambda i: qwk(pe[i], y[i]) - qwk(pl[i], y[i]), g, B=B); e['EBM_minus_Linear'] = {'diff': r3(qwk(pe, y) - qwk(pl, y)), 'ci': ci(lo, hi)}
        e['n_test_rows'] = int(len(y)); tem[v] = e
    res['temporal_matched'] = tem
    json.dump(res, open(os.path.join(HERE, 'jedm_revision2_results.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('check_published', 'EBM_q_per_repetition')}))

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'fit': fit_round(int(sys.argv[2]))
    elif cmd == 'temporal': temporal()
    elif cmd == 'summary': summary()
