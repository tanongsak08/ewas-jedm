#!/usr/bin/env python3
"""Shared pieces for the R4 (second resubmission) analyses. Same data, folds and seeds as r3_model."""
import numpy as np, pandas as pd, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
R3 = HERE   # R4: factors_by_round.csv and oof/ of this folder (years 2564-2567)
A  = os.path.join(HERE, '..')
FEATURES = ['att_rate','absences','consec_absence','days_late','behavior_score',
            'conduct_incidents','score_avg','failing_subjects']
SIGN = {'att_rate':-1,'absences':1,'consec_absence':1,'days_late':1,'behavior_score':-1,
        'conduct_incidents':1,'score_avg':-1,'failing_subjects':1}   # direction of higher priority
FOLDS, INNER, REPEATS, HIGH = 10, 5, 3, 4
EBM_PARAMS = dict(interactions=10, outer_bags=4, random_state=42)
RATERS = ['E1','E2','E3','E4','E5']

def load_factors():
    df = pd.read_csv(os.path.join(R3, 'factors_by_round.csv'))
    lab = pd.read_csv(os.path.join(A, 'consensus_labels_long.csv'))
    df = df.merge(lab[['Case_ID','Round','Academic_Year','Term'] + RATERS], on=['Case_ID','Round'], how='left')
    assert df[RATERS].isna().sum().sum() <= 4, 'rater merge failed'
    assert (df['y'] == df['R_consensus']).all() if 'R_consensus' in df else True
    return df

def load_demographics():
    m = pd.read_csv(os.path.join(A, 'Master_Dataset_clean.csv'), usecols=['Anon_ID','Academic_Year','Term','Class','Gender','Age_Year','Household_Income'])
    m['Case_ID'] = m['Anon_ID'] + '-' + m['Academic_Year'].astype(str) + 'T' + m['Term'].astype(str)
    inc = pd.to_numeric(m['Household_Income'], errors='coerce')
    m['IncomeTier'] = np.where(inc <= inc.median(), 'at/below median', 'above median')
    m['Grade'] = m['Class'].str.replace('Grade ', '').astype(int)
    return m[['Case_ID','Gender','Age_Year','Household_Income','IncomeTier','Grade']]

def folds_idx(groups, seed, K):
    rng = np.random.default_rng(seed); uq = np.unique(groups); rng.shuffle(uq)
    fl = [[] for _ in range(K)]
    for i, g in enumerate(uq): fl[i % K].append(g)
    return [np.isin(groups, f) for f in fl]

def clip_round(p): return np.clip(np.rint(p), 1, 5).astype(int)

def qwk(a, b, N=5):
    O = np.zeros((N, N))
    for x, yy in zip(a, b): O[int(x)-1, int(yy)-1] += 1
    w = np.fromfunction(lambda i, j: ((i-j)**2)/((N-1)**2), (N, N))
    e = np.outer(O.sum(1), O.sum(0)) / O.sum(); den = (w*e).sum()
    return float(1 - (w*O).sum()/den) if den > 0 else 0.0

def auroc(score, yb):
    from sklearn.metrics import roc_auc_score; return float(roc_auc_score(yb, score))

def cindex_fast(score, y):
    """concordance over all pairs with different y; ties in score = 0.5. O(n log n) via ranks."""
    score = np.asarray(score, float); y = np.asarray(y, int)
    conc = tot = 0.0
    for a in np.unique(y):
        for b in np.unique(y):
            if a >= b: continue
            sa, sb = score[y == a], score[y == b]      # want sb > sa
            tot += len(sa) * len(sb)
            # count pairs sb > sa and ties
            order = np.sort(sa)
            gt = np.searchsorted(order, sb, side='left').sum()        # sa < sb
            ge = np.searchsorted(order, sb, side='right').sum()       # sa <= sb
            conc += gt + 0.5 * (ge - gt)
    return float(conc / tot)

def cluster_boot(fn, groups, B=2000, seed=7):
    rng = np.random.default_rng(seed); uq = np.unique(groups)
    where = {g: np.where(groups == g)[0] for g in uq}; vals = []
    for _ in range(B):
        idx = np.concatenate([where[g] for g in rng.choice(uq, len(uq), replace=True)])
        vals.append(fn(idx))
    vals = np.asarray(vals, float)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), vals

def load_oof(r, rep):
    return np.load(os.path.join(R3, 'oof', f'round{r}_rep{rep}.npz'), allow_pickle=True)

def fit_ebm(X, y):
    from interpret.glassbox import ExplainableBoostingRegressor
    return ExplainableBoostingRegressor(**EBM_PARAMS).fit(X, y.astype(float))

class Linear:
    name = 'Linear'
    def fit(self, X, y):
        Xa = np.c_[np.ones(len(X)), X]; self.b = np.linalg.lstsq(Xa, y.astype(float), rcond=None)[0]; return self
    def score(self, X): return np.c_[np.ones(len(X)), X] @ self.b

class Rule:
    """Transparent unit-weight rule: sum of signed standardised factors (signs fixed a priori by domain
    meaning, no fitted weights); cut-points = training-fold quantiles that reproduce the training
    distribution of consensus levels."""
    name = 'Rule'
    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        s = self._raw(X); cum = np.cumsum(np.bincount(y, minlength=6)[1:5]) / len(y)
        self.cuts = np.quantile(s, cum); return self
    def _raw(self, X): return ((X - self.mu) / self.sd * np.array([SIGN[f] for f in FEATURES])).sum(1)
    def score(self, X):
        s = self._raw(X); return (1 + (s[:, None] > self.cuts[None, :]).sum(1)).astype(float)
    def continuous(self, X): return self._raw(X)

class Prevalence:
    """majority-class baseline: always the modal training level"""
    name = 'Prevalence'
    def fit(self, X, y): self.m = int(np.bincount(y).argmax()); return self
    def score(self, X): return np.full(len(X), float(self.m))

def save_json(obj, name):
    json.dump(obj, open(os.path.join(HERE, name), 'w'), indent=2)
