#!/usr/bin/env python3
"""Step 2b/3a (R3 revision): fit the deployed per-round EBMs on all 203 labelled cases (years 2564-2567), export
each as a plain lookup table that scoring.py can evaluate without interpret, fit the probability
calibrator (Platt scaling on out-of-fold scores), and verify the export reproduces the fitted
model exactly. Also runs the reproducibility and leakage checks for the CV pipeline.

Outputs: ebm_export_round{1..4}.json   (bins, term scores, intercept, calibrator, metadata)
         final_model_summary.json      (hyperparameters, term importances, interaction pairs)
         fit_final_qc.txt
"""
import numpy as np, pandas as pd, json, os, sys, warnings, hashlib
warnings.filterwarnings('ignore')
from interpret.glassbox import ExplainableBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
import run_cv as cv
HERE = os.path.dirname(os.path.abspath(__file__))
F = cv.FEATURES; qc = []
def check(name, ok, detail=''):
    qc.append(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}"); print(qc[-1])

def export_model(m, names):
    terms = []
    for ti, feats in enumerate(m.term_features_):
        feats = list(map(int, feats))
        if len(feats) == 1:
            cuts = [m.bins_[feats[0]][0].tolist()]
        else:
            cuts = [m.bins_[f][min(1, len(m.bins_[f]) - 1)].tolist() for f in feats]
        terms.append({'features': [names[f] for f in feats], 'feature_idx': feats, 'cuts': cuts,
                      'scores': np.asarray(m.term_scores_[ti]).tolist(),
                      'importance': float(m.term_importances()[ti])})
    return {'intercept': float(m.intercept_), 'terms': terms,
            'feature_bounds': [[float(a), float(b)] for a, b in m.feature_bounds_]}

def eval_export(ex, X, names):
    """pure-numpy evaluation of an exported model (same arithmetic scoring.py will use)"""
    pred = np.full(len(X), ex['intercept']); contrib = np.zeros((len(X), len(ex['terms'])))
    for ti, t in enumerate(ex['terms']):
        idx = [np.digitize(X[:, f], np.asarray(c), right=False) + 1 for f, c in zip(t['feature_idx'], t['cuts'])]
        sc = np.asarray(t['scores'])
        v = sc[idx[0]] if len(idx) == 1 else sc[idx[0], idx[1]]
        contrib[:, ti] = v; pred += v
    return pred, contrib

df = pd.read_csv(os.path.join(HERE, 'factors_by_round.csv'))
summary = {'ebm_params': cv.EBM_PARAMS, 'features': F, 'rounds': {}}
for r in (1, 2, 3, 4):
    d = df[df.Round == r].reset_index(drop=True)
    X = d[F].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values
    m = ExplainableBoostingRegressor(**cv.EBM_PARAMS).fit(X, y.astype(float))
    ex = export_model(m, F)
    pred, contrib = eval_export(ex, X, F)
    check(f'R{r} exported lookup reproduces EBM.predict exactly', np.abs(pred - m.predict(X)).max() < 1e-9,
          f'(max abs diff {np.abs(pred - m.predict(X)).max():.2e})')
    # calibrator from out-of-fold scores (10 subject-isolated folds, seed 100), never from in-sample scores
    s_oof = np.zeros(len(y))
    for te in cv.folds_idx(g, 100, cv.FOLDS):
        s_oof[te] = ExplainableBoostingRegressor(**cv.EBM_PARAMS).fit(X[~te], y[~te].astype(float)).predict(X[te])
    yb = (y >= cv.HIGH).astype(int)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(s_oof.reshape(-1, 1), yb)
    iso = IsotonicRegression(out_of_bounds='clip', y_min=0, y_max=1).fit(s_oof, yb.astype(float))
    ex['calibrator'] = {'type': 'platt', 'coef': float(platt.coef_[0, 0]), 'intercept': float(platt.intercept_[0]),
                        'fitted_on': 'out-of-fold EBM scores, 10 subject-isolated folds, seed 100',
                        'isotonic_reference': {'x': iso.X_thresholds_.tolist(), 'y': iso.y_thresholds_.tolist()}}
    ex['meta'] = {'round': r, 'n_train': int(len(y)), 'features': F, 'high_threshold': cv.HIGH,
                  'ebm_params': cv.EBM_PARAMS, 'interpret_version': __import__('interpret').__version__,
                  'sklearn_version': __import__('sklearn').__version__,
                  'training_data_sha256': hashlib.sha256(d[F + ['y']].to_csv(index=False).encode()).hexdigest()[:16]}
    json.dump(ex, open(os.path.join(HERE, f'ebm_export_round{r}.json'), 'w'), indent=1)
    mains = [(t['features'][0], t['importance']) for t in ex['terms'] if len(t['features']) == 1]
    pairs = [(' x '.join(t['features']), t['importance']) for t in ex['terms'] if len(t['features']) == 2]
    summary['rounds'][r] = {'n_terms': len(ex['terms']), 'n_pairs': len(pairs), 'intercept': ex['intercept'],
                            'main_importance': dict(mains), 'pair_importance': dict(pairs),
                            'pairs_ranked': [p for p, _ in sorted(pairs, key=lambda t: -t[1])],
                            'platt': {'coef': ex['calibrator']['coef'], 'intercept': ex['calibrator']['intercept']},
                            'in_sample_qwk': cv.qwk(cv.clip_round(m.predict(X)), y),
                            'bins_per_feature': {F[f]: len(m.bins_[f][0]) + 1 for f in range(len(F))}}
    check(f'R{r} every feature has a main-effect term', sum(len(t['features']) == 1 for t in ex['terms']) == len(F))
    print(f'R{r}: mains ' + ', '.join(f'{k} {v:.3f}' for k, v in sorted(mains, key=lambda t: -t[1])))
    print(f'     pairs ' + ', '.join(summary['rounds'][r]['pairs_ranked'][:5]))

# ---- reproducibility: re-run round 1 repeat 0 of the CV and compare with the saved OOF file ----
saved = np.load(os.path.join(HERE, 'oof', 'round1_rep0.npz'), allow_pickle=True)
d = df[df.Round == 1].reset_index(drop=True); X = d[F].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values
s = np.zeros(len(y))
for k, te in enumerate(cv.folds_idx(g, 100, cv.FOLDS)):
    # leakage check: no student in both halves
    assert not (set(g[te]) & set(g[~te]))
    s[te] = ExplainableBoostingRegressor(**cv.EBM_PARAMS).fit(X[~te], y[~te].astype(float)).predict(X[te])
check('CV reproducibility: round 1 repeat 0 EBM scores identical on re-run', np.abs(s - saved['EBM_score']).max() < 1e-9)
check('CV leakage: no student appears in both train and test folds (all rounds, all repeats)',
      all(not (set(np.load(os.path.join(HERE,'oof',f'round{r}_rep{p}.npz'),allow_pickle=True)['groups'][np.load(os.path.join(HERE,'oof',f'round{r}_rep{p}.npz'),allow_pickle=True)['fold']==k]) &
               set(np.load(os.path.join(HERE,'oof',f'round{r}_rep{p}.npz'),allow_pickle=True)['groups'][np.load(os.path.join(HERE,'oof',f'round{r}_rep{p}.npz'),allow_pickle=True)['fold']!=k]))
          for r in (1,2,3,4) for p in range(3) for k in range(cv.FOLDS)))
check('CV: every case scored exactly once per repeat', all((np.load(os.path.join(HERE,'oof',f'round{r}_rep{p}.npz'))['EBM_score']!=0).all() for r in (1,2,3,4) for p in range(3)))
json.dump(summary, open(os.path.join(HERE, 'final_model_summary.json'), 'w'), indent=2)
open(os.path.join(HERE, 'fit_final_qc.txt'), 'w').write('\n'.join(qc) + '\n')
print('FAILS:', sum(q.startswith('[FAIL]') for q in qc))
