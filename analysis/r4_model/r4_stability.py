#!/usr/bin/env python3
"""R4 (Reviewer 2 point 6): explanation stability. For each round, the EBM is refitted on each of the
30 outer training folds (10 folds x 3 repeats, identical to the CV) and compared with the final model
fitted on all 203 cases: (a) rank stability of the eight main-effect importances (Kendall's W, top-3 set
overlap); (b) selection frequency of the final model's ten pairwise terms; (c) per-case stability of the
top contributing factor and of each factor's contribution. Resumable per round.
usage: r4_stability.py <round> | summarise"""
import sys, os, numpy as np, json
from r4_lib import *
from scipy.stats import rankdata
def contributions(m, X):
    """per-factor contribution = main term + half of each pair term it takes part in (as served)"""
    T = m.eval_terms(X); C = np.zeros((len(X), len(FEATURES)))
    for j, feats in enumerate(m.term_features_):
        for f in feats: C[:, f] += T[:, j] / len(feats)
    return C
def run(r):
    df = load_factors(); d = df[df.Round == r].reset_index(drop=True)
    X = d[FEATURES].values.astype(float); y = d['y'].values.astype(int); g = d['Anon_ID'].values
    final = fit_ebm(X, y)
    imp_main = np.array([final.term_importances()[j] for j, f in enumerate(final.term_features_) if len(f) == 1])
    pairs_final = [tuple(f) for f in final.term_features_ if len(f) == 2]
    out = {'final_imp': imp_main, 'final_pairs': np.array(pairs_final), 'final_C': contributions(final, X)}
    imps, pairs, Cs = [], [], []
    for rep in range(REPEATS):
        for k, te in enumerate(folds_idx(g, 100 + rep, FOLDS)):
            m = fit_ebm(X[~te], y[~te])
            imps.append([m.term_importances()[j] for j, f in enumerate(m.term_features_) if len(f) == 1])
            pairs.append([tuple(f) for f in m.term_features_ if len(f) == 2]); Cs.append(contributions(m, X))
        print(f'R{r} rep {rep} done', flush=True)
    out['imps'] = np.array(imps); out['Cs'] = np.array(Cs)
    out['pairs'] = np.array([[p in ps for p in pairs_final] for ps in pairs])   # 30 x 10 booleans
    np.savez(os.path.join(HERE, f'stability_r{r}.npz'), **out)
def summarise():
    res = {}
    for r in (1,2,3,4):
        Z = np.load(os.path.join(HERE, f'stability_r{r}.npz'), allow_pickle=True)
        imps, fi = Z['imps'], Z['final_imp']; n_fit = len(imps)
        ranks = np.array([rankdata(-v) for v in imps]); fr = rankdata(-fi)
        # Kendall's W over fits (m raters = fits, n objects = 8 factors)
        m, n = ranks.shape; Rsum = ranks.sum(0); W = 12 * ((Rsum - Rsum.mean())**2).sum() / (m**2 * (n**3 - n))
        top3_final = set(np.argsort(-fi)[:3]); top3_overlap = np.mean([len(top3_final & set(np.argsort(-v)[:3])) / 3 for v in imps])
        top1_same = np.mean([np.argmax(v) == np.argmax(fi) for v in imps])
        rank_sd = ranks.std(0)
        pair_freq = Z['pairs'].mean(0)
        C, Cf = Z['Cs'], Z['final_C']                       # 30 x n x 8, n x 8
        top_final = Cf.argmax(1); top_fits = C.argmax(2)    # n ; 30 x n
        top_agree_case = (top_fits == top_final[None, :]).mean(0)   # per case
        within_sd = C.std(0).mean(0); between_sd = Cf.std(0)
        res[r] = {'n_fits': int(n_fit), 'kendall_W_main_importance': round(float(W), 3),
                  'top1_factor_final': FEATURES[int(np.argmax(fi))], 'top1_same_as_final': round(float(top1_same), 3),
                  'top3_overlap_mean': round(float(top3_overlap), 3),
                  'rank_sd_by_factor': {f: round(float(s), 2) for f, s in zip(FEATURES, rank_sd)},
                  'final_importance_rank': {f: int(x) for f, x in zip(FEATURES, fr)},
                  'pair_terms_final': [f'{FEATURES[a]} x {FEATURES[b]}' for a, b in Z['final_pairs']],
                  'pair_selection_freq': [round(float(p), 2) for p in pair_freq],
                  'pairs_selected_in_ge80pct_fits': int((pair_freq >= 0.8).sum()),
                  'case_top_factor_agree_mean': round(float(top_agree_case.mean()), 3),
                  'cases_top_factor_stable_ge80': round(float((top_agree_case >= 0.8).mean()), 3),
                  'contribution_within_sd_over_between_sd': {f: round(float(w / b), 2) for f, w, b in zip(FEATURES, within_sd, between_sd)}}
        print(f"R{r}: W {W:.2f} top1 same {top1_same:.2f} top3 overlap {top3_overlap:.2f} pairs>=80% {(pair_freq>=0.8).sum()}/10 case-top stable {(top_agree_case>=0.8).mean():.2f}")
    res['note'] = ('30 refits per round on the outer training folds of the CV; final = model on all 203 cases. '
                   'Kendall W: concordance of main-effect importance ranks across fits (1 = identical order). '
                   'within/between: SD of a factor\'s contribution across refits for the same case, divided by the SD of that '
                   'contribution across cases in the final model (small = stable).')
    save_json(res, 'stability_results.json')
if __name__ == '__main__': summarise() if sys.argv[1] == 'summarise' else run(int(sys.argv[1]))
