#!/usr/bin/env python3
"""JEDM revision (Dec 2026): change how the deployed EBM turns its score into a five-level priority.
Before: level = round(clip(score, 1, 5)), which pulls levels to the middle (level 3 for 62% of cases).
After:  level = 1 + number of 'level_cuts' exceeded, where level_cuts are quantiles of the model's
        in-sample scores on the labelled set at the cumulative proportions of consensus levels 1-4
        (the same decoding the unit-weight rule uses, and the decoding evaluated under
        cross-validation in jedm_extra.py, where cut-points came from each training fold only).
Writes 'level_cuts' into model_service/ebm_round{1..4}.json and verifies that scoring.py,
after its update, reproduces these levels for every labelled case.
usage: python add_level_cuts.py write | verify"""
import sys, os, json, bisect, numpy as np, pandas as pd
MY = os.path.dirname(os.path.abspath(__file__))
MS = os.path.join(MY, '..', '..', '6_system', 'EWAS', 'model_service')
F = ['att_rate','absences','consec_absence','days_late','behavior_score','conduct_incidents','score_avg','failing_subjects']
df = pd.read_csv(os.path.join(MY, '..', 'r4_model', 'factors_by_round.csv'))

def ebm_score(M, row):
    s = M['intercept']
    for t in M['terms']:
        idx = [bisect.bisect_right(c, float(row[f])) + 1 for f, c in zip(t['features'], t['cuts'])]
        s += t['scores'][idx[0]] if len(idx) == 1 else t['scores'][idx[0]][idx[1]]
    return s

def write():
    for r in (1, 2, 3, 4):
        p = os.path.join(MS, f'ebm_round{r}.json'); M = json.load(open(p, encoding='utf-8'))
        d = df[df.Round == r]; y = d['y'].values.astype(int)
        s = np.array([ebm_score(M, row) for _, row in d.iterrows()])
        cum = np.cumsum(np.bincount(y, minlength=6)[1:5]) / len(y)
        M['level_cuts'] = [round(float(c), 6) for c in np.quantile(s, cum)]
        M.setdefault('meta', {})['level_decoding'] = ('level = 1 + number of level_cuts exceeded; level_cuts = quantiles of in-sample '
            'scores on the 203 labelled cases at the cumulative proportions of consensus levels 1-4 (JEDM revision, Dec 2026)')
        json.dump(M, open(p, 'w', encoding='utf-8'), ensure_ascii=False)
        lev = 1 + (s[:, None] > np.array(M['level_cuts'])[None, :]).sum(1)
        print(f'R{r} cuts {M["level_cuts"]}  level share', {L: round(float(np.mean(lev == L)), 3) for L in range(1, 6)},
              ' consensus share', {L: round(float(np.mean(y == L)), 3) for L in range(1, 6)})

def verify():
    sys.path.insert(0, MS); import scoring
    bad = 0
    for r in (1, 2, 3, 4):
        M = json.load(open(os.path.join(MS, f'ebm_round{r}.json'), encoding='utf-8')); cuts = M['level_cuts']
        for _, row in df[df.Round == r].iterrows():
            out = scoring.score_features({f: row[f] for f in F}, r)
            exp = 1 + sum(ebm_score(M, row) > c for c in cuts)
            bad += int(out['risk_level'] != exp)
    print('scoring.py mismatches:', bad); sys.exit(1 if bad else 0)

{'write': write, 'verify': verify}[sys.argv[1]]()
