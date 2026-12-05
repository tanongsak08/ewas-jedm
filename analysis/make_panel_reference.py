#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Panel reference agreement for Paper 3 (IEEE Access) R2.

Question it answers: on this five-level monitoring-priority target, how much
agreement with the consensus does a HUMAN rater reach?  That value is the
reference against which the deployed model's agreement (Table 11) is read.

Three quantities are produced:
  (a) pairwise inter-rater QWK          - rater vs rater  (reported in Sec. VI-C)
  (b) leave-one-out (LOO) QWK           - each rater vs the median of the OTHER
                                          four; this is the reference level, since
                                          a rater scored against a consensus that
                                          includes their own rating is inflated
  (c) naive rater-vs-full-consensus QWK - reported only to show the inflation

Input : consensus_labels_long.csv  (Case_ID, Round, E1..E5, N_raters, R_consensus)
Output: panel_reference_qwk.csv
"""
import csv, itertools, statistics, sys, os

E = ['E1', 'E2', 'E3', 'E4', 'E5']
K = 5

def qwk(a, b, K=K):
    """Quadratic-weighted kappa for integer ratings 1..K."""
    n = len(a)
    O = [[0] * K for _ in range(K)]
    for x, y in zip(a, b):
        O[x - 1][y - 1] += 1
    ha = [0] * K
    hb = [0] * K
    for x in a:
        ha[x - 1] += 1
    for y in b:
        hb[y - 1] += 1
    num = den = 0.0
    for i in range(K):
        for j in range(K):
            w = ((i - j) ** 2) / ((K - 1) ** 2)
            num += w * O[i][j]
            den += w * ha[i] * hb[j] / n
    return 1 - num / den if den else float('nan')

def med(vals, tie='up'):
    """Median of an ordinal rating list; `tie` fixes the x.5 case of an even count."""
    m = statistics.median(vals)
    if float(m).is_integer():
        return int(m)
    if tie == 'up':
        return int(m + 0.5)
    if tie == 'down':
        return int(m)
    return None          # tie='drop' -> caller discards the case

def pairwise(rows):
    out = []
    for a, b in itertools.combinations(E, 2):
        pr = [(int(r[a]), int(r[b])) for r in rows if r[a].isdigit() and r[b].isdigit()]
        out.append(qwk([x for x, _ in pr], [y for _, y in pr]))
    return out

def loo(rows, tie='up'):
    out = []
    for e in E:
        others = [o for o in E if o != e]
        a, b = [], []
        for r in rows:
            if not r[e].isdigit():
                continue
            ov = [int(r[o]) for o in others if r[o].isdigit()]
            if len(ov) < 2:
                continue
            c = med(ov, tie)
            if c is None:
                continue
            a.append(int(r[e]))
            b.append(c)
        out.append(qwk(a, b))
    return out

def naive(rows):
    out = []
    for e in E:
        pr = [(int(r[e]), int(r['R_consensus'])) for r in rows
              if r[e].isdigit() and r['R_consensus']]
        out.append(qwk([x for x, _ in pr], [y for _, y in pr]))
    return out

def mean(v):
    return sum(v) / len(v)

def main(src, dst):
    rows = list(csv.DictReader(open(src, encoding='utf-8')))
    scopes = [('Overall', rows)] + [(f'R{i}', [r for r in rows if r['Round'] == str(i)])
                                    for i in (1, 2, 3, 4)]
    w = csv.writer(open(dst, 'w', newline='', encoding='utf-8'))
    w.writerow(['Scope', 'N_case_rounds', 'Pairwise_mean', 'Pairwise_min', 'Pairwise_max',
                'LOO_mean', 'LOO_min', 'LOO_max', 'LOO_mean_tie_down', 'Naive_vs_consensus_mean'])
    for name, sub in scopes:
        pw, lo, lod, nv = pairwise(sub), loo(sub, 'up'), loo(sub, 'down'), naive(sub)
        w.writerow([name, len(sub),
                    f'{mean(pw):.3f}', f'{min(pw):.3f}', f'{max(pw):.3f}',
                    f'{mean(lo):.3f}', f'{min(lo):.3f}', f'{max(lo):.3f}',
                    f'{mean(lod):.3f}', f'{mean(nv):.3f}'])
        print(f'{name:8s} n={len(sub):5d}  pairwise={mean(pw):.3f}  '
              f'LOO={mean(lo):.3f} (tie-down {mean(lod):.3f})  naive={mean(nv):.3f}')
    print('\nwrote', dst)

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, 'consensus_labels_long.csv'),
         sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, 'panel_reference_qwk.csv'))
