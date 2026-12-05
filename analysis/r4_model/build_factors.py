#!/usr/bin/env python3
"""Step 1 (R4 revision): derive the deployed factor set per monitoring round for the 250
labelled student-semester cases, from institutional records only (no demographics).

Input : 01_SHARED/ANALYSIS/phase0/analytical_labeled_long.csv (1,000 rows = 250 cases x 4 rounds)
Output: factors_by_round.csv  (Case_ID, Anon_ID, Round, factors..., y = consensus 1-5)
        build_factors_qc.txt  (every consistency check, pass/fail)

Round k covers school days 1..25k (Day_1..Day_{25k}); every factor is computed from
records available by that day only.

Factor definitions
  att_rate          100 * (Present + Late) / recorded days 1..25k     [school definition: Sick/Leave not counted as attending]
  absences          number of days coded Absent, days 1..25k
  consec_absence    longest run of consecutive Absent days, days 1..25k
  days_late         number of days coded Late, days 1..25k               [candidate replacement factor]
  behavior_score    school's running conduct score at day 25k (R{k}_Beh_Score_Net; baseline 100)
  conduct_incidents cumulative negative conduct records to round k (sum_j<=k R{j}_Beh_Neg)
  score_avg         accumulated course points to round k, mean of 4 core subjects, as % of points available (CAP[k])
  period_score_avg  course points earned in period k alone, mean of 4 subjects (raw points)   [candidate replacement factor]
  failing_subjects  number of core subjects whose accumulated points to round k are below 50% of CAP[k]
"""
import pandas as pd, numpy as np, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(HERE, '..', '..', '..', '01_SHARED', 'ANALYSIS', 'phase0', 'analytical_labeled_long.csv')
CAP  = {1: 20.0, 2: 45.0, 3: 70.0, 4: 100.0}     # points available by round (to be confirmed with school)
SUBJ = ['Thai', 'Math', 'Sci', 'Eng']
qc = []
def check(name, ok, detail=''):
    qc.append(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    print(qc[-1])

df = pd.read_csv(SRC, low_memory=False)
df['Case_ID'] = df['Anon_ID'].astype(str) + '-' + df['Academic_Year'].astype(str) + 'T' + df['Term'].astype(str)
# R4: academic year 2568 is excluded. Its per-round record columns follow a different convention
# (conduct score not on the baseline-100 scale; accumulated points at R4 about 42% of the term total
# instead of ~100%), and the raters' record summaries for those cases were built from the same columns.
YEARS = [2564, 2565, 2566, 2567]
n_all = len(df); df = df[df['Academic_Year'].astype(int).isin(YEARS)].copy()
print(f'R4: dropped academic year 2568: {n_all - len(df)} of {n_all} rows')
num = lambda s: pd.to_numeric(s, errors='coerce')
days = [f'Day_{i}' for i in range(1, 101)]
check('input rows = 812 (203 cases x 4 rounds, years 2564-2567)', len(df) == 812, f'({len(df)})')
check('203 cases x 4 rounds', df.groupby('Round').size().tolist() == [203]*4)
check('day codes known', set(pd.unique(df[days].values.ravel())) <= {'Present','Late','Sick','Leave','Absent',np.nan} or
      all((isinstance(v,float) and np.isnan(v)) or v in {'Present','Late','Sick','Leave','Absent'} for v in pd.unique(df[days].values.ravel())))

def longest_run(seq, code='Absent'):
    best = cur = 0
    for v in seq:
        cur = cur + 1 if v == code else 0
        best = max(best, cur)
    return best

rows = []
for k in (1, 2, 3, 4):
    sub = df[df.Round == k].copy()
    D = sub[days[:25*k]].values
    recorded = pd.notna(D) & (D != '')
    present_like = np.isin(D, ['Present', 'Late'])
    absent = (D == 'Absent'); late = (D == 'Late')
    n_rec = recorded.sum(1)
    att_rate = 100.0 * present_like.sum(1) / np.where(n_rec == 0, np.nan, n_rec)
    absences = absent.sum(1)
    consec = np.array([longest_run(r) for r in D])
    nlate = late.sum(1)
    beh = num(sub[f'R{k}_Beh_Score_Net']).values
    inc = sum(num(sub[f'R{j}_Beh_Neg']) for j in range(1, k+1)).values
    acc = np.column_stack([num(sub[f'R{k}_Accum_{s}']).values for s in SUBJ])
    per = np.column_stack([num(sub[f'R{k}_Score_{s}']).values for s in SUBJ])
    score_avg = 100.0 * acc.mean(1) / CAP[k]
    period_avg = per.mean(1)
    failing = (acc / CAP[k] < 0.5).sum(1)
    y = sub['R_consensus'].astype(int).values

    # ---- consistency checks against the school's own per-period columns ----
    Dp = sub[days[25*(k-1):25*k]].values                     # this period only
    rec_p = (pd.notna(Dp) & (Dp != '')).sum(1)
    rate_p = 100.0 * np.isin(Dp, ['Present','Late']).sum(1) / rec_p
    # NOTE: the school's own R1 summary columns count one day fewer than the day-level record for
    # most students (R1_Att_Days_Present is lower by exactly 1 in 189/250 cases); the day-level
    # record is taken as the source of truth, so R1 is reported as informational and R2-R4 must match.
    d_rate = np.abs(np.round(rate_p) - num(sub[f'R{k}_Att_Rate']).values)
    d_abs  = (Dp == 'Absent').sum(1) - num(sub[f'R{k}_Att_Days_Absent']).values.astype(int)
    if k == 1:
        check('R1 (informational) attendance rate vs school R1_Att_Rate', True,
              f'(exact {np.mean(d_rate==0):.3f}; within 4 pts {np.mean(d_rate<=4):.3f}; known one-day quirk)')
        check('R1 (informational) absences vs school R1_Att_Days_Absent', True,
              f'(exact {np.mean(d_abs==0):.3f}; diff values {sorted(set(d_abs.tolist()))})')
    else:
        check(f'R{k} period attendance rate reproduces R{k}_Att_Rate exactly', (d_rate == 0).all())
        check(f'R{k} period absences reproduce R{k}_Att_Days_Absent exactly', (d_abs == 0).all())
    check(f'R{k} period late days reproduce R{k}_Att_Days_Late',
          np.array_equal((Dp == 'Late').sum(1), num(sub[f'R{k}_Att_Days_Late']).values.astype(int)))
    check(f'R{k} recorded days per period = school R{k}_Att_Net_Days', np.array_equal(rec_p, num(sub[f'R{k}_Att_Net_Days']).values.astype(int)),
          f'(min {rec_p.min()}, n<25: {(rec_p<25).sum()})')
    check(f'R{k} accumulated points = sum of period points', np.allclose(acc, np.column_stack(
          [sum(num(sub[f'R{j}_Score_{s}']) for j in range(1, k+1)).values for s in SUBJ])))
    check(f'R{k} accumulated points within CAP[{k}]={CAP[k]}', (acc <= CAP[k]).all(), f'(max {acc.max()})')
    check(f'R{k} no missing factor values', not np.isnan(np.column_stack([att_rate,absences,consec,nlate,beh,inc,score_avg,period_avg,failing]).astype(float)).any())
    check(f'R{k} consensus in 1..5', set(np.unique(y)) <= {1,2,3,4,5})
    if k == 4:
        check('R4 cumulative incidents = Negative_Freq', np.array_equal(inc.astype(int), num(sub['Negative_Freq']).values.astype(int)))
        check('R4 failing subjects (acc<50) = count of Grade 0 where total==accum',
              np.array_equal(failing[(num(sub['Score_Total_Math']).values==acc[:,1])],
                             sum((num(sub[f'Grade_{s}'])==0).astype(int) for s in SUBJ).values[(num(sub['Score_Total_Math']).values==acc[:,1])]))
    for i, cid in enumerate(sub['Case_ID'].values):
        rows.append(dict(Case_ID=cid, Anon_ID=sub['Anon_ID'].values[i], Round=k,
                         att_rate=round(float(att_rate[i]),2), absences=int(absences[i]), consec_absence=int(consec[i]),
                         days_late=int(nlate[i]), behavior_score=float(beh[i]), conduct_incidents=int(inc[i]),
                         score_avg=round(float(score_avg[i]),2), period_score_avg=round(float(period_avg[i]),2),
                         failing_subjects=int(failing[i]), y=int(y[i])))
out = pd.DataFrame(rows)
# monotonic sanity: cumulative quantities never decrease across rounds within a case
piv = out.pivot(index='Case_ID', columns='Round')
for c in ['absences', 'consec_absence', 'days_late', 'conduct_incidents']:
    check(f'{c} non-decreasing across rounds', (piv[c].diff(axis=1).iloc[:, 1:] >= 0).all().all())
N_CASES, N_STU = out.Case_ID.nunique(), out.Anon_ID.nunique()
check(f'cases per round = 203 (students = {N_STU})', N_CASES == 203 and (out.groupby('Round').size() == 203).all())
# R4 cross-year consistency: per-year means of the conduct score and of the accumulated-score factor must lie
# within a common band (this is the check that would have flagged academic year 2568)
out['Year'] = out['Case_ID'].str.extract(r'-(\d{4})T')[0].astype(int)
for c, tol in (('behavior_score', 15.0), ('score_avg', 12.0)):
    m = out[out.Round == 4].groupby('Year')[c].mean()
    check(f'R4 {c}: year means within {tol} of each other', float(m.max() - m.min()) <= tol, f'({m.round(1).to_dict()})')
out = out.drop(columns=['Year'])
dest = os.path.join(HERE, 'factors_by_round.csv'); out.to_csv(dest, index=False)
open(os.path.join(HERE, 'build_factors_qc.txt'), 'w').write('\n'.join(qc) + '\n')
print('\nwrote', dest, out.shape)
print(out.groupby('Round')[['att_rate','absences','consec_absence','days_late','behavior_score','conduct_incidents','score_avg','period_score_avg','failing_subjects']].agg(['min','median','max']).round(1).T.to_string())
print('\nFAILS:', sum(q.startswith('[FAIL]') for q in qc))
