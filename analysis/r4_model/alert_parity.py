#!/usr/bin/env python3
"""Descriptive alert-rate monitoring by subgroup (R3 revision, Reviewer 1 concern 8).
Not a fairness audit: it reports, for each round, the share of cases flagged at level 4-5 by the
expert consensus and by the deployed 8-factor EBM (out-of-fold, mean over 3 repeats), split by sex
and by household-income tier (at or below the cohort median vs above). Demographics are read only
here, for grouping; they are not model inputs. Output: alert_parity.csv (group sizes >= 10 only).
"""
import numpy as np, pandas as pd, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', '..', '01_SHARED', 'ANALYSIS', 'phase0', 'analytical_labeled_long.csv')
dem = pd.read_csv(SRC, low_memory=False)
dem['Case_ID'] = dem['Anon_ID'].astype(str) + '-' + dem['Academic_Year'].astype(str) + 'T' + dem['Term'].astype(str)
dem = dem[dem.Round == 1][['Case_ID', 'Gender', 'Household_Income']].copy()
inc = pd.to_numeric(dem['Household_Income'], errors='coerce')
dem['IncomeTier'] = np.where(inc <= inc.median(), 'at/below median', 'above median')
dem['Sex'] = dem['Gender'].astype(str)
rows = []
for r in (1, 2, 3, 4):
    reps = [np.load(os.path.join(HERE, 'oof', f'round{r}_rep{s}.npz'), allow_pickle=True) for s in range(3)]
    case = reps[0]['case']; y = reps[0]['y']
    pred_hi = np.mean([(np.clip(np.rint(d['EBM_score']), 1, 5) >= 4) for d in reps], axis=0)   # per-case flag frequency
    p_mean = np.mean([d['EBM_p_platt'] for d in reps], axis=0)
    t = pd.DataFrame({'Case_ID': case, 'cons_hi': (y >= 4).astype(float), 'model_hi': pred_hi, 'p_high': p_mean}).merge(dem, on='Case_ID', how='left')
    for attr in ('Sex', 'IncomeTier'):
        for grp, sub in t.groupby(attr):
            if len(sub) < 10: continue
            rows.append({'Round': r, 'Attribute': attr, 'Group': grp, 'n': len(sub),
                         'consensus_L45_rate': round(sub.cons_hi.mean(), 3), 'model_L45_rate': round(sub.model_hi.mean(), 3),
                         'model_mean_p_high': round(sub.p_high.mean(), 3)})
out = pd.DataFrame(rows); out.to_csv(os.path.join(HERE, 'alert_parity.csv'), index=False)
print(out.to_string(index=False))
# largest between-group gap per attribute and round
for (r, a), s in out.groupby(['Round', 'Attribute']):
    print(f'R{r} {a}: consensus gap {s.consensus_L45_rate.max()-s.consensus_L45_rate.min():.3f}  model gap {s.model_L45_rate.max()-s.model_L45_rate.min():.3f}')
