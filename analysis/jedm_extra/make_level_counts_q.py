#!/usr/bin/env python3
"""JEDM revision: rewrite ../r4_model/level_counts_r4.csv (input of Figures 11 and 14) with the model level counts
of the implemented quantile decoding (mean over 3 CV repeats). Same layout as r4_model/make_figure_inputs.py.
The round/clip version is kept in ../r4_model/_superseded/2026-12-05_round_clip_decoding/."""
import os, sys, numpy as np, pandas as pd
MYDIR = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(MYDIR, '..', 'r4_model'))
from r4_lib import load_oof, REPEATS
Q = np.load(os.path.join(MYDIR, 'ebm_quantile_oof.npz')); rows = []
for r in (1, 2, 3, 4):
    y = load_oof(r, 0)['y'].astype(int)
    cons = [int((y == L).sum()) for L in range(1, 6)]
    mod = [float(np.mean([np.sum(Q[f'EBMq_r{r}_rep{s}'] == L) for s in range(REPEATS)])) for L in range(1, 6)]
    rows.append([r] + cons + mod)
cols = pd.MultiIndex.from_tuples([('consensus', L) for L in range(1, 6)] + [('model_mean', L) for L in range(1, 6)], names=[None, 'consensus_level'])
out = pd.DataFrame([x[1:] for x in rows], index=pd.Index([x[0] for x in rows], name='round'), columns=cols)
out.to_csv(os.path.join(MYDIR, '..', 'r4_model', 'level_counts_r4.csv')); print(out)
