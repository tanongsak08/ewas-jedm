#!/usr/bin/env python3
"""Render cv_results.json + final_model_summary.json + alert_parity.csv into cv_tables.md,
the single source for every number that enters the R3 manuscript and response letter."""
import json, os, pandas as pd, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, 'cv_results.json'))); S = json.load(open(os.path.join(HERE, 'final_model_summary.json')))
P = pd.read_csv(os.path.join(HERE, 'alert_parity.csv'))
panel = pd.read_csv(os.path.join(HERE, '..', 'panel_reference_qwk.csv')) if os.path.exists(os.path.join(HERE, '..', 'panel_reference_qwk.csv')) else None
L = []
L.append('# R3 model results (deployed 8-factor EBM, no demographic inputs)\n')
L.append(f"Design: {R['design']['folds']} subject-isolated folds x {R['design']['repeats']} repeats (seeds {R['design']['seeds']}); "
         f"nested {R['design']['inner_folds']}-fold calibration; bootstrap = {R['design']['bootstrap']}; features = {', '.join(R['design']['features'])}; "
         f"EBM params = {R['design']['ebm_params']}.\n")
L.append('## Table A. Agreement with expert consensus by round (EBM) and sanity-check baselines on the same eight factors\n')
L.append('| Round | n | EBM κ (mean of 3 repeats) | 95% bootstrap CI | ± across repeats | MAE | Adjacent acc. | Spearman ρ | AUROC (≥4) | C-index | OrdLogit κ [CI] | RF κ [CI] |')
L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r, v in R['rounds'].items():
    e = v['models']['EBM']; o = v['models']['OrdLogit']; f = v['models']['RF']
    L.append(f"| R{r} | {v['n']} | {e['QWK_mean']:.3f} | [{e['QWK_boot95'][0]:.3f}, {e['QWK_boot95'][1]:.3f}] | {e['QWK_halfwidth_repeats']:.3f} | {e['MAE']:.2f} | {e['AdjAcc']:.2f} | {e['Spearman']:.2f} | {e['AUROC_high']:.2f} | {e['Cindex']:.2f} | {o['QWK_mean']:.3f} [{o['QWK_boot95'][0]:.2f}, {o['QWK_boot95'][1]:.2f}] | {f['QWK_mean']:.3f} [{f['QWK_boot95'][0]:.2f}, {f['QWK_boot95'][1]:.2f}] |")
p = R['pooled_EBM']
L.append(f"\nPooled (all rounds, all repeats): EBM κ = {p['QWK']:.3f} [{p['QWK_boot95'][0]:.3f}, {p['QWK_boot95'][1]:.3f}] (repeats {p['QWK_repeats']}); AUROC(≥4) = {p['AUROC_high']:.3f}; C-index = {p['Cindex']:.3f}.\n")
if panel is not None:
    L.append('Panel reference (unchanged from R2, panel_reference_qwk.csv):\n'); L.append(panel.to_markdown(index=False) + '\n')
L.append('## Table B. Probability calibration of P(level ≥ 4), nested (calibrator never sees its test fold)\n')
L.append('| Round | prevalence ≥4 | Brier (prevalence baseline) | Platt: Brier [CI] | Platt ECE | Platt slope / intercept | Platt AUROC | Isotonic: Brier [CI] | Isotonic ECE | Isotonic slope / intercept |')
L.append('|---|---|---|---|---|---|---|---|---|---|')
for r, v in R['rounds'].items():
    c = v['calibration']; a = c['platt']; b = c['iso']
    L.append(f"| R{r} | {c['prevalence_high']:.3f} | {c['Brier_prevalence_baseline']:.3f} | {a['Brier']:.3f} [{a['Brier_boot95'][0]:.3f}, {a['Brier_boot95'][1]:.3f}] | {a['ECE10']:.3f} | {a['slope']:.2f} / {a['intercept']:+.2f} | {a['AUROC']:.2f} | {b['Brier']:.3f} [{b['Brier_boot95'][0]:.3f}, {b['Brier_boot95'][1]:.3f}] | {b['ECE10']:.3f} | {b['slope']:.2f} / {b['intercept']:+.2f} |")
L.append('\n## Table C. Rating-level isotonic remap (the R2 Table 12 analysis, now nested): no improvement\n')
L.append('| Round | κ raw | κ after isotonic remap | Δκ |'); L.append('|---|---|---|---|')
for r, v in R['rounds'].items():
    c = v['calibration']; L.append(f"| R{r} | {c['QWK_raw']:.3f} | {c['QWK_iso_remap']:.3f} | {c['dQWK']:+.3f} |")
L.append('\n## Table D. Operating characteristics of flagging rules against consensus level ≥ 4 (EBM, out-of-fold, mean of repeats)\n')
L.append('| Round | consensus ≥4 (n) | rule | flagged (n) | sensitivity | specificity | PPV |'); L.append('|---|---|---|---|---|---|---|')
for r, v in R['rounds'].items():
    c = v['calibration']
    for rule, o in c['operating'].items():
        L.append(f"| R{r} | {c['alerts_consensus_L45']} | {rule} | {o['flagged']:.0f} | {o['sens']:.2f} | {o['spec']:.2f} | {o['PPV']:.2f} |")
L.append('\n## Table E. Final per-round EBM (fitted on all 203 cases): main-effect term importances (mean |contribution|) and selected pairs\n')
feats = S['features']
L.append('| Factor | ' + ' | '.join(f'R{r}' for r in S['rounds']) + ' |'); L.append('|---|' + '---|' * len(S['rounds']))
for f in feats:
    L.append(f'| {f} | ' + ' | '.join(f"{S['rounds'][r]['main_importance'][f]:.3f}" for r in S['rounds']) + ' |')
for r, v in S['rounds'].items():
    L.append(f"\nR{r}: {v['n_pairs']} pairwise terms; top pairs by importance: " + '; '.join(f"{k} ({v['pair_importance'][k]:.3f})" for k in v['pairs_ranked'][:5]) +
             f". Intercept {v['intercept']:.3f}; Platt coef {v['platt']['coef']:.3f}, intercept {v['platt']['intercept']:+.3f}; in-sample κ {v['in_sample_qwk']:.3f}. Bins per feature: {v['bins_per_feature']}")
L.append('\n## Table F. Descriptive alert-rate monitoring by subgroup (not a fairness audit; demographics are not model inputs)\n')
L.append(P.to_markdown(index=False))
L.append('\n## Level distribution of the consensus target by round\n')
for r, v in R['rounds'].items(): L.append(f"R{r}: {v['y_dist']}")
open(os.path.join(HERE, 'cv_tables.md'), 'w').write('\n'.join(L) + '\n'); print('wrote cv_tables.md')
