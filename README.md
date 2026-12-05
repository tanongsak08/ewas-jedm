# EWAS: explainable decision support for student monitoring priority

Code, exported models and aggregate results accompanying the article *An Explainable Decision-Support System for Student Monitoring Priority: Design and Expert-Alignment Evaluation of an Operational Prototype* (submitted to the Journal of Educational Data Mining).

**No student records are included.** The institutional records are educational records of minors held under ethics approval and cannot be shared. The analysis scripts are published so that the procedure can be inspected and rerun on comparable data. The model service and the demonstration-data generator run as they are, on the synthetic data included here.

## Contents

| Folder | What it holds |
|---|---|
| `model_service/` | The deployed scoring code (`scoring.py`), the Flask endpoint (`serve.py`) and the training script (`train_ebm.py`). It also holds the four per-round models exported as lookup tables (`ebm_round1-4.json`), with level cut-points (`level_cuts`) and Platt calibrators; the unit-weight reference rule (`rule_round1-4.json`); the factor metadata; and the recommendation templates. `demo_profile.json` holds the cohort-level quantiles and correlations (aggregates only) used to synthesise the demonstration data. |
| `demo/` | `make_demo_data.py`: generates the synthetic demonstration dataset of 140 students from `demo_profile.json` and the deployed models. |
| `data/` | The synthetic demonstration data (`sample_students.csv`, `sample_observations.csv`). The `consensus_level` column is itself synthetic and is not expert data. |
| `analysis/r4_model/` | Factor construction, cross-validation, reference models (majority, unit-weight rule, linear, ordinal logistic, random forest), rater analyses, stability, subgroup and year-based holdout analyses. |
| `analysis/jedm_extra/` | Analyses for the implemented configuration: training-quantile level decoding, agreement with the leave-one-out rater reference, the non-author consensus sensitivity analysis, and the tables. |
| `models_analysis_export/` | The per-round models as exported by the analysis pipeline, before deployment packaging. |
| `results/` | Aggregate result files from which the article's numbers are taken. They contain no student-level rows. |

## Quick start (synthetic data)

```bash
pip install -r model_service/requirements.txt
python demo/make_demo_data.py          # regenerates data/sample_observations.csv
cd model_service && python serve.py    # scoring endpoint on localhost:5005
```

Scoring one feature vector directly:

```python
from scoring import score_features
score_features({"att_rate": 88, "absences": 11, "consec_absence": 1, "days_late": 3,
                "behavior_score": 108, "conduct_incidents": 1, "score_avg": 72.29,
                "failing_subjects": 0}, 4)
# -> level 4, calibrated P(level >= 4) = 0.30, and the additive contribution of each factor
```

The output above reproduces the article's worked example. It is a synthetic case from the demonstration dataset.

## Rerunning the analyses

The scripts in `analysis/` expect the following files, which are not distributed, in the parent folder of `r4_model/`:

- `consensus_labels_long.csv`: one row per case and round, with the five ratings `E1`–`E5` and the consensus;
- `Master_Dataset_clean.csv`: pseudonymised cohort records;
- `r4_model/factors_by_round.csv`: built from the records by `build_factors.py`.

With data in the same layout, the order is:

1. `build_factors.py`
2. `run_cv.py`
3. `r4_baselines.py`, `r4_raters.py`, `r4_stability.py`, `r4_temporal.py`, `r4_demographics*.py`
4. `fit_final.py`
5. `jedm_extra/add_level_cuts.py`
6. `jedm_extra/jedm_implemented.py`, `jedm_extra.py`, `jedm_tables.py`, `jedm_nonauthor.py`

Bootstrap resampling is over students (seed 7). Resample counts are stated in each script.

## Not included

- The institutional records and the expert ratings.
- The school-specific web application layer (PHP pages tied to the school's records system).

## Licence

Code: MIT (see `LICENSE`). Models and aggregate results: CC BY 4.0.
