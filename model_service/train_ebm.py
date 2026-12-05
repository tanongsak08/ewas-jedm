#!/usr/bin/env python3
"""Train the deployed glass-box component: one explainable boosting machine (EBM) per
monitoring round, with a Platt-scaled probability of high priority, exported as lookup
tables that scoring.py evaluates without interpret at run time.

    pip install interpret scikit-learn pandas numpy
    python train_ebm.py --data labelled_cases.csv [--out .] [--rounds 1 2 3 4]

Input CSV columns: anon_id, round, att_rate, absences, consec_absence, days_late,
                   behavior_score, conduct_incidents, score_avg, failing_subjects, consensus_level

Model (identical to the configuration evaluated in the article):
    ExplainableBoostingRegressor(interactions=10, outer_bags=4, random_state=42)
    fitted on the consensus level (1-5) as a real-valued target; the served level is the score
    clipped to [1, 5] and rounded. The probability of level >= 4 is a logistic function of the
    score whose two parameters are fitted on out-of-fold scores from 10 subject-isolated folds,
    never on in-sample scores.

Output: ebm_round{r}.json, each verified before writing: the exported lookup table must
reproduce EBM.predict() exactly on the training rows.

The bundled demonstration dataset (../data/sample_observations.csv) can be used to exercise
this script; the models shipped with the system were trained on the school's labelled cases,
which are held under controlled access and are not distributed.
"""
import argparse, hashlib, json, os, sys
import numpy as np, pandas as pd

FEATURES = ["att_rate", "absences", "consec_absence", "days_late",
            "behavior_score", "conduct_incidents", "score_avg", "failing_subjects"]
EBM_PARAMS = dict(interactions=10, outer_bags=4, random_state=42)
FOLDS, SEED, HIGH = 10, 100, 4


def folds_idx(groups, seed, K):
    rng = np.random.default_rng(seed); uq = np.unique(groups); rng.shuffle(uq)
    fl = [[] for _ in range(K)]
    for i, g in enumerate(uq): fl[i % K].append(g)
    return [np.isin(groups, f) for f in fl]


def export_model(m, names):
    terms = []
    for ti, feats in enumerate(m.term_features_):
        feats = list(map(int, feats))
        cuts = ([m.bins_[feats[0]][0].tolist()] if len(feats) == 1
                else [m.bins_[f][min(1, len(m.bins_[f]) - 1)].tolist() for f in feats])
        terms.append({"features": [names[f] for f in feats], "feature_idx": feats, "cuts": cuts,
                      "scores": np.asarray(m.term_scores_[ti]).tolist(),
                      "importance": float(m.term_importances()[ti])})
    return {"intercept": float(m.intercept_), "terms": terms,
            "feature_bounds": [[float(a), float(b)] for a, b in m.feature_bounds_]}


def eval_export(ex, X):
    pred = np.full(len(X), ex["intercept"])
    for t in ex["terms"]:
        idx = [np.digitize(X[:, f], np.asarray(c), right=False) + 1 for f, c in zip(t["feature_idx"], t["cuts"])]
        sc = np.asarray(t["scores"]); pred += sc[idx[0]] if len(idx) == 1 else sc[idx[0], idx[1]]
    return pred


def main(path, out_dir, rounds):
    from interpret.glassbox import ExplainableBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    import interpret, sklearn
    df = pd.read_csv(path)
    missing = [c for c in ["anon_id", "round", "consensus_level"] + FEATURES if c not in df.columns]
    if missing:
        sys.exit(f"input is missing columns: {missing}")
    for r in rounds:
        d = df[df["round"] == r].dropna(subset=FEATURES + ["consensus_level"]).reset_index(drop=True)
        if len(d) < 50:
            print(f"round {r}: only {len(d)} labelled rows, skipped"); continue
        X = d[FEATURES].values.astype(float); y = d["consensus_level"].values.astype(int); g = d["anon_id"].values
        m = ExplainableBoostingRegressor(**EBM_PARAMS).fit(X, y.astype(float))
        ex = export_model(m, FEATURES)
        diff = np.abs(eval_export(ex, X) - m.predict(X)).max()
        if diff > 1e-9:
            sys.exit(f"round {r}: exported table does not reproduce the model (max diff {diff})")
        s_oof = np.zeros(len(y))
        for te in folds_idx(g, SEED, FOLDS):
            s_oof[te] = ExplainableBoostingRegressor(**EBM_PARAMS).fit(X[~te], y[~te].astype(float)).predict(X[te])
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(s_oof.reshape(-1, 1), (y >= HIGH).astype(int))
        ex["calibrator"] = {"type": "platt", "coef": float(platt.coef_[0, 0]), "intercept": float(platt.intercept_[0]),
                            "fitted_on": f"out-of-fold EBM scores, {FOLDS} subject-isolated folds, seed {SEED}"}
        ex["feature_median"] = {k: float(d[k].median()) for k in FEATURES}
        ex["meta"] = {"round": int(r), "n_train": int(len(y)), "features": FEATURES, "high_threshold": HIGH,
                      "ebm_params": EBM_PARAMS, "interpret_version": interpret.__version__,
                      "sklearn_version": sklearn.__version__,
                      "training_data_sha256": hashlib.sha256(d[FEATURES + ["consensus_level"]].to_csv(index=False).encode()).hexdigest()[:16]}
        dest = os.path.join(out_dir, f"ebm_round{r}.json")
        json.dump(ex, open(dest, "w"), indent=None)
        mains = sorted([(t["features"][0], t["importance"]) for t in ex["terms"] if len(t["features"]) == 1], key=lambda t: -t[1])
        print(f"round {r}: n={len(y)} terms={len(ex['terms'])} export verified (max diff {diff:.1e}) -> {dest}")
        print("   importance: " + ", ".join(f"{k} {v:.3f}" for k, v in mains))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/sample_observations.csv")
    ap.add_argument("--out", default=".", help="directory for ebm_round{r}.json (default: this folder)")
    ap.add_argument("--rounds", nargs="+", type=int, default=[1, 2, 3, 4])
    a = ap.parse_args()
    main(a.data, a.out, a.rounds)
