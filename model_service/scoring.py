"""Glass-box scoring for EWAS: evaluates the deployed explainable boosting machine (EBM)
from its exported lookup tables, in pure Python (no numpy, no interpret at run time).

One model per monitoring round (ebm_round{1..4}.json, written by train_ebm.py). A model is a
sum of terms: each main-effect term maps one factor, through its bin cut points, to a score;
each pairwise term maps two factors to a score. The priority score is

    score = intercept + sum(main terms) + sum(pair terms)

    level = 1 + number of level_cuts exceeded              -- the five-level monitoring priority
            (level_cuts: quantiles of the model's scores on the labelled set at the cumulative
             proportions of consensus levels 1-4, so that levels keep the panel's spread;
             older model files without level_cuts fall back to round(clip(score, 1, 5)))
    p_high = sigmoid(a * score + b)                        -- P(level >= 4), Platt scaling fitted on
                                                              out-of-fold scores (never in-sample)

Per-factor contributions are exact: a main term is credited to its factor, and a pair term is
split equally between its two factors, so the contributions sum to score - intercept.
score_features() is the single function serve.py (Flask) and scripts/import_observations.py call.

Scorer configurations. feature_meta.json names one file per round under "model_files" (the
EBM, default) and under "rule_files" (a unit-weight rule: sum of signed standardised factors,
level = 1 + number of cut-points exceeded, Platt scaling on the same sum). The environment
variable EWAS_SCORER=rule selects the rule; the response reports which scorer produced it.
"""
import bisect, json, math, os
_META, _MODELS = None, {}
_HERE = os.path.dirname(os.path.abspath(__file__))

def meta() -> dict:
    global _META
    if _META is None:
        _META = json.load(open(os.path.join(_HERE, "feature_meta.json"), encoding="utf-8"))
    return _META

def scorer_kind() -> str:
    return "rule" if os.environ.get("EWAS_SCORER", "ebm").lower() == "rule" else "ebm"

def model(rnd: int) -> dict:
    rnd = int(rnd); key = (scorer_kind(), rnd)
    if key not in _MODELS:
        files = meta()["rule_files"] if key[0] == "rule" else meta()["model_files"]
        _MODELS[key] = json.load(open(os.path.join(_HERE, files[str(rnd)]), encoding="utf-8"))
    return _MODELS[key]

def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)

def _bin(value: float, cuts: list) -> int:
    """interpret's bin convention: index 0 = missing, 1..len(cuts)+1 = intervals, last = unknown.
    bisect_right(cuts, v) counts cuts <= v, identical to numpy.digitize(v, cuts, right=False)."""
    return bisect.bisect_right(cuts, value) + 1

def _score_rule(x: dict, M: dict, names: list):
    """unit-weight rule: contribution_k = sign_k * (x_k - mu_k) / sd_k; latent = sum; level by cut-points"""
    per_factor = {k: M["sign"][k] * (x[k] - M["mu"][k]) / M["sd"][k] for k in names}
    score = sum(per_factor.values())
    level = 1 + sum(score > c for c in M["cuts"])
    terms = [{"term": k, "contribution": round(per_factor[k], 4)} for k in names]
    return score, level, per_factor, terms

def score_features(features: dict, rnd: int = 4) -> dict:
    m, M = meta(), model(rnd)
    names = M["meta"]["features"]
    if M.get("model_type") == "rule":
        x, imputed = {}, []
        for k in names:
            v = features.get(k) if isinstance(features, dict) else None
            if v is None or v == "":
                x[k] = float(M["mu"][k]); imputed.append(k)
            else:
                x[k] = float(v)
        score, level, per_factor, terms = _score_rule(x, M, names)
        cal = M["calibrator"]; prob = _sigmoid(cal["coef"] * score + cal["intercept"])
        contribs = [{"feature": k, "name": m["en"][k], "thai_name": m["thai"][k], "domain": m["domain"][k], "value": x[k],
                     "contribution": round(per_factor[k], 4), "direction": "risk" if per_factor[k] > 0 else "protective"} for k in names]
        contribs.sort(key=lambda d: d["contribution"], reverse=True)
        out = {"round": int(rnd), "risk_level": int(level), "risk_prob": round(prob, 4), "ew_flag": int(level >= m["high_threshold"]),
               "latent": round(score, 4), "intercept": 0.0, "contributions": contribs, "terms": terms,
               "model": f"unit-weight rule round {rnd} + Platt"}
        if imputed:
            out["imputed_features"] = imputed; out["n_observed"] = len(names) - len(imputed)
            out["warning"] = f"{len(imputed)} of {len(names)} factors were not supplied and were replaced by the training mean for round {rnd}; interpret this score with care"
        return out
    thai, dom, en = m["thai"], m["domain"], m["en"]
    x, imputed = {}, []
    for k in names:
        v = features.get(k) if isinstance(features, dict) else None
        if v is None or v == "":
            x[k] = float(M["feature_median"][k]); imputed.append(k)
        else:
            x[k] = float(v)
    score = M["intercept"]
    per_factor = {k: 0.0 for k in names}
    terms = []
    for t in M["terms"]:
        feats = t["features"]
        if len(feats) == 1:
            v = t["scores"][_bin(x[feats[0]], t["cuts"][0])]
            per_factor[feats[0]] += v
        else:
            i = _bin(x[feats[0]], t["cuts"][0]); j = _bin(x[feats[1]], t["cuts"][1])
            v = t["scores"][i][j]
            per_factor[feats[0]] += v / 2.0; per_factor[feats[1]] += v / 2.0
        score += v
        terms.append({"term": " x ".join(feats), "contribution": round(v, 4)})
    if M.get("level_cuts"):
        level = 1 + sum(score > c for c in M["level_cuts"])
    else:
        level = int(min(5, max(1, round(score))))
    cal = M["calibrator"]
    prob = _sigmoid(cal["coef"] * score + cal["intercept"])
    contribs = [{"feature": k, "name": en[k], "thai_name": thai[k], "domain": dom[k], "value": x[k],
                 "contribution": round(per_factor[k], 4),
                 "direction": "risk" if per_factor[k] > 0 else "protective"} for k in names]
    contribs.sort(key=lambda d: d["contribution"], reverse=True)
    out = {"round": int(rnd), "risk_level": level, "risk_prob": round(prob, 4),
           "ew_flag": int(level >= m["high_threshold"]), "latent": round(score, 4),
           "intercept": round(M["intercept"], 4), "contributions": contribs, "terms": terms,
           "model": f"EBM round {rnd} ({len(M['terms'])} terms) + Platt"}
    if imputed:
        out["imputed_features"] = imputed
        out["n_observed"] = len(names) - len(imputed)
        out["warning"] = (f"{len(imputed)} of {len(names)} factors were not supplied and were replaced "
                          f"by the training median for round {rnd}; interpret this score with care")
    return out

def check_consistency(features: dict) -> list:
    """Plausibility checks on one feature vector; a non-empty list means the record is suspect."""
    p, rng = [], meta()["range"]
    for k, (lo, hi) in rng.items():
        v = features.get(k)
        if v is not None and v != "" and not lo <= float(v) <= hi:
            p.append(f"{k}={v} outside {lo}-{hi}")
    a, c = features.get("absences"), features.get("consec_absence")
    if a not in (None, "") and c not in (None, "") and float(c) > float(a):
        p.append(f"consec_absence={c} exceeds absences={a} (the longest run cannot exceed the total)")
    return p

if __name__ == "__main__":
    demo = {"att_rate": 76.0, "absences": 17, "consec_absence": 5, "days_late": 2, "behavior_score": 82,
            "conduct_incidents": 3, "score_avg": 49.5, "failing_subjects": 2}
    print(json.dumps(score_features(demo, 4), ensure_ascii=False, indent=2))
