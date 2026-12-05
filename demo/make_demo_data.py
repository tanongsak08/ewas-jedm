#!/usr/bin/env python3
"""Generate the demonstration dataset bundled with EWAS (data/sample_observations.csv).

The 140 demonstration students are synthetic. Each factor is drawn from a smoothed version of
the cohort-level distribution of the corresponding institutional factor (20 quantiles per round
and a correlation matrix, both aggregates; no student record is copied), with a Gaussian copula
to keep the factors jointly plausible and with the accumulation rules a real term imposes
(absences, late days and conduct records never decrease from one round to the next; the longest
absence run cannot exceed the number of absences; the attendance rate follows from the absences).
The 'consensus_level' column is itself synthetic: the deployed model's score plus noise, rounded.
It stands in for the expert panel so that the interface can show the comparison column, and it
must not be read as expert data.

    python3 make_demo_data.py            # rewrites ../data/sample_observations.csv

Inputs: ../model_service/ebm_round{1..4}.json (the deployed models) and
        ../model_service/demo_profile.json (quantiles + correlations, written once from the
        analysis folder; aggregates only).
"""
import csv, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MS = os.path.join(HERE, "..", "model_service")
sys.path.insert(0, MS)
from scoring import score_features  # noqa: E402

F = ["att_rate", "absences", "consec_absence", "days_late", "behavior_score", "conduct_incidents", "score_avg", "failing_subjects"]
N_STUDENTS, SEED = 140, 20261010
prof = json.load(open(os.path.join(MS, "demo_profile.json")))
q_levels = np.array(prof["quantile_levels"])
rng = np.random.default_rng(SEED)

def inv_cdf(u, quantiles):
    """piecewise-linear inverse CDF through the published quantiles"""
    return float(np.interp(u, q_levels, quantiles))

students = [r["anon_id"] for r in csv.DictReader(open(os.path.join(HERE, "..", "data", "sample_students.csv"), encoding="utf-8"))][:N_STUDENTS]
# one latent "standing" per student, shared across rounds, so trajectories are coherent
z_student = rng.normal(size=(N_STUDENTS, len(F)))
rows = []
state = {s: dict(absences=0, consec=0, late=0, incidents=0, beh=100.0) for s in students}
for k in (1, 2, 3, 4):
    P = prof["rounds"][str(k)]
    C = np.array(P["corr"]); L = np.linalg.cholesky(C + 1e-6 * np.eye(len(F)))
    for i, s in enumerate(students):
        # persistent student standing + round-specific variation; course and conduct standing
        # are more persistent within a term than attendance counts
        persist = np.array([0.7, 0.7, 0.6, 0.6, 0.85, 0.7, 0.9, 0.9])
        z = L @ (persist * z_student[i] + np.sqrt(1 - persist ** 2) * rng.normal(size=len(F)))
        u = 0.5 * (1 + np.vectorize(lambda v: __import__("math").erf(v / 2 ** 0.5))(z))
        st = state[s]
        absences = max(st["absences"], int(round(inv_cdf(u[1], P["absences"]["quantiles"]))))
        late = max(st["late"], int(round(inv_cdf(u[3], P["days_late"]["quantiles"]))))
        consec = min(absences, max(st["consec"], int(round(inv_cdf(u[2], P["consec_absence"]["quantiles"])))))
        excused = int(rng.poisson(0.6 * k))
        att_rate = round(100.0 * max(0, 25 * k - absences - excused) / (25 * k), 2)
        incidents = max(st["incidents"], int(round(inv_cdf(u[5], P["conduct_incidents"]["quantiles"]))))
        new_inc = incidents - st["incidents"]
        beh = round(min(inv_cdf(u[4], P["behavior_score"]["quantiles"]), st["beh"] + 8 - new_inc * 5), 1)
        score_avg = round(inv_cdf(u[6], P["score_avg"]["quantiles"]), 2)
        subj = score_avg + rng.normal(0, 12, size=4)
        failing = int((subj < 50).sum())
        st.update(absences=absences, consec=consec, late=late, incidents=incidents, beh=beh)
        feats = dict(att_rate=att_rate, absences=absences, consec_absence=consec, days_late=late,
                     behavior_score=beh, conduct_incidents=incidents, score_avg=score_avg, failing_subjects=failing)
        sc = score_features(feats, k)
        consensus = int(min(5, max(1, round(sc["latent"] + rng.normal(0, 0.6)))))
        rows.append(dict(anon_id=s, round=k, **feats, risk_level=sc["risk_level"], risk_prob=sc["risk_prob"],
                         ew_flag=sc["ew_flag"], consensus_level=consensus))
dest = os.path.join(HERE, "..", "data", "sample_observations.csv")
with open(dest, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["anon_id", "round"] + F + ["risk_level", "risk_prob", "ew_flag", "consensus_level"])
    w.writeheader(); w.writerows(rows)
print(f"wrote {dest}: {len(rows)} rows ({N_STUDENTS} students x 4 rounds)")
for k in (1, 2, 3, 4):
    rr = [r for r in rows if r["round"] == k]
    print(f"  R{k}: model level>=4 {sum(r['ew_flag'] for r in rr)}, consensus>=4 {sum(r['consensus_level'] >= 4 for r in rr)}, "
          f"mean att {np.mean([r['att_rate'] for r in rr]):.1f}, mean score {np.mean([r['score_avg'] for r in rr]):.1f}")
