"""EWAS model service (Flask). Live scoring endpoint called by ai_proxy.php.
Run:  pip install -r requirements.txt  &&  python serve.py   (listens on :5005)
In production, serve behind gunicorn/uwsgi and restrict to localhost."""
from flask import Flask, request, jsonify
from scoring import score_features, meta

app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": "EBM (one per monitoring round, exported lookup tables) + Platt scaling",
                    "features": [f[0] for f in meta()["features"]]})

@app.post("/score")
def score():
    data = request.get_json(force=True, silent=True) or {}
    feats = data.get("features", {})
    rnd = int(data.get("round", 4))
    if not feats:
        return jsonify({"error": "no features"}), 400
    if rnd not in (1, 2, 3, 4):
        return jsonify({"error": "round must be 1-4"}), 400
    return jsonify(score_features(feats, rnd))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5005)
