"""
app.py
-------
Flask backend for the Breast Cancer Diagnostic UI.

Routes:
  GET  /          -> renders the input form
  POST /predict    -> accepts JSON of the 10 displayed features, fills the
                       remaining 20 features with their training-set median,
                       scales, runs the model, and returns a JSON prediction.
  GET  /sample/<kind> -> returns a real sample row ('benign' or 'malignant')
                       so the "Load sample" buttons can populate the form.

Run:
    python app.py
Then open http://127.0.0.1:5000
"""

import json
import pickle

import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)
with open("model/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("model/feature_meta.json", "r") as f:
    META = json.load(f)

FEATURE_NAMES = META["feature_names"]
TOP_FEATURES = META["top_features"]
MEDIANS = META["medians"]
MINS = META["mins"]
MAXS = META["maxs"]


@app.route("/")
def index():
    # Build a small form spec for just the top 10 features, with sensible
    # min/max/step values for nice number inputs.
    fields = []
    for name in TOP_FEATURES:
        lo, hi = MINS[name], MAXS[name]
        span = hi - lo
        step = round(span / 100, 4) if span > 0 else 0.01
        fields.append(
            {
                "name": name,
                "label": name.replace("worst", "Worst").replace("mean", "Mean").title(),
                "min": round(lo, 4),
                "max": round(hi, 4),
                "default": round(MEDIANS[name], 4),
                "step": step if step > 0 else 0.01,
            }
        )
    return render_template(
        "index.html", fields=fields, accuracy=round(META["test_accuracy"] * 100, 2)
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True) or {}

    # Build a full 30-feature vector: use submitted values for the top-10
    # displayed features, and the training-set median for the rest.
    row = []
    for name in FEATURE_NAMES:
        if name in payload:
            try:
                row.append(float(payload[name]))
            except (TypeError, ValueError):
                row.append(MEDIANS[name])
        else:
            row.append(MEDIANS[name])

    X = np.array(row).reshape(1, -1)
    X_scaled = scaler.transform(X)

    proba = model.predict_proba(X_scaled)[0]  # [P(malignant), P(benign)]
    pred = int(model.predict(X_scaled)[0])  # 0 = malignant, 1 = benign

    label = META["target_names"][pred]
    malignant_prob = round(float(proba[0]) * 100, 2)
    benign_prob = round(float(proba[1]) * 100, 2)

    return jsonify(
        {
            "label": label,
            "malignant_probability": malignant_prob,
            "benign_probability": benign_prob,
        }
    )


@app.route("/sample/<kind>")
def sample(kind):
    key = "sample_benign" if kind == "benign" else "sample_malignant"
    full_row = META[key]
    # Only return the values for the fields shown in the form.
    subset = {name: round(full_row[name], 4) for name in TOP_FEATURES}
    return jsonify(subset)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
