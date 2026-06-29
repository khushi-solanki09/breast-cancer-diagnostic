"""
train_model.py
----------------
Trains a Logistic Regression model on the sklearn Breast Cancer Wisconsin
(Diagnostic) dataset and saves:
  - model/model.pkl          -> trained LogisticRegression model
  - model/scaler.pkl         -> StandardScaler fitted on training data
  - model/feature_meta.json  -> feature names, medians, min/max, sample rows

Run:
    python train_model.py
"""

import json
import pickle

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = list(data.feature_names)
    # In sklearn's encoding: 0 = malignant, 1 = benign
    target_names = list(data.target_names)  # ['malignant', 'benign']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Identify the top-10 most influential features by |coefficient|, so the
    # UI can ask the user for just those and default the rest to the
    # training-set median (keeps the form usable instead of 30 raw inputs).
    coefs = model.coef_[0]
    top_idx = np.argsort(-np.abs(coefs))[:10]
    top_features = [feature_names[i] for i in top_idx]

    medians = {name: float(np.median(X[:, i])) for i, name in enumerate(feature_names)}
    mins = {name: float(np.min(X[:, i])) for i, name in enumerate(feature_names)}
    maxs = {name: float(np.max(X[:, i])) for i, name in enumerate(feature_names)}

    # Grab one real benign and one real malignant sample row for "load sample" buttons
    benign_idx = int(np.where(y == 1)[0][0])
    malignant_idx = int(np.where(y == 0)[0][0])
    sample_benign = {feature_names[i]: float(X[benign_idx, i]) for i in range(len(feature_names))}
    sample_malignant = {feature_names[i]: float(X[malignant_idx, i]) for i in range(len(feature_names))}

    meta = {
        "feature_names": feature_names,
        "top_features": top_features,
        "medians": medians,
        "mins": mins,
        "maxs": maxs,
        "target_names": target_names,
        "test_accuracy": acc,
        "sample_benign": sample_benign,
        "sample_malignant": sample_malignant,
    }

    with open("model/model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("model/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("model/feature_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved model/model.pkl, model/scaler.pkl, model/feature_meta.json")
    print(f"Top 10 features used in the UI form: {top_features}")


if __name__ == "__main__":
    main()
