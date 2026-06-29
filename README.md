INTERN ID : CITS2421

# Breast Cancer Diagnostic — Malignancy Risk Estimator

A full-stack ML web app that predicts whether a breast tumor is **benign** or **malignant** from cell-nuclei measurements, using a Logistic Regression model trained on the classic **Breast Cancer Wisconsin (Diagnostic)** dataset (built into scikit-learn).

**Live demo (local):** run with `python app.py` → http://127.0.0.1:5000

![status](https://img.shields.io/badge/accuracy-98.25%25-2DD4BF) ![python](https://img.shields.io/badge/python-3.10+-blue) ![flask](https://img.shields.io/badge/flask-3.0-black)

## Features
- Logistic Regression classifier, **98.25% test accuracy**
- Flask REST backend (`/predict`, `/sample/<kind>`) serving a scikit-learn model
- Vanilla JS frontend — form submits via `fetch()`, no page reload
- UI shows only the **top 10 most predictive features** (out of 30) for usability; the remaining 20 are auto-filled with training-set medians
- "Load benign sample" / "Load malignant sample" buttons pull real rows from the dataset
- Custom radial risk gauge built with CSS `conic-gradient`

## Project structure
```
01-breast-cancer-diagnostic/
├── app.py                  # Flask backend + prediction API
├── train_model.py          # Trains and saves the model
├── model/
│   ├── model.pkl            # Trained LogisticRegression
│   ├── scaler.pkl           # StandardScaler
│   └── feature_meta.json    # Feature stats + sample rows
├── templates/index.html
├── static/style.css
├── static/script.js
└── requirements.txt
```

## How it works
1. **Training** (`train_model.py`): loads `sklearn.datasets.load_breast_cancer()`, splits 80/20, scales features with `StandardScaler`, fits `LogisticRegression`, and saves the model + scaler + metadata (medians, min/max, two real sample rows for the UI).
2. **Backend** (`app.py`): on `/predict`, merges the 10 form values with the 20 median-filled values into a 30-feature vector, scales it, and returns `predict_proba()` as JSON.
3. **Frontend**: a single form posts JSON to `/predict` via `fetch`; the response updates a CSS-based risk gauge and verdict badge without reloading the page.

## Run locally
```bash
pip install -r requirements.txt
python train_model.py   # regenerates model/ (already included, but you can retrain)
python app.py
# open http://127.0.0.1:5000
```

## Dataset
- Source: `sklearn.datasets.load_breast_cancer` — UCI ML Repository "Breast Cancer Wisconsin (Diagnostic)" dataset, 569 samples, 30 numeric features.

## Disclaimer
Built for educational/portfolio purposes only. Not a medical device — do not use for real diagnostic decisions.

## Author
Khushi — B.Tech CSE, JUET Guna · Built as part of placement portfolio prep.
