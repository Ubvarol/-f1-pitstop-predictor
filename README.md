# 🏎️ F1 Pit Stop Predictor

Interactive Streamlit app that predicts the probability a Formula 1 driver
pits on the **next lap** — built for the **Kaggle Playground Series 2026**
competition (metric: ROC-AUC).

- **Model:** LightGBM, 5-fold cross-validated, validation ROC-AUC ≈ **0.949**
- **Data:** 439,140 laps across 104 Grands Prix (2022-2025)
- **Live app:** deployed on Streamlit Community Cloud

## Features

- **Predict tab** — set the race situation (tyre age, compound, lap, position,
  race progress, …) and get a live pit probability, plus a chart showing how
  the probability climbs as tyres age.
- **How the model was built tab** — problem framing, why gradient boosting over
  deep learning, an honest 5-fold model comparison, and feature importance.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

```
streamlit_app/
├── app.py                    # the Streamlit app
├── requirements.txt
└── model/
    ├── f1_pit_lgbm.joblib     # trained LightGBM model
    └── f1_meta.joblib         # feature metadata, ranges, scoreboard
```

The model is trained in the accompanying notebook
(`f1_pitstop_prediction.ipynb`), which also covers EDA, leakage-safe target
encoding, and the feature-engineering ablation that produced the final model.
