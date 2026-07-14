"""
F1 Pit Stop Predictor — Kaggle Playground Series 2026
Interactive showcase of a LightGBM model that predicts the probability a
Formula 1 driver pits on the next lap. Validation ROC-AUC ≈ 0.949.
"""

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="F1 Pit Stop Predictor", page_icon="🏎️", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load("model/f1_pit_lgbm.joblib")
    meta = joblib.load("model/f1_meta.joblib")
    return model, meta


model, meta = load_artifacts()
ORDER = meta["feature_order"]
COMPOUNDS = meta["categories"]["Compound"]
RACES = meta["races"]
YEARS = meta["years"]
RANGES = meta["num_ranges"]  # {col: (low, median, high)}


def build_row(inputs):
    """Assemble a single-row DataFrame in the exact training column order/dtypes."""
    row = pd.DataFrame([inputs])[ORDER]
    row["Compound"] = pd.Categorical(row["Compound"], categories=COMPOUNDS)
    row["Race"] = pd.Categorical(row["Race"], categories=meta["categories"]["Race"])
    return row


def predict(inputs):
    return float(model.predict_proba(build_row(inputs))[0][1])


# ---------------------------------------------------------------------------
st.title("🏎️ F1 Pit Stop Predictor")
st.caption("Kaggle Playground Series 2026 · LightGBM · validation ROC-AUC ≈ **0.949**")

st.markdown(
    "Will the driver pit on the **next lap**? Set the race situation below and "
    "the model returns a probability. Trained on 439,140 laps from 104 Grands "
    "Prix (2022-2025)."
)

tab_predict, tab_model = st.tabs(["🔮 Predict", "📊 How the model was built"])

# ===========================================================================
with tab_predict:
    col1, col2 = st.columns(2)
    with col1:
        race = st.selectbox("Grand Prix", RACES,
                            index=RACES.index("Monaco Grand Prix")
                            if "Monaco Grand Prix" in RACES else 0)
        compound = st.selectbox("Tyre compound", COMPOUNDS,
                                index=COMPOUNDS.index("MEDIUM")
                                if "MEDIUM" in COMPOUNDS else 0)
        tyre_life = st.slider("Tyre age (laps)", 1, 45,
                              int(RANGES["TyreLife"][1]),
                              help="How many laps the current tyres have run")
    with col2:
        lap = st.slider("Lap number", 1, 78, int(RANGES["LapNumber"][1]))
        progress = st.slider("Race progress", 0.0, 1.0,
                             round(RANGES["RaceProgress"][1], 2),
                             help="0 = lights out, 1 = chequered flag")
        position = st.slider("Track position", 1, 20, int(RANGES["Position"][1]))

    with st.expander("Advanced inputs (sensible defaults otherwise)"):
        c1, c2 = st.columns(2)
        with c1:
            stint = st.slider("Stint number", 1, 6, int(RANGES["Stint"][1]))
            year = st.selectbox("Season", YEARS, index=len(YEARS) - 1)
            pitstop = 1 if st.checkbox("Pitted this lap?") else 0
            driver_rate = st.slider(
                "Driver's historical pit tendency", 0.0, 0.40,
                round(meta["prior"], 2), 0.01,
                help="Average share of laps this driver pits (0.20 ≈ typical)")
        with c2:
            laptime = st.slider("Lap time (s)", 68.0, 120.0,
                                round(RANGES["LapTime (s)"][1], 1))
            delta = st.slider("Lap time delta (s)", -30.0, 30.0,
                              round(RANGES["LapTime_Delta"][1], 1),
                              help="Change vs previous lap; positive = slowing down")
            degradation = st.slider("Cumulative degradation", -120.0, 60.0,
                                    round(RANGES["Cumulative_Degradation"][1], 1))
            pos_change = st.slider("Recent position change", -10, 10,
                                   int(RANGES["Position_Change"][1]))

    inputs = {
        "Compound": compound, "Race": race, "Year": year, "PitStop": pitstop,
        "LapNumber": lap, "Stint": stint, "TyreLife": tyre_life,
        "Position": position, "LapTime (s)": laptime, "LapTime_Delta": delta,
        "Cumulative_Degradation": degradation, "RaceProgress": progress,
        "Position_Change": pos_change, "driver_pit_rate": driver_rate,
    }

    prob = predict(inputs)
    st.metric("Probability of pitting next lap", f"{prob:.1%}")
    st.progress(prob)
    if prob >= 0.5:
        st.warning("🔧 The box is calling — high pit probability.")
    else:
        st.success("🏁 Staying out — low pit probability.")

    # Showcase: sweep tyre age and watch the probability climb
    st.markdown("#### How pit probability changes with tyre age")
    sweep = pd.DataFrame(
        [{**inputs, "TyreLife": t} for t in range(1, 46)])
    sweep["Compound"] = pd.Categorical(sweep["Compound"], categories=COMPOUNDS)
    sweep["Race"] = pd.Categorical(sweep["Race"], categories=meta["categories"]["Race"])
    curve = pd.Series(model.predict_proba(sweep[ORDER])[:, 1],
                      index=range(1, 46), name="P(pit next lap)")
    curve.index.name = "Tyre age (laps)"
    st.line_chart(curve)
    st.caption("Everything else held at your settings — only tyre age varies. "
               "Older tyres → higher pit probability, exactly as a race engineer "
               "would expect.")

# ===========================================================================
with tab_model:
    st.markdown("""
### The problem

Predict the probability that an F1 driver pits on the **next lap**. It's a
binary classification task scored by **ROC-AUC**, so the model outputs a
probability, not a yes/no.

### Why LightGBM (and not deep learning)?

The data is **tabular** — 439k rows of mixed numeric and categorical features.
On tabular data, gradient boosting almost always beats neural networks while
training in seconds. The competition leaderboard agrees: it's boosting models
all the way down.

### Model comparison (honest 5-fold out-of-fold AUC)
""")
    board = (pd.Series(meta["scoreboard"], name="ROC-AUC")
             .sort_values(ascending=False)
             .map("{:.4f}".format)
             .rename_axis("Model")
             .reset_index())
    st.table(board)
    st.markdown(
        "**The plot twist:** hand-engineered features (per-race pit windows, "
        "compound-relative tyre age) actually *hurt* — this synthetic dataset "
        "didn't hide that signal in the target. The lesson isn't *don't engineer "
        "features*, it's **engineer, then verify against an honest scoreboard.**")

    st.markdown("### What the model pays attention to")
    imp = pd.Series(meta["importance"]).sort_values().tail(10)
    st.bar_chart(imp)
    st.caption("LightGBM feature importance (higher = more used in splits). "
               "Tyre degradation, race identity and driver tendency lead.")

    st.markdown(
        "---\n"
        "Built as a showcase for the **Kaggle Playground Series 2026** "
        "F1 pit-stop competition. The full notebook covers EDA, leakage-safe "
        "target encoding, 5-fold cross-validation and model comparison.")
