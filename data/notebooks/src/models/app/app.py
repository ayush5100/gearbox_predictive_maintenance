"""Streamlit app for the gearbox fault classifier (trained on simulated data)."""
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[5]
SHOW = ROOT / "showable_things"

LABELS = {
    "oil_temp_c": "Oil temperature (°C)",
    "oil_debris_ppm": "Oil debris (ppm)",
    "rms_g": "Vibration RMS (g)",
    "peak_g": "Vibration peak (g)",
    "crest_factor": "Crest factor",
    "kurtosis": "Kurtosis",
    "amp_1x_g": "Shaft frequency, 25 Hz (g)",
    "amp_2x_g": "2 × shaft, 50 Hz (g)",
    "amp_gmf_g": "Gear mesh, 500 Hz (g)",
    "amp_2gmf_g": "2 × gear mesh, 1000 Hz (g)",
    "sideband_g": "Sidebands, 475 + 525 Hz (g)",
    "env_bpfo_g": "Bearing defect frequency (g)",
}

ACTIONS = {
    "Healthy": "No action needed. Keep to the normal inspection schedule.",
    "Tooth wear": "Check lubricant and inspect tooth surfaces at the next stop.",
    "Tooth crack": "Stop and inspect the gear teeth as soon as possible.",
    "Bearing fault": "Plan a bearing inspection and replacement.",
    "Misalignment": "Check shaft alignment, couplings and mounting bolts.",
}

st.set_page_config(page_title="Gearbox Predictive Maintenance", page_icon="⚙️",
                   layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(SHOW / "06_model" / "gearbox_random_forest_simulated.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(SHOW / "02_data" / "gearbox_features_simulated.csv")


bundle = load_model()
model, features = bundle["model"], bundle["features"]
data = load_data()

st.title("⚙️ Gearbox Predictive Maintenance")
st.warning("Demonstration only: the model was trained on **simulated** data, "
           "not on measurements from a real gearbox.")

single, batch, about = st.tabs(["Single reading", "Upload CSV", "About the model"])

with single:
    example = st.selectbox("Start from a typical example", list(ACTIONS))
    typical = data[data.condition == example][features].median()

    columns = st.columns(3)
    values = {}
    for i, name in enumerate(features):
        values[name] = columns[i % 3].number_input(
            LABELS[name], min_value=0.0, value=round(float(typical[name]), 4),
            step=float(data[name].std() / 4), format="%.4f",
            key=f"{example}_{name}")   # new example resets the inputs

    proba = model.predict_proba(pd.DataFrame([values])[features])[0]
    result = pd.DataFrame({"condition": model.classes_, "probability": proba})
    best = result.loc[result.probability.idxmax()]

    st.subheader(f"Predicted condition: {best.condition}")
    st.metric("Model probability", f"{best.probability:.0%}")
    show = st.success if best.condition == "Healthy" else st.error
    show(ACTIONS[best.condition])

    bars = alt.Chart(result).mark_bar(color="#2a78d6").encode(
        x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%"), title="Probability"),
        y=alt.Y("condition:N", sort="-x", title=None),
        tooltip=["condition", alt.Tooltip("probability:Q", format=".1%")])
    st.altair_chart(bars, width="stretch")

with batch:
    st.write("Upload a CSV with these columns: " + ", ".join(f"`{f}`" for f in features))
    st.download_button("Download a sample CSV",
                       data[features].head(20).to_csv(index=False),
                       "sample_readings.csv", "text/csv")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        try:
            frame = pd.read_csv(upload)
            missing = [f for f in features if f not in frame.columns]
            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                X = frame[features].apply(pd.to_numeric, errors="raise")
                out = frame.copy()
                out["predicted_condition"] = model.predict(X)
                out["probability"] = model.predict_proba(X).max(axis=1)
                st.dataframe(out, width="stretch")
                st.download_button("Download predictions", out.to_csv(index=False),
                                   "predictions.csv", "text/csv")
        except ValueError as error:
            st.error(f"Could not read this file: {error}")

with about:
    st.write("Random forest classifier, 5 conditions, 12 input features. "
             "Accuracy was 96.8% on 500 simulated test records.")
    for folder, name, caption in [
        ("01_objects", "gearbox_schematic_with_sensors", "Gearbox and sensors"),
        ("05_model_results", "confusion_matrix", "Confusion matrix"),
        ("05_model_results", "feature_importance", "Feature importance"),
    ]:
        st.image(str(SHOW / folder / f"{name}.png"), caption=caption, width=800)
