from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
EXAMPLES = {
    "Low score · L": ("L", 303.7, 312.4, 1513, 40.1, 135),
    "Low score · M": ("M", 302.5, 311.9, 1340, 59.4, 60),
    "Moderate score · H": ("H", 300.9, 312.0, 1397, 42.7, 212),
    "Below cutoff · L": ("L", 302.6, 311.6, 1311, 53.2, 0),
    "Above cutoff · M": ("M", 302.1, 310.7, 1376, 46.3, 210),
    "Above cutoff · H": ("H", 302.7, 310.8, 1275, 55.0, 25),
}


@st.cache_resource
def load_model():
    path = Path(__file__).resolve().parent / "predictive_maintenance_forest.joblib"
    return joblib.load(path)


def load_example(values):
    st.session_state.update(dict(zip(FEATURES, values)))
    st.session_state.pop("prediction", None)


st.set_page_config(page_title="Machine failure predictor", layout="wide")
st.title("Machine failure predictor")
st.write("Classify one operating observation with the tuned AI4I Random Forest.")

if FEATURES[0] not in st.session_state:
    load_example(next(iter(EXAMPLES.values())))

st.subheader("Try an example")
st.caption("Each example fills all six inputs from a held-out synthetic observation. You can edit any value.")
for column, (label, values) in zip(st.columns(3), list(EXAMPLES.items())[:3]):
    column.button(label, on_click=load_example, args=(values,), width="stretch")
for column, (label, values) in zip(st.columns(3), list(EXAMPLES.items())[3:]):
    column.button(label, on_click=load_example, args=(values,), width="stretch")

with st.form("operating_conditions"):
    st.subheader("Operating conditions")
    left, right = st.columns(2)
    with left:
        st.selectbox("Product type", ("L", "M", "H"), key=FEATURES[0])
        st.number_input("Air temperature (K)", min_value=0.1, step=0.1, key=FEATURES[1])
        st.number_input("Process temperature (K)", min_value=0.1, step=0.1, key=FEATURES[2])
    with right:
        st.number_input("Rotational speed (rpm)", min_value=0, step=1, key=FEATURES[3])
        st.number_input("Torque (Nm)", min_value=0.0, step=0.1, key=FEATURES[4])
        st.number_input("Tool wear (min)", min_value=0, step=1, key=FEATURES[5])
    submitted = st.form_submit_button("Predict failure", type="primary")

if submitted:
    model = load_model()
    inputs = pd.DataFrame([{name: st.session_state[name] for name in FEATURES}])
    st.session_state.prediction = (
        int(model.predict(inputs)[0]),
        float(model.predict_proba(inputs)[0, 1]),
    )

if "prediction" in st.session_state:
    label, score = st.session_state.prediction
    if label:
        st.warning("Failure flagged")
    else:
        st.success("No failure flagged")
    st.metric("Model failure score", f"{score:.1%}")
    st.caption("The model uses its default class decision. The score has not been calibrated for real machines.")

st.subheader("Held-out evaluation")
st.caption("2,000 synthetic observations · 68 actual failures")
precision, recall, caught, alarms = st.columns(4)
precision.metric("Precision", "90.0%")
recall.metric("Recall", "52.9%")
caught.metric("Failures detected", "36 of 68")
alarms.metric("False alarms", "4")
st.write("Educational demonstration using synthetic data. It classifies the recorded operating point.")
st.markdown("[AI4I 2020 dataset and citation](https://doi.org/10.24432/C5HS5C)")
