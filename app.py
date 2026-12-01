from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).resolve().with_name("deployment_model.joblib")
INPUTS = {
    "Air temperature [K]": ("Air temperature (K)", 0.1, 0.1),
    "Process temperature [K]": ("Process temperature (K)", 0.1, 0.1),
    "Rotational speed [rpm]": ("Rotational speed (rpm)", 0, 1),
    "Torque [Nm]": ("Torque (Nm)", 0.0, 0.1),
    "Tool wear [min]": ("Tool wear (min)", 0, 1),
}


@st.cache_resource
def load_bundle(path, modified_at):
    return joblib.load(path)


def load_example(values):
    st.session_state.update(values)
    st.session_state.pop("prediction", None)


st.set_page_config(page_title="Machine failure predictor", layout="wide")
st.title("Machine failure predictor")

if not MODEL_PATH.is_file():
    st.error("Run the AI4I notebook to export deployment_model.joblib before starting the app.")
    st.stop()

bundle = load_bundle(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
st.write(f"The deployed **{bundle['name']}** was trained on all {bundle['training_size']:,} observations.")
st.caption("Educational demonstration using synthetic data. Enter the measurements for one operating observation.")

examples = bundle["examples"]
if "Type" not in st.session_state:
    load_example(next(iter(examples.values())))

st.subheader("Try an example")
for column, (label, values) in zip(st.columns(len(examples)), examples.items()):
    column.button(label, on_click=load_example, args=(values,))

with st.form("operating_conditions"):
    st.subheader("Operating conditions")
    left, right = st.columns(2)
    left.selectbox("Product type", bundle["product_types"], key="Type")
    for index, (feature, (label, minimum, step)) in enumerate(INPUTS.items()):
        column = left if index < 2 else right
        column.number_input(label, min_value=minimum, step=step, key=feature)
    submitted = st.form_submit_button("Predict failure", type="primary")

if submitted:
    inputs = pd.DataFrame([{name: st.session_state[name] for name in bundle["features"]}])
    model = bundle["model"]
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
    st.caption("The score has not been calibrated for real machines.")

st.subheader("Held-out evaluation")
metrics = bundle["metrics"]
failures = metrics["tp"] + metrics["fn"]
st.caption(
    f"Before the full-data refit, the training-only model was evaluated on "
    f"{bundle['test_size']:,} held-out observations with {failures} actual failures."
)
precision, recall, caught, alarms = st.columns(4)
precision.metric("Precision", f"{metrics['precision']:.1%}")
recall.metric("Recall", f"{metrics['recall']:.1%}")
caught.metric("Failures detected", f"{metrics['tp']} of {failures}")
alarms.metric("False alarms", metrics["fp"])
st.markdown("[AI4I 2020 dataset and citation](https://doi.org/10.24432/C5HS5C)")
