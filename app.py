import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
st.set_page_config(page_title="JalRakshak", page_icon="💧", layout="wide")
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
MODEL_PATH = "models/water_model.pkl"
FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"
]


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def sigmoid(z):
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def predict_probability(model, values):
    row = np.asarray(values, dtype=float).reshape(1, -1)
    row = np.where(np.isnan(row), model["medians"], row)

    if model["model_type"] == "logistic":
        scaled = (row - model["means"]) / model["scales"]
        design = np.column_stack([np.ones(len(scaled)), scaled])
        return float(sigmoid(design @ model["coefficients"])[0])

    node = model["tree"]
    sample = row[0]
    while node["feature"] is not None:
        if sample[node["feature"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return float(node["probability"])


st.title("💧 JalRakshak")
st.subheader("Smart Water Quality Monitoring and Prediction System")
st.markdown("---")

st.sidebar.title("Navigation")
st.sidebar.markdown(
    "💧 **JalRakshak**\n\n"
    "Smart Water Quality Monitoring System"
)

st.sidebar.markdown("---")
menu = st.sidebar.selectbox(
    "Choose an option",
    ["Home", "Water Quality Prediction", "Model Performance", "Prediction History", "About"]
)
st.sidebar.markdown("---")
st.sidebar.caption("🌊 Protect Water, Protect Life")
st.sidebar.caption("JalRakshak | ML-Based Prediction")
model = load_model()

if menu == "Home":

    # Welcome section
    st.markdown(
        """
        <div style="
            background: linear-gradient(120deg, #075985, #0e7490);
            padding: 35px;
            border-radius: 15px;
            color: white;
            text-align: center;
        ">
            <h1>💧 Welcome to JalRakshak</h1>
            <h3>Smart Water Quality Monitoring and Prediction System</h3>
            <p>Protect Water, Protect Life</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.subheader("📊 Dashboard Overview")
    st.markdown("---")
    total_predictions = len(st.session_state.prediction_history)

    potable_count = sum(
        1 for item in st.session_state.prediction_history
        if item["Prediction"] == "Potable"
    )

    not_potable_count = total_predictions - potable_count

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="📊 Total Predictions",
            value=total_predictions
        )

    with col2:
        st.metric(
            label="💧 Potable",
            value=potable_count
        )

    with col3:
        st.metric(
            label="⚠️ Not Potable",
            value=not_potable_count
        )
    st.write("")

    # Project introduction
    st.header("About Our Project")

    st.write(
        """
        JalRakshak is a Machine Learning-based project designed
        to predict water potability using nine water-quality
        parameters.

        It uses trained ML algorithms to analyse water measurements
        and generate an educational prediction about water potability.
        """
    )

    # Dashboard metrics
    st.header("📊 Model Overview")

    if model is not None and "test_metrics" in model:

        metrics = model["test_metrics"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Selected Algorithm",
            "Decision Tree"
        )

        col2.metric(
            "Test Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        col3.metric(
            "Balanced Accuracy",
            f"{metrics['balanced_accuracy'] * 100:.2f}%"
        )
    st.subheader("📈 Prediction Distribution")
    st.markdown("---")
    if total_predictions > 0:
        chart_data = pd.DataFrame({
            "Water Quality": ["Potable", "Not Potable"],
            "Predictions": [potable_count, not_potable_count]
        })
    st.subheader("📊 Prediction Comparison")

    st.subheader("📈 Prediction Distribution")
    st.markdown("---")
    if total_predictions > 0:
        chart_data = pd.DataFrame({
            "Water Quality": ["Potable", "Not Potable"],
            "Predictions": [potable_count, not_potable_count]
        })

        # Pie Chart
        st.plotly_chart(
            __import__("plotly.express").express.pie(
                chart_data,
                names="Water Quality",
                values="Predictions",
                title="Potable vs Not Potable"
            ),
            use_container_width=True
        )

        # Bar Chart
        st.subheader("📊 Prediction Comparison")

        st.bar_chart(
            chart_data.set_index("Water Quality"),
            y="Predictions"
        )

    else:
        st.info("Make your first prediction to view the charts.")
        # Why JalRakshak section
    st.markdown("---")

    st.subheader("🌍 Why JalRakshak?")

    st.write(
        "JalRakshak is a machine-learning-based water quality "
        "prediction system designed to estimate water potability "
        "using nine important water-quality parameters."
    )

    st.info(
        "Note: JalRakshak is an educational prediction tool. "
        "Its predictions should not replace certified laboratory testing."
    )
    # Main features
    st.header("✨ Key Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("💧 Water Analysis")
        st.write(
            "Enter nine water-quality measurements "
            "for analysis."
        )

    with col2:
        st.subheader("🤖 ML Prediction")
        st.write(
            "Uses a trained Machine Learning model "
            "to estimate water potability."
        )

    with col3:
        st.subheader("📈 Model Performance")
        st.write(
            "Explore model accuracy, precision, "
            "recall and other evaluation metrics."
        )

    # Water quality parameters
    
st.header("🔬 Water Quality Parameters")

parameters = [
    ("pH", "Measures how acidic or alkaline water is."),
    ("Hardness", "Measures dissolved minerals such as calcium and magnesium."),
    ("Solids", "Measures total dissolved solids in water."),
    ("Chloramines", "Measures chloramine concentration."),
    ("Sulfate", "Measures sulfate concentration."),
    ("Conductivity", "Indicates the ability of water to conduct electricity."),
    ("Organic Carbon", "Measures organic carbon content."),
    ("Trihalomethanes", "Measures trihalomethane concentration."),
    ("Turbidity", "Indicates the cloudiness of water.")
]

columns = st.columns(3)

for i, (name, description) in enumerate(parameters):
    with columns[i % 3]:
        with st.container(border=True):
            st.subheader(name)
if menu == "Home":
    st.header("Welcome to JalRakshak")

    with st.expander("Explore the nine parameters"):

        parameters = [
            ("pH", "Measures how acidic or alkaline water is."),
            ("Hardness", "Measures dissolved minerals such as calcium and magnesium."),
            ("Solids", "Measures total dissolved solids in water."),
            ("Chloramines", "Measures chloramine concentration."),
            ("Sulfate", "Measures sulfate concentration."),
            ("Conductivity", "Indicates the ability of water to conduct electricity."),
            ("Organic Carbon", "Measures organic carbon content."),
            ("Trihalomethanes", "Measures trihalomethane concentration."),
            ("Turbidity", "Indicates the cloudiness of water.")
        ]

        for name, description in parameters:
            st.markdown(f"**{name}:** {description}")

    # How the system works
    st.header("⚙️ How JalRakshak Works")

    st.markdown(
        """
        1. **Input:** Enter water-quality measurements.
        2. **Processing:** The trained ML model analyses the values.
        3. **Prediction:** The system estimates water potability.
        4. **Result:** View the predicted class and model-estimated probability.
        """
    )

    # Safety disclaimer
    st.warning(
        "Important: JalRakshak is an educational ML project. "
        "Its predictions are not a substitute for laboratory "
        "water testing or official drinking-water standards."
    )


elif menu == "Water Quality Prediction":
    st.header("💧 Water Quality Prediction")
    st.write("Enter the nine water-quality measurements below.")

    if model is None:
        st.warning("The trained model was not found. Train it using train_model.py first.")
        st.code(r".\venv312\Scripts\python.exe train_model.py", language="powershell")
        st.stop()

    st.caption(f"Selected model: {model.get('algorithm', 'Trained model')}")

    with st.form("water_quality_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
            hardness = st.number_input("Hardness", min_value=0.0, value=200.0, step=1.0)
            solids = st.number_input("Solids (ppm)", min_value=0.0, value=20000.0, step=100.0)

        with c2:
            chloramines = st.number_input("Chloramines", min_value=0.0, value=7.0, step=0.1)
            sulfate = st.number_input("Sulfate", min_value=0.0, value=330.0, step=1.0)
            conductivity = st.number_input("Conductivity", min_value=0.0, value=400.0, step=1.0)

        with c3:
            organic_carbon = st.number_input("Organic Carbon", min_value=0.0, value=14.0, step=0.1)
            trihalomethanes = st.number_input("Trihalomethanes", min_value=0.0, value=66.0, step=0.1)
            turbidity = st.number_input("Turbidity", min_value=0.0, value=4.0, step=0.1)

        submitted = st.form_submit_button("Predict Water Potability", type="primary")

    if submitted:
        if (
            hardness > 1000 or
            solids > 100000 or
            chloramines > 20 or
            sulfate > 1000 or
            conductivity > 2000 or
            organic_carbon > 50 or
            trihalomethanes > 300 or
            turbidity > 20
        ):
            st.error("Please check your inputs. One or more values are outside the allowed validation limits.")
            st.stop()

        values = [
            ph, hardness, solids, chloramines, sulfate,
            conductivity, organic_carbon, trihalomethanes, turbidity
        ]

        probability = predict_probability(model, values)
        prediction = int(probability >= model.get("threshold", 0.5))

        history_record = {
            "Date & Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            "pH": ph,
            "Hardness": hardness,
            "Solids": solids,
            "Chloramines": chloramines,
            "Sulfate": sulfate,
            "Conductivity": conductivity,
            "Organic Carbon": organic_carbon,
            "Trihalomethanes": trihalomethanes,
            "Turbidity": turbidity,
            "Potability Probability": f"{probability * 100:.1f}%",
            "Prediction": "Potable" if prediction == 1 else "Not Potable"
        }

        st.session_state.prediction_history.append(history_record)

        st.markdown("---")
        st.subheader("💧 Water Quality Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Potability Probability", f"{probability * 100:.1f}%")

        with col2:
            st.metric("Non-Potability Probability", f"{(1 - probability) * 100:.1f}%")

        st.write("### 📊 Probability Visualization")
        st.progress(float(probability))

        if prediction == 1:
            st.success("✅ Model Prediction: POTABLE (Class 1)")
            st.info(
                "The model predicts that this water sample belongs "
                "to the potable class based on the provided measurements. "
                "However, this does not confirm that the water is safe to drink."
            )
        else:
            st.error("⚠️ Model Prediction: NOT POTABLE (Class 0)")
            st.info(
                "The model predicts that this water sample belongs "
                "to the non-potable class based on the provided measurements. "
                "Further laboratory testing is recommended."
            )

        st.warning(
            "This is an educational machine-learning estimate, "
            "not a laboratory water-safety test. Do not use it alone "
            "to decide whether water is safe to drink."
        )


elif menu == "Model Performance":
    st.header("Model Performance")

    if model is None or "test_metrics" not in model:
        st.info("Train the model first to see evaluation metrics.")

    else:
        m = model["test_metrics"]
        st.write(f"Selected algorithm: **{model['algorithm']}**")

        a, b = st.columns(2)
        a.metric("Test accuracy", f"{m['accuracy'] * 100:.2f}%")
        b.metric("Balanced accuracy", f"{m['balanced_accuracy'] * 100:.2f}%")
        st.write("Class 0 — precision: {:.2f}, recall: {:.2f}, F1: {:.2f}".format(
            m["precision_0"], m["recall_0"], m["f1_0"]))
        st.write("Class 1 — precision: {:.2f}, recall: {:.2f}, F1: {:.2f}".format(
            m["precision_1"], m["recall_1"], m["f1_1"]))
        st.caption("Metrics are measured on a held-out test split. The majority baseline is shown in the training output.")
elif menu == "Prediction History":
    st.header("📜 Prediction History")

    history = st.session_state.prediction_history

    if len(history) == 0:
        st.info("No prediction history available. Make a prediction first.")
    else:
        st.success(f"Total predictions: {len(history)}")

        st.dataframe(
            history,
            width="stretch",
            hide_index=True
        )
        csv_data = pd.DataFrame(history).to_csv(index=False)

        st.download_button(
            label="📥 Download Prediction History",
            data=csv_data,
            file_name="jalrakshak_prediction_history.csv",
            mime="text/csv"
        )
        if st.button("Clear Prediction History"):
            st.session_state.prediction_history = []
            st.rerun()
elif menu == "About":
    st.header("About JalRakshak")
    st.write(
        "JalRakshak uses NumPy-based Logistic Regression and Decision Tree "
        "candidates. It selects a model using a validation split and evaluates "
        "the selected model on a separate test split."
    )

st.markdown("---")
st.caption("JalRakshak | Protect Water, Protect Life 💧")
