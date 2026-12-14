import streamlit as st
import joblib
import pandas as pd
import random
import altair
from pathlib import Path

#Title
st.title("Classification Models: Evaluation and Predictions")
st.caption("The Data at a Glance")

#Configuration

st.set_page_config(page_title="Home Network Intrusion Dashboard", layout="wide")

MASTER_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "attacks_combined_master.csv"
TRAINING_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "attacks_combined_training.csv"
TESTING_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "attacks_combined_testing.csv"
MODEL_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "classification_models.joblib"
SCALER_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "scaler.joblib"
RESULTS_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "model_results.csv"
SHORT_RESULTS_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "model_results_short.csv"

@st.cache_data
def find_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

master_df = find_data(MASTER_DATA_PATH)
training_df = find_data(TRAINING_DATA_PATH)
testing_df = find_data(TESTING_DATA_PATH)
models = joblib.load(MODEL_DATA_PATH)
scaler = joblib.load(SCALER_DATA_PATH)
results = find_data(RESULTS_DATA_PATH)
short_results = find_data(SHORT_RESULTS_DATA_PATH)

test_set = pd.get_dummies(
    testing_df,
    columns=['tcp_flags'],
    drop_first=False,
    dtype=float
)

st.header("Model Comparison")
metric_selection = st.selectbox(
    "Select a metric",
    ["Precision", "Recall", "F1-Score", "Accuracy"]
)

comparison = results.set_index("Model")

st.subheader(f"Model Comparison: {metric_selection}")
st.bar_chart(
    short_results,
    x="Model",
    y=metric_selection,
    width=1000,
    height=400,
    horizontal=True
)
st.caption("DT: Decision Tree | K-NN: K-Nearest Neighbours | LR: Logistic Regression | RT: Random Forest | SVC: Support Vector Classification")
st.subheader("Performance Results")
st.caption("Macro Averages")
st.dataframe(
    results,
    hide_index=True,
)


st.subheader("Make a prediction!")

#Model Selection
#Shows a dropdown box, keys returns the model dictionary with the keys ("K-Nearest Neighbours")
model_selected = st.selectbox(
    "Select a Model: ",
    list(models.keys())
)

#Sample Selection
if "sample_idx" not in st.session_state:
    st.session_state.sample_idx = 0

if st.button("Randomly select sample: "):
    st.session_state.sample_idx = random.randrange(len(testing_df))

sample_idx = st.session_state.sample_idx
sample = testing_df.iloc[[sample_idx]]

st.write(f"Sample: {sample_idx}")
st.dataframe(sample)

#Extract Sample
#Retrieves rows and columns by numerical position for the testing dataset
sample = test_set.iloc[[sample_idx]]

#Feature Columns
feature_columns = list(scaler.feature_names_in_)
x_sample = sample[feature_columns]

#Make a Prediction
#Feeds sample to the model, selects item at index 0 to make a prediction with
if st.button("Predict"):
    prediction = models[model_selected].predict(x_sample)[0]
    if prediction == 0:
        st.success("This traffic indicates Normal behaviour")
    elif prediction == 1:
        st.error("This traffic indicates Attack behaviour")
    if "Label" in sample.columns:
        actual = sample["Label"].iloc[0]
        st.write("Actual Label", actual)

st.divider(width="stretch")
