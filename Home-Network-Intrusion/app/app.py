import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

#Title
st.title("Home Network Intrusion Dashboard")
st.caption("Streamlit Demonstration")

#Configuration

st.set_page_config(page_title="Home Network Intrusion Dashboard", layout="wide")

#Sets the path to the relevant files in the file system
MASTER_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "attacks_combined_master.csv"
TRAINING_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "attacks_combined_training.csv"
TESTING_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "attacks_combined_testing.csv"

@st.cache_data
def find_data(path: Path) -> pd.Dataframe:
    df = pd.read_csv(path)
    return df

master_df = find_data(MASTER_DATA_PATH)
training_df = find_data(TRAINING_DATA_PATH)
testing_df = find_data(TESTING_DATA_PATH)

#Statistics
col1, col2, col3, col4 = st.columns(4)
#Four columns that show a different statistic from the dataset
with col1:
    col1.metric("Total Samples", f"{len(master_df):,}")
    st.caption("Missing Values: Master")
    #Shows how many missing values there are
    st.dataframe(master_df.isnull().sum())    
with col2:
    col2.metric("Training Samples", f"{len(training_df):,}")
    st.caption("Missing Values: Training")
    st.dataframe(training_df.isnull().sum())
with col3:
    col3.metric("Testing Samples", f"{len(testing_df):,}")
with col4:
    col4.metric("Features", len(master_df.columns) - 1)

#Head
st.subheader("Master Dataset")
st.dataframe(master_df.head(20))

#Encoding
dropped = ['ip_protocol', 'ip_frag', 'tcp_flag_syn', 'tcp_flag_ack', 'tcp_flag_rst', 'tcp_flag_fin', 'Label', 'Type']
pre_enc = master_df.drop(columns=dropped, axis='columns')

post_enc = pd.get_dummies(
    pre_enc,
    columns=['tcp_flags'],
    drop_first=False,
    dtype=float
)

st.subheader("Encoded Dataset")
st.dataframe(post_enc.head(20))

#Class Distribution
#Make narrower
#Axes

st.subheader("Class Distribution Counts")
dist_counts = pd.DataFrame({
    "Behaviour": ["Normal", "Attack"],
    "Count": [
        (master_df["Label"] == 0).sum(),
        (master_df["Label"] == 1).sum()
    ]
})
#Maps colours to the classes
dist_counts["Colours"] = [
     "#CFF800",
     "#FF0000"
]
#dist_counts = master_df["Label"].value_counts().reset_index()
#dist_counts.columns = ["Label", "Count"]
#dist_counts["Behaviour"] = dist_counts["Label"].map({0: "Normal", 1: "Attack"})
#dist_counts["Colours"] = dist_counts["Behaviour"].map(colors)
st.bar_chart(
    dist_counts,
    x="Behaviour",
    y="Count",
    width=500,
    height=500,
    color="Colours"
    )
