import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

#Title
st.title("Taking a Deep Dive")
st.header("Master Dataset")
st.text("The initial Exploratory Data Analysis attempted to find broad patterns across the attack scenarios, few meaningful patterns were identified.")

#Configuration

st.set_page_config(page_title="Home Network Intrusion Dashboard", layout="wide")
col1, col2 = st.columns(2)

MASTER_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "attacks_combined_master.csv"
TRAINING_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "attacks_combined_training.csv"
TESTING_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "attacks_combined_testing.csv"
ATTACK2_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "Attack2.csv"
NORMAL_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "Normal.csv"


@st.cache_data
def find_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

master_df = find_data(MASTER_DATA_PATH)
training_df = find_data(TRAINING_DATA_PATH)
testing_df = find_data(TESTING_DATA_PATH)
attack2 = find_data(ATTACK2_DATA_PATH)
normal = find_data(NORMAL_DATA_PATH)

with col1: 
    st.subheader("Flow Packet Count vs Flow Byte Count")

    master_df["Behaviour"] = master_df["Label"].map({
        0: "Normal",
        1: "Attack"
    })

    st.scatter_chart(
        master_df,
        x = "flow_packet_count",
        y = "flow_byte_count",
        color="Behaviour",
        width=750,
        height=250
    )

with col2:
    st.subheader("Flow Inter Packet Delay")
    st.caption("Why the time between network packets matters")
    packet_delay = master_df.groupby("Label")["flow_inter_packet_delay"].median()
    packet_delay.index = packet_delay.index.map({
        0: "Normal",
        1: "Attack"
    })

    st.bar_chart(
        packet_delay,
        width=500,
        height=250,
        horizontal=True
        )

st.subheader("Flow Packet Count vs Flow Mean Packet Size")
st.caption("Does the relationship between the number of packets and the size of packets indicate attack behaviour?")

master_df["Behaviour"] = master_df["Label"].map({
    0: "Normal",
    1: "Attack"
})

st.scatter_chart(
    master_df,
    x="flow_packet_count",
    y="flow_mean_packet_size",
    color="Behaviour",
    width=750,
    height=250
)

st.divider(width="stretch")
st.header("Attack Scenario Two: Cloud Data Exfiltration")
st.text("This attack scenario sees a hostile actor attempt to send data from the target machine to a cloud environment (GitHub Repository).")

col1, col2 = st.columns(2)

with col1:
    #Flow Byte Count Histogram (Attack)

    #The data is between 0 and 15 million bytes (15MB)
    #The data is split into 15 ranges of values
    #of 1,000,000 bytes each (1 Megabyte)
    bins = np.linspace(0, 15000000, 16)

    #Normalisation: Each row is given equal relevance inside each class
    #This is to prevent bias from either class
    attack2_weights = np.ones(len(attack2)) / len(attack2) * 100
    normal_weights = np.ones(len(normal)) / len(normal) * 100

    #Flow Packet Count Histogram Comparison
    #Numpy histogram
    attack_hist, _ = np.histogram(attack2['flow_byte_count'], bins=bins, weights=attack2_weights)
    normal_hist, _ = np.histogram(normal['flow_byte_count'], bins=bins, weights=normal_weights)

    #Combines the two histograms, removes the last bin so it's just 15 bins of 1,000,000 bytes each
    comb_hist = pd.DataFrame({
        "Flow Byte Count (Bytes)": bins[:-1],
        "Attack": attack_hist,
        "Normal": normal_hist
        })
    st.bar_chart(
        comb_hist,
        x="Flow Byte Count (Bytes)",
        y=["Attack", "Normal"],
        y_label="Frequency (%)",
        color=['#FF0000', '#00800080'],
        stack="layered",
        height=500
    )

    #Flow Packet Size Standard Deviation Comparative Histograms
    
    #Returns highest value from both attack and normal
    max_std = max(
        attack2['flow_packet_size_stddev'].max(),
        normal['flow_packet_size_stddev'].max()
    )

    #Range is between 0 and the maximum standard deviation value in 15 bins
    std_bins = np.linspace(0, max_std, 16)

    #print(attack2_data['flow_inter_packet_delay'].describe())
    #print(normal_data['flow_inter_packet_delay'].describe())

    attack_hist, _ = np.histogram(attack2['flow_packet_size_stddev'], bins=std_bins, weights=attack2_weights)
    normal_hist, _ = np.histogram(normal['flow_packet_size_stddev'], bins=std_bins, weights=normal_weights)

    #The Standard Deviation is rounded up to 2 decimal places for improved readability
    comb_hist_std = pd.DataFrame({
        "Flow Packet Size Standard Deviation (Bytes)": np.round(std_bins[:-1], 2),
        "Attack": attack_hist,
        "Normal": normal_hist
    })
    st.bar_chart(
        comb_hist_std,
        x="Flow Packet Size Standard Deviation (Bytes)",
        y=["Attack", "Normal"],
        y_label="Frequency (%)",
        color=['#FF0000', '#00800080'],
        stack="layered",
        height=500
    )

    #Flow Byte Count vs Flow Packet Size Standard Deviation Scatterplot

    #Assigns each class to a behaviour and combines the datasets
    bcps_scatter = pd.concat([
        attack2.assign(Behaviour="Attack"),
        normal.assign(Behaviour="Normal")
    ], ignore_index=True)

    st.scatter_chart(
        bcps_scatter,
        x="flow_byte_count",
        y="flow_packet_size_stddev",
        x_label="Flow Byte Count (Bytes)",
        y_label="Flow Packet Size Standard Deviation (Bytes)",
        color="Behaviour",
        size=2,
        height=500
    )

    #Flow Mean Packet Size vs Flow Packet Size Standard Deviation Scatterplot
    mpsps_scatter = pd.concat([
        attack2.assign(Behaviour="Attack"),
        normal.assign(Behaviour="Normal")
    ], ignore_index=True)

    st.scatter_chart(
        mpsps_scatter,
        x="flow_mean_packet_size",
        y="flow_packet_size_stddev",
        x_label="Flow Mean Packet Size (Bytes)",
        y_label="Flow Packet Size Standard Deviation (Bytes)",
        color="Behaviour",
        size=2,
        height=500
    )


with col2:
    #Flow Mean Packet Size vs Flow Inter-Packet Delay
    mpsps_scatter = pd.concat([
        attack2.assign(Behaviour="Attack"),
        normal.assign(Behaviour="Normal")
    ], ignore_index=True)

    #Each value is replaced with its logarithm and compressed
    mpsps_scatter["Delay"] = np.log10(
        mpsps_scatter["flow_inter_packet_delay"] + 0.000001
    )

    st.scatter_chart(
        mpsps_scatter,
        x="flow_mean_packet_size",
        y="Delay",
        x_label="Flow Mean Packet Size (Bytes)",
        y_label="Flow Inter-Packet Delay (Seconds)",
        color="Behaviour",
        size=2,
        height=500
    )

    #Flow Mean Packet Size Box Plot

    fig = plt.figure(figsize=(10, 5))
    plt.boxplot([attack2['flow_mean_packet_size'], normal['flow_mean_packet_size']], tick_labels=['Attack', 'Normal'], widths=0.4)
    plt.title('Flow Mean Packet Size Box Plot')
    plt.ylabel('Flow Mean Packet Size (Bytes)')
    plt.grid(axis='y', alpha=0.2)
    st.pyplot(fig)
    #Closes the graph
    plt.close(fig)

    #Correlation Heatmaps

    #Creates a list of features
    correlation_features = [
        'flow_byte_count',
        'flow_packet_count',
        'flow_packet_size_stddev',
        'flow_mean_packet_size',
        'flow_inter_packet_delay',
        'flow_payload_size_per_packet'
    ]

    fig = plt.figure(figsize=(10, 8))
    #Uses Pearson correlation instead of Spearman
    attack_correlation = attack2[correlation_features].corr(method='pearson')
    #Seaborn heatmap with vmin and vmax for the colormap and formatting for the string (rounds up to 2 decimal places)
    sns.heatmap(attack_correlation, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.2f')
    plt.title('Correlation Heatmap: Attack')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
 
    fig = plt.figure(figsize=(10, 8))
    normal_correlation = normal[correlation_features].corr(method='pearson')
    sns.heatmap(normal_correlation, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.2f')
    plt.title('Correlation Heatmap: Normal')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)