import streamlit as st
import pandas as pd
from pathlib import Path

#Title
st.title("SHAP Analysis")
st.header("Attack2")

#Configuration

st.set_page_config(page_title="Home Network Intrusion Dashboard", layout="wide")
col1, col2 = st.columns(2)

#Shows images of the SHAP Analysis from Google Colab with accompanying captions
with col1:
    st.image("data/shap_bar.png")
    st.caption("A bar graph for the features and what features were the most important to the Random Forest model's predictions")
    st.image("data/shap_beeswarm.png")
    st.caption("A visualization of the density and distribution of the samples by each feature, and how important these features were to the model's predictions")

with col2:
    st.image("data/shap_summary.png")
    st.caption("Multi-Class Classification: A visualization how important each feature was to each class")
    st.image("data/shap_summary2.png")
    st.caption("Binary Classification: A visualization how important each feature was to each class")