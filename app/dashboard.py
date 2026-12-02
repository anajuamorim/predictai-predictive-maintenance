"""Streamlit dashboard for the PredictAI project."""
from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import load_data
from src.features import TARGET

st.set_page_config(page_title="PredictAI", layout="wide")
st.title("PredictAI | Predictive Maintenance")
st.caption("Exploratory view of AI4I 2020 — synthetic industrial-style data.")
try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load the dataset. Run `python -m src.data` first. Details: {exc}")
    st.stop()

total = len(df)
failures = int(df[TARGET].sum())
rate = failures / total if total else 0
c1, c2, c3 = st.columns(3)
c1.metric("Observations", f"{total:,}")
c2.metric("Recorded failures", f"{failures:,}")
c3.metric("Failure rate", f"{rate:.2%}")

st.subheader("Failure distribution")
counts = df[TARGET].value_counts().sort_index().rename(index={0: "No failure", 1: "Failure"})
st.bar_chart(counts)

numeric = df.select_dtypes(include="number")
if TARGET in numeric.columns:
    st.subheader("Sensor measurements")
    options = [c for c in numeric.columns if c not in [TARGET, "UDI", "TWF", "HDF", "PWF", "OSF", "RNF"]]
    feature = st.selectbox("Choose a sensor variable", options)
    st.line_chart(df[feature].reset_index(drop=True))
    st.subheader("Summary statistics")
    st.dataframe(df[[feature]].describe(), use_container_width=True)

st.info("This dashboard is an educational prototype. The dataset is synthetic and the visual summaries are not operational alerts or maintenance instructions.")
