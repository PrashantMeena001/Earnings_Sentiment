"""
Streamlit dashboard for exploring sentiment vs return relationships.

Author: Prashant

Run with: streamlit run dashboard/app.py
Expects data/processed/sentiment_returns_dataset.csv to already exist
(produced by run_pipeline.py).
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

DATA_PATH = Path(__file__).parent.parent / "data" / "processed" / "sentiment_returns_dataset.csv"

st.set_page_config(page_title="Earnings Call Sentiment vs Returns", layout="wide")
st.title("Earnings Call Sentiment vs Stock Returns")

if not DATA_PATH.exists():
    st.error(
        "No processed dataset found. Run `python run_pipeline.py` first "
        "(after populating data/raw/ via fetch_transcripts.py + fetch_prices.py, "
        "or data/generate_demo_data.py for a synthetic demo)."
    )
    st.stop()

df = pd.read_csv(DATA_PATH)
df["call_date"] = pd.to_datetime(df["call_date"])

companies = sorted(df["company"].unique())
selected_company = st.selectbox("Company", companies)
company_df = df[df["company"] == selected_company].sort_values("call_date")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Sentiment over time")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=company_df["call_date"], y=company_df["prepared_sentiment"],
                              name="Prepared Remarks Sentiment", mode="lines+markers"))
    fig.add_trace(go.Scatter(x=company_df["call_date"], y=company_df["qa_sentiment"],
                              name="Q&A Sentiment", mode="lines+markers"))
    fig.update_layout(yaxis_title="Net Sentiment", xaxis_title="Call Date", height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Sentiment vs t+3 benchmark-adjusted return")
    if "benchmark_adj_return_t3" in df.columns:
        fig2 = px.scatter(
            df, x="prepared_sentiment", y="benchmark_adj_return_t3",
            color="company", trendline="ols",
            labels={"prepared_sentiment": "Prepared Remarks Sentiment",
                    "benchmark_adj_return_t3": "t+3 Benchmark-Adjusted Return"},
        )
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No return data available yet.")

st.subheader("FinBERT vs VADER comparison")
compare_cols = ["quarter", "call_date", "prepared_sentiment", "prepared_sentiment_vader"]
compare_df = company_df[compare_cols].copy()
compare_df["disagree"] = (
    compare_df["prepared_sentiment"].apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
    != compare_df["prepared_sentiment_vader"].apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
)
st.dataframe(
    compare_df.style.apply(
        lambda row: ["background-color: #ffe0e0" if row["disagree"] else "" for _ in row],
        axis=1,
    ),
    use_container_width=True,
)

st.caption(
    "Note: benchmark-adjusted returns and sentiment scores are correlational, not causal — "
    "see README for sample-size and confound caveats."
)
