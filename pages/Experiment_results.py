"""Streamlit page: results of the linear regression vs local LLM + RAG comparison.

Reads the CSV files written by experiment_llm.py and, optionally, the
regression predictions from the ML side. Streamlit lists every file in the
pages/ folder in the sidebar automatically.

Optional regression file: data/regression_predictions.csv with an id column
(T1..T8) and a prediction column. Its path can be set in config.py as
REGRESSION_PREDICTIONS_CSV.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

import config

RAG_CSV = Path(config.EXPERIMENT_OUTPUT)
NORAG_CSV = Path(config.EXPERIMENT_OUTPUT.replace(".csv", "_norag.csv"))
REG_CSV = Path(getattr(config, "REGRESSION_PREDICTIONS_CSV", "data/regression_predictions.csv"))

st.set_page_config(page_title="Experiment results", page_icon="📊")
st.title("📊 Linear regression vs local LLM + RAG")
st.caption(
    f"Task: predict {config.TARGET} from {', '.join(config.FEATURES)}. "
    "The LLM saw only the inputs of each test car. The true values are used only to score it."
)

if not RAG_CSV.exists():
    st.info("No results yet. Run `python experiment_llm.py --build`, then `python experiment_llm.py`.")
    st.stop()

rag_results = pd.read_csv(RAG_CSV)
table = rag_results[["test_id", "inputs", "actual"]].copy()
error_columns = []

# Regression (optional, from the ML side)
if REG_CSV.exists():
    reg = pd.read_csv(REG_CSV)
    id_col = next((c for c in ("id", "test_id") if c in reg.columns), reg.columns[0])
    pred_col = next((c for c in reg.columns if c != id_col and "pred" in c.lower()), reg.columns[1])
    table["Regression"] = table["test_id"].map(reg.set_index(id_col)[pred_col])
    table["Regression error"] = (table["Regression"] - table["actual"]).abs()
    error_columns.append("Regression error")
else:
    st.info(f"Regression predictions not found. Add `{REG_CSV.as_posix()}` (columns: id, prediction) to show them here.")

# LLM + RAG
table["LLM + RAG"] = rag_results["llm_prediction"]
table["LLM + RAG error"] = rag_results["abs_error"]
error_columns.append("LLM + RAG error")

# LLM without RAG (baseline)
if NORAG_CSV.exists():
    norag = pd.read_csv(NORAG_CSV).set_index("test_id")
    table["LLM no RAG"] = table["test_id"].map(norag["llm_prediction"])
    table["LLM no RAG error"] = table["test_id"].map(norag["abs_error"])
    error_columns.append("LLM no RAG error")

# Summary: mean absolute error per approach
st.subheader("Mean absolute error (lower is better)")
metric_cols = st.columns(len(error_columns))
for col, name in zip(metric_cols, error_columns):
    col.metric(name.replace(" error", ""), f"{table[name].mean():.3f}", help=f"Average over {table[name].notna().sum()} test cars")

st.subheader("Predictions per test car")
st.dataframe(table, hide_index=True)

st.subheader("Absolute error per car")
st.bar_chart(table.set_index("test_id")[error_columns])

# What the LLM was shown
if "retrieved" in rag_results.columns:
    st.subheader("What the LLM saw: retrieved training rows")
    for _, row in rag_results.iterrows():
        with st.expander(f"{row['test_id']}: {row['inputs']}"):
            for line in json.loads(row["retrieved"]):
                st.write("- " + line)

st.caption(f"n = {len(table)} test cars: a small sample, so these numbers illustrate the difference rather than prove it.")
