from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Upbit AI Trader", layout="wide")
st.title("Upbit AI Trader")

db_path = Path(st.sidebar.text_input("SQLite DB", "data/trader.sqlite3"))

if not db_path.exists():
    st.info("No local database yet. Start the trader in dry-run mode to populate audit data.")
    st.stop()

with sqlite3.connect(db_path) as conn:
    decisions = pd.read_sql_query("SELECT * FROM decisions ORDER BY id DESC LIMIT 200", conn)
    fills = pd.read_sql_query("SELECT * FROM fills ORDER BY id DESC LIMIT 200", conn)

col1, col2, col3 = st.columns(3)
col1.metric("Decisions", len(decisions))
col2.metric("Fills", len(fills))
col3.metric("Latest Action", decisions["action"].iloc[0] if len(decisions) else "N/A")

st.subheader("Decision Audit")
st.dataframe(decisions, use_container_width=True)

st.subheader("Fills")
st.dataframe(fills, use_container_width=True)
