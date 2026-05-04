from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Multi-Asset AI Trader", layout="wide")
st.title("Multi-Asset AI Trader")

db_path = Path(st.sidebar.text_input("SQLite DB", "data/trader.sqlite3"))

if not db_path.exists():
    st.info("No local database yet. Start the trader in dry-run mode to populate audit data.")
    st.stop()

with sqlite3.connect(db_path) as conn:
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    decisions = (
        pd.read_sql_query("SELECT * FROM decisions ORDER BY id DESC LIMIT 200", conn)
        if "decisions" in tables
        else pd.DataFrame()
    )
    fills = (
        pd.read_sql_query("SELECT * FROM fills ORDER BY id DESC LIMIT 200", conn)
        if "fills" in tables
        else pd.DataFrame()
    )
    snapshots = (
        pd.read_sql_query("SELECT * FROM account_snapshots ORDER BY id DESC LIMIT 50", conn)
        if "account_snapshots" in tables
        else pd.DataFrame()
    )
    allocations = (
        pd.read_sql_query("SELECT * FROM allocation_plans ORDER BY id DESC LIMIT 20", conn)
        if "allocation_plans" in tables
        else pd.DataFrame()
    )
    transfers = (
        pd.read_sql_query("SELECT * FROM transfer_recommendations ORDER BY id DESC LIMIT 50", conn)
        if "transfer_recommendations" in tables
        else pd.DataFrame()
    )

col1, col2, col3 = st.columns(3)
col1.metric("Decisions", len(decisions))
col2.metric("Fills", len(fills))
col3.metric("Latest Broker Snapshot", snapshots["broker"].iloc[0] if len(snapshots) else "N/A")

st.subheader("Account Snapshots")
st.dataframe(snapshots, use_container_width=True)

st.subheader("Allocation Plans")
st.dataframe(allocations, use_container_width=True)

st.subheader("Cash Transfer Recommendations")
st.caption(
    "Recommendations are never executed automatically; approve and perform transfers manually."
)
st.dataframe(transfers, use_container_width=True)

st.subheader("Decision Audit")
st.dataframe(decisions, use_container_width=True)

st.subheader("Fills")
st.dataframe(fills, use_container_width=True)
