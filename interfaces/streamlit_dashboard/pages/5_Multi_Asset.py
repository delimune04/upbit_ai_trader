from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

st.title("Multi-Asset Control")
db_path = Path(st.sidebar.text_input("SQLite DB", "data/trader.sqlite3"))

if not db_path.exists():
    st.info("No multi-asset database yet. Start `python -m core.multi_asset_main`.")
    st.stop()

with sqlite3.connect(db_path) as conn:
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    snapshots = (
        pd.read_sql_query("SELECT * FROM account_snapshots ORDER BY id DESC LIMIT 100", conn)
        if "account_snapshots" in tables
        else pd.DataFrame()
    )
    orders = (
        pd.read_sql_query("SELECT * FROM rebalance_orders ORDER BY id DESC LIMIT 100", conn)
        if "rebalance_orders" in tables
        else pd.DataFrame()
    )
    transfers = (
        pd.read_sql_query("SELECT * FROM transfer_recommendations ORDER BY id DESC LIMIT 100", conn)
        if "transfer_recommendations" in tables
        else pd.DataFrame()
    )

st.subheader("Broker Equity")
if len(snapshots):
    latest = snapshots.sort_values("id").groupby("broker").tail(1)
    chart_df = latest.assign(total_equity_krw=latest["total_equity_krw"].astype(float))
    st.bar_chart(chart_df, x="broker", y="total_equity_krw")
st.dataframe(snapshots, use_container_width=True)

st.subheader("Latest Rebalance Orders")
st.dataframe(orders, use_container_width=True)

st.subheader("Manual Cash Transfer Queue")
if len(transfers):
    selected_id = st.selectbox("Recommendation ID", transfers["id"].tolist())
    col1, col2 = st.columns(2)
    if col1.button("Mark Approved"):
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE transfer_recommendations SET status = 'APPROVED' WHERE id = ?",
                (int(selected_id),),
            )
        st.rerun()
    if col2.button("Mark Rejected"):
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE transfer_recommendations SET status = 'REJECTED' WHERE id = ?",
                (int(selected_id),),
            )
        st.rerun()
st.dataframe(transfers, use_container_width=True)

st.subheader("Payload Inspector")
if len(orders):
    raw = orders["payload_json"].iloc[0]
    st.json(json.loads(raw))
