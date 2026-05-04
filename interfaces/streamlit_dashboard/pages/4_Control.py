from __future__ import annotations

import streamlit as st

st.title("Control")
st.warning("Use Telegram or Redis control bus for live pause/resume and panic sell.")
st.info(
    "Cross-venue cash movement is approval-only. The system can recommend transfers, "
    "but it does not initiate bank/securities/exchange transfers automatically."
)
