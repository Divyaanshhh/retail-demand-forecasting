"""DemandLens - retail demand forecasting dashboard.

    streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
for p in (str(APP_DIR), str(APP_DIR.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

st.set_page_config(page_title="DemandLens · Retail demand forecasting", page_icon="📦", layout="wide",
                   initial_sidebar_state="expanded")

import theme as T  # noqa: E402
from data_access import artifacts_ready, load  # noqa: E402
from views import explorer, inventory, model_lab, overview, scenario  # noqa: E402

T.inject_css()

PAGES = {
    "Command center": overview,
    "Product explorer": explorer,
    "Scenario lab": scenario,
    "Inventory planner": inventory,
    "Model lab": model_lab,
}

if not artifacts_ready():
    st.title("DemandLens")
    st.error("No trained artifacts found. Run the pipeline once, then reload this page:")
    st.code("python -m src.train", language="bash")
    st.stop()

b = load()

with st.sidebar:
    st.markdown("<div class='brand'>Demand<b>Lens</b></div>"
                "<div class='tag'>28-day retail demand forecasting for 3,200 products</div>", unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed", key="nav")
    s = b.summary
    st.markdown(
        f"<div class='stamp'><b>Forecast window</b><br>{b.fdates[0]:%d %b} – {b.fdates[-1]:%d %b %Y}<br><br>"
        f"<b>Model</b><br>LightGBM · {s['rounds']} trees · {s['folds']}-fold backtest<br><br>"
        f"<b>Data</b><br>Synthetic · {s['history_days']} days of history</div>", unsafe_allow_html=True)

PAGES[page].render(b)
