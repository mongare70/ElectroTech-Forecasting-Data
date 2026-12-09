import streamlit as st
import requests
import pandas as pd
from datetime import date
import plotly.express as px
import os
from dotenv import load_dotenv


load_dotenv()
API_URL = os.getenv("API_URL")

if not API_URL:
    raise ValueError("API_URL environment variable is not set")


# ---------------------------------------------------------------------------
# Feature configuration — must match `exog_features` printed during training.
#   Weekly:    Price, Category_* shares, Season_* shares, Price_lag1w, Price_lag4w
#   Monthly:   Price, Category_* shares, Season_* shares, Price_lag1m, Price_lag3m
#   Quarterly: Price, Category_* shares,                  Price_lag1q
# Category/Season were one-hot encoded with drop_first=True, so the first level
# alphabetically (Accessories / Fall) has no column and is the baseline.
# Sales_Volume lags are NOT model inputs (they leaked the target).
# ---------------------------------------------------------------------------
CATEGORIES = ["Accessories", "Laptop", "Smartphone", "Tablet"]
SEASONS = ["Fall", "Spring", "Summer", "Winter"]
DROPPED_CATEGORY = "Accessories"
DROPPED_SEASON = "Fall"

FREQ_CONFIG = {
    "W": {
        "label": "weeks",
        "pandas_freq": "W",
        "use_season": True,
        "price_lags": [(1, "Price_lag1w", "Price 1 week ago"),
                       (4, "Price_lag4w", "Price 4 weeks ago")],
    },
    "M": {
        "label": "months",
        "pandas_freq": "ME",
        "use_season": True,
        "price_lags": [(1, "Price_lag1m", "Price 1 month ago"),
                       (3, "Price_lag3m", "Price 3 months ago")],
    },
    "Q": {
        "label": "quarters",
        "pandas_freq": "QE",
        "use_season": False,  # quarterly model has no Season features
        "price_lags": [(1, "Price_lag1q", "Price 1 quarter ago")],
    },
}


st.set_page_config(
    page_title="ElectroTech Forecast",
    page_icon="💻",
    layout="wide"
)

st.markdown(
    """
    <style>
        .main { padding-top: 1rem; }
        .stButton > button {
            width: 100%;
            border-radius: 8px;
            height: 3rem;
            font-size: 1.1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

## Sidebar
st.sidebar.title("⚙ Settings")

steps = st.sidebar.slider("Forecast horizon (periods)", 1, 30, 7)
start_date = st.sidebar.date_input("Forecast start date", value=date.today())

st.sidebar.markdown("---")
st.sidebar.caption("ElectroTech Analytics © 2025")

st.title("💻 ElectroTech Sales Volume Forecast")
st.markdown(
    "Forecast total sales volume from pricing, product mix and seasonality."
)

# Tabs
tab_weekly, tab_monthly, tab_quarterly = st.tabs(
    ["📅 Weekly Forecast", "📅 Monthly Forecast", "📆 Quarterly Forecast"]
)


# Shared payload builder
def build_payload(freq_key, inputs):
    cfg = FREQ_CONFIG[freq_key]
    features = {"Price": inputs["price_current"]}

    # Price lags for this frequency
    for _, name, _ in cfg["price_lags"]:
        features[name] = inputs["price_lags"][name]

    # Category mix as shares (0–1), matching the weekly/monthly/quarterly mean of dummies
    total = sum(inputs["category_mix"].values()) or 1
    for cat in CATEGORIES:
        if cat != DROPPED_CATEGORY:
            features[f"Category_{cat}"] = inputs["category_mix"][cat] / total

    # Season (weekly and monthly models only)
    if cfg["use_season"]:
        for s in SEASONS:
            if s != DROPPED_SEASON:
                features[f"Season_{s}"] = 1 if inputs["season"] == s else 0

    return {
        "steps": int(steps),
        "date": start_date.isoformat(),
        "lag": freq_key,
        "features": features,
    }


def forecast_form(form_key, freq_key):
    cfg = FREQ_CONFIG[freq_key]
    inputs = {}

    # Product mix — the model forecasts TOTAL sales, so it takes the share of each category
    st.markdown("### 🧩 Product Mix (% of sales records)")
    cols = st.columns(len(CATEGORIES))
    inputs["category_mix"] = {}
    for col, cat in zip(cols, CATEGORIES):
        with col:
            inputs["category_mix"][cat] = st.number_input(
                cat, 0.0, 100.0, value=25.0, step=1.0, key=f"{form_key}_mix_{cat}"
            )

    if cfg["use_season"]:
        inputs["season"] = st.selectbox("Season", SEASONS, key=f"{form_key}_season")

    st.markdown("### 🏷️ Average Price")
    price_cols = st.columns(len(cfg["price_lags"]) + 1)
    with price_cols[0]:
        inputs["price_current"] = st.number_input(
            "Price (current period)", 0.0, value=227.0, step=1.0, key=f"{form_key}_price_curr"
        )
    inputs["price_lags"] = {}
    for col, (_, name, label) in zip(price_cols[1:], cfg["price_lags"]):
        with col:
            inputs["price_lags"][name] = st.number_input(
                label, 0.0, value=227.0, step=1.0, key=f"{form_key}_{name}"
            )

    return inputs


# Weekly
with tab_weekly:
    with st.form("weekly_form"):
        st.markdown("### 📅 Weekly Forecast")
        data_w = forecast_form("weekly", "W")
        submitted_weekly = st.form_submit_button("🚀 Run Weekly Forecast")

# Weekly
with tab_weekly:
    with st.form("weekly_form"):
        st.markdown("### 📅 Weekly Forecast")
        data_w = forecast_form("weekly")
        submitted_weekly = st.form_submit_button("🚀 Run Weekly Forecast")

# Monthly
with tab_monthly:
    with st.form("monthly_form"):
        st.markdown("### 📅 Monthly Forecast")
        data_m = forecast_form("monthly", "M")
        submitted_monthly = st.form_submit_button("🚀 Run Monthly Forecast")

# Quarterly
with tab_quarterly:
    with st.form("quarterly_form"):
        st.markdown("### 📆 Quarterly Forecast")
        data_q = forecast_form("quarterly", "Q")
        submitted_quarterly = st.form_submit_button("🚀 Run Quarterly Forecast")

# Submission handler
if submitted_weekly or submitted_monthly or submitted_quarterly:

    if submitted_weekly:
        freq_key, inputs = "W", data_w
    elif submitted_monthly:
        freq_key, inputs = "M", data_m
    else:
        freq_key, inputs = "Q", data_q

    payload = build_payload(freq_key, inputs)
    pandas_freq = FREQ_CONFIG[freq_key]["pandas_freq"]

    with st.spinner("Generating forecast…"):
        try:
            response = requests.post(f"{API_URL}predict", json=payload, timeout=60)

            if response.status_code != 200:
                st.error(f"Error {response.status_code}: {response.text}")
            else:
                result = response.json()
                preds = result.get("predictions", [])

                if not preds:
                    st.warning("No forecast returned.")
                else:
                    dates = pd.date_range(start=start_date, periods=len(preds), freq=pandas_freq)
                    df = pd.DataFrame({"Date": dates, "Sales Volume Forecast": preds})

                    fig = px.line(
                        df,
                        x="Date",
                        y="Sales Volume Forecast",
                        markers=True,
                        title=f"Sales Volume Forecast (next {len(preds)} {FREQ_CONFIG[freq_key]['label']})"
                    )

                    st.plotly_chart(fig, use_container_width=True)
                    st.dataframe(df, use_container_width=True)

                    if result.get("missing_features"):
                        st.warning(
                            f"{len(result['missing_features'])} features were auto-filled with 0 — "
                            f"check the app matches the trained model: {result['missing_features']}"
                        )

        except Exception as e:
            st.error(f"Failed to connect to API: {str(e)}")