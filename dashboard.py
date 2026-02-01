# %% [markdown]
# ### Imports

# %%
from alpha_vantage.fundamentaldata import FundamentalData
import os
import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
from dotenv import load_dotenv
from stocknews import StockNews
from datetime import date, datetime, timedelta
from prophet import Prophet
from prophet.plot import plot_plotly
from plotly import graph_objects as go

# %%
load_dotenv()

# %% [markdown]
# ### Set-Up

# %%
st.title("Market Dashboard")
ticker = st.text_input("Enter Stock Ticker")
n_years = st.slider("Data Range (years):", 1, 10)
today_date = date.today().strftime("%Y-%m-%d")
start_date = datetime.now() - timedelta(days=n_years * 365)

# %% [markdown]
# ### Load Ticker Data

# %%


def load_data():
    with st.spinner("Loading data..."):
        data = yf.download(ticker, start_date, today_date)
        data.reset_index(inplace=True)
    return data


def find_adj_close_column(df):
    cols = list(df.columns)
    # create normalized names for robust matching (keep original object for selection)
    normalized = []
    for col in cols:
        if isinstance(col, tuple):
            name = " ".join([str(c) for c in col]).strip()
        else:
            name = str(col)
        normalized.append((col, name.lower()))

    # look for obvious patterns: contains both 'adj' and 'close'
    for col, name in normalized:
        if "adj" in name and "close" in name:
            return col

    # look for exact phrases
    phrases = ["adj close", "adjusted close", "adjclose", "adj_close"]
    for col, name in normalized:
        for p in phrases:
            if p in name:
                return col

    # fall back to any column containing 'close' (prefer non-volume)
    for col, name in normalized:
        if "close" in name and "volume" not in name:
            return col

    return None


def find_column_by_keyword(df, keyword, exclude_kw=None):
    """Return the first column (possibly a tuple) whose name contains keyword.
    exclude_kw: optional string to avoid columns (e.g., 'volume')."""
    cols = list(df.columns)
    normalized = []
    for col in cols:
        if isinstance(col, tuple):
            name = " ".join([str(c) for c in col]).strip()
        else:
            name = str(col)
        normalized.append((col, name.lower()))

    for col, name in normalized:
        if keyword in name and (exclude_kw is None or exclude_kw not in name):
            return col
    return None

# %% [markdown]
# ### Stock Overview

# %%


def plot_ticker_data(data):
    # ensure dates are datetimes and data is sorted
    data = data.copy()
    date_col = find_column_by_keyword(data, "date") or "Date"
    data[date_col] = pd.to_datetime(data[date_col])
    data.sort_values(date_col, inplace=True)

    # find price columns (handles MultiIndex)
    open_col = find_column_by_keyword(data, "open") or "Open"
    close_col = find_column_by_keyword(data, "close") or "Close"
    adj_col = find_adj_close_column(data)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data[date_col], y=data[open_col], name="Stock Open", mode="lines", line={"width": 1.5}))
    fig.add_trace(go.Scatter(x=data[date_col], y=data[close_col], name="Stock Close", mode="lines", line={"width": 1.5}))
    if adj_col is not None:
        fig.add_trace(go.Scatter(x=data[date_col], y=data[adj_col], name="Adj. Close", mode="lines", line={"width": 2}))
    else:
        st.warning("Adjusted Close column not found; using Close-only plot.")
    fig.layout.update(xaxis_rangeslider_visible=True)
    st.plotly_chart(fig)

# %%


def get_metrics(data_copy):
    annual_return = data_copy["% Change"].mean()*252*100  # 252 is trading days
    st_dev = np.std(data_copy["% Change"])*np.sqrt(252)
    st.metric(label="Annual Return",
              value=f"{round(annual_return, 4)}%")
    st.metric(label="Standard Deviation",
              value=f"{round(st_dev, 4)}%")
    st.metric(label="Risk Adjusted Return",
              value=f"{round(annual_return/(st_dev*100), 4)}%")

# %%


def current():
    if not ticker:
        st.warning("Stock Ticker Empty", icon="⚠️")
        return
    data = load_data()
    if data.empty:
        st.error("Invalid Ticker", icon="🚨")
        return

    # plot ticker data
    st.subheader("Time Series Chart")
    plot_ticker_data(data)

    # plot stock data
    st.subheader("Stock Analysis")
    data_copy = data.copy()
    # find a numeric price column for returns
    base_col = find_adj_close_column(data_copy) or find_column_by_keyword(data_copy, "close") or "Close"
    if isinstance(base_col, tuple) and base_col not in data_copy.columns:
        base_col = base_col
    if base_col not in data_copy.columns:
        st.error("Could not find a Close or Adjusted Close column to compute % Change.")
        return

    data_copy["% Change"] = data_copy[base_col].astype(float) / data_copy[base_col].shift(1).astype(float) - 1
    data_copy.dropna(inplace=True)
    st.write(data_copy)

    st.divider()
    get_metrics(data_copy)


# %% [markdown]
# ### Stock Data Information

# %%

@st.cache_resource
def get_balance_sheet(_fd):
    try:
        balance_sheet = _fd.get_balance_sheet_annual(ticker)[0]
    except Exception as e:
        st.warning(f"Balance sheet unavailable: {e}")
        return None
    if balance_sheet is None or getattr(balance_sheet, "empty", False):
        st.warning("Balance sheet data not available.")
        return None
    bs = balance_sheet.T[2:]
    bs.columns = list(balance_sheet.T.iloc[0])
    return bs

# %%


@st.cache_resource
def get_income_statement(_fd):
    try:
        income_statement = _fd.get_income_statement_annual(ticker)[0]
    except Exception as e:
        st.warning(f"Income statement unavailable: {e}")
        return None
    if income_statement is None or getattr(income_statement, "empty", False):
        st.warning("Income statement data not available.")
        return None
    ics = income_statement.T[2:]
    return ics

# %%


@st.cache_data
def get_cashflow_statement(_fd):
    # Cash flow statement removed (AlphaVantage rate limits / premium endpoint)
    return None


# %%


def fundamental():
    if not ticker:
        st.warning("Stock Ticker Empty", icon="⚠️")
        return

    # load api
    # try multiple env var names then prompt the user (secure input)
    key = os.getenv("ALPHAVANTAGE_KEY") or os.getenv("ALPHAVANTAGE_API_KEY")
    if not key:
        key = st.text_input("AlphaVantage API key (optional)", type="password")
    if not key:
        st.error("AlphaVantage API key not provided. Set env var ALPHAVANTAGE_API_KEY or enter it here.", icon="🚨")
        return

    fd = FundamentalData(key, output_format="pandas")
    if not fd:
        st.error("API Limit Exceeded or invalid API key", icon="🚨")
        return

    # accounting data (skip sections that fail due to rate limits)
    st.subheader("Balance Sheet")
    with st.spinner("Loading data..."):
        bs = get_balance_sheet(fd)
        if bs is None:
            st.info("Balance sheet unavailable (API key missing/limit).")
        else:
            st.write(bs)

    st.subheader("Income Statement")
    with st.spinner("Loading data..."):
        ics = get_income_statement(fd)
        if ics is None:
            st.info("Income statement unavailable (API key missing/limit).")
        else:
            st.write(ics)

    # Cash flow statement removed per user request.

# %% [markdown]
# ### Stock Forecast Information

# %% [markdown]
# #### Training Model

# %%


def train_model(model, df_train):
    model.fit(df_train)
    future = model.make_future_dataframe(periods=n_years*365)
    forecast = model.predict(future)
    return forecast

# %%


def plot_forecast_data(model, data):
    st.subheader("Forecast Chart")
    fig1 = plot_plotly(model, data)
    fig1.layout.update(width=700, xaxis_rangeslider_visible=True)
    st.plotly_chart(fig1)

    st.subheader("Forecast Components")
    fig2 = model.plot_components(data)
    st.write(fig2)

# %%


def forecast():
    if not ticker:
        st.warning("Stock Ticker Empty", icon="⚠️")
        return
    data = load_data()
    if data.empty:
        st.error("Invalid Ticker", icon="🚨")
        return

    # build training frame, handling MultiIndex columns
    date_col = find_column_by_keyword(data, "date") or "Date"
    close_col = find_column_by_keyword(data, "close") or "Close"
    if date_col not in data.columns or close_col not in data.columns:
        st.error("Could not find Date or Close columns for forecasting.")
        return

    # build df_train explicitly to avoid MultiIndex rename issues
    ds_series = pd.to_datetime(data[date_col])
    y_series = pd.to_numeric(data[close_col], errors="coerce")
    df_train = pd.DataFrame({"ds": ds_series, "y": y_series})
    df_train.dropna(inplace=True)
    if df_train.empty:
        st.error("Training data for Prophet is empty after coercion.")
        return
    model = Prophet()

    with st.spinner("Loading data..."):
        forecast_data = train_model(model, df_train)

    # plot forecast data and display analysis
    plot_forecast_data(model, forecast_data)
    st.subheader("Forecast Analysis")
    st.write(forecast_data)


# %% [markdown]
# ### Stock News

# %%
def news():
    if not ticker:
        st.warning("Stock Ticker Empty", icon="⚠️")
        return

    st.header(f"{ticker} News")
    with st.spinner("Loading data..."):
        sn = StockNews(ticker, save_news=False)
        df_news = sn.read_rss()

    for i in range(10):
        st.divider()
        st.subheader(f"**{df_news['title'][i]}**")
        st.markdown(f"_**Published:**_ {df_news['published'][i]}")
        st.markdown(f"_{df_news['summary'][i]}_")
        ttl_sentiment = df_news["sentiment_title"][i]
        body_sentiment = df_news["sentiment_summary"][i]
        st.markdown(
            f"_**Sentiment:**_ :green[title={ttl_sentiment}, body={body_sentiment}]")

# %% [markdown]
# ### Show Stock Tabs


# %%
tab1, tab2, tab3, tab4 = st.tabs(
    ["Stock Overview", "Stock Forecast", "Accounting Data", "Market News"])
with tab1:
    current()
with tab2:
    forecast()
with tab3:
    fundamental()
with tab4:
    news()
