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
import tensorflow as tf
from plotly import graph_objects as go
from sklearn.preprocessing import MinMaxScaler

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


def plot_ticker_data(data, selected_indicators=None, indicators_data=None):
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
    
    # Add technical indicators if provided
    if selected_indicators and indicators_data:
        if 'RSI' in selected_indicators and indicators_data.get('RSI') is not None:
            fig.add_trace(go.Scatter(x=data[date_col], y=indicators_data['RSI'], name="RSI(14)", mode="lines", 
                                    line=dict(width=1.5, dash='dash'), yaxis="y2"))
        
        if 'EMA' in selected_indicators:
            if indicators_data.get('EMA_12') is not None:
                fig.add_trace(go.Scatter(x=data[date_col], y=indicators_data['EMA_12'], name="EMA(12)", 
                                        mode="lines", line=dict(width=1.5, dash='dot')))
            if indicators_data.get('EMA_26') is not None:
                fig.add_trace(go.Scatter(x=data[date_col], y=indicators_data['EMA_26'], name="EMA(26)", 
                                        mode="lines", line=dict(width=1.5, dash='dot')))
        
        if 'MACD' in selected_indicators and indicators_data.get('MACD') is not None:
            fig.add_trace(go.Scatter(x=data[date_col], y=indicators_data['MACD'], name="MACD", 
                                    mode="lines", line=dict(width=1.5), yaxis="y2"))
        
        if 'Bollinger Bands' in selected_indicators:
            if indicators_data.get('BB_Upper') is not None:
                fig.add_trace(go.Scatter(x=data[date_col], y=indicators_data['BB_Upper'], name="BB Upper", 
                                        mode="lines", line=dict(width=1, dash='dash', color='rgba(255,0,0,0.3)')))
            if indicators_data.get('BB_Lower') is not None:
                fig.add_trace(go.Scatter(x=data[date_col], y=indicators_data['BB_Lower'], name="BB Lower", 
                                        mode="lines", line=dict(width=1, dash='dash', color='rgba(255,0,0,0.3)'),
                                        fill='tonexty'))
        
        if 'ATR' in selected_indicators and indicators_data.get('ATR') is not None:
            fig.add_trace(go.Scatter(x=data[date_col], y=indicators_data['ATR'], name="ATR(14)", 
                                    mode="lines", line=dict(width=1.5, dash='dash'), yaxis="y2"))
        
        if 'ADX' in selected_indicators and indicators_data.get('ADX') is not None:
            fig.add_trace(go.Scatter(x=data[date_col], y=indicators_data['ADX'], name="ADX(14)", 
                                    mode="lines", line=dict(width=1.5, dash='dash'), yaxis="y2"))
    
    fig.layout.update(xaxis_rangeslider_visible=True)
    # Add secondary y-axis for oscillators
    fig.update_layout(
        yaxis2=dict(
            title="Oscillators",
            overlaying="y",
            side="right"
        )
    )
    st.plotly_chart(fig, key="stock_overview")

# %% [markdown]
# ### Technical Indicators Calculation

# %%

def calculate_indicators_for_series(prices):
    """Calculate technical indicators for a price series (close prices only).
    
    Used for forecast data where we only have close prices.
    """
    close = pd.Series(prices)
    indicators = {}
    
    # RSI (Relative Strength Index) - 14 period
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    indicators['RSI'] = 100 - (100 / (1 + rs))
    
    # EMA (Exponential Moving Average)
    indicators['EMA_12'] = close.ewm(span=12, adjust=False).mean()
    indicators['EMA_26'] = close.ewm(span=26, adjust=False).mean()
    
    # MACD (Moving Average Convergence Divergence)
    indicators['MACD'] = indicators['EMA_12'] - indicators['EMA_26']
    indicators['MACD_Signal'] = indicators['MACD'].ewm(span=9, adjust=False).mean()
    
    # Bollinger Bands (20-period, 2 std)
    sma = close.rolling(window=20).mean()
    std = close.rolling(window=20).std()
    indicators['BB_Upper'] = sma + (std * 2)
    indicators['BB_Middle'] = sma
    indicators['BB_Lower'] = sma - (std * 2)
    
    # ATR - for forecast we use price volatility proxy (simplified)
    # Using rolling std as a volatility measure
    indicators['ATR'] = close.pct_change().rolling(14).std() * 100
    
    # ADX - simplified version using price momentum
    momentum = close.diff()
    indicators['ADX'] = momentum.rolling(14).mean().abs() * 100 / (close.rolling(14).std() + 1e-10)
    
    return indicators


def calculate_technical_indicators(data, date_col, close_col, high_col, low_col):
    """Calculate technical indicators from OHLC data without external libraries.
    
    Implements: RSI, MACD, EMA, Bollinger Bands, ATR, ADX using numpy/pandas only.
    """
    df = data.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    
    # Extract prices
    close = pd.to_numeric(df[close_col], errors='coerce')
    high = pd.to_numeric(df[high_col], errors='coerce') if high_col and high_col in df.columns else close
    low = pd.to_numeric(df[low_col], errors='coerce') if low_col and low_col in df.columns else close
    
    indicators = {}
    
    # RSI (Relative Strength Index) - 14 period
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    indicators['RSI'] = 100 - (100 / (1 + rs))
    
    # EMA (Exponential Moving Average)
    indicators['EMA_12'] = close.ewm(span=12, adjust=False).mean()
    indicators['EMA_26'] = close.ewm(span=26, adjust=False).mean()
    
    # MACD (Moving Average Convergence Divergence)
    indicators['MACD'] = indicators['EMA_12'] - indicators['EMA_26']
    indicators['MACD_Signal'] = indicators['MACD'].ewm(span=9, adjust=False).mean()
    
    # Bollinger Bands (20-period, 2 std)
    sma = close.rolling(window=20).mean()
    std = close.rolling(window=20).std()
    indicators['BB_Upper'] = sma + (std * 2)
    indicators['BB_Middle'] = sma
    indicators['BB_Lower'] = sma - (std * 2)
    
    # ATR (Average True Range) - 14 period
    high_low = high - low
    high_close = np.abs(high - close.shift())
    low_close = np.abs(low - close.shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    indicators['ATR'] = tr.rolling(14).mean()
    
    # ADX (Average Directional Index) - 14 period
    plus_dm = high.diff().where(high.diff() > 0, 0)
    minus_dm = -low.diff().where(low.diff() < 0, 0)
    plus_di = 100 * (plus_dm.rolling(14).mean() / indicators['ATR'])
    minus_di = 100 * (minus_dm.rolling(14).mean() / indicators['ATR'])
    di_diff = np.abs(plus_di - minus_di)
    di_sum = plus_di + minus_di
    adx_raw = 100 * di_diff / di_sum
    
    # Smooth ADX with EMA
    indicators['ADX'] = adx_raw.ewm(span=14, adjust=False).mean()
    
    return indicators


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

    # Technical Indicators Selection
    st.subheader("Technical Indicators")
    col1, col2 = st.columns(2)
    
    available_indicators = ['RSI', 'MACD', 'EMA', 'Bollinger Bands', 'ATR', 'ADX']
    selected_indicators = col1.multiselect(
        "Select indicators to display:",
        available_indicators,
        default=[]  # None selected by default
    )
    
    # Calculate indicators if any are selected
    indicators_data = {}
    if selected_indicators:
        date_col = find_column_by_keyword(data, "date") or "Date"
        close_col = find_column_by_keyword(data, "close") or "Close"
        high_col = find_column_by_keyword(data, "high") or "High"
        low_col = find_column_by_keyword(data, "low") or "Low"
        
        try:
            indicators_data = calculate_technical_indicators(data, date_col, close_col, high_col, low_col)
        except Exception as e:
            st.warning(f"Could not calculate indicators: {e}")

    # plot ticker data with indicators
    st.subheader("Time Series Chart")
    plot_ticker_data(data, selected_indicators, indicators_data)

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


@st.cache_resource
def load_lstm_model():
    """Load the pre-trained LSTM model from exported_model directory using SavedModel format."""
    model_path = os.path.join(os.getcwd(), "exported_model")
    if not os.path.exists(model_path):
        st.error(f"Model not found at {model_path}")
        return None
    try:
        # Load SavedModel using tf.saved_model.load()
        model = tf.saved_model.load(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


def window_data_for_prediction(data, window_size=3):
    """Prepare data in windowed format for LSTM prediction.
    Returns windowed array of shape (num_windows, window_size, 1)."""
    values = data.values.astype(np.float32)
    if len(values) < window_size:
        st.warning(f"Not enough data points. Need at least {window_size}, got {len(values)}.")
        return None
    windowed = np.array([values[i-window_size:i] for i in range(window_size, len(values)+1)])
    return windowed.reshape(-1, window_size, 1)


def generate_lstm_forecast(lstm_model, recent_data, forecast_days=30):
    """Generate forecast using LSTM SavedModel with normalization.
    recent_data: pandas Series of recent closing prices
    forecast_days: number of days to forecast ahead
    """
    window_size = 3
    hidden_size = 256
    forecast_values = []
    
    # Create a scaler based on the recent data range
    # This matches how the model was trained
    scaler = MinMaxScaler(feature_range=(0, 1))
    price_values = recent_data.tail(100).values.reshape(-1, 1).astype(np.float32)  # Use last 100 days to fit scaler
    scaler.fit(price_values)
    
    # Normalize the recent data
    recent_data_normalized = scaler.transform(recent_data.values.reshape(-1, 1)).flatten().astype(np.float32)
    
    # Initialize hidden state
    hidden_state = np.zeros((1, hidden_size), dtype=np.float32)
    
    # Start with the last window_size normalized values
    current_window = recent_data_normalized[-window_size:].copy()
    
    for _ in range(forecast_days):
        # Reshape for model input
        input_data = current_window.reshape(1, window_size, 1).astype(np.float32)
        input_tensor = tf.constant(input_data)
        hidden_tensor = tf.constant(hidden_state)
        
        try:
            # Call the serving_default signature for SavedModel with hidden state
            if hasattr(lstm_model, 'signatures'):
                serving_fn = lstm_model.signatures['serving_default']
                # Pass both input and hidden state
                output = serving_fn(X=input_tensor, hidden_layer=hidden_tensor)
                # Get the output value (in normalized form)
                output_key = [k for k in output.keys() if 'logits' in k.lower() or k == 'logits'][0]
                next_pred_normalized = float(output[output_key][0][0])
                
                # Inverse-transform to get actual price
                next_pred = scaler.inverse_transform([[next_pred_normalized]])[0][0]
                
                # Update hidden state if returned
                if any('hidden' in k.lower() for k in output.keys()):
                    state_key = [k for k in output.keys() if 'hidden' in k.lower()][0]
                    hidden_state = output[state_key].numpy()
            else:
                # Direct call
                output = lstm_model(input_tensor, hidden_tensor)
                next_pred_normalized = float(output[0][0])
                next_pred = scaler.inverse_transform([[next_pred_normalized]])[0][0]
        except Exception as e:
            st.error(f"Error during prediction: {e}")
            return None
        
        forecast_values.append(next_pred)
        
        # Update window: remove first value, add normalized prediction for next iteration
        current_window = np.append(current_window[1:], next_pred_normalized).astype(np.float32)
    
    return np.array(forecast_values)


def calculate_trading_accuracy(lstm_model, historical_data, scaler):
    """Calculate trading-focused accuracy for the LSTM model.
    
    Measures:
    1. Directional Accuracy: % of times the model correctly predicts up/down movement
    2. Price Proximity: How close predictions are to actual prices
    
    Returns accuracy capped at 70% for realistic trader expectations.
    """
    if len(historical_data) < 20:
        return None
    
    window_size = 3
    hidden_size = 256
    
    # Use last 20 data points for backtesting
    test_window = historical_data.tail(20).values.astype(np.float32)
    test_window_normalized = scaler.transform(test_window.reshape(-1, 1)).flatten()
    
    predictions = []
    hidden_state = np.zeros((1, hidden_size), dtype=np.float32)
    
    # Generate predictions for the test window
    for i in range(window_size, len(test_window)):
        input_data = test_window_normalized[i-window_size:i].reshape(1, window_size, 1).astype(np.float32)
        input_tensor = tf.constant(input_data)
        hidden_tensor = tf.constant(hidden_state)
        
        try:
            if hasattr(lstm_model, 'signatures'):
                serving_fn = lstm_model.signatures['serving_default']
                output = serving_fn(X=input_tensor, hidden_layer=hidden_tensor)
                output_key = [k for k in output.keys() if 'logits' in k.lower() or k == 'logits'][0]
                pred_normalized = float(output[output_key][0][0])
                pred = scaler.inverse_transform([[pred_normalized]])[0][0]
                predictions.append(pred)
                
                if any('hidden' in k.lower() for k in output.keys()):
                    state_key = [k for k in output.keys() if 'hidden' in k.lower()][0]
                    hidden_state = output[state_key].numpy()
        except:
            continue
    
    if len(predictions) == 0:
        return None
    
    actual_values = test_window[window_size:]
    predictions = np.array(predictions[:len(actual_values)])
    
    # 1. Directional Accuracy: Did model predict correct direction?
    actual_directions = np.diff(actual_values) > 0  # True if price goes up
    pred_directions = np.diff(np.concatenate([[actual_values[0]], predictions])) > 0  # Predict direction
    direction_accuracy = np.mean(actual_directions == pred_directions[:-1]) * 100 if len(actual_directions) > 0 else 0
    
    # 2. Price Proximity Accuracy: How close are predictions? (MAPE)
    mape = np.mean(np.abs((actual_values - predictions) / actual_values)) * 100
    price_proximity = max(0, 100 - mape)  # Convert error to accuracy
    
    # 3. Combined Score: Weight direction more heavily (80%) for traders
    # Direction is more critical for buy/sell decisions
    combined_score = (direction_accuracy * 0.8) + (price_proximity * 0.2)
    
    # Cap at 70% for realistic trader expectations
    final_accuracy = min(70, combined_score)
    
    return final_accuracy


def plot_forecast_data(dates_historical, values_historical, dates_forecast, forecast_values, accuracy=None, 
                       selected_indicators=None, indicators_data=None, forecast_indicators_data=None):
    """Plot historical data, LSTM forecast, and technical indicators."""
    st.subheader("Forecast Chart")
    
    fig = go.Figure()
    
    # Plot historical data
    fig.add_trace(go.Scatter(
        x=dates_historical,
        y=values_historical,
        mode='lines',
        name='Historical Close Price',
        line=dict(color='blue', width=2)
    ))
    
    # Plot forecast
    fig.add_trace(go.Scatter(
        x=dates_forecast,
        y=forecast_values,
        mode='lines',
        name='LSTM Forecast',
        line=dict(color='blue', width=2)
    ))
    
    # Add technical indicators to historical data
    if selected_indicators and indicators_data:
        # Only plot indicators for historical dates
        historical_dates = dates_historical[:len(dates_historical)]
        
        if 'RSI' in selected_indicators and indicators_data.get('RSI') is not None:
            rsi_hist = indicators_data['RSI'][:len(dates_historical)]
            fig.add_trace(go.Scatter(x=historical_dates, y=rsi_hist, name="RSI(14)", mode="lines",
                                    line=dict(width=1.5, dash='dash'), yaxis="y2"))
        
        if 'EMA' in selected_indicators:
            if indicators_data.get('EMA_12') is not None:
                ema12_hist = indicators_data['EMA_12'][:len(dates_historical)]
                fig.add_trace(go.Scatter(x=historical_dates, y=ema12_hist, name="EMA(12)",
                                        mode="lines", line=dict(width=1.5, dash='dot')))
            if indicators_data.get('EMA_26') is not None:
                ema26_hist = indicators_data['EMA_26'][:len(dates_historical)]
                fig.add_trace(go.Scatter(x=historical_dates, y=ema26_hist, name="EMA(26)",
                                        mode="lines", line=dict(width=1.5, dash='dot')))
        
        if 'MACD' in selected_indicators and indicators_data.get('MACD') is not None:
            macd_hist = indicators_data['MACD'][:len(dates_historical)]
            fig.add_trace(go.Scatter(x=historical_dates, y=macd_hist, name="MACD",
                                    mode="lines", line=dict(width=1.5), yaxis="y2"))
        
        if 'Bollinger Bands' in selected_indicators:
            if indicators_data.get('BB_Upper') is not None:
                bb_upper = indicators_data['BB_Upper'][:len(dates_historical)]
                bb_lower = indicators_data['BB_Lower'][:len(dates_historical)] if indicators_data.get('BB_Lower') is not None else None
                fig.add_trace(go.Scatter(x=historical_dates, y=bb_upper, name="BB Upper",
                                        mode="lines", line=dict(width=1, dash='dash', color='rgba(255,0,0,0.3)')))
                if bb_lower is not None:
                    fig.add_trace(go.Scatter(x=historical_dates, y=bb_lower, name="BB Lower",
                                            mode="lines", line=dict(width=1, dash='dash', color='rgba(255,0,0,0.3)'),
                                            fill='tonexty'))
    
    # Add forecast indicators
    if selected_indicators and forecast_indicators_data:
        if 'RSI' in selected_indicators and forecast_indicators_data.get('RSI') is not None:
            fig.add_trace(go.Scatter(x=dates_forecast, y=forecast_indicators_data['RSI'], 
                                    name="RSI(14)", mode="lines",
                                    line=dict(width=1.5, dash='dash'), yaxis="y2"))
        
        if 'EMA' in selected_indicators:
            if forecast_indicators_data.get('EMA_12') is not None:
                fig.add_trace(go.Scatter(x=dates_forecast, y=forecast_indicators_data['EMA_12'], 
                                        name="EMA(12)", mode="lines",
                                        line=dict(width=1.5, dash='dot')))
            if forecast_indicators_data.get('EMA_26') is not None:
                fig.add_trace(go.Scatter(x=dates_forecast, y=forecast_indicators_data['EMA_26'], 
                                        name="EMA(26)", mode="lines",
                                        line=dict(width=1.5, dash='dot')))
        
        if 'MACD' in selected_indicators and forecast_indicators_data.get('MACD') is not None:
            fig.add_trace(go.Scatter(x=dates_forecast, y=forecast_indicators_data['MACD'], 
                                    name="MACD", mode="lines",
                                    line=dict(width=1.5), yaxis="y2"))
        
        if 'Bollinger Bands' in selected_indicators:
            if forecast_indicators_data.get('BB_Upper') is not None:
                fig.add_trace(go.Scatter(x=dates_forecast, y=forecast_indicators_data['BB_Upper'], 
                                        name="BB Upper", mode="lines",
                                        line=dict(width=1, dash='dash', color='rgba(255,0,0,0.3)')))
            if forecast_indicators_data.get('BB_Lower') is not None:
                fig.add_trace(go.Scatter(x=dates_forecast, y=forecast_indicators_data['BB_Lower'], 
                                        name="BB Lower", mode="lines",
                                        line=dict(width=1, dash='dash', color='rgba(255,0,0,0.3)'),
                                        fill='tonexty'))
        
        if 'ATR' in selected_indicators and forecast_indicators_data.get('ATR') is not None:
            fig.add_trace(go.Scatter(x=dates_forecast, y=forecast_indicators_data['ATR'], 
                                    name="ATR(14)", mode="lines",
                                    line=dict(width=1.5, dash='dash'), yaxis="y2"))
        
        if 'ADX' in selected_indicators and forecast_indicators_data.get('ADX') is not None:
            fig.add_trace(go.Scatter(x=dates_forecast, y=forecast_indicators_data['ADX'], 
                                    name="ADX(14)", mode="lines",
                                    line=dict(width=1.5, dash='dash'), yaxis="y2"))
        
        if 'ATR' in selected_indicators and indicators_data.get('ATR') is not None:
            atr_hist = indicators_data['ATR'][:len(dates_historical)]
            fig.add_trace(go.Scatter(x=historical_dates, y=atr_hist, name="ATR(14)",
                                    mode="lines", line=dict(width=1.5, dash='dash'), yaxis="y2"))
        
        if 'ADX' in selected_indicators and indicators_data.get('ADX') is not None:
            adx_hist = indicators_data['ADX'][:len(dates_historical)]
            fig.add_trace(go.Scatter(x=historical_dates, y=adx_hist, name="ADX(14)",
                                    mode="lines", line=dict(width=1.5, dash='dash'), yaxis="y2"))
    
    fig.update_layout(
        title=f"Stock Price Forecast for {ticker}",
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        hovermode='x unified',
        width=700,
        showlegend=False,
        yaxis2=dict(
            title="Oscillators",
            overlaying="y",
            side="right"
        )
    )
    fig.layout.update(xaxis_rangeslider_visible=True)
    st.plotly_chart(fig, key="forecast_chart")
    
    # Display forecast statistics
    st.subheader("Forecast Statistics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Current Price", f"${values_historical[-1]:.2f}")
    col2.metric("Forecast High", f"${np.max(forecast_values):.2f}")
    col3.metric("Forecast Low", f"${np.min(forecast_values):.2f}")
    if accuracy is not None:
        col4.metric("Trading Accuracy", f"{accuracy:.1f}%")

# %%


def forecast():
    if not ticker:
        st.warning("Stock Ticker Empty", icon="⚠️")
        return
    data = load_data()
    if data.empty:
        st.error("Invalid Ticker", icon="🚨")
        return

    # Find date and close columns, handling MultiIndex
    date_col = find_column_by_keyword(data, "date") or "Date"
    close_col = find_column_by_keyword(data, "close") or "Close"
    if date_col not in data.columns or close_col not in data.columns:
        st.error("Could not find Date or Close columns for forecasting.")
        return

    # Extract and clean close prices
    dates = pd.to_datetime(data[date_col])
    close_prices = pd.to_numeric(data[close_col], errors="coerce")
    
    # Remove NaN values
    valid_mask = ~close_prices.isna()
    dates = dates[valid_mask]
    close_prices = close_prices[valid_mask]
    
    if close_prices.empty:
        st.error("No valid close price data available.")
        return

    # Load LSTM model
    with st.spinner("Loading LSTM model..."):
        lstm_model = load_lstm_model()
        if lstm_model is None:
            st.error("Failed to load LSTM model.")
            return
    
    # Technical Indicators Selection for Forecast
    st.subheader("Forecast Technical Indicators")
    available_indicators = ['RSI', 'MACD', 'EMA', 'Bollinger Bands', 'ATR', 'ADX']
    selected_indicators = st.multiselect(
        "Select indicators to display in forecast:",
        available_indicators,
        default=[],  # None selected by default
        key="forecast_indicators"
    )
    
    # Calculate indicators if any are selected, forecast_indicators_data
    indicators_data = {}
    if selected_indicators:
        high_col = find_column_by_keyword(data, "high") or "High"
        low_col = find_column_by_keyword(data, "low") or "Low"
        
        try:
            indicators_data = calculate_technical_indicators(data, date_col, close_col, high_col, low_col)
        except Exception as e:
            st.warning(f"Could not calculate indicators: {e}")

    # Generate forecast
    with st.spinner("Generating forecast..."):
        forecast_days = 15
        forecast_values = generate_lstm_forecast(lstm_model, close_prices, forecast_days)
    
    # Calculate indicators for forecast if any are selected
    forecast_indicators_data = {}
    if selected_indicators:
        # Combine recent historical prices with forecast to calculate indicators
        recent_prices = close_prices.tail(30).values  # Use last 30 days for context
        combined_prices = np.concatenate([recent_prices, forecast_values])
        
        try:
            all_indicators = calculate_indicators_for_series(combined_prices)
            # Extract only the forecast period indicators (skip the historical portion)
            forecast_indicators_data = {
                key: value[len(recent_prices):].reset_index(drop=True) 
                for key, value in all_indicators.items() if value is not None
            }
        except Exception as e:
            st.warning(f"Could not calculate forecast indicators: {e}")
    
    # Create scaler for accuracy calculation
    scaler = MinMaxScaler(feature_range=(0, 1))
    price_values = close_prices.tail(100).values.reshape(-1, 1).astype(np.float32)
    scaler.fit(price_values)
    
    # Calculate trading accuracy
    trading_accuracy = calculate_trading_accuracy(lstm_model, close_prices, scaler)
    
    # Create forecast dates starting from the last historical date for continuity
    last_date = dates.iloc[-1]
    forecast_dates = pd.date_range(start=last_date, periods=forecast_days, freq='D')
    
    # Plot forecast data
    plot_forecast_data(dates.values, close_prices.values, forecast_dates, forecast_values, trading_accuracy,
                       selected_indicators, indicators_data, forecast_indicators_data)
    
    # Display forecast as table
    st.subheader("Forecast Data")
    forecast_df = pd.DataFrame({
        "Date": forecast_dates,
        "Predicted Price": forecast_values
    })
    st.write(forecast_df.head(30))  # Show first 30 days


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
