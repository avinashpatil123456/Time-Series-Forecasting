"""
Time Series Forecasting – ARIMA, SARIMA, LSTM, Prophet
Run with:  streamlit run app.py
"""
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Time Series Forecasting", page_icon="📈", layout="wide")

MODELS = ["ARIMA", "SARIMA", "LSTM", "Prophet"]
MODEL_INFO = {
    "ARIMA": "Non-seasonal ARIMA(p,d,q) forecast with 95% confidence band.",
    "SARIMA": "Seasonal ARIMA(p,d,q)(P,D,Q,s) forecast with 95% confidence band.",
    "LSTM": "Recurrent neural network trained on sliding windows; forecasts recursively.",
    "Prophet": "Facebook/Meta Prophet: trend + seasonalities + uncertainty interval.",
}
DEFAULT_SEASON = {"D": 7, "B": 5, "W": 52, "ME": 12, "MS": 12, "QE": 4, "h": 24, "H": 24}


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner="Fetching live data from Yahoo Finance…")
def load_live(ticker: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise ValueError("No data returned. Check the ticker / period / interval combination.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    first = df.columns[0]
    df[first] = pd.to_datetime(df[first]).dt.tz_localize(None)
    return df


@st.cache_data(show_spinner=False)
def make_sample(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    t = np.arange(n)
    close = (100 + 0.08 * t + 8 * np.sin(2 * np.pi * t / 252) + 1.5 * np.sin(2 * np.pi * t / 5)
             + 12 * np.sin(2 * np.pi * t / 600 + 1) + rng.normal(0, 2.5, n))
    open_ = close + rng.normal(0, 1, n)
    high = np.maximum(open_, close) + rng.uniform(0, 2, n)
    low = np.minimum(open_, close) - rng.uniform(0, 2, n)
    vol = rng.integers(8e5, 3e6, n)
    return pd.DataFrame({"Date": dates, "Open": open_.round(2), "High": high.round(2),
                         "Low": low.round(2), "Close": close.round(2), "Volume": vol})


def read_upload(file) -> pd.DataFrame:
    if file.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    return pd.read_csv(file)


def prepare_series(df, date_col, value_col, freq_choice, fill):
    d = df[[date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna().sort_values(date_col)
    d = d.groupby(date_col, as_index=True)[value_col].mean()
    if len(d) < 30:
        raise ValueError("Need at least 30 valid observations.")

    if freq_choice == "Auto":
        freq = pd.infer_freq(d.index)
        if freq is None:
            delta = d.index.to_series().diff().median()
            if delta >= pd.Timedelta(days=1):
                freq = "D" if (d.index.dayofweek >= 5).any() else "B"
            else:
                freq = pd.tseries.frequencies.to_offset(delta).freqstr
    else:
        freq = freq_choice

    s = d.resample(freq).last()
    if fill:
        s = s.ffill()
    s = s.dropna().asfreq(freq)
    if fill:
        s = s.ffill()
    s.name = value_col
    return s, freq


def season_default(freq: str) -> int:
    base = freq.lstrip("0123456789")
    return DEFAULT_SEASON.get(base, DEFAULT_SEASON.get(base.split("-")[0], 7))


# ----------------------------------------------------------------------------
# Models (cached)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Fitting ARIMA…")
def run_arima(s: pd.Series, order: tuple, h: int):
    from statsmodels.tsa.arima.model import ARIMA

    res = ARIMA(s, order=order).fit()
    fc = res.get_forecast(h)
    ci = fc.conf_int()
    return pd.DataFrame({"yhat": fc.predicted_mean, "lower": ci.iloc[:, 0], "upper": ci.iloc[:, 1]}), res.aic


@st.cache_data(show_spinner="Fitting SARIMA (can take a little while)…")
def run_sarima(s: pd.Series, order: tuple, sorder: tuple, h: int):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    res = SARIMAX(s, order=order, seasonal_order=sorder,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    fc = res.get_forecast(h)
    ci = fc.conf_int()
    return pd.DataFrame({"yhat": fc.predicted_mean, "lower": ci.iloc[:, 0], "upper": ci.iloc[:, 1]}), res.aic


@st.cache_data(show_spinner="Training LSTM…")
def run_lstm(s: pd.Series, lookback: int, epochs: int, units: int, h: int):
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(42)
    vals = s.values.astype("float32").reshape(-1, 1)
    mn, mx = float(vals.min()), float(vals.max())
    sc = (vals - mn) / (mx - mn + 1e-9)

    X = np.stack([sc[i - lookback:i] for i in range(lookback, len(sc))])
    y = sc[lookback:]
    model = keras.Sequential([keras.layers.Input((lookback, 1)), keras.layers.LSTM(units),
                              keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0, shuffle=False)

    fitted = model.predict(X, verbose=0).ravel() * (mx - mn) + mn
    fitted = pd.Series(fitted, index=s.index[lookback:], name="LSTM fitted")

    window = sc[-lookback:].reshape(1, lookback, 1).copy()
    preds = []
    for _ in range(h):
        p = float(model.predict(window, verbose=0)[0, 0])
        preds.append(p)
        window = np.concatenate([window[:, 1:, :], [[[p]]]], axis=1)
    idx = pd.date_range(s.index[-1], periods=h + 1, freq=s.index.freq)[1:]
    fc = pd.Series(np.array(preds) * (mx - mn) + mn, index=idx, name="LSTM forecast")
    return fitted, fc


@st.cache_data(show_spinner="Fitting Prophet…")
def run_prophet(s: pd.Series, h: int, freq: str, yearly: bool, weekly: bool, daily: bool):
    from prophet import Prophet

    df = pd.DataFrame({"ds": s.index, "y": s.values})
    m = Prophet(yearly_seasonality=yearly, weekly_seasonality=weekly, daily_seasonality=daily)
    m.fit(df)
    future = m.make_future_dataframe(periods=h, freq=freq)
    fc = m.predict(future)
    return fc[["ds", "yhat", "yhat_lower", "yhat_upper", "trend"]]


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def new_fig(title: str, height: int = 400) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      hovermode="x unified", legend=dict(orientation="h", y=-0.15),
                      template="plotly_white")
    return fig


def line(fig, x, y, name, color=None, width=1.5, dash=None):
    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines",
                             line=dict(color=color, width=width, dash=dash)))


def band(fig, x, lo, hi, name="95% interval"):
    fig.add_trace(go.Scatter(x=list(x) + list(x)[::-1], y=list(hi) + list(lo)[::-1],
                             fill="toself", fillcolor="rgba(255,99,71,0.18)", line=dict(width=0),
                             name=name, hoverinfo="skip"))


def fig_raw(s):
    fig = new_fig(f"Raw series – {s.name}", 340)
    line(fig, s.index, s.values, s.name, "#1f77b4")
    return fig


def fig_forecast(s, fc, title, hist_n):
    fig = new_fig(title)
    hist = s.tail(hist_n)
    line(fig, hist.index, hist.values, "History", "#1f77b4")
    band(fig, fc.index, fc["lower"], fc["upper"])
    line(fig, fc.index, fc["yhat"], "Forecast", "#d62728", 2.5, "dash")
    return fig


def fig_lstm(s, fitted, fc, hist_n):
    fig = new_fig("LSTM – fit and forecast")
    hist = s.tail(hist_n)
    line(fig, hist.index, hist.values, "History", "#1f77b4")
    f = fitted.tail(hist_n)
    line(fig, f.index, f.values, "In-sample fit", "#2ca02c", 1.2, "dot")
    line(fig, fc.index, fc.values, "Forecast", "#d62728", 2.5, "dash")
    return fig


def fig_prophet(s, fc, h, hist_n):
    fig = new_fig("Prophet – fit and forecast")
    hist = s.tail(hist_n)
    line(fig, hist.index, hist.values, "History", "#1f77b4")
    f = fc.tail(hist_n + h)
    band(fig, f["ds"], f["yhat_lower"], f["yhat_upper"])
    line(fig, f["ds"], f["yhat"], "Prophet yhat", "#d62728", 2.2)
    line(fig, f["ds"], f["trend"], "Prophet trend", "#ff7f0e", 1.5, "dot")
    return fig


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
st.title("📈 Time Series Forecasting")
st.caption("ARIMA, SARIMA, LSTM and Prophet on live or uploaded finance data.")

with st.sidebar:
    st.header("1 · Data")
    source = st.radio("Source", ["Live market (Yahoo Finance)", "Upload CSV / Excel", "Built-in sample"])

    raw = None
    try:
        if source.startswith("Live"):
            ticker = st.text_input("Ticker", "AAPL",
                                   help="e.g. AAPL, MSFT, TSLA, ^NSEI, RELIANCE.NS, BTC-USD, EURUSD=X").strip()
            c1, c2 = st.columns(2)
            period = c1.selectbox("Period", ["1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "max"], index=4)
            interval = c2.selectbox("Interval", ["1d", "1wk", "1mo", "1h", "30m", "15m"], index=0)
            if st.button("🔄 Refresh live data", use_container_width=True):
                load_live.clear()
            raw = load_live(ticker, period, interval)
        elif source.startswith("Upload"):
            up = st.file_uploader("Upload file", type=["csv", "xlsx", "xls"])
            if up is not None:
                raw = read_upload(up)
            else:
                st.info("Upload a file, or switch to 'Built-in sample'.")
        else:
            raw = make_sample()
            st.download_button("⬇️ Download sample CSV", raw.to_csv(index=False).encode(),
                               "sample_finance_data.csv", "text/csv", use_container_width=True)
    except Exception as e:
        st.error(f"Could not load data: {e}")

    if raw is None:
        st.stop()

    cols = list(raw.columns)
    guess_date = next((c for c in cols if "date" in str(c).lower() or "time" in str(c).lower()), cols[0])
    date_col = st.selectbox("Date column", cols, index=cols.index(guess_date))
    num_cols = [c for c in cols if c != date_col and pd.api.types.is_numeric_dtype(raw[c])]
    if not num_cols:
        st.error("No numeric columns found.")
        st.stop()
    value_col = st.selectbox("Value column", num_cols,
                             index=num_cols.index("Close") if "Close" in num_cols else 0)

    c1, c2 = st.columns(2)
    freq_choice = c1.selectbox("Frequency", ["Auto", "D", "B", "W", "ME", "QE", "h"])
    fill = c2.checkbox("Fill gaps", True, help="Forward-fill missing periods (e.g. holidays)")
    last_n = st.number_input("Use last N observations (0 = all)", 0, 100000, 0, step=50)

    st.header("2 · Models")
    show_all = st.checkbox("✅ Show ALL models", value=False)
    selected = st.multiselect("Or pick individual models", MODELS, default=["ARIMA"], disabled=show_all)
    models = MODELS if show_all else selected
    layout = st.radio("Layout", ["Stacked", "Two columns", "Tabs"], horizontal=True)
    show_raw = st.checkbox("Show raw series on top", True)

    st.header("3 · Parameters")
    try:
        series, freq = prepare_series(raw, date_col, value_col, freq_choice, fill)
        if last_n:
            series = series.tail(int(last_n)).asfreq(freq)
    except Exception as e:
        st.error(f"Data preparation failed: {e}")
        st.stop()

    horizon = st.slider("Forecast horizon (steps)", 5, 365, 30)

    if "ARIMA" in models:
        with st.expander("ARIMA (p,d,q)"):
            a1, a2, a3 = st.columns(3)
            ar = (a1.number_input("p", 0, 10, 1, key="ap"), a2.number_input("d", 0, 3, 1, key="ad"),
                  a3.number_input("q", 0, 10, 1, key="aq"))
    else:
        ar = (1, 1, 1)

    if "SARIMA" in models:
        with st.expander("SARIMA (p,d,q)(P,D,Q,s)"):
            s1, s2, s3 = st.columns(3)
            so = (s1.number_input("p", 0, 5, 1, key="sp"), s2.number_input("d", 0, 2, 1, key="sd"),
                  s3.number_input("q", 0, 5, 1, key="sq"))
            s4, s5, s6 = st.columns(3)
            sP = s4.number_input("P", 0, 3, 1, key="sP")
            sD = s5.number_input("D", 0, 2, 0, key="sD")
            sQ = s6.number_input("Q", 0, 3, 1, key="sQ")
            season_s = st.number_input("Seasonal period (s)", 2, 400, season_default(freq),
                                       help="5 for business-daily, 7 for daily, 12 for monthly. "
                                            "Large values (e.g. 252) are very slow.")
            sso = (sP, sD, sQ, int(season_s))
    else:
        so, sso = (1, 1, 1), (1, 0, 1, season_default(freq))

    if "LSTM" in models:
        with st.expander("LSTM"):
            lookback = st.slider("Look-back window", 5, 120, 30)
            epochs = st.slider("Epochs", 5, 100, 20)
            units = st.slider("LSTM units", 8, 128, 32, step=8)
    else:
        lookback, epochs, units = 30, 20, 32

    if "Prophet" in models:
        with st.expander("Prophet"):
            p_year = st.checkbox("Yearly seasonality", True)
            p_week = st.checkbox("Weekly seasonality", True)
            p_day = st.checkbox("Daily seasonality", False)
    else:
        p_year, p_week, p_day = True, True, False

# ----------------------------------------------------------------------------
# Main area
# ----------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
chg = (series.iloc[-1] / series.iloc[0] - 1) * 100
m1.metric(f"Latest {value_col}", f"{series.iloc[-1]:,.2f}", f"{series.iloc[-1] - series.iloc[-2]:+.2f}")
m2.metric("Observations", f"{len(series):,}")
m3.metric("Total change", f"{chg:+.1f}%")
m4.metric("Range", f"{series.index[0]:%Y-%m-%d} → {series.index[-1]:%Y-%m-%d}")

with st.expander("Preview data"):
    st.dataframe(raw.tail(50), use_container_width=True)

if show_raw:
    st.plotly_chart(fig_raw(series), use_container_width=True)

if not models:
    st.info("👈 Select at least one model in the sidebar (or tick **Show ALL models**).")
    st.stop()

hist_n = max(5 * horizon, 150)
results = {}  # name -> (figure, note)


def safe(name, fn):
    try:
        results[name] = fn()
    except ImportError as e:
        results[name] = (None, f"Missing package for {name}: `{e.name}`. Install it with pip (see requirements.txt).")
    except Exception as e:
        results[name] = (None, f"{name} failed: {e}")


if "ARIMA" in models:
    def _arima():
        o = tuple(int(x) for x in ar)
        fc, aic = run_arima(series, o, horizon)
        return fig_forecast(series, fc, f"ARIMA{o} forecast", hist_n), f"AIC = {aic:,.1f}"
    safe("ARIMA", _arima)

if "SARIMA" in models:
    def _sarima():
        o, so_ = tuple(int(x) for x in so), tuple(int(x) for x in sso)
        fc, aic = run_sarima(series, o, so_, horizon)
        return fig_forecast(series, fc, f"SARIMA{o}x{so_} forecast", hist_n), f"AIC = {aic:,.1f}"
    safe("SARIMA", _sarima)

if "LSTM" in models:
    def _lstm():
        fitted, fc = run_lstm(series, int(lookback), int(epochs), int(units), horizon)
        rmse = float(np.sqrt(np.mean((series.loc[fitted.index] - fitted) ** 2)))
        return fig_lstm(series, fitted, fc, hist_n), f"In-sample RMSE = {rmse:,.3f}"
    safe("LSTM", _lstm)

if "Prophet" in models:
    def _prophet():
        fc = run_prophet(series, horizon, freq, p_year, p_week, p_day)
        return fig_prophet(series, fc, horizon, hist_n), None
    safe("Prophet", _prophet)


def render(name):
    fig, note = results[name]
    st.subheader(name)
    st.caption(MODEL_INFO[name])
    if fig is None:
        st.error(note)
        return
    st.plotly_chart(fig, use_container_width=True, key=f"chart_{name}")
    if note:
        st.caption(note)


ordered = [m for m in MODELS if m in models]
if layout == "Tabs":
    for tab, name in zip(st.tabs(ordered), ordered):
        with tab:
            render(name)
elif layout == "Two columns":
    for i in range(0, len(ordered), 2):
        for col, name in zip(st.columns(2), ordered[i:i + 2]):
            with col:
                render(name)
else:
    for name in ordered:
        render(name)
        st.divider()