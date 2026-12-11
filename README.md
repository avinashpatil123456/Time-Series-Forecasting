# 📈 Time Series Explorer

An interactive Streamlit app for analysing and forecasting financial time series.

## Features
- Live data from Yahoo Finance, or upload your own CSV/Excel file
- Decomposition: trend, seasonality, cyclicity and noise
- Forecasting: ARIMA, SARIMA, LSTM and Facebook Prophet
- Show all graphs at once, or select only the ones you want
- Interactive Plotly charts with adjustable model parameters

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Sample data
Use `sample_finance_data.csv` to test the app (date column: `Date`, value column: `Close`).

## Tech stack
Python, Streamlit, Statsmodels, TensorFlow/Keras, Prophet, Plotly, yfinance