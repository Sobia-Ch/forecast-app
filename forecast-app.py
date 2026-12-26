import warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Sales Forecast", layout="wide")
st.title("Sales Forecasting")
st.caption("Upload sales, and get a forecast. Forecasts are estimates, not guarantees.")

LAGS = [1, 2, 3, 12]


# ---------- 1. Load file ----------
def load_file(uploaded):
    if uploaded.name.lower().endswith(".csv"):
        return pd.read_csv(uploaded)
    return pd.read_excel(uploaded)


# ---------- 2. Clean data ----------
def clean_data(df, date_col, value_col):
    report = []
    data = df[[date_col, value_col]].copy()
    data.columns = ["date", "sales"]
    before = len(data)

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["sales"] = pd.to_numeric(data["sales"], errors="coerce")

    bad_dates = int(data["date"].isna().sum())
    if bad_dates:
        report.append(f"Removed {bad_dates} rows with an unreadable date.")
    data = data.dropna(subset=["date"])

    dups = int(data.duplicated(subset=["date"]).sum())
    if dups:
        report.append(f"Combined {dups} rows that shared the same date (sales added together).")
    data = data.groupby("date", as_index=False)["sales"].sum(min_count=1)

    data = data.set_index("date").resample("MS").sum(min_count=1)

    missing = int(data["sales"].isna().sum())
    if missing:
        report.append(f"Filled {missing} missing months by drawing a line between neighbours.")
        data["sales"] = data["sales"].interpolate(limit_direction="both")

    report.append(f"Rows read: {before}. Months used: {len(data)}.")
    return data, report


# ---------- 3. Helpers ----------
def future_index(series, horizon):
    return pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")


# ---------- 4. Models ----------
def model_simple(series, horizon):
    value = series.tail(3).mean()
    return pd.Series([value] * horizon, index=future_index(series, horizon))


def model_seasonal(series, horizon):
    idx = future_index(series, horizon)
    if len(series) < 24:
        return model_simple(series, horizon)
    growth = series.tail(12).sum() / series.iloc[-24:-12].sum()
    values = []
    history = list(series.values)
    for _ in range(horizon):
        base = history[-12]
        pred = base * growth
        history.append(pred)
        values.append(pred)
    return pd.Series(values, index=idx)


def model_holt(series, horizon):
    idx = future_index(series, horizon)
    if len(series) < 24:
        return model_simple(series, horizon)
    fit = ExponentialSmoothing(series.values, trend="add", seasonal="add", seasonal_periods=12).fit()
    return pd.Series(fit.forecast(horizon), index=idx)


def lag_row(history, month, t):
    row = [t, month]
    for lag in LAGS:
        row.append(history[-lag] if len(history) >= lag else history[0])
    return row


def model_boosting(series, horizon):
    idx = future_index(series, horizon)
    values = list(series.values)
    months = series.index.month.values

    rows, targets = [], []
    start = max(LAGS) if len(series) > max(LAGS) + 6 else 3
    for i in range(start, len(series)):
        history = values[:i]
        rows.append(lag_row(history, months[i], i))
        targets.append(values[i])

    model = GradientBoostingRegressor(random_state=0)
    model.fit(np.array(rows), np.array(targets))

    history = list(values)
    preds = []
    for step in range(horizon):
        row = lag_row(history, idx[step].month, len(series) + step)
        pred = float(model.predict(np.array([row]))[0])
        history.append(pred)
        preds.append(pred)
    return pd.Series(preds, index=idx)


MODELS = {
    "Simple average": model_simple,
    "Seasonal repeat": model_seasonal,
    "Gradient Boosting (with past sales)": model_boosting,
    "Holt-Winters": model_holt,
}


# ---------- 5. Error check ----------
def error_of(model_fn, series, test_months):
    train = series.iloc[:-test_months]
    test = series.iloc[-test_months:]
    pred = model_fn(train, test_months)
    pred.index = test.index
    mae = float(np.mean(np.abs(test.values - pred.values)))
    nonzero = test.values != 0
    if nonzero.any():
        mape = float(np.mean(np.abs((test.values[nonzero] - pred.values[nonzero]) / test.values[nonzero])) * 100)
    else:
        mape = float("nan")
    return mae, mape


# ---------- Page ----------
uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

if uploaded is None:
    st.info("Upload a file with one date column and one sales column to begin.")
    st.stop()

try:
    raw = load_file(uploaded)
except Exception as e:
    st.error(f"Could not read the file: {e}")
    st.stop()

st.subheader("Your file")
st.dataframe(raw.head(10), use_container_width=True)

cols = list(raw.columns)
c1, c2 = st.columns(2)
date_col = c1.selectbox("Which column is the date?", cols, index=0)
value_col = c2.selectbox("Which column is the sales amount?", cols, index=min(1, len(cols) - 1))

c3, c4 = st.columns(2)
horizon = c3.slider("Months to forecast", 3, 12, 6)
choice = c4.selectbox("Model", ["Pick the best one automatically"] + list(MODELS.keys()))

data, report = clean_data(raw, date_col, value_col)

with st.expander("Data cleaning report", expanded=True):
    for line in report:
        st.write("- " + line)

if len(data) < 12:
    st.warning("Fewer than 12 months of data. The forecast will be weak. More history gives better results.")
if len(data) < 6:
    st.error("Not enough data. Please upload at least 6 months.")
    st.stop()

series = data["sales"]

# ---------- Compare models ----------
test_months = max(3, min(6, len(series) // 4))
can_test = len(series) - test_months >= 6

scores = []
if can_test:
    for name, fn in MODELS.items():
        try:
            mae, mape = error_of(fn, series, test_months)
            scores.append({"Model": name, "MAE": round(mae, 1), "MAPE %": round(mape, 1)})
        except Exception:
            pass

if scores:
    scores_df = pd.DataFrame(scores).sort_values("MAE").reset_index(drop=True)
else:
    scores_df = None

if choice == "Pick the best one automatically":
    if scores_df is not None:
        used = scores_df.iloc[0]["Model"]
    else:
        used = "Simple average"
else:
    used = choice

st.success(f"Model used: {used}")
forecast = MODELS[used](series, horizon)

# ---------- Chart ----------
st.subheader("Chart")
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(series.index, series.values, label="Past sales")
ax.plot(forecast.index, forecast.values, linestyle="--", marker="o", label="Forecast")
ax.set_xlabel("Month")
ax.set_ylabel("Sales")
ax.legend()
ax.grid(alpha=0.3)
st.pyplot(fig)

# ---------- Table and download ----------
st.subheader("Forecast table")
out = pd.DataFrame({"Month": forecast.index.strftime("%Y-%m"), "Forecast sales": forecast.values.round(2)})
st.dataframe(out, use_container_width=True)
st.download_button("Download forecast as CSV", out.to_csv(index=False).encode("utf-8"), "forecast.csv", "text/csv")

# ---------- Error report ----------
st.subheader("How wrong might the forecast be?")
if scores_df is not None:
    st.write(f"We hid the last {test_months} months, predicted them with each model, and compared.")
    st.dataframe(scores_df, use_container_width=True)
    row = scores_df[scores_df["Model"] == used]
    if not row.empty:
        c5, c6 = st.columns(2)
        c5.metric("Average error (MAE)", f"{row.iloc[0]['MAE']:,.0f}")
        c6.metric("Average error in percent (MAPE)", f"{row.iloc[0]['MAPE %']:.1f}%")
    st.caption("Lower is better. This is a rough guide, not a promise.")
else:
    st.write("Not enough history to measure the error.")