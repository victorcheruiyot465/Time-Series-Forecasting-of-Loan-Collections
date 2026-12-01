import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

def make_demo_series(periods=72, seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=periods, freq="MS")
    t = np.arange(periods)
    values = 100000 + 900*t + 14000*np.sin(2*np.pi*t/12) + rng.normal(0, 6500, periods)
    return pd.Series(values, index=idx, name="collections")

def load_series(path=None):
    if path:
        df = pd.read_csv(path, parse_dates=["month"])
        if not {"month", "collections"}.issubset(df.columns):
            raise ValueError("CSV must contain month and collections columns")
        s = df.set_index("month")["collections"].sort_index().asfreq("MS")
        return s.astype(float).interpolate()
    return make_demo_series()

def evaluate(y_true, y_pred):
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred)))}

def compare_forecasts(series, test_periods=12):
    train, test = series.iloc[:-test_periods], series.iloc[-test_periods:]
    seasonal = pd.Series([train.iloc[-12 + i] for i in range(test_periods)],
                         index=test.index)
    model = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12),
                    enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit(disp=False)
    sarimax = fitted.get_forecast(steps=test_periods).predicted_mean
    return test, {"seasonal_naive": seasonal, "sarimax": sarimax}
