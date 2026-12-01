from src.forecast import make_demo_series, compare_forecasts

def test_series_and_forecast_shapes():
    s = make_demo_series(60)
    actual, forecasts = compare_forecasts(s, test_periods=12)
    assert len(actual) == 12
    assert set(forecasts) == {"seasonal_naive", "sarimax"}
    assert all(len(x) == 12 for x in forecasts.values())
