# Time Series Forecasting of Loan Collections

A monthly collections forecasting example using Python, Statsmodels and Matplotlib.

## Workflow
- Creates a synthetic monthly collections series with trend, annual seasonality and noise.
- Splits the series chronologically into training and holdout periods.
- Fits an additive seasonal-naive benchmark and a Statsmodels SARIMAX model.
- Compares forecasts with MAE and RMSE and plots actual versus predicted collections.

## Run
```bash
pip install -r requirements.txt
python -m src.run
pytest -q
```
To use real data, create `data/monthly_collections.csv` with columns `month` (date-like) and `collections` (numeric), then set `COLLECTIONS_CSV=data/monthly_collections.csv`.

## Cautions
The included series is synthetic and results are illustrative, not actual collection performance. Collections can be affected by policy changes, holidays, write-offs, portfolio growth, seasonality and operational interventions. Backtest against multiple forecast origins and compare with simple benchmarks before operational use.


## Interactive dashboard

Start the local dashboard with `streamlit run app.py` after installing `requirements.txt`. The dashboard uses the existing project workflow and clearly labels sample data and model limitations.
