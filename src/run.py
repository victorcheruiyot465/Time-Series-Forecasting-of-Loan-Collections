import os, json
from pathlib import Path
import matplotlib.pyplot as plt
from .forecast import load_series, compare_forecasts, evaluate

def main():
    Path("artifacts").mkdir(exist_ok=True)
    series = load_series(os.getenv("COLLECTIONS_CSV"))
    actual, forecasts = compare_forecasts(series)
    metrics = {name: evaluate(actual, pred) for name, pred in forecasts.items()}
    Path("artifacts/forecast_metrics.json").write_text(json.dumps(metrics, indent=2))
    out = actual.rename("actual").to_frame()
    for name, pred in forecasts.items():
        out[name] = pred
    out.to_csv("artifacts/forecast_comparison.csv")
    ax = series.plot(label="history", figsize=(10,5))
    actual.plot(ax=ax, label="holdout actual", linewidth=2)
    for name, pred in forecasts.items():
        pred.plot(ax=ax, label=name)
    ax.set_title("Monthly loan collections — forecast holdout")
    ax.set_ylabel("Collections")
    ax.legend()
    plt.tight_layout()
    plt.savefig("artifacts/forecast.png", dpi=150)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
