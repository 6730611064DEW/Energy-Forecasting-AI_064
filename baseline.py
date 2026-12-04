import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

def regression_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    return {"MAE": float(mae), "MSE": float(mse), "RMSE": rmse}

def baseline_predictions(series, target_indices, lookback=24):
    """Naive: previous hour. Moving Average: mean of previous 24 hours."""
    values = np.asarray(series, dtype=float)
    naive = values[target_indices - 1]
    moving = np.array([
        values[t-lookback:t].mean() for t in target_indices
    ])
    return {"Naive": naive, "Moving Average": moving}

def evaluate_baselines(series, target_indices):
    values = np.asarray(series, dtype=float)
    y_true = values[target_indices]
    preds = baseline_predictions(values, target_indices)
    rows = []
    for name, pred in preds.items():
        rows.append({"Model": name, **regression_metrics(y_true, pred)})
    return pd.DataFrame(rows), preds
