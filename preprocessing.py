import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from src.config import DATA_PATH, LOOKBACK, TRAIN_RATIO, VAL_RATIO

def load_and_clean_data(path=DATA_PATH):
    """Load CSV, parse timestamps, sort chronologically and handle invalid values."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Put AEP_hourly.csv in the data folder or run download_data.py."
        )

    df = pd.read_csv(path)
    required = {"Datetime", "AEP_MW"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")

    df = df[["Datetime", "AEP_MW"]].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    df["AEP_MW"] = pd.to_numeric(df["AEP_MW"], errors="coerce")
    df = df.dropna(subset=["Datetime"])
    df = df.sort_values("Datetime")
    df = df.drop_duplicates(subset=["Datetime"], keep="last")
    df = df.set_index("Datetime")

    # Convert invalid/missing readings to missing, then interpolate by time.
    df["AEP_MW"] = df["AEP_MW"].replace([np.inf, -np.inf], np.nan)
    df["AEP_MW"] = df["AEP_MW"].interpolate(method="time").ffill().bfill()
    df = df.dropna()
    if len(df) <= LOOKBACK + 20:
        raise ValueError("Not enough rows to create 24-hour sequences.")
    return df

def chronological_split(values):
    """Return boundaries for chronological train/validation/test partitions."""
    n = len(values)
    train_end = int(n * TRAIN_RATIO)
    val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
    return train_end, val_end

def make_sequences(values_scaled, target_start, target_end, lookback=LOOKBACK):
    """
    Each target at index t uses values [t-lookback, ..., t-1].
    target_start/target_end refer to target indices, end-exclusive.
    Prior observations may be used as context for validation/test, as they
    would be available in real forecasting; no future values enter the input.
    """
    X, y, target_indices = [], [], []
    start = max(target_start, lookback)
    for t in range(start, target_end):
        X.append(values_scaled[t-lookback:t])
        y.append(values_scaled[t])
        target_indices.append(t)
    X = np.asarray(X, dtype=np.float32).reshape(-1, lookback, 1)
    y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
    return X, y, np.asarray(target_indices, dtype=int)
