import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from src.config import MODEL_FILES, SCALER_PATH, LOOKBACK
from src.preprocessing import load_and_clean_data

def forecast_next_hours(model_name="LSTM", horizon=6):
    if model_name not in MODEL_FILES:
        raise ValueError("model_name must be RNN, LSTM, or GRU")
    model_path = MODEL_FILES[model_name]
    if not model_path.exists() or not SCALER_PATH.exists():
        raise FileNotFoundError("Trained models not found. Run python run.py first.")

    df = load_and_clean_data()
    scaler = joblib.load(SCALER_PATH)
    model = tf.keras.models.load_model(model_path)

    history_mw = df["AEP_MW"].to_numpy(dtype=np.float32)
    scaled_history = scaler.transform(history_mw.reshape(-1, 1)).flatten().tolist()
    window = scaled_history[-LOOKBACK:]
    predictions = []

    for _ in range(int(horizon)):
        x = np.asarray(window[-LOOKBACK:], dtype=np.float32).reshape(1, LOOKBACK, 1)
        next_scaled = float(model.predict(x, verbose=0)[0, 0])
        next_mw = float(scaler.inverse_transform([[next_scaled]])[0, 0])
        predictions.append(next_mw)
        window.append(next_scaled)

    last_time = df.index[-1]
    future_times = pd.date_range(
        start=last_time + pd.Timedelta(hours=1),
        periods=int(horizon),
        freq="h"
    )
    return pd.DataFrame({
        "Datetime": future_times,
        "Predicted_MW": predictions
    })
