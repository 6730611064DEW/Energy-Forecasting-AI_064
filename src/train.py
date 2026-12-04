import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt

from src.config import (
    DATA_PATH, MODEL_DIR, RESULTS_DIR, MODEL_FILES, SCALER_PATH,
    LOOKBACK, EPOCHS, BATCH_SIZE, RANDOM_SEED
)
from src.preprocessing import load_and_clean_data, chronological_split, make_sequences
from src.baseline import evaluate_baselines, regression_metrics

def set_seeds():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    tf.random.set_seed(RANDOM_SEED)

def build_model(kind):
    inputs = tf.keras.Input(shape=(LOOKBACK, 1))
    if kind == "RNN":
        x = tf.keras.layers.SimpleRNN(32)(inputs)
    elif kind == "LSTM":
        x = tf.keras.layers.LSTM(32)(inputs)
    elif kind == "GRU":
        x = tf.keras.layers.GRU(32)(inputs)
    else:
        raise ValueError(f"Unknown model: {kind}")

    x = tf.keras.layers.Dense(16, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1)(x)
    model = tf.keras.Model(inputs, outputs, name=f"{kind}_Forecaster")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"]
    )
    return model

def main():
    set_seeds()
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_and_clean_data(DATA_PATH)
    values = df["AEP_MW"].to_numpy(dtype=np.float32).reshape(-1, 1)
    train_end, val_end = chronological_split(values)

    # Fit scaler on training observations only to prevent data leakage.
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    scaler.fit(values[:train_end])
    scaled = scaler.transform(values).astype(np.float32)
    joblib.dump(scaler, SCALER_PATH)

    X_train, y_train, _ = make_sequences(scaled, LOOKBACK, train_end)
    X_val, y_val, _ = make_sequences(scaled, train_end, val_end)
    X_test, y_test, test_idx = make_sequences(scaled, val_end, len(values))

    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise RuntimeError("A data split produced no sequences. Check dataset size.")

    print(f"Rows: {len(df):,} | Train targets: {len(X_train):,} | "
          f"Validation targets: {len(X_val):,} | Test targets: {len(X_test):,}")
    print(f"Lookback: {LOOKBACK} hours | Forecast horizon: 1 hour")

    # Baselines on the exact same test timestamps as the neural models.
    baseline_df, baseline_preds = evaluate_baselines(
        values.flatten(), test_idx, 
    )
    y_test_mw = values[test_idx].flatten()

    all_metrics = baseline_df.to_dict("records")
    prediction_df = pd.DataFrame({
        "Datetime": df.index[test_idx],
        "Actual_MW": y_test_mw,
        "Naive": baseline_preds["Naive"],
        "Moving_Average": baseline_preds["Moving Average"],
    })

    history_summary = {}
    for kind in ["RNN", "LSTM", "GRU"]:
        print(f"\nTraining {kind} ...")
        model = build_model(kind)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=2, restore_best_weights=True
            )
        ]
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            shuffle=False,
            callbacks=callbacks,
            verbose=1
        )
        model.save(MODEL_FILES[kind])

        pred_scaled = model.predict(X_test, verbose=0)
        pred_mw = scaler.inverse_transform(pred_scaled).flatten()
        metrics = regression_metrics(y_test_mw, pred_mw)
        all_metrics.append({"Model": kind, **metrics})
        prediction_df[kind] = pred_mw
        history_summary[kind] = {
            "loss": [float(x) for x in history.history["loss"]],
            "val_loss": [float(x) for x in history.history["val_loss"]],
            "mae": [float(x) for x in history.history["mae"]],
            "val_mae": [float(x) for x in history.history["val_mae"]],
        }
        print(f"{kind} test metrics: {metrics}")

    metrics_df = pd.DataFrame(all_metrics).sort_values("RMSE")
    metrics_df.to_csv(RESULTS_DIR / "evaluation.csv", index=False)
    prediction_df.to_csv(RESULTS_DIR / "predictions.csv", index=False)
    with open(RESULTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history_summary, f, indent=2)

    # Training curve figure.
    fig, ax = plt.subplots(figsize=(9, 5))
    for kind, hist in history_summary.items():
        ax.plot(hist["loss"], label=f"{kind} train")
        ax.plot(hist["val_loss"], linestyle="--", label=f"{kind} validation")
    ax.set_title("Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_history.png", dpi=150)
    plt.close(fig)

    print("\n=== FINAL TEST COMPARISON ===")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved models to: {MODEL_DIR}")
    print(f"Saved results to: {RESULTS_DIR}")

if __name__ == "__main__":
    main()
