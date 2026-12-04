from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "AEP_hourly.csv"
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

LOOKBACK = 24          # use the previous 24 hourly observations
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
EPOCHS = 5              # increase to 10-20 for further experiments
BATCH_SIZE = 256
RANDOM_SEED = 42

MODEL_FILES = {
    "RNN": MODEL_DIR / "rnn_model.keras",
    "LSTM": MODEL_DIR / "lstm_model.keras",
    "GRU": MODEL_DIR / "gru_model.keras",
}
SCALER_PATH = MODEL_DIR / "scaler.pkl"
