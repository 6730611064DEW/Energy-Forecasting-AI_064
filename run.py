import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "AEP_hourly.csv"
MODEL_FILES = [
    ROOT / "models" / "rnn_model.keras",
    ROOT / "models" / "lstm_model.keras",
    ROOT / "models" / "gru_model.keras",
]
SCALER_FILE = ROOT / "models" / "scaler.pkl"

def run_command(command):
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)

def main():
    print("=" * 58)
    print(" ENERGY CONSUMPTION FORECASTING - PROJECT 2")
    print("=" * 58)

    if not DATA_FILE.exists():
        print("Dataset not found. Downloading AEP_hourly.csv ...")
        run_command([sys.executable, str(ROOT / "download_data.py")])

    needs_training = (
        not SCALER_FILE.exists()
        or any(not path.exists() for path in MODEL_FILES)
    )
    if needs_training:
        print("\nTraining Baseline, RNN, LSTM and GRU models ...")
        run_command([sys.executable, "-m", "src.train"])
    else:
        print("\nTrained models found. Skipping training.")

    print("\nLaunching Simple Dashboard ...")
    run_command([
        sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py")
    ])

if __name__ == "__main__":
    main()
