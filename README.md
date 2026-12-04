# Energy Consumption Forecasting Using LSTM

Sequential Learning project developed with Python, TensorFlow/Keras and Streamlit.

## Dataset
- File: `data/AEP_hourly.csv`
- Columns: `Datetime`, `AEP_MW`
- Hourly electricity demand data.
- The supplied project archive includes the CSV file provided for this project.
- If the CSV is missing, `python download_data.py` downloads a public GitHub mirror:
  https://github.com/robikscube/hourly-energy-consumption

## Requirements
Recommended environment: Windows 10/11, 64-bit Python 3.11.

Open this folder in VS Code, then select the `.venv` Python interpreter.

PowerShell commands (run in the project root):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt and run:
```cmd
.venv\\Scripts\\activate.bat
```

## Train and launch
Run only this command:

```powershell
python run.py
```

`run.py` checks the dataset, trains models if model files are missing, then launches the Streamlit dashboard.

## Run individual steps
```powershell
python download_data.py
python -m src.train
python -m src.evaluate
python -m streamlit run app.py
```

## Experimental design
- Forecast target: AEP_MW at the next hour.
- Lookback: previous 24 hours.
- Chronological split: 70% training, 15% validation, 15% test.
- MinMaxScaler is fitted only on training observations.
- Baseline: Naive (previous hour) and 24-hour Moving Average.
- Deep Learning: SimpleRNN, LSTM, GRU.
- Metrics: MAE, MSE, RMSE.
- Neural model predictions are recursively fed back for multi-hour forecasts in the app.

## Output files
- `models/rnn_model.keras`, `models/lstm_model.keras`, `models/gru_model.keras`
- `models/scaler.pkl`
- `results/evaluation.csv`
- `results/predictions.csv`
- `results/training_history.json`
- `results/training_history.png`

## Notes
- First training can take several minutes depending on CPU/GPU.
- Actual evaluation scores are generated on your computer and must be reported as measured; do not invent scores.
- The application is a learning demonstration, not a grid-control system.
