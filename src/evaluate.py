from pathlib import Path
import pandas as pd
from src.config import RESULTS_DIR

def main():
    metrics_path = RESULTS_DIR / "evaluation.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("No evaluation.csv. Run: python -m src.train")
    df = pd.read_csv(metrics_path).sort_values("RMSE")
    print("\nModel evaluation (lower is better):")
    print(df.to_string(index=False))
    print("\nBest model by RMSE:", df.iloc[0]["Model"])

if __name__ == "__main__":
    main()
