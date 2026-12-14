"""Predict rainfall with the trained model.

Examples
--------
Single day from the command line:
    python src/predict.py --pressure 1012 --dewpoint 22 --humidity 90 --cloud 88 \
        --sunshine 0.5 --winddirection 60 --windspeed 20

Many days from a CSV file (must contain the feature columns):
    python src/predict.py --csv data/rainfall.csv --out predictions.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "rainfall_model.joblib"


def load_model(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise SystemExit(
            f"Model not found at {path}. Run notebooks/rainfall_prediction.ipynb first to train it."
        )
    return joblib.load(path)


def predict(df: pd.DataFrame, saved: dict, threshold: float = 0.5) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip()
    missing = [c for c in saved["features"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Input is missing required columns: {missing}")
    proba = saved["pipeline"].predict_proba(df[saved["features"]])[:, 1]
    df["rain_probability"] = proba.round(3)
    df["prediction"] = ["Rain" if p >= threshold else "No rain" for p in proba]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether it will rain.")
    parser.add_argument("--csv", type=Path, help="CSV file with one row per day")
    parser.add_argument("--out", type=Path, help="Where to save predictions (CSV mode)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability cut-off for 'Rain'")
    for name in ["pressure", "dewpoint", "humidity", "cloud", "sunshine", "winddirection", "windspeed"]:
        parser.add_argument(f"--{name}", type=float)
    args = parser.parse_args()

    saved = load_model()

    if args.csv:
        result = predict(pd.read_csv(args.csv), saved, args.threshold)
        if args.out:
            result.to_csv(args.out, index=False)
            print(f"Saved {len(result)} predictions to {args.out}")
        else:
            print(result[saved["features"] + ["rain_probability", "prediction"]].to_string(index=False))
        return

    values = {f: getattr(args, f) for f in saved["features"]}
    missing = [f for f, v in values.items() if v is None]
    if missing:
        parser.error(f"Provide --csv, or all of these values: {', '.join('--' + m for m in missing)}")
    result = predict(pd.DataFrame([values]), saved, args.threshold).iloc[0]
    print(f"Rain probability: {result['rain_probability']:.1%}  ->  {result['prediction']}")


if __name__ == "__main__":
    main()
