"""
predict.py - Production-Ready City Prediction (Inference Script)
Usage:
  python predict.py                          # runs built-in example
  python predict.py --input input.json       # predict from JSON file
  python predict.py --interactive            # interactive CLI mode
"""

import os
import sys
import json
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MODEL_DIR    = "model/"
MODEL_PATH   = os.path.join(MODEL_DIR, "city_model.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
META_PATH    = os.path.join(MODEL_DIR, "model_meta.pkl")

TOP_K = 3  # Return top-K city predictions

# ─────────────────────────────────────────────
# LOAD ARTIFACTS
# ─────────────────────────────────────────────
def load_artifacts(model_path=MODEL_PATH, encoder_path=ENCODER_PATH, meta_path=META_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at '{model_path}'.\n"
            "Run train.py first:  python train.py --data your_data.csv --output model/"
        )

    pipeline = joblib.load(model_path)
    le       = joblib.load(encoder_path)
    meta     = joblib.load(meta_path)

    print(f"[MODEL] Loaded v{meta['model_version']} | "
          f"Trained: {meta['trained_at'][:10]} | "
          f"Cities: {meta['n_classes']} | "
          f"Test Acc: {meta['test_accuracy']*100:.2f}%")

    return pipeline, le, meta

# ─────────────────────────────────────────────
# FEATURE ENGINEERING  (must mirror train.py)
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["temp_range"]    = df["Temperature_Max (°C)"] - df["Temperature_Min (°C)"]
    df["temp_humidity"] = df["Temperature_Avg (°C)"] * df["Humidity (%)"]
    df["heat_stress"]   = df["Temperature_Max (°C)"] + df["Humidity (%)"] - df["Wind_Speed (km/h)"]
    df["dryness_index"] = df["Temperature_Max (°C)"] - df["Rainfall (mm)"]
    df["air_stress"]    = df["AQI"] * df["Temperature_Max (°C)"]

    if "Date" in df.columns:
        df["Date"]   = pd.to_datetime(df["Date"], errors="coerce")
        df["month"]  = df["Date"].dt.month.fillna(0).astype(int)
        df["season"] = df["month"].map(
            lambda m: 1 if m in [12,1,2]
            else 2 if m in [3,4,5]
            else 3 if m in [6,7,8]
            else 4
        )

    return df

# ─────────────────────────────────────────────
# VALIDATE INPUT
# ─────────────────────────────────────────────
REQUIRED_KEYS = [
    "Temperature_Max (°C)", "Temperature_Min (°C)", "Temperature_Avg (°C)",
    "Humidity (%)", "Rainfall (mm)", "Wind_Speed (km/h)", "AQI",
    "Pressure (hPa)", "Cloud_Cover (%)",
]

def validate_input(input_dict: dict) -> dict:
    missing = [k for k in REQUIRED_KEYS if k not in input_dict]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")

    numeric_fields = REQUIRED_KEYS
    for key in numeric_fields:
        try:
            input_dict[key] = float(input_dict[key])
        except (TypeError, ValueError):
            raise ValueError(f"Field '{key}' must be numeric, got: {input_dict[key]!r}")

    # Soft range warnings
    bounds = {
        "Temperature_Max (°C)":    (-10, 60),
        "Temperature_Min (°C)":    (-20, 50),
        "Temperature_Avg (°C)":    (-15, 55),
        "Humidity (%)":           (0, 100),
        "Rainfall (mm)":           (0, 500),
        "Wind_Speed (km/h)":         (0, 250),
        "AQI":                (0, 500),
        "Pressure (hPa)":           (870, 1085),
        "Cloud_Cover (%)":        (0, 100),
    }
    for key, (lo, hi) in bounds.items():
        val = input_dict[key]
        if not (lo <= val <= hi):
            print(f"[WARN] '{key}' value {val} is outside expected range [{lo}, {hi}]")

    return input_dict

# ─────────────────────────────────────────────
# PREDICT FUNCTION
# ─────────────────────────────────────────────
def predict_city(input_dict: dict,
                 pipeline=None,
                 le=None,
                 meta=None,
                 top_k: int = TOP_K) -> dict:
    """
    Predict city from weather + heatwave features.

    Parameters
    ----------
    input_dict : dict
        Must contain all REQUIRED_KEYS. Optionally 'Date'.
    pipeline, le, meta : loaded artifacts (auto-loaded if None)
    top_k : int
        Number of top city predictions to return.

    Returns
    -------
    dict with keys:
        predicted_city      : str
        confidence          : float  (0-1)
        top_predictions     : list of dicts {city, probability}
    """
    if pipeline is None:
        pipeline, le, meta = load_artifacts()

    input_dict = validate_input(input_dict.copy())

    # Build DataFrame
    df = pd.DataFrame([input_dict])
    df = engineer_features(df)

    # Align to training feature columns
    feature_cols = meta["feature_cols"]
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0   # Fill optional features (month/season) with 0

    X = df[feature_cols]

    # Predict
    predicted_idx   = pipeline.predict(X)[0]
    proba           = pipeline.predict_proba(X)[0]

    predicted_city  = le.inverse_transform([predicted_idx])[0]
    confidence      = float(proba[predicted_idx])

    # Top-K
    top_k = min(top_k, len(le.classes_))
    top_indices = np.argsort(proba)[::-1][:top_k]
    top_predictions = [
        {
            "city":        le.inverse_transform([i])[0],
            "probability": round(float(proba[i]), 4),
            "percentage":  f"{proba[i]*100:.2f}%",
        }
        for i in top_indices
    ]

    return {
        "predicted_city"  : predicted_city,
        "confidence"      : round(confidence, 4),
        "confidence_pct"  : f"{confidence*100:.2f}%",
        "top_predictions" : top_predictions,
    }

# ─────────────────────────────────────────────
# PRETTY PRINT
# ─────────────────────────────────────────────
def print_result(result: dict, input_dict: dict = None):
    line = "─" * 52
    print(f"\n{line}")
    print(f"  🏙️  PREDICTED CITY  :  {result['predicted_city']}")
    print(f"  📊  CONFIDENCE      :  {result['confidence_pct']}")
    print(f"{line}")
    print(f"  🔝  TOP {len(result['top_predictions'])} PREDICTIONS:")
    for rank, p in enumerate(result["top_predictions"], 1):
        bar = "█" * int(p["probability"] * 30)
        print(f"     {rank}. {p['city']:<25} {p['percentage']:>7}  {bar}")
    print(f"{line}\n")

# ─────────────────────────────────────────────
# INTERACTIVE CLI
# ─────────────────────────────────────────────
def interactive_mode(pipeline, le, meta):
    print("\n[INTERACTIVE] Enter weather values (press Ctrl+C to quit)\n")
    fields = {
        "Temperature_Max":    "Max Temperature (°C)       ",
        "Temperature_Min":    "Min Temperature (°C)       ",
        "Temperature_Avg":    "Avg Temperature (°C)       ",
        "Humidity":           "Humidity (%)               ",
        "Rainfall":           "Rainfall (mm)              ",
        "Wind_Speed":         "Wind Speed (km/h)          ",
        "AQI":                "AQI                        ",
        "Pressure":           "Pressure (hPa)             ",
        "Cloud_Cover":        "Cloud Cover (%)            ",
        "heatwave_intensity": "Heatwave Intensity         ",
        "heatwave_class":     "Heatwave Class (0/1/2)     ",
    }

    while True:
        print("─" * 52)
        input_dict = {}
        try:
            for key, label in fields.items():
                val = input(f"  {label}: ").strip()
                input_dict[key] = float(val)
        except (ValueError, EOFError):
            print("[ERR] Invalid input. Please enter numeric values.")
            continue
        except KeyboardInterrupt:
            print("\n[EXIT] Goodbye.")
            break

        try:
            result = predict_city(input_dict, pipeline=pipeline, le=le, meta=meta)
            print_result(result, input_dict)
        except Exception as e:
            print(f"[ERR] Prediction failed: {e}")

# ─────────────────────────────────────────────
# EXAMPLE INPUT
# ─────────────────────────────────────────────
EXAMPLE_INPUT = {
    "Temperature_Max (°C)":    42.5,
    "Temperature_Min (°C)":    28.0,
    "Temperature_Avg (°C)":    35.2,
    "Humidity (%)":           55.0,
    "Rainfall (mm)":           0.0,
    "Wind_Speed (km/h)":         12.0,
    "AQI":                148.0,
    "Pressure (hPa)":           1002.0,
    "Cloud_Cover (%)":        20.0,
    # "Date": "2024-05-15",     # Optional
    # "State": "Rajasthan",     # Optional (not used in model)
}

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    model_dir_default = MODEL_DIR
    parser = argparse.ArgumentParser(description="Predict City from Weather Data")
    parser.add_argument("--model",       default=model_dir_default,  help="Model directory path")
    parser.add_argument("--input",       default=None,       help="Path to JSON input file")
    parser.add_argument("--interactive", action="store_true",help="Interactive CLI mode")
    parser.add_argument("--top_k",       default=3, type=int,help="Number of top predictions")
    args = parser.parse_args()

    model_dir    = args.model
    model_path   = os.path.join(model_dir, "city_model.pkl")
    encoder_path = os.path.join(model_dir, "label_encoder.pkl")
    meta_path    = os.path.join(model_dir, "model_meta.pkl")

    print(f"\n{'='*52}")
    print("  CITY PREDICTION — INFERENCE ENGINE")
    print(f"{'='*52}")

    pipeline, le, meta = load_artifacts(model_path, encoder_path, meta_path)

    # ── Mode: Interactive
    if args.interactive:
        interactive_mode(pipeline, le, meta)
        return

    # ── Mode: JSON file input
    if args.input:
        with open(args.input, "r") as f:
            input_dict = json.load(f)
        print(f"[INPUT] Loaded from '{args.input}'")
        result = predict_city(input_dict, pipeline=pipeline, le=le, meta=meta, top_k=args.top_k)
        print_result(result, input_dict)
        return

    # ── Mode: Built-in example
    print("\n[EXAMPLE] Running built-in sample input:")
    print(json.dumps(EXAMPLE_INPUT, indent=2))
    result = predict_city(EXAMPLE_INPUT, pipeline=pipeline, le=le, meta=meta, top_k=args.top_k)
    print_result(result, EXAMPLE_INPUT)

    # Also show raw dict output
    print("[OUTPUT] Raw result dict:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
