"""
train.py - Production-Ready City Prediction Model (Training Script)
Usage: python train.py --data path/to/dataset.csv --output model/
"""

import os
import sys
import argparse
import warnings
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
N_ESTIMATORS  = 300
MODEL_VERSION = "1.0.0"

REQUIRED_FEATURES = [
    "Temperature_Max (°C)", "Temperature_Min (°C)", "Temperature_Avg (°C)",
    "Humidity (%)", "Rainfall (mm)", "Wind_Speed (km/h)", "AQI",
    "Pressure (hPa)", "Cloud_Cover (%)",
]

OPTIONAL_META = ["State", "Date"]
TARGET_COL    = "City"

# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[-1].lower()
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in (".xls", ".xlsx"):
        df = pd.read_excel(path)
    elif ext == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    print(f"[DATA] Loaded {df.shape[0]:,} rows × {df.shape[1]} columns from '{path}'")
    return df

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["temp_range"]    = df["Temperature_Max (°C)"] - df["Temperature_Min (°C)"]
    df["temp_humidity"] = df["Temperature_Avg (°C)"] * df["Humidity (%)"]
    df["heat_stress"]   = df["Temperature_Max (°C)"] + df["Humidity (%)"] - df["Wind_Speed (km/h)"]
    df["dryness_index"] = df["Temperature_Max (°C)"] - df["Rainfall (mm)"]
    df["air_stress"]    = df["AQI"] * df["Temperature_Max (°C)"]

    # Date features (optional)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["month"]  = df["Date"].dt.month.fillna(0).astype(int)
        df["season"] = df["month"].map(
            lambda m: 1 if m in [12,1,2]
            else 2 if m in [3,4,5]
            else 3 if m in [6,7,8]
            else 4
        )

    print(f"[FEAT] Engineered features added. Shape: {df.shape}")
    return df

# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    df = engineer_features(df)

    # Identify all numeric feature columns
    base_features = REQUIRED_FEATURES + [
        "temp_range", "temp_humidity", "heat_stress", "dryness_index", "air_stress",
    ]
    if "month" in df.columns:
        base_features += ["month", "season"]

    # Only keep columns that actually exist
    feature_cols = [c for c in base_features if c in df.columns]
    missing_req  = [c for c in REQUIRED_FEATURES if c not in df.columns]
    if missing_req:
        raise ValueError(f"Missing required columns in dataset: {missing_req}")

    X = df[feature_cols].copy()
    y_raw = df[TARGET_COL].astype(str).str.strip()

    # Encode target
    le = LabelEncoder()
    y  = le.fit_transform(y_raw)

    print(f"[PREP] Features: {len(feature_cols)} | Classes: {len(le.classes_):,}")
    return X, y, le, feature_cols

# ─────────────────────────────────────────────
# 4. BUILD PIPELINE
# ─────────────────────────────────────────────
def build_pipeline(feature_cols: list) -> Pipeline:
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_transformer, feature_cols)],
        remainder="drop",
    )

    clf = RandomForestClassifier(
        n_estimators     = N_ESTIMATORS,
        max_depth        = None,
        min_samples_split= 4,
        min_samples_leaf = 2,
        max_features     = "sqrt",
        class_weight     = "balanced",
        n_jobs           = -1,
        random_state     = RANDOM_STATE,
        oob_score        = True,
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   clf),
    ])

    return pipeline

# ─────────────────────────────────────────────
# 5. TRAIN & EVALUATE
# ─────────────────────────────────────────────
def train_and_evaluate(pipeline, X, y, le):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print(f"[TRAIN] Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"[CV]  5-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Full fit on train set
    pipeline.fit(X_train, y_train)

    # OOB score
    rf = pipeline.named_steps["classifier"]
    if hasattr(rf, "oob_score_"):
        print(f"[OOB] Out-of-Bag Score : {rf.oob_score_:.4f}")

    # Test evaluation
    y_pred = pipeline.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n{'='*60}")
    print(f"  TEST ACCURACY : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"{'='*60}\n")

    print("[REPORT] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    # Feature importance
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances   = rf.feature_importances_
    fi_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False).head(15)
    print("[FEAT IMPORTANCE] Top 15 Features:")
    print(fi_df.to_string(index=False))

    return pipeline, acc

# ─────────────────────────────────────────────
# 6. SAVE ARTIFACTS
# ─────────────────────────────────────────────
def save_artifacts(pipeline, le, feature_cols, output_dir, accuracy):
    os.makedirs(output_dir, exist_ok=True)

    model_path    = os.path.join(output_dir, "city_model.pkl")
    encoder_path  = os.path.join(output_dir, "label_encoder.pkl")
    meta_path     = os.path.join(output_dir, "model_meta.pkl")

    joblib.dump(pipeline,     model_path,   compress=3)
    joblib.dump(le,           encoder_path, compress=3)
    joblib.dump({
        "feature_cols"  : feature_cols,
        "model_version" : MODEL_VERSION,
        "trained_at"    : datetime.now().isoformat(),
        "n_classes"     : len(le.classes_),
        "classes"       : list(le.classes_),
        "test_accuracy" : round(accuracy, 4),
    }, meta_path, compress=3)

    print(f"\n[SAVE] Model     → {model_path}")
    print(f"[SAVE] Encoder   → {encoder_path}")
    print(f"[SAVE] Meta      → {meta_path}")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train City Prediction Model")
    parser.add_argument("--data",   required=True,         help="Path to dataset (CSV/Excel/Parquet)")
    parser.add_argument("--output", default="model/",      help="Output directory for artifacts")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("  CITY PREDICTION MODEL — TRAINING PIPELINE")
    print(f"  Version: {MODEL_VERSION} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}\n")

    df                         = load_data(args.data)
    X, y, le, feature_cols     = preprocess(df)
    pipeline                   = build_pipeline(feature_cols)
    pipeline, accuracy         = train_and_evaluate(pipeline, y=y, X=X, le=le)
    save_artifacts(pipeline, le, feature_cols, args.output, accuracy)

    print("\n[DONE] Training complete.\n")

if __name__ == "__main__":
    main()
