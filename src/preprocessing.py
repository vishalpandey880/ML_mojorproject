"""Data cleaning, feature engineering, and scikit-learn preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES: List[str] = [
    "distance_km",
    "days_left",
    "demand_index",
    "is_weekend",
    "booking_snapshot_hour",
    "is_festival",
    "exp_urgency",
    "is_last_week",
]

CATEGORICAL_FEATURES: List[str] = [
    "airline",
    "route",
    "route_popularity",
    "season",
    "festival_period",
    "departure_slot",
    "stops",
    "cabin_class",
]

ALL_MODEL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL: str = "fare_inr"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-specific non-linear and indicator features."""
    out = df.copy()
    out["festival_period"] = out["festival_period"].fillna("None")
    out["is_festival"] = (out["festival_period"] != "None").astype(int)
    out["exp_urgency"] = np.round(np.exp(-out["days_left"].astype(float) / 5.0), 5)
    out["is_last_week"] = (out["days_left"] <= 7).astype(int)
    return out


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean raw flight fare data: deduplicate, remove invalid bounds, impute, engineer features."""
    initial_rows = len(df)
    missing_before = int(df.isna().sum().sum())

    # 1. Remove exact duplicates
    cleaned = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    # 2. Remove physically invalid records (corrupted days_left or extreme fare outliers)
    valid_mask = (
        cleaned["days_left"].between(1, 60)
        & cleaned["fare_inr"].between(1000, 60000)
    )
    outliers_removed = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].reset_index(drop=True)

    # 3. Impute missing values in cleaned CSV (pipeline also has imputers for inference safety)
    if "festival_period" in cleaned.columns:
        cleaned["festival_period"] = cleaned["festival_period"].fillna("None")
    for col in ["airline", "departure_slot", "stops", "season", "cabin_class"]:
        if col in cleaned.columns and cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])

    if "demand_index" in cleaned.columns and cleaned["demand_index"].isna().any():
        cleaned["demand_index"] = cleaned.groupby("route_popularity")["demand_index"].transform(
            lambda s: s.fillna(s.median())
        )
        cleaned["demand_index"] = cleaned["demand_index"].fillna(cleaned["demand_index"].median())

    # 4. Feature engineering
    cleaned = engineer_features(cleaned)

    summary = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "outliers_removed": outliers_removed,
        "missing_values_before": missing_before,
        "missing_values_after": int(cleaned.isna().sum().sum()),
        "final_rows": len(cleaned),
    }
    return cleaned, summary


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for numeric & categorical features."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def run_preprocessing(
    raw_path: Path | None = None,
    processed_path: Path | None = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load raw CSV, clean, engineer features, and save processed CSV."""
    project_root = Path(__file__).resolve().parent.parent
    raw_path = raw_path or (project_root / "data" / "raw" / "flight_fares_raw.csv")
    processed_path = processed_path or (project_root / "data" / "processed" / "flight_fares_clean.csv")
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(raw_path, keep_default_na=False, na_values=["", "NA", "NaN", "null"])
    clean_df, summary = clean_dataset(raw_df)
    clean_df.to_csv(processed_path, index=False)
    return clean_df, summary


if __name__ == "__main__":
    df_clean, stats = run_preprocessing()
    print("Preprocessing Summary:", stats)
    print(f"Saved clean dataset with shape {df_clean.shape}")
