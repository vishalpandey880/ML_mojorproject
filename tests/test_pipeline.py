"""End-to-end pytest suite for Flight Fare Predictor."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_generator import generate_flight_fare_dataset
from src.preprocessing import ALL_MODEL_FEATURES, clean_dataset
from src.recommender import recommend_buy_or_wait


def test_data_generation_and_cleaning():
    raw_df = generate_flight_fare_dataset(n_samples=600, seed=7, inject_dirty=True)
    assert len(raw_df) > 600  # includes injected duplicates
    assert raw_df.isna().sum().sum() > 0

    clean_df, summary = clean_dataset(raw_df)
    assert summary["missing_values_after"] == 0
    assert summary["duplicates_removed"] >= 1
    assert clean_df["days_left"].between(1, 60).all()
    assert clean_df["fare_inr"].between(1000, 60000).all()
    for col in ["is_festival", "exp_urgency", "is_last_week"]:
        assert col in clean_df.columns
    for col in ALL_MODEL_FEATURES:
        assert col in clean_df.columns


def test_trained_models_and_metrics():
    models_dir = PROJECT_ROOT / "models"
    assert (models_dir / "best_fare_model.joblib").exists()
    assert (models_dir / "quantile_low_model.joblib").exists()
    assert (models_dir / "quantile_high_model.joblib").exists()
    assert (models_dir / "model_metrics.json").exists()

    with open(models_dir / "model_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    best_name = metrics["best_model"]
    best_r2 = metrics["models"][best_name]["overall"]["r2"]
    lin_r2 = metrics["models"]["Linear Regression"]["overall"]["r2"]
    assert best_r2 > lin_r2
    assert best_r2 > 0.80

    # Busy routes should have lower MAE/RMSE than Less-Popular routes
    pop = metrics["models"][best_name]["by_route_popularity"]
    assert pop["Busy"]["mae"] < pop["Less-Popular"]["mae"]


def test_recommender_buy_now_and_uncertainty():
    models_dir = PROJECT_ROOT / "models"
    best_model = joblib.load(models_dir / "best_fare_model.joblib")
    low_model = joblib.load(models_dir / "quantile_low_model.joblib")
    high_model = joblib.load(models_dir / "quantile_high_model.joblib")

    # Last-minute flight (days_left=4) must advise BUY NOW
    urgent_params = {
        "airline": "IndiGo",
        "route": "DEL-BOM",
        "days_left": 4,
        "season": "Winter",
        "festival_period": "None",
        "demand_index": 0.72,
        "is_weekend": 1,
        "departure_slot": "Evening",
        "stops": "Non-stop",
        "cabin_class": "Economy",
        "booking_snapshot_hour": 14,
    }
    rec_urgent = recommend_buy_or_wait(urgent_params, best_model, low_model, high_model)
    assert rec_urgent.decision == "BUY NOW"
    assert rec_urgent.current_low <= rec_urgent.current_fare <= rec_urgent.current_high
    assert len(rec_urgent.trajectory) == 4
    assert "80% range" in rec_urgent.uncertainty_note

    # Early flight (days_left=50) should produce full 50-day trajectory & valid bounds
    early_params = {**urgent_params, "days_left": 50, "is_weekend": 0, "demand_index": 0.50}
    rec_early = recommend_buy_or_wait(early_params, best_model, low_model, high_model)
    assert rec_early.decision in {"BUY NOW", "WAIT"}
    assert np.all(rec_early.trajectory["lower_p10"] <= rec_early.trajectory["predicted_fare"])
    assert np.all(rec_early.trajectory["predicted_fare"] <= rec_early.trajectory["upper_p90"])
