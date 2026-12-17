"""Model training, multi-model comparison, route/festival evaluation, and artifact saving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from src.data_generator import ROUTES, compute_days_left_multiplier, generate_flight_fare_dataset
from src.preprocessing import ALL_MODEL_FEATURES, TARGET_COL, build_preprocessor, run_preprocessing
from src.recommender import recommend_buy_or_wait


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0)
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
    }


def evaluate_recommendation_quality(
    test_df: pd.DataFrame,
    point_model: Any,
    low_model: Any,
    high_model: Any,
    n_scenarios: int = 200,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate Buy Now vs Wait advice quality against simulated true fare trajectories."""
    rng = np.random.default_rng(seed)
    sample_rows = test_df[test_df["days_left"] >= 10].sample(
        n=min(n_scenarios, len(test_df[test_df["days_left"] >= 10])),
        random_state=seed,
    )

    correct_decisions = 0
    regrets: List[float] = []
    savings_vs_buy_now: List[float] = []

    for _, row in sample_rows.iterrows():
        params = row.to_dict()
        rec = recommend_buy_or_wait(params, point_model, low_model, high_model)

        # Simulate true underlying expected trajectory (with mild 0.5% intraday noise)
        days_seq = rec.trajectory["days_left"].values.astype(float)
        base_ratio = compute_days_left_multiplier(days_seq) / compute_days_left_multiplier(
            np.array([float(params["days_left"])])
        )[0]
        true_traj = float(params["fare_inr"]) * base_ratio * rng.normal(1.0, 0.005, size=len(days_seq))
        true_traj[0] = float(params["fare_inr"])

        current_true = float(true_traj[0])
        min_true = float(np.min(true_traj))
        oracle_should_wait = (current_true - min_true) >= 200.0
        model_said_wait = rec.decision == "WAIT"

        if oracle_should_wait == model_said_wait:
            correct_decisions += 1

        if model_said_wait:
            idx = int(np.where(days_seq == rec.best_future_day)[0][0])
            paid = float(true_traj[idx])
        else:
            paid = current_true

        regrets.append(max(0.0, paid - min_true))
        savings_vs_buy_now.append(current_true - paid)

    return {
        "scenarios_evaluated": len(sample_rows),
        "decision_accuracy_pct": round((correct_decisions / max(len(sample_rows), 1)) * 100.0, 2),
        "avg_regret_inr": round(float(np.mean(regrets)), 2),
        "avg_savings_vs_immediate_buy_inr": round(float(np.mean(savings_vs_buy_now)), 2),
    }


def train_and_evaluate() -> Dict[str, Any]:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "flight_fares_raw.csv"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        raw_df = generate_flight_fare_dataset(n_samples=15000, seed=42, inject_dirty=True)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(raw_path, index=False)

    df_clean, prep_summary = run_preprocessing(raw_path=raw_path)

    X = df_clean[ALL_MODEL_FEATURES]
    y = df_clean[TARGET_COL].values

    X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
        X,
        y,
        df_clean,
        test_size=0.20,
        random_state=42,
        stratify=df_clean["route_popularity"],
    )

    candidates = {
        "Linear Regression": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("regressor", LinearRegression()),
            ]
        ),
        "Polynomial Ridge (deg=2)": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("regressor", Ridge(alpha=25.0)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=140,
                        max_depth=18,
                        min_samples_leaf=3,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=220,
                        learning_rate=0.07,
                        max_depth=5,
                        subsample=0.85,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                (
                    "regressor",
                    HistGradientBoostingRegressor(
                        max_iter=280,
                        learning_rate=0.06,
                        max_depth=8,
                        min_samples_leaf=15,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    model_results: Dict[str, Dict[str, Any]] = {}
    trained_pipelines: Dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        print(f"Training {name}...")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        overall = compute_metrics(y_test, preds)

        # Breakdown by route popularity
        pop_breakdown = {}
        for pop in ["Busy", "Moderate", "Less-Popular"]:
            mask = (df_test["route_popularity"] == pop).values
            pop_breakdown[pop] = {
                **compute_metrics(y_test[mask], preds[mask]),
                "count": int(mask.sum()),
            }

        # Breakdown by festival vs normal
        fest_mask = (df_test["festival_period"] != "None").values
        fest_breakdown = {
            "Normal": {**compute_metrics(y_test[~fest_mask], preds[~fest_mask]), "count": int((~fest_mask).sum())},
            "Festival": {**compute_metrics(y_test[fest_mask], preds[fest_mask]), "count": int(fest_mask.sum())},
        }

        model_results[name] = {
            "overall": overall,
            "by_route_popularity": pop_breakdown,
            "by_festival": fest_breakdown,
        }
        trained_pipelines[name] = pipe
        print(f"  -> MAE: {overall['mae']} | RMSE: {overall['rmse']} | R2: {overall['r2']}")

    # Select best model by lowest RMSE
    best_name = min(model_results, key=lambda k: model_results[k]["overall"]["rmse"])
    best_pipe = trained_pipelines[best_name]
    print(f"\nBest model selected: {best_name}")

    # Train P10 and P90 quantile models for uncertainty intervals
    print("Training Quantile (P10 / P90) uncertainty models...")
    low_pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                GradientBoostingRegressor(
                    loss="quantile",
                    alpha=0.10,
                    n_estimators=160,
                    learning_rate=0.07,
                    max_depth=5,
                    random_state=42,
                ),
            ),
        ]
    )
    high_pipe = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                GradientBoostingRegressor(
                    loss="quantile",
                    alpha=0.90,
                    n_estimators=160,
                    learning_rate=0.07,
                    max_depth=5,
                    random_state=42,
                ),
            ),
        ]
    )
    low_pipe.fit(X_train, y_train)
    high_pipe.fit(X_train, y_train)

    # Check empirical 80% interval coverage on test set
    test_p10 = low_pipe.predict(X_test)
    test_p90 = high_pipe.predict(X_test)
    coverage_pct = float(np.mean((y_test >= test_p10) & (y_test <= test_p90)) * 100.0)
    print(f"Empirical 80% Prediction Interval Coverage on Test Set: {coverage_pct:.2f}%")

    # Evaluate Buy Now vs Wait recommendation quality
    rec_eval = evaluate_recommendation_quality(df_test, best_pipe, low_pipe, high_pipe)
    print("Recommendation Evaluation:", rec_eval)

    # Extract feature importances from Gradient Boosting (interpretable tree importances)
    gb_pipe = trained_pipelines["Gradient Boosting"]
    feature_names = gb_pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = gb_pipe.named_steps["regressor"].feature_importances_
    top_features = sorted(
        [
            {"feature": str(f).replace("num__", "").replace("cat__", ""), "importance": round(float(imp), 4)}
            for f, imp in zip(feature_names, importances)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )[:15]

    # Save models
    joblib.dump(best_pipe, models_dir / "best_fare_model.joblib")
    joblib.dump(trained_pipelines["Linear Regression"], models_dir / "linear_baseline_model.joblib")
    joblib.dump(low_pipe, models_dir / "quantile_low_model.joblib")
    joblib.dump(high_pipe, models_dir / "quantile_high_model.joblib")

    summary_payload = {
        "best_model": best_name,
        "preprocessing": prep_summary,
        "dataset_split": {"train_rows": len(X_train), "test_rows": len(X_test)},
        "models": model_results,
        "uncertainty_interval_coverage_pct": round(coverage_pct, 2),
        "recommendation_evaluation": rec_eval,
        "top_features": top_features,
    }

    with open(models_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print(f"Saved trained models & metrics to {models_dir}")
    return summary_payload


if __name__ == "__main__":
    train_and_evaluate()
