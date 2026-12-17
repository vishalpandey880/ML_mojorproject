"""Buy Now or Wait Recommendation Engine with Uncertainty Quantification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.data_generator import ROUTES
from src.preprocessing import ALL_MODEL_FEATURES, engineer_features


@dataclass
class RecommendationResult:
    decision: str  # "BUY NOW" or "WAIT"
    confidence_label: str  # "High", "Moderate", "Low"
    current_fare: float
    current_low: float
    current_high: float
    uncertainty_pct: float
    min_future_fare: float
    best_future_day: int
    expected_savings: float
    reason: str
    uncertainty_note: str
    trajectory: pd.DataFrame


def build_query_dataframe(params: Dict[str, Any], days_range: List[int]) -> pd.DataFrame:
    """Create a DataFrame of feature rows across a range of days_left values."""
    route = params["route"]
    route_meta = ROUTES.get(route, {"popularity": "Moderate", "dist_km": 1000})
    rows = []
    for d in days_range:
        rows.append(
            {
                "airline": params["airline"],
                "route": route,
                "route_popularity": params.get("route_popularity", route_meta["popularity"]),
                "distance_km": params.get("distance_km", route_meta["dist_km"]),
                "days_left": int(d),
                "season": params["season"],
                "festival_period": params.get("festival_period", "None"),
                "demand_index": float(params.get("demand_index", 0.55)),
                "is_weekend": int(params.get("is_weekend", 0)),
                "departure_slot": params.get("departure_slot", "Morning"),
                "stops": params.get("stops", "Non-stop"),
                "cabin_class": params.get("cabin_class", "Economy"),
                "booking_snapshot_hour": int(params.get("booking_snapshot_hour", 10)),
            }
        )
    df = pd.DataFrame(rows)
    df = engineer_features(df)
    return df[ALL_MODEL_FEATURES]


def recommend_buy_or_wait(
    params: Dict[str, Any],
    point_model: Any,
    low_model: Any,
    high_model: Any,
) -> RecommendationResult:
    """Predict fare trajectory from current days_left down to 1 and advise Buy Now vs Wait."""
    current_days = int(params["days_left"])
    days_range = list(range(current_days, 0, -1))
    query_df = build_query_dataframe(params, days_range)

    pred_point = np.asarray(point_model.predict(query_df), dtype=float)
    pred_low = np.asarray(low_model.predict(query_df), dtype=float)
    pred_high = np.asarray(high_model.predict(query_df), dtype=float)

    # Enforce monotonic ordering low <= point <= high
    pred_low = np.minimum(pred_low, pred_point * 0.98)
    pred_high = np.maximum(pred_high, pred_point * 1.02)

    trajectory = pd.DataFrame(
        {
            "days_left": days_range,
            "predicted_fare": np.round(pred_point, 2),
            "lower_p10": np.round(pred_low, 2),
            "upper_p90": np.round(pred_high, 2),
        }
    )

    current_row = trajectory.iloc[0]
    current_fare = float(current_row["predicted_fare"])
    current_low = float(current_row["lower_p10"])
    current_high = float(current_row["upper_p90"])
    uncertainty_pct = float(((current_high - current_low) / max(current_fare, 1.0)) * 100.0)

    if len(trajectory) > 1:
        future_df = trajectory.iloc[1:]
        best_idx = future_df["predicted_fare"].idxmin()
        min_future_fare = float(trajectory.loc[best_idx, "predicted_fare"])
        best_future_day = int(trajectory.loc[best_idx, "days_left"])
    else:
        min_future_fare = current_fare
        best_future_day = current_days

    expected_savings = round(current_fare - min_future_fare, 2)
    festival = params.get("festival_period", "None")
    route_pop = params.get(
        "route_popularity",
        ROUTES.get(params["route"], {"popularity": "Moderate"})["popularity"],
    )

    # Decision rule balancing expected savings against surge risk & uncertainty
    if current_days <= 7:
        decision = "BUY NOW"
        reason = (
            f"You are within {current_days} days of departure, where fares enter a steep "
            "exponential surge zone. Waiting carries high risk of sharp price jumps."
        )
    elif festival != "None" and current_days <= 21:
        decision = "BUY NOW"
        reason = (
            f"During {festival.replace('_', ' ')}, seat inventory tightens early and "
            "historical trends can underestimate sudden festival demand spikes."
        )
    elif expected_savings >= 220 and min_future_fare < current_fare * 0.965:
        decision = "WAIT"
        reason = (
            f"Model projects a potential dip of ~INR {expected_savings:,.0f} around "
            f"{best_future_day} days before departure before late-booking surges begin."
        )
    else:
        decision = "BUY NOW"
        reason = (
            "Fares are near or below the projected minimum for the remaining window; "
            "potential savings from waiting are smaller than price volatility risk."
        )

    # Honest confidence & uncertainty communication
    if festival != "None" or route_pop == "Less-Popular" or uncertainty_pct > 32:
        confidence_label = "Low"
    elif uncertainty_pct > 20 or route_pop == "Moderate":
        confidence_label = "Moderate"
    else:
        confidence_label = "High"

    uncertainty_note = (
        f"Estimated 80% range: INR {current_low:,.0f} - INR {current_high:,.0f} "
        f"(spread: {uncertainty_pct:.1f}%). This is a probabilistic estimate, not a guarantee—"
        "airlines adjust fares multiple times daily based on live seat inventory and demand."
    )
    if festival != "None":
        uncertainty_note += (
            f" Note: {festival.replace('_', ' ')} periods exhibit non-stationary spikes "
            "that past off-peak fares cannot fully predict."
        )
    if route_pop == "Less-Popular":
        uncertainty_note += (
            " Note: Less-popular routes have sparser historical flights and higher relative variance."
        )

    return RecommendationResult(
        decision=decision,
        confidence_label=confidence_label,
        current_fare=current_fare,
        current_low=current_low,
        current_high=current_high,
        uncertainty_pct=round(uncertainty_pct, 1),
        min_future_fare=min_future_fare,
        best_future_day=best_future_day,
        expected_savings=expected_savings,
        reason=reason,
        uncertainty_note=uncertainty_note,
        trajectory=trajectory,
    )
