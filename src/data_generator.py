"""Synthetic yet domain-faithful Flight Fare Dataset Generator.

Generates realistic Indian domestic flight fare snapshots with:
- Airline, route, route popularity (Busy / Moderate / Less-Popular)
- Days left before departure (1 to 60) with sharp non-linear last-minute surge
- Season, festival periods (non-stationary spikes), demand index, stops, cabin class
- Intraday snapshot variation and realistic raw-data imperfections (missing values,
  duplicates, minor outliers) for the preprocessing pipeline to clean.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd


AIRLINES = {
    "IndiGo": {"mult": 0.95, "std": 0.08},
    "Air India": {"mult": 1.08, "std": 0.11},
    "Vistara": {"mult": 1.18, "std": 0.10},
    "Akasa Air": {"mult": 0.92, "std": 0.09},
    "SpiceJet": {"mult": 0.90, "std": 0.12},
    "Air India Express": {"mult": 0.93, "std": 0.10},
}

ROUTES = {
    # Busy routes (high sample density, lower relative volatility)
    "DEL-BOM": {"popularity": "Busy", "base": 4600, "dist_km": 1150, "weight": 0.14},
    "BOM-BLR": {"popularity": "Busy", "base": 4200, "dist_km": 840, "weight": 0.12},
    "DEL-BLR": {"popularity": "Busy", "base": 5400, "dist_km": 1740, "weight": 0.12},
    "BLR-HYD": {"popularity": "Busy", "base": 3300, "dist_km": 500, "weight": 0.10},
    "DEL-CCU": {"popularity": "Busy", "base": 4900, "dist_km": 1300, "weight": 0.10},
    "BOM-HYD": {"popularity": "Busy", "base": 3600, "dist_km": 620, "weight": 0.09},
    # Moderate routes
    "DEL-GOI": {"popularity": "Moderate", "base": 5300, "dist_km": 1510, "weight": 0.07},
    "BOM-GOI": {"popularity": "Moderate", "base": 3500, "dist_km": 435, "weight": 0.07},
    "MAA-CCU": {"popularity": "Moderate", "base": 5100, "dist_km": 1360, "weight": 0.06},
    "PNQ-DEL": {"popularity": "Moderate", "base": 4700, "dist_km": 1170, "weight": 0.06},
    # Less-Popular / Rarely Flown routes (sparser data, higher volatility)
    "GAU-IXB": {"popularity": "Less-Popular", "base": 4100, "dist_km": 360, "weight": 0.02},
    "JAI-UDR": {"popularity": "Less-Popular", "base": 3900, "dist_km": 330, "weight": 0.018},
    "IXC-PAT": {"popularity": "Less-Popular", "base": 5600, "dist_km": 940, "weight": 0.016},
    "TRV-BBI": {"popularity": "Less-Popular", "base": 6200, "dist_km": 1450, "weight": 0.016},
}

SEASONS = {
    "Winter": 1.12,
    "Summer": 1.08,
    "Monsoon": 0.90,
    "Post-Monsoon": 1.03,
}

FESTIVAL_PERIODS = {
    "None": {"mult": 1.00, "prob": 0.78, "volatility": 0.00},
    "Diwali": {"mult": 1.58, "prob": 0.07, "volatility": 0.16},
    "Holi": {"mult": 1.32, "prob": 0.04, "volatility": 0.12},
    "Durga_Puja": {"mult": 1.42, "prob": 0.04, "volatility": 0.14},
    "Christmas_NewYear": {"mult": 1.48, "prob": 0.04, "volatility": 0.15},
    "Eid": {"mult": 1.28, "prob": 0.03, "volatility": 0.11},
}

DEPARTURE_SLOTS = {
    "Early_Morning": 0.94,
    "Morning": 1.07,
    "Afternoon": 0.98,
    "Evening": 1.10,
    "Late_Night": 0.88,
}


def compute_days_left_multiplier(days_left: np.ndarray) -> np.ndarray:
    """Non-linear fare curve vs days_left: mild dip around 22-35d, sharp surge <10d."""
    # Gentle early-bird premium far out (>45 days) vs sweet spot (~25-35 days)
    early_dip = -0.06 * np.exp(-((days_left - 28.0) / 12.0) ** 2)
    # Sharp exponential surge as departure approaches (< 14 days, especially < 7 days)
    surge = 0.95 * np.exp(-days_left / 5.2) + 0.38 * np.exp(-days_left / 1.9)
    return 1.0 + early_dip + surge


def generate_flight_fare_dataset(
    n_samples: int = 15000,
    seed: int = 42,
    inject_dirty: bool = True,
) -> pd.DataFrame:
    """Generate a realistic flight fare dataset with optional raw imperfections."""
    rng = np.random.default_rng(seed)

    route_names = list(ROUTES.keys())
    route_probs = np.array([ROUTES[r]["weight"] for r in route_names])
    route_probs = route_probs / route_probs.sum()
    chosen_routes = rng.choice(route_names, size=n_samples, p=route_probs)

    airline_names = list(AIRLINES.keys())
    airline_probs = np.array([0.32, 0.18, 0.16, 0.12, 0.12, 0.10])
    chosen_airlines = rng.choice(airline_names, size=n_samples, p=airline_probs)

    days_left = rng.integers(1, 61, size=n_samples)
    chosen_seasons = rng.choice(list(SEASONS.keys()), size=n_samples, p=[0.28, 0.27, 0.23, 0.22])

    fest_names = list(FESTIVAL_PERIODS.keys())
    fest_probs = np.array([FESTIVAL_PERIODS[f]["prob"] for f in fest_names])
    fest_probs = fest_probs / fest_probs.sum()
    chosen_festivals = rng.choice(fest_names, size=n_samples, p=fest_probs)

    chosen_slots = rng.choice(
        list(DEPARTURE_SLOTS.keys()), size=n_samples, p=[0.18, 0.26, 0.18, 0.26, 0.12]
    )
    is_weekend = rng.choice([0, 1], size=n_samples, p=[0.68, 0.32])
    stops = rng.choice(["Non-stop", "1-stop"], size=n_samples, p=[0.74, 0.26])
    cabin_class = rng.choice(["Economy", "Premium_Economy"], size=n_samples, p=[0.86, 0.14])
    snapshot_hour = rng.integers(0, 24, size=n_samples)

    route_popularity = np.array([ROUTES[r]["popularity"] for r in chosen_routes])
    base_fare = np.array([ROUTES[r]["base"] for r in chosen_routes], dtype=float)
    distance_km = np.array([ROUTES[r]["dist_km"] for r in chosen_routes], dtype=float)

    # Demand index correlates with route popularity, season, festival, weekend, and proximity
    pop_demand = np.where(
        route_popularity == "Busy", 0.62, np.where(route_popularity == "Moderate", 0.50, 0.38)
    )
    fest_demand_boost = np.where(chosen_festivals != "None", 0.24, 0.0)
    prox_demand_boost = 0.18 * np.exp(-days_left / 10.0)
    weekend_boost = 0.07 * is_weekend
    demand_index = np.clip(
        pop_demand + fest_demand_boost + prox_demand_boost + weekend_boost + rng.normal(0, 0.08, n_samples),
        0.15,
        1.00,
    )

    # Compute fare components
    airline_mult = np.array([AIRLINES[a]["mult"] for a in chosen_airlines])
    season_mult = np.array([SEASONS[s] for s in chosen_seasons])
    fest_mult = np.array([FESTIVAL_PERIODS[f]["mult"] for f in chosen_festivals])
    slot_mult = np.array([DEPARTURE_SLOTS[sl] for sl in chosen_slots])
    days_mult = compute_days_left_multiplier(days_left.astype(float))

    # Interaction: festival + last-minute amplifies prices non-linearly
    fest_last_min_interaction = np.where(
        (chosen_festivals != "None") & (days_left <= 10),
        1.0 + 0.28 * np.exp(-days_left / 5.0),
        1.0,
    )

    stops_mult = np.where(stops == "Non-stop", 1.0, 0.86)
    cabin_mult = np.where(cabin_class == "Economy", 1.0, 1.48)
    weekend_mult = np.where(is_weekend == 1, 1.09, 1.0)
    demand_mult = 0.85 + 0.45 * (demand_index ** 1.3)
    intraday_wave = 1.0 + 0.03 * np.sin((snapshot_hour - 9) * np.pi / 12.0)

    # Noise depends on airline, festival volatility, and route popularity (less-popular -> noisier!)
    airline_std = np.array([AIRLINES[a]["std"] for a in chosen_airlines])
    fest_vol = np.array([FESTIVAL_PERIODS[f]["volatility"] for f in chosen_festivals])
    pop_vol = np.where(
        route_popularity == "Busy", 0.04, np.where(route_popularity == "Moderate", 0.08, 0.17)
    )
    total_std = np.sqrt(airline_std ** 2 + fest_vol ** 2 + pop_vol ** 2)
    noise = rng.normal(1.0, total_std)
    noise = np.clip(noise, 0.68, 1.65)

    fare = (
        base_fare
        * airline_mult
        * season_mult
        * fest_mult
        * slot_mult
        * days_mult
        * fest_last_min_interaction
        * stops_mult
        * cabin_mult
        * weekend_mult
        * demand_mult
        * intraday_wave
        * noise
    )
    fare = np.round(np.clip(fare, 1800, 45000), 2)

    df = pd.DataFrame(
        {
            "airline": chosen_airlines,
            "route": chosen_routes,
            "route_popularity": route_popularity,
            "distance_km": distance_km.astype(int),
            "days_left": days_left.astype(int),
            "season": chosen_seasons,
            "festival_period": chosen_festivals,
            "demand_index": np.round(demand_index, 3),
            "is_weekend": is_weekend.astype(int),
            "departure_slot": chosen_slots,
            "stops": stops,
            "cabin_class": cabin_class,
            "booking_snapshot_hour": snapshot_hour.astype(int),
            "fare_inr": fare,
        }
    )

    if inject_dirty:
        # Inject realistic missing values (~1.5% across selected columns)
        for col in ["airline", "demand_index", "departure_slot", "stops"]:
            mask = rng.random(len(df)) < 0.015
            df.loc[mask, col] = np.nan

        # Inject ~1% duplicate records
        dup_idx = rng.choice(df.index, size=int(0.01 * len(df)), replace=False)
        df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

        # Inject ~0.3% corrupted/outlier rows (negative days_left or extreme fare)
        bad_idx = rng.choice(df.index, size=int(0.003 * len(df)), replace=False)
        half = len(bad_idx) // 2
        df.loc[bad_idx[:half], "days_left"] = -1
        df.loc[bad_idx[half:], "fare_inr"] = 195000.0

        # Shuffle rows
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / "flight_fares_raw.csv"
    df = generate_flight_fare_dataset(n_samples=15000, seed=42, inject_dirty=True)
    df.to_csv(out_path, index=False)
    print(f"Generated raw dataset: {out_path} ({len(df)} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
