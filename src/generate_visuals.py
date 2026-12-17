"""Generate publication-quality analytical charts for the dashboard and PDF report."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.recommender import build_query_dataframe, recommend_buy_or_wait

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
PALETTE = {
    "primary": "#1E3A8A",
    "secondary": "#0EA5E9",
    "accent": "#F59E0B",
    "danger": "#DC2626",
    "success": "#059669",
    "muted": "#64748B",
}


def generate_all_figures() -> list[Path]:
    project_root = Path(__file__).resolve().parent.parent
    fig_dir = project_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        project_root / "data" / "processed" / "flight_fares_clean.csv",
        keep_default_na=False,
        na_values=["", "NA", "NaN", "null"],
    )
    best_model = joblib.load(project_root / "models" / "best_fare_model.joblib")
    linear_model = joblib.load(project_root / "models" / "linear_baseline_model.joblib")
    low_model = joblib.load(project_root / "models" / "quantile_low_model.joblib")
    high_model = joblib.load(project_root / "models" / "quantile_high_model.joblib")
    with open(project_root / "models" / "model_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    saved_paths: list[Path] = []

    # ------------------------------------------------------------------
    # Figure 1: Fare Trend vs Days Left with Buy Now / Wait Indicator
    # ------------------------------------------------------------------
    sample_params = {
        "airline": "IndiGo",
        "route": "DEL-BOM",
        "days_left": 45,
        "season": "Winter",
        "festival_period": "None",
        "demand_index": 0.62,
        "is_weekend": 0,
        "departure_slot": "Morning",
        "stops": "Non-stop",
        "cabin_class": "Economy",
        "booking_snapshot_hour": 10,
    }
    rec = recommend_buy_or_wait(sample_params, best_model, low_model, high_model)
    traj = rec.trajectory.sort_values("days_left", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=180)
    ax.axvspan(45, rec.best_future_day, color="#DCFCE7", alpha=0.55, label="WAIT Window (Projected Dip)")
    ax.axvspan(rec.best_future_day, 1, color="#FEE2E2", alpha=0.50, label="BUY NOW Zone (Surge Risk)")
    ax.fill_between(
        traj["days_left"],
        traj["lower_p10"],
        traj["upper_p90"],
        color=PALETTE["secondary"],
        alpha=0.20,
        label="80% Prediction Interval (P10-P90)",
    )
    ax.plot(
        traj["days_left"],
        traj["predicted_fare"],
        color=PALETTE["primary"],
        linewidth=2.8,
        label="Predicted Fare (Best Model)",
    )
    ax.scatter(
        [rec.best_future_day],
        [rec.min_future_fare],
        color=PALETTE["success"],
        s=95,
        zorder=5,
        label=f"Optimal Window (~{rec.best_future_day}d: INR {rec.min_future_fare:,.0f})",
    )
    ax.axvline(rec.best_future_day, color=PALETTE["success"], linestyle="--", linewidth=1.4)
    ax.invert_xaxis()
    ax.set_title("Fare Trend vs. Days Left Before Departure (DEL-BOM, IndiGo, Winter)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Days Left Before Departure (Approaching Departure ->)")
    ax.set_ylabel("Predicted Fare (INR)")
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()
    p1 = fig_dir / "fig1_fare_trend_buy_wait.png"
    fig.savefig(p1)
    plt.close(fig)
    saved_paths.append(p1)

    # ------------------------------------------------------------------
    # Figure 2: Linear Regression Underfitting vs Non-Linear Model
    # ------------------------------------------------------------------
    sub = df[
        (df["route"] == "DEL-BOM")
        & (df["airline"] == "IndiGo")
        & (df["cabin_class"] == "Economy")
        & (df["festival_period"] == "None")
    ].copy()
    days_grid = list(range(60, 0, -1))
    grid_df = build_query_dataframe(sample_params, days_grid)
    lin_curve = linear_model.predict(grid_df)
    nl_curve = best_model.predict(grid_df)

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=180)
    ax.scatter(
        sub["days_left"],
        sub["fare_inr"],
        alpha=0.28,
        s=22,
        color=PALETTE["muted"],
        label="Observed Historical Fares",
    )
    ax.plot(days_grid, lin_curve, color=PALETTE["danger"], linestyle="--", linewidth=2.5, label="Linear Regression (Underfits Surge)")
    ax.plot(days_grid, nl_curve, color=PALETTE["primary"], linewidth=2.8, label=f"{metrics['best_model']} (Captures Non-Linearity)")
    ax.invert_xaxis()
    ax.set_title("Why a Straight Line Underfits: Linear vs. Non-Linear Fare Curve", fontsize=13, fontweight="bold")
    ax.set_xlabel("Days Left Before Departure")
    ax.set_ylabel("Fare (INR)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p2 = fig_dir / "fig2_linear_vs_nonlinear.png"
    fig.savefig(p2)
    plt.close(fig)
    saved_paths.append(p2)

    # ------------------------------------------------------------------
    # Figure 3: Model Comparison (MAE, RMSE, R2)
    # ------------------------------------------------------------------
    model_names = list(metrics["models"].keys())
    maes = [metrics["models"][m]["overall"]["mae"] for m in model_names]
    rmses = [metrics["models"][m]["overall"]["rmse"] for m in model_names]
    r2s = [metrics["models"][m]["overall"]["r2"] for m in model_names]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=180)
    short_names = [m.replace(" (deg=2)", "\n(deg=2)").replace("HistGradientBoosting", "HistGB") for m in model_names]

    axes[0].barh(short_names, maes, color=PALETTE["secondary"])
    axes[0].set_title("MAE (INR) - Lower is Better", fontweight="bold")
    axes[0].invert_yaxis()
    for i, v in enumerate(maes):
        axes[0].text(v + 15, i, f"{v:.0f}", va="center", fontsize=9)

    axes[1].barh(short_names, rmses, color=PALETTE["primary"])
    axes[1].set_title("RMSE (INR) - Lower is Better", fontweight="bold")
    axes[1].invert_yaxis()
    for i, v in enumerate(rmses):
        axes[1].text(v + 20, i, f"{v:.0f}", va="center", fontsize=9)

    axes[2].barh(short_names, r2s, color=PALETTE["success"])
    axes[2].set_title("R-Squared - Higher is Better", fontweight="bold")
    axes[2].set_xlim(0, 1.05)
    axes[2].invert_yaxis()
    for i, v in enumerate(r2s):
        axes[2].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=9)

    fig.suptitle("Regression Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    p3 = fig_dir / "fig3_model_comparison.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p3)

    # ------------------------------------------------------------------
    # Figure 4: Busy vs Moderate vs Less-Popular Routes Error Comparison
    # ------------------------------------------------------------------
    best_pop = metrics["models"][metrics["best_model"]]["by_route_popularity"]
    pops = ["Busy", "Moderate", "Less-Popular"]
    pop_mae = [best_pop[p]["mae"] for p in pops]
    pop_rmse = [best_pop[p]["rmse"] for p in pops]
    pop_r2 = [best_pop[p]["r2"] for p in pops]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=180)
    x = np.arange(len(pops))
    w = 0.36
    ax1.bar(x - w / 2, pop_mae, width=w, label="MAE (INR)", color=PALETTE["secondary"])
    ax1.bar(x + w / 2, pop_rmse, width=w, label="RMSE (INR)", color=PALETTE["primary"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(pops)
    ax1.set_ylabel("Error (INR)")
    ax1.set_title(f"Prediction Error by Route Popularity ({metrics['best_model']})", fontweight="bold")
    ax1.legend()
    for i in range(len(pops)):
        ax1.text(x[i] - w / 2, pop_mae[i] + 20, f"{pop_mae[i]:.0f}", ha="center", fontsize=9)
        ax1.text(x[i] + w / 2, pop_rmse[i] + 20, f"{pop_rmse[i]:.0f}", ha="center", fontsize=9)

    colors_r2 = [PALETTE["success"], PALETTE["accent"], PALETTE["danger"]]
    ax2.bar(pops, pop_r2, color=colors_r2, width=0.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("R-Squared")
    ax2.set_title("Model Fit (R2) Drops on Rarely Flown Routes", fontweight="bold")
    for i, v in enumerate(pop_r2):
        ax2.text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

    fig.tight_layout()
    p4 = fig_dir / "fig4_busy_vs_rare_routes.png"
    fig.savefig(p4)
    plt.close(fig)
    saved_paths.append(p4)

    # ------------------------------------------------------------------
    # Figure 5: Festival Spike & Structural Shift Analysis
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=180)
    econ = df[df["cabin_class"] == "Economy"].copy()
    order = ["None", "Eid", "Holi", "Durga_Puja", "Christmas_NewYear", "Diwali"]
    sns.boxplot(data=econ, x="festival_period", y="fare_inr", order=order, ax=ax1, palette="Set2", hue="festival_period", legend=False)
    ax1.set_title("Economy Fare Distribution: Normal vs. Festival Periods", fontweight="bold")
    ax1.set_xlabel("Festival Period")
    ax1.set_ylabel("Fare (INR)")
    ax1.tick_params(axis="x", rotation=22)

    fest_stats = metrics["models"][metrics["best_model"]]["by_festival"]
    cats = ["Normal", "Festival"]
    f_mae = [fest_stats[c]["mae"] for c in cats]
    f_rmse = [fest_stats[c]["rmse"] for c in cats]
    xf = np.arange(len(cats))
    ax2.bar(xf - 0.18, f_mae, width=0.35, label="MAE (INR)", color=PALETTE["accent"])
    ax2.bar(xf + 0.18, f_rmse, width=0.35, label="RMSE (INR)", color=PALETTE["danger"])
    ax2.set_xticks(xf)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Prediction Error (INR)")
    ax2.set_title("Higher Prediction Error During Festival Spikes", fontweight="bold")
    ax2.legend()
    for i in range(2):
        ax2.text(xf[i] - 0.18, f_mae[i] + 20, f"{f_mae[i]:.0f}", ha="center", fontsize=9)
        ax2.text(xf[i] + 0.18, f_rmse[i] + 20, f"{f_rmse[i]:.0f}", ha="center", fontsize=9)

    fig.tight_layout()
    p5 = fig_dir / "fig5_festival_spike_analysis.png"
    fig.savefig(p5)
    plt.close(fig)
    saved_paths.append(p5)

    # ------------------------------------------------------------------
    # Figure 6: Top Feature Importances
    # ------------------------------------------------------------------
    top_feats = metrics["top_features"][:12]
    feat_df = pd.DataFrame(top_feats)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=180)
    ax.barh(feat_df["feature"], feat_df["importance"], color=PALETTE["primary"])
    ax.invert_yaxis()
    ax.set_title("Top 12 Predictive Features (Gradient Boosting Importance)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Importance")
    fig.tight_layout()
    p6 = fig_dir / "fig6_feature_importance.png"
    fig.savefig(p6)
    plt.close(fig)
    saved_paths.append(p6)

    print(f"Generated {len(saved_paths)} analytical figures in {fig_dir}")
    return saved_paths


if __name__ == "__main__":
    generate_all_figures()
