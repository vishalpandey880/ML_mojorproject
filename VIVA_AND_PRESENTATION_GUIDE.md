# Viva & Presentation Guide: Flight Fare Predictor (Case Study 7)

**Student Name:** Vishal Pandey  
**Roll No:** 150096725178  
**Project:** Flight Fare Predictor (Regression for a Travel Booking Site)  

---

## Part 1: How to Explain This Project in Front of Your Teacher (Step-by-Step Script)

### 1. 30-Second Opening (The Elevator Pitch)
> "Good morning/afternoon Sir/Ma'am. My project is **Case Study 7: Flight Fare Predictor**. The goal is to help a travel booking website estimate future flight ticket prices and advise users whether to **Buy Now** or **Wait**, while honestly communicating price uncertainty. Because flight fares jump non-linearly close to departure and spike unpredictably during festivals, I compared 5 regression models, added Quantile Regression (`P10–P90`) for uncertainty bands, and built both a Jupyter Notebook (`notebooks/Flight_Fare_Predictor.ipynb`) and an interactive Streamlit dashboard (`app/dashboard.py`)."

---

### 2. Step-by-Step Walkthrough (2–3 Minutes)

#### Step A: Data & Features (`src/data_generator.py` & `src/preprocessing.py`)
- Explain what features drive flight prices:
  - **Route & Popularity**: 14 Indian domestic routes grouped into `Busy` (e.g., `DEL-BOM`, `BOM-BLR`), `Moderate` (e.g., `DEL-GOI`), and `Less-Popular` (e.g., `GAU-IXB`, `TRV-BBI`).
  - **Time & Urgency**: `days_left` (1 to 60 days) and `booking_snapshot_hour` (captures intraday price changes).
  - **Seasonality & Festivals**: `season` (`Winter`, `Summer`, `Monsoon`, `Post-Monsoon`) and `festival_period` (`Diwali`, `Holi`, `Durga_Puja`, `Christmas_NewYear`, `Eid`).
  - **Flight Attributes**: `airline`, `demand_index`, `stops`, `cabin_class`, `departure_slot`, `is_weekend`.
- Explain how you cleaned the raw data (`15,150` rows → `14,955` clean rows):
  - Removed `150` exact duplicate rows and `45` invalid outlier rows.
  - Imputed `849` missing values (`0` remaining) using median (grouped by route popularity) for numeric columns and mode for categorical columns.
  - Engineered domain features: `is_festival`, `exp_urgency = exp(-days_left / 5.0)`, and `is_last_week` (`days_left <= 7`).

#### Step B: Why Linear Regression Underfits & Model Comparison (`src/train.py`)
- Point to **Figure 2 (`fig2_linear_vs_nonlinear.png`)** or the Notebook plot:
  - *"A straight line (Linear Regression) assumes ticket prices increase by a fixed rupee amount each day. In reality, fares dip slightly around 22–35 days before departure and then surge exponentially in the final 7–10 days. That is why Linear Regression only gets **R² = 0.8059** (RMSE = ₹1,398), whereas **Polynomial Ridge (degree=2)** captures the curvature and interactions, improving to **R² = 0.8720** (RMSE = ₹1,135, MAE = ₹769)."*
- Mention the 5 models you compared on the stratified 80/20 split (`11,964` train / `2,991` test):
  1. **Polynomial Ridge (deg=2)** — Best (`MAE ₹769.24`, `RMSE ₹1,135.43`, `R² 0.8720`)
  2. **HistGradientBoosting** (`MAE ₹782.46`, `RMSE ₹1,178.84`, `R² 0.8620`)
  3. **Gradient Boosting** (`MAE ₹779.10`, `RMSE ₹1,191.36`, `R² 0.8591`)
  4. **Random Forest** (`MAE ₹875.15`, `RMSE ₹1,324.36`, `R² 0.8259`)
  5. **Linear Regression** (`MAE ₹938.41`, `RMSE ₹1,398.13`, `R² 0.8059`)

#### Step C: The 4 Key Case Study Outcomes (What Teachers Specifically Look For!)
1. **Why past fares may not predict festival-season fares:**
   - Festivals like Diwali and Durga Puja cause sudden, non-stationary demand shocks and early seat sell-outs. In my test results, Normal periods had `MAE = ₹574.31` (`R² = 0.8784`), whereas Festival periods had `MAE = ₹1,451.05` (`R² = 0.7851`)—more than **2.5× higher error**.
2. **Why a straight line underfits:**
   - Fares have a non-linear exponential surge near departure (`days_left <= 7`) and multiplicative interactions (e.g., Festival × Last-Minute × Cabin Class). Linear Regression misses this curve (`R² = 0.8059` vs `0.8720`).
3. **Comparing errors for Busy vs. Less-Popular routes:**
   - Busy routes (`DEL-BOM`, `BOM-BLR`) have dense historical data and stable competition → `MAE = ₹710.70`, `R² = 0.8794`.
   - Less-Popular routes (`GAU-IXB`, `TRV-BBI`) have sparser flights and higher relative seat-inventory volatility → `MAE = ₹990.36`, `R² = 0.8187`.
4. **How uncertainty is communicated honestly to users:**
   - Instead of showing one fixed price and promising savings, I trained two **Quantile Gradient Boosting** models (`alpha = 0.10` and `0.90`) to show an **80% Prediction Interval (`P10–P90`)** (empirical test coverage: `75.99%`), a **Confidence Badge** (`High`, `Moderate`, or `Low`—automatically lowered during festivals or on rare routes), and an explicit disclaimer that airlines update fares dynamically.

#### Step D: Live Demo (`notebooks/Flight_Fare_Predictor.ipynb` & `app/dashboard.py`)
- Show the **Jupyter Notebook** (`notebooks/Flight_Fare_Predictor.ipynb`) if your teacher asks for code/analysis cell by cell.
- Show the **Streamlit Dashboard** (`streamlit run app/dashboard.py`):
  - **Scenario 1 (Early Search, 45 days left, Normal)**: Show the Fare Trend graph with the shaded 80% uncertainty band and optimal window marker.
  - **Scenario 2 (Urgent Search, 5 days left, Diwali)**: Switch `days_left` to `5` and `Festival Period` to `Diwali`—show how the recommendation switches to **BUY NOW**, Confidence drops to **Low**, and the uncertainty note warns about non-stationary festival spikes.

---

## Part 2: Complete List of Topics Used in This Project

If your teacher asks *"Which Machine Learning, Statistics, and Software Engineering concepts did you use?"*, use this checklist:

| Category | Topic / Concept | Where It Is Used in This Project |
| :--- | :--- | :--- |
| **1. Data Engineering & EDA** | Synthetic Data Modeling & Domain Simulation | `src/data_generator.py` (exponential surge, festival shocks, route tiers) |
| | Data Cleaning (Deduplication & Outlier Removal) | `src/preprocessing.py` (`drop_duplicates`, valid `days_left` & `fare_inr` bounds) |
| | Missing Value Imputation | `SimpleImputer` (median grouped by route popularity for numeric; mode for categorical) |
| | Feature Engineering | `is_festival`, `exp_urgency = exp(-days_left / 5.0)`, `is_last_week` |
| | Feature Scaling & Encoding | `StandardScaler` for numeric features; `OneHotEncoder(handle_unknown="ignore")` for categoricals |
| | Unified ML Pipelines | `sklearn.pipeline.Pipeline` + `ColumnTransformer` (prevents data leakage!) |
| **2. Supervised ML (Regression)** | Linear Regression (OLS) | Baseline model demonstrating underfitting on non-linear curves |
| | Polynomial Feature Expansion & Ridge Regression (L2 Regularization) | `PolynomialFeatures(degree=2)` + `Ridge(alpha=25.0)` — best overall model |
| | Bagging Ensemble | `RandomForestRegressor` (reduces variance via bootstrapped decision trees) |
| | Gradient Boosting & Histogram-Based Boosting | `GradientBoostingRegressor` & `HistGradientBoostingRegressor` |
| | Stratified Train-Test Splitting | `train_test_split(..., stratify=df["route_popularity"])` (80/20 split) |
| **3. Model Evaluation & Metrics** | Regression Error Metrics | **MAE** (average ₹ error), **RMSE** (penalizes large errors), **R²** (variance explained), **MAPE** (%) |
| | Subgroup / Sliced Evaluation | Evaluating Busy vs. Moderate vs. Less-Popular routes and Normal vs. Festival periods |
| | Decision Quality Metrics | Decision Accuracy (`69.0%`), Average Regret (`₹124.83`), Average Savings (`₹31.62`) |
| **4. Uncertainty & Decision Theory** | Quantile Regression (Pinball Loss) | `GradientBoostingRegressor(loss="quantile", alpha=0.10 / 0.90)` for 80% prediction intervals |
| | Empirical Interval Coverage | Checking how often true test fares fall inside `[P10, P90]` (`75.99%`) |
| | Risk-Aware Recommendation Logic | `src/recommender.py` balancing expected future savings vs. last-minute surge risk |
| **5. Visualization, UI & Testing** | Static Analytical Plotting | `matplotlib` & `seaborn` (`src/generate_visuals.py` → 6 figures) |
| | Interactive Web Dashboard | `streamlit` & `plotly` (`app/dashboard.py`) |
| | Model Persistence | `joblib` (saving `.joblib` pipelines & `model_metrics.json`) |
| | Automated Software Testing | `pytest` (`tests/test_pipeline.py` — 3 automated unit/integration tests) |
| | Automated PDF Reporting | `reportlab` (`reports/generate_report.py` → `Flight_Fare_Predictor_Report.pdf`) |

---

## Part 3: Likely Viva Questions & Crisp Answers

1. **Q: Why did you use `ColumnTransformer` and `Pipeline` instead of encoding the whole dataset before splitting?**  
   **A:** Fitting `StandardScaler` and `OneHotEncoder` inside a `Pipeline` after `train_test_split` prevents **data leakage**—test-set statistics never leak into training, and the exact same transformations are guaranteed during live dashboard inference.

2. **Q: Why did Polynomial Ridge (degree=2) beat Random Forest and Gradient Boosting slightly here?**  
   **A:** Flight fares are driven by smooth multiplicative interactions (e.g., `base_fare × season × airline × exp_urgency`). A degree-2 polynomial with L2 regularization (`Ridge`) models smooth quadratic curves and pairwise feature interactions directly, whereas tree models approximate smooth curves with step functions.

3. **Q: Why is RMSE always higher than MAE?**  
   **A:** RMSE squares errors before averaging, so large errors (such as sudden festival fare spikes) are penalized more heavily than in MAE.

4. **Q: How do you avoid misleading users with your "Buy Now or Wait" advice?**  
   **A:** We never guarantee future prices. We show an 80% prediction interval (`P10–P90`), downgrade confidence to `Low` during festivals or on rarely flown routes, and display an explicit disclaimer that airlines update fares dynamically.

5. **Q: How do I run the project during the demo?**  
   - **Notebook:** `jupyter notebook notebooks/Flight_Fare_Predictor.ipynb`  
   - **Dashboard:** `streamlit run app/dashboard.py`  
   - **Tests:** `pytest -v`  
