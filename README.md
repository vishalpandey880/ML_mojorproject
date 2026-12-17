# Case Study 7: Flight Fare Predictor (Regression for a Travel Booking Site)

**Submitted by:** Vishal Pandey  
**Roll No:** 150096725178  

---

## Project Overview

The **Flight Fare Predictor** is an end-to-end Machine Learning and Regression system built for a travel booking platform. It estimates flight ticket prices across a 1-to-60 day booking horizon, captures sharp non-linear fare surges near departure, compares prediction errors across busy vs. less-popular routes and festival periods, and advises travelers whether to **Buy Now** or **Wait**—while communicating prediction uncertainty honestly through 80% quantile intervals (`P10–P90`).

---

## Key Features

- **Realistic Flight Fare Dataset & Cleaning Pipeline (`src/data_generator.py`, `src/preprocessing.py`)**:
  - Covers 14 Indian domestic routes across 3 popularity tiers (`Busy`, `Moderate`, `Less-Popular`), 6 airlines, 4 seasons, and 5 festival periods (`Diwali`, `Holi`, `Durga_Puja`, `Christmas_NewYear`, `Eid`).
  - Handles duplicates, invalid bounds/outliers, missing value imputation, and domain feature engineering (`exp_urgency`, `is_festival`, `is_last_week`).
- **Multi-Model Regression & Quantile Uncertainty (`src/train.py`)**:
  - Trains and compares **Linear Regression** (baseline demonstrating underfitting), **Polynomial Ridge (degree=2)**, **Random Forest**, **Gradient Boosting**, and **HistGradientBoosting**.
  - Evaluates **MAE**, **RMSE**, **R²**, and **MAPE**, plus breakdowns by **Busy vs. Moderate vs. Less-Popular** routes and **Normal vs. Festival** periods.
  - Trains **Quantile Gradient Boosting (`P10` & `P90`)** to produce calibrated 80% prediction intervals.
- **Buy Now or Wait Advisory Engine (`src/recommender.py`)**:
  - Simulates the projected fare trajectory from the current `days_left` down to 1 day before departure.
  - Advises **BUY NOW** or **WAIT** with expected savings, optimal booking window, confidence badge (`High` / `Moderate` / `Low`), and a clear non-guaranteeing uncertainty disclosure.
- **Interactive Streamlit Dashboard (`app/dashboard.py`)**:
  - Live fare prediction, interactive Plotly fare-trend chart with `BUY NOW` / `WAIT` zones and shaded 80% uncertainty envelope, model comparison, route-tier error analysis, and festival spike insights.
- **Automated Analytical Figures & PDF Report (`src/generate_visuals.py`, `reports/generate_report.py`)**:
  - Generates 6 high-resolution analytical figures and compiles a complete project report at `reports/Flight_Fare_Predictor_Report.pdf`.

---

## Project Folder Structure

```text
AI_majorproject/
├── Instruction.png
├── README.md
├── requirements.txt
├── app/
│   └── dashboard.py                 # Interactive Streamlit dashboard
├── data/
│   ├── raw/
│   │   └── flight_fares_raw.csv     # Raw dataset (15,150 rows with realistic noise/missingness)
│   └── processed/
│       └── flight_fares_clean.csv   # Cleaned & feature-engineered dataset
├── models/
│   ├── best_fare_model.joblib       # Best regression pipeline
│   ├── linear_baseline_model.joblib # Linear baseline pipeline
│   ├── quantile_low_model.joblib    # 10th percentile (P10) model
│   ├── quantile_high_model.joblib   # 90th percentile (P90) model
│   └── model_metrics.json           # Evaluation metrics & audit summary
├── notebooks/
│   └── Flight_Fare_Predictor.ipynb  # Complete interactive Jupyter Notebook workflow
├── reports/
│   ├── figures/                     # High-resolution analytical charts
│   ├── generate_report.py           # ReportLab PDF generator
│   └── Flight_Fare_Predictor_Report.pdf
├── screenshots/                     # Genuine screenshots of the running dashboard & CLI
├── src/
│   ├── __init__.py
│   ├── data_generator.py            # Reproducible flight fare dataset generator
│   ├── preprocessing.py             # Cleaning, imputation & feature engineering
│   ├── train.py                     # Model training, comparison & quantile models
│   ├── recommender.py               # Buy Now / Wait engine with uncertainty
│   └── generate_visuals.py          # Analytical chart generator
└── tests/
    └── test_pipeline.py             # Automated pytest verification suite
```

---

## Technologies & Dependencies

- **Language:** Python 3.10+ (tested on Python 3.13)
- **ML & Data:** `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Visualization & UI:** `streamlit`, `plotly`, `matplotlib`, `seaborn`
- **Reporting & Testing:** `reportlab`, `pytest`

---

## Installation Instructions (Fresh Setup)

1. Navigate to the project directory:
   ```bash
   cd AI_majorproject
   ```
2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install all required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Execution Instructions

Run the complete pipeline step by step:

1. **Generate Raw Dataset** (optional—raw dataset is already included, or regenerate reproducibly):
   ```bash
   python -m src.data_generator
   ```
2. **Preprocess & Clean Data**:
   ```bash
   python -m src.preprocessing
   ```
3. **Train Models & Evaluate**:
   ```bash
   python -m src.train
   ```
4. **Generate Analytical Figures**:
   ```bash
   python -m src.generate_visuals
   ```
5. **Run Automated Tests**:
   ```bash
   pytest -v
   ```
6. **Launch Interactive Dashboard**:
   ```bash
   streamlit run app/dashboard.py
   ```
   Then open `http://localhost:8501` in your browser.
7. **Regenerate PDF Report**:
   ```bash
   python reports/generate_report.py
   ```
8. **Open Jupyter Notebook**:
   ```bash
   jupyter notebook notebooks/Flight_Fare_Predictor.ipynb
   ```
