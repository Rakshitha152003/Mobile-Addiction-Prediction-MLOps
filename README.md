# 📱 Mobile Usage Addiction Prediction — Production MLOps Platform

An end-to-end, production-grade Machine Learning Operations (MLOps) system designed to predict and monitor smartphone addiction risk levels (`1.0` to `10.0`). Built with **DVC** pipeline orchestration, **MLflow** experiment tracking, **Optuna** hyperparameter optimization, multi-criteria champion governance, **Docker** containerization, automated **Pytest** validation, and **Kolmogorov-Smirnov (KS)** statistical data drift monitoring—deployed live on **Streamlit Community Cloud**.

🌐 **Live Application:** [Mobile Addiction MLOps Production System](https://mobile-addiction-prediction-mlops-mbc2flbdhxrykcku4dwyz4.streamlit.app/)

---

## 🚀 Key Performance Highlights

| Metric | Champion Value | Reference Target | Status |
| :--- | :--- | :--- | :--- |
| **Champion Model** | Gradient Boosting Regressor | Top Candidate | Selected |
| **Test $R^2$ Score** | `0.9959` (`99.59%`) | `> 0.85` | Exceptional |
| **Mean Absolute Error (MAE)** | `0.0483` | `< 0.20` | Exceptional |
| **Root Mean Squared Error (RMSE)** | `0.1051` | `< 0.30` | Exceptional |
| **Pearson Correlation** | `0.9980` | `> 0.90` | Exceptional |
| **Accuracy within ±1.0 point** | `100.0%` | `> 95%` | Perfect |
| **Overfitting Gap ($R^2_{\text{train}} - R^2_{\text{val}}$)** | `0.93 pp` | `< 5.0 pp` | Fully Generalized |
| **Batch Validation Predict Latency** | `88.98 ms` | `< 200 ms` | Production Ready |

---

## 🏗️ End-to-End MLOps Architecture

```text
Raw Dataset (6,000 rows, 22 cols)
   │
   ▼  [Stage 1: src/data_ingestion.py]
Ingested Snapshot ──► Schema & Bounds Validation [Stage 2: src/data_validation.py]
   │
   ▼  [Stage 3: src/data_preprocessing.py & src/feature_engineering.py]
Deduplicated Splits (5,968 rows: 4,774 Train / 1,194 Test) + 15 Engineered Features
   │
   ▼  [Stage 4: src/model_training.py + Optuna + MLflow]
Multi-Criteria Champion Selection (models/model.pkl & models/model.joblib)
   │
   ▼  [Stage 5: src/model_evaluation.py]
Metrics & Plots (reports/metrics.json, model_comparison.csv, model_selection.json)
   │
   ▼  [Serving & Monitoring: app/app.py + Docker + Streamlit Cloud]
Live Inference UI ──► Production Logs (data/monitoring/production_inferences.csv)
   │
   ▼  [src/monitor_drift.py]
Kolmogorov-Smirnov Drift Tests (α = 0.05) ──► Drift Reports & Retrain Gate (dvc repro)
```

---

## 🏆 Multi-Criteria Model Selection & Leaderboard

Candidate regressors are tuned with **Optuna** across cross-validation and evaluated under the automated governance policy recorded in `reports/model_selection.json`:

### Benchmark Leaderboard

| Model Candidate | Validation $R^2$ (%) | Training $R^2$ (%) | Overfitting Gap (pp) | Model Size (MB) | Train Time (s) | Predict Latency (ms) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gradient Boosting** | **99.05%** | **99.98%** | **0.93 pp** | **2.79 MB** | **11.21 s** | **88.98 ms** | 🏆 **CHAMPION** |
| **Random Forest** | 96.89% | 98.89% | 2.00 pp | 13.12 MB | 3.13 s | 3482.37 ms | Eligible Finalist |
| **Linear Regression** | 78.39% | 78.80% | 0.41 pp | 0.002 MB | 0.03 s | 86.95 ms | Eligible Baseline |
| **Decision Tree** | 88.66% | 94.98% | 6.31 pp | 0.06 MB | 0.01 s | 77.39 ms | `DISQUALIFIED_GAP` (> 5.0 pp) |

### Governance Selection Rules
1. **Overfitting Gap Filter:** The generalization gap ($R^2_{\text{train}} - R^2_{\text{val}}$) must be strictly `< 5.0` percentage points (`Decision Tree` at `6.31 pp` is automatically disqualified).
2. **Performance Tolerance:** Eligible candidates within `1.0 pp` of the highest validation $R^2$ qualify for cost-weighted selection.
3. **Multi-Objective Cost Tie-Breaker:** Finalists are ranked by normalized model size (`0.40`), training time (`0.30`), and prediction latency (`0.30`).

---

## 🧠 Behavioral Feature Engineering (`src/feature_engineering.py`)

Raw columns are transformed into domain-informed behavioral ratios and interaction terms, selecting **15 optimal numeric features** (`SELECTED_FEATURES`) alongside 7 core metrics (`daily_usage_hours`, `sleep_hours`, `exercise_hours`, `phone_checks_per_day`, `apps_used_daily`, `time_on_social_media`, `time_on_gaming`):

| Engineered Feature | Formulation | Behavioral Rationale |
| :--- | :--- | :--- |
| `weekend_minus_daily` | `weekend_usage_hours - daily_usage_hours` | Measures weekend loss of routine and binge screen-time surges. |
| `usage_per_check` | `daily_usage_hours / (phone_checks_per_day + 1.0)` | Distinguishes quick checks from prolonged uninterrupted sessions. |
| `checks_per_hour` | `phone_checks_per_day / (daily_usage_hours + 0.1)` | Quantifies compulsive phone-checking frequency per hour. |
| `social_gaming_total` | `time_on_social_media + time_on_gaming` | Captures combined high-dopamine leisure screen hours. |
| `leisure_share` | `social_gaming_total / (daily_usage_hours + 0.1)` | Share of total daily usage dedicated to entertainment. |
| `apps_x_usage` | `apps_used_daily * daily_usage_hours` | Multiplicative intensity of app-switching variety and duration. |
| `usage_sleep_ratio` | `daily_usage_hours / (sleep_hours + 0.1)` | Quantifies screen consumption relative to sleep duration. |
| `bedtime_share` | `screen_time_before_bed / (daily_usage_hours + 0.1)` | Proportion of total usage concentrated right before sleep. |

*(Additional diagnostic signals such as `productive_share`, `sleep_deficit`, `wellbeing_score`, and `usage_sq` are also computed inside `engineer_features()`.)*

---

## 🔬 Data Drift Monitoring (KS Statistical Testing)

Live production inference requests are logged to `data/monitoring/production_inferences.csv` and evaluated against the training baseline (`data/processed/X_train.csv`, 4,774 samples) in `src/monitor_drift.py` using the **two-sample Kolmogorov-Smirnov (KS) test**:

- **Feature-Level Drift Gate:** Flagged when `p_value < 0.05`.
- **Dataset-Level Drift Gate:** Flagged as `⚠️ DRIFT DETECTED` when `>= 33%` of monitored features exhibit drift (`>= 5` of `15` features); otherwise `✅ HEALTHY DISTRIBUTION`.
- **CLI Reporting & Webhook Alerts:** Running `python -m src.monitor_drift` generates:
  - `reports/drift_report.html` (visual report)
  - `reports/drift_alert.md` (CI/CD summary alert)
  - `reports/drift_report.json` (structured KS statistics and mean shifts)
  - Optional Slack/Discord webhook alerts when drift is detected.

---

## 🖥️ Streamlit Web Application (`app.py` / `app/app.py`)

The interactive production dashboard includes a live **MLOps Monitor** sidebar and **3 dedicated tabs**:

1. **🎯 Live Inference:** Interactive sliders across *Usage Patterns*, *Activity Breakdown*, and *Health & Wellbeing*. Computes all 15 behavioral features in real time, clamps predictions safely to `[1.0, 10.0]`, assigns risk badges (*Healthy / Low Risk*, *Moderate Usage Level*, *Severe Addiction Risk*), displays behavioral drivers, and logs each inference for monitoring. Also includes a **Streamlit Cloud auto-train fallback** if model artifacts are absent.
2. **📊 Model Lineage & Benchmark:** Displays the multi-criteria candidate leaderboard (`reports/model_comparison.csv`) and unseen test metrics (`Test R²`, `MAE`, `RMSE`, `Within ±1.0 pt Accuracy`).
3. **🔬 Data Drift Monitoring:** One-click synthetic production traffic generator (**Generate Sample Logs**), live KS hypothesis evaluation (**Run Drift Check**), per-feature `p-value` / `KS Statistic` / `Mean Shift` table, and a recent inference log inspector.

---

## 📂 Project Repository Structure

```text
Mobile_Addiction_Ml_lops/
├── app/
│   ├── __init__.py
│   └── app.py                          # Production 3-tab Streamlit UI (Docker entrypoint)
├── data/
│   ├── raw/
│   │   └── phone_addiction_dataset.csv # Raw dataset (6,000 rows, 22 columns)
│   ├── processed/                      # Cleaned data & engineered X_train/X_test splits
│   └── monitoring/
│       └── production_inferences.csv   # Live logged production inference records
├── models/
│   ├── model.pkl                       # Serialized Champion GradientBoosting model
│   ├── model.joblib                    # Joblib model artifact
│   └── preprocessor.joblib             # Preprocessing pipeline artifact
├── notebooks/
│   └── eda.ipynb                       # Exploratory Data Analysis notebook
├── reports/
│   ├── metrics.json                    # Unseen test & champion CV metrics
│   ├── model_comparison.csv            # Candidate benchmark table
│   ├── model_selection.json            # Multi-criteria selection audit metadata
│   ├── predictions.csv                 # Test predictions output
│   ├── validation_report.json          # Schema & target validation report
│   └── plots/                          # Actual vs predicted, residuals, feature importance
├── src/
│   ├── utils/                          # Parameter loading, logging & config helpers
│   ├── data_ingestion.py               # Stage 1: Raw data ingestion & validation
│   ├── data_validation.py              # Stage 2: Schema & [1.0, 10.0] target checks
│   ├── data_preprocessing.py           # Stage 3: Deduplication & train/test split
│   ├── feature_engineering.py          # Behavioral feature extraction (15 features)
│   ├── model_training.py               # Stage 4: Training & MLflow experiment logging
│   ├── model_evaluation.py             # Stage 5: Test evaluation, metrics & diagnostic plots
│   └── monitor_drift.py                # Two-sample KS drift engine, reports & alerts
├── tests/
│   ├── test_data.py                    # Dataset integrity & split consistency tests
│   ├── test_model.py                   # Pipeline structure, bounds & determinism tests
│   └── test_monitoring.py              # Inference logging & KS drift unit tests
├── app.py                              # Root Streamlit entrypoint (Streamlit Cloud)
├── config.py                           # Project paths & schema configuration
├── docker-compose.yml                  # Container service definition on port 8501
├── Dockerfile                          # Python 3.11-slim container with healthcheck
├── dvc.yaml                            # 5-stage reproducible DVC pipeline
├── dvc.lock                            # Immutable pipeline lockfile
├── params.yaml                         # Centralized pipeline parameters
├── pytest.ini                          # Pytest configuration
└── requirements.txt                    # Project & serving dependencies
```

---

## ⚡ Quick Start Guide

### 1. Local Setup
```bash
# Clone the repository
git clone https://github.com/Rakshitha152003/Mobile-Addiction-Prediction-MLOps.git
cd Mobile-Addiction-Prediction-MLOps

# Create and activate virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. Reproduce Pipeline & Feature Engineering
```bash
# Reproduce DVC pipeline stages
dvc repro

# View pipeline DAG & metrics
dvc dag
dvc metrics show

# Regenerate engineered 15-feature splits
python src/feature_engineering.py
```

### 3. Run Automated Tests (11 Passing Checks)
```bash
pytest -v
```

### 4. Launch Streamlit Locally
```bash
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 🐳 Docker Deployment

The application is containerized on `python:3.11-slim` with an integrated `/_stcore/health` check on port `8501`:

```bash
# Build the Docker image
docker build -t mobile-addiction-app:latest .

# Run the container
docker run -d -p 8501:8501 --name mobile_addiction_predictor mobile-addiction-app:latest

# Or launch with Docker Compose
docker-compose up -d --build

# Verify running status
docker ps
```

The containerized dashboard will be live at **[http://localhost:8501](http://localhost:8501)**.


---

## 👩‍💻 Author

**Madishetti Rakshitha**  
*CSE (AI & ML) — Data Science and Gen AI*  
- **GitHub:** [github.com/Rakshitha152003](https://github.com/Rakshitha152003)  
- **Project Repository:** [Mobile-Addiction-Prediction-MLOps](https://github.com/Rakshitha152003/Mobile-Addiction-Prediction-MLOps)  
- **Live App:** [Mobile Addiction MLOps Production System](https://mobile-addiction-prediction-mlops-mbc2flbdhxrykcku4dwyz4.streamlit.app/)
