
# 🌍 Air Quality Intelligence System V2.0

### End-to-End Data Science, Machine Learning & MLOps Project

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-blue)
![Neon](https://img.shields.io/badge/Neon-Cloud-green)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-Automation-blue)
![Version](https://img.shields.io/badge/Version-2.0-purple)

## 🚀 Live Demonstrations

| Application | Link |
|---|---|
| Streamlit Dashboard V1 | [Open Dashboard](https://air-quality-intelligence-system.streamlit.app) |
| Streamlit Dashboard V2 | [Open Dashboard V2](https://air-quality-intelligence-v2.streamlit.app) |
| FastAPI REST API | [Open API](https://air-quality-intelligence-api-v2.onrender.com) |
| Swagger Documentation | [API Docs](https://air-quality-intelligence-api-v2.onrender.com/docs) |
| GitHub Actions | [Pipeline Status](https://github.com/mohdaman0143/Air-Quality-Intelligence-System/actions) |

## 📌 Project Overview

The Air Quality Intelligence System is an end-to-end
data science and machine learning project designed
to analyze air pollution patterns and forecast
next-day PM2.5 concentrations across selected
Indian cities.

Version 2.0 extends the original system with weather
integration, advanced feature engineering, model
optimization, cloud database integration, REST APIs,
automated pipelines, and model monitoring.

The system predicts PM2.5 concentrations in µg/m³,
rather than the official Air Quality Index (AQI).

## 🎯 Project Objectives

- Analyze historical air pollution trends.
- Identify seasonal and geographical patterns.
- Integrate pollution and meteorological data.
- Forecast next-day PM2.5 concentrations.
- Compare machine learning models with a baseline.
- Optimize model hyperparameters.
- Detect feature distribution drift.
- Automate prediction and monitoring pipelines.
- Provide cloud-based dashboards and REST APIs.

## 🏙️ Cities Covered

- Delhi
- Agra
- Jaipur
- Lucknow
- Mathura

## ✨ Key Features

### Data Analytics

- Historical pollution analysis
- City-wise pollution comparison
- Seasonal pollution trends
- Monitoring station visualization
- Interactive analytical charts

### Machine Learning

- Next-day PM2.5 forecasting
- Advanced feature engineering
- Lag and rolling-window features
- Weather-based features
- Hyperparameter optimization
- Walk-forward cross-validation
- Persistence baseline comparison

### MLOps

- Automated prediction pipeline
- Model performance monitoring
- Data drift detection
- Data freshness monitoring
- Pipeline execution logging
- GitHub Actions integration

### Cloud Deployment

- Neon Cloud PostgreSQL
- Streamlit Community Cloud
- FastAPI REST API
- Render Cloud deployment

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[OpenAQ Pollution Data] --> C[Data Collection]
    B[Weather Data] --> C
    C --> D[Data Cleaning and Preprocessing]
    D --> E[Exploratory Data Analysis]
    D --> F[Advanced Feature Engineering]
    F --> G[Machine Learning Models]
    G --> H[Hyperparameter Optimization]
    H --> I[Model Evaluation]
    I --> J[PM2.5 Prediction]
    J --> K[Model Monitoring and Data Drift]
    J --> L[(Neon Cloud PostgreSQL)]
    K --> L
    L --> M[Streamlit Dashboard V2]
    L --> N[FastAPI REST API]
    O[GitHub Actions] -. Pipeline Automation .-> F
    O -. Cloud Upload .-> L
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Plotly |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Optimization | Optuna |
| Model Serialization | Joblib |
| Database | PostgreSQL, Neon Cloud |
| Database Connectivity | SQLAlchemy, Psycopg |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Automation | GitHub Actions |
| Deployment | Render, Streamlit Cloud |
| Version Control | Git, GitHub |
| Development | Visual Studio Code |

## 📊 Data Sources

### Air Pollution Data

Historical PM2.5 observations are collected using
the OpenAQ API.

- Monitoring station information
- Daily PM2.5 concentrations
- City and station identifiers
- Historical observation dates

Source: https://openaq.org/

### Weather Data

Meteorological observations are integrated with
historical pollution measurements to support
weather-aware forecasting.

## ⚙️ Feature Engineering

The feature engineering pipeline incorporates:

- Historical PM2.5 lag features
- Rolling averages
- Rolling standard deviations
- Rolling minimum and maximum values
- Calendar-based features
- Seasonal features
- Station and city information
- Meteorological features

The prediction target represents PM2.5 concentration
on the next calendar day.

## 🤖 Machine Learning Performance

### Final Test Dataset Results

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Persistence Baseline | 15.2722 | 574.8844 | 23.9767 | 0.8506 |
| Original Model (Refitted) | 17.9491 | 763.2758 | 27.6274 | 0.8012 |
| Optimized Model | 17.1841 | 677.3599 | 26.0261 | 0.8236 |

### Walk-Forward Cross-Validation

| Model | CV RMSE |
|---|---:|
| Persistence Baseline | 33.4723 |
| Original Model | 33.8800 |
| Optimized Model | 33.4126 |

### Key Findings

- The optimized model reduced test RMSE by
  approximately 5.80% compared with the refitted
  original model.
- The optimized model achieved an R² score of 0.8236.
- The optimized model achieved the lowest
  walk-forward cross-validation RMSE.
- The persistence baseline remained the strongest
  performer on the final test dataset.
- Model selection should consider baseline
  performance and temporal generalization.

R² is a regression evaluation metric and should
not be interpreted as classification accuracy.

## 📈 Model Monitoring and Data Drift

The monitoring system evaluates feature stability,
model performance, and data freshness.

### Monitoring Snapshot — December 20, 2026

| Monitoring Metric | Result |
|---|---:|
| Total Features | 24 |
| Stable Features | 5 |
| Moderate Drift Features | 1 |
| Significant Drift Features | 18 |
| Insufficient Data Features | 0 |
| Model RMSE | 39.0895 |
| Baseline RMSE | 34.5612 |
| Latest Observation | 2026-11-30 |
| Data Age at Monitoring Time | 20 days |
| Monitoring Status | Review Required |

Significant feature drift indicates that the
current data distribution requires further review.

The monitoring results highlight the importance
of fresh observations, baseline comparisons,
and periodic model reassessment.

These monitoring metrics are reported separately
from final test metrics and do not establish
prospective live forecasting accuracy.

## ☁️ Cloud Database Architecture

Neon Cloud PostgreSQL provides centralized storage
for pollution observations, predictions, model
performance, and monitoring reports.

Core database tables include:

- monitoring_stations
- daily_measurements
- weather_history
- pollution_weather
- ml_features
- pm25_predictions
- model_performance
- pipeline_logs

## 🔌 REST API Endpoints

Base URL:

https://air-quality-intelligence-api-v2.onrender.com

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Database health check |
| GET | `/cities` | Available cities |
| GET | `/stations` | Monitoring stations |
| GET | `/pollution` | Pollution observations |
| GET | `/predictions` | Stored PM2.5 forecasts |
| GET | `/model-performance` | Model metrics |
| GET | `/summary` | City-level summaries |
| GET | `/data-drift` | Feature drift reports |
| GET | `/model-monitoring` | Monitoring results |
| GET | `/monitoring-summary` | Monitoring summary |
| GET | `/docs` | Swagger documentation |

### Example API Request

```bash
curl "https://air-quality-intelligence-api-v2.onrender.com/predictions?city=Delhi"
```

The API serves stored cloud predictions and
analytical results.

## 🔄 Automated MLOps Pipeline

The automated pipeline includes:

1. Advanced feature engineering
2. Optimized PM2.5 prediction
3. Model monitoring and data drift detection
4. Cloud database connection
5. Cloud database migration
6. Cloud monitoring upload

### GitHub Actions

The workflow supports manual execution and is
configured for daily scheduling at 07:00 AM IST.

A successful manual cloud workflow execution
has been demonstrated.

Scheduled execution and continuous fresh-data
collection require ongoing verification.

## 📂 Project Structure

```text
Air-Quality-Intelligence-System/
│
├── .github/
│   └── workflows/
│       └── air_quality_pipeline.yml
│
├── .streamlit/
│   └── config.toml
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── app/
│   ├── streamlit_app.py
│   └── streamlit_app_v2.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── reports/
├── screenshots/
├── sql/
│
├── src/
│   ├── collect_history.py
│   ├── collect_weather.py
│   ├── clean_data.py
│   ├── merge_weather.py
│   ├── eda.py
│   ├── features.py
│   ├── features_v2.py
│   ├── train.py
│   ├── train_v2.py
│   ├── tune_model_v2.py
│   ├── predict_v2.py
│   ├── cloud_database.py
│   ├── migrate_cloud_data.py
│   ├── monitor_model.py
│   ├── upload_monitoring.py
│   └── run_pipeline.py
│
├── .env.example
├── .gitignore
├── requirements-api.txt
├── requirements-pipeline.txt
└── README.md
```

## 💻 Local Installation

### 1. Clone Repository

```bash
git clone -b development-v2 https://github.com/mohdaman0143/Air-Quality-Intelligence-System.git

cd Air-Quality-Intelligence-System
```

### 2. Create Virtual Environment

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements-pipeline.txt

pip install -r requirements-api.txt

pip install streamlit plotly
```

### 4. Configure Environment Variables

Create a `.env` file in the project root.

```env
OPENAQ_API_KEY=your_openaq_api_key
CLOUD_DATABASE_URL=your_neon_database_url
DATABASE_URL=your_local_database_url
```

Never commit actual API keys, passwords, or
database connection strings to GitHub.

### 5. Prepare Models

If trained model files are unavailable, prepare
the required datasets and execute:

```bash
python src/features_v2.py

python src/train_v2.py

python src/tune_model_v2.py
```

### 6. Run Automated Pipeline

```bash
python src/run_pipeline.py
```

To upload generated reports to Neon:

```bash
python src/run_pipeline.py --upload
```

### 7. Run Streamlit Dashboard

```bash
streamlit run app/streamlit_app_v2.py
```

### 8. Run FastAPI

```bash
python -m uvicorn api.main:app --reload
```

Local Swagger documentation:

http://127.0.0.1:8000/docs

## 📸 Dashboard Screenshots

Air Quality Intelligence System V2.0

### Overview

![Overview](screenshots/v2/01_overview.png)

---

### Pollution Analysis

![Pollution Analysis](screenshots/v2/02_pollution_analysis.png)

---

### Weather Analysis

![Weather Analysis](screenshots/v2/03_weather_analysis.png)

---

### Station Map

![Station Map](screenshots/v2/04_station_map.png)

---

### Pm2 5 Prediction

![Pm2 5 Prediction](screenshots/v2/05_pm2_5_prediction.png)

---

### Model Performance

![Model Performance](screenshots/v2/06_model_performance.png)

---

### Data Drift Monitoring

![Data Drift Monitoring](screenshots/v2/07_data_drift_monitoring.png)

---

### Pipeline Status

![Pipeline Status](screenshots/v2/08_pipeline_status.png)

---

### About Project

![About Project](screenshots/v2/09_about_project.png)

---


## 🔒 Security Practices

- Environment-based configuration
- GitHub Actions repository secrets
- Cloud database credentials excluded from Git
- Parameterized database queries
- HTTPS-based cloud deployment

## ⚠️ Current Limitations

- Historical observations may be delayed.
- Predictions depend on available input data.
- The persistence baseline outperforms the
  optimized model on the final test dataset.
- Significant feature drift requires review.
- Free cloud hosting may introduce cold starts
  or application sleep mode.
- Continuous scheduled execution and live forecast
  accuracy require further verification.

## 🔮 Future Enhancements

- Incremental pollution and weather data ingestion
- Automated model retraining
- Drift-based retraining alerts
- Historical forecast tracking
- Live forecast accuracy evaluation
- Additional pollutants and cities
- Prediction uncertainty intervals
- API authentication and rate limiting
- Docker-based deployment
- Advanced time-series forecasting models

## 👨‍💻 Developer

### Mohd Arman Habibi

Data Science | Machine Learning | Data Analytics | MLOps

GitHub: https://github.com/mohdaman0143

## ⭐ Support

If you find this project useful, consider
giving the repository a star.

---

Developed by Mohd Arman Habibi

Air Quality Intelligence System V2.0
