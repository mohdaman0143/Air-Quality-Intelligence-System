# Air Quality Prediction & Intelligence System

## Project Overview

Real-world air quality analysis and forecasting.

## Technologies
- Python
- Pandas
- NumPy
- SQL
- PostgreSQL
- Scikit-learn
- XGBoost
- Streamlit

## Dataset
CPCB and OpenAQ

## Features
- Air quality analysis
- Pollution trends
- Machine learning forecasting
- Interactive dashboard






# 🌍 Air Quality Intelligence System

### End-to-End Data Science & Machine Learning Project

An interactive air pollution analytics and forecasting system built using real-world OpenAQ data, Python, PostgreSQL, Machine Learning, and Streamlit.

## Project Overview

This project analyses historical air pollution patterns across selected Indian cities and predicts next-day PM2.5 concentrations using time-series features and machine learning algorithms.

## Key Features

- Real-world air quality data collection using OpenAQ API
- Automated monitoring station and sensor discovery
- Historical PM2.5 data collection
- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- PostgreSQL database integration
- SQL-based pollution analysis
- Time-series feature engineering
- Machine learning model comparison
- Next-day PM2.5 prediction
- Interactive Streamlit dashboard
- Geographical monitoring station visualisation
- Automated high-resolution dashboard screenshots

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Database | PostgreSQL, SQL |
| Machine Learning | Scikit-learn, XGBoost |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Data Source | OpenAQ API |
| Automation | Playwright |
| Version Control | Git, GitHub |

## Project Workflow

Data Collection → Data Cleaning → EDA → SQL Analysis → Feature Engineering → Model Training → Model Evaluation → Prediction → Dashboard

## Machine Learning Models

- Persistence Baseline
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

## Model Performance

| Evaluation Metric | Random Forest | Persistence Baseline |
|---|---:|---:|
| MAE | 17.8714 | 15.2722 |
| MSE | 767.3020 | 574.8844 |
| RMSE | 27.7002 | 23.9767 |
| R² Score | 0.8001 | 0.8503 |

Random Forest was selected based on validation performance. However, the persistence baseline achieved better results on the held-out test dataset.

## Dashboard Screenshots

### Dashboard Overview

![Dashboard Overview](screenshots/01_dashboard_overview.png)

### Pollution Analysis

![Pollution Analysis](screenshots/02_pollution_analysis.png)

### Monitoring Station Map

![Station Map](screenshots/03_station_map.png)

### PM2.5 Prediction

![PM2.5 Prediction](screenshots/04_pm25_prediction.png)

### Model Performance

![Model Performance](screenshots/05_model_performance.png)

## Installation and Usage

1. Clone the repository.
2. Create a Python virtual environment.
3. Install the dependencies from requirements.txt.
4. Run the Streamlit application using:

`python -m streamlit run app/streamlit_app.py`

## Project Limitations

- Forecasts depend on historical data availability.
- Weather and traffic variables are not included.
- Forecasts are not automatically updated in real time.
- PM2.5 concentration is different from the official Air Quality Index (AQI).
- The persistence baseline outperformed Random Forest on the held-out test dataset.

## Future Improvements

- Real-time air pollution monitoring
- Weather API integration
- Automated data refresh
- Advanced time-series forecasting
- Hyperparameter optimisation
- Cloud database integration

## Data Source

[OpenAQ](https://openaq.org/)

## Author

**Mohd Arman Habibi**

Data Science | Machine Learning | Data Analytics | Python | SQL










## 🚀 Live Dashboard

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://air-quality-intelligence-system.streamlit.app)

[Launch Live Dashboard](https://air-quality-intelligence-system.streamlit.app)
