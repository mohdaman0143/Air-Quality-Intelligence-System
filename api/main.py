
from pathlib import Path
from datetime import date
import os
import math

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

DATABASE_URL = os.getenv("CLOUD_DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "CLOUD_DATABASE_URL not found."
    )

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=300,
    connect_args={
        "connect_timeout": 30
    }
)

# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Air Quality Intelligence API",
    description=(
        "Pollution Analysis, Weather Integration, "
        "Hybrid PM2.5 Prediction, Model Monitoring "
        "and Data Drift Detection REST API"
    ),
    version="2.0.0"
)

# ==========================================
# DYNAMIC FORECAST FRESHNESS
# ==========================================

TODAY_SQL = (
    "(CURRENT_TIMESTAMP AT TIME ZONE "
    "'Asia/Kolkata')::date"
)

FORECAST_STATUS_SQL = f"""
    CASE
        WHEN training_overlap IS TRUE
            THEN 'Training-period Estimate'
        WHEN prediction_date < {TODAY_SQL}
            THEN 'Historical Forecast'
        WHEN prediction_date = {TODAY_SQL}
            THEN 'Today''s Forecast'
        ELSE 'Future Forecast'
    END
"""

# ==========================================
# DATABASE QUERY FUNCTION
# ==========================================

def sanitize_value(value):

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

    return value


def fetch_data(query, params=None):

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text(query),
                params or {}
            )

            rows = [
                {
                    key: sanitize_value(value)
                    for key, value in row.items()
                }
                for row in result.mappings()
            ]

            return jsonable_encoder(rows)

    except SQLAlchemyError:

        raise HTTPException(
            status_code=503,
            detail="Database query failed."
        ) from None


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/", tags=["General"])
def home():

    return {
        "project": "Air Quality Intelligence System",
        "version": "2.0.0",
        "developer": "Mohd Arman Habibi",
        "status": "API Running",
        "prediction_engine": "Hybrid PM2.5",
        "database": "Neon PostgreSQL",
        "documentation": "/docs",
        "unit": "ug/m3"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health", tags=["General"])
def health_check():

    fetch_data("SELECT 1 AS connected")

    return {
        "status": "healthy",
        "database": "connected",
        "service": "Air Quality API"
    }


# ==========================================
# AVAILABLE CITIES
# ==========================================

@app.get("/cities", tags=["Pollution"])
def get_cities():

    data = fetch_data("""

        SELECT DISTINCT city
        FROM daily_measurements
        WHERE city IS NOT NULL
        ORDER BY city

    """)

    return {
        "total_cities": len(data),
        "cities": [
            row["city"] for row in data
        ]
    }


# ==========================================
# MONITORING STATIONS
# ==========================================

@app.get("/stations", tags=["Pollution"])
def get_stations(
    limit: int = Query(100, ge=1, le=1000)
):

    data = fetch_data("""

        SELECT *
        FROM monitoring_stations
        LIMIT :limit

    """, {"limit": limit})

    return {
        "total_returned": len(data),
        "data": data
    }


# ==========================================
# HISTORICAL POLLUTION
# ==========================================

@app.get("/pollution", tags=["Pollution"])
def get_pollution(
    city: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    limit: int = Query(100, ge=1, le=1000)
):

    if (
        start_date and end_date
        and start_date > end_date
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid date range."
        )

    query = """
        SELECT *
        FROM daily_measurements
        WHERE 1 = 1
    """

    params = {"limit": limit}

    if city:

        query += " AND LOWER(city) = LOWER(:city)"
        params["city"] = city

    if start_date:

        query += " AND date >= :start_date"
        params["start_date"] = start_date

    if end_date:

        query += " AND date <= :end_date"
        params["end_date"] = end_date

    query += """
        ORDER BY date DESC, station_id
        LIMIT :limit
    """

    data = fetch_data(query, params)

    return {
        "city": city or "All Cities",
        "total_returned": len(data),
        "unit": "ug/m3",
        "data": data
    }


# ==========================================
# HYBRID PM2.5 PREDICTIONS
# ==========================================

@app.get("/predictions", tags=["Prediction"])
def get_predictions(
    city: str | None = None,
    prediction_method: str | None = None,
    forecast_status: str | None = None,
    prediction_date: date | None = None,
    fresh_only: bool = False,
    limit: int = Query(100, ge=1, le=1000)
):

    query = f"""
        SELECT *,
            {FORECAST_STATUS_SQL}
                AS current_forecast_status,
            {TODAY_SQL} - last_observed_date
                AS current_data_age_days
        FROM pm25_predictions
        WHERE 1 = 1
    """

    params = {"limit": limit}

    if city:

        query += " AND LOWER(city) = LOWER(:city)"
        params["city"] = city

    if prediction_method:

        query += """
            AND LOWER(prediction_method)
                = LOWER(:prediction_method)
        """

        params["prediction_method"] = prediction_method

    if forecast_status:

        query += f"""
            AND LOWER({FORECAST_STATUS_SQL})
                = LOWER(:forecast_status)
        """

        params["forecast_status"] = forecast_status

    if prediction_date:

        query += """
            AND prediction_date = :prediction_date
        """

        params["prediction_date"] = prediction_date

    if fresh_only:

        query += f"""
            AND prediction_date >= {TODAY_SQL}
            AND training_overlap IS NOT TRUE
        """

    query += """
        ORDER BY prediction_date DESC, station_id
        LIMIT :limit
    """

    data = fetch_data(query, params)

    return {
        "city": city or "All Cities",
        "total_predictions": len(data),
        "prediction_engine": "Hybrid PM2.5",
        "fresh_only": fresh_only,
        "unit": "ug/m3",
        "note": (
            "Stored predictions. Use current_forecast_status "
            "and current_data_age_days for current freshness."
        ),
        "data": data
    }


# ==========================================
# CITY-WISE PREDICTION SUMMARY
# ==========================================

@app.get(
    "/predictions/city-summary",
    tags=["Hybrid Prediction"]
)
def get_prediction_city_summary(
    city: str | None = None,
    fresh_only: bool = False,
    limit: int = Query(100, ge=1, le=1000)
):

    query = f"""
        WITH current_predictions AS (
            SELECT *,
                {FORECAST_STATUS_SQL}
                    AS current_forecast_status
            FROM pm25_predictions
        )
        SELECT
            city,
            prediction_date,
            current_forecast_status AS forecast_status,
            recommended_method,

            COUNT(DISTINCT station_id)
                AS total_stations,

            ROUND(AVG(last_observed_pm25)::numeric, 2)
                AS average_current_pm25,

            ROUND(AVG(predicted_pm25)::numeric, 2)
                AS average_predicted_pm25,

            ROUND(AVG(optimized_prediction)::numeric, 2)
                AS average_optimized_pm25,

            ROUND(MIN(predicted_pm25)::numeric, 2)
                AS minimum_predicted_pm25,

            ROUND(MAX(predicted_pm25)::numeric, 2)
                AS maximum_predicted_pm25,

            ROUND(AVG(predicted_change)::numeric, 2)
                AS average_predicted_change,

            COUNT(*) FILTER (
                WHERE model_eligible IS TRUE
            ) AS model_eligible_stations,

            COUNT(*) FILTER (
                WHERE prediction_method = 'Persistence Baseline'
            ) AS baseline_stations,

            COUNT(*) FILTER (
                WHERE prediction_method IN (
                    'Original Model',
                    'Optimized Model'
                )
            ) AS ml_prediction_stations

        FROM current_predictions
        WHERE 1 = 1
    """

    params = {"limit": limit}

    if city:

        query += " AND LOWER(city) = LOWER(:city)"
        params["city"] = city

    if fresh_only:

        query += """
            AND current_forecast_status IN (
                'Today''s Forecast',
                'Future Forecast'
            )
        """

    query += """
        GROUP BY
            city,
            prediction_date,
            current_forecast_status,
            recommended_method

        ORDER BY prediction_date DESC, city

        LIMIT :limit
    """

    data = fetch_data(query, params)

    return {
        "city": city or "All Cities",
        "total_records": len(data),
        "fresh_only": fresh_only,
        "unit": "ug/m3",
        "summary": data
    }


# ==========================================
# HYBRID PREDICTION COVERAGE
# ==========================================

@app.get(
    "/predictions/coverage",
    tags=["Hybrid Prediction"]
)
def get_prediction_coverage(
    city: str | None = None
):

    query = f"""
        SELECT
            city,

            COUNT(DISTINCT station_id)
                AS total_stations,

            COUNT(*) FILTER (
                WHERE model_eligible IS TRUE
            ) AS model_eligible_stations,

            COUNT(*) FILTER (
                WHERE prediction_method = 'Persistence Baseline'
            ) AS baseline_stations,

            COUNT(*) FILTER (
                WHERE prediction_method IN (
                    'Original Model',
                    'Optimized Model'
                )
            ) AS ml_prediction_stations,

            MAX(last_observed_date)
                AS latest_observation,

            MIN(last_observed_date)
                AS oldest_observation,

            COUNT(*) FILTER (
                WHERE prediction_date >= {TODAY_SQL}
                AND training_overlap IS NOT TRUE
            ) AS current_forecast_stations,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE model_eligible IS TRUE
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS model_eligibility_percent,

            ROUND(
                100.0 * COUNT(*) FILTER (
                    WHERE prediction_method =
                        'Persistence Baseline'
                ) / NULLIF(COUNT(*), 0),
                2
            ) AS baseline_usage_percent

        FROM pm25_predictions
        WHERE 1 = 1
    """

    params = {}

    if city:

        query += " AND LOWER(city) = LOWER(:city)"
        params["city"] = city

    query += """
        GROUP BY city
        ORDER BY city
    """

    data = fetch_data(query, params)

    return {
        "total_cities": len(data),

        "total_stations": sum(
            row["total_stations"]
            for row in data
        ),

        "model_eligible_stations": sum(
            row["model_eligible_stations"]
            for row in data
        ),

        "baseline_stations": sum(
            row["baseline_stations"]
            for row in data
        ),

        "ml_prediction_stations": sum(
            row["ml_prediction_stations"]
            for row in data
        ),

        "current_forecast_stations": sum(
            row["current_forecast_stations"]
            for row in data
        ),

        "coverage": data
    }


# ==========================================
# PREDICTION METHOD ANALYSIS
# ==========================================

@app.get(
    "/predictions/methods",
    tags=["Hybrid Prediction"]
)
def get_prediction_methods(
    city: str | None = None
):

    query = """
        SELECT
            prediction_method,

            COUNT(*) AS total_stations,

            ROUND(
                AVG(predicted_pm25)::numeric,
                2
            ) AS average_predicted_pm25

        FROM pm25_predictions
        WHERE 1 = 1
    """

    params = {}

    if city:

        query += " AND LOWER(city) = LOWER(:city)"
        params["city"] = city

    query += """
        GROUP BY prediction_method
        ORDER BY total_stations DESC
    """

    data = fetch_data(query, params)

    total = sum(
        row["total_stations"]
        for row in data
    )

    for row in data:

        row["percentage"] = round(
            row["total_stations"] / total * 100,
            2
        ) if total else 0

    return {
        "city": city or "All Cities",
        "total_stations": total,
        "methods": data
    }


# ==========================================
# FORECAST FRESHNESS
# ==========================================

@app.get(
    "/predictions/freshness",
    tags=["Hybrid Prediction"]
)
def get_prediction_freshness(
    city: str | None = None
):

    query = f"""
        WITH current_predictions AS (
            SELECT *,
                {FORECAST_STATUS_SQL}
                    AS current_forecast_status,
                {TODAY_SQL} - last_observed_date
                    AS current_data_age_days
            FROM pm25_predictions
        )
        SELECT
            current_forecast_status AS forecast_status,

            COUNT(*) AS total_stations,

            MIN(current_data_age_days)
                AS minimum_data_age,

            MAX(current_data_age_days)
                AS maximum_data_age,

            MAX(last_observed_date)
                AS latest_observation,

            MAX(prediction_date)
                AS latest_prediction_date

        FROM current_predictions
        WHERE 1 = 1
    """

    params = {}

    if city:

        query += " AND LOWER(city) = LOWER(:city)"
        params["city"] = city

    query += """
        GROUP BY current_forecast_status
        ORDER BY total_stations DESC
    """

    data = fetch_data(query, params)

    total = sum(
        row["total_stations"]
        for row in data
    )

    fresh = sum(
        row["total_stations"]
        for row in data
        if row["forecast_status"] in [
            "Today's Forecast",
            "Future Forecast"
        ]
    )

    return {
        "city": city or "All Cities",
        "total_stations": total,
        "current_forecast_stations": fresh,
        "historical_or_training_stations": total - fresh,
        "freshness": data
    }


# ==========================================
# MODEL PERFORMANCE
# ==========================================

@app.get(
    "/model-performance",
    tags=["Machine Learning"]
)
def model_performance():

    data = fetch_data("""

        SELECT *
        FROM model_performance

    """)

    return {
        "total_records": len(data),
        "metrics": data
    }


# ==========================================
# CITY-WISE POLLUTION SUMMARY
# ==========================================

@app.get("/summary", tags=["Analytics"])
def city_summary():

    data = fetch_data("""

        SELECT
            city,

            COUNT(*) AS total_records,

            COUNT(DISTINCT station_id)
                AS total_stations,

            ROUND(AVG(pm25)::numeric, 2)
                AS average_pm25,

            ROUND(MIN(pm25)::numeric, 2)
                AS minimum_pm25,

            ROUND(MAX(pm25)::numeric, 2)
                AS maximum_pm25,

            MIN(date) AS first_date,

            MAX(date) AS latest_date

        FROM daily_measurements

        GROUP BY city

        ORDER BY average_pm25 DESC

    """)

    return {
        "total_cities": len(data),
        "unit": "ug/m3",
        "summary": data
    }


# ==========================================
# DATA DRIFT API
# ==========================================

@app.get("/data-drift", tags=["Monitoring"])
def get_data_drift(
    limit: int = Query(100, ge=1, le=1000)
):

    data = fetch_data("""

        SELECT *
        FROM data_drift
        ORDER BY psi DESC NULLS LAST
        LIMIT :limit

    """, {"limit": limit})

    return {
        "total_features_returned": len(data),
        "data": data
    }


# ==========================================
# MODEL MONITORING API
# ==========================================

@app.get(
    "/model-monitoring",
    tags=["Monitoring"]
)
def get_model_monitoring():

    data = fetch_data("""

        SELECT *
        FROM model_monitoring
        ORDER BY rmse ASC

    """)

    return {
        "total_models": len(data),
        "performance": data
    }


# ==========================================
# MONITORING SUMMARY API
# ==========================================

@app.get(
    "/monitoring-summary",
    tags=["Monitoring"]
)
def get_monitoring_summary():

    data = fetch_data("""

        SELECT *
        FROM monitoring_summary
        ORDER BY monitoring_time DESC
        LIMIT 1

    """)

    return {
        "summary": data
    }
