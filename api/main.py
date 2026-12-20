
from pathlib import Path
from datetime import date
import os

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
        "Pollution Analysis, Weather Integration "
        "and PM2.5 Prediction REST API"
    ),
    version="2.0.0"
)

# ==========================================
# DATABASE QUERY FUNCTION
# ==========================================

def fetch_data(query, params=None):

    try:

        with engine.connect() as connection:

            result = connection.execute(
                text(query),
                params or {}
            )

            rows = [
                dict(row)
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
# PM2.5 PREDICTIONS
# ==========================================

@app.get("/predictions", tags=["Prediction"])
def get_predictions(
    city: str | None = None,
    limit: int = Query(100, ge=1, le=1000)
):

    query = """
        SELECT *
        FROM pm25_predictions
        WHERE 1 = 1
    """

    params = {"limit": limit}

    if city:

        query += " AND LOWER(city) = LOWER(:city)"
        params["city"] = city

    query += """
        ORDER BY prediction_date DESC, station_id
        LIMIT :limit
    """

    data = fetch_data(query, params)

    return {
        "city": city or "All Cities",
        "total_predictions": len(data),
        "unit": "ug/m3",
        "note": (
            "Stored predictions. Check prediction "
            "date and forecast status for freshness."
        ),
        "data": data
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

@app.get("/model-monitoring", tags=["Monitoring"])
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

@app.get("/monitoring-summary", tags=["Monitoring"])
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
