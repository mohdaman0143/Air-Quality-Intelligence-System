
from pathlib import Path
import os

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Air Quality Intelligence V2",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

# ==========================================
# CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0F172A;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #1E293B;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
}

h1, h2, h3 {
    color: #F8FAFC;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# CLOUD DATABASE CONNECTION
# ==========================================

@st.cache_resource
def get_engine():

    database_url = os.getenv("CLOUD_DATABASE_URL")

    if not database_url:

        try:
            database_url = st.secrets["CLOUD_DATABASE_URL"]
        except Exception:
            database_url = None

    if not database_url:
        raise ValueError(
            "CLOUD_DATABASE_URL is not configured."
        )

    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_recycle=300,
        connect_args={"connect_timeout": 30}
    )


@st.cache_data(ttl=300)
def fetch_data(query):

    with get_engine().connect() as connection:

        return pd.read_sql(
            text(query),
            connection
        )


def load_table(table):

    allowed_tables = {
        "daily_measurements",
        "monitoring_stations",
        "weather_history",
        "pollution_weather",
        "pm25_predictions",
        "model_performance",
        "data_drift",
        "model_monitoring",
        "monitoring_summary",
        "pipeline_logs"
    }

    if table not in allowed_tables:
        raise ValueError("Invalid table name")

    return fetch_data(
        f"SELECT * FROM public.{table}"
    )


def show_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        font_color="#F8FAFC"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ==========================================
# DATABASE HEALTH CHECK
# ==========================================

try:

    fetch_data("SELECT 1 AS connected")

    st.sidebar.success("Cloud Database Connected")

except Exception:

    st.error(
        "Unable to connect to Neon Cloud Database. "
        "Check your database configuration."
    )

    st.stop()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🌍 Air Quality V2")

st.sidebar.caption(
    "Air Quality Intelligence System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Pollution Analysis",
        "Weather Analysis",
        "Station Map",
        "PM2.5 Prediction",
        "Model Performance",
        "Data Drift Monitoring",
        "Pipeline Status",
        "About Project"
    ]
)

if st.sidebar.button("Refresh Cloud Data"):

    st.cache_data.clear()
    st.rerun()

st.sidebar.divider()

st.sidebar.caption("Version 2.0")

st.sidebar.markdown(
    "**Developer:** Mohd Arman Habibi"
)

# ==========================================
# LOAD POLLUTION DATA
# ==========================================

try:

    pollution = load_table("daily_measurements")

    pollution["date"] = pd.to_datetime(
        pollution["date"]
    )

    pollution["pm25"] = pd.to_numeric(
        pollution["pm25"],
        errors="coerce"
    )

except Exception:

    st.error("Unable to load pollution data.")
    st.stop()

if pollution.empty:

    st.warning("No pollution records available.")
    st.stop()

cities = sorted(
    pollution["city"].dropna().unique()
)

selected_cities = st.sidebar.multiselect(
    "Select Cities",
    cities,
    default=cities
)

filtered = pollution[
    pollution["city"].isin(selected_cities)
].copy()

# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.title("🌍 Air Quality Intelligence System")

    st.caption(
        "Cloud Analytics | Machine Learning | "
        "Environmental Monitoring"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Average PM2.5",
        f"{filtered['pm25'].mean():.2f} µg/m³"
    )

    c2.metric(
        "Monitoring Stations",
        filtered["station_id"].nunique()
    )

    c3.metric(
        "Cities Covered",
        filtered["city"].nunique()
    )

    c4.metric(
        "Daily Records",
        f"{len(filtered):,}"
    )

    st.info(
        f"Latest stored observation: "
        f"{pollution['date'].max():%d %B %Y}"
    )

    trend = filtered.groupby(
        ["date", "city"],
        as_index=False
    )["pm25"].mean()

    fig = px.line(
        trend,
        x="date",
        y="pm25",
        color="city",
        title="Historical PM2.5 Trends"
    )

    show_chart(fig)

    city_summary = filtered.groupby(
        "city",
        as_index=False
    )["pm25"].mean()

    fig = px.bar(
        city_summary,
        x="city",
        y="pm25",
        color="pm25",
        color_continuous_scale="Teal",
        title="City-wise Average PM2.5"
    )

    show_chart(fig)


# ==========================================
# POLLUTION ANALYSIS
# ==========================================

elif page == "Pollution Analysis":

    st.title("📊 Pollution Analysis")

    if filtered.empty:
        st.warning("Select at least one city.")
        st.stop()

    start_date = st.date_input(
        "Start Date",
        filtered["date"].min().date()
    )

    end_date = st.date_input(
        "End Date",
        filtered["date"].max().date()
    )

    if start_date > end_date:

        st.error("Invalid date range.")
        st.stop()

    data = filtered[
        (filtered["date"].dt.date >= start_date)
        &
        (filtered["date"].dt.date <= end_date)
    ]

    show_chart(
        px.box(
            data,
            x="city",
            y="pm25",
            color="city",
            title="PM2.5 Distribution"
        )
    )

    show_chart(
        px.histogram(
            data,
            x="pm25",
            color="city",
            nbins=50,
            title="Pollution Frequency Distribution"
        )
    )

    st.dataframe(
        data,
        use_container_width=True
    )


# ==========================================
# WEATHER ANALYSIS
# ==========================================

elif page == "Weather Analysis":

    st.title("🌦️ Weather and Pollution Analysis")

    weather = load_table("pollution_weather")

    if "city" in weather.columns:

        weather = weather[
            weather["city"].isin(selected_cities)
        ]

    numeric_columns = weather.select_dtypes(
        include="number"
    ).columns.tolist()

    numeric_columns = [
        col for col in numeric_columns
        if col not in [
            "pm25",
            "station_id",
            "sensor_count"
        ]
    ]

    if numeric_columns and "pm25" in weather.columns:

        variable = st.selectbox(
            "Select Weather Variable",
            numeric_columns
        )

        show_chart(
            px.scatter(
                weather,
                x=variable,
                y="pm25",
                color=(
                    "city"
                    if "city" in weather.columns
                    else None
                ),
                opacity=0.5,
                title=f"{variable} vs PM2.5"
            )
        )

        correlation = weather.select_dtypes(
            include="number"
        ).corr()

        show_chart(
            px.imshow(
                correlation,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Correlation Heatmap"
            )
        )

    st.dataframe(
        weather.head(1000),
        use_container_width=True
    )


# ==========================================
# STATION MAP
# ==========================================

elif page == "Station Map":

    st.title("📍 Monitoring Station Map")

    stations = load_table("monitoring_stations")

    if "city" in stations.columns:

        stations = stations[
            stations["city"].isin(selected_cities)
        ]

    st.metric(
        "Station Records",
        len(stations)
    )

    lat = next(
        (
            c for c in ["latitude", "lat"]
            if c in stations.columns
        ),
        None
    )

    lon = next(
        (
            c for c in ["longitude", "lon", "lng"]
            if c in stations.columns
        ),
        None
    )

    if lat and lon:

        map_data = stations.rename(
            columns={
                lat: "lat",
                lon: "lon"
            }
        ).copy()

        map_data["lat"] = pd.to_numeric(
            map_data["lat"],
            errors="coerce"
        )

        map_data["lon"] = pd.to_numeric(
            map_data["lon"],
            errors="coerce"
        )

        map_data = map_data.dropna(
            subset=["lat", "lon"]
        )

        map_data = map_data[
            map_data["lat"].between(-90, 90)
            &
            map_data["lon"].between(-180, 180)
        ]

        if not map_data.empty:
            st.map(map_data[["lat", "lon"]])
        else:
            st.warning("No valid coordinates available.")

    else:

        st.warning(
            "Latitude and longitude columns not found."
        )

    st.dataframe(
        stations,
        use_container_width=True
    )


# ==========================================
# PM2.5 PREDICTION
# ==========================================

elif page == "PM2.5 Prediction":

    st.title("🤖 Next-Day PM2.5 Prediction")

    predictions = load_table("pm25_predictions")

    predictions = predictions[
        predictions["city"].isin(selected_cities)
    ]

    if predictions.empty:

        st.warning("No predictions available.")
        st.stop()

    st.caption(
        "Stored forecasts from the automated pipeline. "
        "PM2.5 concentration is not the official AQI."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Average Last Observed PM2.5",
        f"{predictions['last_observed_pm25'].mean():.2f}"
    )

    c2.metric(
        "Average Predicted PM2.5",
        f"{predictions['predicted_pm25'].mean():.2f}"
    )

    c3.metric(
        "Prediction Records",
        len(predictions)
    )

    summary = predictions.groupby(
        ["city", "prediction_date"],
        as_index=False
    )[
        ["last_observed_pm25", "predicted_pm25"]
    ].mean()

    summary["label"] = (
        summary["city"].astype(str)
        + " | "
        + summary["prediction_date"].astype(str)
    )

    show_chart(
        px.bar(
            summary,
            x="label",
            y=[
                "last_observed_pm25",
                "predicted_pm25"
            ],
            barmode="group",
            title="Observed vs Predicted PM2.5"
        )
    )

    if "forecast_status" in predictions.columns:

        st.subheader("Forecast Status")

        st.dataframe(
            predictions["forecast_status"]
            .value_counts()
            .rename("records")
        )

    st.dataframe(
        predictions,
        use_container_width=True
    )


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("🧠 Machine Learning Performance")

    performance = load_table("model_performance")

    monitoring = load_table("model_monitoring")

    st.subheader("Optimized Model Evaluation")

    st.dataframe(
        performance,
        use_container_width=True
    )

    st.subheader("Recent Historical Evaluation")

    st.caption(
        "Retrospective evaluation, not verified "
        "live production forecast accuracy."
    )

    for metric in ["mae", "rmse", "r2"]:

        if metric in monitoring.columns:

            show_chart(
                px.bar(
                    monitoring,
                    x="model",
                    y=metric,
                    color="model",
                    title=f"Model Comparison — {metric.upper()}"
                )
            )

    st.dataframe(
        monitoring,
        use_container_width=True
    )


# ==========================================
# DATA DRIFT MONITORING
# ==========================================

elif page == "Data Drift Monitoring":

    st.title("📡 Model Monitoring and Data Drift")

    drift = load_table("data_drift")

    summary = load_table("monitoring_summary")

    if not summary.empty:

        latest = summary.sort_values(
            "monitoring_time"
        ).iloc[-1]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Stable Features",
            latest["stable_features"]
        )

        c2.metric(
            "Moderate Drift",
            latest["moderate_drift_features"]
        )

        c3.metric(
            "Significant Drift",
            latest["significant_drift_features"]
        )

        status = latest["monitoring_status"]

        if status == "Healthy":
            st.success(status)

        elif status == "Warning":
            st.warning(status)

        else:
            st.error(status)

        st.caption(
            f"Data age: {latest['data_age_days']} days "
            "(at monitoring time)"
        )

    fig = px.bar(
        drift.sort_values("psi"),
        x="psi",
        y="feature",
        color="drift_status",
        orientation="h",
        color_discrete_map={
            "Stable": "#22C55E",
            "Moderate Drift": "#EAB308",
            "Significant Drift": "#EF4444",
            "Insufficient Data": "#94A3B8"
        },
        title="Population Stability Index"
    )

    fig.add_vline(
        x=0.10,
        line_dash="dash"
    )

    fig.add_vline(
        x=0.25,
        line_dash="dash"
    )

    fig.update_layout(height=700)

    show_chart(fig)

    st.dataframe(
        drift,
        use_container_width=True
    )


# ==========================================
# PIPELINE STATUS
# ==========================================

elif page == "Pipeline Status":

    st.title("⚙️ Cloud Pipeline Logs")

    logs = fetch_data("""
        SELECT *
        FROM pipeline_logs
        ORDER BY created_at DESC
        LIMIT 500
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Recent Log Entries",
        len(logs)
    )

    c2.metric(
        "Successful Entries",
        int(
            (logs["status"] == "SUCCESS").sum()
        )
    )

    c3.metric(
        "Failed Entries",
        int(
            logs["status"].isin(
                ["FAILED", "FAILURE", "ERROR"]
            ).sum()
        )
    )

    st.dataframe(
        logs,
        use_container_width=True
    )


# ==========================================
# ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("ℹ️ About Project")

    st.markdown("""
    ## Air Quality Intelligence System V2.0

    An end-to-end Data Science and Machine Learning
    project for air pollution analysis and
    next-day PM2.5 prediction.

    ### Technology Stack

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - XGBoost and LightGBM
    - Optuna
    - PostgreSQL and Neon Cloud
    - FastAPI
    - Streamlit and Plotly
    - GitHub Actions

    ### Key Features

    - Historical air pollution analysis
    - Weather integration
    - Advanced feature engineering
    - Machine learning optimization
    - Cloud database integration
    - Automated data pipeline
    - Model monitoring and data drift detection
    - REST API integration

    ### Developer

    **Mohd Arman Habibi**

    [GitHub Repository](https://github.com/mohdaman0143/Air-Quality-Intelligence-System)
    """)

st.divider()

st.caption(
    "Air Quality Intelligence System V2.0 | "
    "Developed by Mohd Arman Habibi"
)
# python -m streamlit run app/streamlit_app_v2.py --server.port 8502