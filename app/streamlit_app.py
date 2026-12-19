# Streamlit dashboard


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Air Quality Intelligence System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

DAILY_FILE = DATA_DIR / "daily_measurements.csv"

PREDICTION_FILE = (
    REPORT_DIR / "next_day_predictions.csv"
)

COMPARISON_FILE = (
    REPORT_DIR / "model_comparison.csv"
)

METRICS_FILE = (
    REPORT_DIR / "final_test_metrics.csv"
)

TEST_FILE = (
    REPORT_DIR / "test_predictions.csv"
)

IMPORTANCE_FILE = (
    REPORT_DIR / "feature_importance.csv"
)


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    border: 1px solid #334155;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #2DD4BF;
    font-size: 28px;
}

h1, h2, h3 {
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_csv(path, modified_time):

    return pd.read_csv(path)


def read_data(path):

    if not path.exists():
        return pd.DataFrame()

    return load_csv(
        str(path),
        path.stat().st_mtime_ns
    )


daily = read_data(DAILY_FILE)

predictions = read_data(PREDICTION_FILE)

comparison = read_data(COMPARISON_FILE)

metrics = read_data(METRICS_FILE)

test_predictions = read_data(TEST_FILE)

importance = read_data(IMPORTANCE_FILE)


if daily.empty:

    st.error(
        "daily_measurements.csv not found or empty."
    )

    st.stop()


daily["date"] = pd.to_datetime(
    daily["date"]
)

daily["station_id"] = (
    daily["station_id"].astype(str)
)

daily["pm25"] = pd.to_numeric(
    daily["pm25"],
    errors="coerce"
)

daily = daily.dropna(
    subset=["date", "pm25", "city"]
)


if not predictions.empty:

    predictions["prediction_date"] = (
        pd.to_datetime(
            predictions["prediction_date"]
        )
    )

    predictions["last_observed_date"] = (
        pd.to_datetime(
            predictions["last_observed_date"]
        )
    )

    predictions["station_id"] = (
        predictions["station_id"].astype(str)
    )


if not test_predictions.empty:

    test_predictions["target_date"] = (
        pd.to_datetime(
            test_predictions["target_date"]
        )
    )

    test_predictions["station_id"] = (
        test_predictions["station_id"].astype(str)
    )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🌍 Air Quality Intelligence")

st.sidebar.caption(
    "Data Science & Machine Learning Project"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Pollution Analysis",
        "Station Map",
        "PM2.5 Prediction",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Dashboard Filters")

cities = sorted(
    daily["city"].dropna().unique()
)

selected_city = st.sidebar.selectbox(
    "Select City",
    ["All Cities"] + cities
)

city_data = daily.copy()

if selected_city != "All Cities":

    city_data = city_data[
        city_data["city"] == selected_city
    ]


stations = sorted(
    city_data["station_id"].unique()
)

selected_station = st.sidebar.selectbox(
    "Select Station",
    ["All Stations"] + stations
)


min_date = daily["date"].min().date()

max_date = daily["date"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)


if len(date_range) != 2:

    st.info("Please select both dates.")

    st.stop()


start_date, end_date = date_range

filtered = city_data[
    (
        city_data["date"]
        >= pd.Timestamp(start_date)
    )
    &
    (
        city_data["date"]
        <= pd.Timestamp(end_date)
    )
].copy()


if selected_station != "All Stations":

    filtered = filtered[
        filtered["station_id"]
        == selected_station
    ]


st.sidebar.divider()

st.sidebar.caption("Data Source: OpenAQ API")

st.sidebar.caption("Pollutant: PM2.5")

st.sidebar.caption("Unit: µg/m³")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def show_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0F172A",
        plot_bgcolor="#0F172A",
        margin=dict(
            l=20, r=20, t=60, b=20
        ),
        font=dict(color="#F8FAFC"),
        legend_title_text=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def download_csv(df, filename, key):

    st.download_button(
        label="⬇ Download CSV",
        data=df.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key
    )


def apply_location_filters(df):

    result = df.copy()

    if selected_city != "All Cities":

        result = result[
            result["city"] == selected_city
        ]

    if selected_station != "All Stations":

        result = result[
            result["station_id"]
            == selected_station
        ]

    return result


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if page == "Overview":

    st.title("🌍 Air Quality Intelligence System")

    st.caption(
        "Historical Pollution Analytics & "
        "Next-Day PM2.5 Forecasting"
    )

    if filtered.empty:

        st.warning(
            "No records for the selected filters."
        )

        st.stop()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Average PM2.5",
        f"{filtered['pm25'].mean():.2f} µg/m³"
    )

    c2.metric(
        "Maximum PM2.5",
        f"{filtered['pm25'].max():.2f} µg/m³"
    )

    c3.metric(
        "Monitoring Stations",
        filtered["station_id"].nunique()
    )

    c4.metric(
        "Total Daily Records",
        f"{len(filtered):,}"
    )

    st.divider()

    st.subheader("Historical Pollution Trends")

    trend = filtered.groupby(
        ["date", "city"],
        as_index=False
    )["pm25"].mean()

    fig = px.line(
        trend,
        x="date",
        y="pm25",
        color="city",
        labels={
            "date": "Date",
            "pm25": "PM2.5 (µg/m³)"
        }
    )

    show_chart(fig)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("City-wise Pollution")

        city_daily = filtered.groupby(
            ["city", "date"],
            as_index=False
        )["pm25"].mean()

        city_avg = city_daily.groupby(
            "city",
            as_index=False
        )["pm25"].mean()

        city_avg = city_avg.sort_values(
            "pm25",
            ascending=True
        )

        fig = px.bar(
            city_avg,
            x="pm25",
            y="city",
            orientation="h",
            color="pm25",
            color_continuous_scale="Teal",
            labels={
                "pm25": "Average PM2.5 (µg/m³)",
                "city": "City"
            }
        )

        show_chart(fig)

    with col2:

        st.subheader("PM2.5 Distribution")

        fig = px.histogram(
            filtered,
            x="pm25",
            nbins=40,
            color_discrete_sequence=[
                "#14B8A6"
            ],
            labels={
                "pm25": "PM2.5 (µg/m³)"
            }
        )

        show_chart(fig)

    st.subheader("Dataset Preview")

    st.dataframe(
        filtered.head(100),
        use_container_width=True,
        hide_index=True
    )

    download_csv(
        filtered,
        "filtered_pollution_data.csv",
        "overview_download"
    )


# ==========================================
# PAGE 2: POLLUTION ANALYSIS
# ==========================================

elif page == "Pollution Analysis":

    st.title("📊 Pollution Analysis")

    if filtered.empty:

        st.warning("No matching data.")

        st.stop()

    analysis = filtered.copy()

    analysis["year"] = (
        analysis["date"].dt.year
    )

    analysis["month"] = (
        analysis["date"].dt.month
    )

    analysis["month_name"] = (
        analysis["date"].dt.month_name()
    )

    analysis["year_month"] = (
        analysis["date"]
        .dt.to_period("M")
        .astype(str)
    )

    season_map = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Summer",
        4: "Summer",
        5: "Summer",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-Monsoon",
        11: "Post-Monsoon"
    }

    analysis["season"] = (
        analysis["month"].map(season_map)
    )

    city_daily = analysis.groupby(
        ["city", "date"],
        as_index=False
    )["pm25"].mean()

    city_daily["year_month"] = (
        city_daily["date"]
        .dt.to_period("M")
        .astype(str)
    )

    city_daily["season"] = (
        city_daily["date"]
        .dt.month.map(season_map)
    )

    st.subheader("Monthly Pollution Trends")

    monthly = city_daily.groupby(
        ["year_month", "city"],
        as_index=False
    )["pm25"].mean()

    fig = px.line(
        monthly,
        x="year_month",
        y="pm25",
        color="city",
        markers=True,
        labels={
            "year_month": "Month",
            "pm25": "Average PM2.5 (µg/m³)"
        }
    )

    show_chart(fig)

    st.subheader("Monthly Pollution Heatmap")

    heatmap = monthly.pivot(
        index="city",
        columns="year_month",
        values="pm25"
    )

    fig = px.imshow(
        heatmap,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels={
            "x": "Month",
            "y": "City",
            "color": "PM2.5"
        }
    )

    show_chart(fig)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Seasonal Pollution")

        seasonal = city_daily.groupby(
            ["season", "city"],
            as_index=False
        )["pm25"].mean()

        fig = px.bar(
            seasonal,
            x="season",
            y="pm25",
            color="city",
            barmode="group"
        )

        show_chart(fig)

    with col2:

        st.subheader("City-wise Distribution")

        fig = px.box(
            analysis,
            x="city",
            y="pm25",
            color="city"
        )

        show_chart(fig)

    st.subheader("Top 10 Polluted Stations")

    top_stations = analysis.groupby(
        ["station_id", "city"],
        as_index=False
    ).agg(
        average_pm25=("pm25", "mean"),
        observed_days=("date", "nunique")
    )

    top_stations = top_stations[
        top_stations["observed_days"] >= 30
    ]

    top_stations = top_stations.nlargest(
        10,
        "average_pm25"
    )

    st.caption(
        "Minimum 30 observed days per station."
    )

    st.dataframe(
        top_stations.round(2),
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# PAGE 3: STATION MAP
# ==========================================

elif page == "Station Map":

    st.title("📍 Monitoring Station Map")

    location_file = (
        ROOT / "data/raw/openaq_locations.csv"
    )

    locations = read_data(location_file)

    required = [
        "id",
        "name",
        "coordinates.latitude",
        "coordinates.longitude"
    ]

    if locations.empty or not all(
        c in locations.columns
        for c in required
    ):

        st.warning(
            "Station coordinates are unavailable."
        )

        st.stop()

    locations = locations[required].rename(
        columns={
            "id": "station_id",
            "name": "station_name",
            "coordinates.latitude": "latitude",
            "coordinates.longitude": "longitude"
        }
    )

    locations["station_id"] = (
        locations["station_id"].astype(str)
    )

    locations = locations.drop_duplicates(
        "station_id"
    )

    station_avg = filtered.groupby(
        ["station_id", "city"],
        as_index=False
    )["pm25"].mean()

    map_data = station_avg.merge(
        locations,
        on="station_id",
        how="left"
    )

    map_data = map_data.dropna(
        subset=["latitude", "longitude"]
    )

    if map_data.empty:

        st.warning(
            "No coordinates for selected stations."
        )

        st.stop()

    st.metric(
        "Mapped Monitoring Stations",
        len(map_data)
    )

    fig = px.scatter_map(
        map_data,
        lat="latitude",
        lon="longitude",
        color="pm25",
        size="pm25",
        hover_name="station_name",
        hover_data=["city", "station_id"],
        color_continuous_scale="YlOrRd",
        size_max=22,
        zoom=5,
        height=650,
        map_style="carto-darkmatter"
    )

    show_chart(fig)

    st.dataframe(
        map_data,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# PAGE 4: PM2.5 PREDICTION
# ==========================================

elif page == "PM2.5 Prediction":

    st.title("🔮 Next-Day PM2.5 Prediction")

    st.info(
        "Forecasts use the latest usable historical "
        "reading for each station. They are not "
        "automatically live forecasts."
    )

    st.caption(
        "City and station filters apply here. "
        "The historical date filter does not."
    )

    if predictions.empty:

        st.error(
            "Run python src/predict.py first."
        )

        st.stop()

    forecast = apply_location_filters(
        predictions
    )

    if forecast.empty:

        st.warning(
            "No predictions for selected filters."
        )

        st.stop()

    forecast_dates = sorted(
        forecast["prediction_date"]
        .dt.date.unique()
    )

    selected_forecast_date = st.selectbox(
        "Select Prediction Date",
        forecast_dates,
        index=len(forecast_dates) - 1
    )

    forecast = forecast[
        forecast["prediction_date"].dt.date
        == selected_forecast_date
    ].copy()

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).date()

    if selected_forecast_date < today:

        st.warning(
            "This is a historical-date prediction, "
            "not a live forecast."
        )

    forecast["data_age_days"] = (
        pd.Timestamp(today)
        - forecast["last_observed_date"]
    ).dt.days

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Random Forest Prediction",
        f"{forecast['predicted_pm25'].mean():.2f} µg/m³"
    )

    c2.metric(
        "Persistence Baseline",
        f"{forecast['baseline_prediction'].mean():.2f} µg/m³"
    )

    c3.metric(
        "Forecast Stations",
        forecast["station_id"].nunique()
    )

    st.subheader("City-wise Forecast Comparison")

    city_forecast = forecast.groupby(
        "city",
        as_index=False
    ).agg(
        Random_Forest=(
            "predicted_pm25", "mean"
        ),
        Persistence_Baseline=(
            "baseline_prediction", "mean"
        )
    )

    fig = px.bar(
        city_forecast,
        x="city",
        y=[
            "Random_Forest",
            "Persistence_Baseline"
        ],
        barmode="group",
        labels={
            "value": "Predicted PM2.5 (µg/m³)",
            "variable": "Model"
        }
    )

    show_chart(fig)

    st.subheader("Station-wise Predictions")

    display_columns = [
        "city",
        "station_id",
        "station_name",
        "last_observed_date",
        "prediction_date",
        "last_observed_pm25",
        "predicted_pm25",
        "baseline_prediction",
        "data_age_days"
    ]

    display_columns = [
        c for c in display_columns
        if c in forecast.columns
    ]

    st.dataframe(
        forecast[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Persistence Baseline performed better "
        "than Random Forest on the held-out test set."
    )

    download_csv(
        forecast,
        "pm25_predictions.csv",
        "forecast_download"
    )


# ==========================================
# PAGE 5: MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("🤖 Machine Learning Performance")

    st.caption(
        "Validation-selected model and "
        "held-out test evaluation."
    )

    st.caption(
        "Summary metrics represent the complete "
        "evaluation dataset, not sidebar filters."
    )

    if not metrics.empty:

        selected_model = metrics.iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Selected Model",
            selected_model["Model"]
        )

        c2.metric(
            "Test MAE",
            f"{selected_model['MAE']:.4f}"
        )

        c3.metric(
            "Test RMSE",
            f"{selected_model['RMSE']:.4f}"
        )

        c4.metric(
            "Test R²",
            f"{selected_model['R2']:.4f}"
        )

        st.subheader("Final Test Results")

        st.dataframe(
            metrics.round(4),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            metrics,
            x="Model",
            y="RMSE",
            color="Model",
            text_auto=".2f",
            title="Test RMSE — Lower is Better"
        )

        show_chart(fig)

    if not comparison.empty:

        st.subheader("Validation Model Comparison")

        st.dataframe(
            comparison.round(4),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            comparison,
            x="Model",
            y="RMSE",
            color="Model",
            text_auto=".2f",
            title="Validation RMSE Comparison"
        )

        show_chart(fig)

    if not test_predictions.empty:

        test = apply_location_filters(
            test_predictions
        )

        test = test[
            (
                test["target_date"]
                >= pd.Timestamp(start_date)
            )
            &
            (
                test["target_date"]
                <= pd.Timestamp(end_date)
            )
        ]

        if not test.empty:

            st.subheader("Actual vs Predicted PM2.5")

            fig = px.scatter(
                test,
                x="actual_pm25",
                y="predicted_pm25",
                color="city",
                opacity=0.5
            )

            minimum = min(
                test["actual_pm25"].min(),
                test["predicted_pm25"].min()
            )

            maximum = max(
                test["actual_pm25"].max(),
                test["predicted_pm25"].max()
            )

            fig.add_trace(
                go.Scatter(
                    x=[minimum, maximum],
                    y=[minimum, maximum],
                    mode="lines",
                    name="Perfect Prediction",
                    line=dict(dash="dash")
                )
            )

            show_chart(fig)

            st.subheader("Prediction Trend")

            station_options = sorted(
                test["station_id"].unique()
            )

            test_station = st.selectbox(
                "Select Evaluation Station",
                station_options
            )

            station_test = test[
                test["station_id"]
                == test_station
            ].sort_values("target_date")

            fig = px.line(
                station_test,
                x="target_date",
                y=[
                    "actual_pm25",
                    "predicted_pm25"
                ],
                labels={
                    "value": "PM2.5 (µg/m³)",
                    "target_date": "Date"
                }
            )

            show_chart(fig)

            download_csv(
                test,
                "model_test_predictions.csv",
                "test_download"
            )

    if not importance.empty:

        st.subheader("Top 15 Important Features")

        top_features = importance.nlargest(
            15,
            "importance"
        ).sort_values("importance")

        fig = px.bar(
            top_features,
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Teal"
        )

        show_chart(fig)

    st.warning(
        "R² is explained variance performance, "
        "not classification accuracy. "
        "The persistence baseline achieved better "
        "held-out test metrics than Random Forest."
    )


# ==========================================
# PAGE 6: ABOUT PROJECT
# ==========================================

elif page == "About Project":

    st.title("📘 About This Project")

    st.markdown("""
    ## Air Quality Intelligence System

    An end-to-end Data Science project designed
    to analyse historical air pollution and
    forecast next-day PM2.5 concentrations.

    ### Project Objectives

    - Collect real-world pollution data.
    - Clean and preprocess historical readings.
    - Analyse city-wise pollution patterns.
    - Store data in PostgreSQL.
    - Engineer time-series features.
    - Compare machine learning models.
    - Visualise predictions interactively.

    ### Technology Stack

    - Python
    - Pandas and NumPy
    - PostgreSQL and SQL
    - Scikit-learn
    - XGBoost
    - Plotly
    - Streamlit
    - OpenAQ API

    ### Machine Learning Models

    - Persistence Baseline
    - Linear Regression
    - Random Forest Regressor
    - XGBoost Regressor

    ### Project Limitations

    - Predictions depend on historical data quality.
    - Missing observations reduce usable records.
    - Weather and traffic variables are not included.
    - Forecasts are not automatically updated live.
    - PM2.5 concentration is not the official AQI.
    """)

    st.markdown(
        "**Data Source:** "
        "[OpenAQ](https://openaq.org/)"
    )

    st.divider()

    st.success(
        "Developed by Arman Habibi"
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Air Quality Intelligence System | "
    "Data Science Portfolio Project | "
    "Developed by Mohd Arman Habibi"
)

