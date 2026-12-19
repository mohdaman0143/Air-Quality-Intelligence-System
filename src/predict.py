# Prediction code


import pandas as pd
import numpy as np
import joblib

from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models/pm25_model.pkl"

FEATURE_FILE = (
    ROOT / "data/processed/prediction_features.csv"
)

LOCATION_FILE = (
    ROOT / "data/raw/openaq_locations.csv"
)

OUTPUT_DIR = ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "next_day_predictions.csv"


# ==========================================
# PM2.5 CONCENTRATION BANDS
# ==========================================

def pollution_band(value):

    if value <= 30:
        return "0-30"

    elif value <= 60:
        return "30-60"

    elif value <= 90:
        return "60-90"

    elif value <= 120:
        return "90-120"

    else:
        return "Above 120"


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("PM2.5 PREDICTION SYSTEM")
    print("=" * 60)

    # Check required files

    if not MODEL_FILE.exists():

        print("ERROR: Trained model not found.")

        return

    if not FEATURE_FILE.exists():

        print("ERROR: Prediction features not found.")

        return

    # Load trained model

    bundle = joblib.load(MODEL_FILE)

    model = bundle["model"]

    model_name = bundle["model_name"]

    feature_columns = bundle["features"]

    print("\nModel loaded successfully!")

    print("Selected model:", model_name)

    # Load prediction features

    df = pd.read_csv(FEATURE_FILE)

    if df.empty:

        print("ERROR: Prediction dataset is empty.")

        return

    df["date"] = pd.to_datetime(df["date"])

    df["target_date"] = pd.to_datetime(
        df["target_date"]
    )

    df["station_id"] = df["station_id"].astype(str)

    # Validate input features

    missing_columns = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_columns:

        print("Missing columns:", missing_columns)

        return

    X = df[feature_columns].copy()

    if X.isnull().any().any():

        print("ERROR: Missing input feature values.")

        return

    # Generate model predictions

    if model_name == "Persistence Baseline":

        predictions = X["pm25"].to_numpy()

    else:

        predictions = model.predict(X)

    predictions = np.maximum(predictions, 0)

    # Prepare prediction results

    result = df[
        [
            "station_id",
            "city",
            "date",
            "target_date",
            "pm25"
        ]
    ].copy()

    result = result.rename(
        columns={
            "date": "last_observed_date",
            "target_date": "prediction_date",
            "pm25": "last_observed_pm25"
        }
    )

    result["predicted_pm25"] = np.round(
        predictions, 2
    )

    # Persistence benchmark

    result["baseline_prediction"] = (
        result["last_observed_pm25"]
    )

    result["predicted_change"] = (
        result["predicted_pm25"]
        - result["last_observed_pm25"]
    ).round(2)

    result["concentration_band"] = (
        result["predicted_pm25"].apply(
            pollution_band
        )
    )

    result["model_name"] = model_name

    result["unit"] = "µg/m³"

    # Calculate age of available readings

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).tz_localize(None).normalize()

    result["data_age_days"] = (
        today - result["last_observed_date"]
    ).dt.days

    result["forecast_status"] = np.where(
        result["prediction_date"] < today,
        "Historical-date prediction",
        "Current or future prediction"
    )

    # Add station names and coordinates

    if LOCATION_FILE.exists():

        locations = pd.read_csv(LOCATION_FILE)

        locations = locations[
            [
                "id",
                "name",
                "coordinates.latitude",
                "coordinates.longitude"
            ]
        ].copy()

        locations = locations.rename(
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

        result = result.merge(
            locations,
            on="station_id",
            how="left"
        )

    # Sort predictions

    result = result.sort_values(
        ["city", "predicted_pm25"],
        ascending=[True, False]
    )

    # Save prediction dataset

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # City-wise prediction summary
    # Group by date to avoid mixing forecast dates

    city_summary = result.groupby(
        ["city", "prediction_date"],
        as_index=False
    ).agg(
        average_predicted_pm25=(
            "predicted_pm25", "mean"
        ),
        average_baseline_pm25=(
            "baseline_prediction", "mean"
        ),
        total_stations=(
            "station_id", "nunique"
        )
    )

    city_summary = city_summary.round(2)

    city_summary.to_csv(
        OUTPUT_DIR / "city_prediction_summary.csv",
        index=False
    )

    # Final output

    print("\n" + "=" * 60)
    print("PREDICTION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nTotal predictions:", len(result))

    print("Total cities:", result["city"].nunique())

    print("Total stations:", result["station_id"].nunique())

    print("\nPrediction preview:")

    print(
        result[
            [
                "city",
                "station_id",
                "prediction_date",
                "last_observed_pm25",
                "predicted_pm25",
                "baseline_prediction",
                "forecast_status"
            ]
        ].head(15).to_string(index=False)
    )

    print("\nCity-wise predictions:")

    print(city_summary.to_string(index=False))

    print("\nPrediction status:")

    print(result["forecast_status"].value_counts())

    print("\nSaved files:")

    print(OUTPUT_FILE)

    print(
        OUTPUT_DIR / "city_prediction_summary.csv"
    )


if __name__ == "__main__":
    main()
