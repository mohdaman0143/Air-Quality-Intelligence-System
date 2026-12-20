
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = (
    ROOT / "models/pm25_model_optimized_v2.pkl"
)

ORIGINAL_MODEL_FILE = (
    ROOT / "models/pm25_model_v2.pkl"
)

FEATURE_FILE = (
    ROOT / "data/processed/prediction_features_v2.csv"
)

TRAINING_FILE = (
    ROOT / "data/processed/features_v2.csv"
)

REPORT_DIR = ROOT / "reports"

PREDICTION_FILE = (
    REPORT_DIR / "next_day_predictions_v2.csv"
)

CITY_SUMMARY_FILE = (
    REPORT_DIR / "city_prediction_summary_v2.csv"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# LOAD OPTIMIZED MODEL
# ==========================================

def load_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Optimized model not found. "
            "Run tune_model_v2.py first."
        )

    bundle = joblib.load(MODEL_FILE)

    print(f"Model: {bundle['model_name']}")
    print(f"Version: {bundle['version']}")
    print(f"Model features: {len(bundle['features'])}")

    print(
        "Recommended method:",
        bundle["recommended_method"]
    )

    return bundle


# ==========================================
# LOAD PREDICTION DATA
# ==========================================

def load_prediction_data():

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            "Prediction features not found."
        )

    df = pd.read_csv(FEATURE_FILE)

    if df.empty:
        raise ValueError(
            "Prediction dataset is empty. "
            "Check latest pollution and weather data."
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    )

    df["target_date"] = pd.to_datetime(
        df["target_date"],
        errors="raise"
    )

    for column in ["station_id", "city", "season"]:
        df[column] = df[column].astype(str)

    if df["station_id"].duplicated().any():
        raise ValueError(
            "Multiple prediction rows for a station."
        )

    if not (
        df["target_date"] ==
        df["date"] + pd.Timedelta(days=1)
    ).all():

        raise ValueError("Invalid prediction dates.")

    print(f"\nPrediction records: {len(df)}")
    print(f"Total cities: {df['city'].nunique()}")
    print(f"Total stations: {df['station_id'].nunique()}")

    return df


# ==========================================
# VALIDATE MODEL INPUT
# ==========================================

def validate_features(df, features):

    missing_columns = [
        column for column in features
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[features].isna().any().any():
        raise ValueError(
            "Missing values in prediction features."
        )


# ==========================================
# ORIGINAL MODEL REFITTING
# ==========================================

def get_original_predictions(df, optimized_bundle):

    original_bundle = joblib.load(
        ORIGINAL_MODEL_FILE
    )

    original_features = original_bundle["features"]

    validate_features(df, original_features)

    training = pd.read_csv(TRAINING_FILE)

    training["target_date"] = pd.to_datetime(
        training["target_date"]
    )

    for column in ["station_id", "city", "season"]:
        training[column] = training[column].astype(str)

    cutoff = pd.Timestamp(
        optimized_bundle["train_end_date"]
    )

    training = training[
        training["target_date"] <= cutoff
    ]

    original_model = clone(
        original_bundle["model"]
    )

    original_model.fit(
        training[original_features],
        training["target_pm25"]
    )

    predictions = original_model.predict(
        df[original_features]
    )

    return np.maximum(predictions, 0)


# ==========================================
# GENERATE PREDICTIONS
# ==========================================

def generate_predictions(df, bundle):

    model = bundle["model"]
    features = bundle["features"]

    validate_features(df, features)

    optimized_predictions = np.maximum(
        model.predict(df[features]),
        0
    )

    baseline_predictions = df["pm25"].to_numpy()

    recommended_method = bundle["recommended_method"]

    if recommended_method == "Persistence Baseline":

        final_predictions = baseline_predictions

    elif recommended_method == "Original Model":

        final_predictions = get_original_predictions(
            df,
            bundle
        )

    elif recommended_method == "Optimized Model":

        final_predictions = optimized_predictions

    else:

        raise ValueError(
            f"Unknown method: {recommended_method}"
        )

    results = pd.DataFrame({

        "station_id": df["station_id"],

        "city": df["city"],

        "last_observed_date": df["date"],

        "prediction_date": df["target_date"],

        "last_observed_pm25": baseline_predictions,

        "optimized_prediction": optimized_predictions,

        "baseline_prediction": baseline_predictions,

        "predicted_pm25": final_predictions,

        "model_name": bundle["model_name"],

        "recommended_method": recommended_method,

        "unit": "ug/m3"

    })

    results["predicted_change"] = (
        results["predicted_pm25"]
        - results["last_observed_pm25"]
    )

    # --------------------------------------
    # DATA FRESHNESS
    # --------------------------------------

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).normalize().tz_localize(None)

    results["data_age_days"] = (
        today - results["last_observed_date"]
    ).dt.days

    results["forecast_status"] = np.select(

        [
            results["prediction_date"] < today,

            results["prediction_date"] == today
        ],

        [
            "Historical Forecast",

            "Today's Forecast"
        ],

        default="Future Forecast"

    )

    # Flag predictions whose target date overlaps
    # the model's training period.

    cutoff = pd.Timestamp(
        bundle["train_end_date"]
    )

    results["training_overlap"] = (
        results["prediction_date"] <= cutoff
    )

    results.loc[
        results["training_overlap"],
        "forecast_status"
    ] = "Training-period Estimate"

    return results


# ==========================================
# CITY-WISE SUMMARY
# ==========================================

def create_city_summary(results):

    summary = results.groupby(

        [
            "city",
            "prediction_date",
            "forecast_status",
            "recommended_method"
        ],

        as_index=False

    ).agg(

        total_stations=(
            "station_id", "nunique"
        ),

        average_current_pm25=(
            "last_observed_pm25", "mean"
        ),

        average_predicted_pm25=(
            "predicted_pm25", "mean"
        ),

        average_optimized_pm25=(
            "optimized_prediction", "mean"
        ),

        minimum_predicted_pm25=(
            "predicted_pm25", "min"
        ),

        maximum_predicted_pm25=(
            "predicted_pm25", "max"
        ),

        average_predicted_change=(
            "predicted_change", "mean"
        )

    )

    return summary.round(2)


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("OPTIMIZED PM2.5 PREDICTION SYSTEM")
    print("=" * 65)

    bundle = load_model()

    df = load_prediction_data()

    results = generate_predictions(
        df,
        bundle
    )

    summary = create_city_summary(results)

    results = results.sort_values(

        ["prediction_date", "city", "station_id"]

    )

    results.round(4).to_csv(
        PREDICTION_FILE,
        index=False
    )

    summary.to_csv(
        CITY_SUMMARY_FILE,
        index=False
    )

    print("\nSTATION-WISE PREDICTIONS")
    print("-" * 60)

    print(
        results.head(10).round(2)
        .to_string(index=False)
    )

    print("\nCITY-WISE PREDICTION SUMMARY")
    print("-" * 60)

    print(summary.to_string(index=False))

    print("\nFORECAST STATUS")

    print(
        results["forecast_status"].value_counts()
    )

    print("\nFINAL SUMMARY")
    print("-" * 60)

    print(f"Total Predictions: {len(results)}")

    print(
        f"Total Cities: {results['city'].nunique()}"
    )

    print(
        "Average Predicted PM2.5:",
        round(results["predicted_pm25"].mean(), 2),
        "ug/m3"
    )

    print(
        "Recommended Method:",
        bundle["recommended_method"]
    )

    print("\nSaved Files:")

    print(PREDICTION_FILE)
    print(CITY_SUMMARY_FILE)

    print("\n" + "=" * 65)
    print("OPTIMIZED PM2.5 PREDICTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
