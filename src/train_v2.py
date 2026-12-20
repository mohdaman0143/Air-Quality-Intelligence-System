
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

warnings.filterwarnings("ignore", category=FutureWarning)

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data/processed/features_v2.csv"
MODEL_FILE = ROOT / "models/pm25_model_v2.pkl"

REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

CATEGORICAL_FEATURES = [
    "station_id",
    "city",
    "season"
]

# ==========================================
# POLLUTION-ONLY FEATURES
# ==========================================

POLLUTION_FEATURES = CATEGORICAL_FEATURES + [

    "pm25",

    "pm25_lag_1",
    "pm25_lag_2",
    "pm25_lag_3",
    "pm25_lag_7",
    "pm25_lag_14",

    "pm25_rolling_mean_3",
    "pm25_rolling_mean_7",
    "pm25_rolling_mean_14",

    "pm25_rolling_std_7",
    "pm25_rolling_min_7",
    "pm25_rolling_max_7",

    "pm25_change_1",
    "pm25_change_7",

    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "is_weekend",

    "month_sin",
    "month_cos",
    "weekday_sin",
    "weekday_cos"
]

# ==========================================
# LOAD DATASET
# ==========================================

def load_data():

    df = pd.read_csv(DATA_FILE)

    df["date"] = pd.to_datetime(df["date"])
    df["target_date"] = pd.to_datetime(df["target_date"])

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    df = df.sort_values(
        ["target_date", "station_id"]
    ).reset_index(drop=True)

    if df.duplicated(["station_id", "date"]).any():
        raise ValueError("Duplicate station-date records.")

    if not (
        df["target_date"] ==
        df["date"] + pd.Timedelta(days=1)
    ).all():
        raise ValueError("Invalid target dates.")

    features = [
        col for col in df.columns
        if col not in [
            "date",
            "target_date",
            "target_pm25"
        ]
    ]

    if df[features + ["target_pm25"]].isna().any().any():
        raise ValueError("Missing values found.")

    print(f"Total records: {len(df)}")
    print(f"Total features: {len(features)}")
    print(f"Total cities: {df['city'].nunique()}")

    return df, features


# ==========================================
# CHRONOLOGICAL DATA SPLIT
# ==========================================

def split_data(df):

    dates = sorted(df["target_date"].unique())

    train_end = int(len(dates) * 0.70)
    val_end = int(len(dates) * 0.85)

    train_dates = dates[:train_end]
    val_dates = dates[train_end:val_end]
    test_dates = dates[val_end:]

    train = df[
        df["target_date"].isin(train_dates)
    ].copy()

    validation = df[
        df["target_date"].isin(val_dates)
    ].copy()

    test = df[
        df["target_date"].isin(test_dates)
    ].copy()

    print("\nDATA SPLIT")
    print("-" * 50)

    for name, data in [
        ("Training", train),
        ("Validation", validation),
        ("Testing", test)
    ]:

        if data.empty:
            raise ValueError(f"{name} dataset is empty.")

        print(f"\n{name} records: {len(data)}")
        print("Start:", data["target_date"].min())
        print("End:  ", data["target_date"].max())

    return train, validation, test


# ==========================================
# PREPROCESSING PIPELINE
# ==========================================

def create_pipeline(model, features):

    categorical = [
        col for col in CATEGORICAL_FEATURES
        if col in features
    ]

    numerical = [
        col for col in features
        if col not in categorical
    ]

    preprocessor = ColumnTransformer([

        (
            "numerical",
            StandardScaler(),
            numerical
        ),

        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        )

    ])

    pipeline = Pipeline([

        ("preprocessor", preprocessor),
        ("model", model)

    ])

    return pipeline


# ==========================================
# MACHINE LEARNING MODELS
# ==========================================

def random_forest():

    return RandomForestRegressor(
        n_estimators=250,
        max_depth=18,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


def get_models():

    return {

        "Linear Regression": LinearRegression(),

        "Random Forest": random_forest(),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "LightGBM": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=8,
            random_state=RANDOM_STATE,
            verbosity=-1,
            n_jobs=-1
        )

    }


# ==========================================
# EVALUATION METRICS
# ==========================================

def evaluate(actual, predicted):

    mse = mean_squared_error(actual, predicted)

    return {

        "MAE": mean_absolute_error(
            actual, predicted
        ),

        "MSE": mse,

        "RMSE": np.sqrt(mse),

        "R2": r2_score(
            actual, predicted
        )

    }


def predict_nonnegative(model, data, features):

    predictions = model.predict(data[features])

    return np.maximum(predictions, 0)


# ==========================================
# GENERATE VISUALIZATIONS
# ==========================================

def create_charts(comparison, predictions):

    # Model comparison

    chart_data = comparison.sort_values(
        "validation_RMSE"
    )

    plt.figure(figsize=(12, 6))

    plt.barh(
        chart_data["model"],
        chart_data["validation_RMSE"],
        color="steelblue"
    )

    plt.xlabel("Validation RMSE")
    plt.title("Version 2.0 - Model Comparison")
    plt.gca().invert_yaxis()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "15_model_comparison_v2.png",
        dpi=200
    )

    plt.close()

    # Actual vs predicted

    plt.figure(figsize=(8, 7))

    plt.scatter(
        predictions["actual_pm25"],
        predictions["predicted_pm25"],
        alpha=0.35,
        color="teal"
    )

    maximum = max(
        predictions["actual_pm25"].max(),
        predictions["predicted_pm25"].max()
    )

    plt.plot(
        [0, maximum],
        [0, maximum],
        "r--"
    )

    plt.xlabel("Actual PM2.5")
    plt.ylabel("Predicted PM2.5")
    plt.title("Version 2.0 - Actual vs Predicted")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "16_actual_vs_predicted_v2.png",
        dpi=200
    )

    plt.close()

    # Residual distribution

    plt.figure(figsize=(10, 6))

    plt.hist(
        predictions["residual"],
        bins=50,
        color="teal",
        edgecolor="white"
    )

    plt.axvline(0, color="red", linestyle="--")
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.title("Version 2.0 - Residual Distribution")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "17_residual_distribution_v2.png",
        dpi=200
    )

    plt.close()


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("ADVANCED MACHINE LEARNING TRAINING")
    print("=" * 65)

    df, features = load_data()

    train, validation, test = split_data(df)

    y_train = train["target_pm25"]
    y_val = validation["target_pm25"]
    y_test = test["target_pm25"]

    results = []
    trained_models = {}
    model_features = {}

    # --------------------------------------
    # PERSISTENCE BASELINE
    # --------------------------------------

    baseline_val = evaluate(
        y_val,
        validation["pm25"]
    )

    results.append({

        "model": "Persistence Baseline",

        **{
            f"validation_{key}": value
            for key, value in baseline_val.items()
        }

    })

    print("\nPersistence Baseline")
    print(f"Validation RMSE: {baseline_val['RMSE']:.4f}")

    # --------------------------------------
    # TRAIN WEATHER-BASED MODELS
    # --------------------------------------

    candidates = {

        name: (model, features)

        for name, model in get_models().items()

    }

    # Same rows and dates, without weather features

    candidates["Random Forest (Pollution Only)"] = (
        random_forest(),
        POLLUTION_FEATURES
    )

    for name, (model, selected_features) in candidates.items():

        print(f"\nTraining: {name}")

        pipeline = create_pipeline(
            model,
            selected_features
        )

        pipeline.fit(
            train[selected_features],
            y_train
        )

        val_predictions = predict_nonnegative(
            pipeline,
            validation,
            selected_features
        )

        val_metrics = evaluate(
            y_val,
            val_predictions
        )

        results.append({

            "model": name,

            **{
                f"validation_{key}": value
                for key, value in val_metrics.items()
            }

        })

        trained_models[name] = pipeline
        model_features[name] = selected_features

        print(
            f"Validation RMSE: "
            f"{val_metrics['RMSE']:.4f}"
        )

        print(
            f"Validation R2: "
            f"{val_metrics['R2']:.4f}"
        )

    # --------------------------------------
    # SELECT BEST MODEL USING VALIDATION
    # --------------------------------------

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "validation_RMSE"
    ).reset_index(drop=True)

    recommended_model = comparison.iloc[0]["model"]

    ml_comparison = comparison[
        comparison["model"] != "Persistence Baseline"
    ]

    best_model_name = ml_comparison.iloc[0]["model"]

    best_model = trained_models[best_model_name]

    selected_features = model_features[best_model_name]

    print("\nVALIDATION MODEL COMPARISON")

    print(
        comparison.round(4).to_string(index=False)
    )

    print(f"\nBest ML Model: {best_model_name}")
    print(f"Recommended Method: {recommended_model}")

    # --------------------------------------
    # FINAL HELD-OUT TEST EVALUATION
    # --------------------------------------

    test_results = []

    baseline_test = evaluate(
        y_test,
        test["pm25"]
    )

    test_results.append({

        "model": "Persistence Baseline",
        **baseline_test

    })

    for name, pipeline in trained_models.items():

        predicted = predict_nonnegative(
            pipeline,
            test,
            model_features[name]
        )

        metrics = evaluate(y_test, predicted)

        test_results.append({

            "model": name,
            **metrics

        })

    test_report = pd.DataFrame(test_results)

    best_predictions = predict_nonnegative(
        best_model,
        test,
        selected_features
    )

    best_metrics = evaluate(
        y_test,
        best_predictions
    )

    print("\nFINAL TEST RESULTS")
    print(test_report.round(4).to_string(index=False))

    # --------------------------------------
    # WEATHER FEATURE COMPARISON
    # --------------------------------------

    rf_weather = test_report.loc[
        test_report["model"] == "Random Forest",
        "RMSE"
    ].iloc[0]

    rf_pollution = test_report.loc[
        test_report["model"] ==
        "Random Forest (Pollution Only)",
        "RMSE"
    ].iloc[0]

    improvement = (
        (rf_pollution - rf_weather)
        / rf_pollution * 100
        if rf_pollution > 0 else np.nan
    )

    print("\nWEATHER FEATURE IMPACT")

    print(f"Pollution-only RMSE: {rf_pollution:.4f}")
    print(f"Weather-based RMSE:  {rf_weather:.4f}")
    print(f"RMSE improvement:    {improvement:.2f}%")

    weather_report = pd.DataFrame([{

        "pollution_only_rmse": rf_pollution,
        "weather_based_rmse": rf_weather,
        "rmse_improvement_percent": improvement

    }])

    # --------------------------------------
    # SAVE TEST PREDICTIONS
    # --------------------------------------

    predictions = test[[
        "station_id",
        "city",
        "date",
        "target_date"
    ]].copy()

    predictions["actual_pm25"] = y_test.to_numpy()

    predictions["predicted_pm25"] = best_predictions

    predictions["baseline_prediction"] = (
        test["pm25"].to_numpy()
    )

    predictions["residual"] = (
        predictions["actual_pm25"]
        - predictions["predicted_pm25"]
    )

    predictions["model_name"] = best_model_name

    # --------------------------------------
    # SAVE TRAINED MODEL
    # --------------------------------------

    model_bundle = {

        "model": best_model,

        "model_name": best_model_name,

        "recommended_method": recommended_model,

        "features": selected_features,

        "categorical_features": CATEGORICAL_FEATURES,

        "numeric_features": [
            col for col in selected_features
            if col not in CATEGORICAL_FEATURES
        ],

        "metrics": best_metrics,

        "baseline_metrics": baseline_test,

        "train_end_date": str(
            train["target_date"].max()
        ),

        "validation_end_date": str(
            validation["target_date"].max()
        ),

        "version": "2.0"

    }

    joblib.dump(
        model_bundle,
        MODEL_FILE,
        compress=3
    )

    # --------------------------------------
    # SAVE REPORTS
    # --------------------------------------

    comparison.to_csv(
        REPORT_DIR / "model_comparison_v2.csv",
        index=False
    )

    test_report.to_csv(
        REPORT_DIR / "final_test_metrics_v2.csv",
        index=False
    )

    predictions.to_csv(
        REPORT_DIR / "test_predictions_v2.csv",
        index=False
    )

    weather_report.to_csv(
        REPORT_DIR / "weather_impact_v2.csv",
        index=False
    )

    # --------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------

    estimator = best_model.named_steps["model"]

    transformed_features = (
        best_model.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    if hasattr(estimator, "feature_importances_"):

        importance = estimator.feature_importances_

    elif hasattr(estimator, "coef_"):

        importance = np.abs(estimator.coef_).ravel()

    else:

        importance = np.zeros(
            len(transformed_features)
        )

    importance_df = pd.DataFrame({

        "feature": transformed_features,
        "importance": importance

    }).sort_values(
        "importance",
        ascending=False
    )

    importance_df.to_csv(
        REPORT_DIR / "feature_importance_v2.csv",
        index=False
    )

    # --------------------------------------
    # CREATE CHARTS
    # --------------------------------------

    create_charts(comparison, predictions)

    # --------------------------------------
    # FINAL SUMMARY
    # --------------------------------------

    print("\n" + "=" * 65)
    print("MODEL TRAINING COMPLETED")
    print("=" * 65)

    print(f"Best ML Model: {best_model_name}")
    print(f"Recommended Method: {recommended_model}")

    print(f"Test MAE:  {best_metrics['MAE']:.4f}")
    print(f"Test MSE:  {best_metrics['MSE']:.4f}")
    print(f"Test RMSE: {best_metrics['RMSE']:.4f}")
    print(f"Test R2:   {best_metrics['R2']:.4f}")

    print(f"\nBaseline RMSE: {baseline_test['RMSE']:.4f}")

    print(f"Weather Impact: {improvement:.2f}%")

    print(f"\nModel Saved: {MODEL_FILE}")
    print(f"Reports Saved: {REPORT_DIR}")
    print(f"Charts Saved: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
