# Machine learning training code



import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/processed/features.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_pm25"

RANDOM_STATE = 42

sns.set_theme(style="whitegrid")


# ==========================================
# MODEL EVALUATION
# ==========================================

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    mse = mean_squared_error(actual, predicted)

    rmse = np.sqrt(mse)

    r2 = r2_score(actual, predicted)

    return {
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }


def save_chart(filename):

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved chart:", filename)


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    if not INPUT_FILE.exists():

        print("ERROR: features.csv not found.")

        return

    print("=" * 60)
    print("MACHINE LEARNING MODEL TRAINING")
    print("=" * 60)

    # Load feature dataset

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(df["date"])

    df["target_date"] = pd.to_datetime(
        df["target_date"]
    )

    df = df.sort_values(
        ["target_date", "station_id"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("Feature dataset is empty.")

    # Select model features

    feature_columns = [
        col for col in df.columns
        if col not in [
            "date",
            "target_date",
            TARGET
        ]
    ]

    categorical_features = [
        "city",
        "season",
        "station_id"
    ]

    numeric_features = [
        col for col in feature_columns
        if col not in categorical_features
    ]

    # Treat station ID as a category

    df["station_id"] = df["station_id"].astype(str)

    print("\nDataset shape:", df.shape)

    print("Total features:", len(feature_columns))

    print("Missing values:", df.isnull().sum().sum())

    print("Total stations:", df["station_id"].nunique())

    print("Total cities:", df["city"].nunique())

    # ======================================
    # CHRONOLOGICAL DATA SPLIT
    # ======================================

    unique_dates = sorted(
        df["target_date"].unique()
    )

    if len(unique_dates) < 20:

        raise ValueError(
            "Not enough unique dates for training."
        )

    train_index = int(len(unique_dates) * 0.70)

    validation_index = int(len(unique_dates) * 0.85)

    train_cutoff = unique_dates[train_index]

    validation_cutoff = unique_dates[validation_index]

    train = df[
        df["target_date"] < train_cutoff
    ].copy()

    validation = df[
        (df["target_date"] >= train_cutoff)
        &
        (df["target_date"] < validation_cutoff)
    ].copy()

    test = df[
        df["target_date"] >= validation_cutoff
    ].copy()

    X_train = train[feature_columns]
    y_train = train[TARGET]

    X_val = validation[feature_columns]
    y_val = validation[TARGET]

    X_test = test[feature_columns]
    y_test = test[TARGET]

    print("\nTraining records:", len(train))

    print("Validation records:", len(validation))

    print("Testing records:", len(test))

    for name, part in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:

        print(
            name,
            "target date range:",
            part["target_date"].min(),
            "to",
            part["target_date"].max()
        )

    # ======================================
    # PREPROCESSING
    # ======================================

    def create_preprocessor():

        return ColumnTransformer(
            transformers=[
                (
                    "numeric",
                    StandardScaler(),
                    numeric_features
                ),
                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    ),
                    categorical_features
                )
            ]
        )

    # ======================================
    # DEFINE ML MODELS
    # ======================================

    models = {

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    validation_results = []

    # ======================================
    # PERSISTENCE BASELINE
    # ======================================

    baseline_val = X_val["pm25"].to_numpy()

    validation_results.append(
        evaluate_model(
            "Persistence Baseline",
            y_val,
            baseline_val
        )
    )

    # ======================================
    # TRAIN MACHINE LEARNING MODELS
    # ======================================

    print("\nTraining models...\n")

    for name, estimator in models.items():

        print("Training:", name)

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor()
                ),
                ("model", estimator)
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        predictions = np.maximum(
            predictions, 0
        )

        metrics = evaluate_model(
            name,
            y_val,
            predictions
        )

        validation_results.append(metrics)

        print("MAE:", round(metrics["MAE"], 4))

        print("RMSE:", round(metrics["RMSE"], 4))

        print("R2:", round(metrics["R2"], 4))

        print("-" * 40)

    # ======================================
    # BEST MODEL SELECTION
    # ======================================

    results = pd.DataFrame(
        validation_results
    ).sort_values("RMSE")

    results.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nValidation Model Comparison:")

    print(results.round(4).to_string(index=False))

    best_model_name = results.iloc[0]["Model"]

    print("\nBest Model:", best_model_name)

    # ======================================
    # FINAL TRAINING
    # ======================================

    # Combine training and validation data
    # Test data remains untouched

    X_final = pd.concat(
        [X_train, X_val],
        ignore_index=True
    )

    y_final = pd.concat(
        [y_train, y_val],
        ignore_index=True
    )

    final_model = None

    if best_model_name == "Persistence Baseline":

        final_predictions = (
            X_test["pm25"].to_numpy()
        )

    else:

        final_model = Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor()
                ),
                (
                    "model",
                    models[best_model_name]
                )
            ]
        )

        final_model.fit(X_final, y_final)

        final_predictions = final_model.predict(
            X_test
        )

        final_predictions = np.maximum(
            final_predictions, 0
        )

    # ======================================
    # FINAL TEST EVALUATION
    # ======================================

    final_metrics = evaluate_model(
        best_model_name,
        y_test,
        final_predictions
    )

    baseline_metrics = evaluate_model(
        "Persistence Baseline",
        y_test,
        X_test["pm25"].to_numpy()
    )

    test_results = pd.DataFrame(
        [final_metrics, baseline_metrics]
    ).drop_duplicates(subset=["Model"])

    test_results.to_csv(
        REPORT_DIR / "final_test_metrics.csv",
        index=False
    )

    print("\nFINAL TEST RESULTS")

    print(
        test_results.round(4).to_string(
            index=False
        )
    )

    # ======================================
    # SAVE TRAINED MODEL
    # ======================================

    model_bundle = {
        "model": final_model,
        "model_name": best_model_name,
        "features": feature_columns,
        "categorical_features": categorical_features,
        "numeric_features": numeric_features,
        "metrics": final_metrics,
        "baseline_metrics": baseline_metrics,
        "train_end_date": str(
            validation["target_date"].max().date()
        )
    }

    joblib.dump(
        model_bundle,
        MODEL_DIR / "pm25_model.pkl"
    )

    # ======================================
    # SAVE TEST PREDICTIONS
    # ======================================

    prediction_df = test[
        [
            "date",
            "target_date",
            "station_id",
            "city",
            TARGET
        ]
    ].copy()

    prediction_df = prediction_df.rename(
        columns={
            TARGET: "actual_pm25"
        }
    )

    prediction_df["predicted_pm25"] = (
        final_predictions
    )

    prediction_df["absolute_error"] = np.abs(
        prediction_df["actual_pm25"]
        -
        prediction_df["predicted_pm25"]
    )

    prediction_df.to_csv(
        REPORT_DIR / "test_predictions.csv",
        index=False
    )

    # ======================================
    # CHART 1: MODEL COMPARISON
    # ======================================

    plt.figure(figsize=(11, 6))

    sns.barplot(
        data=results,
        x="Model",
        y="RMSE",
        hue="Model",
        palette="viridis",
        legend=False
    )

    plt.title("Model Comparison - Validation RMSE")

    plt.ylabel("RMSE (µg/m³)")

    plt.xticks(rotation=15)

    save_chart("10_model_comparison.png")

    # ======================================
    # CHART 2: ACTUAL VS PREDICTED
    # ======================================

    plt.figure(figsize=(8, 7))

    plt.scatter(
        y_test,
        final_predictions,
        alpha=0.4,
        color="steelblue"
    )

    minimum = min(
        y_test.min(),
        final_predictions.min()
    )

    maximum = max(
        y_test.max(),
        final_predictions.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        "r--",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual PM2.5 (µg/m³)")

    plt.ylabel("Predicted PM2.5 (µg/m³)")

    plt.title("Actual vs Predicted PM2.5")

    plt.legend()

    save_chart("11_actual_vs_predicted.png")

    # ======================================
    # CHART 3: RESIDUAL DISTRIBUTION
    # ======================================

    residuals = (
        y_test.to_numpy()
        -
        final_predictions
    )

    plt.figure(figsize=(10, 6))

    sns.histplot(
        residuals,
        bins=40,
        kde=True
    )

    plt.axvline(
        0,
        color="red",
        linestyle="--"
    )

    plt.title("Prediction Residual Distribution")

    plt.xlabel("Actual - Predicted (µg/m³)")

    save_chart("12_residual_distribution.png")

    # ======================================
    # CHART 4: STATION PREDICTION TREND
    # ======================================

    selected_station = (
        prediction_df["station_id"]
        .value_counts()
        .index[0]
    )

    station_data = prediction_df[
        prediction_df["station_id"]
        == selected_station
    ].sort_values("target_date")

    plt.figure(figsize=(14, 6))

    plt.plot(
        station_data["target_date"],
        station_data["actual_pm25"],
        label="Actual PM2.5"
    )

    plt.plot(
        station_data["target_date"],
        station_data["predicted_pm25"],
        label="Predicted PM2.5",
        linestyle="--"
    )

    plt.title(
        f"PM2.5 Prediction - Station {selected_station}"
    )

    plt.xlabel("Date")

    plt.ylabel("PM2.5 (µg/m³)")

    plt.xticks(rotation=45)

    plt.legend()

    save_chart("13_prediction_trends.png")

    # ======================================
    # CHART 5: FEATURE IMPORTANCE
    # ======================================

    if final_model is not None:

        estimator = final_model.named_steps["model"]

        if hasattr(estimator, "feature_importances_"):

            names = final_model.named_steps[
                "preprocessor"
            ].get_feature_names_out()

            importance = pd.DataFrame({
                "feature": names,
                "importance": estimator.feature_importances_
            }).sort_values(
                "importance",
                ascending=False
            )

            importance.to_csv(
                REPORT_DIR / "feature_importance.csv",
                index=False
            )

            plt.figure(figsize=(11, 8))

            sns.barplot(
                data=importance.head(15),
                x="importance",
                y="feature",
                color="steelblue"
            )

            plt.title("Top 15 Important Features")

            save_chart("14_feature_importance.png")

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETED")
    print("=" * 60)

    print("Best Model:", best_model_name)

    print("Test MAE:", round(final_metrics["MAE"], 4))

    print("Test MSE:", round(final_metrics["MSE"], 4))

    print("Test RMSE:", round(final_metrics["RMSE"], 4))

    print("Test R2:", round(final_metrics["R2"], 4))

    print("\nModel saved:")

    print(MODEL_DIR / "pm25_model.pkl")

    print("\nReports saved:", REPORT_DIR)

    print("Charts saved:", FIGURE_DIR)


if __name__ == "__main__":
    main()

