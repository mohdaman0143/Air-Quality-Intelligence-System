
from pathlib import Path
import json

import numpy as np
import pandas as pd
import optuna
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from train_v2 import (
    load_data,
    split_data,
    create_pipeline,
    evaluate,
    predict_nonnegative,
    POLLUTION_FEATURES,
    CATEGORICAL_FEATURES
)

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
MODEL_DIR = ROOT / "models"

COMPARISON_FILE = (
    REPORT_DIR / "model_comparison_v2.csv"
)

ORIGINAL_MODEL_FILE = (
    MODEL_DIR / "pm25_model_v2.pkl"
)

OPTIMIZED_MODEL_FILE = (
    MODEL_DIR / "pm25_model_optimized_v2.pkl"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_TRIALS = 30
N_SPLITS = 3

# ==========================================
# AUTOMATIC MODEL SELECTION
# ==========================================

def select_model():

    comparison = pd.read_csv(COMPARISON_FILE)

    comparison = comparison[
        comparison["model"] != "Persistence Baseline"
    ]

    comparison = comparison.sort_values(
        "validation_RMSE"
    )

    model_name = comparison.iloc[0]["model"]

    print(f"Selected ML Model: {model_name}")

    return model_name


# ==========================================
# OPTUNA SEARCH SPACE
# ==========================================

def suggest_parameters(trial, model_name):

    if model_name.startswith("Random Forest"):

        return {

            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 400, step=50
            ),

            "max_depth": trial.suggest_int(
                "max_depth", 5, 25
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 15
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),

            "max_features": trial.suggest_float(
                "max_features", 0.3, 1.0
            )

        }

    elif model_name == "XGBoost":

        return {

            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=50
            ),

            "max_depth": trial.suggest_int(
                "max_depth", 3, 10
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),

            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-5, 10, log=True
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-5, 10, log=True
            )

        }

    elif model_name == "LightGBM":

        return {

            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=50
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),

            "num_leaves": trial.suggest_int(
                "num_leaves", 15, 63
            ),

            "max_depth": trial.suggest_int(
                "max_depth", 4, 12
            ),

            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 60
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),

            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-5, 10, log=True
            ),

            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-5, 10, log=True
            )

        }

    elif model_name == "Linear Regression":

        # Use Ridge for regularized linear regression

        return {

            "alpha": trial.suggest_float(
                "alpha", 1e-4, 100, log=True
            )

        }

    raise ValueError(f"Unsupported model: {model_name}")


# ==========================================
# BUILD MODEL
# ==========================================

def build_model(model_name, params):

    if model_name.startswith("Random Forest"):

        return RandomForestRegressor(
            **params,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    elif model_name == "XGBoost":

        return XGBRegressor(
            **params,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    elif model_name == "LightGBM":

        return LGBMRegressor(
            **params,
            random_state=RANDOM_STATE,
            verbosity=-1,
            n_jobs=-1
        )

    elif model_name == "Linear Regression":

        return Ridge(
            **params,
            solver="lsqr"
        )

    raise ValueError("Invalid model name.")


# ==========================================
# WALK-FORWARD VALIDATION
# ==========================================

def create_folds(data):

    dates = np.array(
        sorted(data["target_date"].unique())
    )

    splitter = TimeSeriesSplit(
        n_splits=N_SPLITS
    )

    folds = []

    for fold_number, (train_idx, val_idx) in enumerate(
        splitter.split(dates), 1
    ):

        train_dates = dates[train_idx]
        val_dates = dates[val_idx]

        fold_train = data[
            data["target_date"].isin(train_dates)
        ]

        fold_val = data[
            data["target_date"].isin(val_dates)
        ]

        folds.append((fold_train, fold_val))

        print(f"\nFold {fold_number}")

        print(
            "Training:",
            fold_train["target_date"].min(),
            "to",
            fold_train["target_date"].max()
        )

        print(
            "Validation:",
            fold_val["target_date"].min(),
            "to",
            fold_val["target_date"].max()
        )

    return folds


# ==========================================
# OPTUNA OBJECTIVE
# ==========================================

def objective(trial, model_name, features, folds):

    params = suggest_parameters(
        trial,
        model_name
    )

    fold_scores = []

    for fold_number, (train, validation) in enumerate(
        folds
    ):

        model = build_model(
            model_name,
            params
        )

        pipeline = create_pipeline(
            model,
            features
        )

        pipeline.fit(
            train[features],
            train["target_pm25"]
        )

        predictions = predict_nonnegative(
            pipeline,
            validation,
            features
        )

        metrics = evaluate(
            validation["target_pm25"],
            predictions
        )

        fold_scores.append(
            metrics["RMSE"]
        )

        trial.report(
            float(np.mean(fold_scores)),
            step=fold_number
        )

        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(np.mean(fold_scores))


# ==========================================
# OPTIMIZATION CHARTS
# ==========================================

def create_charts(study, comparison):

    completed = study.trials_dataframe()

    completed = completed[
        completed["state"] == "COMPLETE"
    ].copy()

    completed = completed.sort_values("number")

    completed["best_rmse"] = (
        completed["value"].cummin()
    )

    plt.figure(figsize=(11, 6))

    plt.plot(
        completed["number"],
        completed["value"],
        "o",
        alpha=0.5,
        label="Trial RMSE"
    )

    plt.plot(
        completed["number"],
        completed["best_rmse"],
        color="green",
        linewidth=2,
        label="Best RMSE"
    )

    plt.xlabel("Trial")
    plt.ylabel("Cross-validation RMSE")
    plt.title("Optuna Optimization History")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "18_optuna_history.png",
        dpi=200
    )

    plt.close()

    plt.figure(figsize=(10, 6))

    plt.barh(
        comparison["model"],
        comparison["RMSE"],
        color=["gray", "steelblue", "teal"]
    )

    plt.xlabel("Test RMSE")
    plt.title("Original vs Optimized Model")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "19_optimized_comparison.png",
        dpi=200
    )

    plt.close()


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("OPTUNA HYPERPARAMETER OPTIMIZATION")
    print("=" * 65)

    df, all_features = load_data()

    train, validation, test = split_data(df)

    development = pd.concat(
        [train, validation],
        ignore_index=True
    ).sort_values("target_date")

    model_name = select_model()

    if model_name == "Random Forest (Pollution Only)":

        features = POLLUTION_FEATURES

    else:

        features = all_features

    print(f"Selected Features: {len(features)}")
    print(f"Total Trials: {N_TRIALS}")

    folds = create_folds(development)

    # --------------------------------------
    # OPTUNA STUDY
    # --------------------------------------

    study = optuna.create_study(

        direction="minimize",

        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        ),

        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5
        )

    )

    study.optimize(

        lambda trial: objective(
            trial,
            model_name,
            features,
            folds
        ),

        n_trials=N_TRIALS,

        show_progress_bar=True

    )

    print("\nBEST HYPERPARAMETERS")

    for key, value in study.best_params.items():
        print(f"{key}: {value}")

    print(
        f"Best CV RMSE: {study.best_value:.4f}"
    )

    # --------------------------------------
    # TRAIN OPTIMIZED MODEL
    # --------------------------------------

    optimized_model = build_model(
        model_name,
        study.best_params
    )

    optimized_pipeline = create_pipeline(
        optimized_model,
        features
    )

    optimized_pipeline.fit(
        development[features],
        development["target_pm25"]
    )

    # --------------------------------------
    # FAIR ORIGINAL MODEL COMPARISON
    # --------------------------------------

    original_bundle = joblib.load(
        ORIGINAL_MODEL_FILE
    )

    original_features = original_bundle["features"]

    from sklearn.base import clone

    original_pipeline = clone(
        original_bundle["model"]
    )

    # Refit original model using the same data

    original_pipeline.fit(
        development[original_features],
        development["target_pm25"]
    )

    y_test = test["target_pm25"]

    original_predictions = predict_nonnegative(
        original_pipeline,
        test,
        original_features
    )

    optimized_predictions = predict_nonnegative(
        optimized_pipeline,
        test,
        features
    )

    baseline_predictions = test["pm25"].to_numpy()

    original_metrics = evaluate(
        y_test,
        original_predictions
    )

    optimized_metrics = evaluate(
        y_test,
        optimized_predictions
    )

    baseline_metrics = evaluate(
        y_test,
        baseline_predictions
    )

    comparison = pd.DataFrame([

        {
            "model": "Persistence Baseline",
            **baseline_metrics
        },

        {
            "model": "Original Model (Refitted)",
            **original_metrics
        },

        {
            "model": "Optimized Model",
            **optimized_metrics
        }

    ])

    print("\nFINAL TEST PERFORMANCE")

    print(
        comparison.round(4).to_string(index=False)
    )

    original_rmse = original_metrics["RMSE"]
    optimized_rmse = optimized_metrics["RMSE"]

    improvement = (
        (original_rmse - optimized_rmse)
        / original_rmse * 100
        if original_rmse > 0 else np.nan
    )

    print(
        f"\nRMSE Improvement: {improvement:.2f}%"
    )

    # --------------------------------------
    # VALIDATION BASELINE COMPARISON
    # --------------------------------------

    baseline_cv_scores = []

    for _, fold_val in folds:

        baseline_cv_scores.append(
            evaluate(
                fold_val["target_pm25"],
                fold_val["pm25"]
            )["RMSE"]
        )

    baseline_cv_rmse = float(
        np.mean(baseline_cv_scores)
    )

    # Compare original settings on same folds

    original_cv_scores = []

    for fold_train, fold_val in folds:

        fold_pipeline = clone(
            original_bundle["model"]
        )

        fold_pipeline.fit(
            fold_train[original_features],
            fold_train["target_pm25"]
        )

        fold_predictions = predict_nonnegative(
            fold_pipeline,
            fold_val,
            original_features
        )

        original_cv_scores.append(
            evaluate(
                fold_val["target_pm25"],
                fold_predictions
            )["RMSE"]
        )

    original_cv_rmse = float(
        np.mean(original_cv_scores)
    )

    cv_scores = {

        "Persistence Baseline": baseline_cv_rmse,

        "Original Model": original_cv_rmse,

        "Optimized Model": study.best_value

    }

    recommended_method = min(
        cv_scores,
        key=cv_scores.get
    )

    print("\nCROSS-VALIDATION COMPARISON")

    for name, score in cv_scores.items():
        print(f"{name}: {score:.4f}")

    print(
        f"Recommended Method: {recommended_method}"
    )

    # --------------------------------------
    # SAVE OPTIMIZED MODEL
    # --------------------------------------

    optimized_name = (
        "Ridge Regression"
        if model_name == "Linear Regression"
        else model_name
    )

    model_bundle = {

        "model": optimized_pipeline,

        "model_name": optimized_name,

        "features": features,

        "categorical_features": CATEGORICAL_FEATURES,

        "numeric_features": [
            col for col in features
            if col not in CATEGORICAL_FEATURES
        ],

        "best_params": study.best_params,

        "cv_rmse": study.best_value,

        "baseline_cv_rmse": baseline_cv_rmse,

        "original_cv_rmse": original_cv_rmse,

        "metrics": optimized_metrics,

        "baseline_metrics": baseline_metrics,

        "original_metrics": original_metrics,

        "recommended_method": recommended_method,

        "train_end_date": str(
            development["target_date"].max()
        ),

        "version": "2.0-optimized"

    }

    joblib.dump(
        model_bundle,
        OPTIMIZED_MODEL_FILE,
        compress=3
    )

    # --------------------------------------
    # SAVE REPORTS
    # --------------------------------------

    study.trials_dataframe().to_csv(

        REPORT_DIR / "optuna_trials_v2.csv",

        index=False

    )

    comparison.to_csv(

        REPORT_DIR / "optimized_model_metrics_v2.csv",

        index=False

    )

    pd.DataFrame([

        {"model": name, "cv_rmse": score}

        for name, score in cv_scores.items()

    ]).to_csv(

        REPORT_DIR / "optimized_cv_comparison_v2.csv",

        index=False

    )

    with open(

        REPORT_DIR / "best_hyperparameters_v2.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            study.best_params,
            file,
            indent=4
        )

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

    predictions["original_prediction"] = (
        original_predictions
    )

    predictions["optimized_prediction"] = (
        optimized_predictions
    )

    predictions["baseline_prediction"] = (
        baseline_predictions
    )

    predictions["residual"] = (

        predictions["actual_pm25"]

        - predictions["optimized_prediction"]

    )

    predictions.to_csv(

        REPORT_DIR / "optimized_test_predictions_v2.csv",

        index=False

    )

    create_charts(study, comparison)

    # --------------------------------------
    # FINAL SUMMARY
    # --------------------------------------

    print("\n" + "=" * 65)
    print("HYPERPARAMETER TUNING COMPLETED")
    print("=" * 65)

    print(f"Optimized Model: {optimized_name}")

    print(f"Best CV RMSE: {study.best_value:.4f}")

    print(f"Original RMSE: {original_rmse:.4f}")

    print(f"Optimized RMSE: {optimized_rmse:.4f}")

    print(
        f"Baseline RMSE: {baseline_metrics['RMSE']:.4f}"
    )

    print(
        f"Optimized MAE: {optimized_metrics['MAE']:.4f}"
    )

    print(
        f"Optimized R2: {optimized_metrics['R2']:.4f}"
    )

    print(f"RMSE Improvement: {improvement:.2f}%")

    print(f"Recommended Method: {recommended_method}")

    print(f"\nModel Saved: {OPTIMIZED_MODEL_FILE}")


if __name__ == "__main__":
    main()
