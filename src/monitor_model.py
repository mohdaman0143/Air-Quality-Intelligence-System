
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib

from scipy.stats import ks_2samp

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_FILE = (
    ROOT / "data/processed/features_v2.csv"
)

MODEL_FILE = (
    ROOT / "models/pm25_model_optimized_v2.pkl"
)

REPORT_DIR = ROOT / "reports"

DRIFT_FILE = (
    REPORT_DIR / "data_drift_report_v2.csv"
)

PERFORMANCE_FILE = (
    REPORT_DIR / "model_monitoring_v2.csv"
)

SUMMARY_FILE = (
    REPORT_DIR / "monitoring_summary_v2.csv"
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RECENT_DAYS = 30

# ==========================================
# POPULATION STABILITY INDEX
# ==========================================

def calculate_psi(reference, current):

    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) < 30 or len(current) < 30:
        return np.nan

    quantiles = np.unique(
        np.quantile(
            reference,
            np.linspace(0, 1, 11)
        )
    )

    if len(quantiles) < 2:
        return np.nan

    bins = np.concatenate(
        (
            [-np.inf],
            quantiles[1:-1],
            [np.inf]
        )
    )

    ref_counts = np.histogram(
        reference,
        bins=bins
    )[0]

    cur_counts = np.histogram(
        current,
        bins=bins
    )[0]

    ref_pct = (
        (ref_counts + 0.5)
        / (ref_counts.sum() + 0.5 * len(ref_counts))
    )

    cur_pct = (
        (cur_counts + 0.5)
        / (cur_counts.sum() + 0.5 * len(cur_counts))
    )

    psi = np.sum(
        (cur_pct - ref_pct)
        * np.log(cur_pct / ref_pct)
    )

    return float(psi)


# ==========================================
# DRIFT CLASSIFICATION
# ==========================================

def drift_status(psi):

    if pd.isna(psi):
        return "Insufficient Data"

    if psi < 0.10:
        return "Stable"

    if psi < 0.25:
        return "Moderate Drift"

    return "Significant Drift"


# ==========================================
# LOAD MODEL AND DATA
# ==========================================

def load_data():

    bundle = joblib.load(MODEL_FILE)

    df = pd.read_csv(FEATURE_FILE)

    df["target_date"] = pd.to_datetime(
        df["target_date"],
        errors="raise"
    )

    for col in ["station_id", "city", "season"]:

        if col in df.columns:
            df[col] = df[col].astype(str)

    df = df.sort_values("target_date")

    cutoff = pd.Timestamp(
        bundle["train_end_date"]
    )

    reference = df[
        df["target_date"] <= cutoff
    ].copy()

    unseen = df[
        df["target_date"] > cutoff
    ].copy()

    if reference.empty:
        raise ValueError(
            "Training reference data is empty."
        )

    if unseen.empty:
        raise ValueError(
            "No post-training observations available."
        )

    latest_date = unseen["target_date"].max()

    recent = unseen[
        unseen["target_date"] >
        latest_date - pd.Timedelta(days=RECENT_DAYS)
    ].copy()

    print(f"Reference records: {len(reference)}")
    print(f"Recent records: {len(recent)}")
    print(f"Training cutoff: {cutoff.date()}")
    print(f"Latest observation: {latest_date.date()}")

    return bundle, reference, recent


# ==========================================
# DATA DRIFT DETECTION
# ==========================================

def detect_drift(bundle, reference, recent):

    results = []

    for feature in bundle["features"]:

        if feature in ["station_id", "city", "season"]:
            continue

        if feature not in reference.columns:
            continue

        ref = pd.to_numeric(
            reference[feature],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        cur = pd.to_numeric(
            recent[feature],
            errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).dropna()

        psi = calculate_psi(ref, cur)

        if len(ref) >= 30 and len(cur) >= 30:

            ks = ks_2samp(ref, cur)

            ks_statistic = float(ks.statistic)
            p_value = float(ks.pvalue)

        else:

            ks_statistic = np.nan
            p_value = np.nan

        results.append({

            "feature": feature,

            "reference_records": len(ref),

            "recent_records": len(cur),

            "reference_mean": ref.mean(),

            "recent_mean": cur.mean(),

            "psi": psi,

            "ks_statistic": ks_statistic,

            "p_value": p_value,

            "drift_status": drift_status(psi)

        })

    report = pd.DataFrame(results)

    if report.empty:
        raise ValueError(
            "No numerical features available."
        )

    return report.sort_values(
        "psi",
        ascending=False
    )


# ==========================================
# MODEL EVALUATION
# ==========================================

def evaluate_predictions(actual, predicted, name):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mask = (
        np.isfinite(actual)
        & np.isfinite(predicted)
    )

    actual = actual[mask]
    predicted = predicted[mask]

    if len(actual) == 0:
        raise ValueError("No valid evaluation records.")

    return {

        "model": name,

        "records": len(actual),

        "mae": mean_absolute_error(
            actual, predicted
        ),

        "rmse": np.sqrt(
            mean_squared_error(actual, predicted)
        ),

        "r2": (
            r2_score(actual, predicted)
            if len(actual) > 1
            else np.nan
        )

    }


# ==========================================
# MODEL PERFORMANCE MONITORING
# ==========================================

def monitor_performance(bundle, recent):

    model = bundle["model"]
    features = bundle["features"]

    required = list(features) + [
        "target_pm25", "pm25"
    ]

    missing = [
        col for col in required
        if col not in recent.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    recent = recent.dropna(
        subset=required
    ).copy()

    if recent.empty:
        raise ValueError(
            "No complete evaluation records."
        )

    actual = recent["target_pm25"]

    predicted = np.maximum(
        model.predict(recent[features]),
        0
    )

    baseline = recent["pm25"]

    results = [

        evaluate_predictions(
            actual,
            predicted,
            "Optimized Model"
        ),

        evaluate_predictions(
            actual,
            baseline,
            "Persistence Baseline"
        )

    ]

    report = pd.DataFrame(results)

    report["evaluation_start"] = (
        recent["target_date"].min().date()
    )

    report["evaluation_end"] = (
        recent["target_date"].max().date()
    )

    return report


# ==========================================
# MONITORING SUMMARY
# ==========================================

def create_summary(drift, performance, recent):

    significant = int(
        (
            drift["drift_status"]
            == "Significant Drift"
        ).sum()
    )

    moderate = int(
        (
            drift["drift_status"]
            == "Moderate Drift"
        ).sum()
    )

    stable = int(
        (
            drift["drift_status"]
            == "Stable"
        ).sum()
    )

    insufficient = int(
        (
            drift["drift_status"]
            == "Insufficient Data"
        ).sum()
    )

    model_rmse = performance.loc[
        performance["model"] == "Optimized Model",
        "rmse"
    ].iloc[0]

    baseline_rmse = performance.loc[
        performance["model"] == "Persistence Baseline",
        "rmse"
    ].iloc[0]

    if significant > 0 or model_rmse > baseline_rmse:

        status = "Review Required"

    elif moderate > 0 or insufficient > 0:

        status = "Warning"

    else:

        status = "Healthy"

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).normalize().tz_localize(None)

    latest = recent["target_date"].max()

    return pd.DataFrame([{

        "monitoring_time": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_features": len(drift),

        "stable_features": stable,

        "moderate_drift_features": moderate,

        "significant_drift_features": significant,

        "insufficient_data_features": insufficient,

        "model_rmse": model_rmse,

        "baseline_rmse": baseline_rmse,

        "latest_observation": latest.date(),

        "data_age_days": (today - latest).days,

        "monitoring_status": status

    }])


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("MODEL MONITORING AND DATA DRIFT")
    print("=" * 65)

    bundle, reference, recent = load_data()

    drift = detect_drift(
        bundle,
        reference,
        recent
    )

    performance = monitor_performance(
        bundle,
        recent
    )

    summary = create_summary(
        drift,
        performance,
        recent
    )

    drift.round(4).to_csv(
        DRIFT_FILE,
        index=False
    )

    performance.round(4).to_csv(
        PERFORMANCE_FILE,
        index=False
    )

    summary.round(4).to_csv(
        SUMMARY_FILE,
        index=False
    )

    print("\nDATA DRIFT REPORT")
    print("-" * 60)

    print(
        drift[
            ["feature", "psi", "drift_status"]
        ].round(4).to_string(index=False)
    )

    print("\nMODEL PERFORMANCE")
    print("-" * 60)

    print(
        performance.round(4).to_string(
            index=False
        )
    )

    print("\nMONITORING SUMMARY")
    print("-" * 60)

    print(summary.to_string(index=False))

    print("\nSaved Reports:")

    print(DRIFT_FILE)
    print(PERFORMANCE_FILE)
    print(SUMMARY_FILE)

    print("\n" + "=" * 65)
    print("MODEL MONITORING COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
