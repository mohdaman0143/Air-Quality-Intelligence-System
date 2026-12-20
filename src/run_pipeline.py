
from pathlib import Path
from datetime import datetime, timezone

import subprocess
import sys
import logging
import time
import argparse

import pandas as pd

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = ROOT / "logs"
REPORT_DIR = ROOT / "reports"

LOG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

LOG_FILE = LOG_DIR / f"pipeline_{RUN_ID}.log"

REPORT_FILE = (
    REPORT_DIR / "pipeline_execution_report.csv"
)

# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_FILE,
            encoding="utf-8"
        ),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("air_quality_pipeline")

# ==========================================
# PIPELINE STEPS
# ==========================================
'''
PIPELINE_STEPS = [

    (
        "Advanced Feature Engineering",
        "src/features_v2.py"
    ),

    (
        "Optimized PM2.5 Prediction",
        "src/predict_v2.py"
    ),

    (
        "Cloud Database Connection",
        "src/cloud_database.py"
    ),

    (
        "Cloud Database Migration",
        "src/migrate_cloud_data.py"
    )

]
'''



PIPELINE_STEPS = [

    (
        "Advanced Feature Engineering",
        "src/features_v2.py"
    ),

    (
        "Optimized PM2.5 Prediction",
        "src/predict_v2.py"
    ),

    (
        "Model Monitoring and Data Drift",
        "src/monitor_model.py"
    ),

    (
        "Cloud Database Connection",
        "src/cloud_database.py"
    ),

    (
        "Cloud Database Migration",
        "src/migrate_cloud_data.py"
    ),

    (
        "Cloud Monitoring Upload",
        "src/upload_monitoring.py"
    )

]


# ==========================================
# VALIDATE PIPELINE FILES
# ==========================================

def validate_files(steps):

    for name, script in steps:

        script_path = ROOT / script

        if not script_path.exists():

            raise FileNotFoundError(
                f"Missing script: {script}"
            )

        logger.info(f"Verified: {script}")

    model_file = (
        ROOT / "models/pm25_model_optimized_v2.pkl"
    )

    if not model_file.exists():

        raise FileNotFoundError(
            "Optimized model is missing. "
            "Run model tuning first."
        )

# ==========================================
# EXECUTE INDIVIDUAL STEP
# ==========================================

def run_step(step_name, script):

    start_time = time.perf_counter()

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    logger.info("=" * 60)
    logger.info(f"STARTING: {step_name}")
    logger.info("=" * 60)

    status = "SUCCESS"
    return_code = -1

    try:

        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / script)
            ],
            cwd=ROOT,
            check=False
        )

        return_code = result.returncode

        if return_code != 0:
            status = "FAILED"

    except Exception as error:

        status = "FAILED"

        logger.error(
            f"Execution error: {type(error).__name__}"
        )

    duration = round(
        time.perf_counter() - start_time,
        2
    )

    logger.info(f"Status: {status}")
    logger.info(f"Duration: {duration} seconds")

    return {

        "run_id": RUN_ID,

        "step": step_name,

        "script": script,

        "status": status,

        "return_code": return_code,

        "duration_seconds": duration,

        "started_at": started_at,

        "completed_at": datetime.now(
            timezone.utc
        ).isoformat()

    }

# ==========================================
# SAVE PIPELINE REPORT
# ==========================================

def save_report(results):

    report = pd.DataFrame(results)

    report.to_csv(
        REPORT_FILE,
        mode="a",
        header=not REPORT_FILE.exists(),
        index=False
    )

    return report

# ==========================================
# MAIN PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--upload",
        action="store_true",
        help="Replace cloud dataset snapshots"
    )

    args = parser.parse_args()

    steps = PIPELINE_STEPS.copy()

    if not args.upload:

       # steps = steps[:-1]
        steps = steps[:-2]

        logger.info(
            "Cloud upload disabled. "
            "Use --upload to enable it."
        )

    pipeline_start = time.perf_counter()

    logger.info("=" * 65)
    logger.info("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    logger.info("AUTOMATED DATA PIPELINE")
    logger.info("=" * 65)

    logger.info(f"Run ID: {RUN_ID}")

    validate_files(steps)

    results = []

    for step_name, script in steps:

        result = run_step(
            step_name,
            script
        )

        results.append(result)

        if result["status"] == "FAILED":

            logger.error(
                f"Pipeline stopped at: {step_name}"
            )

            break

    report = save_report(results)

    successful = int(
        (report["status"] == "SUCCESS").sum()
    )

    failed = int(
        (report["status"] == "FAILED").sum()
    )

    total_duration = round(
        time.perf_counter() - pipeline_start,
        2
    )

    logger.info("=" * 65)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("=" * 65)

    print(
        report[
            [
                "step",
                "status",
                "duration_seconds"
            ]
        ].to_string(index=False)
    )

    logger.info(f"Successful Steps: {successful}")
    logger.info(f"Failed Steps: {failed}")
    logger.info(f"Total Duration: {total_duration}s")
    logger.info(f"Log File: {LOG_FILE}")
    logger.info(f"Report File: {REPORT_FILE}")

    if failed == 0:

        logger.info(
            "AUTOMATED PIPELINE COMPLETED SUCCESSFULLY"
        )

    else:

        logger.error("PIPELINE EXECUTION FAILED")

        sys.exit(1)


if __name__ == "__main__":
    main()
