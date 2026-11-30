import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "part2_python"))
sys.path.insert(0, str(repo_root / "part3_machine_learning" / "notebooks"))   # Task 1 script lives there

from pipeline import PipelineError, setup_logging
from feature_engineering import FeatureEngineeringError
import task_1_supervised_ML_model as supervised

logger = logging.getLogger(__name__)

models_dir = repo_root / "part3_machine_learning" / "models"
output_dir = repo_root / "part3_machine_learning" / "monitoring"
log_file = repo_root / "part3_machine_learning" / "monitoring.log"

MODEL_FILE = "regression_random_forest.joblib"
BASELINE_FILE = "regression_metrics.csv"      
BASELINE_ROW, BASELINE_COLUMN = "Random forest", "MAE (vehicles/hr)"
MIN_HOURS = 300            # smallest window (hours) that gets checked
ERROR_ALERT_RATIO = 1.25   # alert when a month's error is over 1.25 times the recorded error
PSI_DRIFT = 0.25           # conventional cut-off for a large shift in a distribution
RARE_WEATHER = 100         # weather types with fewer rows than this are grouped as Other (as in training)

# feature to monitor -> number of quantile bins (None means use its values as categories)
monitored = {"temp_c": 10, "clouds_all": None, "weather_group": None, "is_raining": None}


class MonitoringError(Exception):
    """raised when monitoring cannot run"""


for name in ("pipeline", "feature_engineering"):    # keep Part 2 cleaning messages out of the log
    logging.getLogger(name).setLevel(logging.ERROR)


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def psi(reference, current, bins=None):
    if bins:
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))[1:-1]
        reference, current = np.digitize(reference, edges), np.digitize(current, edges)
    ref = pd.Series(reference).value_counts(normalize=True)
    cur = pd.Series(current).value_counts(normalize=True)
    values = ref.index.union(cur.index)
    ref = ref.reindex(values, fill_value=0).clip(lower=1e-4)
    cur = cur.reindex(values, fill_value=0).clip(lower=1e-4)
    return float(((cur - ref) * np.log(cur / ref)).sum())


def read_baseline():
    path = models_dir / BASELINE_FILE
    if not path.exists():
        raise MonitoringError(f"Baseline file not found: {path}. Run task_1_supervised_ML_model.py first.")
    return float(pd.read_csv(path, index_col=0).loc[BASELINE_ROW, BASELINE_COLUMN])


def load_model():
    path = models_dir / MODEL_FILE
    if not path.exists():
        raise MonitoringError(f"Model file not found: {path}. Run task_1_supervised_ML_model.py first.")
    return joblib.load(path)


def prepare(train, production):
    """Group rare weather types as Other, as in training, so both periods use the same categories."""
    keep = train["weather_main"].value_counts()
    keep = keep[keep >= RARE_WEATHER].index
    for df in (train, production):
        df["weather_group"] = df["weather_main"].where(df["weather_main"].isin(keep), "Other")


def error_drift(production, features, model, baseline):
    """Model error for each calendar month of the production period, against the recorded baseline."""
    predicted = pd.Series(model.predict(production[features]), index=production.index)
    error = (predicted - production["traffic_volume"]).abs()
    rows = []
    for month, hours in error.groupby(production["date_time"].dt.to_period("M")):
        if len(hours) < MIN_HOURS:
            logger.warning("Skipped %s: only %d production hours (need %d).", month, len(hours), MIN_HOURS)
            continue
        ratio = hours.mean() / baseline
        status = "ALERT" if ratio > ERROR_ALERT_RATIO else "OK"
        rows.append({"window": str(month), "hours": len(hours), "mae": round(hours.mean(), 1),
                     "baseline_mae": round(baseline, 1), "ratio": round(ratio, 2), "status": status})
        logger.info("%s error: MAE %.0f (%.2f x baseline) -> %s", month, hours.mean(), ratio, status)
    return pd.DataFrame(rows)


def feature_drift(train, production):
    """How far each monitored input has moved between the training period and the production period."""
    rows = []
    for feature, bins in monitored.items():
        value = psi(train[feature], production[feature], bins)
        status = "DRIFT" if value > PSI_DRIFT else "OK"
        rows.append({"feature": feature, "psi": round(value, 3), "status": status})
        logger.info("%s drift: PSI %.3f -> %s", feature, value, status)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def run_monitoring(simulate):
    logger.info("=== Monitoring run started%s ===", " (simulated drift)" if simulate else "")
    baseline = read_baseline()
    model = load_model()
    df = supervised.add_proxy_label(supervised.load_data())
    features = supervised.build_features(df)
    train, production = supervised.split_by_time(df)      
    logger.info("Baseline: recorded test MAE %.1f vehicles/hr. Error alert above %.2f x baseline, "
                "feature drift above PSI %.2f.", baseline, ERROR_ALERT_RATIO, PSI_DRIFT)

    prepare(train, production)
    if simulate:       
        logger.warning("SIMULATION: traffic volume x0.7 and temp_c +10 applied to the production data.")
        production = production.assign(traffic_volume=production["traffic_volume"] * 0.7,
                                       temp_c=production["temp_c"] + 10)
    errors = error_drift(production, features, model, baseline)     
    drift = feature_drift(train, production)
    if errors.empty:
        raise MonitoringError("Not enough data to check.")

    suffix = "_simulated" if simulate else ""
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        errors.to_csv(output_dir / f"error_drift{suffix}.csv", index=False)
        drift.to_csv(output_dir / f"feature_drift{suffix}.csv", index=False)
    except OSError as exc:
        raise MonitoringError(f"Could not save results to {output_dir}: {exc}") from exc

    alerts = errors.loc[errors["status"] == "ALERT", "window"].tolist()
    drifted = drift.loc[drift["status"] == "DRIFT", "feature"].tolist()
    if alerts:
        logger.warning("Prediction error is above the threshold in %d of %d months: %s",
                       len(alerts), len(errors), ", ".join(alerts))
    if drifted:
        logger.warning("Feature drift (PSI above %.2f) in: %s", PSI_DRIFT, ", ".join(drifted))
    logger.info("Saved results to %s", output_dir)

    print("Prediction error by month (baseline MAE %.0f vehicles/hr, alert above %.2f x)" % (baseline, ERROR_ALERT_RATIO))
    print(errors.to_string(index=False), end="\n\n")
    print("Feature drift, production period against training period (PSI, drift above %.2f)" % PSI_DRIFT)
    print(drift.to_string(index=False))
    logger.info("=== Monitoring run ended ===")


def main():
    parser = argparse.ArgumentParser(description="Check the traffic volume model for error and feature drift.")
    parser.add_argument("--simulate", action="store_true", help="apply an artificial shift to show the checks firing")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    setup_logging(log_file=log_file, debug=args.debug)
    try:
        run_monitoring(args.simulate)
    except PipelineError as exc:
        logger.error("Cleaning stage failed: %s", exc, exc_info=True)
        return 1
    except (FeatureEngineeringError, supervised.ModelingError, MonitoringError) as exc:
        logger.error("Monitoring failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error. Monitoring aborted: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
