import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "part2_python"))

from pipeline import setup_logging

logger = logging.getLogger(__name__)

output_dir = repo_root / "part3_machine_learning" / "monitoring"
log_file = repo_root / "part3_machine_learning" / "alerting.log"

class AlertingError(Exception):
    """raised when the monitoring results cannot be read"""


for name in ("pipeline",):      # keep Part 2 messages out of the log
    logging.getLogger(name).setLevel(logging.ERROR)


def read_results(simulate):
    suffix = "_simulated" if simulate else ""
    paths = [output_dir / f"error_drift{suffix}.csv", output_dir / f"feature_drift{suffix}.csv"]
    for path in paths:
        if not path.exists():
            flag = " --simulate" if simulate else ""
            raise AlertingError(f"{path.name} not found. Run task_6_monitoring.py{flag} first.")
    try:
        return pd.read_csv(paths[0]), pd.read_csv(paths[1])
    except (OSError, pd.errors.ParserError) as exc:
        raise AlertingError(f"Could not read the monitoring results: {exc}") from exc


def run_alerting(month, simulate):
    errors, drift = read_results(simulate)
    month = month or errors["window"].iloc[-1]                  # default: the most recent month
    row = errors[errors["window"] == month]
    if row.empty:
        raise AlertingError(f"No monitoring result for {month}. Available months: {', '.join(errors['window'])}.")
    row = row.iloc[0]

    alert = row["status"] == "ALERT"
    earlier = errors.loc[(errors["window"] <= month) & (errors["status"] == "ALERT"), "window"].tolist()
    drifted = drift[drift["status"] == "DRIFT"]

    print("STATUS: " + ("ALERT / Requires investigation" if alert else "PASS / Normal"))
    print(f"Month checked: {month}")
    print(f"Prediction error: {row['mae']:.0f} vehicles/hr, {row['ratio']:.2f} x the recorded {row['baseline_mae']:.0f} "
          f"(alert above 1.25 x)")
    if earlier:
        print("Months with an error alert up to this month: " + ", ".join(earlier))
    for _, item in drifted.iterrows():
        print(f"Note: {item['feature']} has drifted (PSI {item['psi']:.3f}, above 0.25). "
              f"Check the data source.")

    if alert:
        logger.warning("ALERT for %s: error %.0f vehicles/hr is %.2f x the baseline.", month, row["mae"], row["ratio"])
    else:
        logger.info("PASS for %s: error %.0f vehicles/hr is %.2f x the baseline.", month, row["mae"], row["ratio"])
    for _, item in drifted.iterrows():
        logger.warning("Feature drift: %s PSI %.3f.", item["feature"], item["psi"])
    return 2 if alert else 0


def main():
    parser = argparse.ArgumentParser(description="Report PASS or ALERT from the monitoring results.")
    parser.add_argument("--month", help="month to check, e.g. 2017-12 (default: the most recent month)")
    parser.add_argument("--simulate", action="store_true", help="read the results of task_6_monitoring.py --simulate")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    setup_logging(log_file=log_file, debug=args.debug)
    try:
        return run_alerting(args.month, args.simulate)
    except AlertingError as exc:
        logger.error("Alerting failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error. Alerting aborted: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())