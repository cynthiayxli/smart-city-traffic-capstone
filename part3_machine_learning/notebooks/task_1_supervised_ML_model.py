import logging
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, mean_absolute_error, r2_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "part2_python")) 

from pipeline import clean_data, default_input, PipelineError, setup_logging
from feature_engineering import engineer_features, FeatureEngineeringError

logger = logging.getLogger(__name__)

models_dir = repo_root / "part3_machine_learning" / "models"
log_file = repo_root / "part3_machine_learning" / "supervised_models.log"

class ModelingError(Exception):
    """raised when the data or models cannot support the requested step"""

for name in ("pipeline", "feature_engineering"):    #keep Part 2 cleaning messages out of log
    logging.getLogger(name).setLevel(logging.ERROR)


# --------------------------------------------------------------------------- #
# Load data from part 2
# --------------------------------------------------------------------------- #
def load_data():
    clean = clean_data(default_input)
    df = engineer_features(clean.copy())
    df["weather_main"] = clean["weather_main"]
    df["is_holiday"] = (df["holiday"] != "None").astype(int)     # holiday flag
    df = df.sort_values("date_time").reset_index(drop=True)
    logger.info("Data loaded: %d rows from %s to %s.", len(df), df["date_time"].min().date(), df["date_time"].max().date())
    logger.info("Holiday rows flagged: %d (%.2f%% of rows).", df["is_holiday"].sum(), df["is_holiday"].mean()*100)
    return df

# --------------------------------------------------------------------------- #
# Add Congestion Category and Accident-risk label
# --------------------------------------------------------------------------- #
# Congestion category (data-driven quartiles of traffic_volume)
def add_proxy_label(df):
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values

    def bucket(v):
        if v <= q1:
            return "Low"
        elif v <= q2:
            return "Medium"
        elif v <= q3:
            return "High"
        return "Severe"

    df["congestion_category"] = df["traffic_volume"].apply(bucket)

    # Proxy accident-risk label
    # High risk = severe/low-visibility weather conditions occurring
    # together with High/Severe congestion.

    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    SEVERE_WEATHER = ["Thunderstorm","Snow","Squall"]      # added definition

    risky_weather = (
        df["weather_main"].isin(SEVERE_WEATHER)
        | (df["is_low_visibility"] == 1)
    )

    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Proxy label created: high_risk = 1 for %d rows (%.1f%%).", df["high_risk"].sum(), df["high_risk"].mean()*100)

    if df["high_risk"].mean() in (0.0, 1.0):
        raise ModelingError("high_risk has only 1 class so classifier cannot be trained.")
    return df
    

# --------------------------------------------------------------------------- #
# Feature set
# --------------------------------------------------------------------------- #

def build_features(df):
    weather_columns = [c for c in df.columns
                    if c.startswith("weather_") and c not in ("weather_main", "weather_description")]

    features = (["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
                "is_weekend", "is_holiday"]
                + weather_columns
                + ["temp_c_scaled", "clouds_all_scaled", "rain_1h_log1p",
                "is_raining", "is_snowing", "is_freezing", "is_high_temp", "is_low_visibility"])

    logger.info("Feature set ready: %d features.", len(features))
    logger.debug("Features: %s", features)
    return features

# --------------------------------------------------------------------------- #
# Split data - 80% train, 20% test
# --------------------------------------------------------------------------- #
def split_by_time(df):
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    shift = test["high_risk"].mean() - train["high_risk"].mean()
    if abs(shift) > 0.02:
        logger.warning("high_risk share shifts by %.1f percentage points between train and test. "
                       "Test scores may not match training behaviour.", shift * 100)
    zero_rows = int((train["traffic_volume"] == 0).sum())
    if zero_rows:
        logger.warning("%d training row(s) have zero traffic and are kept as recorded.",zero_rows)
    logger.info("Chronological split: train %d rows (to %s), test %d rows (from %s)", len(train), train["date_time"].max().date(), len(test), test["date_time"].min().date())
    logger.info("high_risk share: train %.1f%%, test %.1f%%.", train["high_risk"].mean()*100, test["high_risk"].mean()*100)
    return train, test

# --------------------------------------------------------------------------- #
# Train 2 classifiers + compare
# --------------------------------------------------------------------------- #
def train_classifiers(train, test, features):
    classifiers_models = {
        "Logistic regression": make_pipeline(StandardScaler(),
                                            LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                                class_weight="balanced_subsample", random_state=42),
    }
    X_train, y_train = train[features], train["high_risk"]
    X_test, y_test = test[features], test["high_risk"]
    #baseline = 1 - y_test.mean()
    logger.info("Accuracy of always predicting 'not high risk': %.3f.", 1 - y_test.mean())
    
    rows = []
    for name, model in classifiers_models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        logger.info("Trained %s in %.1f s.", name, time.perf_counter() - start)
        
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        row =  {"Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred),
                "F1": f1_score(y_test, pred),
                "ROC AUC": roc_auc_score(y_test, proba)}
        rows.append(row)
        logger.info("%s test results: accuracy=%.3f precision=%.3f recall=%.3f f1=%.3f roc_auc=%.3f",
                    name, row["Accuracy"], row["Precision"], row["Recall"], row["F1"], row["ROC AUC"]
                    )
        logger.debug("%s confusion matrix [[TN, FP], [FN, TP]]: %s",
                     name, confusion_matrix(y_test, pred).tolist()
                     )
    return classifiers_models, pd.DataFrame(rows).set_index("Model")

# --------------------------------------------------------------------------- #
# Train 2 regression + compare
# --------------------------------------------------------------------------- #
def train_regressors(train, test, features):
    regression_models = {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=20, n_jobs=-1,
                                               random_state=42),
    }
    X_train, y_train = train[features], train["traffic_volume"]
    X_test, y_test = test[features], test["traffic_volume"]

    rows = []
    for name, model in regression_models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        logger.info("Trained Regressor %s in %.1f s.", name, time.perf_counter() - start)
        pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred)
        train_r2 = r2_score(y_train, model.predict(X_train))
        rows.append({"Model": name, "MAE (vehicles/hr)": mae,
                     "MAE as % of mean": mae / y_test.mean() * 100,
                     "R-squared": r2, "Train R-squared": train_r2})
        logger.info("%s test results: MAE=%.1f vehicles/hr (%.1f%% of mean), R-squared=%.3f "
                    "(train %.3f)", name, mae, mae / y_test.mean() * 100, r2, train_r2)
        logger.debug("%s prediction range: %.0f to %.0f (actual %.0f to %.0f).", name,
                     pred.min(), pred.max(), y_test.min(), y_test.max())
        if r2 < 0:
            logger.warning("%s is worse than always predicting the mean (R-squared %.3f).", name, r2)
        if train_r2 - r2 > 0.05:
            logger.warning("%s may be overfitting: train R-squared %.3f vs test %.3f.",
                           name, train_r2, r2)
    return regression_models, pd.DataFrame(rows).set_index("Model")



# --------------------------------------------------------------------------- #
# Save models
# --------------------------------------------------------------------------- #
def save_outputs(models, results, prefix, metrics_name):
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        for name, model in models.items():
            path = models_dir / f"{prefix}_{name.lower().replace(' ', '_')}.joblib"
            joblib.dump(model, path, compress=3)
            logger.info("Saved model: %s", path)
        metrics_path = models_dir / metrics_name
        results.to_csv(metrics_path)
        logger.info("Saved metrics: %s", metrics_path)
    except OSError as exc:
        raise ModelingError(f"Could not save outputs to {models_dir}: {exc}") from exc

# --------------------------------------------------------------------------- #
# Run models
# --------------------------------------------------------------------------- #
def run_supervised_models():
    logger.info("=== Supervised models run started ===")
    df = add_proxy_label(load_data())
    features = build_features(df)
    train, test = split_by_time(df)

    logger.info("--- Classification: proxy accident risk ---")
    classifiers_models, results = train_classifiers(train, test, features)
    save_outputs(classifiers_models, results, "classifier", "classification_metrics.csv")

    logger.info("--- Regression: %s ---", "traffic_volume")
    regression_models, results = train_regressors(train, test, features)
    save_outputs(regression_models, results, "regression", "regression_metrics.csv")
    logger.info("=== Supervised models run ended ===")


def main():
    setup_logging(log_file=log_file, debug="--debug" in sys.argv[1:])
    try:
        run_supervised_models()
    except PipelineError as exc:
        logger.error("Cleaning stage failed: %s", exc, exc_info=True)
        return 1
    except (FeatureEngineeringError, ModelingError) as exc:
        logger.error("Supervised models failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error, supervised models aborted: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())