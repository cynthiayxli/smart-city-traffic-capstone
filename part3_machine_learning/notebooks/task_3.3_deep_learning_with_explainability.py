import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")     # hide TensorFlow start-up messages

import keras
import matplotlib
matplotlib.use("Agg")                                  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, r2_score

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "part2_python"))

from pipeline import clean_data, default_input, PipelineError, setup_logging
from feature_engineering import engineer_features, FeatureEngineeringError

logger = logging.getLogger(__name__)

models_dir = repo_root / "part3_machine_learning" / "models"
log_file = repo_root / "part3_machine_learning" / "deep_learning.log"

class ModelingError(Exception):
    """raised when the data or models cannot support the requested step"""

for name in ("pipeline", "feature_engineering", "shap"):    #keep Part 2 cleaning messages out of log + shap
    logging.getLogger(name).setLevel(logging.ERROR)

# --------------------------------------------------------------------------- #
# Load data from part 2
# --------------------------------------------------------------------------- #
def load_data():
    clean = clean_data(default_input)
    df = engineer_features(clean.copy())
    df["is_holiday"] = (df["holiday"] != "None").astype(int)     # holiday flag
    df = df.sort_values("date_time").reset_index(drop=True)  
    logger.info("Data loaded: %d rows from %s to %s.", len(df), df["date_time"].min().date(), df["date_time"].max().date())
    logger.info("Holiday rows flagged: %d (%.2f%% of rows).", df["is_holiday"].sum(), df["is_holiday"].mean()*100)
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
    zero_rows = int((train["traffic_volume"] == 0).sum())
    if zero_rows:
        logger.warning("%d training row(s) have zero traffic and are kept as recorded.",zero_rows)
    logger.info("Chronological split: train %d rows (to %s), test %d rows (from %s)", len(train), train["date_time"].max().date(), len(test), test["date_time"].min().date())
    return train, test

# --------------------------------------------------------------------------- #
# Neural network
# --------------------------------------------------------------------------- #
def train_network(X_train, y_train):
    keras.utils.set_random_seed(42)
    model = keras.Sequential([keras.Input(shape=(X_train.shape[1],)),
                              keras.layers.Dense(64, activation="relu"),
                              keras.layers.Dense(32, activation="relu"),
                              keras.layers.Dense(1)])
    model.compile(optimizer="adam", loss="mse")
    # validation_split holds out the LAST 10% of the training rows, so it stays chronological
    stop = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    history = model.fit(X_train, y_train / 1000, validation_split=0.1,
                        epochs=100, batch_size=256, callbacks=[stop], verbose=0)
    epochs_run = len(history.history["loss"])
    logger.info("Neural network trained for %d epochs (best validation loss %.4f).",
                epochs_run, min(history.history["val_loss"]))
    if epochs_run == 100:
        logger.warning("Training used all %d epochs without early stopping; it may not have converged.",
                       100)
    return model


def predict(model, X):
    return model.predict(X, verbose=0).ravel() * 1000


def evaluate(model, X_train, y_train, X_test, y_test):
    mae = mean_absolute_error(y_test, predict(model, X_test))
    r2_test = r2_score(y_test, predict(model, X_test))
    r2_train = r2_score(y_train, predict(model, X_train))
    logger.info("Neural network test results: MAE %.0f vehicles/hr (%.1f%% of the mean), "
                "R2 %.3f (train R2 %.3f).", mae, mae / y_test.mean() * 100, r2_test, r2_train)
    if r2_test < 0:
        logger.warning("Test R2 is negative: the network is worse than predicting the mean.")
    if r2_train - r2_test > 0.05:
        logger.warning("Train R2 is %.3f above test R2: the network may be overfitting.", r2_train - r2_test)
    return pd.DataFrame([{"Model": "Neural network", "MAE (vehicles/hr)": mae,
                          "MAE as % of mean": mae / y_test.mean() * 100,
                          "R-squared": r2_test, "Train R-squared": r2_train}])


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def feature_group(feature):
    for prefix, group in (("hour_", "hour of day"), ("dow_", "day of week"),
                          ("month_", "month"), ("weather_", "weather type")):
        if feature.startswith(prefix):
            return group
    return feature


def explain_with_shap(model, X_train, X_test, features):
    rng = np.random.RandomState(42)
    background = X_train[rng.choice(len(X_train), 100, replace=False)]
    sample = X_test[rng.choice(len(X_test), 100, replace=False)]
    logger.info("Running SHAP (Kernel explainer) on %d test hours against %d background hours.",
                len(sample), len(background))
    explainer = shap.KernelExplainer(lambda data: predict(model, data), background)
    shap_values = pd.DataFrame(explainer.shap_values(sample, nsamples=500, silent=True), columns=features)

    grouped = shap_values.T.groupby(feature_group).sum().T
    importance = grouped.abs().mean().sort_values(ascending=False)
    top = ", ".join(f"{name} ({value:.0f})" for name, value in importance.head(6).items())
    logger.info("Mean absolute SHAP value (vehicles/hr), top 6: %s.", top)

    calendar = ["hour of day", "day of week", "month", "is_weekend", "is_holiday"]
    share = importance[calendar].sum() / importance.sum() * 100
    logger.info("Hour, day-of-week, month and weekend/holiday carry %.0f%% of the SHAP importance; "
                "weather and temperature features carry %.0f%%.", share, 100 - share)
    return importance

# --------------------------------------------------------------------------- #
# Save models
# --------------------------------------------------------------------------- #
def save_outputs(model, metrics, importance):
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        model.save(models_dir / "neural_network.keras")
        logger.info("Saved model: %s", models_dir / "neural_network.keras")
        metrics.to_csv(models_dir / "neural_network_metrics.csv")
        importance.rename("mean_abs_shap").to_csv(models_dir / "shap_importance.csv")
        importance.sort_values().plot.barh(figsize=(7,5), color="#4C72B0")
        plt.xlabel("Mean absolute SHAP value (vehicles per hour)")
        plt.title("What drives the neural network's traffic predictions")
        plt.tight_layout()
        plt.savefig(models_dir / "shap_importance.png", dpi=150)
        plt.close()
        logger.info("Saved metrics, SHAP importance table and plot to %s", models_dir)

    except OSError as exc:
        raise ModelingError(f"Could not save outputs to {models_dir}: {exc}") from exc

# --------------------------------------------------------------------------- #
# Run models
# --------------------------------------------------------------------------- #
def run_deep_learning():
    logger.info("=== Deep learning run started ===")
    df = load_data()
    features = build_features(df)
    train, test = split_by_time(df)
    X_train, y_train = train[features].to_numpy("float32"), train["traffic_volume"].to_numpy()
    X_test, y_test = test[features].to_numpy("float32"), test["traffic_volume"].to_numpy()

    logger.info("--- Neural network: predicting %s ---", "traffic_volume")
    model = train_network(X_train, y_train)
    metrics = evaluate(model, X_train, y_train, X_test, y_test)

    logger.info("--- SHAP explainability ---")
    importance = explain_with_shap(model, X_train, X_test, features)
    save_outputs(model, metrics, importance)
    logger.info("=== Deep learning run ended ===")


def main():
    setup_logging(log_file=log_file, debug="--debug" in sys.argv[1:])
    try:
        run_deep_learning()
    except PipelineError as exc:
        logger.error("Cleaning stage failed: %s", exc, exc_info=True)
        return 1
    except (FeatureEngineeringError, ModelingError) as exc:
        logger.error("Deep lelarning failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error deep learning aborted: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())