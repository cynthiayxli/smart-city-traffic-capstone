import logging
import sys
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "part2_python"))

from pipeline import PipelineError, setup_logging
from feature_engineering import FeatureEngineeringError
import task_1_supervised_ML_model as supervised
import task_3_deep_learning_with_explainability as deep

logger = logging.getLogger(__name__)

models_dir = repo_root / "part3_machine_learning" / "models"
mlflow_dir = repo_root / "part3_machine_learning" / "mlflow"
log_file = repo_root / "part3_machine_learning" / "mlflow_tracking.log"

used_experiments = set() 

class TrackingError(Exception):
    """raised when the tracking step cannot continue"""

for name in ("pipeline", "feature_engineering", "shap", "mlflow"):    #keep Part 2 cleaning messages out of log + shap
    logging.getLogger(name).setLevel(logging.ERROR)

metric_names = {"MAE (vehicles/hr)": "mae", "MAE as % of mean": "mae_pct_of_mean",
                "R-squared": "r2", "Train R-squared": "train_r2", "ROC AUC": "roc_auc"}

# --------------------------------------------------------------------------- #
# MLflow
# --------------------------------------------------------------------------- #
def start_tracking():
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(mlflow_dir / 'mlflow.db').as_posix()}")
    logger.info("MLflow tracking store: %s", mlflow_dir / 'mlflow.db')

def use_experiment(name):
    if name not in used_experiments:
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=(mlflow_dir / "artifacts" / name).as_uri())
        else:
            earlier = len(mlflow.search_runs(experiment_names=[name]))
            logger.warning("Experiment '%s' already has %d run(s) from an earlier run of this script; "
                           "new runs are added next to them.", name, earlier)
        used_experiments.add(name)
    mlflow.set_experiment(name)


def model_params(model):
    estimator = model[-1] if hasattr(model, "steps") else model
    return {"model_type": type(estimator).__name__, **estimator.get_params()}

def log_run(experiment, run_name, params, metrics, data_info, log_model, files=()):
    use_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({**params, **data_info})
        mlflow.log_metrics(metrics)
        mlflow.set_tag("split", "chronological 80/20")
        version = log_model().registered_model_version      # None when the model is not registered
        for path in files:
            if path.exists():
                mlflow.log_artifact(str(path))
    logger.info("Logged run '%s' in experiment '%s': %s", run_name, experiment,
                ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
    return {"experiment": experiment, "run": run_name, "run_id": run.info.run_id,
            "model_version": version, **metrics}

# --------------------------------------------------------------------------- #
# tracking
# --------------------------------------------------------------------------- #
def track_sklearn_models(experiment, models, results, X_test, data_info, register_as=None):
    rows = []
    for name, model in models.items():
        metrics = {metric_names.get(col, col.lower()): value for col, value in results.loc[name].items()}
        sample = X_test.head(5).astype("float64")       # floats, so the saved schema accepts missing values
        signature = infer_signature(sample, model.predict(sample))
        rows.append(log_run(experiment, name, model_params(model), metrics, data_info,
                            log_model=lambda m=model, s=signature: mlflow.sklearn.log_model(
                                m, name="model", signature=s, serialization_format="cloudpickle",
                                registered_model_name=register_as)))
    return rows


def track_neural_network(train, test, features, data_info):
    X_train, y_train = train[features].to_numpy("float32"), train["traffic_volume"].to_numpy()
    X_test, y_test = test[features].to_numpy("float32"), test["traffic_volume"].to_numpy()
    model = deep.train_network(X_train, y_train)
    results = deep.evaluate(model, X_train, y_train, X_test, y_test).iloc[0]
    params = {"model_type": "Keras neural network",
              "hidden_units": "-".join(str(layer.units) for layer in model.layers[:-1]),
              "epochs_run": len(model.history.history["loss"])}
    metrics = {metric_names.get(col, col.lower()): results[col]
               for col in ("MAE (vehicles/hr)", "MAE as % of mean", "R-squared", "Train R-squared")}
    return log_run("traffic-volume-regression", "Neural network", params, metrics, data_info,
                   log_model=lambda: mlflow.keras.log_model(model, name="model",
                                                            registered_model_name="traffic-volume-model"),
                   files=[models_dir / "shap_importance.png", models_dir / "shap_importance.csv"])

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #

def run_tracking():
    logger.info("=== MLflow tracking run started ===")
    df = supervised.add_proxy_label(supervised.load_data())
    features = supervised.build_features(df)
    train, test = supervised.split_by_time(df)
    data_info = {"n_train_rows": len(train), "n_test_rows": len(test), "n_features": len(features)}
    start_tracking()

    rows = []

    logger.info("--- Experiment: high-risk-classification ---")
    classifiers_models, results = supervised.train_classifiers(train, test, features)
    rows += track_sklearn_models("high-risk-classification", classifiers_models, results, test[features], data_info)

    logger.info("--- Experiment: traffic-volume-regression ---")
    regression_models, results = supervised.train_regressors(train, test, features)
    rows += track_sklearn_models("traffic-volume-regression", regression_models, results, test[features], data_info, register_as="traffic-volume-model")

    rows.append(track_neural_network(train, test, features, data_info))

    try:
        summary_path = mlflow_dir / "runs_summary.csv"
        summary = pd.DataFrame(rows).round(4)
        summary["model_version"] = summary["model_version"].astype("Int64")
        summary.to_csv(summary_path, index=False)
        logger.info("Saved summary of %d runs: %s", len(rows), summary_path)
    except OSError as exc:
        raise TrackingError(f"Could not save the runs summary to {mlflow_dir}: {exc}") from exc
    logger.info("=== MLflow tracking run ended ===")


def main():
    setup_logging(log_file=log_file, debug="--debug" in sys.argv[1:])
    try:
        run_tracking()
    except PipelineError as exc:
        logger.error("Cleaning stage failed: %s", exc, exc_info=True)
        return 1
    except (FeatureEngineeringError, supervised.ModelingError, deep.ModelingError, TrackingError, MlflowException) as exc:
        logger.error("MLflow tracking failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error. MLflow tracking aborted: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())