import logging
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "part2_python"))
sys.path.insert(0, str(repo_root / "part3_machine_learning" / "notebooks"))   

from pipeline import PipelineError, setup_logging
from feature_engineering import FeatureEngineeringError
import task_1_supervised_ML_model as supervised

logger = logging.getLogger(__name__)

models_dir = repo_root / "part3_machine_learning" / "models"
log_file = repo_root / "part3_machine_learning" / "model_api.log"

MODEL_FILE = "regression_random_forest.joblib"     # saved by the Task 1
HOST, PORT = "127.0.0.1", 8000
LOW_VISIBILITY = ("Fog", "Mist", "Haze", "Smoke")

state = {}      


class ServingError(Exception):
    """raised when the model or its settings cannot be loaded"""


for name in ("pipeline", "feature_engineering"):    # keep Part 2 cleaning messages out of the log
    logging.getLogger(name).setLevel(logging.ERROR)

app = FastAPI(title="Traffic volume prediction API",
              description="Mock up deployment of the Task 1 random forest. Predicts hourly traffic volume "
                          "on the Metro Interstate corridor from the date, time and weather.")


# --------------------------------------------------------------------------- #
# Input and output
# --------------------------------------------------------------------------- #
class TrafficRequest(BaseModel):
    date_time: datetime = Field(description="Date and hour of the journey, e.g. 2018-05-14T08:00:00")
    weather: Literal["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain", "Smoke", "Snow",
                     "Squall", "Thunderstorm"] = "Clear"
    temp_c: float = Field(10.0, ge=-50, le=50, description="Temperature in degrees Celsius")
    rain_mm: float = Field(0.0, ge=0, description="Rain in the last hour (mm)")
    snow_mm: float = Field(0.0, ge=0, description="Snow in the last hour (mm)")
    clouds_pct: int = Field(0, ge=0, le=100, description="Cloud cover (%)")
    holiday: bool = False


class TrafficPrediction(BaseModel):
    predicted_traffic_volume: int
    unit: str = "vehicles per hour"
    model: str = "Random forest regression (Task 1)"


# --------------------------------------------------------------------------- #
# Load the model and rebuild the Task 1 features for one request
# --------------------------------------------------------------------------- #
def load_artifacts():
    df = supervised.load_data()                      
    state["features"] = supervised.build_features(df)
    state["temp_mean"], state["temp_std"] = float(df["temp_c"].mean()), float(df["temp_c"].std(ddof=0))
    state["cloud_min"], state["cloud_max"] = float(df["clouds_all"].min()), float(df["clouds_all"].max())

    path = models_dir / MODEL_FILE
    if not path.exists():
        raise ServingError(f"Model file not found: {path}. Run task_1_supervised_ML_model.py first.")
    try:
        state["model"] = joblib.load(path)
    except Exception as exc:
        raise ServingError(f"Could not load {path}: {exc}") from exc
    logger.info("Loaded %s with %d features.", path.name, len(state["features"]))


def build_row(req):
    t = req.date_time
    row = dict.fromkeys(state["features"], 0)
    row.update(
        hour_sin=math.sin(2 * math.pi * t.hour / 24), hour_cos=math.cos(2 * math.pi * t.hour / 24),
        dow_sin=math.sin(2 * math.pi * t.weekday() / 7), dow_cos=math.cos(2 * math.pi * t.weekday() / 7),
        month_sin=math.sin(2 * math.pi * (t.month - 1) / 12), month_cos=math.cos(2 * math.pi * (t.month - 1) / 12),
        is_weekend=int(t.weekday() >= 5), is_holiday=int(req.holiday),
        temp_c_scaled=(req.temp_c - state["temp_mean"]) / state["temp_std"],
        clouds_all_scaled=(req.clouds_pct - state["cloud_min"]) / (state["cloud_max"] - state["cloud_min"]),
        rain_1h_log1p=math.log1p(req.rain_mm),
        is_raining=int(req.rain_mm > 0), is_snowing=int(req.snow_mm > 0),
        is_freezing=int(req.temp_c < 0), is_high_temp=int(req.temp_c + 273.15 > 292),
        is_low_visibility=int(req.weather in LOW_VISIBILITY),
    )
    column = f"weather_{req.weather}"
    row[column if column in row else "weather_Other"] = 1      # rare types were grouped as Other in training
    return pd.DataFrame([row], columns=state["features"])


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health")
def health():
    return {"status": "ok" if "model" in state else "model not loaded"}


@app.post("/predict", response_model=TrafficPrediction)
def predict(req: TrafficRequest):
    try:
        volume = max(0, round(float(state["model"].predict(build_row(req))[0])))
    except Exception as exc:
        logger.error("Prediction failed for %s: %s", req.model_dump(mode="json"), exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Prediction failed, see model_api.log.") from exc
    logger.info("Predicted %d vehicles/hr for %s (%s).", volume, req.date_time, req.weather)
    return TrafficPrediction(predicted_traffic_volume=volume)


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def main():
    setup_logging(log_file=log_file, debug="--debug" in sys.argv[1:])
    try:
        load_artifacts()
        logger.info("Starting API at http://%s:%d (interactive docs at /docs)", HOST, PORT)
        uvicorn.run(app, host=HOST, port=PORT, log_config=None)
    except PipelineError as exc:
        logger.error("Cleaning stage failed: %s", exc, exc_info=True)
        return 1
    except (FeatureEngineeringError, supervised.ModelingError, ServingError) as exc:
        logger.error("API could not start: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error. API stopped: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
