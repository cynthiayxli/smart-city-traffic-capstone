import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np

script_dir = Path(__file__).resolve().parent
default_input = script_dir / "Metro_Interstate_Traffic_Volume.csv"

# --------------------------------------------------------------------------- #
# Configure Logger
# --------------------------------------------------------------------------- #

log_file = script_dir / "pipeline.log"
log_format = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

def setup_logging(log_file = log_file, console_level=logging.DEBUG, file_mode="w"):
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    formatter = logging.Formatter(log_format)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode=file_mode)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

logger = logging.getLogger(__name__)

class PipelineError(Exception):
    """raised when the pipeline cannot complete"""

class SchemaValidationError(PipelineError):
    """raised when the input does not match the expected schema"""


# --------------------------------------------------------------------------- #
# Expected Table/File Structure
# --------------------------------------------------------------------------- #
EXPECTED_COLUMNS = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]
CATEGORICAL_COLUMNS = ["holiday", "weather_main", "weather_description"]
NUMERIC_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]
IMPUTE_COLUMNS = ["temp", "rain_1h", "snow_1h", "clouds_all"]  # traffic_volume is the target: never imputed
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
PLAUSIBLE_RANGES = {
    "temp": (200.0, 330.0),        # Kelvin
    "rain_1h": (0.0, 500.0),       # mm per hour
    "snow_1h": (0.0, 500.0),       # mm per hour
    "clouds_all": (0.0, 100.0),    # percent
    "traffic_volume": (0.0, np.inf),
}

# --------------------------------------------------------------------------- #
# 1. Load the raw CSV file
# --------------------------------------------------------------------------- #
def load_raw_data(path):
    try:
        df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    except FileNotFoundError as exc:
        raise PipelineError(f"{path} not found.") from exc
    except pd.errors.EmptyDataError as exc:
        raise PipelineError(f"Input file is empty: {path}") from exc
    logger.info("Loaded %s: %d rows, %d columns.", path, df.shape[0], df.shape[1])
    return df

# --------------------------------------------------------------------------- #
# 2. Validate data schema
# --------------------------------------------------------------------------- #
def validate_schema(df):
    """Check that every expected column is present. Extra columns are reported."""
    if df.empty:
        raise SchemaValidationError("Dataset has no rows.")

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing expected columns: {missing}")

    extra = [col for col in df.columns if col not in EXPECTED_COLUMNS]
    if extra:
        logger.warning("Schema validation: %d unexpected column(s) will be ignored: %s", len(extra), extra)

    duplicated_names = df.columns[df.columns.duplicated()].tolist()
    if duplicated_names:
        raise SchemaValidationError(f"Duplicate column names found: {duplicated_names}")

    logger.info("Schema validation passed: all %d expected columns present.", len(EXPECTED_COLUMNS))
    return df[EXPECTED_COLUMNS].copy()