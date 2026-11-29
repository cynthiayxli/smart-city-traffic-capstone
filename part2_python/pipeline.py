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

def setup_logging(log_file = log_file, debug =False, file_mode="w"):
    level = logging.DEBUG if debug else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)

    formatter = logging.Formatter(log_format)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode=file_mode)
    file_handler.setLevel(level)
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

# --------------------------------------------------------------------------- #
# 3.1 Clean the data - standardise inconsistent categorical values
# --------------------------------------------------------------------------- #
def standardise_categoricals(df):
    casing = {
        "holiday": lambda s: s,                     
        "weather_main": lambda s: s.str.title(),    
        "weather_description": lambda s: s.str.lower(),
    }
    for col in CATEGORICAL_COLUMNS:
        before = df[col].astype("string")
        cleaned = before.str.strip().str.replace(r"\s+", " ", regex=True)
        cleaned = casing[col](cleaned)
        if col == "holiday":
            cleaned = cleaned.where(~cleaned.str.lower().isin(["none", "", "nan"]), "None")
        changed = int((before.fillna("") != cleaned.fillna("")).sum())
        df[col] = cleaned.astype(object)
        if changed:
            logger.warning("Standardised %d value(s) in '%s' (whitespace/casing inconsistencies).", changed, col)
        else:
            logger.info("Standardised '%s': no inconsistent values found.", col)
    return df

# --------------------------------------------------------------------------- #
# 3.2 Clean the data - Parse and validate date/time fields. 
# --------------------------------------------------------------------------- #
def parse_and_validate_datetime(df):
    """Parse date_time, drop unparseable rows, sort chronologically."""
    parsed = pd.to_datetime(df["date_time"], format=DATETIME_FORMAT, errors="coerce")
    bad = int(parsed.isna().sum())
    if bad:
        logger.warning("Dropped %d row(s): date_time could not be parsed with format %s.", bad, DATETIME_FORMAT)
    df = df.assign(date_time=parsed).dropna(subset=["date_time"])
    if df.empty:
        raise PipelineError("No rows left after date/time validation.")

    out_of_order = not df["date_time"].is_monotonic_increasing
    # keeps the original order inside a timestamp
    df = df.sort_values("date_time", kind="stable").reset_index(drop=True)
    if out_of_order:
        logger.warning("Re-ordered rows: date_time was not in chronological order.")

    full_range = pd.date_range(df["date_time"].min(), df["date_time"].max(), freq="h")
    missing_hours = len(full_range.difference(pd.DatetimeIndex(df["date_time"].unique())))
    logger.info("Parsed date_time: %s to %s.", df["date_time"].min(), df["date_time"].max())
    if missing_hours:
        logger.warning("Detected %d missing hourly timestamps in the date range (gaps are not imputed).", missing_hours)
    return df

# ------------------------------------------------------------------------------------------------ #
# 3.3 Clean the data - Identify and remove duplicate rows. Merging logic consistent with Part 1.
# ------------------------------------------------------------------------------------------------ #
def remove_exact_duplicates(df):
    n = int(df.duplicated().sum())
    if n:
        logger.warning("Dropped %d exact duplicate row(s): identical in all columns",n)
        df = df.drop_duplicates().reset_index(drop=True)
    else:
         logger.info("No exact duplicate rows found.")
    return df

def merge_duplicate_hours(df):
    n_extra = int(df.duplicated(subset=["date_time"]).sum())
    if n_extra == 0:
        logger.info("No duplicate hours found.")
        return df

    columns = list(df.columns)
    n_temp_differs = int((df.groupby("date_time")["temp"].nunique() > 1).sum())

    rules = {col: "first" for col in columns if col != "date_time"}
    rules["temp"] = "mean"
    rules["traffic_volume"] = "max"
    df = df.groupby("date_time", as_index=False, sort=False).agg(rules)[columns]

    logger.warning(
        "Merged %d row(s) sharing a date_time into one row per hour: "
        "temp averaged (%d hour(s) had differing values), traffic_volume max, "
        "other columns first record.", n_extra, n_temp_differs)
    return df

# --------------------------------------------------------------------------- #
# 3.4 Clean the data - Detect and handle outliers or impossible values
# --------------------------------------------------------------------------- #
def flag_impossible_values(df):
    """Set physically impossible readings to missing so they can be imputed."""
    for col, (low, high) in PLAUSIBLE_RANGES.items():
        if col == "traffic_volume":
            continue  # handled separately below
        bad = (df[col] < low) | (df[col] > high)
        n_bad = int(bad.sum())
        if n_bad:
            examples = df.loc[bad, col].head(3).tolist()
            logger.warning(
                "Flagged %d impossible value(s) in '%s' outside [%s, %s] (e.g. %s); set to missing for imputation.",
                n_bad, col, low, high, examples)
            df.loc[bad, col] = np.nan
        else:
            logger.info("No impossible values in '%s' (plausible range [%s, %s]).", col, low, high)

    negative_traffic = int((df["traffic_volume"] < 0).sum())
    if negative_traffic:
        logger.warning("Dropped %d row(s): negative traffic_volume.", negative_traffic)
        df = df.loc[df["traffic_volume"] >= 0].reset_index(drop=True)

    zero_traffic = int((df["traffic_volume"] == 0).sum())
    if zero_traffic:
        logger.warning("Flagged %d row(s) with traffic_volume = 0 as a possible sensor outage; "
                       "retained as recorded.", zero_traffic)
    return df

# --------------------------------------------------------------------------- #
# 3.4 Clean the data - Outliers
# --------------------------------------------------------------------------- #
def report_statistical_outliers(df, columns=("temp", "traffic_volume"), k=1.5):
    for col in columns:
        series = df[col].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        n_out = int(((series < low) | (series > high)).sum())
        if n_out:
            logger.warning("%d IQR outlier(s) in '%s' outside [%.1f, %.1f]; retained (plausible extremes).",
                           n_out, col, low, high)
        else:
            logger.info("No IQR outliers in '%s' (fences [%.1f, %.1f]).", col, low, high)
    return df


# ------------------------------------------------------------------------------- #
# 3.4 Clean the data - Impute identified outliers using median where appropriate
# ------------------------------------------------------------------------------- #
def _monthly_fill_value(df, column, month, missing_mask):
    """Median of valid values in the same year-month; fall back to the same
    calendar month in other years, then to the global median."""
    periods = df["date_time"].dt.to_period("M")
    valid = df.loc[(periods == month) & ~missing_mask, column]
    if len(valid) > 0:
        return valid.median(), "same year-month median"

    same_calendar_month = df["date_time"].dt.month == month.month
    valid = df.loc[same_calendar_month & ~missing_mask, column]
    if len(valid) > 0:
        return valid.median(), "same calendar-month median (all years)"

    return df.loc[~missing_mask, column].median(), "global median"

def impute_missing_values(df):
    periods = df["date_time"].dt.to_period("M")
    for col in IMPUTE_COLUMNS:
        missing_mask = df[col].isna()
        n_missing = int(missing_mask.sum())
        if n_missing == 0:
            logger.info("No missing values in '%s'; nothing to impute.", col)
            continue
        
        #Impute missing numeric weather values with the median of their month, calculated and applied month by month
        for month in sorted(periods[missing_mask].unique()):
            fill_value, basis = _monthly_fill_value(df, col, month, missing_mask)
            target = (periods == month) & missing_mask
            df.loc[target, col] = fill_value
            logger.debug("Imputed %d value(s) in '%s' for %s with %.3f (%s).",
                         int(target.sum()), col, month, fill_value, basis)

        logger.warning("Imputed %d missing/invalid value(s) in '%s' using the monthly median.", n_missing, col)

    # categorical gaps
    for col in CATEGORICAL_COLUMNS:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            df[col] = df[col].fillna("Unknown")
            logger.warning("Filled %d missing value(s) in '%s' with 'Unknown'.", n_missing, col)

    remaining = int(df.isna().sum().sum())
    if remaining:
        raise PipelineError(f"{remaining} missing value(s) remain after imputation.")
    logger.info("Missing-value check passed: no nulls remain.")

    df["clouds_all"] = df["clouds_all"].round().astype(int)
    df["traffic_volume"] = df["traffic_volume"].astype(int)
    return df

# ------------------------------------------------------------------------------- #
# 3.4 Clean Data and Run pipeline
# ------------------------------------------------------------------------------- #
def clean_data(input_path):
    logger.info("=== Pipeline run started: %s ===", input_path)
    df = load_raw_data(input_path)
    rows_in = len(df)
    df = validate_schema(df)  
    df = standardise_categoricals(df)
    df = parse_and_validate_datetime(df)
    df = remove_exact_duplicates(df)
    df = merge_duplicate_hours(df)
    df = flag_impossible_values(df)
    df = report_statistical_outliers(df)
    df = impute_missing_values(df)
    rows_out = len(df)
    logger.info("Pipeline finished. Row check: %d raw rows -> %d clean rows (%d removed).", rows_in, rows_out, rows_in - rows_out)
    logger.info("=== Pipeline run ended: %s ===", input_path)
    return df

def run_pipeline(input_path):
    try:
        clean_data(input_path)
    except PipelineError as exc:
        logger.error("Pipeline failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error, pipeline aborted: %s", exc, exc_info=True)
        return 1
    return 0

def main():
    setup_logging(debug="--debug" in sys.argv[1:])
    return run_pipeline(default_input)

if __name__ == "__main__":
   sys.exit(main())