import io
import logging
import sys

import numpy as np
import pandas as pd

from pipeline import clean_data, default_input, PipelineError, setup_logging

logger = logging.getLogger(__name__)

class FeatureEngineeringError(Exception):
    """raised when the feature engineering fails"""

# --------------------------------------------------------------------------- #
# Time Features
# --------------------------------------------------------------------------- #

def add_time_features(df):
    parts = df["date_time"].dt
    df["hour"] = parts.hour
    df["day_of_week"] = parts.dayofweek
    df["month"] = parts.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    #weekend = df["is_weekend"] == 0

    # cyclical encodings for time, day and month
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)

    logger.info("Added time features: hour, day_of_week, month, is_weekend and 6 cyclical encoding columns")

    return df


# --------------------------------------------------------------------------- #
# Weather Features
# --------------------------------------------------------------------------- #

def add_weather_features(df):
    counts = df["weather_main"].value_counts()
    rare = counts[counts < 100].index.tolist()
    logger.debug("weather_main counts: %s", counts.to_dict())
    logger.debug("Rare weather types (<100 rows) grouped as 'Other': %s", rare)

    grouped = df["weather_main"].where(~df["weather_main"].isin(rare), "Other")
    dummies = pd.get_dummies(grouped, prefix="weather", dtype=int)
    df = pd.concat([df,dummies], axis=1)

    df["temp_c"] = df["temp"] - 273.15
    df["is_raining"] = (df["rain_1h"] > 0).astype(int)
    df["is_snowing"] = (df["snow_1h"] > 0).astype(int)
    df["is_freezing"] = (df["temp_c"] < 0).astype(int)
    df["is_high_temp"] = (df["temp"] > 292).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(["Fog","Mist","Haze","Smoke"]).astype(int)

    logger.debug("Indicator counts: raining=%d, snowing=%d, freezing=%d, high_temp=%d, low_visibility=%d.",
                 df["is_raining"].sum(), df["is_snowing"].sum(), df["is_freezing"].sum(),
                 df["is_high_temp"].sum(), df["is_low_visibility"].sum())
    logger.info("Added weather features: %d columns from weather_main and 5 indicators.", dummies.shape[1])
    return df, list(dummies.columns), rare


# --------------------------------------------------------------------------- #
# Numerical Features
# --------------------------------------------------------------------------- #
def add_scaled_features(df):
    mean, std = float(df["temp_c"].mean()), float(df["temp_c"].std(ddof=0))
    if std == 0:
        raise FeatureEngineeringError("temp_c has zero variance. cannot standardise.")
    df["temp_c_scaled"] = (df["temp_c"] - mean) / std
    logger.debug("temp_c scaling: mean=%.4f, std=%.4f.", mean, std)

    low, high = float(df["clouds_all"].min()), float(df["clouds_all"].max())
    if high == low:
        raise FeatureEngineeringError("clouds_all is constant. no min-max scale.")
    df["clouds_all_scaled"] = (df["clouds_all"] - low) / (high - low)
    logger.debug("clouds_all scaling: min=%.1f, max=%.1f.", low, high)

    df["rain_1h_log1p"] = np.log1p(df["rain_1h"])
    logger.debug("rain_1h skew before log1p: %.2f, after: %.2f.",
                 df["rain_1h"].skew(), df["rain_1h_log1p"].skew())

    logger.info("Added scaled features: temp_c_scaled (z-score), clouds_all_scaled (min-max), "
                "rain_1h_log1p (log transform).")
    return df


# --------------------------------------------------------------------------- #
# Traffic Target
# low    = traffic volume <= Q1         (25%)
# medium = Q1 < traffic volume <= Q3    (middle 50%)
# high   = traffic volume > Q3          (busiest 25%)
# quartiles are dynamically computed from the data
# is_congested is hardcoded as traffic volume >5500
# --------------------------------------------------------------------------- #
def add_traffic_target(df):
    volume = df["traffic_volume"].to_numpy()
    q1, q3 = np.percentile(volume, [25, 75])
    logger.debug("Quartile thresholds for congestion_level: Q1=%.1f, Q3=%.1f.", q1, q3)
    
    LEVEL_ORDER=["Low","Medium","High"]
    level = np.select([volume <= q1, volume <= q3], LEVEL_ORDER[:2], default=LEVEL_ORDER[2])
    df["congestion_level"] = pd.Categorical(level, categories=LEVEL_ORDER, ordered=True)
    df["congestion_level_code"] = df["congestion_level"].cat.codes
    df["is_congested"] = (df["traffic_volume"] > 5500).astype(int)

    logger.debug("congestion_level counts: %s", df["congestion_level"].value_counts().to_dict())
    logger.debug("is_congested share: %.4f.", df["is_congested"].mean())
    logger.info("Added targets: congestion_level (quartile-based Low/Medium/High), "
                "congestion_level_code and is_congested (> %d vehicles).", 5500)
    return df


# --------------------------------------------------------------------------- #
# Feature Engineering
# --------------------------------------------------------------------------- #

def log_dataset_info(df, label):
    buffer = io.StringIO()
    df.info(buf=buffer)
    logger.debug("Dataset info %s feature engineering:\n%s", label, buffer.getvalue())

def engineer_features(df):
    rows_in, cols_in = df.shape
    logger.info("=== Feature engineering run started ===")
    logger.info("Shape before feature engineering: %d rows x %d columns.", rows_in, cols_in)
    log_dataset_info(df, "before")

    df = add_time_features(df)
    df, weather_columns, rare = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_traffic_target(df)
    #df = select_model_columns(df, weather_columns)

    n_null = int(df.isna().sum().sum())
    if n_null:
        raise FeatureEngineeringError(f"{n_null} missing value(s) after feature engineering.")

    logger.info("Shape after feature engineering: %d rows x %d columns.", df.shape[0], df.shape[1])
    logger.info("=== Feature engineering run ended ===")
    log_dataset_info(df, "after")
    return df

def main():
    setup_logging(debug="--debug" in sys.argv[1:])
    try:
        df = clean_data(default_input)
        #features = engineer_features(df)
    except PipelineError as exc:
        logger.error("Cleaning failed: %s", exc, exc_info=True)
        return 1        
    except FeatureEngineeringError as exc:
        logger.error("Feature engineering failed: %s", exc, exc_info=True)
        return 1            
    except Exception as exc:
        logger.error("Unexpected error, feature engineering aborted: %s", exc, exc_info=True)
        return 1
    return 0

if __name__ == "__main__":
   sys.exit(main())