import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "part2_python"))
from pipeline import PipelineError, setup_logging
from feature_engineering import FeatureEngineeringError

sys.path.insert(0, str(repo_root / "part3_machine_learning" / "notebooks"))   
import task_1_supervised_ML_model as supervised

logger = logging.getLogger(__name__)

output_dir = repo_root / "part3_machine_learning" / "recommendation_system"
log_file = repo_root / "part3_machine_learning" / "recommendation.log"

class RecommendationError(Exception):
    """raised when the data cannot support a recommendation"""


for name in ("pipeline", "feature_engineering"):    # keep Part 2 cleaning messages out of the log
    logging.getLogger(name).setLevel(logging.ERROR)

day_start, day_end = 6, 18       # default search range: 6:00 AM to 6:00 PM
min_hours = 20                   # min recorded hours a cell needs before its reliable


weather_group = {"Clear": "Clear", "Clouds": "Cloudy",
                 "Rain": "Wet", "Drizzle": "Wet", "Thunderstorm": "Wet", "Squall": "Wet",
                 "Snow": "Snow",
                 "Mist": "Low visibility", "Fog": "Low visibility", "Haze": "Low visibility",
                 "Smoke": "Low visibility"}

weather_text = {"any": "", "dry": " in dry weather", "wet": " in wet weather (rain, mist, fog or haze)",
                "severe": " in snow or thunderstorms"}

# --------------------------------------------------------------------------- #
# Hourly profile: average traffic by day type, weather group and hour
# --------------------------------------------------------------------------- #
def build_profile(df):
    df = df.assign(day_type=df["is_weekend"].map({0: "weekday", 1: "weekend"}),
                   weather_group=df["weather_main"].map(weather_group).fillna("other"))
    parts = []
    for weather in ["any", "dry", "wet", "severe"]:
        subset = df if weather == "any" else df[df["weather_group"] == weather]
        stats = subset.groupby(["day_type", "hour"])["traffic_volume"].agg(avg_volume="mean", n_hours="size")
        parts.append(stats.reset_index().assign(weather=weather))
    profile = pd.concat(parts)[["weather", "day_type", "hour", "avg_volume", "n_hours"]]
    logger.info("Hourly profile built from %d rows: %d day type x weather x hour cells.", len(df), len(profile))
    return profile.reset_index(drop=True)

# --------------------------------------------------------------------------- #
# Recommendation
# --------------------------------------------------------------------------- #
def clock(hour):
    return f"{hour % 12 or 12}:00 {'AM' if hour < 12 else 'PM'}"


def window_averages(profile, day_type, weather, start, end, length):
    cells = profile[(profile["day_type"] == day_type) & (profile["weather"] == weather)].set_index("hour")
    hours = range(start, end)
    if any(h not in cells.index or cells.loc[h, "n_hours"] < min_hours for h in hours):
        return None
    averages = cells["avg_volume"]
    return pd.Series({h: averages.loc[h:h + length - 1].mean() for h in range(start, end - length + 1)})


def recommend(profile, day_type, weather="any", start=day_start, end=day_end, length=1):
    if day_type not in ("weekday", "weekend") or weather not in weather_text:
        raise RecommendationError(f"Unknown day type '{day_type}' or weather '{weather}'.")
    if not 0 <= start < end <= 24 or not 1 <= length <= end - start:
        raise RecommendationError(f"Invalid search range {start}-{end} for a {length}-hour window.")

    used = weather
    windows = window_averages(profile, day_type, weather, start, end, length)
    if windows is None:
        logger.warning("Too few %s-weather hours on %ss to rank windows; using all weather instead.", weather, day_type)
        used = "any"
        windows = window_averages(profile, day_type, "any", start, end, length)
        if windows is None:
            raise RecommendationError(f"No usable data for {day_type}s between {start}:00 and {end}:00.")

    best, busiest = windows.idxmin(), windows.idxmax()
    avg_volume = windows[best]
    below_busiest = (1 - avg_volume / windows[busiest]) * 100

    sentence = (f"For a {day_type} journey{weather_text[used]}, consider travelling between {clock(best)} and "
                f"{clock(best + length)}, when historical traffic volumes are typically lower "
                f"(about {avg_volume:,.0f} vehicles per hour, {below_busiest:.0f}% below the busiest "
                f"{'hour' if length == 1 else f'{length}-hour window'} at {clock(busiest)}). "
                f"Searched between {clock(start)} and {clock(end)}.")

    if used in ("wet", "severe"):                      
        dry = window_averages(profile, day_type, "dry", best, best + length, length)
        if dry is not None:
            change = (avg_volume / dry.iloc[0] - 1) * 100
            sentence += (" At this time, traffic in this weather has typically been about the same as in dry weather."
                         if abs(change) < 2 else
                         f" At this time, traffic in this weather has typically been {abs(change):.0f}% "
                         f"{'higher' if change > 0 else 'lower'} than in dry weather.")
    if used != weather:
        sentence += " Too few hours of this weather were recorded to rank windows on their own, so this uses all weather."

    return {"day_type": day_type, "weather": weather, "weather_used": used, "window_start": best,
            "window_end": best + length, "avg_volume": round(avg_volume), "busiest_start": busiest,
            "pct_below_busiest": round(below_busiest, 1), "recommendation": sentence}


# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def run_recommendations(args):
    logger.info("=== Recommendation run started ===")
    df = supervised.load_data()
    profile = build_profile(df)

    if args.day:
        rows = [recommend(profile, args.day, args.weather, args.start, args.end, args.length)]
    else:
        rows = [recommend(profile, day, weather, args.start, args.end, args.length)
                for day in ("weekday", "weekend") for weather in ("any", "dry", "wet", "severe")]

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        profile.round(1).to_csv(output_dir / "hourly_profile.csv", index=False)
        pd.DataFrame(rows).to_csv(output_dir / "travel_recommendations.csv", index=False)
    except OSError as exc:
        raise RecommendationError(f"Could not save recommendations to {output_dir}: {exc}") from exc
    logger.info("Saved hourly profile and %d recommendation(s) to %s", len(rows), output_dir)

    for row in rows:
        print(row["recommendation"], end="\n\n")
    logger.info("=== Recommendation run ended ===")


def main():
    parser = argparse.ArgumentParser(description="Recommend lower traffic travel windows.")
    parser.add_argument("--day", choices=["weekday", "weekend"], help="day type (omit to print every combination)")
    parser.add_argument("--weather", choices=list(weather_text), default="any")
    parser.add_argument("--start", type=int, default=day_start, help="earliest hour to consider (0-23)")
    parser.add_argument("--end", type=int, default=day_end, help="latest hour to finish by (1-24)")
    parser.add_argument("--length", type=int, default=1, help="window length in hours")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    setup_logging(log_file=log_file, debug=args.debug)
    try:
        run_recommendations(args)
    except PipelineError as exc:
        logger.error("Cleaning stage failed: %s", exc, exc_info=True)
        return 1
    except (FeatureEngineeringError, supervised.ModelingError, RecommendationError) as exc:
        logger.error("Recommendation failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error. Recommendation aborted: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())