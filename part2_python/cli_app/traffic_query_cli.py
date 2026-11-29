import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1])) # 1 folder level up
cli_log_file = Path(__file__).resolve().parent / "traffic_query_cli.log"

from pipeline import clean_data, default_input, PipelineError, setup_logging
from feature_engineering import engineer_features, FeatureEngineeringError

logger = logging.getLogger(__name__)

class InvalidInputError(Exception):
    """raised when the user supplies unrecognised arguments"""

class LoggingArgumentParser(argparse.ArgumentParser):
    """raise argparse usage and exits so main() logs a clear error"""

    def error(self, message):
        raise InvalidInputError(message)

def emit(text=""):
    """query results are program output using stdout"""
    print(text)

DATE_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%d %H", "%Y-%m-%d")

# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
def parse_when(text):
    """Return (timestamp, has_time) for 'YYYY-MM-DD', 'YYYY-MM-DD HH' or 'YYYY-MM-DD HH:MM'."""
    for fmt in DATE_FORMATS:
        try:
            parsed = datetime.strptime(text.strip(), fmt)
        except ValueError:
            continue
        return pd.Timestamp(parsed), fmt != "%Y-%m-%d"
    raise InvalidInputError(
        f"'{text}' is not a valid date/time. Use 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM', "
        f"for example 2016-10-02 or '2016-10-02 09:00'.")


def validate_args(args):
    """Check argument values that argparse cannot check. Runs before the dataset is loaded."""
    if args.command == "lookup":
        args.when_ts, args.has_time = parse_when(args.when)
    if args.command == "peaks" and not 1 <= args.top <= 24:
        raise InvalidInputError(f"--top must be between 1 and 24, got {args.top}.")


# --------------------------------------------------------------------------- #
# Load data
# --------------------------------------------------------------------------- #

def load_data():
    """Run the existing cleaning and feature steps in memory"""
    logger.info("=== Traffic Query CLI: Load Data ===")
    clean = clean_data(default_input)
    features = engineer_features(clean.copy())
    data = features.assign(weather_main=clean["weather_main"])
    logger.info("Dataset ready: %d hourly records from %s to %s.", len(data),
                data["date_time"].min().date(), data["date_time"].max().date())
    logger.info("=== Traffic Query CLI: Data Loaded ===")
    return data

# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_lookup(df, args):
    """Traffic for the hour or for the day."""
    ts = args.when_ts
    if args.has_time: #check if user entered minute and return the hour
        if ts.minute:
            emit(f"Data is hourly, so showing {ts.floor('h'):%Y-%m-%d %H:00}.")
            ts = ts.floor("h")
        row = df[df["date_time"] == ts]
        if row.empty:
            logger.warning("No record for %s. The dataset has gaps and covers %s to %s.", ts,
                           df["date_time"].min(), df["date_time"].max())
            emit(f"No record for {ts:%Y-%m-%d %H:00}.")
            return
        r = row.iloc[0]
        emit(f"{ts:%A %Y-%m-%d %H:00}")
        emit(f"  Traffic:    {r['traffic_volume']:,} vehicles ({r['congestion_level']} congestion"
             f"{', above 5,500' if r['is_congested'] else ''})")
        emit(f"  Weather:    {r['weather_main']} ({r['weather_description']}), "
             f"{r['temp_c']:.1f} C, clouds {r['clouds_all']}%, rain {r['rain_1h']} mm, snow {r['snow_1h']} mm")
        emit(f"  Holiday:    {r['holiday']}")
        return

    day = df[df["date_time"].dt.normalize() == ts]
    if day.empty:
        logger.warning("No records for %s. The dataset covers %s to %s.", ts.date(),
                       df["date_time"].min().date(), df["date_time"].max().date())
        emit(f"No records for {ts:%Y-%m-%d}.")
        return
    peak, quiet = day.loc[day["traffic_volume"].idxmax()], day.loc[day["traffic_volume"].idxmin()]
    emit(f"{ts:%A %Y-%m-%d}: {len(day)} of 24 hours recorded")
    emit(f"  Average: {day['traffic_volume'].mean():,.0f} vehicles/hr, "
         f"{int(day['is_congested'].sum())} congested hour(s)")
    emit(f"  Busiest: {peak['traffic_volume']:,} at {peak['hour']:02d}:00 | "
         f"Quietest: {quiet['traffic_volume']:,} at {quiet['hour']:02d}:00")
    emit()
    emit(day.assign(Hour=day["hour"].map("{:02d}:00".format))
            [["Hour", "traffic_volume", "congestion_level", "weather_main"]]
            .rename(columns={"traffic_volume": "Vehicles", "congestion_level": "Congestion",
                             "weather_main": "Weather"}).to_string(index=False))

def cmd_peaks(df,args):
    """Busiest hours of the day"""
    top = df.groupby("hour")["traffic_volume"].mean().sort_values(ascending=False).head(args.top)
    emit(f"Top {args.top} busiest hours (avg vehicles per hour):")
    for hour, average in top.items():
        emit(f" {hour:02d}:00   {average:,.0f}")

def cmd_compare(df,args):
    """Average traffic on weekdays vs weekends"""
    weekday = df.loc[df["is_weekend"] == 0, "traffic_volume"].mean()
    weekend = df.loc[df["is_weekend"] == 1, "traffic_volume"].mean()
    emit(f"Weekday average: {weekday:,.0f} vehicles per hour")
    emit(f"Weekend average: {weekend:,.0f} vehicles per hour")
    emit(f"Weekdays are {weekday / weekend - 1:.0%} busier.")

COMMANDS = {"lookup": cmd_lookup,
            "peaks": cmd_peaks,
            "compare": cmd_compare            
            }

# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def build_parser():
    parser = LoggingArgumentParser(description="Mini traffic analytics query for the Metro Interstate dataset.",
                                   epilog="Add --debug anywhere to log DEBUG messages.")
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    p = sub.add_parser("lookup", help='traffic for a date or a date and hour. syntax: lookup "YYYY-MM-DD HH:MM" (time optional)')
    p.add_argument("when", help="'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM'")

    p = sub.add_parser("peaks", help="busiest hours of the day. syntax: peaks --top N (where N is between 1-24). default=5")
    p.add_argument("--top", type = int, default = 5, help="how many hours to list (default = 5)")

    p = sub.add_parser("compare", help="compare weekday vs weekend traffic. syntax: compare")

    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    debug = "--debug" in argv
    argv = [arg for arg in argv if arg != "--debug"]
    setup_logging(log_file=cli_log_file, debug=debug, file_mode="a")
    if not debug:                                  
        for name in ("pipeline", "feature_engineering"):
            logging.getLogger(name).setLevel(logging.ERROR)

    try:
        args = build_parser().parse_args(argv)
        arguments = {key: value for key, value in vars(args).items() if key != "command"}
        logger.info("Command triggered: %s | arguments: %s | debug=%s", args.command, arguments, debug)
        validate_args(args)
        COMMANDS[args.command](load_data(), args)
    except InvalidInputError as exc:
        logger.error("Invalid input: %s", exc)     
        return 2
    except (PipelineError, FeatureEngineeringError) as exc:
        logger.error("Could not prepare the dataset: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())