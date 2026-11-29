import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import StrMethodFormatter

from pipeline import clean_data, default_input, PipelineError, setup_logging
from feature_engineering import engineer_features, FeatureEngineeringError

script_dir = Path(__file__).resolve().parent
figures_dir = script_dir / "figures"

logger = logging.getLogger(__name__)

class VisualisationError(Exception):
    """raised when a figure cannot be created or saved"""


# --------------------------------------------------------------------------- #
# Constants, style and export
# --------------------------------------------------------------------------- #
REQUIRED_COLUMNS = ["hour", "day_of_week", "is_weekend", "traffic_volume", "is_congested", "weather_main", "date_time"]
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]                  

# Colours: categorical slots 1 and 2, one-hue blue ramp for magnitude, neutral text and grid.
BLUE = "#257de0"
ORANGE = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
BAND = "#cce3fd"   # lightest step of the blue ramp, for the shaded range
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "blue_sequential", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def add_caption(fig, text):
    fig.text(0.01, -0.01, text, ha="left", va="top", fontsize=8.5, color=TEXT_SECONDARY)


def save_figure(fig, filename):
    """Save fig to the figures folder, then log INFO with the file path."""
    path = figures_dir / filename
    try:
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    except OSError as exc:
        raise VisualisationError(f"Could not save figure to {path}: {exc}") from exc
    finally:
        plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path


# --------------------------------------------------------------------------- #
# Figure 1: traffic demand by hour
# --------------------------------------------------------------------------- #
def plot_hourly_demand(df):
    """Average traffic volume for each hour of the day, with the middle 50% of observations shaded.

    Interpretation: demand follows a clear daily rhythm. It is lowest in the early
    hours, jumps sharply from 05:00 to a morning peak around 07:00, eases slightly
    through the middle of the day, and reaches its highest level in the late afternoon
    commute. The wide shaded band at commuting hours shows that the same hour can be
    very quiet or very busy depending on the day.
    """
    by_hour = df.groupby("hour")["traffic_volume"]
    mean = by_hour.mean().reindex(range(24))
    low = by_hour.quantile(0.25).reindex(range(24))
    high = by_hour.quantile(0.75).reindex(range(24))
    peak_hour = int(mean.idxmax())
    morning_hour = int(mean.loc[5:10].idxmax())
    logger.debug("Hourly demand: overall peak %d:00 = %.0f, morning peak %d:00 = %.0f, lowest %d:00 = %.0f.",
                 peak_hour, mean.max(), morning_hour, mean[morning_hour], int(mean.idxmin()), mean.min())

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(mean.index, low, high, color=BAND, zorder=1)
    ax.plot(mean.index, mean, color=BLUE, zorder=2)
    for hour, label in [(peak_hour, "Afternoon peak"), (morning_hour, "Morning peak")]:
        ax.scatter([hour], [mean[hour]], s=64, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(f"{label}: {mean[hour]:,.0f} at {hour:02d}:00", (hour, mean[hour]), xytext=(0, 12),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9, color=TEXT_PRIMARY)

    ax.set_title("Traffic demand by hour")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Average vehicles per hour")
    ax.set_xlim(0, 23)
    ax.set_ylim(0, max(mean.max(), high.max()) * 1.15)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", visible=False)
    add_caption(fig, f"Line: average for that hour across all days. \nShaded band: middle 50% of observations "
                     f"(25th to 75th percentile). {len(df):,} hourly records.")
    return save_figure(fig, "traffic_demand_by_hour.png")


# --------------------------------------------------------------------------- #
# Figure 2: weekday vs weekend traffic
# --------------------------------------------------------------------------- #
def plot_days_hour_heatmap(df):
    """Average traffic for every day of the week and hour combination.

    Interpretation: Monday to Friday look almost identical, with darker bands at
    the morning and late afternoon commutes. Saturday and Sunday are lighter in the
    morning and only gets darker in the afternoon. The busiest area is a weekday
    afternoon and the quietest are the wee hours of the night.
    """
    grid = (df.pivot_table(index="day_of_week", columns="hour", values="traffic_volume", aggfunc="mean")
              .reindex(index=range(7), columns=range(24)))
    peak_day, peak_hour = grid.stack().idxmax()
    peak_value = grid.loc[peak_day, peak_hour]
    logger.debug("Heatmap: peak cell %s %02d:00 = %.0f; lowest cell = %.0f.",
                 DAY_NAMES[peak_day], peak_hour, peak_value, grid.stack().min())

    fig, ax = plt.subplots(figsize=(10, 4.8))
    mesh = ax.pcolormesh(np.arange(25), np.arange(8), grid.to_numpy(), cmap=SEQUENTIAL_BLUE,
                         edgecolors=SURFACE, linewidth=1.0)
    ax.add_patch(Rectangle((peak_hour, peak_day), 1, 1, fill=False, edgecolor=TEXT_PRIMARY, linewidth=2))
    ax.set_ylim(7, 0)  # Monday at the top
    ax.set_yticks(np.arange(7) + 0.5, DAY_NAMES)
    ax.set_xticks(np.arange(0, 24, 3) + 0.5, [f"{h:02d}:00" for h in range(0, 24, 3)])
    ax.set_xlabel("Hour of day")
    ax.set_title("Weekday vs Weekend Traffic")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.02)
    colorbar.set_label("Average vehicles per hour")
    colorbar.ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    colorbar.outline.set_visible(False)
    add_caption(fig, f"Outlined cell: busiest average, {DAY_NAMES[peak_day]} {peak_hour:02d}:00 "
                     f"({peak_value:,.0f} vehicles per hour).")
    return save_figure(fig, "weekday_vs_weekend_traffic.png")

# --------------------------------------------------------------------------- #
# Figure 3: traffic and weather relationship
# --------------------------------------------------------------------------- #
def plot_weather_traffic(df):
    """Median traffic by weather type: all hours vs weekday rush hour only.

    Interpretation: across all hours, weather types differ a lot (fog and mist look
    quiet, haze and clouds look busy), but much of that is when each weather occurs:
    fog and mist usually happens in the early morning, when roads are empty. 
    When we consider a fixed time range (i.e. weekday rush hour), the differences drop.
    This suggests that time of day matters far more than weather type.
    """
    counts = df["weather_main"].value_counts()
    kept = counts[counts >= 100].index
    excluded = counts[counts < 100]
    logger.debug("Weather types left out (< %d hours): %s", 100, excluded.to_dict())

    data = df[df["weather_main"].isin(kept)]
    overall = data.groupby("weather_main")["traffic_volume"].median().sort_values()
    order = overall.index.tolist()  # lowest first
    rush = data[(data["is_weekend"] == 0) & data["hour"].isin([6, 7, 8, 15, 16, 17])]
    rush_median = rush.groupby("weather_main")["traffic_volume"].median().reindex(order)
    rush_n = rush.groupby("weather_main").size().reindex(order).fillna(0).astype(int)

    all_ratio = overall.max() / overall.min()
    rush_ratio = rush_median.max() / rush_median.min()
    logger.debug("Weather medians: all-hours ratio=%.2f, rush-hour ratio=%.2f.", all_ratio, rush_ratio)
    logger.debug("Weekday rush hours (6-9am and 3-6pm) per weather type: %s", rush_n.to_dict())

    y = np.arange(len(order))
    x_max = max(overall.max(), rush_median.max()) * 1.4
    fig, (ax_all, ax_rush) = plt.subplots(1, 2, sharey=True, sharex=True, figsize=(11, 5.5))

    ax_all.barh(y, overall.to_numpy(), color=BLUE, height=0.65)
    for pos, value in zip(y, overall.to_numpy()):
        ax_all.text(value + x_max * 0.01, pos, f"{value:,.0f}", va="center", fontsize=9, color=TEXT_PRIMARY)

    for pos, weather in zip(y, order):
        value = rush_median[weather]
        if np.isnan(value):
            ax_rush.text(x_max * 0.01, pos, "no rush hour data", va="center", fontsize=9,
                         color=TEXT_SECONDARY)
            continue
        ax_rush.barh(pos, value, color=BLUE, height=0.65)
        ax_rush.text(value + x_max * 0.01, pos, f"{value:,.0f} (n={rush_n[weather]:,})", va="center",
                     fontsize=9, color=TEXT_PRIMARY)

    ax_all.set_yticks(y, [f"{weather} (n={counts[weather]:,})" for weather in order])
    ax_all.set_title("All hours", fontsize=10, fontweight="normal", color=TEXT_SECONDARY)
    ax_rush.set_title("Weekdays rush hour: 6-9am and 3-6 pm only", fontsize=10, fontweight="normal", color=TEXT_SECONDARY)
    for ax in (ax_all, ax_rush):
        ax.set_xlim(0, x_max)
        ax.set_xlabel("Median vehicles per hour")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Traffic by Weather")
    left_out = ", ".join(f"{name} ({n})" for name, n in excluded.items())
    add_caption(fig, f"n = hours of data. Small samples are not included (<100 hours): {left_out}. "
                     f"Small n in the right panel means less reliable medians."
                     f"\nWeather type changes median traffic {all_ratio:.1f}x across all hours, but only {rush_ratio:.2f}x within weekday rush hours"
                     )
    return save_figure(fig, "traffic_by_weather.png")

# --------------------------------------------------------------------------- #
# Figure 4: Congestion patterns overtime
# --------------------------------------------------------------------------- #
def plot_congestion_over_time(df):
    """Share of hours above the congestion threshold by month.

    Interpretation: congestion is seasonal, with fewer congested hours in December and
    January and more from March to May. There is no long term upward trend as yearly
    levels stay in a narrow range. The series has real gaps (shaded) where the data
    stops, which are not interpolated. From July 2016 the share drops and stays lower for
    about a year. This might be due to a signal/data error.
    """
    month = df["date_time"].dt.to_period("M")
    monthly = df.groupby(month).agg(hours=("is_congested", "size"), share=("is_congested", "mean"))
    monthly["coverage"] = monthly["hours"] / (monthly.index.days_in_month * 24)
    monthly = monthly.reindex(pd.period_range(monthly.index.min(), monthly.index.max(), freq="M"))

    thin = monthly["coverage"].fillna(0) < 0.75     # months with less than 75% are shown as gaps
    monthly.loc[thin, "share"] = np.nan                    # shown as a gap, not as a low value
    logger.debug("Congestion over time: %d months in range, %d usable, %d shown as gaps (coverage < %.0f%%).",
                 len(monthly), int(monthly["share"].notna().sum()), int(thin.sum()), 0.75 * 100)

    pct = monthly["share"] * 100
    x = monthly.index.to_timestamp()
    average = df["is_congested"].mean() * 100
    low_month = pct.idxmin()
    winter = pct[pct.index.month.isin([12, 1])].mean()
    spring = pct[pct.index.month.isin([3, 4, 5])].mean()
    logger.debug("Seasonal means: Dec-Jan %.1f%%, Mar-May %.1f%%; lowest month %s = %.1f%%.",
                 winter, spring, low_month, pct.min())

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(x, pct, color=BLUE, marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1)
    ax.axhline(average, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    # label sits in a right-hand margin so it never overlaps the data line
    ax.set_xlim(x[0] - pd.offsets.MonthBegin(2), x[-1] + pd.offsets.MonthBegin(9))
    ax.text(x[-1] + pd.offsets.MonthBegin(1), average, f"Overall average\n{average:.1f}%", ha="left",
            va="center", fontsize=9, color=TEXT_SECONDARY)

    # shade runs of missing months to highlight data gaps
    missing = pct.isna().to_numpy()
    start = None
    for i, flag in enumerate(list(missing) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            end = x[i - 1] + pd.offsets.MonthBegin(1)
            ax.axvspan(x[start], end, color=GRID, zorder=0)
            if i - start >= 3:
                ax.text(x[start] + (end - x[start]) / 2, pct.max() * 1.12, "No usable data", ha="center",
                        va="center", fontsize=9, color=TEXT_SECONDARY)
            start = None

    ax.scatter([low_month.to_timestamp()], [pct.min()], s=64, color=BLUE, edgecolor=TEXT_PRIMARY,
               linewidth=1.5, zorder=3)
    ax.annotate(f"Lowest month: {low_month.strftime('%b %Y')}, {pct.min():.1f}%",
                (low_month.to_timestamp(), pct.min()), xytext=(0, -16), textcoords="offset points",
                ha="center", va="top", fontsize=9, color=TEXT_PRIMARY)

    ax.set_title("Congestion patterns over time")
    ax.set_ylabel(f"Hours above {5500:,} vehicles (%)")
    ax.set_ylim(0, pct.max() * 1.22)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    
    ax.set_xticks([t for t in ax.get_xticks() if t <= mdates.date2num(x[-1])]) # format for labels
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    ax.grid(axis="x", visible=False)
    add_caption(fig, f"Share of recorded hours above {5500:,} vehicles per hour, by month. "
                     f"Months with under {0.75:.0%} of their hours recorded are shown as gaps, "
                     f"not as low values."
                     f"\nCongested hours follow the seasons: {winter:.0f}% in December and January, "
                     f"{spring:.0f}% in March to May"
                     )
    return save_figure(fig, "congestion_over_time.png")

# --------------------------------------------------------------------------- #
# Run
# --------------------------------------------------------------------------- #
def validate_plot_data(df):
    """Check if any needed columns is missing."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise VisualisationError(f"Plot data is missing required column(s): {missing}")
    logger.debug("Plot data check passed: %d rows, all %d required columns present.",
                 len(df), len(REQUIRED_COLUMNS))

def run_visualisations():
    logger.info("=== Visualisation run started ===")
    clean = clean_data(default_input)
    features = engineer_features(clean.copy())          
    plot_df = features.assign(weather_main=clean["weather_main"])
    validate_plot_data(plot_df)

    saved = [
        plot_hourly_demand(plot_df),
        plot_days_hour_heatmap(plot_df),
        plot_weather_traffic(plot_df),
        plot_congestion_over_time(plot_df),
        ]
    logger.info("=== Visualisation run ended: %d figure(s) saved ===", len(saved))
    return saved

def main():
    setup_logging(debug="--debug" in sys.argv[1:])
    for noisy in ("matplotlib", "PIL"):                 # keep their DEBUG chatter out of log
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        run_visualisations()
    except PipelineError as exc:
        logger.error("Cleaning stage failed: %s", exc, exc_info=True)
        return 1
    except (FeatureEngineeringError, VisualisationError) as exc:
        logger.error("Visualisation failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error, visualisation aborted: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())