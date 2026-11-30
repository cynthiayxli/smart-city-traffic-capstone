import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "part2_python")) 

from pipeline import clean_data, default_input, PipelineError, setup_logging
from feature_engineering import engineer_features, FeatureEngineeringError

logger = logging.getLogger(__name__)

models_dir = repo_root / "part3_machine_learning" / "models"
log_file = repo_root / "part3_machine_learning" / "unsupervised_models.log"

class ModelingError(Exception):
    """raised when the data or models cannot support the requested step"""

for name in ("pipeline", "feature_engineering"):    #keep Part 2 cleaning messages out of log
    logging.getLogger(name).setLevel(logging.ERROR)

weather_severity_bucket = {"Clear": 0, "Clouds": 0,
                            "Mist": 1, "Haze": 1, "Drizzle": 1, "Smoke": 1,
                            "Rain": 2, "Fog": 2,
                            "Snow": 3, "Thunderstorm": 3, "Squall": 3}

# grouping weather for association rules
weather_group = {"Clear": "Clear", "Clouds": "Cloudy",
                 "Rain": "Wet", "Drizzle": "Wet", "Thunderstorm": "Wet", "Squall": "Wet",
                 "Snow": "Snow",
                 "Mist": "Low visibility", "Fog": "Low visibility", "Haze": "Low visibility",
                 "Smoke": "Low visibility"}

# --------------------------------------------------------------------------- #
# Load data from part 2 + map weather severity bucket + hour bucket
# --------------------------------------------------------------------------- #
def load_data():
    clean = clean_data(default_input)
    df = engineer_features(clean.copy())
    df["weather_main"] = clean["weather_main"]
    df["is_holiday"] = (df["holiday"] != "None").astype(int)     # holiday flag
    df = df.sort_values("date_time").reset_index(drop=True)
    df["time_of_day"] = time_of_day(df["hour"])     # hour cluster label    
    df["day_type"] = np.where(df["is_weekend"] == 1, "Weekend", "Weekday")    
    logger.info("Data loaded: %d rows from %s to %s.", len(df), df["date_time"].min().date(), df["date_time"].max().date())
    logger.info("Holiday rows flagged: %d (%.2f%% of rows).", df["is_holiday"].sum(), df["is_holiday"].mean()*100)
    return df    

def add_weather_severity(df):
    df["weather_severity"] = df["weather_main"].map(weather_severity_bucket)
    unmapped = df["weather_severity"].isna()
    if unmapped.any():
        logger.warning("%d row(s) have a weather type with no severity score (%s); scored as 0.",
                       unmapped.sum(), sorted(df.loc[unmapped, "weather_main"].unique()))
        df["weather_severity"] = df["weather_severity"].fillna(0)
    logger.info("Weather severity scored 0 to 3: hours per score %s.",
                df["weather_severity"].value_counts().sort_index().to_dict())
    return df

def time_of_day(hour):
    return np.select([(hour >= 23) | (hour <= 5), hour <= 8, hour <= 14, hour <= 17],
                     ["Night", "Morning peak", "Midday", "Afternoon peak"], default="Evening")

# --------------------------------------------------------------------------- #
# choose K
# --------------------------------------------------------------------------- #
def choose_k(X_scaled):
    rng = np.random.RandomState(42)
    sample = rng.choice(len(X_scaled), size=min(10000, len(X_scaled)), replace=False)
    scores = {}
    for k in range(3,7):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
        scores[k] = silhouette_score(X_scaled[sample], km.labels_[sample])
        logger.info("k=%d: silhouette=%.3f, inertia=%.0f.", k, scores[k], km.inertia_)
    best = max(scores, key=scores.get)
    logger.info("Chosen k=%d (best silhouette %.3f within k=%d to %d).", best, scores[best],
                range(3,7).start, range(3,7).stop - 1)
    if scores[best] < 0.25:
        logger.warning("Best silhouette %.3f is below %.2f: the clusters overlap a lot.",
                       scores[best], 0.25)
    return best

# --------------------------------------------------------------------------- #
# fit
# --------------------------------------------------------------------------- #
def profile_clusters(df):
    rows = []
    for cluster, part in df.groupby("cluster"):
        usual = part["time_of_day"].value_counts(normalize=True)
        rows.append({"cluster": cluster,
                     "hours": len(part),
                     "share_%": len(part) / len(df) * 100,
                     "avg_traffic": part["traffic_volume"].mean(),
                     "congested_%": part["is_congested"].mean() * 100,
                     "weekend_%": part["is_weekend"].mean() * 100,
                     "avg_weather_severity": part["weather_severity"].mean(),
                     "usual_time_of_day": usual.index[0],
                     "usual_time_share_%": usual.iloc[0] * 100})
    return pd.DataFrame(rows).set_index("cluster").sort_values("avg_traffic", ascending=False)


def run_kmeans(df):
    cluster_features = ["hour_sin", "hour_cos", "traffic_volume", "weather_severity", "is_weekend"]
    X = df[cluster_features]
    scaler = StandardScaler().fit(X)
    X_scaled = scaler.transform(X)
    k = choose_k(X_scaled)

    start = time.perf_counter()
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    logger.info("Final k-means fitted in %.1f s.", time.perf_counter() - start)
    df["cluster"] = model.labels_
    profiles = profile_clusters(df)
    for cluster, row in profiles.iterrows():
        logger.info("Cluster %d: %d hours (%.1f%%), avg traffic %.0f, congested %.0f%%, weekend %.0f%%, "
                    "weather severity %.2f, usually %s (%.0f%% of its hours).",
                    cluster, row["hours"], row["share_%"], row["avg_traffic"], row["congested_%"],
                    row["weekend_%"], row["avg_weather_severity"], row["usual_time_of_day"],
                    row["usual_time_share_%"])
        if row["share_%"] < 0.01 * 100:
            logger.warning("Cluster %d holds only %.1f%% of the hours.", cluster, row["share_%"])
    return make_pipeline(scaler, model), profiles


# --------------------------------------------------------------------------- #
# association rules
# --------------------------------------------------------------------------- #
def build_transactions(df):
    weather = df["weather_main"].map(weather_group)
    if weather.isna().any():
        logger.warning("%d row(s) have a weather type with no group and are left out of the rules.",
                       weather.isna().sum())
    parts = [pd.get_dummies(df["time_of_day"], prefix="time"),
             pd.get_dummies(df["day_type"], prefix="day"),
             pd.get_dummies(weather, prefix="weather"),
             pd.get_dummies(df["congestion_level"].astype(str), prefix="congestion")]
    items = pd.concat(parts, axis=1).astype(bool)
    logger.info("Transactions built: %d hours, %d items.", len(items), items.shape[1])
    return items

def mine_rules(items):
    frequent = apriori(items, min_support=0.01, use_colnames=True)
    logger.info("Apriori found %d frequent itemsets (support >= %.0f%%).", len(frequent), 0.01 * 100)
    rules = association_rules(frequent, metric="confidence", min_threshold=0.0)

    is_congestion = lambda items_: any(i.startswith("congestion_") for i in items_)
    rules = rules[(rules["consequents"].map(len) == 1)
                  & rules["consequents"].map(is_congestion)
                  & ~rules["antecedents"].map(is_congestion)].copy()
    logger.info("%d candidate rules of the form {time, day, weather} -> congestion level.", len(rules))

    weather_only = rules[rules["antecedents"].map(lambda a: all(i.startswith("weather_") for i in a))]
    if len(weather_only):
        logger.info("Rules using weather alone: highest lift %.2f (1.0 means no information).",
                    weather_only["lift"].max())

    # drop a rule if it is not better than a simpler rule with the same outcome
    def improvement(rule):
        simpler = rules[(rules["consequents"] == rule["consequents"])
                        & rules["antecedents"].map(lambda a: a < rule["antecedents"])]
        base = simpler["confidence"].max() if len(simpler) else rule["consequent support"]
        return rule["confidence"] - base

    rules["improvement"] = rules.apply(improvement, axis=1)
    kept = rules[(rules["confidence"] >= 0.6) & (rules["improvement"] >= 0.02)]
    kept = kept.sort_values("lift", ascending=False)
    logger.info("%d rules kept: confidence >= %.0f%% and at least %.0f points better than any simpler rule.",
                len(kept), 0.6 * 100, 0.02 * 100)
    if kept.empty:
        raise ModelingError("No association rules passed the filters. Consider lowering min_support (0.01) or min_confidence (0.6).")
    return kept

def describe_rule(rule):
    when = " + ".join(i.split("_", 1)[1] for i in sorted(rule["antecedents"]))
    level = next(iter(rule["consequents"])).split("_", 1)[1]
    return (f"{when}: {level} congestion in {rule['confidence']:.0%} of these hours "
            f"({rule['lift']:.1f}x the overall {rule['consequent support']:.0%} rate); "
            f"covers {rule['support']:.1%} of all hours.")

def run_association_rules(df):
    rules = mine_rules(build_transactions(df))
    rules["meaning"] = rules.apply(describe_rule, axis=1)
    for rank, (_, rule) in enumerate(rules.head(10).iterrows(), start=1):
        logger.info("Rule %d: %s", rank, rule["meaning"])
    for level in ("High", "Medium", "Low"):
        best = rules[rules["consequents"].map(lambda c: f"congestion_{level}" in c)]
        if len(best):
            logger.info("Best %s rule: %s", level, best.iloc[0]["meaning"])
        else:
            logger.warning("No rules passed the filters for %s congestion.", level)
    return rules

# --------------------------------------------------------------------------- #
# Save models
# --------------------------------------------------------------------------- #
def save_outputs(kmeans_model, profiles, rules):
    try:
        models_dir.mkdir(parents=True, exist_ok=True)
        model_path = models_dir / "kmeans_model.joblib"
        joblib.dump(kmeans_model, model_path, compress=3)
        logger.info("Saved model: %s", model_path)
        
        profile_path = models_dir / "kmeans_cluster_profiles.csv"
        profiles.to_csv(profile_path)
        logger.info("Saved cluster profiles: %s", profile_path)

        rules_path = models_dir / "association_rules.csv"
        table = rules.assign(antecedents=rules["antecedents"].map(lambda a: " + ".join(sorted(a))),
                             consequents=rules["consequents"].map(lambda c: " + ".join(sorted(c))))
        table[["antecedents", "consequents", "support", "confidence", "lift",
               "improvement", "meaning"]].round(4).to_csv(rules_path, index=False)
        logger.info("Saved association rules: %s", rules_path)        

    except OSError as exc:
        raise ModelingError(f"Could not save outputs to {models_dir}: {exc}") from exc

# --------------------------------------------------------------------------- #
# Run models
# --------------------------------------------------------------------------- #
def run_unsupervised_models():
    logger.info("=== Unsupervised models run started ===")
    df = add_weather_severity(load_data())
    logger.info("--- Kmeans: hourly traffic patterns ---")    
    kmeans_model, profiles = run_kmeans(df)
    logger.info("--- Association rules: when is congestion likely? ---")    
    rules = run_association_rules(df)
    save_outputs(kmeans_model,  profiles, rules)
    logger.info("=== Unsupervised models run ended ===")


def main():
    setup_logging(log_file=log_file, debug="--debug" in sys.argv[1:])
    try:
        run_unsupervised_models()
    except PipelineError as exc:
        logger.error("Cleaning stage failed: %s", exc, exc_info=True)
        return 1
    except (FeatureEngineeringError, ModelingError) as exc:
        logger.error("Unsupervised models failed: %s", exc, exc_info=True)
        return 1
    except Exception as exc:
        logger.error("Unexpected error, unsupervised models aborted: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())