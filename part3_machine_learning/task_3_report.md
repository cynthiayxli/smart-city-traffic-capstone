# Part 3 Report: Machine Learning for Smart City Mobility

**Dataset:** 
Metro Interstate Traffic Volume (hourly traffic and weather, 2 Oct 2012 to 30 Sep 2018)
**Scope of this section:** 
- supervised learning (Task 1)
- unsupervised learning (Task 2)
- a neural network with SHAP explainability (Task 3)
- experiment tracking with MLflow (Task 4) 
- a travel-time recommendation system (Task 5) 
- model versioning and tracking (Tasks 6.1 and 6.2)
- model deployment mock-up (Task 6.3)
- monitoring and alerting (Tasks 6.4 and 6.5)

---

## 1. Summary of findings

- **Time of day explains almost all of the traffic.**  
In the best regression model, calendar and hour features carry 99% of the model's importance. Weather features add very little. Hour of day alone accounts for about 87%.
- **Traffic volume can be predicted well from the calendar.**  
A random forest reaches an average error of 262 vehicles per hour (7.9% of the mean) and an R-squared of 0.943. Linear regression reaches 826 (25.0%) and 0.710.
- **The accident risk classifier scores very high but it doesn't mean it can predict accidents.**  
The accident risk label is a proxy built from traffic volume and weather. 
- **K-means has five groups of hours, and four of them are weekday or weekend crossed with day or night.**  
The separation is moderate (silhouette 0.358).
- **Association rules agree with K-means.**  
On weekdays, 89% to 92% of morning and afternoon peak hours fall in the busiest quarter of traffic. At night, 80% of hours fall in the quietest quarter. Rules built only from weather are weak (best lift 1.36).
- **A neural network matches the random forest but has higher average error.**  
Its average error is 297 vehicles per hour against 262. SHAP agrees with the forest that hour of day dominates: hour, day-of-week, month and weekend features carry 90% of the importance.
- **MLflow keeps each model together with its settings and results.**  
The three traffic volume models are registered as versions 1 to 3 of one model, ready for deployment.
- **The random forest runs as a small web service.**  
A FastAPI mockup accepts a date, hour and weather and returns a predicted traffic volume. 

- **Monitoring finds real drift in this data.**  
The random forest's monthly error is within 25% of its recorded level in 8 of 11 months. November to January are above it (1.29 to 1.44 times), partly around holidays. 

- **A small alerting script turns the monitoring results into PASS or ALERT.**  
On the real data the latest month (September 2018) passes at 0.84 times the baseline error. December 2017 raises an alert at 1.44 times, and the simulated drift raises one at 3.81 times.
- **Errors are uneven and the data has gaps.**  
The random forest's error is 418 vehicles per hour within two days of a holiday and 468 in snow or thunderstorms, against 262 overall. 22.8% of hours are missing from the data. 
- **Quieter travel windows are from historical averages.**  
On weekdays between 6:00 AM and 6:00 PM the lowest hour is 10:00 to 11:00 AM (about 4,400 vehicles per hour, 29% below the 4:00 PM peak). 

---

## 2. Data and shared setup

- **Source:** the cleaned, feature-engineered data from Part 2 (`clean_data` and `engineer_features`), reused unchanged. After cleaning there are **40,575 hourly rows**.
- **Reproducibility:** every model uses `random_state=42`.
- **Logging:** each script uses a module logger. INFO records milestones (data loaded, model saved), WARNING records recoverable events, ERROR is raised only in `main()`, and `print()` is not used. Logs are written to `supervised_models.log`, `unsupervised_models.log`, `deep_learning.log` and `mlflow_tracking.log`.
- **Saved outputs:** all models and result tables are in `part3_machine_learning/models/`.

---

## 3. Supervised learning

### 3.1 The proxy accident risk label

Proxy from Capstone instructions used

1. **Four congestion categories** from the quartiles of `traffic_volume`:

   | Category | Rule | Vehicles per hour |
   |---|---|---|
   | Low | at or below Q1 | up to 1,248.5 |
   | Medium | above Q1, up to the median | up to 3,427 |
   | High | above the median, up to Q3 | up to 4,952 |
   | Severe | above Q3 | above 4,952 |

2. **`high_risk` = 1** when congestion is High or Severe **and** the weather is risky. Risky means thunderstorm, snow or squall, or the hour is flagged low visibility (fog, mist, haze, smoke).

The assumption here is that thunderstorm, snow and squall are considered severe weather. Including rain, this would raise the high-risk share from 7.3% to 13.4%. Squall has a single row in the data, so its contributioin is minimal.

The label marks **7.3%** of all hours as high risk.

### 3.2 Features

26 features: hour, day of week and month as sine and cosine pairs, weekend and holiday flags, one-hot weather types, scaled temperature and cloud cover, log-transformed rainfall, and flags for rain, snow, freezing, high temperature and low visibility.


### 3.3 Train and test split

Splitting **by time**: the first 80% of hours for training and the last 20% for testing. Neighbouring hours are highly correlated, so a random split might lead to inaccurate scores.


### 3.4 Models

| Task | Model | Settings |
|---|---|---|
| Classification | Logistic regression | `class_weight="balanced"` |
| Classification | Random forest | 300 trees, `min_samples_leaf=5`, `class_weight="balanced_subsample"` |
| Regression | Linear regression | default |
| Regression | Random forest | 100 trees, `min_samples_leaf=20` |

Class weighting is used because only 7% of hours are high risk. The regression forest was limited to 100 trees with larger leaves.

### 3.5 Results

**Classification** (test set, `high_risk`):

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.960 | 0.701 | 0.996 | 0.823 | 0.994 |
| Random forest | 0.984 | 0.866 | 0.987 | 0.923 | 0.996 |

**Regression** (test set, `traffic_volume`; the test mean is about 3,300 vehicles per hour):

| Model | MAE (vehicles/hr) | MAE as % of mean | R-squared | Train R-squared |
|---|---|---|---|---|
| Linear regression | 826 | 25.0% | 0.710 | 0.707 |
| Random forest | 262 | 7.9% | 0.943 | 0.951 |

### 3.6 Results Analysis

**Classification**

- **Accuracy is misleading**  
Always predicting "not high risk" would score 0.906 on the test set. We should be using precision, recall and F1 instead.
- **Both models catch almost every high risk hour**  
The difference is in false alarms. Logistic regression is right on 70% of the hours it flags, and random forest on 87%. Random forest is the better model.

- **The ROC AUC of about 0.99 is not evidence that the model predicts accidents.**  
The label is built from traffic volume and weather, and the model is given time and weather as inputs. Hour predicts traffic and weather decides whether the weather condition is met, so the label is close to a function of the inputs. This is confirmed by the random forest's importances: weather and low-visibility features dominate, and time features add only 22%. 

**Regression**

- **The random forest is clearly better**  
Its error is a third of linear regression's, and the train and test R-squared are close (0.951 and 0.943), so it is not badly overfitted.

- **Time dominates**  
In the random forest, hour, day of week, month and weekend features account for 99.1% of the importance. Hour features alone account for 87.5%..

---

## 4. Unsupervised learning

### 4.1 K-means: clustering traffic conditions

**Features:** `hour_sin`, `hour_cos`, `traffic_volume`, `weather_severity` and `is_weekend`, all standardised. Hour is encoded as sine and cosine so that 23:00 and 00:00 are neighbours.

**Weather severity** is defined from 0 to 3: Clear and Clouds = 0; Mist, Haze, Drizzle and Smoke = 1; Rain and Fog = 2; Snow, Thunderstorm and Squall = 3. 

**Choosing k.** compared k = 3 to 6 using the silhouette score on a 10,000-row sample:

| k | 3 | 4 | 5 | 6 |
|---|---|---|---|---|
| Silhouette | 0.331 | 0.296 | **0.358** | 0.349 |

k = 5 is the best. Search is capped at 6 because the silhouette keeps rising with larger k (0.387 at k = 8), which would give clusters too fine to interpret.

**The five clusters:**

| Cluster | Hours | Avg traffic (veh/hr) | Congested | Weekend | Weather severity | What it represents |
|---|---|---|---|---|---|---|
| 0 | 30.8% | 5,288 | 40% | 0% | 0.13 | **Weekday daytime demand:** commutes and midday, clear weather |
| 2 | 12.7% | 3,978 | 21% | 9% | 2.48 | **Bad weather hours:** rain, snow and storms, mostly weekday daytime |
| 3 | 14.2% | 3,912 | 1% | 100% | 0.30 | **Weekend daytime:** busy but almost never congested |
| 4 | 29.1% | 1,531 | 0% | 0% | 0.30 | **Weekday nights:** 66% of its hours are at night |
| 1 | 13.3% | 1,192 | 0% | 100% | 0.55 | **Weekend nights:** the quietest group |



- **Cluster 2 is a time-of-day effect.** Its hours are mostly weekday daytime which is busy anyway. 
- **Most of the structure is weekday or weekend crossed with day or night.** This is also what we saw in part 2's heatmap.
- **`traffic_volume` is one of the inputs,** so the clusters partly restate how busy the hour was.

### 4.2 Association rule mining

**Items.** Each hour is a transaction made of four kinds of item (15 items in total):

- time of day: 
    - Night (23:00 to 05:59)
    - Morning peak (06:00 to 08:59)
    - Midday (09:00 to 14:59)
    - Afternoon peak (15:00 to 17:59)
    - Evening (18:00 to 22:59)
- day type: Weekday or Weekend
- weather group: Clear, Cloudy, Wet (rain, drizzle, thunderstorm, squall), Snow, Low visibility (mist, fog, haze, smoke)
- congestion level from Part 2: Low (at or below 1,248.5 vehicles per hour), Medium, High (above 4,952). Base rates are 25%, 50% and 25%.

**Method.** Apriori ran with minimum support 1% and rules of the form kept {time, day, weather} → congestion level. That gave 213 frequent itemsets and 124 candidate rules.

**Filters.** Keep a rule only if its confidence is at least 60% and it beats every simpler version of itself by at least 2 percentage points. Without the second filter, the top of the list fills with near-duplicates such as "Night" and "Night + Clear". 



**The ten highest-lift rules:**

| # | If the hour is... | Then congestion is | Confidence | Lift | Share of hours |
|---|---|---|---|---|---|
| 1 | Weekday + morning peak + wet | High | 95% | 3.8 | 1.2% |
| 2 | Weekday + afternoon peak | High | 92% | 3.7 | 8.2% |
| 3 | Weekday + morning peak + low visibility | High | 92% | 3.7 | 1.5% |
| 4 | Weekday + morning peak | High | 89% | 3.6 | 7.9% |
| 5 | Night + snow | Low | 83% | 3.3 | 1.4% |
| 6 | Weekend + night | Low | 82% | 3.3 | 6.9% |
| 7 | Night | Low | 80% | 3.2 | 23.5% |
| 8 | Morning peak + wet | High | 71% | 2.8 | 1.2% |
| 9 | Afternoon peak + cloudy | High | 70% | 2.8 | 4.2% |
| 10 | Afternoon peak | High | 68% | 2.7 | 8.5% |

**In plain language**

- **On weekdays, the commute hours are almost always in the busiest quarter of traffic.** Nine mornings and afternoons in ten are High.
- **At night, four in five hours are in the quietest quarter.**
- **Weekends rarely reach High.** Weekend midday and afternoon hours are Medium about 91% of the time.


---

## 5. Deep learning with explainability (Task 3)


A simple neural network was used for demand prediction. It consists of a feed-forward network on the same 26 features and the same chronological split as Task 1.

- **It can be compared directly.** It predicts the same target (`traffic_volume`), so its error can be compared to the Task 1 regressors.
- **An LSTM is a poor fit for these gaps.** The data has 11,976 missing hourly timestamps, which break the continuous sequences an LSTM needs. A CNN needs image data which is not provided.


### 5.1 How it was built

- **Framework:** Keras on TensorFlow.
- **Architecture:** 26 inputs, a dense layer of 64 units, a dense layer of 32 units (both ReLU) and one linear output. It is trained with the Adam optimiser and mean squared error.
- **Target scaling:** the network trains on traffic in thousands of vehicles, because raw values near 3,000 make training unstable.
- **Early stopping:** training stops when the error on a validation set stops improving for 5 epochs, and the best weights are restored. The validation set is the last 10% of the training rows, so it stays in time order. Training stopped at epoch 52 of a possible 100.

### 5.2 Results

| Model | MAE (vehicles/hr) | MAE as % of mean | R-squared | Train R-squared |
|---|---|---|---|---|
| Linear regression | 826 | 25.0% | 0.710 | 0.707 |
| Random forest | 262 | 7.9% | 0.943 | 0.951 |
| **Neural network** | **297** | **9.0%** | **0.938** | **0.947** |

The network is far better than linear regression and close to the random forest, but it does not beat it. It is also not badly overfitted (train 0.947 against test 0.938). This suggests that deep learning adds complexity without adding accuracy.

### 5.3 Explaining the network with SHAP

**Method**  
SHAP assigns each feature a share of the difference between a prediction and the average prediction (in vehicles per hour). The Kernel explainer is used on 100 randomly chosen test hours, against a reference set of 100 training hours. Using 2,000 sampled feature combinations instead of 500 gave the same ranking, so the result is stable.


| Feature | Mean absolute SHAP (vehicles/hr) |
|---|---|
| Hour of day | 1,531 |
| Weekend flag | 231 |
| Day of week | 179 |
| Weather type | 114 |
| Month | 81 |
| Low-visibility flag | 43 |
| Temperature | 41 |


- **Hour of day matters.** On average, knowing the hour moves the prediction by about 1,500 vehicles per hour. Hour, day of week, month and weekend features together carry **90%** of the importance. Weather and temperature carry 10%.
- **Results consistent with other methods.** The random forest gave calendar features 99% of its importance, and the association rules found weather alone weak.
- **The weekend flag shifts predictions by about 230 vehicles per hour,** This is also evident in Part 2 where weekends are quieter.

### 5.4 Limitations

1. **Kernel SHAP treats features as independent,** so it tests combinations that never occur in real data, such as a rush hour time with a night time weather type.
2. **It explains 100 hours, not all 8,115,** because Kernel SHAP is slow. Rare features show zero importance (holiday, snow) most likely because none of the 100 sampled hours had them. That is not evidence that they have no effect.
3. **One chronological split.** A single test period returns 1 estimate and not a range.

---

## 6. Experiment tracking with MLflow (Task 4)

MLflow was chosen because it connects to the MLOps component (later tasks).

### 6.1 How it was implemented

`task_4_MLflow_tracking.py` retrains the Task 1 models and the Task 3 network by calling their own training functions, so the tracked models are the same ones reported above. It then records each as an MLflow run.

- **Store:** a local SQLite database (`mlflow/mlflow.db`), with model files saved in `mlflow/artifacts/`, inside the project folder.
- **Per run:** the model's settings (parameters), the test results (metrics), the number of training rows and features, and the model itself saved with its input and output schema. The neural network run also stores the SHAP plot and table.
- **Two experiments, five runs:**

| Experiment | Runs |
|---|---|
| `high-risk-classification` | Logistic regression, random forest |
| `traffic-volume-regression` | Linear regression, random forest, neural network |

- **Model versions:** the three traffic volume models are registered in the MLflow model registry as versions of one model, `traffic-volume-model`. On a fresh store, version 1 is linear regression, version 2 the random forest and version 3 the neural network.
- **Summary file:** `mlflow/runs_summary.csv` lists the runs from the latest execution, with each model's version. The database is committed from the final run, so the runs, metrics and versions can be opened in the MLflow interface. The artifact folder is git-ignored. Both contain absolute paths from my machine, so saved models can only be loaded there.
- **Logging:** the script follows the same logging pattern as the others. It raises a WARNING if an experiment already holds runs from an earlier execution.
- **Viewing:** `python -m mlflow ui --backend-store-uri sqlite:///part3_machine_learning/mlflow/mlflow.db` opens a page where runs can be sorted and compared side by side.


### 6.3 What value it adds

1. Models can be compared in one place, with their settings. The regression experiment lists linear regression, the random forest and the neural network together, each with its parameters, instead of across three files.

2. Reruns are recorded and not overwritten. A CSV is replaced each time a script runs. MLflow keeps every run and every model version, so a change in results can be traced.

3. Models can be reloaded by version. A registered model can be loaded and carries its expected inputs and outputs. The deployment and monitoring tasks can reuse this, and a monitoring check can compare new results against these recorded baselines.

### 6.4 Limitations

1. **It only records what the script logs.** MLflow stores row counts but no fingerprint of the data, so it cannot show that two runs used identical data.
2. **It is a local, single-user store.** There is no access control, and the database holds absolute paths, so it does not move cleanly between machines. A team would need a tracking server.


---

## 7. Travel-time recommendation system (Task 5)

### 7.1 What it does

The dataset covers one corridor, so the system recommends when to travel, not which route. For a day type (weekday or weekend) and a weather condition, it finds the lowest-traffic window in a search range and writes a plain-language sentence. 

### 7.2 How it was built

- **No new model.** Hour of day carries most of the importance in both the random forest and SHAP (sections 3 and 5), so average traffic by hour is the natural basis. Averages are also easy to explain to a non-technical reader.
- **Profile.** The script averages `traffic_volume` for every combination of day type, weather group and hour of day and saves them to `recommendation_system/hourly_profile.csv`.
- **Day type.** Weekday or weekend, from `is_weekend`.
- **Weather groups.** Dry (clear, clouds), wet (rain, drizzle, mist, fog, haze, smoke) and severe (snow, thunderstorm, squall), plus "any weather".
- **Window search.** It slides a window (default 1 hour) across a search range (default 6:00 AM to 6:00 PM), picks the lowest average and compares it with the busiest window in the same range.
- **Weather comparison.** For wet and severe weather, the sentence also says how traffic at the recommended time compares with dry weather.
- **Enough data.** If any hour in the range has fewer than 20 recorded hours for the chosen weather, the system uses all weather instead.
- **Outputs.** `travel_recommendations.csv` records one row for each of the 8 day type and weather combinations. 

### 7.3 Results

| Day type | Weather | Recommended window | Average volume | Below the busiest hour |
|---|---|---|---|---|
| Weekday | Any | 10:00 to 11:00 AM | 4,401 | 29% (4:00 PM peak) |
| Weekday | Dry | 10:00 to 11:00 AM | 4,428 | 30% |
| Weekday | Wet | 10:00 to 11:00 AM | 4,396 | 29% |
| Weekday | Severe | 10:00 to 11:00 AM | 4,162 | 28% |
| Weekend | Any | 6:00 to 7:00 AM | 1,103 | 75% (1:00 PM peak) |
| Weekend | Dry | 6:00 to 7:00 AM | 1,110 | 75% |
| Weekend | Wet | 6:00 to 7:00 AM | 1,113 | 75% |
| Weekend | Severe | 6:00 to 7:00 AM | 991 | 76% |

- **The weekday window sits between the two peaks.** Morning traffic peaks around 7:00 AM and afternoon traffic around 4:00 PM, so mid-morning is the quiet gap.
- **The weekend answer is at the edge of the range.** 6:00 AM is the first hour searched, so earlier hours are quieter still. Use `--start` to move the range.
- **After 6:00 PM traffic keeps falling.** On weekdays the average is about 2,700 vehicles per hour at 9:00 PM. Searching up to 10:00 PM (`--end 22`) would pick that hour instead of the mid-morning one.

### 7.4 Limitations

1. The figures use all hours from 2012 to 2018, including the test period of Task 1. They describe typical traffic only.
2. The default is 6:00 AM to 6:00 PM. Without a range, the answer would always be the small hours of the night.

---

## 8. MLOps and deployment simulation (Task 6)

### 8.1 Model versioning (Task 6.1)

**How versions are recorded.** The three traffic volume models are registered in the MLflow model registry as one model, `traffic-volume-model`. Each version is linked to the run that produced it, so its settings, data sizes and metrics can be traced from the version number. The run IDs are in `mlflow/runs_summary.csv`.

#### MLflow screenshot - Model versioning
![alt text](image-1.png)


### 8.2 Experiment tracking (Task 6.2)

This is the MLflow tracking built in Task 4 (section 6), so nothing separate was added. The table shows where each item in the brief is covered.

#### MLflow screenshot - experiment tracking
![alt text](image.png)


### 8.3 Model deployment with FastAPI (Task 6.3)

**What it is.** `deployment/task_6_model_api.py` deplpoys the random forest regressor from Task 1 as a web service. It has the lowest error of the three traffic volume models. A client sends a date, hour and weather as JSON and receives a predicted traffic volume in vehicles per hour.

**How it works.**
1. At start-up the service loads `models/regression_random_forest.joblib` and the feature list from Task 1. It also reads the training data to get the scaling constants for temperature (mean and standard deviation) and cloud cover (minimum and maximum).
2. For each request it builds the same 26 features the model was trained on: hour, day and month as sine and cosine pairs, the weekend and holiday flags, one column per weather type, the scaled temperature and cloud cover, log rainfall, and the rain, snow, freezing, high temperature and low visibility flags. Rare weather types (smoke, squall) are grouped as "Other", as in training.
3. The model predicts, and the service returns the value rounded to a whole number and never below zero.
4. Every request and any failure are written to `model_api.log`.


### 8.4 Monitoring (Task 6.4)

**What it checks.** `monitoring/task_6_monitoring.py` runs two checks on the served random forest and writes the results to CSV files and a log. The test period (26 October 2017 to 30 September 2018) stands in for live traffic and the training period is the reference.

**Prediction error drift.**
- For each calendar month it computes the model's mean absolute error and divides it by the test error recorded in Task 1 (262 vehicles per hour, from `regression_metrics.csv`).
- A month is an `ALERT` when the ratio is above 1.25, meaning the error has grown by more than a quarter.
- October 2017 is skipped because it has only 126 hours (the minimum is 300).

| Month | Hours | MAE | Times the baseline | Status |
|---|---|---|---|---|
| 2017-11 | 716 | 338 | 1.29 | ALERT |
| 2017-12 | 740 | 377 | 1.44 | ALERT |
| 2018-01 | 742 | 354 | 1.35 | ALERT |
| 2018-02 | 672 | 261 | 1.00 | OK |
| 2018-03 | 733 | 225 | 0.86 | OK |
| 2018-04 | 720 | 314 | 1.20 | OK |
| 2018-05 | 743 | 230 | 0.88 | OK |
| 2018-06 | 719 | 164 | 0.63 | OK |
| 2018-07 | 744 | 243 | 0.93 | OK |
| 2018-08 | 740 | 159 | 0.61 | OK |
| 2018-09 | 720 | 220 | 0.84 | OK |

**Feature distribution drift.**
- For four inputs it computes the population stability index (PSI) between the training period and the production period. PSI measures how far the mix of values has moved, and above 0.25 is the usual cut-off for a large shift. Temperature is split into 10 equal bins from the training data. Cloud cover, weather type (rare types grouped as Other) and whether it was raining use their own values.

| Input | PSI | Status |
|---|---|---|
| `temp_c` | 0.109 | OK |
| `clouds_all` | 0.855 | DRIFT |
| `weather_group` | 0.049 | OK |
| `is_raining` | 0.000 | OK |

**What the results mean.**
- **The November to January alerts are real.** The model is least accurate around holidays. Within two days of a holiday in the dataset its error is 418 vehicles per hour, against 235 on other days. Without those days, November falls to 258 (about the baseline), but December (354) and January (322) stay high. The Christmas to New Year period affects more than the days next to the holidays, and the model knows about only 53 holiday hours in training. The data cannot confirm this.
- **Temperature, weather type and rain are stable.**

**Simulation.** Running with `--simulate` cuts traffic volume by 30% (for example a lane closure) and adds 10 degrees to temperature in the production data, without changing the model's inputs. Every month then shows `ALERT` (3.2 to 4.1 times the baseline) and temperature shows `DRIFT` (PSI 0.810). This shows the checks fire when something does go wrong.



### 8.5 Alerting (Task 6.5)

**What it does.** `monitoring/task_6_alerting.py` reads the two CSV files written by the monitoring script and prints one overall status for a month, `PASS / Normal` or `ALERT / Requires investigation`. By default it checks the most recent month, and `--month` picks another.

**The rule.**
- The status is `ALERT` when that month's prediction error is above 1.25 times the recorded error, which is the `ALERT` flag the monitoring script already sets. Otherwise it is `PASS`.
- Feature drift is printed as a note and does not change the status. The input that drifts in this data is cloud cover, which the model barely uses, so a status that always read `ALERT` would hide the months that matter.

**How it reports.**
- The status, the month, the error against the baseline, any earlier months with an error alert, and a note for each drifted input.
- `alerting.log` records each check, as a WARNING when it raises an alert.

**Results**

| Command | Month | Error against baseline | Status |
|---|---|---|---|
| Default, real data | 2018-09 | 0.84 times | PASS / Normal |
| `--month 2017-12` | 2017-12 | 1.44 times | ALERT / Requires investigation |
| `--simulate` | 2018-09 | 3.81 times | ALERT / Requires investigation |


**What an alert should lead to.** Open `error_drift.csv` to see which months are affected, then check the drift notes, then look for a cause: holidays, a change in the data feed, or a real change in traffic. If the cause is lasting, retrain the model and register a new version.