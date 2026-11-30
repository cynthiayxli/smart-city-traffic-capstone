# Smart City Mobility Analytics: Metro Interstate Traffic Volume
A three part capstone that analyses hourly traffic on a US interstate (westbound I-94) traffic volume.
It covers SQL, dashboard analysis (PowerBI), a Python data pipeline with feature engineering and visualisations, and a small command-line query tool as well as machine learning models.

## 1. Project Description
The dataset has 48,204 raw hourly records dating from (02-Oct-2012 to 30-Sep-2018). Dataset consists of traffic volume, temperature, rain, snow, cloud cover, weather type and holiday flags.

| Part | Focus | Main outputs |
|---|---|---|
| 1. Data Analytics | SQL analysis, Power BI dashboard, statistics | `insights_report.pdf` |
| 2. Python | Cleaning pipeline, feature engineering, visualisations, CLI app, logging | Four scripts, `figures/`, log files |
| 3. Machine Learning | Models, tracking, deployment, monitoring, responsible AI | **TODO** |

## 2. Repository structure

```
smart-city-traffic-capstone/
├── README.md
├── part1_data_analytics/
│   ├── sql/                                    SQL scripts (SQLite)
│   ├── powerbi/                                Power BI dashboard
│   ├── statistics/                             statistical analysis
│   └── insights_report.pdf
├── part2_python/
│   ├── Metro_Interstate_Traffic_Volume.csv     raw data (read-only input)
│   ├── pipeline.py                             cleaning pipeline + shared logging setup
│   ├── feature_engineering.py                  ML-ready features and targets
│   ├── visualizations.py                       4 visualisations saved to figures/
│   ├── cli_app/
│   │   ├── traffic_query_cli.py                mini command-line application
│   │   └── traffic_query_cli.log               CLI log (appended on every query)
│   ├── figures/                                PNG output of visualizations.py
│   └── pipeline.log                            log of pipeline, feature_engineering and visualisations
│   └── task_2_methodology_and_findings.md      short report summarising methodogy and findings from task 2
└── part3_machine_learning/
    ├── notebooks/
    │   ├── task_1_supervised_ML_model.py       classification and regression
    │   ├── task_2_unsupervised.py              K-means and association rules
    │   ├── task_3_deep_learning.py             neural network and SHAP
    │   └── task_4_MLflow_tracking.py           MLflow experiment tracking
    ├── models/                                 saved models, metrics tables, SHAP outputs
    ├── mlflow/                                 runs_summary.csv, mlflow.db (artifacts/ is git-ignored)
    ├── recommendation_system/                  task_5_recommendation_system.py and two CSV outputs
    ├── deployment/                             task_6_model_api.py (FastAPI service for one model)
    ├── monitoring/                             task_6_monitoring.py, task_6_alerting.py and CSV outputs
    ├── task_3_report.md                        methodology and findings for Part 3
    ├── supervised_models.log                   task 1 log
    ├── unsupervised_models.log                 task 2 log
    ├── deep_learning.log                       task 3 log
    ├── mlflow_tracking.log                     task 4 log
    ├── recommendation.log                      task 5 log
    ├── model_api.log                           task 6.3 - deployment log
    ├── monitoring.log                          task 6.4 - monitoring log 
    ├── alerting.log                            task 6.5 - alerting log 
    └── responsible_ai_report.md                bias, fairness, governance and sustainability
```

The python scripts import from each other. Data is cleaned in `pipeline.py` and `clean_data()` is called in `feature_engineering.py` and `visualizations.py`. The CLI calls the `.py`s too. There is no intermediate cleaned `.csv`.

## 3. Tools and technologies
- `Python (3.14.4)` with `pandas (3.0.6)`, `numpy (2.5.4)` and `matplotlib (3.11.2)` (Agg backend, no display)
- Standard library: `logging`, `argparse`, `pathlib`, `datetime`
- SQLite for the Part 1 queries
- PowerBI for the Part 1 dashboard
- Part 3 tools: `scikit-learn (1.9.1)` (models, K-means), `mlxtend (0.25.0)` (association rules), `TensorFlow (2.22.0rc1)` with `Keras (3.15.1)` (neural network), `SHAP (0.54.1)` (explainability), `MLflow (3.17.0)` (experiment tracking), `FastAPI (0.143.0)` with `uvicorn (0.54.0)` (model service), `joblib (1.6.0)` (saving models)

## 4. Running the Python code for Part 2
Run everything from the `part2_python` folder. The raw `.csv` is in the same folder

```powershell
cd  part2_python

python pipeline.py                  #import and clean the data
python feature_engineering.py       #runs pipeline.py + add features and targets
python visualizations.py            #runs feature_engineering.py and saves 4 visualisations in figure/
```
Each script runs on its own. Add `--debug` to any command to include DEBUG message in the console and log (i.e. `python pipeline.py --debug`)

## 5. Running the mini application
The command-line tool queries the cleaned data. You can run it from `part2_python` folder as well:

```powershell
python cli_app/traffic_query_cli.py <command> [arguments]
```

| Command | Example | Output |
|---|---|---|
| `lookup` | `lookup "2016-10-02 09:00"` | Traffic, congestion level, weather and holiday for that hour |
| `lookup` | `lookup 2016-10-03` | Day summary with busiest and quietest hours and an hourly table |
| `peaks` | `peaks --top 3` | The busiest hours of the day by average traffic (default 5, range 1 to 24) |
| `compare` | `compare` | Average weekday traffic versus weekend traffic |

Use `--help` or `<command> --help` for usage. Time arguments need double quotes. Minutes are rounded down to the hour because we only have hourly data.

## 6. Machine learning models (Part 3)
The full methodology, results and limitations can be found in `part3_machine_learning/task_3_report.md`. The responsible AI report can be foudn in `part3_machine_learning/responsible_ai_report.pdf`

### Running the Part 3 scripts
Run these from the repository root. Each script locates the data from its location so the working folder doesn't matter.

```powershell
python part3_machine_learning/notebooks/task_1_supervised_ML_model.py
python part3_machine_learning/notebooks/task2_unsupervised.py
python part3_machine_learning/notebooks/task_3_deep_learning_with_explainability.py     # SHAP
python part3_machine_learning/notebooks/task_4_MLflow_tracking.py   # retrains model
python part3_machine_learning/recommendation_system/task_5_recommendation_system.py
python part3_machine_learning/deployment/task_6_model_api.py   # starts the API and keeps running, stop with Ctrl+C
python part3_machine_learning/monitoring/task_6_monitoring.py   # add --simulate to see fire alerts
python part3_machine_learning/monitoring/task_6_alerting.py     # PASS or ALERT, needs monitoring to be run first
```

Add `--debug` to any of them for DEBUG lines in the log. Task 4 imports the Task 1 and Task 3 scripts.

### Experiment tracking with MLflow (Task 4)
`task_4_MLflow_tracking.py` retrains the models from Task 1 and the neural network + records settings, metrics and model with every run. There are 2 experiments and 5 runs:

| Experiment | Runs |
|---|---|
| `high-risk-classification` | Logistic regression, Random forest |
| `traffic-volume-regression` | Linear regression, Random forest, Neural network |

The 3 traffic volume models are also registered in the MLflow model registry as versions of 1 model - `traffic-volume-model`. v1 = linear regression, v2 = random forest and v3 = neural network.

To browse the runs, start the MLflow interface from the repo root and open http://127.0.0.1:5000

```powershell
python -m mlflow ui --backend-store-uri sqlite:///part3_machine_learning/mlflow/mlflow.db
```

### Travel time recommendation (Task 5)
`task_5_recommendation_system.py` averages historical traffic volume by day type (weekends vs weekday), weather group and hour. It then picks the lowest traffic window in a search range and returns results in plan language. 

The syntax is:

```powershell
python part3_machine_learning/recommendation_system/task_5_recommendation_system.py                       # returns all 8 combinations
python part3_machine_learning/recommendation_system/task_5_recommendation_system.py --day weekday --weather wet
python part3_machine_learning/recommendation_system/task_5_recommendation_system.py --day weekend --start 8 --end 20 --length 2
```
For details on syntax, please use `--help`

### Deployment mock up (Task 6.3)
`task_6_model_api.py` deploys Task 1's random forst traffic volume model as a small `FastAPI` web service. It accepts a date, hour and/or weather and returns a predicted traffic v olume. Pre-requisite is `models/regression_random_forst.joblin`.

To access the API, run the command below then open http://127.0.0.1:8000/docs. The page listst he endpoints and has a *Try it out* button. You'd need to enter the requirements in `.json` format.
```powershell
python part3_machine_learning/deployment/task_6_model_api.py
```


## 7. Logging configuruation
- Every module uses `logger = logging.getlogger(__name__).
- Handlers are setup by `setup_logging()` in `pipeline.py`. It attaches one console handler and one file handler to the root logger.
- Format: `%(asctime)s | %(levelname)-8s | %(name)s | %(message)s`
- Levels defined below:

| Level | Used for |
|---|---|
| INFO | Stage start and end, row counts, files saved, which CLI command ran and with what arguments |
| WARNING | Data problems that are handled (duplicates, impossible values, gaps, empty query results) |
| ERROR | Failures and invalid user input |
| DEBUG | Detail such as column summaries and intermediate numbers. Only shown with `--debug`. |

- The CLI's `emit()` function prints query results to stdout
- `Matplotlib` and `PIL` loggers are set to WARNING so internal messages don't flood the log

| File | Written by | Mode |
|---|---|---|
| `part2_python/pipeline.log` | `pipeline.py`, `feature_engineering.py`, `visualizations.py` | Overwritten on each run |
| `part2_python/cli_app/traffic_query_cli.log` | `traffic_query_cli.py` | Appended on every query |

Because `pipeline.py`, `feature_engineering.py` and `visualizations.py` builds on each other, please run `visualizations.py` to leave a log that covers cleaning, features and visualizations together. The CLI keeps its own log which is never overwritten.

Part 3 scripts use the same setup and each write their own log in `part3_machine_learning/`. These are overwritten on each run:

| File | Written by |
|---|---|
| `supervised_models.log` | `task_1_supervised_ML_model.py` |
| `unsupervised_models.log` | `task_2_unsupervised.py` |
| `deep_learning.log` | `task_3_deep_learning.py` |
| `mlflow_tracking.log` | `task_4_MLflow_tracking.py` |
| `recommendation.log` | `task_5_recommendation_system.py` |
| `model_api.log` | `task_6_model_api.py` |
| `monitoring.log` | `task_6_monitoring.py` |
| `alerting.log` | `task_6_alerting.py` |

In the part 3 scripts, the Part 2 cleaning messages are set to ERROR so each log only holds that script's own steps.


## 8. Reproducing the main analysis or results
1. Install the required python libraries then run `python visualizations.py` from `part2_python/`.
2. Check that `pipeline.log` shows `48204 raw rows -> 40575 clean rows`. After feature engineering, data should have `40,575 rows x 41 columns`. After visualizations, there should be 4 `.pngs` saved in the `figures/` folder
3. Run the CLI examples and compare with outputs
4. For Part 3: The random seeds are fixed at *42* so `scikit-learn` results shoudl match exactly. The results for neural network  may differ slightly between machines.


## 9. Important assumptions or limitations
- Data gaps are not filled. The data has missing hourly timestamps. In `figures/congestion_over_time.png`, months with hourly data that is less than 75% are flagged out as gaps. 
- Duplicated timestamps are merged. Rows sharing a `date_time` are merged into 1 row with maximum `traffic_volume` and average `temp`. The original order of the `.csv` is also preserved so the first weather label was kept.
- 10 temperature recording 0K were nullified in the PowerBI (Part 1) but replaced with monthly median in `pipeline.py` (Part 2). This has no significant impact on the analysis.
- The congestion thresholds are set at 5,500 vehicles / hour with Low/Medium/High quartile boundaries computed on the entire dataset.
- Weather group and types defined in the respective scripts are judgement calls (i.e. which weather type is considered servere)