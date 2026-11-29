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
└── part3_machine_learning/

```

The python scripts import from each other. Data is cleaned in `pipeline.py` and `clean_data()` is called in `feature_engineering.py` and `visualizations.py`. The CLI calls the `.py`s too. There is no intermediate cleaned `.csv`.

## 3. Tools and technologies
- `Python (3.14.4)` with `pandas (3.0.6)`, `numpy (2.5.4)` and `matplotlib (3.11.2)` (Agg backend, no display)
- Standard library: `logging`, `argparse`, `pathlib`, `datetime`
- SQLite for the Part 1 queries
- PowerBI for the Part 1 dashboard
- Part 3 tools TBD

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

## 6. Machine learning models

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

## 8. Reproducing the main analysis or results
1. Install the required python libraries then run `python visualizations.py` from `part2_python/`.
2. Check that `pipeline.log` shows `48204 raw rows -> 40575 clean rows`. After feature engineering, data should have `40,575 rows x 41 columns`. After visualizations, there should be 4 `.pngs` saved in the `figures/` folder
3. Run the CLI examples and compare with outputs


## 9. Important assumptions or limitations
- Data gaps are not filled. The data has missing hourly timestamps. In `figures/congestion_over_time.png`, months with hourly data that is less than 75% are flagged out as gaps. 
- Duplicated timestamps are merged. Rows sharing a `date_time` are merged into 1 row with maximum `traffic_volume` and average `temp`. The original order of the `.csv` is also preserved so the first weather label was kept.
- 10 temperature recording 0K were nullified in the PowerBI (Part 1) but replaced with monthly median in `pipeline.py` (Part 2). This has no significant impact on the analysis.
- The congestion thresholds are set at 5,500 vehicles / hour with Low/Medium/High quartile boundaries computed on the entire dataset.