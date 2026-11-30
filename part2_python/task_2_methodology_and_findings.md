# Part 2 Report: Python Pipeline, Features and Visualisations
 
**Data:** Metro Interstate Traffic Volume, 48,204 hourly records from 2 Oct 2012 to 30 Sep 2018 (traffic volume in vehicles per hour, with temperature, rain, snow, cloud cover, weather type and holiday flags). It covers one road, so the findings describe this corridor only.
 
---
 
## 1. Methodology
 
**Cleaning (`pipeline.py`).** The data goes from 48,204 to 40,575 rows.
 
- Text in `weather_description` was standardised (casing and spaces) and 17 exact duplicate rows were dropped.
- 7,612 rows that shared a timestamp were merged into one row per hour. Traffic volume takes the maximum and temperature the average. 
- 10 impossible temperatures (0 K) and 1 impossible rainfall value (9,831 mm) were set to missing and filled with the monthly median.
- 2 zero-traffic hours were kept (might be possible sensor outage).
- a good chunk of timestamps are missing. They were left as missing.

**Feature engineering (`feature_engineering.py`).** 41 columns are built from the 9 cleaned ones.
 
- **Time:** hour, day of week, month and a weekend flag, plus sine and cosine versions of hour, day and month so that 23:00 sits next to 00:00.
- **Weather:** one column per weather type (types with under 100 rows are grouped as Other), temperature in Celsius, and flags for rain, snow, freezing, high temperature and low visibility.
- **Scaled:** standardised temperature, rescaled cloud cover and log-transformed rainfall.
- **Targets:** a Low, Medium or High congestion level from the quartiles of traffic (Q1 = 1,248.5 and Q3 = 4,952), and a congested flag for hours above 5,500 vehicles (15.1% of hours).

**Visualisations (`visualizations.py`).** Four figures are saved to `figures/`: traffic demand by hour, weekday vs weekend trarffic, traffic by weather, and congestion over time.
 
**Command-line tool (`cli_app/traffic_query_cli.py`).** It answers three queries on the cleaned data: `lookup` an hour or a day, `peaks` (busiest hours) and `compare` (weekday against weekend). 
 
**Logging.** Every script writes INFO, WARNING and ERROR messages to a log file.
 
---
 
## 2. Findings
 
| Figure | Finding |
|---|---|
| Traffic by hour | Demand peaks at 16:00 with 5,709 vehicles per hour on average. A smaller morning peak comes at 07:00 (4,770). |
| Weekday against weekend | Weekdays average 3,557 vehicles per hour and weekends 2,624, so weekdays are 36% busier. On weekdays the afternoon peak is 6,241. Weekends has no rush hour and peak at 13:00 with 4,408. |
| Traffic by weather | Median traffic differs by 2.2 times between weather types across all hours, but by only 1.09 times within weekday rush hours (06:00 to 08:59 and 15:00 to 17:59). Fog and mist look quiet mostly because they occur in quiet early-morning hours.  |
| Congestion over time | Congested hours (above 5,500 vehicles) are about 11% of hours in December and January and about 17% in March to May. |
 
---
 
## 3. Limitations
 
- **Gaps are not filled.** Hourly timestamps are missing, including a long stretch between September 2014 and June 2015. In the congestion figure, months with under 75% of their hours recorded (20 of 72) are shown as gaps, not low values.
- Congestion traffic volume of 5,500 is a fixed cut-off, and the quartiles are computed on the whole dataset.
- The findings may not apply to other roads or cities.
 