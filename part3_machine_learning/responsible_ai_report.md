# Responsible and Sustainable AI Report (Task 7)
 
**Scope:** the random forest that predicts hourly traffic volume (served in the API and watched by the monitoring scripts), the proxy labels, and the travel-time recommendations. 
 
---
 
## 1. Bias and fairness
 
### Coverage limits
 
- **One station, one direction.** Findings and travel windows apply to westbound I-94 only.
- **22.8% of hours are missing** (11,976 of 52,551). 2014 and 2015 are 51% and 41% recorded, while 2017 and 2018 are 99% or better, so the test period is the best-covered part of the data.
- **Rare weather has few examples:** snow 2,297 hours, thunderstorm 453, smoke 15, squall 1.
- **Missing useful information:** speed, incidents, road works and events.

### Proxy labels and their risks
 
- **`high_risk` (accident risk)** is defined as traffic above the median (3,427 vehicles per hour) and snow, thunderstorm, squall, fog, mist, haze or smoke. It is circular: the classifiers' scores (ROC AUC 0.994 and 0.996) show they recover this rule, not that they predict accidents. It also misses hazards on quiet roads, such as ice at 3:00 AM, and ignores rain and freezing. It must not be used to rank roads, direct enforcement or tell people a road is safe.
- **Congestion levels and `is_congested` (above 5,500).** They are relative to this route's history, so "High" does not mean over capacity. The quartiles were computed on the whole dataset, including the test period. 
- **Weather severity (0 to 3) and low visibility.** Both are grouped from the weather type. Visibility was never measured.
### Uneven errors
The random forest's average error is 262 vehicles per hour (7.9% of average traffic), but it is not the same everywhere.
 
 - **The weakest spots are holidays.** The error is higher near holidays than on other days. 
- Predictions are least reliable for holiday and bad-weather travel. The data has no demographic information, so groups of people.

---
 
## 2. Governance and sustainability
 
### Oversight before the model is trusted
 
The model should be used as a guide until the following are in place.
 
- **An intended-use statement:** advice only, never accident prediction or enforcement.
- **Validation on unseen data,** from another period and other roads.
- **A named owner, human override and controlled releases** (approval / rollback). 
- **Monitoring with a rule for pausing the model, and a pilot before live use.** 
### Resource trade-offs
 
- **The direct footprint is small.** Every model trains in seconds to about two minutes on a laptop. 
- **Random forest over linear regression:** the error falls by about two thirds (826 to 262).
- **Random forest over the neural network:** the neural network is not better (297), takes about 12 seconds against 2.5, and needs TensorFlow. Explaining it with SHAP took about 100 seconds.
 