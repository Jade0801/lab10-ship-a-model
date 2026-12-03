# Model card: StationWatch v0001

## Intended use

Estimates the chance that a Lakeshore Bike Share station runs out of bikes in the next hour, so the operations lead can send a van early. A station gets a warning when the chance is at least 50%. It is a decision aid for one planning question. It is not a guarantee, and it must not be used for stations or conditions listed under Limits.

## Model

- Kind: random forest, 300 trees, maximum depth 8
- Run name: forest_t300_d8 (role: alternative)
- Seed: 42; warning threshold: 0.5
- Code version: a5349b7
- Model file: model.joblib (SHA-256 ae8b0c3be1c0c417370fe9800b923439de11cf412891ec8a2622f5d17dfcec92)
- Trained on the training rows only; validation and test rows were not used to fit it.

## Data

- Invented station-hour records, split once and stratified: 3600 training, 1200 validation, 1200 test rows.
- Share of training rows labelled 'runs empty': 25.1%.
- Training-rows fingerprint: 0bcec900b8a43064.
- Inputs: hour, weekday, temp_c, rain_mm, capacity, bikes_now, event_nearby, minutes_since_restock.

## Results

**Validation rows**

| Measure | Baseline (always 'no') | This model |
|---|---|---|
| Average precision (the measure used to choose) | 0.252 | 0.733 |
| Recall (empty stations caught) | 0.000 | 0.603 |
| Precision (warnings that were right) | 0.000 | 0.719 |
| F1 | 0.000 | 0.656 |
| Accuracy | 0.748 | 0.841 |

The test rows were not scored for this version. Only the shipped version has test scores.

On the validation rows it misses 120 of 302 station-hours that ran empty (recall 60.3%) and raises 71 false alarms out of 253 warnings (precision 71.9%).

## Limits

This model has not seen:

- Real stations. Every row is invented, so the numbers say how the method works on this table, not how it will do in the city.
- Capacities other than 15, 19, 23, 27, 35 docks.
- Hours outside 5 to 22, temperatures outside -16.7 to 45.3 °C, rain above 5.0 mm, or more than 719 minutes since a restock.
- Changes over time (seasons, new stations, new habits) or any live data.

Known weaknesses:

- At the threshold of 50% it still misses some stations that run empty. Lowering the threshold catches more but raises more false alarms; that trade-off was not tuned or tested.
- Probabilities were not checked for calibration.
