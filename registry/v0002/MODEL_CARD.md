# Model card: StationWatch v0002

## Intended use

Estimates the chance that a Lakeshore Bike Share station runs out of bikes in the next hour, so the operations lead can send a van early. A station gets a warning when the chance is at least 50%. It is a decision aid for one planning question. It is not a guarantee, and it must not be used for stations or conditions listed under Limits.

## Model

- Kind: logistic regression, C = 0.01, inputs standardised
- Run name: logreg_C0.01 (role: chosen)
- Seed: 42; warning threshold: 0.5
- Code version: a5349b7
- Model file: model.joblib (SHA-256 df3f7207dc6e63ada307082773e8a70f3ab470387feb5b7e59149bafae4fa434)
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
| Average precision (the measure used to choose) | 0.252 | 0.763 |
| Recall (empty stations caught) | 0.000 | 0.493 |
| Precision (warnings that were right) | 0.000 | 0.780 |
| F1 | 0.000 | 0.604 |
| Accuracy | 0.748 | 0.838 |

**Test rows**

| Measure | Baseline (always 'no') | This model |
|---|---|---|
| Average precision (the measure used to choose) | 0.252 | 0.799 |
| Recall (empty stations caught) | 0.000 | 0.503 |
| Precision (warnings that were right) | 0.000 | 0.859 |
| F1 | 0.000 | 0.635 |
| Accuracy | 0.748 | 0.854 |

The test rows were scored once, after the model was chosen on the validation rows. The baseline was scored on them in the same step.

On the test rows it misses 150 of 302 station-hours that ran empty (recall 50.3%) and raises 25 false alarms out of 177 warnings (precision 85.9%).

Over seeds 42, 43, 44 the validation average precision had mean 0.760 and range 0.757 to 0.763.

Candidates within that seed range of the best (logreg_C0.01) are treated as tied: logreg_C0.01, logreg_C0.1, logreg_C1, logreg_C10. Tie-break: simplest model type first (logreg before forest), then highest validation score.

## Limits

This model has not seen:

- Real stations. Every row is invented, so the numbers say how the method works on this table, not how it will do in the city.
- Capacities other than 15, 19, 23, 27, 35 docks.
- Hours outside 5 to 22, temperatures outside -16.7 to 45.3 °C, rain above 5.0 mm, or more than 719 minutes since a restock.
- Changes over time (seasons, new stations, new habits) or any live data.

Known weaknesses:

- At the threshold of 50% it still misses some stations that run empty. Lowering the threshold catches more but raises more false alarms; that trade-off was not tuned or tested.
- Probabilities were not checked for calibration.
