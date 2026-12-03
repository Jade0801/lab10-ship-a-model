# REPORT: hand-over note for the operations lead

**What it is.** StationWatch estimates the chance that a station runs out of bikes in the next hour and warns when that chance is at least 50%. I ship **v0002**, a logistic regression (C = 0.01). Start the app from the repository root:

`MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`.

**How I chose.** About 25% of station-hours are labelled "runs empty", so accuracy flatters a useless model. I chose on **average precision** on the validation rows: it does not depend on the warning threshold. The most-common-label baseline scores 0.252 (accuracy 0.748, recall 0). Four logistic regressions (C from 0.01 to 10) are **effectively tied**: they sit within 0.0063 of the best, which is the range over seeds. The forests (best 0.733) are clearly behind. I broke the tie by the rule written in the code before the sweep: simplest model type first, then highest validation score.

**What it scores.** Validation average precision over seeds 42, 43 and 44: mean 0.760, range 0.757 to 0.763. Test rows, scored once for the chosen model: average precision 0.799, accuracy 0.854, precision 0.859, recall 0.503. The figure accuracy hides: the baseline already gets 0.748 accuracy while finding no empty stations, and this model still misses 150 of 302 empty station-hours (25 false alarms among 177 warnings). A test score above the validation score is split luck, not proof of a better model.

**Trace and repeat.** Each run is in `runs/runs.jsonl` with its settings, data fingerprint (training rows: 0bcec900b8a43064) and Git commit; `reports/results.csv` lists them. Library versions and the model-file hash are in `registry/v0002/metadata.json`. `python -m stationwatch.cli sweep` recreates `reports/`; rerunning gives byte-identical files.

**Where it fails, and what I did not test.** At 50% it catches about half of the stations that run empty. Among the tied models, C = 10 caught 60% on validation but with 76 false alarms instead of 42, so a lower threshold is a real trade-off for you to decide. I did not tune or test any other threshold, or check calibration. The data is invented and covers only capacities 15, 19, 23, 27 and 35, hours 5 to 22 and no seasons, so real stations may behave differently.
