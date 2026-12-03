# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)

Run: `MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve` (PowerShell: `$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve`)

## What it does

For Lakeshore Bike Share, stationwatch estimates the chance that a station runs out of bikes in the next hour, so a van can be sent early. It is trained on 6,000 invented station-hour records (`bike_data.py`, given and unchanged). The shipped model is **v0002**, a logistic regression. Hand-over details are in [REPORT.md](REPORT.md).

## How to run it (conda, the sweep, the app, pytest)

Run every command from the repository root (`bike_data.py` lives there).

```
conda env create -f environment.yml
conda activate lab10-ship-a-model
python -c "import sklearn, gradio, yaml"

python -m stationwatch.cli sweep                      # recreates reports/
python -m stationwatch.cli register --role alternative # saves v0001 (new version each time)
python -m stationwatch.cli register --role chosen      # saves v0002
python -m stationwatch.cli app-check                   # writes reports/app_check.txt

python -m ruff format --check .
python -m ruff check .
python -m pytest
```

`sweep` rewrites `runs/`, `reports/results.csv` and `reports/final.json` (same numbers every time). `register` never overwrites: running it again adds v0003, v0004, ...; the committed versions are v0001 and v0002.

## Configuration (the order of precedence, and .env.example)

Settings are read in this order, weakest first: defaults in `src/stationwatch/config.py`, a YAML file (`configs/base.yaml`, `configs/forest.yaml`; `--config PATH`), `STATIONWATCH_*` environment variables, then command-line options (for example `--seed 7`). The result is one frozen `Config`, checked when it is built. A misspelled or invalid setting stops the run with a message that names it. `configs/sweep.yaml` lists the runs of the experiment and the seeds used to repeat the chosen settings. `.env.example` names the variables (`MODEL_ROOT`, `MODEL_VERSION`, optional `STATIONWATCH_*`); there are no secrets, and `.env` is ignored by Git.

## Data and split

6,000 rows from `make_station_hours()` with default arguments. About 25% are labelled 1 (runs empty). One stratified 60/20/20 split (3,600 / 1,200 / 1,200) is made with the seed from the Config before anything is fitted. A fingerprint (hash) of the training rows is stored with every run: `0bcec900b8a43064` for seed 42.

## Experiments (what you tried, how you chose, the seeds)

The most-common-label baseline plus eight runs: four logistic regressions (C = 0.01, 0.1, 1, 10) and four random forests (100 or 300 trees, depth 4, 8 or 16), all scored on the same validation rows. I chose on **average precision**, because accuracy rewards always answering "no" (0.748 here). The best settings were repeated on seeds 42, 43 and 44 (each seed has its own split and model). The four logistic regressions are tied within the seed range (0.0063); ties go to the simplest model type, then the highest validation score, which gives C = 0.01. The test rows were scored once, for the chosen model, in `reports/final.json`. All runs are in `reports/results.csv`; the full log is `runs/runs.jsonl` (ignored by Git, recreated by the sweep).

| Result | Average precision | Recall | Precision | Accuracy |
|---|---|---|---|---|
| Baseline (always "no"), test | 0.252 | 0.000 | 0.000 | 0.748 |
| v0002, validation mean over 3 seeds | 0.760 (0.757 to 0.763) | 0.493 | 0.768 | 0.835 |
| v0002, test (scored once) | 0.799 | 0.503 | 0.859 | 0.854 |

## Versions (what each version is, and the pickle warning)

- `registry/v0001`: the best random forest from the sweep (300 trees, depth 8), kept as a comparison. Validation scores only; test rows not scored.
- `registry/v0002`: the chosen logistic regression (C = 0.01). **This is the version we ship.** Test scored once.

Each version holds `model.joblib`, `metadata.json` (settings, metrics, data fingerprint, library versions, hash of the model file) and `MODEL_CARD.md`, which the code writes from the metadata. Loading refuses a model file whose hash does not match.

**Warning:** joblib files are pickles, and loading one can run code. Only load files this project saved itself. Never load a model file from someone else.

## Running the app (environment variables, which version you ship)

`MODEL_ROOT` is the registry folder (default `registry`); `MODEL_VERSION` is a version name or `latest` (default `latest`). **Always set `MODEL_VERSION=v0002`**: the app serves the version you ask for, and if you save a new version and forget to change it, it keeps serving the old one (or, with `latest`, the newest, which may not be the one we ship). The app prints the version it serves when it starts. It listens on `http://127.0.0.1:7860`. Missing or out-of-range inputs give a clear message, and an unknown version (for example `v9999`) stops the start with a message naming the versions available. Evidence is in `reports/app_check.txt`.

## Tests

`python -m pytest` runs the checks in `tests/` (precedence of settings, invalid and misspelled settings, split sizes and overlap, identical metrics for the same configuration, baseline comparison, run log, versions that never overwrite, damaged model file refused, model card headings, app inputs). They take a few seconds.

## Limitations

The data is invented, so the scores describe the method, not real stations. At the 50% threshold the model misses about half of the stations that run empty; no other threshold was tuned or tested, and calibration was not checked. It has not seen capacities other than 15, 19, 23, 27 and 35, hours outside 5 to 22, seasons, or live data. Docker was not tried. See the model card for details.
