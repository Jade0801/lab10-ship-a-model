"""Fit models, run the sweep, choose on validation rows, score the test rows once."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.config import Config, Sweep, with_settings
from stationwatch.data import Splits, fingerprint, load_data, make_split, summarize, xy
from stationwatch.tracking import RunLog, git_commit, write_results_csv

# Simpler models win ties: they are easier to explain and cheaper to run.
COMPLEXITY = {"logreg": 0, "forest": 1}
SUMMARY_KEYS = ("average_precision", "roc_auc", "f1", "precision", "recall", "accuracy")


def build_model(cfg: Config):
    if cfg.model_type == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=cfg.logreg_c, max_iter=1000, random_state=cfg.seed),
        )
    return RandomForestClassifier(
        n_estimators=cfg.forest_trees,
        max_depth=cfg.forest_max_depth,
        random_state=cfg.seed,
        n_jobs=1,
    )


def fit_model(cfg: Config, train: pd.DataFrame):
    X, y = xy(train)
    return build_model(cfg).fit(X, y)


def fit_baseline(train: pd.DataFrame) -> DummyClassifier:
    """The most-common-label baseline: always answers 'will not run empty'."""
    X, y = xy(train)
    return DummyClassifier(strategy="most_frequent").fit(X, y)


def score(model, X, y, threshold: float) -> dict:
    """Metrics for one set of rows. Counts use the warning threshold."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    values = {
        "average_precision": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "accuracy": accuracy_score(y, pred),
    }
    out = {k: round(float(v), 6) for k, v in values.items()}
    out.update(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))
    return out


def relevant_settings(cfg: Config) -> dict:
    """Only the settings that matter for this kind of model."""
    out = {"model_type": cfg.model_type, "seed": cfg.seed, "threshold": cfg.threshold}
    if cfg.model_type == "logreg":
        out["logreg_c"] = cfg.logreg_c
    else:
        out["forest_trees"] = cfg.forest_trees
        out["forest_max_depth"] = cfg.forest_max_depth
    return out


def run_name(cfg: Config) -> str:
    if cfg.model_type == "logreg":
        return f"logreg_C{cfg.logreg_c:g}"
    return f"forest_t{cfg.forest_trees}_d{cfg.forest_max_depth}"


def _repeat_over_seeds(cfg: Config, seeds, df: pd.DataFrame, log: RunLog) -> list:
    """Run the same settings again on other seeds (new split, new model)."""
    rows = []
    for seed in seeds:
        run_cfg = replace(cfg, seed=seed)
        splits = make_split(df, seed)
        model = fit_model(run_cfg, splits.train)
        val = score(model, *xy(splits.val), run_cfg.threshold)
        fp = fingerprint(splits.train)
        log.log(
            name=f"{run_name(run_cfg)}_seed{seed}",
            kind="repeat",
            settings=relevant_settings(run_cfg),
            data_fingerprint=fp,
            metrics=val,
        )
        row = {"seed": seed, "data_fingerprint": fp}
        row.update({key: val[key] for key in SUMMARY_KEYS})
        rows.append(row)
    return rows


def _seed_summary(rows: list) -> dict:
    frame = pd.DataFrame(rows)[list(SUMMARY_KEYS)]
    return {
        "seeds": [r["seed"] for r in rows],
        "per_seed": rows,
        "mean": {k: round(float(v), 6) for k, v in frame.mean().items()},
        "min": {k: round(float(v), 6) for k, v in frame.min().items()},
        "max": {k: round(float(v), 6) for k, v in frame.max().items()},
    }


def run_experiment(cfg: Config, sweep: Sweep, df: pd.DataFrame | None = None) -> dict:
    """Baseline + sweep, choice on validation rows, three seeds, one test scoring."""
    df = load_data() if df is None else df
    splits = make_split(df, cfg.seed)
    fp = fingerprint(splits.train)
    X_val, y_val = xy(splits.val)
    metric = cfg.selection_metric

    log = RunLog(Path(cfg.runs_dir) / "runs.jsonl")
    log.reset()
    baseline = fit_baseline(splits.train)
    baseline_val = score(baseline, X_val, y_val, cfg.threshold)
    log.log(
        name="baseline_most_common",
        kind="baseline",
        settings={"model_type": "most_common_label", "seed": cfg.seed},
        data_fingerprint=fp,
        metrics=baseline_val,
    )

    candidates = []
    for entry in sweep.runs:
        run_cfg = with_settings(cfg, entry)
        model = fit_model(run_cfg, splits.train)
        val = score(model, X_val, y_val, run_cfg.threshold)
        record = log.log(
            name=run_name(run_cfg),
            kind="model",
            settings=relevant_settings(run_cfg),
            data_fingerprint=fp,
            metrics=val,
        )
        candidates.append({"cfg": run_cfg, "record": record})

    # Choose on the validation rows only.
    best = max(candidates, key=lambda c: c["record"]["metrics"][metric])
    best_rows = _repeat_over_seeds(best["cfg"], sweep.repeat_seeds, df, log)
    best_values = [r[metric] for r in best_rows]
    tolerance = round(max(best_values) - min(best_values), 6)
    best_score = best["record"]["metrics"][metric]
    floor = best_score - tolerance
    tied = [c for c in candidates if c["record"]["metrics"][metric] >= floor]
    chosen = min(
        tied,
        key=lambda c: (
            COMPLEXITY[c["cfg"].model_type],
            -c["record"]["metrics"][metric],
        ),
    )
    chosen_rows = (
        best_rows
        if chosen is best
        else _repeat_over_seeds(chosen["cfg"], sweep.repeat_seeds, df, log)
    )

    other = [c for c in candidates if c["cfg"].model_type != chosen["cfg"].model_type]
    alternative = max(other, key=lambda c: c["record"]["metrics"][metric], default=None)

    # The test rows are used here, once, after the choice is made.
    chosen_model = fit_model(chosen["cfg"], splits.train)
    X_test, y_test = xy(splits.test)
    test_model = score(chosen_model, X_test, y_test, cfg.threshold)
    test_baseline = score(baseline, X_test, y_test, cfg.threshold)

    alternative_entry = None
    if alternative is not None:
        alternative_entry = {
            "name": alternative["record"]["name"],
            "settings": asdict(alternative["cfg"]),
            "validation": alternative["record"]["metrics"],
        }
    final = {
        "selection": {
            "metric": metric,
            "best_by_score": best["record"]["name"],
            "best_score": best_score,
            "tolerance_seed_range": tolerance,
            "tied": [c["record"]["name"] for c in tied],
            "tie_break": "simplest model type first (logreg before forest), "
            "then highest validation score",
            "chosen": chosen["record"]["name"],
        },
        "chosen": {
            "name": chosen["record"]["name"],
            "settings": asdict(chosen["cfg"]),
        },
        "alternative": alternative_entry,
        "validation": {"model": chosen["record"]["metrics"], "baseline": baseline_val},
        "validation_seeds": _seed_summary(chosen_rows),
        "test": {"scored_once": True, "model": test_model, "baseline": test_baseline},
        "data": summarize(splits),
    }
    reports = Path(cfg.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    write_results_csv(log.read(), reports / "results.csv")
    (reports / "final.json").write_text(json.dumps(final, indent=2) + "\n")
    return final


def metadata_from_final(final: dict, role: str) -> dict:
    """What goes into metadata.json (and so into the card) for one version."""
    if role == "chosen":
        pick, val = final["chosen"], final["validation"]["model"]
        seeds, test, selection = (
            final["validation_seeds"],
            final["test"],
            final["selection"],
        )
    elif role == "alternative" and final["alternative"] is not None:
        pick, val = final["alternative"], final["alternative"]["validation"]
        seeds = test = selection = None
    else:
        raise ValueError(f"No '{role}' model in final.json")
    return {
        "role": role,
        "name": pick["name"],
        "settings": pick["settings"],
        "selection": selection,
        "data": final["data"],
        "metrics": {
            "validation": {"model": val, "baseline": final["validation"]["baseline"]},
            "validation_seeds": seeds,
            "test": test,
        },
        "code_version": git_commit(),
    }


def refit_from_final(final: dict, role: str, df: pd.DataFrame | None = None):
    """Refit a model listed in final.json and check it matches what was recorded."""
    df = load_data() if df is None else df
    pick = final["chosen"] if role == "chosen" else final["alternative"]
    cfg = Config(**pick["settings"])
    splits: Splits = make_split(df, cfg.seed)
    if fingerprint(splits.train) != final["data"]["fingerprint"]:
        raise RuntimeError("Training rows differ from the ones in final.json")
    model = fit_model(cfg, splits.train)
    recorded = final["validation"]["model"] if role == "chosen" else pick["validation"]
    now = score(model, *xy(splits.val), cfg.threshold)
    if now["average_precision"] != recorded["average_precision"]:
        raise RuntimeError("Refitted model does not reproduce the recorded score")
    return model, cfg, splits
