import pytest

from stationwatch.config import Config
from stationwatch.data import fingerprint, xy
from stationwatch.train import fit_baseline, fit_model, score


@pytest.mark.parametrize("model_type", ["logreg", "forest"])
def test_same_configuration_gives_identical_metrics(splits, model_type):
    cfg = Config(model_type=model_type, forest_trees=15, forest_max_depth=5)
    first = score(fit_model(cfg, splits.train), *xy(splits.val), cfg.threshold)
    second = score(fit_model(cfg, splits.train), *xy(splits.val), cfg.threshold)
    assert first == second  # identical, not just close


def test_chosen_kind_beats_most_common_baseline(splits):
    cfg = Config(model_type="logreg", logreg_c=1.0)
    model = score(fit_model(cfg, splits.train), *xy(splits.val), cfg.threshold)
    base = score(fit_baseline(splits.train), *xy(splits.val), cfg.threshold)
    assert model["average_precision"] > base["average_precision"] + 0.3
    assert base["recall"] == 0  # accuracy alone would hide this
    assert base["accuracy"] > 0.7
    assert model["recall"] > 0.3


def test_experiment_records_choice_and_scores_test_once(tiny_experiment, splits):
    _, final = tiny_experiment
    assert final["test"]["scored_once"] is True
    assert final["selection"]["chosen"] in final["selection"]["tied"]
    assert len(final["validation_seeds"]["seeds"]) == 3
    assert final["data"]["fingerprint"] == fingerprint(splits.train)
