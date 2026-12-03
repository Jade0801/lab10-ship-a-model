from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from stationwatch.config import Config, ConfigError, load_config, load_sweep

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("file_seed", "env_seed", "override_seed", "expected"),
    [
        (None, None, None, 42),  # defaults in the code
        (7, None, None, 7),  # file beats default
        (None, "8", None, 8),  # environment beats default
        (7, "8", None, 8),  # environment beats file
        (7, "8", 9, 9),  # override beats environment
        (None, None, 9, 9),
    ],
)
def test_precedence_file_then_environment_then_override(
    tmp_path, file_seed, env_seed, override_seed, expected
):
    path = None
    if file_seed is not None:
        path = tmp_path / "config.yaml"
        path.write_text(f"seed: {file_seed}\n")
    env = {} if env_seed is None else {"STATIONWATCH_SEED": env_seed}
    overrides = {} if override_seed is None else {"seed": override_seed}
    cfg = load_config(path, env=env, overrides=overrides)
    assert cfg.seed == expected


def test_environment_is_read_when_not_given(monkeypatch):
    monkeypatch.setenv("STATIONWATCH_THRESHOLD", "0.3")
    assert load_config().threshold == 0.3


@pytest.mark.parametrize(
    ("bad", "name"),
    [
        ({"threshold": 1.5}, "threshold"),
        ({"model_type": "svm"}, "model_type"),
        ({"seed": -1}, "seed"),
        ({"seed": "abc"}, "seed"),
        ({"forest_trees": 0}, "forest_trees"),
        ({"logreg_c": 0}, "logreg_c"),
    ],
)
def test_invalid_setting_stops_with_clear_message(bad, name):
    with pytest.raises(ConfigError, match=name):
        load_config(None, env={}, overrides=bad)


def test_misspelled_settings_stop_with_clear_message(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text("treshold: 0.4\n")
    with pytest.raises(ConfigError, match="treshold"):
        load_config(path, env={})
    with pytest.raises(ConfigError, match="STATIONWATCH_THRESHOLDD"):
        load_config(None, env={"STATIONWATCH_THRESHOLDD": "0.3"})


def test_config_is_frozen_and_checked_when_built():
    cfg = Config()
    with pytest.raises(FrozenInstanceError):
        cfg.seed = 1
    with pytest.raises(ConfigError):
        Config(threshold=2)


def test_shipped_config_files_load():
    base = load_config(ROOT / "configs" / "base.yaml", env={})
    forest = load_config(ROOT / "configs" / "forest.yaml", env={})
    sweep = load_sweep(ROOT / "configs" / "sweep.yaml")
    assert base.model_type == "logreg"
    assert forest.model_type == "forest"
    assert len(sweep.runs) >= 6
    assert len(sweep.repeat_seeds) >= 3
