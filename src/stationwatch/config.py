"""One frozen, validated Config object.

Order of precedence, weakest first: defaults in this file, a YAML file,
STATIONWATCH_* environment variables, then values passed on the command line.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "STATIONWATCH_"
MODEL_TYPES = ("logreg", "forest")
METRICS = ("average_precision", "f1", "roc_auc")


class ConfigError(ValueError):
    """A setting is misspelled or has an invalid value."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _require(ok: bool, name: str, message: str) -> None:
    if not ok:
        raise ConfigError(f"Invalid setting '{name}': {message}")


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logreg"
    logreg_c: float = 1.0
    forest_trees: int = 100
    forest_max_depth: int | None = 8
    threshold: float = 0.5
    selection_metric: str = "average_precision"
    runs_dir: str = "runs"
    registry_dir: str = "registry"
    reports_dir: str = "reports"

    def __post_init__(self) -> None:
        _require(_is_int(self.seed) and self.seed >= 0, "seed", "whole number >= 0")
        _require(
            self.model_type in MODEL_TYPES,
            "model_type",
            f"must be one of {', '.join(MODEL_TYPES)} (got {self.model_type!r})",
        )
        _require(
            _is_number(self.logreg_c) and self.logreg_c > 0,
            "logreg_c",
            "number greater than 0",
        )
        _require(
            _is_int(self.forest_trees) and self.forest_trees >= 1,
            "forest_trees",
            "whole number >= 1",
        )
        _require(
            self.forest_max_depth is None
            or (_is_int(self.forest_max_depth) and self.forest_max_depth >= 1),
            "forest_max_depth",
            "whole number >= 1, or null for no limit",
        )
        _require(
            _is_number(self.threshold) and 0 < self.threshold < 1,
            "threshold",
            f"number between 0 and 1, not including them (got {self.threshold!r})",
        )
        _require(
            self.selection_metric in METRICS,
            "selection_metric",
            f"must be one of {', '.join(METRICS)} (got {self.selection_metric!r})",
        )
        for name in ("runs_dir", "registry_dir", "reports_dir"):
            value = getattr(self, name)
            _require(isinstance(value, str) and value != "", name, "non-empty text")


FIELD_NAMES = tuple(f.name for f in fields(Config))
_INT_FIELDS = ("seed", "forest_trees")
_FLOAT_FIELDS = ("logreg_c", "threshold")


def _coerce(name: str, value: Any) -> Any:
    """Turn text from the environment or command line into the right type."""
    try:
        if name in _INT_FIELDS and isinstance(value, str):
            return int(value)
        if name in _FLOAT_FIELDS and isinstance(value, str):
            return float(value)
        if name == "forest_max_depth":
            if value is None or str(value).strip().lower() in ("none", "null", ""):
                return None
            return int(value) if isinstance(value, str) else value
    except ValueError:
        raise ConfigError(
            f"Invalid setting '{name}': cannot read {value!r} as a number"
        ) from None
    return value


def _check_names(values: Mapping[str, Any], source: str) -> None:
    for name in values:
        if name not in FIELD_NAMES:
            raise ConfigError(
                f"Unknown setting '{name}' in {source}. "
                f"Valid settings: {', '.join(FIELD_NAMES)}"
            )


def _read_yaml(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must contain 'name: value' lines")
    _check_names(data, f"config file {path}")
    return data


def _read_env(env: Mapping[str, str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for key, value in env.items():
        if key.startswith(ENV_PREFIX):
            name = key[len(ENV_PREFIX) :].lower()
            _check_names({name: value}, f"environment variable {key}")
            values[name] = value
    return values


def with_settings(cfg: Config, settings: Mapping[str, Any]) -> Config:
    """Return a new checked Config with some settings replaced (None is kept)."""
    _check_names(settings, "settings")
    return replace(cfg, **{k: _coerce(k, v) for k, v in settings.items()})


def load_config(
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Build a Config: defaults < YAML file < environment < overrides."""
    env = os.environ if env is None else env
    overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
    _check_names(overrides, "command-line options")
    values: dict[str, Any] = {}
    values.update(_read_yaml(path))
    values.update(_read_env(env))
    values.update(overrides)
    return Config(**{k: _coerce(k, v) for k, v in values.items()})


@dataclass(frozen=True)
class Sweep:
    runs: tuple[Mapping[str, Any], ...]
    repeat_seeds: tuple[int, ...]


def load_sweep(path: str | Path) -> Sweep:
    """Read the experiment definition (the list of runs and the repeat seeds)."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Sweep file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    extra = set(data) - {"runs", "repeat_seeds"}
    if extra or not data.get("runs") or not data.get("repeat_seeds"):
        raise ConfigError(
            f"Sweep file {path} needs 'runs' and 'repeat_seeds' (and nothing else)"
        )
    for run in data["runs"]:
        _check_names(run, f"sweep file {path}")
    return Sweep(tuple(data["runs"]), tuple(int(s) for s in data["repeat_seeds"]))
