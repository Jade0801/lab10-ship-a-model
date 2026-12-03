import pytest

from stationwatch.config import Config, Sweep
from stationwatch.data import load_data, make_split
from stationwatch.registry import save_version
from stationwatch.train import metadata_from_final, refit_from_final, run_experiment

TINY_SWEEP = Sweep(
    runs=(
        {"model_type": "logreg", "logreg_c": 0.1},
        {"model_type": "logreg", "logreg_c": 1.0},
        {"model_type": "forest", "forest_trees": 20, "forest_max_depth": 6},
    ),
    repeat_seeds=(42, 43, 44),
)


@pytest.fixture(scope="session")
def df():
    return load_data()


@pytest.fixture(scope="session")
def splits(df):
    return make_split(df, 42)


@pytest.fixture(scope="session")
def tiny_experiment(tmp_path_factory, df):
    """A small but complete experiment, in a temporary folder."""
    base = tmp_path_factory.mktemp("experiment")
    cfg = Config(
        runs_dir=str(base / "runs"),
        reports_dir=str(base / "reports"),
        registry_dir=str(base / "registry"),
    )
    final = run_experiment(cfg, TINY_SWEEP, df)
    return cfg, final


@pytest.fixture
def saved_registry(tmp_path, tiny_experiment, df):
    """A registry with two versions: the alternative, then the chosen model."""
    _, final = tiny_experiment
    root = tmp_path / "registry"
    for role in ("alternative", "chosen"):
        model, _, _ = refit_from_final(final, role, df)
        save_version(root, model, metadata_from_final(final, role))
    return root
