import pytest

from bike_data import FEATURES
from stationwatch import serve
from stationwatch.registry import load_version

GOOD = dict(serve.EXAMPLE)


@pytest.fixture
def service(saved_registry):
    model, meta = load_version(saved_registry, "v0002")
    return serve.StationWatchService(model, meta)


def test_good_input_gives_a_probability(service):
    chance = serve.predict_probability(service.model, GOOD)
    assert 0.0 <= chance <= 1.0
    text = service.predict(*[GOOD[name] for name in FEATURES])
    assert "%" in text and "v0002" in text


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"hour": None}, "Missing input: hour"),
        ({"temp_c": ""}, "Missing input: temp_c"),
        ({"hour": 30}, "hour must be between 5 and 22"),
        ({"weekday": -1}, "weekday must be between"),
        ({"hour": 8.5}, "whole number"),
        ({"rain_mm": "wet"}, "must be a number"),
        ({"bikes_now": 40, "capacity": 15}, "cannot be more than capacity"),
    ],
)
def test_bad_input_gives_a_clear_message_not_a_traceback(service, change, expected):
    values = {**GOOD, **change}
    with pytest.raises(serve.InputError, match=expected):
        serve.validate_inputs(values)
    text = service.predict(*[values[name] for name in FEATURES])
    assert text.startswith("Cannot predict.")
    assert expected in text


def test_app_start_reads_environment_and_reports_missing_version(
    saved_registry, capsys
):
    env = {"MODEL_ROOT": str(saved_registry), "MODEL_VERSION": "v9999"}
    assert serve.main(env) == 2
    err = capsys.readouterr().err
    assert "v9999" in err and "v0001" in err and "v0002" in err
    assert "Traceback" not in err
    ok = serve.StationWatchService.from_env(
        {"MODEL_ROOT": str(saved_registry), "MODEL_VERSION": "v0001"}
    )
    assert ok.version == "v0001"
