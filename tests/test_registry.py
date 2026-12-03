import json

import pytest

from stationwatch.registry import (
    IntegrityError,
    VersionNotFoundError,
    list_versions,
    load_version,
    save_version,
    sha256_file,
)


def test_two_saves_make_two_versions_and_never_overwrite(saved_registry):
    assert list_versions(saved_registry) == ["v0001", "v0002"]
    first_file = saved_registry / "v0001" / "model.joblib"
    first_hash = sha256_file(first_file)
    model, meta = load_version(saved_registry, "v0002")
    third = save_version(saved_registry, model, meta)  # a third save, same content
    assert third.name == "v0003"
    assert list_versions(saved_registry) == ["v0001", "v0002", "v0003"]
    assert sha256_file(first_file) == first_hash
    assert (saved_registry / "v0001" / "MODEL_CARD.md").is_file()


def test_version_loads_by_name_and_as_latest(saved_registry):
    _, first = load_version(saved_registry, "v0001")
    _, latest = load_version(saved_registry, "latest")
    assert first["version"] == "v0001"
    assert latest["version"] == "v0002"
    assert latest["model_sha256"]
    assert "scikit-learn" in latest["library_versions"]


def test_damaged_model_file_is_refused(saved_registry):
    load_version(saved_registry, "v0002")  # an untouched file loads
    path = saved_registry / "v0002" / "model.joblib"
    path.write_bytes(path.read_bytes() + b"x")  # damage it
    with pytest.raises(IntegrityError, match="hash"):
        load_version(saved_registry, "v0002")


def test_wrong_hash_in_metadata_is_refused(saved_registry):
    path = saved_registry / "v0001" / "metadata.json"
    meta = json.loads(path.read_text())
    meta["model_sha256"] = "0" * 64
    path.write_text(json.dumps(meta))
    with pytest.raises(IntegrityError):
        load_version(saved_registry, "v0001")


def test_missing_version_names_it_and_the_available_ones(saved_registry):
    with pytest.raises(VersionNotFoundError) as error:
        load_version(saved_registry, "v9999")
    message = str(error.value)
    assert "v9999" in message
    assert "v0001" in message and "v0002" in message
