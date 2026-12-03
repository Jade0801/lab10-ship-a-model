"""Versioned model storage: registry/v0001/, v0002/ ... never overwritten.

Warning: joblib files are pickles. Loading one can run code. Only load files that
this project saved itself; never load a model file that someone else sent you.
"""

import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import joblib

from stationwatch.card import render_card

VERSION_PATTERN = re.compile(r"^v(\d{4})$")
MODEL_FILE = "model.joblib"
LIBRARIES = ("numpy", "pandas", "scikit-learn", "joblib", "PyYAML", "gradio")


class RegistryError(Exception):
    """Base class for problems with saved versions."""


class VersionNotFoundError(RegistryError):
    """The requested version is not in the registry."""


class IntegrityError(RegistryError):
    """The model file does not match the hash saved with it."""


def list_versions(root: str | Path) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    names = [p.name for p in root.iterdir() if p.is_dir()]
    return sorted(n for n in names if VERSION_PATTERN.match(n))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def library_versions() -> dict[str, str]:
    found = {"python": sys.version.split()[0]}
    for name in LIBRARIES:
        try:
            found[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found


def resolve_version(root: str | Path, version: str = "latest") -> str:
    versions = list_versions(root)
    if version == "latest":
        if not versions:
            raise VersionNotFoundError(f"No versions found in '{root}'.")
        return versions[-1]
    if version not in versions:
        available = ", ".join(versions) if versions else "none"
        raise VersionNotFoundError(
            f"Version '{version}' not found in '{root}'. "
            f"Available versions: {available}."
        )
    return version


def save_version(root: str | Path, model, metadata: dict) -> Path:
    """Save the model as the next version. An existing version is never touched."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    while True:
        versions = list_versions(root)
        number = int(versions[-1][1:]) + 1 if versions else 1
        folder = root / f"v{number:04d}"
        try:
            folder.mkdir()  # fails if the folder exists: no overwriting
            break
        except FileExistsError:
            continue
    joblib.dump(model, folder / MODEL_FILE)
    full = {
        **metadata,
        "version": folder.name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_file": MODEL_FILE,
        "model_sha256": sha256_file(folder / MODEL_FILE),
        "library_versions": library_versions(),
    }
    (folder / "metadata.json").write_text(json.dumps(full, indent=2) + "\n")
    (folder / "MODEL_CARD.md").write_text(render_card(full), encoding="utf-8")
    return folder


def load_version(root: str | Path, version: str = "latest"):
    """Load (model, metadata) after checking the model file's hash.

    Only load files this project saved itself (see the warning at the top).
    """
    name = resolve_version(root, version)
    folder = Path(root) / name
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    model_path = folder / meta["model_file"]
    if not model_path.is_file():
        raise IntegrityError(f"Model file missing for version {name}.")
    if sha256_file(model_path) != meta["model_sha256"]:
        raise IntegrityError(
            f"Refusing to load {name}: the model file hash does not match "
            "the hash saved in metadata.json."
        )
    return joblib.load(model_path), meta
