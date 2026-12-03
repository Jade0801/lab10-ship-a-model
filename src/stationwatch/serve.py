"""The Gradio app. Run from the repository root: python -m stationwatch.serve

Environment: MODEL_ROOT (default 'registry'), MODEL_VERSION (default 'latest').
"""

import math
import os
import sys
from collections.abc import Mapping

import pandas as pd

from bike_data import FEATURES
from stationwatch.registry import RegistryError, load_version

HOST = "127.0.0.1"
PORT = 7860

# name: (lowest, highest, whole number?)
INPUT_LIMITS = {
    "hour": (5, 22, True),
    "weekday": (0, 6, True),
    "temp_c": (-40.0, 50.0, False),
    "rain_mm": (0.0, 100.0, False),
    "capacity": (1, 60, True),
    "bikes_now": (0, 60, True),
    "event_nearby": (0, 1, True),
    "minutes_since_restock": (0, 1440, True),
}
HELP = {
    "hour": "Hour of the day (5 to 22)",
    "weekday": "Day of week (0 = Monday ... 6 = Sunday)",
    "temp_c": "Temperature, degrees C",
    "rain_mm": "Rain during the hour, mm",
    "capacity": "Docks at the station",
    "bikes_now": "Bikes present now",
    "event_nearby": "Event nearby (1 = yes, 0 = no)",
    "minutes_since_restock": "Minutes since a van last added bikes",
}
EXAMPLE = {
    "hour": 8,
    "weekday": 1,
    "temp_c": 12.0,
    "rain_mm": 0.0,
    "capacity": 23,
    "bikes_now": 3,
    "event_nearby": 0,
    "minutes_since_restock": 400,
}


class InputError(ValueError):
    """An input is missing or out of range. The message is for the person."""


def _missing(raw) -> bool:
    if raw is None:
        return True
    if isinstance(raw, str) and not raw.strip():
        return True
    return isinstance(raw, float) and math.isnan(raw)


def validate_inputs(values: Mapping) -> dict:
    """Check the eight inputs and return clean numbers, or raise InputError."""
    clean = {}
    for name in FEATURES:
        raw = values.get(name)
        if _missing(raw):
            raise InputError(
                f"Missing input: {name}. Please fill in all {len(FEATURES)} inputs."
            )
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise InputError(f"{name} must be a number (got {raw!r}).") from None
        low, high, whole = INPUT_LIMITS[name]
        if not math.isfinite(value) or not low <= value <= high:
            raise InputError(f"{name} must be between {low} and {high} (got {raw}).")
        if whole and value != int(value):
            raise InputError(f"{name} must be a whole number (got {raw}).")
        clean[name] = int(value) if whole else value
    if clean["bikes_now"] > clean["capacity"]:
        raise InputError(
            f"bikes_now ({clean['bikes_now']}) cannot be more than "
            f"capacity ({clean['capacity']})."
        )
    return clean


def predict_probability(model, values: Mapping) -> float:
    clean = validate_inputs(values)
    row = pd.DataFrame([clean], columns=list(FEATURES))
    return float(model.predict_proba(row)[0, 1])


class StationWatchService:
    def __init__(self, model, metadata: dict):
        self.model = model
        self.version = metadata["version"]
        self.threshold = metadata["settings"]["threshold"]

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None):
        env = os.environ if env is None else env
        root = env.get("MODEL_ROOT", "registry")
        version = env.get("MODEL_VERSION", "latest")
        model, metadata = load_version(root, version)
        return cls(model, metadata)

    def predict(self, *inputs) -> str:
        """Text for the app: the chance, or a clear message about the input."""
        try:
            chance = predict_probability(
                self.model, dict(zip(FEATURES, inputs, strict=False))
            )
        except InputError as error:
            return f"Cannot predict. {error}"
        if chance >= self.threshold:
            verdict = "WARNING: send a van early."
        else:
            verdict = "No warning."
        return (
            f"Chance of running empty in the next hour: {chance:.1%}. {verdict} "
            f"(warning threshold {self.threshold:.0%}, model {self.version})"
        )


def start_message(service: StationWatchService, root: str) -> str:
    return (
        f"StationWatch serving {service.version} from '{root}' at http://{HOST}:{PORT}"
    )


def build_app(service: StationWatchService):
    import gradio as gr

    inputs = [gr.Number(label=HELP[name], value=EXAMPLE[name]) for name in FEATURES]
    return gr.Interface(
        fn=service.predict,
        inputs=inputs,
        outputs=gr.Textbox(label="Will this station run out of bikes?"),
        title=f"StationWatch ({service.version})",
        description="Fill in all eight inputs. Returns the chance the station "
        "runs out of bikes in the next hour.",
        flagging_mode="never",
    )


def main(env: Mapping[str, str] | None = None) -> int:
    env = os.environ if env is None else env
    try:
        service = StationWatchService.from_env(env)
    except RegistryError as error:
        print(f"StationWatch cannot start: {error}", file=sys.stderr)
        return 2
    app = build_app(service)
    print(start_message(service, env.get("MODEL_ROOT", "registry")), flush=True)
    app.launch(server_name=HOST, server_port=PORT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
