"""A run log: one JSON line per run, written as the run happens."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

RESULT_METRICS = (
    "average_precision",
    "roc_auc",
    "f1",
    "precision",
    "recall",
    "accuracy",
    "tp",
    "fp",
    "fn",
    "tn",
)
SETTING_COLUMNS = ("model_type", "seed", "logreg_c", "forest_trees", "forest_max_depth")


def git_commit() -> str:
    """The current Git commit, or 'unknown' when there is no repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class RunLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def reset(self) -> None:
        """Start a fresh log (the sweep rewrites the whole experiment)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")

    def read(self) -> list[dict]:
        if not self.path.is_file():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def log(self, **record) -> dict:
        """Append one run. Adds run_id, time and code version."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": len(self.read()) + 1,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "code_version": git_commit(),
            **record,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return record

    def best(self, metric: str, kind: str = "model") -> dict | None:
        """The run of this kind with the highest validation value of the metric."""
        runs = [r for r in self.read() if r.get("kind") == kind]
        return max(runs, key=lambda r: r["metrics"][metric], default=None)


def write_results_csv(records: list[dict], path: str | Path) -> None:
    """Save the run table (no times or commits, so a rerun gives the same file)."""
    rows = []
    for rec in records:
        row = {"run_id": rec["run_id"], "name": rec["name"], "kind": rec["kind"]}
        for key in SETTING_COLUMNS:
            row[key] = rec["settings"].get(key)
        row["data_fingerprint"] = rec["data_fingerprint"]
        for key in RESULT_METRICS:
            row[f"val_{key}"] = rec["metrics"][key]
        rows.append(row)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
