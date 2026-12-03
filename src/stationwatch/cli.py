"""Command line: python -m stationwatch.cli sweep | register | app-check."""

import argparse
import contextlib
import io
import json
import sys
from dataclasses import fields
from pathlib import Path

from stationwatch import serve
from stationwatch.config import Config, ConfigError, load_config, load_sweep
from stationwatch.registry import (
    RegistryError,
    library_versions,
    list_versions,
    save_version,
)
from stationwatch.train import metadata_from_final, refit_from_final, run_experiment


def _add_setting_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="configs/base.yaml", help="YAML file")
    for field in fields(Config):
        parser.add_argument(
            "--" + field.name.replace("_", "-"), dest=field.name, default=None
        )


def _overrides(args: argparse.Namespace) -> dict:
    return {f.name: getattr(args, f.name) for f in fields(Config)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stationwatch")
    commands = parser.add_subparsers(dest="command", required=True)
    sweep = commands.add_parser("sweep", help="baseline, sweep, choice, final scores")
    sweep.add_argument("--sweep-file", default="configs/sweep.yaml")
    register = commands.add_parser("register", help="save a model as a new version")
    register.add_argument("--role", choices=["chosen", "alternative"], required=True)
    commands.add_parser("app-check", help="write reports/app_check.txt")
    for sub in commands.choices.values():
        _add_setting_options(sub)
    return parser


def cmd_sweep(cfg: Config, args: argparse.Namespace) -> int:
    final = run_experiment(cfg, load_sweep(args.sweep_file))
    sel = final["selection"]
    print(f"Chosen: {sel['chosen']} (tied: {', '.join(sel['tied'])})")
    print(f"Wrote {cfg.reports_dir}/results.csv and {cfg.reports_dir}/final.json")
    return 0


def cmd_register(cfg: Config, args: argparse.Namespace) -> int:
    final = json.loads((Path(cfg.reports_dir) / "final.json").read_text())
    model, _, _ = refit_from_final(final, args.role)
    metadata = metadata_from_final(final, args.role)
    folder = save_version(cfg.registry_dir, model, metadata)
    print(f"Saved {args.role} model as {folder}")
    return 0


def _example_text(inputs: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in inputs.items())


def cmd_app_check(cfg: Config, args: argparse.Namespace) -> int:
    root = cfg.registry_dir
    versions = list_versions(root)
    if not versions:
        print(f"No versions in {root}; run 'register' first.", file=sys.stderr)
        return 1
    version = versions[-1]
    env = {"MODEL_ROOT": root, "MODEL_VERSION": version}
    service = serve.StationWatchService.from_env(env)
    inputs = serve.EXAMPLE
    bad = {**inputs, "hour": 30}
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        code = serve.main({"MODEL_ROOT": root, "MODEL_VERSION": "v9999"})
    try:
        import gradio

        built = f"gradio {gradio.__version__}: interface built for {version}"
        serve.build_app(service)
    except ImportError:
        built = "gradio not installed in this environment (interface not built)"
    text = [
        "StationWatch app check",
        f"Libraries: {json.dumps(library_versions())}",
        f"Interface: {built}",
        "",
        f"Command: MODEL_ROOT={root} MODEL_VERSION={version} "
        "python -m stationwatch.serve",
        "",
        "1. Line printed when the app starts:",
        f"   {serve.start_message(service, root)}",
        "",
        "2. One prediction (station chosen: 23 docks, 3 bikes, Tuesday 08:00):",
        f"   inputs: {_example_text(inputs)}",
        f"   output: {service.predict(*inputs.values())}",
        "",
        "3. Out-of-range input (hour=30):",
        f"   inputs: {_example_text(bad)}",
        f"   output: {service.predict(*bad.values())}",
        "",
        f"4. Start with MODEL_VERSION=v9999 (exit code {code}):",
        f"   output: {stderr.getvalue().strip()}",
        "",
    ]
    out = Path(cfg.reports_dir) / "app_check.txt"
    out.write_text("\n".join(text), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=_overrides(args))
    except ConfigError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2
    try:
        handler = {
            "sweep": cmd_sweep,
            "register": cmd_register,
            "app-check": cmd_app_check,
        }[args.command]
        return handler(cfg, args)
    except (ConfigError, RegistryError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
