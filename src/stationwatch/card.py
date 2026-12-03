"""Write the model card from the saved metadata, so the card cannot drift from it."""

METRIC_ROWS = (
    ("average_precision", "Average precision (the measure used to choose)"),
    ("recall", "Recall (empty stations caught)"),
    ("precision", "Precision (warnings that were right)"),
    ("f1", "F1"),
    ("accuracy", "Accuracy"),
)


def _table(title: str, model: dict, baseline: dict) -> list[str]:
    lines = [
        f"**{title}**",
        "",
        "| Measure | Baseline (always 'no') | This model |",
        "|---|---|---|",
    ]
    for key, label in METRIC_ROWS:
        lines.append(f"| {label} | {baseline[key]:.3f} | {model[key]:.3f} |")
    return [*lines, ""]


def _failures(name: str, m: dict) -> str:
    empty = m["tp"] + m["fn"]
    warned = m["tp"] + m["fp"]
    return (
        f"On the {name} rows it misses {m['fn']} of {empty} station-hours that ran "
        f"empty (recall {m['recall']:.1%}) and raises {m['fp']} false alarms out of "
        f"{warned} warnings (precision {m['precision']:.1%})."
    )


def render_card(metadata: dict) -> str:
    """Return the Markdown of MODEL_CARD.md for one saved version."""
    s, d, r = metadata["settings"], metadata["data"], metadata["metrics"]
    val, test, seeds = r["validation"], r["test"], r["validation_seeds"]
    out = [f"# Model card: StationWatch {metadata.get('version', '(unsaved)')}", ""]

    out += [
        "## Intended use",
        "",
        "Estimates the chance that a Lakeshore Bike Share station runs out of bikes "
        "in the next hour, so the operations lead can send a van early. A station "
        f"gets a warning when the chance is at least {s['threshold']:.0%}. "
        "It is a decision aid for one planning question. It is not a guarantee, "
        "and it must not be used for stations or conditions listed under Limits.",
        "",
    ]

    if s["model_type"] == "logreg":
        detail = f"logistic regression, C = {s['logreg_c']:g}, inputs standardised"
    else:
        detail = (
            f"random forest, {s['forest_trees']} trees, "
            f"maximum depth {s['forest_max_depth']}"
        )
    out += [
        "## Model",
        "",
        f"- Kind: {detail}",
        f"- Run name: {metadata['name']} (role: {metadata['role']})",
        f"- Seed: {s['seed']}; warning threshold: {s['threshold']}",
        f"- Code version: {metadata['code_version']}",
        f"- Model file: {metadata['model_file']} (SHA-256 {metadata['model_sha256']})",
        "- Trained on the training rows only; validation and test rows were not "
        "used to fit it.",
        "",
    ]

    out += [
        "## Data",
        "",
        f"- Invented station-hour records, split once and stratified: "
        f"{d['n_train']} training, {d['n_val']} validation, {d['n_test']} test rows.",
        f"- Share of training rows labelled 'runs empty': "
        f"{d['positive_rate_train']:.1%}.",
        f"- Training-rows fingerprint: {d['fingerprint']}.",
        f"- Inputs: {', '.join(d['features'])}.",
        "",
    ]

    out += ["## Results", ""]
    out += _table("Validation rows", val["model"], val["baseline"])
    if test is not None:
        out += _table("Test rows", test["model"], test["baseline"])
        out += [
            "The test rows were scored once, after the model was chosen on the "
            "validation rows. The baseline was scored on them in the same step.",
            "",
            _failures("test", test["model"]),
            "",
        ]
    else:
        out += [
            "The test rows were not scored for this version. Only the shipped "
            "version has test scores.",
            "",
            _failures("validation", val["model"]),
            "",
        ]
    if seeds is not None:
        mean, low, high = seeds["mean"], seeds["min"], seeds["max"]
        ap = "average_precision"
        out += [
            f"Over seeds {', '.join(str(x) for x in seeds['seeds'])} the validation "
            f"average precision had mean {mean[ap]:.3f} and range "
            f"{low[ap]:.3f} to {high[ap]:.3f}.",
            "",
        ]
        sel = metadata.get("selection")
        if sel:
            out += [
                f"Candidates within that seed range of the best "
                f"({sel['best_by_score']}) are treated as tied: "
                f"{', '.join(sel['tied'])}. Tie-break: {sel['tie_break']}.",
                "",
            ]

    ranges = d["ranges_train"]
    out += [
        "## Limits",
        "",
        "This model has not seen:",
        "",
        "- Real stations. Every row is invented, so the numbers say how the method "
        "works on this table, not how it will do in the city.",
        f"- Capacities other than {', '.join(str(c) for c in d['capacities_train'])} "
        "docks.",
        f"- Hours outside {ranges['hour'][0]:.0f} to {ranges['hour'][1]:.0f}, "
        f"temperatures outside {ranges['temp_c'][0]:.1f} to "
        f"{ranges['temp_c'][1]:.1f} °C, rain above {ranges['rain_mm'][1]:.1f} mm, "
        f"or more than {ranges['minutes_since_restock'][1]:.0f} minutes since a "
        "restock.",
        "- Changes over time (seasons, new stations, new habits) or any live data.",
        "",
        "Known weaknesses:",
        "",
        f"- At the threshold of {s['threshold']:.0%} it still misses some stations "
        "that run empty. Lowering the threshold catches more but raises more false "
        "alarms; that trade-off was not tuned or tested.",
        "- Probabilities were not checked for calibration.",
        "",
    ]
    return "\n".join(out)
