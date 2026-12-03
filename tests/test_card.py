import json

from stationwatch.card import render_card

HEADINGS = ["## Intended use", "## Model", "## Data", "## Results", "## Limits"]


def test_card_has_required_headings_and_shows_baseline(saved_registry):
    card = (saved_registry / "v0002" / "MODEL_CARD.md").read_text(encoding="utf-8")
    positions = [card.index(h) for h in HEADINGS]
    assert positions == sorted(positions)
    assert "Baseline" in card
    assert "scored once" in card
    assert "misses" in card and "false alarms" in card
    assert "has not seen" in card


def test_card_is_made_from_saved_metadata(saved_registry):
    meta = json.loads((saved_registry / "v0002" / "metadata.json").read_text())
    assert render_card(meta) == (saved_registry / "v0002" / "MODEL_CARD.md").read_text(
        encoding="utf-8"
    )
    first = json.loads((saved_registry / "v0001" / "metadata.json").read_text())
    assert "not scored" in render_card(first)
