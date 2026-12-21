"""--goto demo option: destination name matching."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import assistant  # noqa: E402


def test_goto_matches_spoken_names_and_aliases():
    dests = str(ROOT / "destinations.json")
    assert assistant.resolve_goto_destination("rice mill", dests) == "Rice Mill"
    assert assistant.resolve_goto_destination("  Library ", dests) == "City Central Library"
    assert assistant.resolve_goto_destination("front gate", dests) == "Main Gate"
    assert assistant.resolve_goto_destination("moon base", dests) is None
    assert assistant.resolve_goto_destination("", dests) is None
