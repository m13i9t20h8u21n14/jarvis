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


def test_damaged_nav_log_is_moved_aside_not_crashing(tmp_path):
    from turn_by_turn_core import NavLogger
    log = tmp_path / "nav_log.csv"
    log.write_bytes(b"timestamp,lat\n2026-12-21,13.3\n\x00\x00\x00\x00garbage\x00\n")
    NavLogger(log_path=str(log))                      # must not raise
    assert log.read_text(encoding="utf-8").startswith("timestamp")
    assert b"\x00" not in log.read_bytes()
    assert len(list(tmp_path.glob("nav_log_*.csv"))) == 1   # damaged copy kept aside
