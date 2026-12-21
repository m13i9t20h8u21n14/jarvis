"""
Field tool to mark GPS-averaged building entrances (and list/remove places)
in the active campus destinations JSON (e.g. college_destinations.json).

Usage:
  python tools/mark_place.py "Library" "kc library, central library" --campus college
  python tools/mark_place.py list --campus college
  python tools/mark_place.py remove "New Block" --campus college
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config_manager import get_campus_files
from gps_receiver import GPS_FILENAME, get_current_location
from turn_by_turn_core import normalize_spoken_name


DEFAULT_DURATION_SEC = 10.0
DEFAULT_MAX_ACCURACY_M = 15.0
DEFAULT_MAX_AGE_SEC = 10.0


def parse_aliases(raw_aliases):
    """Parse comma-separated aliases string or iterable into normalized unique lowercase strings."""
    if not raw_aliases:
        return []
    if isinstance(raw_aliases, (list, tuple, set)):
        items = raw_aliases
    else:
        items = str(raw_aliases).split(",")
    out = []
    seen = set()
    for item in items:
        s = " ".join(str(item).lower().strip().split())
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def collect_averaged_entrance(
    duration_s=DEFAULT_DURATION_SEC,
    max_accuracy_m=DEFAULT_MAX_ACCURACY_M,
    max_age_sec=DEFAULT_MAX_AGE_SEC,
    gps_file=GPS_FILENAME,
    poll_fn=None,
    monotonic_fn=time.monotonic,
    sleep_fn=time.sleep,
):
    """
    Poll GPS fixes for duration_s seconds, accepting only fresh fixes with accuracy < max_accuracy_m,
    and return averaged {'lat', 'lon', 'avg_accuracy_m', 'sample_count'}.
    """
    poll = poll_fn or (lambda: get_current_location(filename=gps_file))
    start = float(monotonic_fn())
    deadline = start + max(0.5, float(duration_s))

    samples = []
    seen_keys = set()
    last_rejected_reason = None

    while True:
        loc = poll()
        fix = None
        age = None
        if isinstance(loc, dict):
            fix = loc
            age = loc.get("age", 0.0)
        elif hasattr(loc, "fix") and hasattr(loc, "age"):
            fix = loc.fix
            age = loc.age
        elif isinstance(loc, (tuple, list)) and len(loc) == 2 and isinstance(loc[0], dict):
            fix, age = loc[0], loc[1]

        if fix is None or fix.get("lat") is None or fix.get("lon") is None:
            last_rejected_reason = "no GPS fix"
        else:
            acc = fix.get("accuracy")
            try:
                acc_f = float(acc) if acc is not None else None
            except (TypeError, ValueError):
                acc_f = None
            age_f = float(age) if age is not None else 0.0

            if age_f > float(max_age_sec):
                last_rejected_reason = f"stale fix (age={age_f:.1f}s)"
            elif acc_f is None or acc_f >= float(max_accuracy_m):
                last_rejected_reason = f"accuracy {acc_f}m >= {max_accuracy_m}m"
            else:
                key = (fix.get("phone_time"), fix.get("received_at"))
                if key == (None, None) or key not in seen_keys:
                    if key != (None, None):
                        seen_keys.add(key)
                    samples.append((float(fix["lat"]), float(fix["lon"]), acc_f))
                    print(
                        f"[MarkPlace] Sample #{len(samples)}: lat={float(fix['lat']):.7f}, "
                        f"lon={float(fix['lon']):.7f}, acc={acc_f:.1f}m"
                    )

        now = float(monotonic_fn())
        if now >= deadline:
            break
        sleep_fn(min(0.5, max(0.01, deadline - now)))

    if not samples:
        reason = f" ({last_rejected_reason})" if last_rejected_reason else ""
        raise RuntimeError(
            f"No valid GPS fixes with accuracy < {max_accuracy_m:.1f} m collected in {duration_s:.0f} s{reason}."
        )

    n = float(len(samples))
    return {
        "lat": round(sum(s[0] for s in samples) / n, 7),
        "lon": round(sum(s[1] for s in samples) / n, 7),
        "avg_accuracy_m": round(sum(s[2] for s in samples) / n, 2),
        "sample_count": len(samples),
    }


def _load_destinations_json(path):
    if not os.path.exists(path):
        return {"destinations": []}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return {"destinations": data}
    if not isinstance(data, dict):
        return {"destinations": []}
    data.setdefault("destinations", [])
    return data


def _write_json_atomic(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def save_marked_place(destinations_path, place_name, aliases, lat, lon):
    """Add or update a place entrance in destinations_path atomically. Returns (action, entry)."""
    data = _load_destinations_json(destinations_path)
    dests = data["destinations"]

    raw_name = " ".join(str(place_name or "").strip().split())
    if not raw_name:
        raise ValueError("Place name cannot be empty.")
    target_lower = raw_name.lower()
    new_aliases = parse_aliases(aliases)
    if target_lower not in new_aliases:
        new_aliases.insert(0, target_lower)

    matched = None
    for entry in dests:
        sp = str(entry.get("spoken_name") or "").strip().lower()
        om = str(entry.get("osm_name") or "").strip().lower()
        als = [str(a).strip().lower() for a in entry.get("aliases", [])]
        if target_lower in (sp, om) or target_lower in als:
            matched = entry
            break

    if matched is not None:
        matched["lat"] = round(float(lat), 7)
        matched["lon"] = round(float(lon), 7)
        matched["has_entrance"] = True
        matched["entrance_marked"] = True
        existing_als = list(matched.get("aliases") or [])
        existing_lower = {a.lower() for a in existing_als}
        for al in new_aliases:
            if al.lower() not in existing_lower:
                existing_als.append(al)
                existing_lower.add(al.lower())
        matched["aliases"] = existing_als
        action = "updated"
        saved_entry = matched
    else:
        spoken = normalize_spoken_name(raw_name)
        saved_entry = {
            "osm_name": raw_name,
            "spoken_name": spoken,
            "type": "building",
            "has_entrance": True,
            "entrance_marked": True,
            "lat": round(float(lat), 7),
            "lon": round(float(lon), 7),
            "aliases": new_aliases,
        }
        dests.append(saved_entry)
        action = "added"

    _write_json_atomic(destinations_path, data)
    return action, saved_entry


def list_places(destinations_path):
    """Return all destination entries from destinations_path."""
    return list(_load_destinations_json(destinations_path)["destinations"])


def remove_place(destinations_path, place_name):
    """Remove matching place entry by spoken_name or osm_name. Returns removed entry or None."""
    data = _load_destinations_json(destinations_path)
    dests = data["destinations"]
    target_lower = " ".join(str(place_name or "").strip().lower().split())
    for idx, entry in enumerate(dests):
        sp = str(entry.get("spoken_name") or "").strip().lower()
        om = str(entry.get("osm_name") or "").strip().lower()
        if target_lower in (sp, om):
            removed = dests.pop(idx)
            _write_json_atomic(destinations_path, data)
            return removed
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description="Mark GPS building entrance, list, or remove campus places.")
    parser.add_argument("args", nargs="+", help="'<name>' ['<alias1, alias2>'] | list | remove '<name>'")
    parser.add_argument("--campus", type=str, default=None, help="Campus key ('siddaganga_mutt' or 'college')")
    parser.add_argument("--duration", type=float, default=DEFAULT_DURATION_SEC, help="GPS averaging window in seconds (default: 10)")
    parser.add_argument("--max-accuracy", type=float, default=DEFAULT_MAX_ACCURACY_M, help="Required max GPS accuracy in meters (default: 15)")
    parser.add_argument("--gps-file", type=str, default=GPS_FILENAME, help="Path to latest_gps.json")
    parser.add_argument("--gps-port", type=str, default="auto", help="USB GPS port ('auto' searches, 'off' = phone GPS only)")
    parser.add_argument("--destinations-file", type=str, default=None, help="Explicit destinations JSON path override")
    ns = parser.parse_args(argv)

    files = get_campus_files(campus=ns.campus)
    dest_path = ns.destinations_file or files["destinations_file"]
    pos = ns.args
    cmd = pos[0].strip().lower()

    if cmd == "list":
        entries = list_places(dest_path)
        print(f"\n[{files['display_name']}] {len(entries)} places in {os.path.basename(dest_path)}:")
        for i, e in enumerate(entries, 1):
            coord = f"({e['lat']:.6f}, {e['lon']:.6f})" if e.get("lat") is not None else "(OSM lookup)"
            tag = "ENTRANCE" if e.get("has_entrance") or e.get("entrance_marked") else "centroid"
            print(f"  {i:2d}. {e.get('spoken_name') or e.get('osm_name'):30s} [{tag:8s}] {coord} aliases={e.get('aliases', [])}")
        return 0

    if cmd == "remove":
        if len(pos) < 2:
            parser.error("Usage: tools/mark_place.py remove \"<name>\" --campus <campus>")
        removed = remove_place(dest_path, pos[1])
        if removed is None:
            print(f"[MarkPlace] '{pos[1]}' was not found in {os.path.basename(dest_path)}.")
            return 1
        print(f"[MarkPlace] Removed '{removed.get('spoken_name') or removed.get('osm_name')}' from {os.path.basename(dest_path)}.")
        return 0

    place_name = pos[0]
    aliases_raw = pos[1] if len(pos) >= 2 else ""
    try:
        from gps_serial import start_usb_gps

        if start_usb_gps(gps_filename=ns.gps_file, port=ns.gps_port) is not None:
            time.sleep(3.0)  # let the first USB fixes arrive
    except Exception as exc:
        print(f"[MarkPlace] USB GPS not started ({exc}) - using the phone GPS.")
    print(f"[MarkPlace] Stand at the entrance of '{place_name}' ({files['display_name']}).")
    print(f"[MarkPlace] Averaging GPS for {ns.duration:.0f} s (requiring accuracy < {ns.max_accuracy:.0f} m)...")
    avg = collect_averaged_entrance(
        duration_s=ns.duration,
        max_accuracy_m=ns.max_accuracy,
        gps_file=ns.gps_file,
    )
    action, saved = save_marked_place(dest_path, place_name, aliases_raw, avg["lat"], avg["lon"])
    print(
        f"[MarkPlace] {action.upper()} '{saved['spoken_name']}' entrance at "
        f"({saved['lat']:.7f}, {saved['lon']:.7f}) from {avg['sample_count']} fixes "
        f"(avg acc {avg['avg_accuracy_m']:.1f} m) -> {dest_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
