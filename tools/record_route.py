"""
Record a route once with a sighted helper ("teach and repeat").

The helper walks from one place to another while this tool records the live GPS track.
Typing a landmark name + ENTER marks it at the current spot (e.g. "notice board",
"big tree", "steps down"). Afterwards "Jarvis, take me to <place>" follows this exact
walked path whenever the user starts near it, and the same route also works in reverse.

Usage (Traccar must be sending, same as for navigation):
  python tools/record_route.py --to "rice mill" --from "main gate"
  python tools/record_route.py --to "kalyani"                  # start place auto-detected
  python tools/record_route.py --campus college --to "library"
  python tools/record_route.py --list                          # show recorded routes

While recording, type and press ENTER:
  <any name>   mark a landmark here        undo    remove the last landmark
  (empty)      show status                 done    stop and save
  cancel       quit without saving         Ctrl+C  also stops and saves
"""

import argparse
import os
from pathlib import Path
import queue
import sys
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config_manager import get_campus_files
from gps_receiver import GPS_FILENAME, get_current_location
from recorded_routes import (
    DEFAULT_MAX_ACCURACY_M,
    MIN_ROUTE_LENGTH_M,
    RecordedRoute,
    RecordedRouteStore,
    build_route_details,
    clean_track,
    haversine_m,
    save_recorded_route,
)
from turn_by_turn_core import (
    DEFAULT_STEP_LENGTH_M,
    build_turn_events_from_segments,
    load_destinations,
    match_destination_detailed,
)

MAX_FIX_AGE_SEC = 5.0
START_DETECT_RADIUS_M = 30.0
END_WARN_RADIUS_M = 30.0
STATUS_INTERVAL_SEC = 10.0
NO_FIX_WARN_SEC = 6.0


def resolve_place(name, destinations):
    """Return the destination dict matching name, or None."""
    status, match, _meta = match_destination_detailed(name, destinations)
    if status == "match":
        return match
    return None


def nearest_place(lat, lon, destinations, max_m=START_DETECT_RADIUS_M):
    best, best_d = None, float("inf")
    for d in destinations:
        if d.get("lat") is None or d.get("lon") is None:
            continue
        dist = haversine_m(lat, lon, float(d["lat"]), float(d["lon"]))
        if dist < best_d:
            best, best_d = d, dist
    return (best, best_d) if best is not None and best_d <= max_m else (None, best_d)


def load_campus_places(files):
    """Campus destinations with coordinates (coordinates come from the OSM map)."""
    ro = None
    try:
        from route_optimizer import RouteOptimizer

        ro = RouteOptimizer(
            osm_file=files["osm_file"], graph_json_file=files["graph_file"], campus_name=files["display_name"]
        )
    except Exception as exc:
        print(f"[Record] Map not loaded ({exc}) - start/end distance checks are skipped.")
    return load_destinations(files["destinations_file"], route_optimizer=ro)


class RouteRecorder:
    """Collects fixes and landmarks; independent of the keyboard/GPS loop so it can be tested."""

    def __init__(self, max_accuracy_m=DEFAULT_MAX_ACCURACY_M):
        self.max_accuracy_m = float(max_accuracy_m)
        self.points = []
        self.landmarks = []
        self.t0 = None
        self.last_good = None
        self.last_fix_time = None
        self._seen = set()

    def add_fix(self, fix, age, now):
        """Record a new fix dict (lat/lon/accuracy). Returns 'good', 'weak', 'old' or 'dup'."""
        key = (fix.get("received_at"), fix.get("phone_time"), fix.get("lat"), fix.get("lon"))
        if key in self._seen:
            return "dup"
        self._seen.add(key)
        if age is None or float(age) > MAX_FIX_AGE_SEC:
            return "old"
        acc = fix.get("accuracy")
        acc = None if acc is None else float(acc)
        if self.t0 is None:
            if acc is None or acc > self.max_accuracy_m:
                return "weak"  # wait for a good first fix before starting
            self.t0 = float(now)
        self.last_fix_time = float(now)
        self.points.append({"lat": float(fix["lat"]), "lon": float(fix["lon"]), "acc": acc, "t": float(now) - self.t0})
        if acc is not None and acc <= self.max_accuracy_m:
            self.last_good = (float(fix["lat"]), float(fix["lon"]), acc)
            return "good"
        return "weak"

    @property
    def started(self):
        return self.t0 is not None

    def walked_m(self):
        coords = clean_track(self.points, max_accuracy_m=self.max_accuracy_m)
        return sum(haversine_m(a[0], a[1], b[0], b[1]) for a, b in zip(coords[:-1], coords[1:]))

    def add_landmark(self, name):
        name = " ".join(str(name or "").split())
        if not name or self.last_good is None:
            return None
        lm = {"name": name, "lat": self.last_good[0], "lon": self.last_good[1]}
        self.landmarks.append(lm)
        return lm

    def undo_landmark(self):
        return self.landmarks.pop() if self.landmarks else None


def describe_route(route, dest, step_length=DEFAULT_STEP_LENGTH_M):
    """Human-readable summary lines for a cleaned recorded route."""
    lines = []
    steps = int(round(route.length_m / step_length))
    lines.append(f"  Length: {route.length_m:.0f} m (about {steps} steps), {len(route.coords)} points after cleaning")
    start = route.coords[0]
    details = build_route_details(route, start[0], start[1], dest or {"spoken_name": route.to_name}, step_length)
    turns = build_turn_events_from_segments(details["segments"]) if details else []
    if turns:
        for ev in turns:
            lines.append(f"  After {int(round(ev['dist_m'] / step_length))} steps: {ev['action']}")
    else:
        lines.append("  No turns (straight walk)")
    for lm in route.landmarks:
        lines.append(f"  Landmark: {lm['name']}")
    return lines


def list_routes(routes_dir):
    store = RecordedRouteStore(routes_dir, verbose=False)
    if not store.routes and not store.errors:
        print(f"No recorded routes yet in {routes_dir}")
        return 0
    for r in store.routes:
        print(f"{r.from_name} -> {r.to_name}: {r.length_m:.0f} m, {len(r.landmarks)} landmark(s)  [{os.path.basename(r.path)}]")
    for err in store.errors:
        print(f"Skipped {err}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Record a walked route for Jarvis teach-and-repeat navigation.")
    parser.add_argument("--to", type=str, help="Destination place name (must be a known place)")
    parser.add_argument("--from", dest="from_name", type=str, default=None, help="Start place (auto-detected if omitted)")
    parser.add_argument("--campus", type=str, default=None, help="Campus key ('siddaganga_mutt' or 'college')")
    parser.add_argument("--max-accuracy", type=float, default=DEFAULT_MAX_ACCURACY_M, help="Ignore fixes worse than this (m)")
    parser.add_argument("--gps-file", type=str, default=GPS_FILENAME)
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--no-receiver", action="store_true", help="Do not start a GPS receiver / USB tunnel here")
    parser.add_argument("--gps-port", type=str, default="auto", help="USB GPS port ('auto' searches, 'off' = phone GPS only)")
    parser.add_argument("--list", action="store_true", help="List recorded routes and exit")
    args = parser.parse_args(argv)

    files = get_campus_files(campus=args.campus)
    routes_dir = files["routes_dir"]
    if args.list:
        return list_routes(routes_dir)
    if not args.to:
        parser.error("--to is required (e.g. --to \"rice mill\")")

    destinations = load_campus_places(files)
    dest = resolve_place(args.to, destinations)
    if dest is None:
        print(f"[Record] Unknown place '{args.to}'. Use a name from {os.path.basename(files['destinations_file'])},")
        print("         or add the place first with: python tools/mark_place.py")
        return 2
    from_dest = resolve_place(args.from_name, destinations) if args.from_name else None
    if args.from_name and from_dest is None:
        print(f"[Record] '{args.from_name}' is not a known place - the route will work one way only.")

    if not args.no_receiver:
        from gps_receiver import ensure_gps_receiver

        _srv, started = ensure_gps_receiver(port=args.port, filename=args.gps_file, print_urls=False)
        if started:
            print(f"[Record] GPS receiver started on port {args.port}")
            try:
                from tools.adb_gps_bridge import start_adb_reverse_keeper_thread

                start_adb_reverse_keeper_thread(port=args.port)
            except Exception as exc:
                print(f"[Record] USB tunnel not started ({exc}) - run tools/adb_gps_bridge.py if GPS does not arrive.")
        else:
            print(f"[Record] Using the GPS receiver already running on port {args.port}")
        try:
            from gps_serial import start_usb_gps

            start_usb_gps(gps_filename=args.gps_file, port=args.gps_port)
        except Exception as exc:
            print(f"[Record] USB GPS not started ({exc}) - using the phone GPS.")

    print(f"[Record] Campus: {files['display_name']}   Destination: {dest['spoken_name']}")
    print(f"[Record] Waiting for a good GPS fix (accuracy under {args.max_accuracy:.0f} m). Stand at the start, under open sky.")

    lines = queue.Queue()

    def _reader():
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if line == "":
                lines.put("done")
                return
            lines.put(line.rstrip("\n"))

    threading.Thread(target=_reader, daemon=True).start()

    rec = RouteRecorder(max_accuracy_m=args.max_accuracy)
    last_status = time.time()
    last_wait_msg = 0.0
    cancelled = False
    try:
        while True:
            now = time.time()
            loc = get_current_location(filename=args.gps_file)
            if loc is not None and loc.fix and loc.fix.get("lat") is not None:
                was_started = rec.started
                result = rec.add_fix(loc.fix, loc.age, now)
                if not was_started and rec.started:
                    lat, lon, acc = rec.last_good
                    if from_dest is None and not args.from_name:
                        from_dest, d_m = nearest_place(lat, lon, destinations)
                        if from_dest is not None:
                            print(f"[Record] Start detected: {from_dest['spoken_name']} ({d_m:.0f} m away)")
                        else:
                            print("[Record] No known place within 30 m - the route will work one way only.")
                    print(f"[Record] RECORDING (acc {acc:.1f} m). Walk to {dest['spoken_name']} at normal pace.")
                    print("[Record] Type a landmark name + ENTER to mark it. Type 'done' + ENTER at the destination.")
                elif not rec.started and result in ("weak", "old") and now - last_wait_msg >= 5.0:
                    acc = loc.fix.get("accuracy")
                    print(f"[Record] Waiting... latest fix acc={acc} m, age={loc.age:.0f}s")
                    last_wait_msg = now

            if rec.started and rec.last_fix_time is not None and now - rec.last_fix_time > NO_FIX_WARN_SEC:
                if now - last_status >= 5.0:
                    print(f"[Record] No GPS for {now - rec.last_fix_time:.0f}s - slow down until it comes back.")
                    last_status = now
            elif rec.started and now - last_status >= STATUS_INTERVAL_SEC:
                acc = rec.last_good[2] if rec.last_good else None
                print(f"[Record] {len(rec.points)} fixes, ~{rec.walked_m():.0f} m walked, acc {acc} m, {len(rec.landmarks)} landmark(s)")
                last_status = now

            try:
                cmd = lines.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd is not None:
                low = cmd.strip().lower()
                if low in ("done", "d", "save", "stop"):
                    break
                if low in ("cancel", "quit", "q"):
                    cancelled = True
                    break
                if low in ("undo", "u"):
                    lm = rec.undo_landmark()
                    print(f"[Record] Removed landmark '{lm['name']}'" if lm else "[Record] No landmark to remove")
                elif low == "":
                    print(f"[Record] {'Recording' if rec.started else 'Waiting for GPS'}: {len(rec.points)} fixes, {len(rec.landmarks)} landmark(s)")
                else:
                    lm = rec.add_landmark(cmd)
                    if lm:
                        print(f"[Record] Landmark '{lm['name']}' marked here")
                    else:
                        print("[Record] No good GPS position yet - try again in a moment")
            time.sleep(0.3)
    except KeyboardInterrupt:
        print("\n[Record] Stopping...")

    if cancelled:
        print("[Record] Cancelled - nothing saved.")
        return 1
    if not rec.started:
        print("[Record] No good GPS fix was received - nothing saved.")
        return 1

    from_name = from_dest["spoken_name"] if from_dest else (args.from_name or "start")
    route = RecordedRoute(from_name, dest["spoken_name"], clean_track(rec.points, rec.max_accuracy_m), rec.landmarks)
    if route.length_m < MIN_ROUTE_LENGTH_M:
        print(f"[Record] Only {route.length_m:.0f} m of usable track - too short, nothing saved.")
        return 1

    path = save_recorded_route(
        routes_dir, from_name, dest["spoken_name"], rec.points, rec.landmarks,
        meta={"max_accuracy_m": rec.max_accuracy_m, "campus": files["key"]},
    )
    route.path = path
    print(f"[Record] Saved {from_name} -> {dest['spoken_name']} to {path}")
    for line in describe_route(route, dest):
        print(line)

    end = route.coords[-1]
    end_gap = (
        haversine_m(end[0], end[1], float(dest["lat"]), float(dest["lon"]))
        if dest.get("lat") is not None and dest.get("lon") is not None
        else 0.0
    )
    if end_gap > END_WARN_RADIUS_M:
        print(f"[Record] Note: you stopped {end_gap:.0f} m from where the map puts {dest['spoken_name']}.")
        print("         Jarvis will guide to where you stopped. Re-record if that was not the entrance.")
    if from_dest is not None and from_dest.get("lat") is not None:
        start = route.coords[0]
        start_gap = haversine_m(start[0], start[1], float(from_dest["lat"]), float(from_dest["lon"]))
        if start_gap > END_WARN_RADIUS_M:
            print(f"[Record] Note: recording started {start_gap:.0f} m from where the map puts {from_dest['spoken_name']}.")
    if from_dest is not None:
        print(f"[Record] Works both ways: 'take me to {dest['spoken_name']}' and 'take me to {from_dest['spoken_name']}'.")
    if rec.landmarks:
        print("[Record] Start Jarvis once with internet so the landmark names are cached in the normal voice.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
