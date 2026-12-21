"""
GPS walk simulator sending nested Traccar Client v9+ JSON HTTP POST fixes
to http://localhost:8081 along campus routes built by RouteOptimizer + turn_by_turn_core.
"""

import argparse
import http.client
import json
import math
import os
import random
import socket
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from route_optimizer import RouteOptimizer
from turn_by_turn_core import (
    DEFAULT_STEP_LENGTH_M,
    bearing_deg,
    haversine_m,
    load_destinations,
    match_destination,
)


def offset_lat_lon(lat, lon, north_m=0.0, east_m=0.0):
    """Offset WGS84 coordinates by north_m and east_m meters."""
    d_lat = float(north_m) / 111320.0
    d_lon = float(east_m) / (111320.0 * math.cos(math.radians(float(lat))))
    return float(lat) + d_lat, float(lon) + d_lon


def _resolve_start(start_arg, campus_graph, destinations=None):
    raw = str(start_arg or "Main Gate").strip()
    if "," in raw:
        parts = [p.strip() for p in raw.split(",", 1)]
        return float(parts[0]), float(parts[1])
    mg = campus_graph.get("main_gate")
    if raw.lower() in ("main gate", "gate", "") and mg is not None:
        return float(mg["lat"]), float(mg["lon"])
    if destinations:
        status, place = match_destination(raw, destinations)
        if status == "ambiguous" and place:
            place = place[0]
        if status != "none" and place:
            return float(place["lat"]), float(place["lon"])
    raise ValueError(f"Unknown --start '{start_arg}'. Use 'Main Gate', a place name like 'rice mill', or 'lat,lon'.")


def _resample_polyline_1hz(polyline_coords, speed_mps=1.2, dest_lat=None, dest_lon=None, is_water=False):
    """
    Sample route polyline into 1-second points moving at speed_mps.
    For non-water buildings, includes the final entrance approach so the walk finishes <= 5 m from target.
    """
    pts = list(polyline_coords)
    if not is_water and dest_lat is not None and dest_lon is not None and pts:
        if haversine_m(pts[-1][0], pts[-1][1], dest_lat, dest_lon) > 1.0:
            pts.append((float(dest_lat), float(dest_lon)))

    if len(pts) < 2:
        return [(pts[0][0], pts[0][1], 0.0)] if pts else []

    samples = []
    t_sec = 0.0
    step_m = max(0.2, float(speed_mps))
    for (a_lat, a_lon), (b_lat, b_lon) in zip(pts[:-1], pts[1:]):
        seg_m = haversine_m(a_lat, a_lon, b_lat, b_lon)
        if seg_m < 0.05:
            continue
        brg = bearing_deg(a_lat, a_lon, b_lat, b_lon)
        n_steps = max(1, int(round(seg_m / step_m)))
        for s in range(n_steps):
            frac = s / float(n_steps)
            lat = a_lat + frac * (b_lat - a_lat)
            lon = a_lon + frac * (b_lon - a_lon)
            samples.append((lat, lon, brg))
            t_sec += 1.0
    last_lat, last_lon = pts[-1]
    last_brg = bearing_deg(pts[-2][0], pts[-2][1], last_lat, last_lon)
    samples.append((last_lat, last_lon, last_brg))
    return samples


def _find_outside_point(ro, lat, lon, min_dist_outside_stop_m=25.0):
    """Find a point safely outside stop_poly_proj (+15 m geofence) near (lat, lon)."""
    # Search cardinal/diagonal rays outward up to 350 m from (lat, lon)
    for dist_m in (40, 80, 120, 180, 250, 350):
        for brg in (270.0, 0.0, 180.0, 90.0, 315.0, 225.0):
            north_m = dist_m * math.cos(math.radians(brg))
            east_m = dist_m * math.sin(math.radians(brg))
            c_lat, c_lon = offset_lat_lon(lat, lon, north_m=north_m, east_m=east_m)
            if ro.is_outside_stop_geofence(c_lat, c_lon):
                # Step +20 m further along the same direction to clear > 15 m outside threshold solidly
                ex_n = (dist_m + min_dist_outside_stop_m) * math.cos(math.radians(brg))
                ex_e = (dist_m + min_dist_outside_stop_m) * math.sin(math.radians(brg))
                return offset_lat_lon(lat, lon, north_m=ex_n, east_m=ex_e)
    raise RuntimeError("Could not locate outside geofence point for scenario")


def build_scenario_fixes(
    ro,
    destinations,
    start_coords,
    dest_query,
    speed_mps=1.2,
    noise_m=3.0,
    accuracy_m=8.0,
    scenario="happy_path",
    seed=42,
):
    """
    Build sequence of fix events for a scenario.
    Each event is dict(lat, lon, accuracy, speed, bearing, sim_t, pause_s, true_lat, true_lon, phase).
    """
    rng = random.Random(seed)
    status, dest = match_destination(dest_query, destinations)
    if status == "none" or dest is None:
        raise ValueError(f"Unknown destination '{dest_query}'")
    if status == "ambiguous":
        dest = dest[0]

    details = ro.calculate_route_details(
        start_coords[0],
        start_coords[1],
        dest["osm_name"],
        step_length=DEFAULT_STEP_LENGTH_M,
        target_coords=(dest["lat"], dest["lon"]),
        spoken_name=dest["spoken_name"],
        is_water=dest.get("is_water", False),
    )
    if details is None:
        raise RuntimeError(f"Route calculation failed for '{dest_query}'")

    base_pts = _resample_polyline_1hz(
        details["polyline_coords"],
        speed_mps=speed_mps,
        dest_lat=details["target_lat"],
        dest_lon=details["target_lon"],
        is_water=details["is_water"],
    )

    events = []
    sim_t = 0.0

    def _add_point(t_lat, t_lon, brg, acc, spd=speed_mps, n_m=noise_m, pause_s=0.0, phase="walk", ts_offset_s=None, compass_heading=None):
        nonlocal sim_t
        if n_m > 0:
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rad = rng.uniform(0.0, float(n_m))
            lat_j, lon_j = offset_lat_lon(t_lat, t_lon, north_m=rad * math.cos(ang), east_m=rad * math.sin(ang))
        else:
            lat_j, lon_j = t_lat, t_lon
        events.append({
            "lat": lat_j,
            "lon": lon_j,
            "true_lat": t_lat,
            "true_lon": t_lon,
            "accuracy": float(acc),
            "speed": float(spd),
            "bearing": float(brg),
            "compass_heading": compass_heading,
            "sim_t": sim_t,
            "pause_s": float(pause_s),
            "phase": phase,
            "ts_offset_s": ts_offset_s,
        })
        sim_t += 1.0

    if scenario == "happy_path":
        for idx, (lat, lon, brg) in enumerate(base_pts):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if idx in (0, len(base_pts) - 1) else noise_m)
        return details, events

    if scenario == "off_route":
        split_idx = max(5, len(base_pts) // 3)
        for idx, (lat, lon, brg) in enumerate(base_pts[:split_idx]):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if idx == 0 else noise_m)

        # Drift 22 m perpendicular to current route heading for 5 fixes (> 15 m for >= 3 consecutive fixes)
        ref_lat, ref_lon, ref_brg = base_pts[split_idx - 1]
        perp_brg = (ref_brg + 90.0) % 360.0
        drift_lat, drift_lon = offset_lat_lon(
            ref_lat,
            ref_lon,
            north_m=22.0 * math.cos(math.radians(perp_brg)),
            east_m=22.0 * math.sin(math.radians(perp_brg)),
        )
        for _ in range(5):
            _add_point(drift_lat, drift_lon, ref_brg, acc=accuracy_m, n_m=1.0, phase="off_route_drift")

        # Re-route from drifted spot back onto campus network toward destination
        reroute = ro.calculate_route_details(
            drift_lat,
            drift_lon,
            dest["osm_name"],
            step_length=DEFAULT_STEP_LENGTH_M,
            target_coords=(dest["lat"], dest["lon"]),
            spoken_name=dest["spoken_name"],
            is_water=details["is_water"],
        )
        ret_pts = _resample_polyline_1hz(
            reroute["polyline_coords"],
            speed_mps=speed_mps,
            dest_lat=reroute["target_lat"],
            dest_lon=reroute["target_lon"],
            is_water=reroute["is_water"],
        )
        for idx, (lat, lon, brg) in enumerate(ret_pts):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if idx == len(ret_pts) - 1 else noise_m, phase="rerouted")
        return details, events

    if scenario == "gps_jitter":
        for idx, (lat, lon, brg) in enumerate(base_pts):
            # Initial fix has valid accuracy so nav starts; subsequent fixes carry 40-100 m accuracy + 15 m jitter
            if idx == 0:
                _add_point(lat, lon, brg, acc=8.0, n_m=0.0, phase="start")
            else:
                acc_jit = 40.0 + (idx % 7) * 10.0  # 40..100 m
                _add_point(lat, lon, brg, acc=acc_jit, n_m=max(15.0, float(noise_m)), phase="jitter")
        return details, events

    if scenario == "geofence_exit":
        # Start with 5 valid inside fixes, then 2 outside fixes + 1 inside fix (must NOT stop),
        # then 3 consecutive outside fixes > 15 m outside boundary (MUST stop on 3rd).
        in_pts = base_pts[:5]
        for idx, (lat, lon, brg) in enumerate(in_pts):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if idx == 0 else noise_m, phase="inside")
        out_lat, out_lon = _find_outside_point(ro, in_pts[-1][0], in_pts[-1][1], min_dist_outside_stop_m=25.0)
        for _ in range(2):
            _add_point(out_lat, out_lon, 270.0, acc=accuracy_m, n_m=0.0, phase="outside_transient")
        # Back inside (resets streak -> must still be active!)
        _add_point(in_pts[-1][0], in_pts[-1][1], in_pts[-1][2], acc=accuracy_m, n_m=0.0, phase="back_inside")
        # 3 consecutive fixes > 15 m outside boundary -> stops on 3rd
        for _ in range(3):
            _add_point(out_lat, out_lon, 270.0, acc=accuracy_m, n_m=0.0, phase="outside_exit")
        return details, events

    if scenario == "gps_dropout":
        mid = max(5, len(base_pts) // 2)
        for idx, (lat, lon, brg) in enumerate(base_pts[:mid]):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if idx == 0 else noise_m, phase="pre_dropout")
        # Pause sending fixes for 15 s real wall-clock before resuming
        first_post = base_pts[mid]
        _add_point(first_post[0], first_post[1], first_post[2], acc=accuracy_m, n_m=noise_m, pause_s=15.0, phase="resume_after_dropout")
        sim_t += 14.0  # simulated clock jumps by +15 s total across the dropout
        for idx, (lat, lon, brg) in enumerate(base_pts[mid + 1 :]):
            is_last = idx == (len(base_pts) - mid - 2)
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if is_last else noise_m, phase="post_dropout")
        return details, events

    if scenario == "buffered_burst":
        split = max(10, len(base_pts) // 3)
        for idx, (lat, lon, brg) in enumerate(base_pts[:split]):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if idx == 0 else noise_m, phase="pre_burst")
        # 10 buffered fixes 2-30 minutes old arriving out of order
        burst_offsets = [-1800.0, -720.0, -1500.0, -300.0, -1080.0, -120.0, -1320.0, -480.0, -900.0, -180.0]
        for b_idx, off_s in enumerate(burst_offsets):
            pt_idx = min(len(base_pts) - 1, split + 20 + b_idx * 15)
            b_lat, b_lon, b_brg = base_pts[pt_idx]
            _add_point(b_lat, b_lon, b_brg, acc=4.0, n_m=0.0, phase="buffered_burst", ts_offset_s=off_s)
        for idx, (lat, lon, brg) in enumerate(base_pts[split:]):
            is_last = idx == (len(base_pts) - split - 1)
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if is_last else noise_m, phase="post_burst")
        return details, events

    if scenario == "usb_reconnect":
        mid = max(10, len(base_pts) // 2)
        for idx, (lat, lon, brg) in enumerate(base_pts[:mid]):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if idx == 0 else noise_m, phase="pre_unplug")
        # 20 s USB cable unplug gap, then 5 buffered fixes, then fresh resume
        burst_offsets = [-300.0, -180.0, -240.0, -120.0, -150.0]
        for b_idx, off_s in enumerate(burst_offsets):
            pt_idx = min(len(base_pts) - 1, mid + 10 + b_idx * 10)
            b_lat, b_lon, b_brg = base_pts[pt_idx]
            _add_point(
                b_lat,
                b_lon,
                b_brg,
                acc=4.0,
                n_m=0.0,
                pause_s=20.0 if b_idx == 0 else 0.0,
                phase="usb_buffered_burst",
                ts_offset_s=off_s,
            )
        sim_t += 19.0
        for idx, (lat, lon, brg) in enumerate(base_pts[mid:]):
            is_last = idx == (len(base_pts) - mid - 1)
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if is_last else noise_m, phase="post_reconnect")
        return details, events

    if scenario == "future_fix":
        split = max(10, len(base_pts) // 3)
        for idx, (lat, lon, brg) in enumerate(base_pts[:split]):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if idx == 0 else noise_m, phase="pre_future")
        # One fix timestamped 60 s in the future right on target (would trigger false arrival if accepted)
        _add_point(
            details["target_lat"],
            details["target_lon"],
            0.0,
            acc=4.0,
            n_m=0.0,
            phase="future_fix",
            ts_offset_s=60.0,
        )
        for idx, (lat, lon, brg) in enumerate(base_pts[split:]):
            is_last = idx == (len(base_pts) - split - 1)
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0 if is_last else noise_m, phase="post_future")
        return details, events

    if scenario == "clock_skew":
        for idx, (lat, lon, brg) in enumerate(base_pts[:15]):
            _add_point(lat, lon, brg, acc=accuracy_m, n_m=0.0, phase="clock_skew_behind", ts_offset_s=-30.0)
        return details, events

    if scenario == "wrong_way_start":
        # Start stationary facing 180 deg opposite first segment for 4 fixes, then turn to match first segment and walk
        p0_lat, p0_lon, p0_brg = base_pts[0]
        opp_hdg = (p0_brg + 180.0) % 360.0
        for _ in range(4):
            _add_point(p0_lat, p0_lon, opp_hdg, acc=accuracy_m, spd=0.0, n_m=0.5, phase="wrong_way", compass_heading=opp_hdg)
        for idx, (lat, lon, brg) in enumerate(base_pts):
            is_end = idx == len(base_pts) - 1
            _add_point(lat, lon, brg, acc=accuracy_m, spd=speed_mps, n_m=0.0 if is_end else noise_m, phase="aligned_walk", compass_heading=brg)
        return details, events

    if scenario == "heading_drift":
        # Walk aligned, then drift +45 deg off segment bearing for 6 s (>30 deg for >=3 s -> "Bear right."), then realign
        for idx, (lat, lon, brg) in enumerate(base_pts):
            is_end = idx == len(base_pts) - 1
            if 12 <= idx <= 18:
                # Drifting +45 deg to the left of route -> system should tell user "Bear right."
                comp_h = (brg - 45.0) % 360.0
                ph = "drift_left_of_path"
            else:
                comp_h = brg
                ph = "aligned_walk"
            _add_point(lat, lon, brg, acc=accuracy_m, spd=speed_mps, n_m=0.0 if idx == 0 or is_end else noise_m, phase=ph, compass_heading=comp_h)
        return details, events

    if scenario == "stationary_start":
        # Stand nearly stationary at start with +-3.0 m GPS wander for 90 s: must announce "Starting." ONCE only
        p0_lat, p0_lon, p0_brg = base_pts[0]
        for idx in range(90):
            _add_point(p0_lat, p0_lon, p0_brg, acc=accuracy_m, spd=0.0, n_m=0.0 if idx == 0 else 3.0, phase="stationary_wander", compass_heading=p0_brg)
        return details, events

    raise ValueError(f"Unknown scenario '{scenario}'")


_RESOLVED_HOSTS = {}


def _resolve_fast_host(host, port):
    """Avoid Windows 2s IPv6 (::1) connect delay when server listens on IPv4 only."""
    key = (host, int(port))
    if key in _RESOLVED_HOSTS:
        return _RESOLVED_HOSTS[key]
    if host == "localhost":
        for family, _, _, _, sockaddr in socket.getaddrinfo(host, int(port), type=socket.SOCK_STREAM):
            ip = sockaddr[0]
            try:
                s = socket.socket(family, socket.SOCK_STREAM)
                s.settimeout(0.25)
                s.connect((ip, int(port)))
                s.close()
                _RESOLVED_HOSTS[key] = ip
                return ip
            except OSError:
                try:
                    s.close()
                except OSError:
                    pass
    _RESOLVED_HOSTS[key] = host
    return host


def post_traccar_fix(url, lat, lon, accuracy, speed, bearing, timestamp_iso):
    """POST one fix to gps_receiver.py using nested Traccar Client v9+ JSON format."""
    payload = {
        "device_id": "desk-simulator",
        "location": {
            "timestamp": timestamp_iso,
            "coords": {
                "latitude": round(float(lat), 7),
                "longitude": round(float(lon), 7),
                "accuracy": round(float(accuracy), 2),
                "speed": round(float(speed), 2),
                "heading": round(float(bearing), 1),
            },
        },
    }
    body = json.dumps(payload).encode("utf-8")
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 80
    path = parsed.path or "/"
    connect_host = _resolve_fast_host(host, port)
    conn = http.client.HTTPConnection(connect_host, port, timeout=5)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Host": f"{host}:{port}",
                "Content-Type": "application/json",
            },
        )
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        return json.loads(data)
    finally:
        conn.close()


def run_simulation(
    dest="Dining Hall",
    start="Main Gate",
    speed=1.2,
    noise_m=3.0,
    accuracy=8.0,
    scenario="happy_path",
    fast=False,
    url="http://127.0.0.1:8081",
    graph_path=None,
    destinations_path=None,
    seed=42,
    on_fix_sent=None,
    base_epoch=None,
    on_pause=None,
):
    graph_path = str(graph_path or (PROJECT_ROOT / "campus_graph.json"))
    destinations_path = str(destinations_path or (PROJECT_ROOT / "destinations.json"))
    osm_path = PROJECT_ROOT / ("college.osm" if os.path.basename(graph_path).startswith("college") else "siddaganga.osm")

    ro = RouteOptimizer(osm_file=str(osm_path))
    from tools.export_campus_graph import ensure_campus_graph

    ensure_campus_graph(graph_path, osm_path, destinations_path, route_optimizer=ro)
    with open(graph_path, "r", encoding="utf-8") as f:
        campus_graph = json.load(f)
    destinations = load_destinations(destinations_path, route_optimizer=ro)
    start_coords = _resolve_start(start, campus_graph, destinations)

    details, events = build_scenario_fixes(
        ro=ro,
        destinations=destinations,
        start_coords=start_coords,
        dest_query=dest,
        speed_mps=speed,
        noise_m=noise_m,
        accuracy_m=accuracy,
        scenario=scenario,
        seed=seed,
    )

    interval_s = 0.1 if fast else 1.0
    t_epoch0 = float(base_epoch) if base_epoch is not None else time.time()
    last_phone_epoch = 0.0

    print(
        f"[SimWalk] scenario={scenario} dest='{details['destination']}' "
        f"road={details['road_distance_m']:.1f}m last_leg={details['last_leg_m']:.1f}m "
        f"fixes={len(events)} fast={'10x' if fast else '1x'}"
    )

    for idx, ev in enumerate(events):
        if ev["pause_s"] > 0:
            print(f"[SimWalk] Sleeping {ev['pause_s']:.1f}s for gap/disconnect test...", flush=True)
            time.sleep(ev["pause_s"])
            if on_pause is not None:
                on_pause(idx, ev, t_epoch0 + ev["sim_t"])

        # Send current wall-clock phone timestamps (or explicit offset for anomaly scenarios)
        # so fast 10x playback stays within real-time freshness bounds.
        now_wall = time.time()
        if ev.get("ts_offset_s") is not None:
            phone_epoch = now_wall + float(ev["ts_offset_s"])
        else:
            phone_epoch = now_wall if now_wall > last_phone_epoch else (last_phone_epoch + 0.001)
            last_phone_epoch = phone_epoch

        sim_epoch = t_epoch0 + ev["sim_t"]
        ts_iso = datetime.fromtimestamp(phone_epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        dist_left_m = haversine_m(ev["true_lat"], ev["true_lon"], details["target_lat"], details["target_lon"])

        resp = post_traccar_fix(
            url=url,
            lat=ev["lat"],
            lon=ev["lon"],
            accuracy=ev["accuracy"],
            speed=ev["speed"],
            bearing=ev["bearing"],
            timestamp_iso=ts_iso,
        )
        ev["last_post_resp"] = resp
        ev["phone_epoch"] = phone_epoch
        print(
            f"[SimWalk {idx+1:3d}/{len(events):3d}] t={ev['sim_t']:5.1f}s phase={ev['phase']:20s} "
            f"lat={ev['lat']:.6f} lon={ev['lon']:.6f} acc={ev['accuracy']:.1f}m "
            f"dist_left={dist_left_m:6.1f}m -> {resp.get('status')}",
            flush=True,
        )
        if on_fix_sent is not None:
            keep_going = on_fix_sent(idx, ev, dist_left_m, sim_epoch)
            if keep_going is False:
                break

        if idx + 1 < len(events):
            time.sleep(interval_s)

    return details, events


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Simulate campus GPS walk to gps_receiver via Traccar JSON POST")
    parser.add_argument("--dest", default="Dining Hall", help="Destination name or alias")
    parser.add_argument("--start", default="Main Gate", help="'Main Gate', a place name (e.g. 'rice mill') or 'lat,lon'")
    parser.add_argument("--speed", type=float, default=1.2, help="Walking speed in m/s (default 1.2)")
    parser.add_argument("--noise-m", type=float, default=3.0, help="GPS horizontal jitter radius in meters (default 3)")
    parser.add_argument("--accuracy", type=float, default=8.0, help="Reported GPS accuracy in meters (default 8)")
    parser.add_argument(
        "--scenario",
        default="happy_path",
        choices=[
            "happy_path",
            "off_route",
            "gps_jitter",
            "geofence_exit",
            "gps_dropout",
            "buffered_burst",
            "usb_reconnect",
            "future_fix",
            "clock_skew",
        ],
        help="Walk scenario preset",
    )
    parser.add_argument("--fast", action="store_true", help="10x time speed-up (0.1s per simulated second)")
    parser.add_argument("--url", default="http://127.0.0.1:8081", help="Target gps_receiver URL")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for jitter")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run_simulation(
        dest=args.dest,
        start=args.start,
        speed=args.speed,
        noise_m=args.noise_m,
        accuracy=args.accuracy,
        scenario=args.scenario,
        fast=args.fast,
        url=args.url,
        seed=args.seed,
    )
