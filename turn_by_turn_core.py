"""
Shared pure-Python / NumPy turn-by-turn campus navigation logic.
Pure-Python core (no camera/AI dependencies), so it can also be reused by a future phone-only mode
without requiring shapely, pyproj, osmnx, torch, or OpenCV.
"""

import csv
import glob
import json
import math
import os
import re
import time
from datetime import datetime

try:
    from rapidfuzz import fuzz as _rapidfuzz
except ImportError:
    _rapidfuzz = None
from difflib import SequenceMatcher


NAV_LOG_HEADERS = ["timestamp", "lat", "lon", "accuracy", "speed", "event_type", "spoken_text", "session_id"]
UNMATCHED_LOG_HEADERS = ["time", "heard text", "best guess", "confidence", "yes/no answer"]
DEFAULT_UNMATCHED_LOG_PATH = os.path.join("logs", "unmatched_commands.csv")
VOICE_CONFIDENCE_THRESHOLD = 0.8
YES_CONFIRM_WORDS = {"yes", "yeah", "yep", "sure", "confirm", "correct", "ok", "okay"}
NO_CONFIRM_WORDS = {"no", "nope", "cancel", "wrong", "never mind", "nevermind"}

MIN_STEP_LENGTH_M = 0.5
MAX_STEP_LENGTH_M = 1.0
DEFAULT_STEP_LENGTH_M = 0.75
GPS_HEADING_MIN_SPEED_MPS = 0.7
MAX_FIX_AGE_SEC = 10.0
MAX_FIX_ACCURACY_M = 25.0
GEOFENCE_START_SHRINK_M = 10.0
GEOFENCE_STOP_EXPAND_M = 15.0
GEOFENCE_CLIP_BUFFER_M = 5.0
GEOFENCE_STOP_CONSECUTIVE_FIXES = 3
LAST_LEG_WARN_M = 60.0
NAV_STEP_VALUES = tuple(list(range(1, 31)) + list(range(40, 501, 10)) + list(range(600, 5001, 100)))


def quantize_nav_steps(steps):
    """Snap step count into pre-cached NAV_STEP_VALUES (1-30 exact, 40-500 by tens, >500 by hundreds)."""
    n = int(round(steps))
    if n <= 1:
        return 1
    if n <= 30:
        return n
    if n <= 500:
        snapped = int(round(n / 10.0) * 10)
        return max(30, min(500, snapped))
    snapped = ((n + 50) // 100) * 100
    return max(500, snapped)


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters between two WGS84 points."""
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    return r * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def bearing_deg(lat1, lon1, lat2, lon2):
    """Compass bearing in degrees [0, 360) from (lat1, lon1) to (lat2, lon2)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def meters_per_deg(ref_lat):
    """Local WGS84 meters-per-degree scaling factors at ref_lat."""
    lat_r = math.radians(ref_lat)
    m_lat = 111132.954 - 559.822 * math.cos(2.0 * lat_r) + 1.175 * math.cos(4.0 * lat_r)
    m_lon = 111412.84 * math.cos(lat_r) - 93.5 * math.cos(3.0 * lat_r)
    return m_lat, m_lon


def compute_calibrated_step_length(start_lat, start_lon, end_lat, end_lon, num_steps=20):
    """Compute step_length = GPS distance / num_steps; return float or None if outside [0.5, 1.0] m."""
    dist_m = haversine_m(start_lat, start_lon, end_lat, end_lon)
    step_len = dist_m / float(num_steps)
    if MIN_STEP_LENGTH_M <= step_len <= MAX_STEP_LENGTH_M:
        return round(step_len, 4)
    return None


def signed_angle_diff_deg(target_deg, current_deg):
    """Shortest signed angle in (-180, 180] from current_deg to target_deg (positive = clockwise/right)."""
    diff = (float(target_deg) - float(current_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if diff == -180.0 else diff


def bearing_to_clock(user_heading, target_bearing):
    """Convert relative bearing (target_bearing - user_heading) into clock hour 1..12."""
    rel = (float(target_bearing) - float(user_heading)) % 360.0
    hr = int(round(rel / 30.0)) % 12
    return 12 if hr == 0 else hr


def get_relative_direction(heading_bearing, target_bearing):
    """Return natural pedestrian direction ('straight ahead', 'to your left', 'to your right', 'behind you')."""
    delta = (target_bearing - heading_bearing + 180.0) % 360.0 - 180.0
    if -30.0 <= delta <= 30.0:
        return "straight ahead"
    if -150.0 <= delta < -30.0:
        return "to your left"
    if 30.0 < delta <= 150.0:
        return "to your right"
    return "behind you"


try:
    from config_manager import get_nav_tuning as _get_nav_tuning
except ImportError:
    _get_nav_tuning = None


def _fuzzy_ratio(a, b):
    if _rapidfuzz is not None:
        return float(_rapidfuzz.ratio(a, b))
    return 100.0 * SequenceMatcher(None, a, b).ratio()


def _fuzzy_token_sort(a, b):
    if _rapidfuzz is not None:
        return float(_rapidfuzz.token_sort_ratio(a, b))
    ta = " ".join(sorted(a.split()))
    tb = " ".join(sorted(b.split()))
    return 100.0 * SequenceMatcher(None, ta, tb).ratio()


def normalize_spoken_name(name):
    """Normalize ALL-CAPS or lowercase OSM names into natural Title Case."""
    if not name:
        return ""
    s = " ".join(str(name).strip().split())
    if s.isupper() or s.islower():
        return s.title()
    return s


def format_road_name(raw_name):
    """Return clean Title-Cased road name, or None for unnamed/empty segments."""
    if not raw_name:
        return None
    if isinstance(raw_name, list):
        raw_name = raw_name[0] if raw_name else ""
    s = " ".join(str(raw_name).strip().split())
    if not s or s.lower() == "unnamed":
        return None
    if s.isupper() or s.islower():
        return s.title()
    return s


def format_landmark_ref(spoken_name):
    """Return natural spoken reference for landmarks/callouts (e.g. 'the KC Library', 'Kalyani')."""
    s = " ".join(str(spoken_name or "").strip().split())
    if not s:
        return ""
    low = s.lower()
    if low == "kalyani":
        return "Kalyani"
    if low.startswith(("the ", "shri ", "sri ", "shivakumar", "siddaganga", "main ")):
        return s
    return f"the {s}"


def collect_route_landmarks(destinations, route_optimizer=None):
    """Build deduplicated list of named campus landmarks/places with (spoken_name, landmark_ref, lat, lon)."""
    by_name = {}
    for d in destinations or []:
        lat, lon = d.get("lat"), d.get("lon")
        name = str(d.get("spoken_name") or d.get("osm_name") or "").strip()
        if name and lat is not None and lon is not None:
            by_name[name.lower()] = {
                "spoken_name": name,
                "landmark_ref": format_landmark_ref(name),
                "lat": float(lat),
                "lon": float(lon),
            }

    ro_extra = {}
    if route_optimizer is not None:
        ro_extra.update(getattr(route_optimizer, "landmarks", {}) or {})
        ro_extra.update(getattr(route_optimizer, "destinations", {}) or {})
    for raw_k, info in ro_extra.items():
        if not isinstance(info, dict):
            continue
        lat, lon = info.get("lat"), info.get("lon")
        if lat is None or lon is None:
            continue
        sp = normalize_spoken_name(info.get("name") or raw_k)
        key = sp.lower()
        if key and key not in by_name:
            dup = False
            for d in destinations or []:
                if str(d.get("osm_name") or "").strip().lower() == str(raw_k).strip().lower():
                    dup = True
                    break
            if not dup:
                by_name[key] = {
                    "spoken_name": sp,
                    "landmark_ref": format_landmark_ref(sp),
                    "lat": float(lat),
                    "lon": float(lon),
                }
    return list(by_name.values())


def find_turn_landmark(turn_lat, turn_lon, turn_dist_m, route_line_proj, landmarks, exclude_names=(), max_dist_m=25.0):
    """
    Return the closest landmark dict within max_dist_m (25 m) of the turn point that lies
    along the route corridor the user actually passes approaching the turn.
    """
    if turn_lat is None or turn_lon is None or route_line_proj is None or not landmarks:
        return None
    excluded = {str(x).strip().lower() for x in (exclude_names or ()) if str(x).strip()}
    excluded.add("main gate")
    best = None
    best_dist = float("inf")
    for lm in landmarks:
        name_low = str(lm.get("spoken_name") or "").strip().lower()
        if not name_low or name_low in excluded:
            continue
        d_turn = haversine_m(float(turn_lat), float(turn_lon), float(lm["lat"]), float(lm["lon"]))
        if d_turn > float(max_dist_m):
            continue
        xt_m, lm_prog_m = route_line_proj.project(float(lm["lat"]), float(lm["lon"]))
        if xt_m > float(max_dist_m):
            continue
        if lm_prog_m < 5.0:
            continue
        if not ((float(turn_dist_m) - float(max_dist_m)) <= lm_prog_m <= (float(turn_dist_m) + 5.0)):
            continue
        if d_turn < best_dist:
            best_dist = d_turn
            best = lm
    return best


def classify_manoeuvre(delta_deg):
    """
    Classify bearing change delta_deg in [-180, 180]:
    < 30 deg -> None (straight), 30..150 -> turn left/right, > 150 -> U-turn.
    """
    if abs(delta_deg) < 30.0:
        return None
    if abs(delta_deg) > 150.0:
        return "make a U-turn"
    return "turn right" if delta_deg > 0 else "turn left"


def build_turn_events_from_segments(segments, min_turn_deg=30.0, min_turn_gap_m=10.0):
    """
    Build cleaned turn events from route segments:
      - Never announce turns strictly below min_turn_deg (30 deg).
      - Merge consecutive small bends (< 30 deg each) into one turn if cumulative delta >= 30 deg.
      - Merge consecutive turns closer than min_turn_gap_m (10 m) into one cumulative turn
        (and drop if net turn angle ends up < 30 deg).
    """
    if not segments or len(segments) < 2:
        return []

    raw_events = []
    cum_dist = 0.0
    bend_start_brg = None
    bend_anchor = None

    def _make_ev(node_idx, dist_m, b_in, b_out, coords, onto_name):
        delta = signed_angle_diff_deg(b_out, b_in)
        if abs(delta) < float(min_turn_deg):
            return None
        manoeuvre = classify_manoeuvre(delta)
        if manoeuvre is None:
            return None
        action = f"{manoeuvre} onto {onto_name}" if onto_name else manoeuvre
        action_cap = action[0].upper() + action[1:]
        return {
            "node_idx": node_idx,
            "dist_m": float(dist_m),
            "lat": float(coords[0]) if coords else None,
            "lon": float(coords[1]) if coords else None,
            "entry_bearing": float(b_in),
            "target_bearing": float(b_out),
            "clock_hour": bearing_to_clock(b_in, b_out),
            "manoeuvre": manoeuvre,
            "onto_name": onto_name,
            "landmark_ref": None,
            "action": action,
            "action_cap": action_cap,
            "warned_20": False,
            "warned_now": False,
        }

    for i in range(len(segments) - 1):
        seg_in = segments[i]
        seg_out = segments[i + 1]
        cum_dist += float(seg_in["length_m"])
        b_in = float(seg_in.get("exit_bearing", seg_in["bearing"]))
        b_out = float(seg_out.get("entry_bearing", seg_out["bearing"]))
        onto_name = format_road_name(seg_out.get("name"))
        coords = seg_out.get("from_coords") or seg_in.get("to_coords")
        local_delta = signed_angle_diff_deg(b_out, b_in)

        if abs(local_delta) < float(min_turn_deg):
            if bend_start_brg is None:
                bend_start_brg = b_in
                bend_anchor = (i + 1, cum_dist, coords, onto_name)
            cum_delta = signed_angle_diff_deg(b_out, bend_start_brg)
            if abs(cum_delta) >= float(min_turn_deg):
                n_idx, b_dist, b_coords, b_onto = bend_anchor
                ev = _make_ev(n_idx, b_dist, bend_start_brg, b_out, b_coords, onto_name or b_onto)
                if ev is not None:
                    raw_events.append(ev)
                bend_start_brg = None
                bend_anchor = None
            continue

        bend_start_brg = None
        bend_anchor = None
        ev = _make_ev(i + 1, cum_dist, b_in, b_out, coords, onto_name)
        if ev is not None:
            raw_events.append(ev)

    merged = []
    for ev in raw_events:
        if merged and (ev["dist_m"] - merged[-1]["dist_m"]) < float(min_turn_gap_m):
            prev = merged.pop()
            comb_onto = ev["onto_name"] or prev["onto_name"]
            comb_ev = _make_ev(
                prev["node_idx"],
                prev["dist_m"],
                prev["entry_bearing"],
                ev["target_bearing"],
                (prev["lat"], prev["lon"]) if prev["lat"] is not None else None,
                comb_onto,
            )
            if comb_ev is not None:
                merged.append(comb_ev)
        else:
            merged.append(ev)
    return merged


class PolylineProjector:
    """
    Pure-Python tangent-plane polyline projector (uses numpy if installed, pure Python otherwise).
    Computes cross-track distance and along-route progress in meters without shapely or pyproj.
    """

    def __init__(self, polyline_coords):
        self.coords = [(float(lat), float(lon)) for lat, lon in polyline_coords]
        if self.coords:
            self.ref_lat = sum(c[0] for c in self.coords) / len(self.coords)
            self.ref_lon = sum(c[1] for c in self.coords) / len(self.coords)
        else:
            self.ref_lat, self.ref_lon = 13.3215, 77.1482
        self.m_lat, self.m_lon = meters_per_deg(self.ref_lat)
        self.pts_xy = [self._to_xy(lat, lon) for lat, lon in self.coords]
        self.seg_cum_m = [0.0]
        for (ax, ay), (bx, by) in zip(self.pts_xy[:-1], self.pts_xy[1:]):
            self.seg_cum_m.append(self.seg_cum_m[-1] + math.hypot(bx - ax, by - ay))

    def _to_xy(self, lat, lon):
        return (lon - self.ref_lon) * self.m_lon, (lat - self.ref_lat) * self.m_lat

    def project(self, lat, lon):
        """Return (cross_track_m, progress_m) for (lat, lon) onto the route polyline."""
        if not self.pts_xy:
            return 0.0, 0.0
        px, py = self._to_xy(float(lat), float(lon))
        if len(self.pts_xy) == 1:
            ax, ay = self.pts_xy[0]
            return math.hypot(px - ax, py - ay), 0.0

        best_d2 = float("inf")
        best_prog = 0.0
        for idx in range(len(self.pts_xy) - 1):
            ax, ay = self.pts_xy[idx]
            bx, by = self.pts_xy[idx + 1]
            dx = bx - ax
            dy = by - ay
            len2 = dx * dx + dy * dy
            if len2 <= 1e-12:
                t = 0.0
                cx, cy = ax, ay
            else:
                t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
                cx = ax + t * dx
                cy = ay + t * dy
            d2 = (px - cx) ** 2 + (py - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_prog = self.seg_cum_m[idx] + t * math.sqrt(len2)
        return math.sqrt(best_d2), best_prog


def double_metaphone(word):
    """Pure-Python Double Metaphone returning (primary, secondary) phonetic codes."""
    s = re.sub(r"[^A-Z]", "", str(word or "").upper())
    if not s:
        return "", ""

    length = len(s)
    padded = s + "   "
    pri = []
    sec = []
    i = 0

    def _at(idx):
        return padded[idx] if 0 <= idx < len(padded) else " "

    def _is_vowel(ch):
        return ch in "AEIOUY"

    if padded[:2] in ("GN", "KN", "PN", "WR", "PS"):
        i = 1
    elif padded[0] == "X":
        pri.append("S")
        sec.append("S")
        i = 1

    while i < length and (len(pri) < 6 or len(sec) < 6):
        ch = padded[i]
        if _is_vowel(ch):
            if i == 0:
                pri.append("A")
                sec.append("A")
            i += 1
        elif ch == "B":
            pri.append("P")
            sec.append("P")
            i += 2 if _at(i + 1) == "B" else 1
        elif ch == "C":
            if padded[i : i + 2] == "CH":
                pri.append("X")
                sec.append("K")
                i += 2
            elif _at(i + 1) in ("E", "I", "Y"):
                pri.append("S")
                sec.append("S")
                i += 2 if _at(i + 1) == "C" else 1
            elif padded[i : i + 2] == "CK":
                pri.append("K")
                sec.append("K")
                i += 2
            else:
                pri.append("K")
                sec.append("K")
                i += 2 if _at(i + 1) == "C" else 1
        elif ch == "D":
            if padded[i : i + 2] == "DG":
                if _at(i + 2) in ("E", "I", "Y"):
                    pri.append("J")
                    sec.append("J")
                    i += 3
                else:
                    pri.append("TK")
                    sec.append("TK")
                    i += 2
            elif padded[i : i + 2] in ("DT", "DD"):
                pri.append("T")
                sec.append("T")
                i += 2
            else:
                pri.append("T")
                sec.append("T")
                i += 1
        elif ch == "F":
            pri.append("F")
            sec.append("F")
            i += 2 if _at(i + 1) == "F" else 1
        elif ch == "G":
            if _at(i + 1) == "H":
                if i > 0 and not _is_vowel(_at(i - 1)):
                    i += 2
                elif i == 0:
                    pri.append("J" if _at(i + 2) == "I" else "K")
                    sec.append("J" if _at(i + 2) == "I" else "K")
                    i += 2
                else:
                    i += 2
            elif _at(i + 1) in ("E", "I", "Y"):
                pri.append("K")
                sec.append("J")
                i += 2
            elif _at(i + 1) == "G":
                pri.append("K")
                sec.append("K")
                i += 2
            else:
                pri.append("K")
                sec.append("K")
                i += 1
        elif ch == "H":
            if (i == 0 or _is_vowel(_at(i - 1))) and _is_vowel(_at(i + 1)):
                pri.append("H")
                sec.append("H")
                i += 2
            else:
                i += 1
        elif ch == "J":
            pri.append("J")
            sec.append("J")
            i += 2 if _at(i + 1) == "J" else 1
        elif ch == "K":
            pri.append("K")
            sec.append("K")
            i += 2 if _at(i + 1) == "K" else 1
        elif ch == "L":
            pri.append("L")
            sec.append("L")
            i += 2 if _at(i + 1) == "L" else 1
        elif ch == "M":
            pri.append("M")
            sec.append("M")
            i += 2 if _at(i + 1) == "M" else 1
        elif ch == "N":
            pri.append("N")
            sec.append("N")
            i += 2 if _at(i + 1) == "N" else 1
        elif ch == "P":
            if _at(i + 1) == "H":
                pri.append("F")
                sec.append("F")
                i += 2
            else:
                pri.append("P")
                sec.append("P")
                i += 2 if _at(i + 1) in ("P", "B") else 1
        elif ch == "Q":
            pri.append("K")
            sec.append("K")
            i += 2 if _at(i + 1) == "Q" else 1
        elif ch == "R":
            pri.append("R")
            sec.append("R")
            i += 2 if _at(i + 1) == "R" else 1
        elif ch == "S":
            if padded[i : i + 2] == "SH":
                pri.append("X")
                sec.append("X")
                i += 2
            elif padded[i : i + 3] in ("SIO", "SIA"):
                pri.append("S")
                sec.append("X")
                i += 3
            elif padded[i : i + 2] == "SC" and _at(i + 2) in ("E", "I", "Y"):
                pri.append("S")
                sec.append("S")
                i += 3
            else:
                pri.append("S")
                sec.append("S")
                i += 2 if _at(i + 1) == "S" else 1
        elif ch == "T":
            if padded[i : i + 4] == "TION" or padded[i : i + 3] in ("TIA", "TCH"):
                pri.append("X")
                sec.append("X")
                i += 3
            elif padded[i : i + 2] == "TH":
                pri.append("0")
                sec.append("T")
                i += 2
            else:
                pri.append("T")
                sec.append("T")
                i += 2 if _at(i + 1) in ("T", "D") else 1
        elif ch == "V":
            pri.append("F")
            sec.append("F")
            i += 2 if _at(i + 1) == "V" else 1
        elif ch == "W":
            if _is_vowel(_at(i + 1)):
                if i == 0:
                    pri.append("A")
                    sec.append("F")
                else:
                    pri.append("A")
                    sec.append("A")
                i += 1
            else:
                i += 1
        elif ch == "X":
            pri.append("KS")
            sec.append("KS")
            i += 2 if _at(i + 1) == "X" else 1
        elif ch == "Z":
            pri.append("S")
            sec.append("S")
            i += 2 if _at(i + 1) == "Z" else 1
        else:
            i += 1

    return "".join(pri)[:6], "".join(sec)[:6]


def phrase_double_metaphone(phrase):
    """Return joined (primary, secondary) Double Metaphone strings for all words in phrase."""
    tokens = re.sub(r"[^a-z\s]", " ", str(phrase or "").lower()).split()
    pris, secs = [], []
    for tok in tokens:
        p, s = double_metaphone(tok)
        if p or s:
            pris.append(p)
            secs.append(s)
    return "".join(pris), "".join(secs)


def phonetic_match_score(query, candidate):
    """Compute Double Metaphone similarity (0..100) between query and candidate phrases."""
    qp, qs = phrase_double_metaphone(query)
    cp, cs = phrase_double_metaphone(candidate)
    if not qp or not cp:
        return 0.0
    pairs = [(qp, cp), (qp, cs), (qs, cp), (qs, cs)]
    joined_score = max(_fuzzy_ratio(a, b) for a, b in pairs if a and b)

    q_toks = re.sub(r"[^a-z\s]", " ", str(query or "").lower()).split()
    c_toks = re.sub(r"[^a-z\s]", " ", str(candidate or "").lower()).split()
    if len(q_toks) == len(c_toks) and len(q_toks) > 0:
        tok_scores = []
        for qt, ct in zip(q_toks, c_toks):
            qtp, qts = double_metaphone(qt)
            ctp, cts = double_metaphone(ct)
            t_best = max(_fuzzy_ratio(a, b) for a, b in ((qtp, ctp), (qtp, cts), (qts, ctp), (qts, cts)) if a and b)
            tok_scores.append(t_best)
        joined_score = max(joined_score, sum(tok_scores) / len(tok_scores))
    return float(joined_score)


def log_unmatched_command(heard_text, best_guess="", confidence=None, yes_no="", log_path=DEFAULT_UNMATCHED_LOG_PATH):
    """Append an unmatched or rejected voice command row to logs/unmatched_commands.csv."""
    path = log_path or DEFAULT_UNMATCHED_LOG_PATH
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    need_header = (not os.path.exists(path)) or (os.path.getsize(path) == 0)
    ts_str = datetime.now().isoformat(timespec="milliseconds")
    conf_str = f"{float(confidence):.3f}" if confidence is not None else ""
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if need_header:
            writer.writerow(UNMATCHED_LOG_HEADERS)
        writer.writerow([ts_str, str(heard_text or ""), str(best_guess or ""), conf_str, str(yes_no or "")])


def load_destinations(destinations_path="destinations.json", route_optimizer=None):
    """
    Load curated destination aliases and resolve lat/lon/is_water against the loaded campus router.
    Accepts either destinations.json OR campus_graph.json (if destinations already contain coords).
    """
    entries = []
    if destinations_path and os.path.exists(destinations_path):
        with open(destinations_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("destinations", [])
    elif route_optimizer is not None and hasattr(route_optimizer, "get_destination_entries"):
        entries = route_optimizer.get_destination_entries()

    ro_targets = {}
    if route_optimizer is not None:
        ro_targets = {
            **getattr(route_optimizer, "landmarks", {}),
            **(getattr(route_optimizer, "destinations", {}) or {}),
        }

    destinations = []
    for entry in entries:
        osm_name = entry.get("osm_name") or entry.get("name") or ""
        spoken_name = normalize_spoken_name(entry.get("spoken_name") or osm_name)
        aliases = [str(a).lower().strip() for a in entry.get("aliases", []) if str(a).strip()]
        if spoken_name.lower() not in aliases:
            aliases.append(spoken_name.lower())
        vosk_aliases = [str(a).lower().strip() for a in entry.get("vosk_aliases", []) if str(a).strip()]

        info = ro_targets.get(osm_name)
        if info is None and osm_name:
            for k, v in ro_targets.items():
                if k.lower() == osm_name.lower():
                    info = v
                    break

        lat = entry.get("lat")
        lon = entry.get("lon")
        has_entrance = bool(entry.get("has_entrance", False))
        explicit_entrance_coords = has_entrance and lat is not None and lon is not None
        is_water = entry.get("is_water", False) or (entry.get("natural") == "water") or (entry.get("type") == "water")
        if info is not None:
            if not explicit_entrance_coords:
                lat = info.get("lat", lat)
                lon = info.get("lon", lon)
                has_entrance = bool(info.get("has_entrance", has_entrance))
            is_water = is_water or info.get("is_water", False)
        if is_water and route_optimizer is not None and lat is not None and lon is not None:
            if hasattr(route_optimizer, "_snap_to_nearest_edge"):
                snap = route_optimizer._snap_to_nearest_edge(float(lat), float(lon))
                if snap is not None:
                    lat = snap["lat"]
                    lon = snap["lon"]

        destinations.append({
            "osm_name": osm_name,
            "spoken_name": spoken_name,
            "type": entry.get("type", "building"),
            "is_water": bool(is_water),
            "aliases": aliases,
            "vosk_aliases": vosk_aliases,
            "lat": float(lat) if lat is not None else None,
            "lon": float(lon) if lon is not None else None,
            "has_entrance": bool(has_entrance),
        })
    return destinations


def match_destination_detailed(query, destinations, threshold=70.0, ambiguity_margin=5.0, phonetic_threshold=78.0):
    """
    Fuzzy match a spoken query against destinations + aliases, followed by
    Double Metaphone phonetic matching when fuzzy matching falls below threshold.
    Returns (status, match_or_pair_or_None, meta_dict) where:
      - status: 'match' | 'ambiguous' | 'none'
      - meta_dict: {'score': float, 'exact': bool, 'method': str, 'best_guess': str}
    """
    q = " ".join(str(query).lower().strip().split())
    empty_meta = {"score": 0.0, "exact": False, "method": "none", "best_guess": ""}
    if not q or not destinations:
        return "none", None, empty_meta

    scored = []
    exact_hits = set()
    for dest in destinations:
        candidates = (
            [dest["spoken_name"].lower(), dest["osm_name"].lower()]
            + list(dest["aliases"])
            + list(dest.get("vosk_aliases", []))
        )
        best_score = 0.0
        for cand in candidates:
            if not cand:
                continue
            if q == cand:
                best_score = 100.0
                exact_hits.add(dest["spoken_name"])
                break
            score = max(_fuzzy_ratio(q, cand), _fuzzy_token_sort(q, cand))
            if cand in q and len(cand.split()) >= 2:
                score = max(score, 88.0)
            best_score = max(best_score, float(score))
        scored.append((best_score, dest))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_score, top_dest = scored[0]
    best_guess = top_dest["spoken_name"] if top_score >= 45.0 else ""

    if top_score >= threshold:
        is_exact = (top_dest["spoken_name"] in exact_hits) and (top_score >= 99.5)
        meta = {
            "score": float(top_score),
            "exact": bool(is_exact),
            "method": "exact" if is_exact else "fuzzy",
            "best_guess": top_dest["spoken_name"],
        }
        if q in ("gadduge", "gaddige", "gaddugay"):
            gadduges = [d for _s, d in scored if "gadduge" in d["spoken_name"].lower()]
            if len(gadduges) >= 2:
                return "ambiguous", (gadduges[0], gadduges[1]), meta
        if len(scored) > 1 and scored[1][0] >= threshold and (top_score - scored[1][0]) <= ambiguity_margin:
            second_dest = scored[1][1]
            second_exact = second_dest["spoken_name"] in exact_hits
            if (not is_exact) or second_exact:
                return "ambiguous", (top_dest, second_dest), meta
        return "match", top_dest, meta

    # Double Metaphone phonetic matching fallback AFTER fuzzy matching fails
    phonetic_scored = []
    for dest in destinations:
        candidates = (
            [dest["spoken_name"].lower(), dest["osm_name"].lower()]
            + list(dest["aliases"])
            + list(dest.get("vosk_aliases", []))
        )
        best_ph = 0.0
        for cand in candidates:
            if not cand:
                continue
            ps = phonetic_match_score(q, cand)
            if ps > best_ph:
                best_ph = ps
        phonetic_scored.append((best_ph, dest))

    phonetic_scored.sort(key=lambda x: x[0], reverse=True)
    ph_score, ph_dest = phonetic_scored[0]
    if ph_score >= phonetic_threshold:
        meta = {
            "score": float(ph_score),
            "exact": False,
            "method": "phonetic",
            "best_guess": ph_dest["spoken_name"],
        }
        if len(phonetic_scored) > 1 and phonetic_scored[1][0] >= phonetic_threshold and (ph_score - phonetic_scored[1][0]) <= ambiguity_margin:
            return "ambiguous", (ph_dest, phonetic_scored[1][1]), meta
        return "match", ph_dest, meta

    final_guess = ph_dest["spoken_name"] if ph_score >= max(50.0, top_score) else best_guess
    return "none", None, {
        "score": float(max(top_score, ph_score)),
        "exact": False,
        "method": "none",
        "best_guess": final_guess,
    }


def match_destination(query, destinations, threshold=70.0, ambiguity_margin=5.0):
    """
    Fuzzy + Double Metaphone destination matcher.
    Returns ('match', dest_dict), ('ambiguous', (dest_a, dest_b)), or ('none', None).
    """
    status, match, _meta = match_destination_detailed(
        query,
        destinations,
        threshold=threshold,
        ambiguity_margin=ambiguity_margin,
    )
    return status, match


class NavLogger:
    """Session-rotated CSV navigation logger writing logs/nav_log.csv."""

    DEFAULT_LOG_PATH = os.path.join("logs", "nav_log.csv")
    MAX_ROTATED_FILES = 20

    def __init__(self, log_path=None, max_rotated=MAX_ROTATED_FILES, rotate=True, session_id=None):
        self.log_path = log_path or self.DEFAULT_LOG_PATH
        self.max_rotated = int(max_rotated)
        self.rotate = bool(rotate)
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        parent = os.path.dirname(os.path.abspath(self.log_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        if self.rotate:
            self._rotate_existing()

        if not self.rotate and self._has_data_rows(self.log_path):
            return

        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(NAV_LOG_HEADERS)

    @staticmethod
    def _has_data_rows(path):
        """Return True if path exists and contains at least one non-empty row after the header."""
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return False
        try:
            with open(path, "r", newline="", encoding="utf-8") as f:
                rows = [r for r in csv.reader(f) if any(cell.strip() for cell in r)]
            return len(rows) > 1
        except OSError:
            return False
        except (csv.Error, UnicodeDecodeError, ValueError):
            # Damaged file (e.g. NUL bytes after a power cut mid-write): treat it as data so it is
            # rotated aside and a fresh log starts, instead of crashing Jarvis at start-up.
            print(f"[Nav Log] '{path}' is damaged (power cut?) - moving it aside and starting a new log.")
            return True

    @staticmethod
    def _rotated_sort_key(path, stem_name, ext):
        """Order rotated files chronologically even when timestamps tie."""
        name = os.path.basename(path)
        prefix = f"{stem_name}_"
        ts_val = ""
        suffix_idx = 0
        if name.startswith(prefix) and name.endswith(ext):
            middle = name[len(prefix):len(name) - len(ext)] if ext else name[len(prefix):]
            m = re.match(r"^(\d{8}_\d{6})(?:_(\d+))?$", middle)
            if m:
                ts_val = m.group(1)
                suffix_idx = int(m.group(2)) if m.group(2) else 0
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        return (ts_val, suffix_idx, mtime, name)

    def _prune_rotated(self):
        if self.max_rotated < 0:
            return
        stem, ext = os.path.splitext(self.log_path)
        stem_name = os.path.basename(stem)
        candidates = glob.glob(f"{glob.escape(stem)}_*{ext}")
        candidates.sort(key=lambda p: self._rotated_sort_key(p, stem_name, ext), reverse=True)
        for stale in candidates[self.max_rotated:]:
            try:
                os.remove(stale)
            except OSError:
                pass

    def _rotate_existing(self):
        if not self._has_data_rows(self.log_path):
            return
        stem, ext = os.path.splitext(self.log_path)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rotated = f"{stem}_{ts}{ext}"
        idx = 1
        while os.path.exists(rotated):
            rotated = f"{stem}_{ts}_{idx}{ext}"
            idx += 1
        os.replace(self.log_path, rotated)
        self._prune_rotated()

    def log(self, event_type, spoken_text, loc=None, timestamp=None):
        ts_str = timestamp or datetime.now().isoformat(timespec="milliseconds")
        lat = lon = acc = spd = ""
        if loc is not None:
            fix = loc.fix if hasattr(loc, "fix") else (loc if isinstance(loc, dict) else loc[0])
            if isinstance(fix, dict):
                lat = fix.get("lat", "")
                lon = fix.get("lon", "")
                acc = fix.get("accuracy", "")
                spd = fix.get("speed", "")
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([ts_str, lat, lon, acc, spd, event_type, spoken_text, self.session_id])


class TurnByTurnNavigator:
    """
    Campus voice-guided turn-by-turn navigation state machine.
    Used by the laptop assistant (assistant.py) and the desk/virtual-walk test tools.
    """

    OFF_ROUTE_DIST_M = 15.0
    OFF_ROUTE_CONSECUTIVE = 3
    ARRIVAL_RADIUS_M = 10.0
    WATER_CAUTION_RADIUS_M = 25.0
    WATER_EARLY_WARN_DIST_M = 40.0
    WATER_EARLY_WARN_MSG = "Water tank ahead in about 20 steps, slow down."
    TURN_NOW_DISTANCE_M = 7.0
    PRE_TURN_MIN_STEPS = 5.0
    PRE_TURN_MAX_STEPS = 22.0
    NOW_TURN_MAX_STEPS = round(TURN_NOW_DISTANCE_M / DEFAULT_STEP_LENGTH_M, 2)
    STRAIGHT_INTERVAL_STEPS = 40.0
    STATIONARY_TIMEOUT_SEC = 20.0
    STATIONARY_MOVE_THRESHOLD_M = 4.0
    MIN_NAV_SPEECH_INTERVAL_SEC = 4.0
    PENDING_ROUTE_TIMEOUT_SEC = 60.0
    HEADING_ALIGN_TOLERANCE_DEG = 20.0
    HEADING_DRIFT_THRESHOLD_DEG = 30.0
    HEADING_DRIFT_HOLD_SEC = 3.0
    HEADING_DRIFT_COOLDOWN_SEC = 8.0
    ORIENTATION_REPROMPT_SEC = 4.0
    RECALC_COOLDOWN_SEC = 10.0
    RECALC_WINDOW_SEC = 60.0
    MAX_RECALCS_IN_WINDOW = 3
    MIN_TURN_ANGLE_DEG = 30.0
    MIN_TURN_MERGE_GAP_M = 10.0
    LANDMARK_TURN_RADIUS_M = 25.0
    CALLOUT_RADIUS_M = 20.0
    CALLOUT_COOLDOWN_SEC = 15.0
    NO_PATH_MSG = "I can't find a path from here. Move to the nearest road and try again."

    def __init__(
        self,
        route_optimizer,
        step_length=DEFAULT_STEP_LENGTH_M,
        destinations_path="destinations.json",
        log_path=os.path.join("logs", "nav_log.csv"),
        arrival_radius_m=None,
        turn_now_distance_m=None,
        water_caution_radius_m=None,
        unmatched_log_path=DEFAULT_UNMATCHED_LOG_PATH,
        recorded_routes_dir=None,
    ):
        self.ro = route_optimizer
        self.step_length = float(step_length) if step_length else DEFAULT_STEP_LENGTH_M
        tuning = _get_nav_tuning() if _get_nav_tuning is not None else {}
        self.arrival_radius_m = float(
            arrival_radius_m
            if arrival_radius_m is not None
            else tuning.get("arrival_radius_m", self.ARRIVAL_RADIUS_M)
        )
        self.water_caution_radius_m = float(
            water_caution_radius_m
            if water_caution_radius_m is not None
            else tuning.get("water_caution_radius_m", self.WATER_CAUTION_RADIUS_M)
        )
        self.turn_now_distance_m = float(
            turn_now_distance_m
            if turn_now_distance_m is not None
            else tuning.get("turn_now_distance_m", self.TURN_NOW_DISTANCE_M)
        )
        self.now_turn_max_steps = self.turn_now_distance_m / self.step_length
        self.destinations = load_destinations(destinations_path, route_optimizer=self.ro)
        self._base_callout_places = collect_route_landmarks(self.destinations, route_optimizer=self.ro)
        self._callout_places = list(self._base_callout_places)
        # Teach-and-repeat routes walked once by a helper (tools/record_route.py)
        self.recorded_routes = None
        self.use_recorded_routes = True
        self.active_recorded_route = None
        if recorded_routes_dir:
            try:
                from recorded_routes import RecordedRouteStore

                self.recorded_routes = RecordedRouteStore(recorded_routes_dir)
            except Exception as exc:
                print(f"[Recorded Routes] Could not load routes from '{recorded_routes_dir}': {exc}")
                self.recorded_routes = None
        self.logger = NavLogger(log_path=log_path)
        self.unmatched_log_path = unmatched_log_path or DEFAULT_UNMATCHED_LOG_PATH

        self.active = False
        self.current_dest = None
        self.route_details = None
        self.route_line_proj = None
        self.total_road_m = 0.0
        self.turn_events = []
        self.next_turn_idx = 0

        self.current_heading = None
        self.last_instruction = None
        self.pending_instruction = None
        self.pending_repeat_after_hazard = False
        self.last_nav_speak_time = -999.0
        self.last_straight_m = 0.0
        self.last_leg_spoken = False
        self.water_early_warn_spoken = False
        self.off_route_streak = 0
        self._last_fix_key = None

        self.anchor_pos = None
        self.anchor_time = None
        self.stationary_repeated = False
        self.pending_disambiguation = None
        self.pending_confirmation = None
        self.pending_route = None
        self.awaiting_start_orientation = False
        self.pending_start_walk_msg = None
        self.last_orientation_prompt_time = -999.0
        self.awaiting_turn_alignment = None
        self.heading_drift_since = None
        self.last_drift_cue_time = -999.0
        self.last_recalc_time = -999.0
        self.recalc_timestamps = []
        self.beacon_enabled = True
        self.callouts_enabled = True
        self.announced_callouts = set()
        self.last_callout_time = -999.0

    @staticmethod
    def _extract_fix(loc):
        if loc is None:
            return None, None
        if isinstance(loc, dict):
            return loc, loc.get("age", 0.0)
        if hasattr(loc, "fix") and hasattr(loc, "age"):
            return loc.fix, loc.age
        if isinstance(loc, (tuple, list)) and len(loc) == 2 and isinstance(loc[0], dict):
            return loc[0], loc[1]
        return None, None

    def _update_heading(self, fix=None, explicit_heading=None):
        """Update current heading from compass (explicit or fix.compass_heading) or GPS (> 0.7 m/s)."""
        if explicit_heading is not None:
            self.current_heading = float(explicit_heading) % 360.0
            return self.current_heading
        if isinstance(fix, dict):
            if fix.get("compass_heading") is not None:
                self.current_heading = float(fix["compass_heading"]) % 360.0
                return self.current_heading
            spd = fix.get("speed")
            brg = fix.get("bearing")
            if spd is not None and float(spd) > GPS_HEADING_MIN_SPEED_MPS and brg is not None:
                self.current_heading = float(brg) % 360.0
                return self.current_heading
        return self.current_heading

    @staticmethod
    def _orientation_cue_for_diff(diff_deg):
        """Return 'Turn right.', 'Turn left.', or 'Turn around.' for signed angle diff_deg."""
        if abs(diff_deg) >= 135.0:
            return "Turn around."
        return "Turn right." if diff_deg > 0 else "Turn left."

    def _segment_bearing_at(self, progress_m):
        """Return bearing of the local route polyline sub-segment at progress_m along the route."""
        proj = getattr(self, "route_line_proj", None)
        if proj is not None and len(getattr(proj, "coords", [])) >= 2 and getattr(proj, "seg_cum_m", None):
            coords = proj.coords
            cum_m = proj.seg_cum_m
            for idx in range(len(coords) - 1):
                if progress_m <= cum_m[idx + 1] + 0.5 and cum_m[idx + 1] > cum_m[idx] + 1e-3:
                    return bearing_deg(coords[idx][0], coords[idx][1], coords[idx + 1][0], coords[idx + 1][1])
            for idx in range(len(coords) - 2, -1, -1):
                if cum_m[idx + 1] > cum_m[idx] + 1e-3:
                    return bearing_deg(coords[idx][0], coords[idx][1], coords[idx + 1][0], coords[idx + 1][1])

        segments = (self.route_details or {}).get("segments") or []
        if not segments:
            return None
        cum = 0.0
        for seg in segments:
            cum += float(seg.get("length_m", 0.0))
            if progress_m <= cum + 1.0:
                return float(seg.get("bearing", seg.get("entry_bearing", 0.0)))
        last_seg = segments[-1]
        return float(last_seg.get("bearing", last_seg.get("entry_bearing", 0.0)))

    def _build_turn_events(self, route_details, dest=None):
        segments = route_details.get("segments", [])
        events = build_turn_events_from_segments(
            segments,
            min_turn_deg=self.MIN_TURN_ANGLE_DEG,
            min_turn_gap_m=self.MIN_TURN_MERGE_GAP_M,
        )
        if self.route_line_proj is not None and events:
            exclude = []
            if dest and dest.get("spoken_name"):
                exclude.append(dest["spoken_name"])
            for ev in events:
                lm = find_turn_landmark(
                    ev.get("lat"),
                    ev.get("lon"),
                    ev.get("dist_m", 0.0),
                    self.route_line_proj,
                    self._callout_places,
                    exclude_names=exclude,
                    max_dist_m=self.LANDMARK_TURN_RADIUS_M,
                )
                if lm is not None:
                    ev["landmark_ref"] = lm["landmark_ref"]
        return events

    def get_beacon_target(self, lat=None, lon=None):
        """
        Return upcoming route waypoint {'lat', 'lon', 'dist_to_turn_m'} for the stereo audio beacon,
        or None if navigation is inactive.
        """
        if not self.active or not self.route_details or self.route_line_proj is None:
            return None
        coords = self.route_line_proj.coords
        cum_m = self.route_line_proj.seg_cum_m
        if not coords:
            return None
        if lat is None or lon is None:
            if self.anchor_pos is None:
                return None
            lat, lon = self.anchor_pos
        _xt, prog_m = self.route_line_proj.project(float(lat), float(lon))

        wp_lat, wp_lon = coords[-1]
        for idx, pt in enumerate(coords):
            if idx < len(cum_m) and cum_m[idx] >= prog_m + 6.0:
                wp_lat, wp_lon = pt[0], pt[1]
                break
        if len(coords) >= 2 and haversine_m(float(lat), float(lon), float(wp_lat), float(wp_lon)) < 2.0:
            wp_lat = float(self.route_details.get("target_lat", wp_lat))
            wp_lon = float(self.route_details.get("target_lon", wp_lon))

        next_ev = self.turn_events[self.next_turn_idx] if self.next_turn_idx < len(self.turn_events) else None
        dist_to_turn_m = max(0.0, float(next_ev["dist_m"]) - prog_m) if next_ev is not None else None
        return {
            "lat": float(wp_lat),
            "lon": float(wp_lon),
            "dist_to_turn_m": dist_to_turn_m,
        }

    def _plan_recorded_route(self, lat, lon, dest):
        """Return route_details following a recorded route near (lat, lon) to dest, or None."""
        store = self.recorded_routes
        if store is None or not self.use_recorded_routes or len(store) == 0:
            return None
        try:
            return store.plan(lat, lon, dest, step_length=self.step_length)
        except Exception as exc:  # never let a bad route file block map navigation
            print(f"[Recorded Routes] Planning failed, using the map instead: {exc}")
            return None

    def _route_landmark_places(self, details):
        """Callout/turn-landmark places for the active route: campus places + recorded landmarks."""
        places = list(self._base_callout_places)
        if not details or not details.get("recorded_route") or self.recorded_routes is None:
            return places
        seen = {str(p.get("spoken_name") or "").lower() for p in places}
        for lm in self.recorded_routes.landmarks_for(details):
            name = " ".join(str(lm.get("name") or "").split())
            if not name or name.lower() in seen:
                continue
            seen.add(name.lower())
            places.append({
                "spoken_name": name,
                "landmark_ref": format_landmark_ref(name),
                "lat": float(lm["lat"]),
                "lon": float(lm["lon"]),
            })
        return places

    def _plan_route(self, lat, lon, dest):
        details = self._plan_recorded_route(lat, lon, dest)
        if details is not None:
            print(
                f"[Nav] Following recorded route {details['recorded_route']} "
                f"(joined {details['join_distance_m']:.0f} m from the path, {details['road_distance_m']:.0f} m to go)"
            )
        else:
            details = self.ro.calculate_route_details(
                lat,
                lon,
                dest["osm_name"],
                step_length=self.step_length,
                target_coords=(dest["lat"], dest["lon"]),
                spoken_name=dest["spoken_name"],
                user_heading=self.current_heading,
                is_water=dest.get("is_water", False),
            )
        if details is None:
            return False

        self.active_recorded_route = details.get("recorded_route")
        self._callout_places = self._route_landmark_places(details)
        self.route_details = details
        poly_pts = details.get("polyline_coords") or [
            (details["network_end_lat"], details["network_end_lon"])
        ]
        self.route_line_proj = PolylineProjector(poly_pts)
        self.total_road_m = (
            float(self.route_line_proj.seg_cum_m[-1])
            if len(poly_pts) >= 2 and getattr(self.route_line_proj, "seg_cum_m", None)
            else float(details["road_distance_m"])
        )
        self.turn_events = self._build_turn_events(details, dest=dest)
        self.next_turn_idx = 0
        self.last_straight_m = 0.0
        self.last_leg_spoken = False
        self.water_early_warn_spoken = False
        self.off_route_streak = 0
        self.awaiting_turn_alignment = None
        self.heading_drift_since = None
        return True

    def start_route(self, dest, loc, now=None, heading=None):
        """Start campus turn-by-turn navigation to resolved destination (queues pending_route up to 60 s if no GPS)."""
        now_ts = time.time() if now is None else float(now)
        best_loc = self.ro.select_best_recent_fix(loc, for_start=True) if hasattr(self.ro, "select_best_recent_fix") else loc
        try:
            valid, err = self.ro.validate_gps_fix(best_loc, for_start=True)
        except TypeError:
            valid, err = self.ro.validate_gps_fix(best_loc)
        if not valid:
            self.pending_route = {
                "dest": dest,
                "requested_at": now_ts,
                "expires_at": now_ts + self.PENDING_ROUTE_TIMEOUT_SEC,
            }
            self.logger.log("instruction", "Waiting for GPS.", loc=loc)
            return False, ["Waiting for GPS."]

        self.pending_route = None
        fix, _age = self._extract_fix(best_loc)
        lat = float(fix["lat"])
        lon = float(fix["lon"])
        if not self.ro.is_inside_start_geofence(lat, lon):
            msg = (
                self.ro.format_outside_geofence_message(lat, lon)
                if hasattr(self.ro, "format_outside_geofence_message")
                else "Navigation is only available inside Siddaganga Mutt."
            )
            self.logger.log("instruction", msg, loc=best_loc)
            return False, [msg]

        self._update_heading(fix=fix, explicit_heading=heading)

        if not self._plan_route(lat, lon, dest):
            return False, ["I don't know that place."]

        self.active = True
        self.ro.nav_active = True
        self.ro.outside_streak = 0
        self.ro._last_checked_fix_key = (fix.get("received_at"), fix.get("phone_time"))
        self.current_dest = dest
        self.anchor_pos = (lat, lon)
        self.anchor_time = now_ts
        self.stationary_repeated = False
        self.pending_repeat_after_hazard = False
        self._last_fix_key = (fix.get("received_at"), fix.get("phone_time"))
        self.last_recalc_time = -999.0
        self.recalc_timestamps = []

        total_m = self.total_road_m + float(self.route_details["last_leg_m"])
        total_steps = quantize_nav_steps(max(1, int(round(total_m / self.step_length))))
        total_unit = "step" if total_steps == 1 else "steps"
        start_msg = f"{dest['spoken_name']}. {total_steps} {total_unit}. Starting."

        first_leg_m = self.turn_events[0]["dist_m"] if self.turn_events else total_m
        first_leg_steps = quantize_nav_steps(max(1, int(round(first_leg_m / self.step_length))))
        leg_unit = "step" if first_leg_steps == 1 else "steps"
        walk_target = "to the next turn" if self.turn_events else f"to {dest['spoken_name']}"
        walk_msg = f"Walk straight, {first_leg_steps} {leg_unit} {walk_target}."

        segments = self.route_details.get("segments") or []
        first_seg_brg = float(segments[0]["entry_bearing"]) if segments else None

        msgs = [start_msg]
        if self.current_heading is not None and first_seg_brg is not None:
            diff = signed_angle_diff_deg(first_seg_brg, self.current_heading)
            if abs(diff) <= self.HEADING_ALIGN_TOLERANCE_DEG:
                self.awaiting_start_orientation = False
                self.pending_start_walk_msg = None
                self.last_instruction = walk_msg
                self.pending_instruction = walk_msg
                msgs.append(walk_msg)
            else:
                orient_msg = self._orientation_cue_for_diff(diff)
                self.awaiting_start_orientation = True
                self.pending_start_walk_msg = walk_msg
                self.last_orientation_prompt_time = now_ts
                self.last_instruction = orient_msg
                self.pending_instruction = orient_msg
                msgs.append(orient_msg)
        else:
            self.awaiting_start_orientation = False
            self.pending_start_walk_msg = None
            self.last_instruction = walk_msg
            self.pending_instruction = walk_msg
            msgs.append(walk_msg)

        self.last_nav_speak_time = now_ts
        for m in msgs:
            self.logger.log("instruction", m, loc=best_loc)
        return True, msgs

    def stop(self):
        self.active = False
        self.ro.stop_navigation()
        self.current_dest = None
        self.route_details = None
        self.route_line_proj = None
        self.turn_events = []
        self.pending_repeat_after_hazard = False
        self.pending_disambiguation = None
        self.pending_confirmation = None
        self.pending_route = None
        self.awaiting_start_orientation = False
        self.pending_start_walk_msg = None
        self.awaiting_turn_alignment = None
        self.heading_drift_since = None
        self.last_recalc_time = -999.0
        self.recalc_timestamps = []
        self.announced_callouts = set()
        self.active_recorded_route = None
        self._callout_places = list(self._base_callout_places)
        self.last_callout_time = -999.0

    def _begin_route_or_confirm(self, match, loc, now, heard_text, voice_confidence, is_exact, heading=None):
        """
        Enforce confirmation rules before starting a route:
          - Kalyani (is_water=True) ALWAYS asks for yes/no confirmation regardless of confidence.
          - Exact match AND voice confidence >= 0.8 (or non-voice text None) starts immediately.
          - Otherwise ask "Did you mean <place>? Say yes or no."
        """
        is_water = bool(match.get("is_water"))
        conf_ok = (voice_confidence is None) or (float(voice_confidence) >= VOICE_CONFIDENCE_THRESHOLD)
        if is_water or (not is_exact) or (not conf_ok):
            self.pending_confirmation = {
                "dest": match,
                "heard_text": heard_text,
                "best_guess": match["spoken_name"],
                "confidence": voice_confidence,
            }
            msg = f"Did you mean {match['spoken_name']}? Say yes or no."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]
        _ok, msgs = self.start_route(match, loc, now=now, heading=heading)
        return True, msgs

    def handle_command(
        self,
        text,
        loc=None,
        now=None,
        voice_confidence=None,
        heading=None,
        force_confirm=False,
        heard_text=None,
    ):
        """
        Parse local navigation voice/text command before Gemini.
        Returns (handled: bool, spoken_messages: list[str]).
        """
        q = " ".join(str(text).lower().strip().split())
        if not q:
            return False, []

        fix_hdr, _ = self._extract_fix(loc)
        self._update_heading(fix=fix_hdr, explicit_heading=heading)

        # -1. Pending Yes/No confirmation ("Did you mean <place>? Say yes or no." / "Take you to <place>? Say yes or no.")
        if self.pending_confirmation is not None:
            conf_ctx = self.pending_confirmation
            dest = conf_ctx.get("dest")
            cmd_text = conf_ctx.get("command_text")
            clean_ans = q.strip(".?! ")
            if clean_ans in YES_CONFIRM_WORDS or re.search(r"\b(yes|yeah|yep|confirm|correct)\b", clean_ans):
                self.pending_confirmation = None
                self.logger.log("command", text, loc=loc)
                log_unmatched_command(
                    conf_ctx["heard_text"],
                    best_guess=conf_ctx["best_guess"],
                    confidence=conf_ctx["confidence"],
                    yes_no="yes",
                    log_path=self.unmatched_log_path,
                )
                if cmd_text:
                    return self.handle_command(
                        cmd_text,
                        loc=loc,
                        now=now,
                        voice_confidence=1.0,
                        heading=heading,
                    )
                _ok, msgs = self.start_route(dest, loc, now=now, heading=heading)
                return True, msgs
            if clean_ans in NO_CONFIRM_WORDS or re.search(r"\b(no|nope|cancel|wrong)\b", clean_ans):
                self.pending_confirmation = None
                self.logger.log("command", text, loc=loc)
                log_unmatched_command(
                    conf_ctx["heard_text"],
                    best_guess=conf_ctx["best_guess"],
                    confidence=conf_ctx["confidence"],
                    yes_no="no",
                    log_path=self.unmatched_log_path,
                )
                msg = "Say the command again." if cmd_text else "Say the place name again."
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            if re.search(r"\b(take\s+me\s+to|go\s+to|navigate\s+to|guide\s+me\s+to|stop\s+navigation|list\s+places|where\s+am\s+i|how\s+far)\b", q):
                self.pending_confirmation = None
            else:
                log_unmatched_command(
                    conf_ctx["heard_text"],
                    best_guess=conf_ctx["best_guess"],
                    confidence=conf_ctx["confidence"],
                    yes_no=clean_ans,
                    log_path=self.unmatched_log_path,
                )
                msg = conf_ctx.get("prompt") or f"Did you mean {dest['spoken_name']}? Say yes or no."
                return True, [msg]

        if force_confirm:
            # Uncertain voice near-match. If it is a navigation command, confirm the PLACE by its real
            # name ("Did you mean Kalyani?", a cached phrase) - never the raw soundalike alias
            # ("go to giuliani"), which is meaningless to the user and is spoken by the robotic voice.
            confirm_dest = None
            nav_q = re.search(r"\b(take\s+me\s+to|go\s+to|navigate\s+to|guide\s+me\s+to)\s+(the\s+)?(.+)", q)
            if nav_q:
                c_status, c_match, _c_meta = match_destination_detailed(nav_q.group(3).strip(".?! "), self.destinations)
                if c_status == "match" and c_match is not None:
                    confirm_dest = c_match
            if confirm_dest is not None:
                prompt = f"Did you mean {confirm_dest['spoken_name']}? Say yes or no."
                self.pending_confirmation = {
                    "dest": confirm_dest,
                    "heard_text": heard_text or q,
                    "best_guess": confirm_dest["spoken_name"],
                    "confidence": voice_confidence,
                    "prompt": prompt,
                }
                self.logger.log("instruction", prompt, loc=loc)
                return True, [prompt]
            prompt_phrase = q
            self.pending_confirmation = {
                "dest": None,
                "command_text": q,
                "heard_text": heard_text or q,
                "best_guess": prompt_phrase,
                "confidence": voice_confidence,
                "prompt": f"Did you mean {prompt_phrase}? Say yes or no.",
            }
            msg = self.pending_confirmation["prompt"]
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 0. Disambiguation reply ("Did you mean A or B?")
        if self.pending_disambiguation is not None:
            cand_a, cand_b = self.pending_disambiguation
            self.pending_disambiguation = None
            status, match, _meta = match_destination_detailed(q, [cand_a, cand_b], threshold=70.0, ambiguity_margin=5.0)
            if status == "match" and match is not None:
                self.logger.log("command", text, loc=loc)
                if match.get("is_water") or (voice_confidence is not None and float(voice_confidence) < VOICE_CONFIDENCE_THRESHOLD):
                    return self._begin_route_or_confirm(match, loc, now, text, voice_confidence, True, heading=heading)
                _ok, msgs = self.start_route(match, loc, now=now, heading=heading)
                return True, msgs
            if "first" in q:
                self.logger.log("command", text, loc=loc)
                _ok, msgs = self.start_route(cand_a, loc, now=now, heading=heading)
                return True, msgs
            if "second" in q:
                self.logger.log("command", text, loc=loc)
                _ok, msgs = self.start_route(cand_b, loc, now=now, heading=heading)
                return True, msgs

        # 1. Stop navigation
        if re.search(r"\bstop\s+navigation\b", q):
            self.logger.log("command", text, loc=loc)
            self.stop()
            msg = "Navigation stopped."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 1b. Soundscape toggles: audio beacon & callouts
        if re.search(r"\bbeacon\s+(on|off)\b", q):
            turn_on = q.endswith("on") or "beacon on" in q
            self.beacon_enabled = bool(turn_on)
            msg = "Audio beacon on." if self.beacon_enabled else "Audio beacon off."
            self.logger.log("command", text, loc=loc)
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        if re.search(r"\bcallouts\s+(on|off)\b", q):
            turn_on = q.endswith("on") or "callouts on" in q
            self.callouts_enabled = bool(turn_on)
            msg = "Callouts on." if self.callouts_enabled else "Callouts off."
            self.logger.log("command", text, loc=loc)
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 2. Repeat last instruction (never repeat "Starting.")
        if re.search(r"\brepeat(\s+(that|the\s+instruction|last\s+instruction|instruction|please))?\b", q):
            self.logger.log("command", text, loc=loc)
            if self.active and self.last_instruction:
                rep = self.last_instruction
                if self.current_dest and not rep.startswith(self.current_dest["spoken_name"]):
                    if self.last_straight_m == 0.0 and self.next_turn_idx == 0:
                        rep = f"{self.current_dest['spoken_name']}. {rep}"
                msg = rep
            else:
                msg = "No active navigation."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 3. List places
        if re.search(r"\blist\s+places\b", q):
            self.logger.log("command", text, loc=loc)
            names = ", ".join(d["spoken_name"] for d in self.destinations)
            msg = f"Campus destinations are: {names}."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 4. Where am I (clock direction + quantized steps; answers clearly even without GPS)
        if re.search(r"\bwhere\s+am\s+i\b", q):
            self.logger.log("command", text, loc=loc)
            valid, _err = self.ro.validate_gps_fix(loc)
            if not valid:
                msg = "GPS not connected, I can't tell where you are yet."
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            fix, _age = self._extract_fix(loc)
            lat, lon = float(fix["lat"]), float(fix["lon"])
            nearest = min(
                self.destinations,
                key=lambda d: haversine_m(lat, lon, d["lat"], d["lon"]),
            )
            dist_m = haversine_m(lat, lon, nearest["lat"], nearest["lon"])
            raw_steps = int(round(dist_m / self.step_length))
            steps = 0 if raw_steps == 0 else quantize_nav_steps(raw_steps)
            step_word = "step" if steps == 1 else "steps"
            if self.current_heading is not None:
                brg = bearing_deg(lat, lon, nearest["lat"], nearest["lon"])
                clk = bearing_to_clock(self.current_heading, brg)
                msg = f"{nearest['spoken_name']} is at {clk} o'clock, {steps} {step_word} from you."
            else:
                msg = f"You are {steps} {step_word} from {nearest['spoken_name']}."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 4b. How far (clock direction + quantized remaining steps along active route; answers clearly without GPS)
        if re.search(r"\bhow\s+far\b", q):
            self.logger.log("command", text, loc=loc)
            valid, _err = self.ro.validate_gps_fix(loc)
            if not valid:
                msg = "GPS not connected, I can't tell where you are yet."
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            if not self.active or not self.current_dest or not self.route_details:
                msg = "No active navigation."
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            rem_total_m = self.total_road_m + float(self.route_details.get("last_leg_m", 0.0))
            dest_lat = float(self.route_details.get("target_lat", self.current_dest["lat"]))
            dest_lon = float(self.route_details.get("target_lon", self.current_dest["lon"]))
            target_brg = None
            if self.route_line_proj is not None:
                fix, _age = self._extract_fix(loc)
                f_lat, f_lon = float(fix["lat"]), float(fix["lon"])
                _xt, prog_m = self.route_line_proj.project(f_lat, f_lon)
                rem_total_m = max(0.0, self.total_road_m - prog_m) + float(self.route_details.get("last_leg_m", 0.0))
                target_brg = bearing_deg(f_lat, f_lon, dest_lat, dest_lon)
            rem_steps = quantize_nav_steps(max(1, int(round(rem_total_m / self.step_length))))
            step_word = "step" if rem_steps == 1 else "steps"
            if self.current_heading is not None and target_brg is not None:
                clk = bearing_to_clock(self.current_heading, target_brg)
                msg = f"{self.current_dest['spoken_name']} is at {clk} o'clock, {rem_steps} {step_word}."
            else:
                msg = f"{rem_steps} {step_word} to {self.current_dest['spoken_name']}."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 5. Explicit destination navigation commands only (do not hijack "find ..." or general questions)
        nav_match = re.search(
            r"\b(take\s+me\s+to|go\s+to|navigate\s+to|guide\s+me\s+to)\s+(the\s+)?(.+)",
            q,
        )
        if nav_match:
            self.logger.log("command", text, loc=loc)
            query_place = nav_match.group(3).strip(".?! ")
            status, match, meta = match_destination_detailed(query_place, self.destinations)
            if status == "none":
                log_unmatched_command(
                    text,
                    best_guess=meta.get("best_guess", ""),
                    confidence=voice_confidence,
                    yes_no="",
                    log_path=self.unmatched_log_path,
                )
                msg = "I don't know that place."
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            if status == "ambiguous":
                cand_a, cand_b = match
                self.pending_disambiguation = (cand_a, cand_b)
                msg = f"Did you mean {cand_a['spoken_name']} or {cand_b['spoken_name']}?"
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]

            return self._begin_route_or_confirm(match, loc, now, text, voice_confidence, meta.get("exact", False), heading=heading)

        # 6. Bare place name/alias ("high school", "library"): treat as 'take me to <place>' and confirm
        q_clean = re.sub(r"^(the|a|an)\s+", "", q.strip(".?! ")).strip()
        q_words = q_clean.split()
        _non_place_starters = {"what", "who", "when", "where", "why", "how", "is", "are", "tell", "hello", "hi", "can", "could", "check"}
        if 1 <= len(q_words) <= 5 and q_words[0] not in _non_place_starters:
            status, match, _meta = match_destination_detailed(q_clean, self.destinations, threshold=85.0)
            if status == "ambiguous":
                cand_a, cand_b = match
                self.pending_disambiguation = (cand_a, cand_b)
                msg = f"Did you mean {cand_a['spoken_name']} or {cand_b['spoken_name']}?"
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            if status == "match" and match is not None:
                self.logger.log("command", text, loc=loc)
                msg = f"Take you to {match['spoken_name']}? Say yes or no."
                self.pending_confirmation = {
                    "dest": match,
                    "heard_text": text,
                    "best_guess": match["spoken_name"],
                    "confidence": voice_confidence,
                    "prompt": msg,
                }
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]

        return False, []

    def on_hazard_spoken(self, hazard_text, loc=None):
        """Log a spoken hazard and mark active navigation to repeat pending instruction afterwards."""
        self.logger.log("hazard", hazard_text, loc=loc)
        if self.active and (self.pending_instruction or self.last_instruction):
            self.pending_repeat_after_hazard = True

    def update(self, loc, now=None, hazard_active=False, heading=None):
        """
        Advance turn-by-turn navigation on incoming GPS state, or auto-start a pending route
        when the first valid GPS fix arrives (timing out after 60 s).
        Returns list of (event_type, spoken_text, allow_network) tuples to speak.
        """
        now_ts = time.time() if now is None else float(now)

        if not self.active and self.pending_route is not None:
            pending = self.pending_route
            if now_ts >= float(pending["expires_at"]):
                self.pending_route = None
                msg = "GPS signal too weak. Move to open sky and try again."
                self.logger.log("instruction", msg, loc=loc)
                return [("instruction", msg, False)]

            best_loc = self.ro.select_best_recent_fix(loc, for_start=True) if hasattr(self.ro, "select_best_recent_fix") else loc
            try:
                valid_start, _err = self.ro.validate_gps_fix(best_loc, for_start=True)
            except TypeError:
                valid_start, _err = self.ro.validate_gps_fix(best_loc)
            if valid_start:
                dest = pending["dest"]
                self.pending_route = None
                _ok, msgs = self.start_route(dest, best_loc, now=now_ts, heading=heading)
                self.pending_route = None
                return [("start", m, False) for m in msgs]
            return []

        if not self.active or self.current_dest is None:
            return []

        best_loc = self.ro.select_best_recent_fix(loc, for_start=False) if hasattr(self.ro, "select_best_recent_fix") else loc

        # 1. Campus geofence hysteresis check
        stop_msg = self.ro.check_navigation_geofence(best_loc)
        if stop_msg:
            self.stop()
            self.logger.log("instruction", stop_msg, loc=best_loc)
            return [("instruction", stop_msg, True)]

        try:
            valid, _err = self.ro.validate_gps_fix(best_loc, for_start=False)
        except TypeError:
            valid, _err = self.ro.validate_gps_fix(best_loc)
        if not valid:
            return []

        fix, _age = self._extract_fix(best_loc)
        lat = float(fix["lat"])
        lon = float(fix["lon"])
        fix_key = (fix.get("received_at"), fix.get("phone_time"))
        is_new_fix = (fix_key == (None, None)) or (fix_key != self._last_fix_key)
        self._last_fix_key = fix_key

        # 2. Heading update (compass preferred, else GPS bearing when speed > 0.7 m/s)
        self._update_heading(fix=fix, explicit_heading=heading)

        # 3. Stationary tracking (repeat current instruction once after 20s without movement)
        if self.anchor_pos is None:
            self.anchor_pos = (lat, lon)
            self.anchor_time = now_ts
            self.stationary_repeated = False
        else:
            moved_m = haversine_m(self.anchor_pos[0], self.anchor_pos[1], lat, lon)
            if moved_m >= self.STATIONARY_MOVE_THRESHOLD_M:
                self.anchor_pos = (lat, lon)
                self.anchor_time = now_ts
                self.stationary_repeated = False

        # 4. Arrival / water caution check (water features use separate water_caution_radius_m)
        is_water = bool(self.current_dest.get("is_water"))
        dest_lat = float((self.route_details or {}).get("target_lat", self.current_dest["lat"]))
        dest_lon = float((self.route_details or {}).get("target_lon", self.current_dest["lon"]))
        dist_to_dest_m = haversine_m(lat, lon, dest_lat, dest_lon)
        stop_radius_m = self.water_caution_radius_m if is_water else self.arrival_radius_m
        if dist_to_dest_m <= stop_radius_m:
            if is_water:
                arr_msg = f"You are near {self.current_dest['spoken_name']}. Caution: water tank ahead. Stop here."
                self.logger.log("arrival", arr_msg, loc=loc)
                self.stop()
                return [("arrival", arr_msg, True)]
            # For buildings, ensure end-of-road entrance guidance speaks before stopping cleanly.
            if self.last_leg_spoken or float((self.route_details or {}).get("last_leg_m", 0.0)) > self.arrival_radius_m:
                arr_msg = f"You have arrived at {self.current_dest['spoken_name']}."
                self.logger.log("arrival", arr_msg, loc=loc)
                self.stop()
                return [("arrival", arr_msg, True)]

        # Wait if hazard speech/alert is active; hazard always comes first
        if hazard_active:
            return []

        # 5. Route projection & off-route check (> 15 m for 3 consecutive fixes, max once per 10 s, stop after 3 in 60 s)
        cross_track_m, progress_m = self.route_line_proj.project(lat, lon)

        if is_new_fix:
            if cross_track_m > self.OFF_ROUTE_DIST_M:
                if (now_ts - self.last_recalc_time) >= self.RECALC_COOLDOWN_SEC:
                    self.off_route_streak += 1
                    if self.off_route_streak >= self.OFF_ROUTE_CONSECUTIVE:
                        self.off_route_streak = 0
                        self.recalc_timestamps = [
                            t for t in self.recalc_timestamps if (now_ts - t) <= self.RECALC_WINDOW_SEC
                        ]
                        if len(self.recalc_timestamps) >= self.MAX_RECALCS_IN_WINDOW:
                            self.logger.log("instruction", self.NO_PATH_MSG, loc=loc)
                            self.stop()
                            return [("instruction", self.NO_PATH_MSG, False)]
                        planned = self._plan_route(lat, lon, self.current_dest)
                        self.last_recalc_time = now_ts
                        self.recalc_timestamps.append(now_ts)
                        if not planned:
                            self.logger.log("instruction", self.NO_PATH_MSG, loc=loc)
                            self.stop()
                            return [("instruction", self.NO_PATH_MSG, False)]
                        self.awaiting_start_orientation = False
                        self.pending_start_walk_msg = None
                        self.anchor_pos = (lat, lon)
                        self.anchor_time = now_ts
                        self.stationary_repeated = False
                        recalc_msg = "Recalculating."
                        self.last_nav_speak_time = now_ts
                        self.logger.log("recalculating", recalc_msg, loc=loc)
                        if self.pending_repeat_after_hazard:
                            self.pending_repeat_after_hazard = False
                        return [("recalculating", recalc_msg, True)]
            else:
                self.off_route_streak = 0

        # 5b. Start orientation check (wait until aligned within +-20 deg before starting straight cues)
        if self.awaiting_start_orientation:
            segments = (self.route_details or {}).get("segments") or []
            first_seg_brg = float(segments[0]["entry_bearing"]) if segments else None
            if progress_m > 12.0 or first_seg_brg is None:
                self.awaiting_start_orientation = False
                self.pending_start_walk_msg = None
            elif self.current_heading is not None:
                diff = signed_angle_diff_deg(first_seg_brg, self.current_heading)
                if abs(diff) <= self.HEADING_ALIGN_TOLERANCE_DEG:
                    self.awaiting_start_orientation = False
                    walk_msg = self.pending_start_walk_msg or "Walk straight."
                    self.pending_start_walk_msg = None
                    self.anchor_pos = (lat, lon)
                    self.anchor_time = now_ts
                    self.stationary_repeated = False
                    self.last_instruction = walk_msg
                    self.pending_instruction = walk_msg
                    self.last_nav_speak_time = now_ts
                    self.logger.log("instruction", walk_msg, loc=loc)
                    return [("align_beep", "", False), ("instruction", walk_msg, True)]
                if (
                    is_new_fix
                    and (now_ts - self.last_orientation_prompt_time) >= self.ORIENTATION_REPROMPT_SEC
                    and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
                ):
                    keep_msg = "Keep turning right." if diff > 0 else "Keep turning left."
                    self.last_orientation_prompt_time = now_ts
                    self.last_nav_speak_time = now_ts
                    self.last_instruction = keep_msg
                    self.logger.log("instruction", keep_msg, loc=loc)
                    return [("instruction", keep_msg, True)]
                return []
            else:
                return []

        # 6. Repeat pending instruction after a hazard interrupted navigation
        if self.pending_repeat_after_hazard and self.pending_instruction:
            msg = self.pending_instruction
            self.pending_repeat_after_hazard = False
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", msg, loc=loc)
            return [("instruction", msg, True)]

        # 7. Advance passed turns
        while self.next_turn_idx < len(self.turn_events):
            ev = self.turn_events[self.next_turn_idx]
            if progress_m > ev["dist_m"] + 3.0:
                self.next_turn_idx += 1
                self.last_straight_m = progress_m
            else:
                break

        remaining_road_m = max(0.0, self.total_road_m - progress_m)

        # 8. End of road / water caution zone & early water warning (< 40 m)
        end_trigger_m = self.water_caution_radius_m if is_water else self.arrival_radius_m
        if remaining_road_m <= end_trigger_m and not self.last_leg_spoken:
            if is_water:
                leg_msg = f"You are near {self.current_dest['spoken_name']}. Caution: water tank ahead. Stop here."
                self.last_leg_spoken = True
                self.last_instruction = leg_msg
                self.pending_instruction = leg_msg
                self.last_nav_speak_time = now_ts
                self.logger.log("arrival", leg_msg, loc=loc)
                self.stop()
                return [("arrival", leg_msg, True)]

            end_lat = self.route_details["network_end_lat"]
            end_lon = self.route_details["network_end_lon"]
            leg_m = haversine_m(end_lat, end_lon, dest_lat, dest_lon)
            if leg_m < 0.5:
                leg_msg = f"{self.current_dest['spoken_name']} entrance is right in front of you."
            else:
                heading_ref = (
                    self.current_heading
                    if self.current_heading is not None
                    else self.route_details["segments"][-1]["exit_bearing"]
                )
                leg_brg = bearing_deg(end_lat, end_lon, dest_lat, dest_lon)
                rel_dir = get_relative_direction(heading_ref, leg_brg)
                leg_steps = quantize_nav_steps(max(1, int(round(leg_m / self.step_length))))
                step_word = "step" if leg_steps == 1 else "steps"
                leg_msg = f"{self.current_dest['spoken_name']} entrance, {leg_steps} {step_word} {rel_dir}."

            self.last_leg_spoken = True
            self.last_instruction = leg_msg
            self.pending_instruction = leg_msg
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", leg_msg, loc=loc)
            return [("instruction", leg_msg, True)]

        if (
            is_water
            and not self.water_early_warn_spoken
            and remaining_road_m < self.WATER_EARLY_WARN_DIST_M
        ):
            self.water_early_warn_spoken = True
            warn_msg = self.WATER_EARLY_WARN_MSG
            self.last_instruction = warn_msg
            self.pending_instruction = warn_msg
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", warn_msg, loc=loc)
            return [("instruction", warn_msg, True)]

        # 8b. Pending turn alignment check (beep once aligned within +-20 deg of post-turn street)
        if self.awaiting_turn_alignment is not None:
            if now_ts >= float(self.awaiting_turn_alignment["expires_at"]):
                self.awaiting_turn_alignment = None
            elif self.current_heading is not None:
                t_diff = signed_angle_diff_deg(self.awaiting_turn_alignment["target_bearing"], self.current_heading)
                if abs(t_diff) <= self.HEADING_ALIGN_TOLERANCE_DEG:
                    self.awaiting_turn_alignment = None
                    return [("align_beep", "", False)]

        # 9. Next upcoming turn node ("In N steps, turn right, 3 o'clock." and "Turn ... now.")
        next_ev = self.turn_events[self.next_turn_idx] if self.next_turn_idx < len(self.turn_events) else None
        if next_ev is not None:
            dist_to_turn_m = next_ev["dist_m"] - progress_m
            steps_to_turn = dist_to_turn_m / self.step_length

            if -2.0 <= steps_to_turn <= self.now_turn_max_steps and not next_ev["warned_now"]:
                next_ev["warned_now"] = True
                next_ev["warned_20"] = True
                msg = f"{next_ev['action_cap']} now."
                self.last_instruction = msg
                self.pending_instruction = msg
                self.last_nav_speak_time = now_ts
                self.logger.log("instruction", msg, loc=loc)
                out_evs = [("instruction", msg, True)]
                if self.current_heading is not None:
                    t_diff = signed_angle_diff_deg(next_ev["target_bearing"], self.current_heading)
                    if abs(t_diff) <= self.HEADING_ALIGN_TOLERANCE_DEG:
                        out_evs.append(("align_beep", "", False))
                    else:
                        self.awaiting_turn_alignment = {
                            "target_bearing": next_ev["target_bearing"],
                            "expires_at": now_ts + 12.0,
                        }
                return out_evs

            if (
                self.PRE_TURN_MIN_STEPS < steps_to_turn <= self.PRE_TURN_MAX_STEPS
                and not next_ev["warned_20"]
                and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
            ):
                next_ev["warned_20"] = True
                display_steps = quantize_nav_steps(max(1, int(round(steps_to_turn))))
                step_word = "step" if display_steps == 1 else "steps"
                heading_ref = (
                    self.current_heading
                    if self.current_heading is not None
                    else next_ev["entry_bearing"]
                )
                clock_hr = bearing_to_clock(heading_ref, next_ev["target_bearing"])
                lm_ref = next_ev.get("landmark_ref")
                if lm_ref:
                    msg = f"In {display_steps} {step_word}, {next_ev['action']} after {lm_ref}, {clock_hr} o'clock."
                else:
                    msg = f"In {display_steps} {step_word}, {next_ev['action']}, {clock_hr} o'clock."
                self.last_instruction = msg
                self.pending_instruction = msg
                self.last_nav_speak_time = now_ts
                self.logger.log("instruction", msg, loc=loc)
                return [("instruction", msg, True)]

        # 9b. Heading drift (> 30 deg from segment bearing for 3 s -> "Bear left." / "Bear right.")
        if (
            self.awaiting_turn_alignment is None
            and self.current_heading is not None
            and (next_ev is None or (next_ev["dist_m"] - progress_m) > 6.0)
        ):
            seg_brg = self._segment_bearing_at(progress_m)
            if seg_brg is not None:
                drift_deg = signed_angle_diff_deg(seg_brg, self.current_heading)
                if abs(drift_deg) > self.HEADING_DRIFT_THRESHOLD_DEG:
                    if self.heading_drift_since is None:
                        self.heading_drift_since = now_ts
                    elif (
                        (now_ts - self.heading_drift_since) >= self.HEADING_DRIFT_HOLD_SEC
                        and (now_ts - self.last_drift_cue_time) >= self.HEADING_DRIFT_COOLDOWN_SEC
                        and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
                    ):
                        bear_msg = "Bear right." if drift_deg > 0 else "Bear left."
                        self.last_drift_cue_time = now_ts
                        self.last_nav_speak_time = now_ts
                        self.heading_drift_since = now_ts
                        self.logger.log("instruction", bear_msg, loc=loc)
                        return [("instruction", bear_msg, True)]
                else:
                    self.heading_drift_since = None

        # 10. Straight stretch periodic cue every 40 steps
        dist_since_straight = progress_m - self.last_straight_m
        next_turn_far = (next_ev is None) or ((next_ev["dist_m"] - progress_m) / self.step_length > self.PRE_TURN_MAX_STEPS)
        if (
            next_turn_far
            and dist_since_straight >= self.STRAIGHT_INTERVAL_STEPS * self.step_length
            and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
        ):
            self.last_straight_m = progress_m
            rem_total_m = remaining_road_m + float(self.route_details["last_leg_m"])
            rem_steps = quantize_nav_steps(max(1, int(round(rem_total_m / self.step_length))))
            step_word = "step" if rem_steps == 1 else "steps"
            msg = f"Continue straight. {rem_steps} {step_word} to {self.current_dest['spoken_name']}."
            self.last_instruction = msg
            self.pending_instruction = msg
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", msg, loc=loc)
            return [("instruction", msg, True)]

        # 10b. Place callouts within 20 m (once each, <= 1 per 15 s, never during turn window)
        in_turn_window = (
            next_ev is not None
            and (-2.0 <= ((next_ev["dist_m"] - progress_m) / self.step_length) <= self.PRE_TURN_MAX_STEPS)
        )
        if (
            self.callouts_enabled
            and not self.awaiting_start_orientation
            and self.awaiting_turn_alignment is None
            and not in_turn_window
            and (now_ts - self.last_callout_time) >= self.CALLOUT_COOLDOWN_SEC
            and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
            and self._callout_places
        ):
            dest_low = str((self.current_dest or {}).get("spoken_name") or "").strip().lower()
            heading_ref = (
                self.current_heading
                if self.current_heading is not None
                else self._segment_bearing_at(progress_m)
            )
            best_place = None
            best_dist = float("inf")
            best_side = None
            for pl in self._callout_places:
                p_low = str(pl.get("spoken_name") or "").strip().lower()
                if not p_low or p_low == dest_low or p_low in self.announced_callouts:
                    continue
                if p_low == "main gate" and progress_m < 10.0:
                    continue
                d_m = haversine_m(lat, lon, float(pl["lat"]), float(pl["lon"]))
                if d_m > self.CALLOUT_RADIUS_M:
                    continue
                side = "ahead"
                if heading_ref is not None:
                    brg_pl = bearing_deg(lat, lon, float(pl["lat"]), float(pl["lon"]))
                    rel = signed_angle_diff_deg(brg_pl, heading_ref)
                    if abs(rel) > 150.0:
                        continue
                    if rel > 30.0:
                        side = "on your right"
                    elif rel < -30.0:
                        side = "on your left"
                if d_m < best_dist:
                    best_dist = d_m
                    best_place = pl
                    best_side = side

            if best_place is not None:
                self.announced_callouts.add(best_place["spoken_name"].lower())
                self.last_callout_time = now_ts
                self.last_nav_speak_time = now_ts
                c_msg = f"Passing {best_place['landmark_ref']} {best_side}."
                self.logger.log("callout", c_msg, loc=loc)
                return [("callout", c_msg, True)]

        # 11. Stationary timeout -> repeat current active guidance once after 20 s (never repeat "Starting.")
        if (
            is_new_fix
            and self.anchor_time is not None
            and (now_ts - self.anchor_time) >= self.STATIONARY_TIMEOUT_SEC
            and not self.stationary_repeated
            and self.last_instruction
            and not self.last_instruction.endswith("Starting.")
            and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
        ):
            self.stationary_repeated = True
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", self.last_instruction, loc=loc)
            return [("instruction", self.last_instruction, True)]

        return []
