import json
import os
import sys
import socket
import urllib.parse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import time

from collections import deque

GPS_FILENAME = "latest_gps.json"
MAX_FUTURE_SKEW_SEC = 5.0
RECENT_GOOD_FIX_WINDOW_SEC = 5.0
WORSE_ACCURACY_MULTIPLIER = 2.0
DEFAULT_GOOD_ACC_LIMIT_M = 30.0
# Only fall back to an older "better" fix when the newest one is BOTH > 2x worse AND
# at least this many metres worse (so 3 m vs 1.5 m never discards the newest position).
WORSE_ACCURACY_MIN_DELTA_M = 10.0
# Fixes older than this are Traccar replaying locations it saved while nothing was listening.
BACKLOG_AGE_SEC = 30.0
# Set JARVIS_GPS_VERBOSE=1 to print every received fix (default: one summary every 10 s).
GPS_LOG_SUMMARY_SEC = 10.0
_GPS_LOG_STATE = {"window_start": 0.0, "count": 0, "ignored": 0, "last": None,
                  "first_printed": False, "backlog_last_print": 0.0, "backlog_count": 0}
_GPS_LOG_LOCK = threading.Lock()


def _is_much_worse(new_acc, best_acc):
    """True if new_acc is > 2x AND >= WORSE_ACCURACY_MIN_DELTA_M worse than best_acc."""
    return (new_acc > WORSE_ACCURACY_MULTIPLIER * best_acc
            and (new_acc - best_acc) >= WORSE_ACCURACY_MIN_DELTA_M)


def log_received_fix(method, payload, saved, now=None, verbose=None):
    """Print received fixes without flooding the console.

    - First fix and every fix with JARVIS_GPS_VERBOSE=1: printed in full.
    - Otherwise: one summary line every GPS_LOG_SUMMARY_SEC.
    - Old buffered fixes (age > BACKLOG_AGE_SEC): a clear warning at most every 10 s.
    """
    now = time.time() if now is None else float(now)
    if verbose is None:
        verbose = os.environ.get("JARVIS_GPS_VERBOSE", "").strip() not in ("", "0", "false", "no")
    ts = _effective_fix_timestamp(payload)
    age = (now - float(ts)) if ts is not None else None
    acc = payload.get("accuracy")
    spd = payload.get("speed")
    lines = []
    with _GPS_LOG_LOCK:
        st = _GPS_LOG_STATE
        if age is not None and age > BACKLOG_AGE_SEC:
            st["backlog_count"] += 1
            if now - st["backlog_last_print"] >= GPS_LOG_SUMMARY_SEC:
                lines.append(
                    f"[GPS Receiver] OLD saved fix received (age {age:.0f}s). The phone (Traccar) is uploading "
                    f"locations it stored while nothing was listening. Navigation ignores fixes older than 10 s; "
                    f"live GPS resumes when it catches up. ({st['backlog_count']} old fixes so far)"
                )
                st["backlog_last_print"] = now
        if st["window_start"] == 0.0:
            st["window_start"] = now
        st["count"] += 1
        if not saved:
            st["ignored"] += 1
        st["last"] = (acc, spd, age)
        if verbose or not st["first_printed"]:
            state = "fix" if saved else "IGNORED fix (older or much worse than stored)"
            age_txt = f"{age:.1f}s" if age is not None else "?"
            lines.append(f"[GPS Receiver] {method} {state}: lat={payload.get('lat')}, lon={payload.get('lon')}, "
                         f"acc={acc}m, speed={spd}, age={age_txt}")
            st["first_printed"] = True
        elif now - st["window_start"] >= GPS_LOG_SUMMARY_SEC:
            l_acc, l_spd, l_age = st["last"]
            age_txt = f"{l_age:.1f}s" if l_age is not None else "?"
            lines.append(f"[GPS Receiver] {st['count']} fixes in last {now - st['window_start']:.0f}s "
                         f"({st['ignored']} ignored) | last acc={l_acc}m speed={l_spd} age={age_txt}")
            st["window_start"] = now
            st["count"] = 0
            st["ignored"] = 0
    for line in lines:
        print(line)
    return lines

_RECENT_FIXES_LOCK = threading.Lock()
_RECENT_FIXES_BY_FILE = {}

def get_lan_ips():
    """Returns a list of local non-loopback IPv4 addresses."""
    ips = set()
    try:
        hostname = socket.gethostname()
        for ip in socket.gethostbyname_ex(hostname)[2]:
            if not ip.startswith("127."):
                ips.add(ip)
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.add(s.getsockname()[0])
        s.close()
    except Exception:
        pass
    return sorted(list(ips)) if ips else ["127.0.0.1"]

def get_gpslogger_url(ip, port=8081):
    """Returns the exact URL format to configure in GPSLogger for Android."""
    return f"http://{ip}:{port}/?lat=%LAT&lon=%LON&acc=%ACC&bearing=%DIR&speed=%SPD&time=%TIME"

class LocationResult(tuple):
    """
    Dual-interface location fix representation:
    1. Tuple unpacking: fix_dict, age = get_current_location()
    2. Attribute access: loc.lat, loc.lon, loc.accuracy, loc.bearing, loc.speed, loc.age
    3. Dict access: loc['lat'], loc['lon'], loc['age'], loc.get('lat')
    """
    def __new__(cls, fix, age):
        return super().__new__(cls, (fix, age))

    @property
    def fix(self):
        return self[0]

    @property
    def age(self):
        return self[1]

    @property
    def lat(self):
        return self[0].get("lat")

    @property
    def lon(self):
        return self[0].get("lon")

    @property
    def accuracy(self):
        return self[0].get("accuracy")

    @property
    def bearing(self):
        return self[0].get("bearing")

    @property
    def speed(self):
        return self[0].get("speed")

    @property
    def phone_time(self):
        return self[0].get("phone_time")

    @property
    def received_at(self):
        return self[0].get("received_at")

    def __getitem__(self, item):
        if isinstance(item, str):
            if item == "age":
                return self[1]
            return self[0][item]
        return super().__getitem__(item)

    def get(self, key, default=None):
        if key == "age":
            return self[1]
        return self[0].get(key, default)

    def __repr__(self):
        return f"LocationResult(lat={self.lat}, lon={self.lon}, acc={self.accuracy}, age={self.age:.2f}s)"

def parse_phone_timestamp(phone_time):
    """
    Parse phone fix timestamp (ISO-8601 string, Unix seconds, or Unix milliseconds)
    into float UTC epoch seconds, or None if unavailable/unparseable.
    """
    if phone_time is None:
        return None
    if isinstance(phone_time, (int, float)):
        val = float(phone_time)
        if val <= 0:
            return None
        return val / 1000.0 if val >= 1e12 else val
    s = str(phone_time).strip()
    if not s:
        return None
    try:
        val = float(s)
        if val <= 0:
            return None
        return val / 1000.0 if val >= 1e12 else val
    except ValueError:
        pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _effective_fix_timestamp(data):
    """Return fix timestamp in UTC epoch seconds (preferring phone location.timestamp)."""
    if not isinstance(data, dict):
        return None
    phone_ts = parse_phone_timestamp(data.get("phone_time"))
    if phone_ts is not None:
        return phone_ts
    if data.get("fix_time") is not None:
        try:
            return float(data["fix_time"])
        except (ValueError, TypeError):
            pass
    fallback = data.get("received_at", data.get("timestamp"))
    if fallback is not None:
        try:
            return float(fallback)
        except (ValueError, TypeError):
            pass
    return None


def sanitize_gps_file(filename=GPS_FILENAME, max_future_sec=MAX_FUTURE_SKEW_SEC):
    """
    Clear any corrupted future-dated fix (> max_future_sec in the future) left on disk
    so it cannot block valid fixes on startup. Returns True if cleared.
    """
    if not filename or not os.path.exists(filename):
        return False
    try:
        with open(filename, "r", encoding="utf-8") as f:
            existing = json.load(f)
        existing_ts = _effective_fix_timestamp(existing)
        if existing_ts is not None and (float(existing_ts) - time.time()) > float(max_future_sec):
            print(
                f"[GPS Receiver WARNING] Clearing future-dated fix from '{filename}' "
                f"(+{float(existing_ts) - time.time():.1f}s ahead of clock)."
            )
            os.remove(filename)
            return True
    except Exception:
        pass
    return False


def save_latest_gps(data, filename=GPS_FILENAME, max_accuracy_m=DEFAULT_GOOD_ACC_LIMIT_M):
    """
    Writes GPS data atomically using a temporary file and os.replace.
    Rejects future-dated fixes (> MAX_FUTURE_SKEW_SEC ahead of laptop clock), ignores
    out-of-order fixes older than a valid stored fix, and refuses to overwrite a valid
    fix received within the last 5 s with a fix > 2x worse in accuracy. Returns True if saved.
    """
    now = time.time()
    new_ts = _effective_fix_timestamp(data)
    if new_ts is not None and (float(new_ts) - now) > MAX_FUTURE_SKEW_SEC:
        return False

    new_acc = data.get("accuracy")
    try:
        new_acc_f = float(new_acc) if new_acc is not None else None
    except (ValueError, TypeError):
        new_acc_f = None

    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                existing = json.load(f)
            existing_ts = _effective_fix_timestamp(existing)
            if (
                existing_ts is not None
                and new_ts is not None
                and (float(existing_ts) - now) <= MAX_FUTURE_SKEW_SEC
                and float(new_ts) < float(existing_ts)
            ):
                return False

            # Preserve a recent good fix (within last 5s) instead of overwriting with > 2x worse accuracy
            ex_acc = existing.get("accuracy")
            ex_recv = existing.get("received_at")
            if ex_acc is not None:
                ex_acc_f = float(ex_acc)
                recv_ref = float(ex_recv) if ex_recv is not None else (float(existing_ts) if existing_ts is not None else None)
                ts_age = (now - float(existing_ts)) if existing_ts is not None else 0.0
                recv_age = (now - recv_ref) if recv_ref is not None else ts_age
                is_recent_good = (
                    ex_acc_f <= float(max_accuracy_m)
                    and 0.0 <= recv_age <= RECENT_GOOD_FIX_WINDOW_SEC
                    and -MAX_FUTURE_SKEW_SEC <= ts_age <= 10.0
                )
                if is_recent_good and (new_acc_f is None or _is_much_worse(new_acc_f, ex_acc_f)):
                    return False
        except Exception:
            pass

    key = os.path.abspath(filename)
    with _RECENT_FIXES_LOCK:
        hist = _RECENT_FIXES_BY_FILE.setdefault(key, deque(maxlen=12))
        hist.append((now, dict(data)))

    dir_name = os.path.dirname(os.path.abspath(filename))
    tmp_path = os.path.join(dir_name, f".{os.path.basename(filename)}.{os.getpid()}_{time.time_ns()}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    try:
        for attempt in range(5):
            try:
                os.replace(tmp_path, filename)
                return True
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return True

def _get_current_location_file(filename=GPS_FILENAME, max_age=None):
    """
    Returns the latest fix plus its age in seconds as a LocationResult,
    measuring age against the fix's own phone timestamp (falling back to arrival time
    only if no parseable phone timestamp was provided).
    Returns None if missing or older than max_age.
    """
    if not os.path.exists(filename):
        key = os.path.abspath(filename)
        with _RECENT_FIXES_LOCK:
            _RECENT_FIXES_BY_FILE.pop(key, None)
        return None
    try:
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        lat = data.get("lat")
        lon = data.get("lon")
        if lat is None or lon is None:
            return None
        ref_ts = _effective_fix_timestamp(data)
        if ref_ts is None:
            ref_ts = 0.0
        now = time.time()
        raw_age = now - float(ref_ts)
        if raw_age < -MAX_FUTURE_SKEW_SEC:
            return None
        age = max(0.0, raw_age)
        if max_age is not None and age > max_age:
            return None
        data["age"] = age
        return LocationResult(data, age)
    except Exception:
        return None


def _get_best_recent_location_file(
    filename=GPS_FILENAME,
    max_age=10.0,
    max_accuracy_m=DEFAULT_GOOD_ACC_LIMIT_M,
    window_sec=RECENT_GOOD_FIX_WINDOW_SEC,
    explain=True,
):
    """
    Return the newest valid fix received within `window_sec` (default 5 s), unless it is much
    worse (> 2x and >= 10 m) than an older fix in that window, in which case the better fix is
    returned. Falls back to `get_current_location()` if no recent history entry qualifies.
    """
    cur = _get_current_location_file(filename=filename, max_age=max_age)
    key = os.path.abspath(filename)
    now = time.time()
    candidates = []

    with _RECENT_FIXES_LOCK:
        hist = list(_RECENT_FIXES_BY_FILE.get(key, ()))

    for obs_t, raw in hist:
        if (now - obs_t) > float(window_sec):
            continue
        ref_ts = _effective_fix_timestamp(raw)
        if ref_ts is None:
            continue
        raw_age = now - float(ref_ts)
        if raw_age < -MAX_FUTURE_SKEW_SEC:
            continue
        age = max(0.0, raw_age)
        if max_age is not None and age > float(max_age):
            continue
        acc = raw.get("accuracy")
        if acc is None:
            continue
        acc_f = float(acc)
        if acc_f > float(max_accuracy_m):
            continue
        item = dict(raw)
        item["age"] = age
        candidates.append((acc_f, -float(ref_ts), LocationResult(item, age)))

    if cur is not None and cur.accuracy is not None:
        try:
            cur_acc = float(cur.accuracy)
            if cur_acc <= float(max_accuracy_m):
                cur_ts = _effective_fix_timestamp(cur.fix) or now
                candidates.append((cur_acc, -float(cur_ts), cur))
        except (ValueError, TypeError):
            pass

    if candidates:
        # Prefer the NEWEST fix (your current position). Only fall back to an older,
        # better fix when the newest one is much worse (> 2x AND >= 10 m worse);
        # otherwise a walking/driving user would be placed where they were seconds ago.
        newest = min(candidates, key=lambda x: x[1])          # x[1] = -timestamp
        best = min(candidates, key=lambda x: (x[0], x[1]))    # x[0] = accuracy
        if best is not newest and _is_much_worse(newest[0], best[0]):
            return best[2]
        return newest[2]
    if cur is None and explain:
        _explain_missing_fix(filename, max_age)
    return cur


# ---------------------------------------------------------------------------
# USB GPS (gps_serial.py) + phone (Traccar) fixes: use the better source
# ---------------------------------------------------------------------------
# A USB GPS fix counts as current while it is at most this old (it arrives every second).
USB_FIX_FRESH_SEC = 3.0


def _usb_sibling(filename):
    folder = os.path.dirname(os.path.abspath(filename))
    base, ext = os.path.splitext(os.path.basename(filename))
    return os.path.join(folder, f"{base}_usb{ext or '.json'}")


def _acc_or_none(res):
    try:
        return float(res.accuracy) if res is not None and res.accuracy is not None else None
    except (ValueError, TypeError):
        return None


def choose_gps_source(phone_res, usb_res, usb_fresh_sec=USB_FIX_FRESH_SEC):
    """
    Prefer the USB GPS fix while it is fresh; fall back to the phone fix when the USB GPS has no
    fix, is stale, or is much worse (> 2x and >= 10 m) than a phone fix.
    """
    if usb_res is None:
        return phone_res
    if usb_res.age is not None and usb_res.age > float(usb_fresh_sec):
        return phone_res if phone_res is not None else usb_res
    if phone_res is None:
        return usb_res
    ua, pa = _acc_or_none(usb_res), _acc_or_none(phone_res)
    if ua is not None and pa is not None and _is_much_worse(ua, pa):
        return phone_res
    return usb_res


def get_current_location(filename=GPS_FILENAME, max_age=None):
    """
    Returns the latest fix plus its age in seconds as a LocationResult (None if missing or
    older than max_age). Uses the USB GPS fix when one is available (see choose_gps_source).
    """
    phone = _get_current_location_file(filename=filename, max_age=max_age)
    usb_path = _usb_sibling(filename)
    if not os.path.exists(usb_path):
        return phone
    usb = _get_current_location_file(filename=usb_path, max_age=max_age)
    return choose_gps_source(phone, usb)


def get_best_recent_location(
    filename=GPS_FILENAME,
    max_age=10.0,
    max_accuracy_m=DEFAULT_GOOD_ACC_LIMIT_M,
    window_sec=RECENT_GOOD_FIX_WINDOW_SEC,
):
    """
    Return the newest valid fix received within `window_sec` (default 5 s), unless it is much
    worse (> 2x and >= 10 m) than an older fix in that window, in which case the better fix is
    returned. A fresh USB GPS fix is preferred over the phone fix (see choose_gps_source).
    """
    usb_path = _usb_sibling(filename)
    usb = None
    if os.path.exists(usb_path):
        usb = _get_current_location_file(filename=usb_path, max_age=max_age)
        ua = _acc_or_none(usb)
        if usb is not None and ua is not None and ua > float(max_accuracy_m):
            usb = None
    phone = _get_best_recent_location_file(filename=filename, max_age=max_age,
                                           max_accuracy_m=max_accuracy_m, window_sec=window_sec,
                                           explain=usb is None)
    return choose_gps_source(phone, usb)


_MISSING_FIX_LOG = {"t": 0.0}


def _explain_missing_fix(filename, max_age):
    """Print WHY no usable fix exists (checked at most every 5 s), e.g. a Traccar backlog of old fixes.
    "No fix received at all" (normal in vision mode without Traccar) is printed once a minute."""
    now = time.time()
    if now - _MISSING_FIX_LOG["t"] < 5.0:
        return
    _MISSING_FIX_LOG["t"] = now
    raw = _get_current_location_file(filename=filename, max_age=None)
    if raw is None:
        if now - _MISSING_FIX_LOG.get("none_t", 0.0) < 60.0:
            return
        _MISSING_FIX_LOG["none_t"] = now
        print("[GPS Reject] no GPS fix received yet (is the bridge running and Traccar ON?)")
    elif max_age is not None and raw.age > float(max_age):
        print(describe_stale_fix(raw.fix, raw.age, max_age, now=now))


def describe_stale_fix(fix, age, max_age=10.0, now=None):
    """Explain an old fix: Traccar backlog (old fixes still ARRIVING) vs the phone not sending at all."""
    now = time.time() if now is None else float(now)
    since_rx = None
    try:
        if fix.get("received_at") is not None:
            since_rx = now - float(fix["received_at"])
    except (TypeError, ValueError, AttributeError):
        since_rx = None
    if since_rx is not None and since_rx <= 5.0 and age > BACKLOG_AGE_SEC:
        return (f"[GPS Reject] newest fix is OLD ({age:.0f}s) but was just received - the phone is uploading saved "
                f"locations (Traccar backlog). Wait for it to catch up, or turn off Offline buffering in Traccar.")
    if since_rx is not None and since_rx > 5.0:
        return (f"[GPS Reject] NO new GPS fix received for {since_rx:.0f}s - the phone is not sending. In Traccar: "
                f"service ON, Interval 1, accuracy High, URL http://127.0.0.1:8081; stand under open sky.")
    return f"[GPS Reject] newest fix is {age:.1f}s old (limit {float(max_age):.0f}s) - GPS updates stopped?"

def _extract_param(params, *keys):
    """Extracts a value from a dict (which may hold scalars or lists from parse_qs)."""
    for k in keys:
        if k in params:
            val = params[k]
            if isinstance(val, list) and len(val) > 0:
                return val[0]
            return val
    return None

def parse_gps_payload(raw_params):
    """
    Parses and standardizes GPSLogger / Traccar Client payloads (flat query/form/JSON
    or nested Traccar JSON {"location": {"coords": {...}, "timestamp": ...}}) into:
    lat, lon, accuracy, bearing, speed, phone_time, received_at, timestamp.
    """
    if isinstance(raw_params, list):
        raw_params = raw_params[-1] if raw_params else {}
    if not isinstance(raw_params, dict):
        return None

    # Unwrap Traccar Client v9+ nested JSON payload
    loc_obj = raw_params.get("location")
    if isinstance(loc_obj, list):
        loc_obj = loc_obj[-1] if loc_obj else {}
    if isinstance(loc_obj, dict):
        merged = dict(raw_params)
        merged.update(loc_obj)
        coords_obj = loc_obj.get("coords")
        if isinstance(coords_obj, dict):
            merged.update(coords_obj)
        raw_params = merged
    elif isinstance(raw_params.get("coords"), dict):
        merged = dict(raw_params)
        merged.update(raw_params["coords"])
        raw_params = merged

    lat_val = _extract_param(raw_params, "lat", "latitude")
    lon_val = _extract_param(raw_params, "lon", "lng", "longitude")

    if lat_val is None or lon_val is None:
        return None

    try:
        lat = float(lat_val)
        lon = float(lon_val)
    except (ValueError, TypeError):
        return None

    def _to_float_or_none(v):
        if v is None:
            return None
        try:
            return float(v)
        except (ValueError, TypeError):
            return None

    acc = _to_float_or_none(_extract_param(raw_params, "acc", "accuracy", "accur"))
    bearing = _to_float_or_none(_extract_param(raw_params, "bearing", "dir", "direction", "heading", "head"))
    speed = _to_float_or_none(_extract_param(raw_params, "speed", "spd"))
    phone_time = _extract_param(raw_params, "time", "timestamp", "datetime", "date")
    if phone_time is not None:
        phone_time = str(phone_time).strip()

    fix_time = parse_phone_timestamp(phone_time)
    received_at = time.time()

    return {
        "lat": lat,
        "lon": lon,
        "accuracy": acc,
        "bearing": bearing,
        "speed": speed,
        "phone_time": phone_time,
        "fix_time": fix_time if fix_time is not None else received_at,
        "received_at": received_at,
        "timestamp": fix_time if fix_time is not None else received_at,
    }

class GPSHandler(BaseHTTPRequestHandler):
    gps_file = GPS_FILENAME

    def _send_json_response(self, status_code, data):
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))

    def do_GET(self):
        """Accepts GPSLogger query parameters via GET."""
        parsed_url = urllib.parse.urlparse(self.path)
        query_params = urllib.parse.parse_qs(parsed_url.query)
        payload = parse_gps_payload(query_params)

        if payload is not None:
            saved = save_latest_gps(payload, filename=self.gps_file)
            log_received_fix("GET", payload, saved)
            if saved:
                self._send_json_response(200, {"status": "success", "method": "GET", "received": payload})
            else:
                self._send_json_response(200, {"status": "ignored", "reason": "out_of_order", "method": "GET", "received": payload})
        else:
            print(f"[GPS Receiver] Ignored GET (path={self.path})")
            self._send_json_response(400, {"status": "error", "message": "Missing or invalid lat/lon parameters"})

    def do_POST(self):
        """Accepts GPSLogger / Traccar payload via POST (JSON or form-urlencoded)."""
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length) if content_length > 0 else b""

        raw_params = {}
        content_type = self.headers.get('Content-Type', '').lower()

        # Parse body based on content type
        stripped = post_data.strip()
        if 'application/json' in content_type or (stripped.startswith((b'{', b'[')) and stripped.endswith((b'}', b']'))):
            try:
                raw_params = json.loads(post_data.decode('utf-8'))
            except Exception:
                raw_params = {}
        else:
            try:
                raw_params = urllib.parse.parse_qs(post_data.decode('utf-8'))
            except Exception:
                raw_params = {}

        # Also incorporate query parameters from URL if present
        parsed_url = urllib.parse.urlparse(self.path)
        if parsed_url.query and isinstance(raw_params, dict):
            url_params = urllib.parse.parse_qs(parsed_url.query)
            for k, v in url_params.items():
                if k not in raw_params:
                    raw_params[k] = v

        payload = parse_gps_payload(raw_params)

        if payload is not None:
            saved = save_latest_gps(payload, filename=self.gps_file)
            log_received_fix("POST", payload, saved)
            if saved:
                self._send_json_response(200, {"status": "success", "method": "POST", "received": payload})
            else:
                self._send_json_response(200, {"status": "ignored", "reason": "out_of_order", "method": "POST", "received": payload})
        else:
            preview = post_data[:200].decode('utf-8', errors='replace')
            print(f"[GPS Receiver] Ignored POST (path={self.path}): {preview}")
            self._send_json_response(400, {"status": "error", "message": "Missing or invalid lat/lon parameters"})

    def log_message(self, format, *args):
        pass  # Suppress default server logging

def start_gps_server(port=8081, filename=GPS_FILENAME, print_urls=True):
    """Starts the GPS server in a daemon background thread."""
    sanitize_gps_file(filename=filename)
    GPSHandler.gps_file = filename
    server_address = ('', port)
    httpd = HTTPServer(server_address, GPSHandler)

    if print_urls:
        lan_ips = get_lan_ips()
        print("\n" + "="*60)
        print(f"[GPS Server] Listening on port {port}")
        print("Laptop LAN IP(s): " + ", ".join(lan_ips))
        print("Configure GPSLogger for Android (Custom URL):")
        for ip in lan_ips:
            print(f"  {get_gpslogger_url(ip, port)}")
        print("="*60 + "\n")

    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def is_port_accepting_local(port, host="127.0.0.1", timeout=0.4):
    """Return True if a local server is already listening on host:port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, int(port)))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def ensure_gps_receiver(port=8081, filename=GPS_FILENAME, print_urls=False):
    """
    Start gps_receiver.py on `port`, or confirm an existing receiver is already running there
    (e.g. tools/adb_gps_bridge.py). Returns (server_or_none, started_here_bool).
    """
    if is_port_accepting_local(port):
        sanitize_gps_file(filename=filename)
        return None, False
    try:
        server = start_gps_server(port=int(port), filename=filename, print_urls=print_urls)
        return server, True
    except OSError:
        if is_port_accepting_local(port):
            sanitize_gps_file(filename=filename)
            return None, False
        raise

if __name__ == "__main__":
    server = start_gps_server(port=8081)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        server.shutdown()
