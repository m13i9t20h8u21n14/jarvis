"""
USB / serial GPS receiver for Jarvis (NEO-6M / NEO-M8N via a CP2102 or CH340 adapter,
VK-172 / u-blox USB sticks, GlobalSat pucks, Quectel L89 dongles - anything that speaks NMEA).

The reader finds the GPS by itself (port and baud rate), parses the NMEA sentences and writes
each fix to `latest_gps_usb.json` next to `latest_gps.json`. gps_receiver.py then prefers the
USB fix while it is fresh and falls back to the phone (Traccar) fix when the USB GPS has no fix.

Quick test on the Jetson (inside the container):
    python3 gps_serial.py            # auto-detect and print live fixes
    python3 gps_serial.py /dev/ttyUSB0 9600
"""
import glob
import json
import math
import os
import select
import sys
import threading
import time

USB_GPS_FILENAME = "latest_gps_usb.json"
DEFAULT_BAUDS = (9600, 38400, 115200, 57600, 4800)
# Typical user-equivalent range error for consumer receivers: accuracy ~= HDOP x this (metres).
HDOP_TO_METRES = 5.0
# Accuracy to report when a receiver gives a fix but no HDOP at all.
UNKNOWN_ACCURACY_M = 15.0
KNOTS_TO_MPS = 0.514444


def usb_gps_path_for(filename):
    """latest_gps.json -> latest_gps_usb.json in the same folder."""
    folder = os.path.dirname(os.path.abspath(filename))
    base, ext = os.path.splitext(os.path.basename(filename))
    return os.path.join(folder, f"{base}_usb{ext or '.json'}")


# ---------------------------------------------------------------------------
# NMEA parsing
# ---------------------------------------------------------------------------

def nmea_checksum_ok(line):
    """True if `line` is '$...*HH' with a correct XOR checksum."""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return False
    body, _, given = line[1:].rpartition("*")
    if len(given) < 2:
        return False
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(given[:2], 16)
    except ValueError:
        return False


def _deg(value, hemi):
    """NMEA ddmm.mmmm / dddmm.mmmm + N/S/E/W -> signed decimal degrees."""
    if not value or not hemi:
        return None
    try:
        dot = value.index(".") if "." in value else len(value)
        deg = float(value[: dot - 2])
        minutes = float(value[dot - 2:])
    except (ValueError, IndexError):
        return None
    out = deg + minutes / 60.0
    return -out if hemi in ("S", "W") else out


def _f(value):
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def parse_nmea(line):
    """Parse one NMEA sentence into a dict (type + fields), or None if unsupported/invalid."""
    if not nmea_checksum_ok(line):
        return None
    body = line.strip()[1:].rpartition("*")[0]
    parts = body.split(",")
    tag = parts[0][-3:] if parts and len(parts[0]) >= 5 else ""
    p = parts + [""] * 20
    if tag == "GGA":
        return {"type": "GGA", "utc": p[1], "lat": _deg(p[2], p[3]), "lon": _deg(p[4], p[5]),
                "quality": int(p[6]) if p[6].isdigit() else 0,
                "sats": int(p[7]) if p[7].isdigit() else None, "hdop": _f(p[8]), "alt": _f(p[9])}
    if tag == "RMC":
        spd = _f(p[7])
        return {"type": "RMC", "utc": p[1], "valid": p[2] == "A", "lat": _deg(p[3], p[4]),
                "lon": _deg(p[5], p[6]), "speed": spd * KNOTS_TO_MPS if spd is not None else None,
                "course": _f(p[8]), "date": p[9]}
    if tag == "GSA":
        return {"type": "GSA", "fix_type": int(p[2]) if p[2].isdigit() else 1,
                "pdop": _f(p[15]), "hdop": _f(p[16]), "vdop": _f(p[17])}
    if tag == "GST":
        return {"type": "GST", "utc": p[1], "lat_sd": _f(p[6]), "lon_sd": _f(p[7])}
    if tag == "GSV":
        return {"type": "GSV", "talker": parts[0][:2], "in_view": int(p[3]) if p[3].isdigit() else None}
    return None


class NmeaFixAssembler:
    """
    Combine GGA / RMC / GSA / GST sentences into one fix per second.
    feed(line) returns a fix dict when a complete, valid position is available, else None.
    """

    def __init__(self, hdop_to_m=HDOP_TO_METRES, now=time.time):
        self.hdop_to_m = float(hdop_to_m)
        self.now = now
        self.rmc = None
        self.gsa = None
        self.gst = None
        self.in_view = None
        self._in_view_by_system = {}  # GP, GL, BD... each report their own count
        self.last_gga_seen = None   # None until the first GGA arrives
        self.first_seen = None      # time of the first valid sentence
        self.last_emitted_utc = None
        self.status = {"sentences": 0, "has_fix": False, "sats": None, "in_view": None}

    def _accuracy(self, hdop, utc):
        if self.gst and self.gst.get("utc") == utc and self.gst.get("lat_sd") is not None \
                and self.gst.get("lon_sd") is not None:
            return round(math.hypot(self.gst["lat_sd"], self.gst["lon_sd"]), 2)
        if hdop is None and self.gsa:
            hdop = self.gsa.get("hdop")
        if hdop is None:
            return UNKNOWN_ACCURACY_M
        return round(max(1.0, hdop * self.hdop_to_m), 2)

    def _emit(self, lat, lon, utc, hdop, sats, alt=None):
        if lat is None or lon is None or utc == self.last_emitted_utc:
            return None
        self.last_emitted_utc = utc
        t = self.now()
        rmc = self.rmc if (self.rmc and self.rmc.get("utc") == utc and self.rmc.get("valid")) else None
        fix = {
            "lat": round(lat, 7), "lon": round(lon, 7),
            "accuracy": self._accuracy(hdop, utc),
            # The Jetson clock (not the GPS clock) so ages compare correctly with everything else;
            # the USB link adds no meaningful delay.
            "fix_time": t, "received_at": t,
            "speed": rmc.get("speed") if rmc else None,
            "bearing": rmc.get("course") if rmc else None,
            "sats": sats, "hdop": hdop, "altitude": alt,
            "gps_utc": utc, "source": "usb_gps",
        }
        return fix

    def feed(self, line):
        msg = parse_nmea(line)
        if msg is None:
            return None
        self.status["sentences"] += 1
        if self.first_seen is None:
            self.first_seen = self.now()
        kind = msg["type"]
        if kind == "GSV":
            if msg["in_view"] is not None:
                self._in_view_by_system[msg["talker"]] = msg["in_view"]
                self.in_view = sum(self._in_view_by_system.values())
                self.status["in_view"] = self.in_view
            return None
        if kind == "GSA":
            self.gsa = msg
            return None
        if kind == "GST":
            self.gst = msg
            return None
        if kind == "RMC":
            self.rmc = msg
            # Receivers without GGA: build the fix from RMC alone.
            ref = self.last_gga_seen if self.last_gga_seen is not None else self.first_seen
            if self.now() - ref > 3.0:
                self.status["has_fix"] = bool(msg["valid"])
                if msg["valid"]:
                    return self._emit(msg["lat"], msg["lon"], msg["utc"], None, None)
            return None
        if kind == "GGA":
            self.last_gga_seen = self.now()
            self.status["sats"] = msg["sats"]
            has_fix = msg["quality"] > 0 and msg["lat"] is not None
            self.status["has_fix"] = has_fix
            if has_fix:
                return self._emit(msg["lat"], msg["lon"], msg["utc"], msg["hdop"], msg["sats"], msg["alt"])
        return None


# ---------------------------------------------------------------------------
# Serial port access (pyserial if installed, otherwise plain Linux termios - no extra package)
# ---------------------------------------------------------------------------

class SerialLineReader:
    """Read NMEA lines from a serial port with a timeout."""

    def __init__(self, port, baud):
        self.port, self.baud = port, int(baud)
        self._buf = b""
        self._ser = None
        self._fd = None
        try:
            import serial  # pyserial
            self._ser = serial.Serial(port, self.baud, timeout=0.2)
        except ImportError:
            self._open_termios()

    def _open_termios(self):
        import termios
        import tty
        fd = os.open(self.port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            tty.setraw(fd)
            attrs = termios.tcgetattr(fd)
            speed = getattr(termios, f"B{self.baud}")
            attrs[4] = attrs[5] = speed
            attrs[2] |= termios.CLOCAL | termios.CREAD
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
        except Exception:
            # Pseudo-terminals and some USB CDC devices ignore speed settings - that is fine.
            pass
        self._fd = fd

    def _read_chunk(self, timeout):
        if self._ser is not None:
            self._ser.timeout = timeout
            return self._ser.read(512)
        ready, _, _ = select.select([self._fd], [], [], timeout)
        if not ready:
            return b""
        try:
            data = os.read(self._fd, 512)
        except BlockingIOError:
            return b""
        if data == b"":
            raise OSError("serial device closed")
        return data

    def readline(self, timeout=1.0):
        """Return one decoded line (without CR/LF) or None on timeout."""
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            self._buf += self._read_chunk(min(left, 0.2))
            if len(self._buf) > 8192:
                self._buf = self._buf[-1024:]
        line, _, self._buf = self._buf.partition(b"\n")
        return line.decode("ascii", errors="ignore").strip()

    def close(self):
        try:
            if self._ser is not None:
                self._ser.close()
            elif self._fd is not None:
                os.close(self._fd)
        except Exception:
            pass


JETSON_HEADER_UART = "/dev/ttyTHS1"


def candidate_ports():
    """Likely GPS ports, most likely first."""
    ports = []
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/serial/by-id/*"):
        ports.extend(sorted(glob.glob(pattern)))
    # Jetson Nano 40-pin header UART (pins 8 = TX, 10 = RX): a GPS wired straight to the board.
    if os.path.exists(JETSON_HEADER_UART):
        ports.append(JETSON_HEADER_UART)
    if sys.platform.startswith("win"):
        try:
            from serial.tools import list_ports
            ports.extend(p.device for p in list_ports.comports())
        except Exception:
            pass
    seen, out = set(), []
    for p in ports:
        real = os.path.realpath(p)
        if real not in seen:
            seen.add(real)
            out.append(p)
    return out


def probe_port(port, bauds=DEFAULT_BAUDS, seconds_per_baud=4.0, opener=SerialLineReader):
    """Return (port, baud) if valid NMEA is heard on `port`, else None.

    4 s per speed: an Arduino Uno forwarding the GPS restarts when the port opens (~2 s).
    """
    for baud in bauds:
        reader = None
        try:
            reader = opener(port, baud)
            good = 0
            deadline = time.monotonic() + seconds_per_baud
            while time.monotonic() < deadline:
                line = reader.readline(timeout=0.5)
                if line and nmea_checksum_ok(line):
                    good += 1
                    if good >= 2:
                        return port, baud
        except Exception:
            pass
        finally:
            if reader is not None:
                reader.close()
    return None


def find_gps(port=None, baud=None, bauds=DEFAULT_BAUDS):
    """Find a GPS. `port`='auto'/None searches all candidate ports."""
    ports = [port] if port and port != "auto" else candidate_ports()
    tries = (int(baud),) if baud else tuple(bauds)
    for p in ports:
        found = probe_port(p, bauds=tries)
        if found:
            return found
    return None


# ---------------------------------------------------------------------------
# Background reader
# ---------------------------------------------------------------------------

def _write_fix(path, fix):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(fix, f, indent=2)
    os.replace(tmp, path)


class UsbGpsReader(threading.Thread):
    """
    Keeps a USB GPS connected (re-detects after unplugging) and writes every fix to
    `latest_gps_usb.json`. Status is printed once when connected, on the first fix, and
    then at most every 30 s while there is no fix.
    """

    def __init__(self, gps_filename="latest_gps.json", port="auto", baud=None,
                 hdop_to_m=HDOP_TO_METRES, retry_sec=5.0, verbose=True):
        super().__init__(daemon=True, name="usb-gps")
        self.out_path = usb_gps_path_for(gps_filename)
        self.port, self.baud = port, baud
        self.hdop_to_m = hdop_to_m
        self.retry_sec = retry_sec
        self.verbose = verbose
        self._halt = threading.Event()
        self.connected_port = None
        self.last_fix = None
        self.fix_count = 0

    def stop(self):
        self._halt.set()

    def _log(self, msg):
        if self.verbose:
            print(f"[USB GPS] {msg}")

    def run(self):
        announced_missing = False
        while not self._halt.is_set():
            found = find_gps(self.port, self.baud)
            if not found:
                if not announced_missing:
                    self._log("No USB GPS found yet (checking every few seconds). Using the phone GPS.")
                    announced_missing = True
                self._halt.wait(self.retry_sec)
                continue
            announced_missing = False
            port, baud = found
            self.connected_port = port
            self._log(f"Connected on {port} at {baud} baud. Waiting for a satellite fix (go outdoors).")
            try:
                self._read_loop(port, baud)
            except Exception as exc:
                self._log(f"Lost connection on {port} ({exc}). Reconnecting...")
            self.connected_port = None
            self._halt.wait(1.0)

    def _read_loop(self, port, baud):
        reader = SerialLineReader(port, baud)
        asm = NmeaFixAssembler(hdop_to_m=self.hdop_to_m)
        got_first = False
        last_status = time.monotonic()
        silent_since = time.monotonic()
        try:
            while not self._halt.is_set():
                line = reader.readline(timeout=1.0)
                if line is None:
                    if time.monotonic() - silent_since > 5.0:
                        raise OSError("no data for 5 s")
                    continue
                silent_since = time.monotonic()
                fix = asm.feed(line)
                if fix:
                    _write_fix(self.out_path, fix)
                    self.last_fix = fix
                    self.fix_count += 1
                    if not got_first:
                        got_first = True
                        self._log(f"Fix: {fix['lat']:.6f}, {fix['lon']:.6f}  accuracy ~{fix['accuracy']:.0f} m, "
                                  f"{fix['sats'] if fix['sats'] is not None else '?'} satellites")
                elif not asm.status["has_fix"] and time.monotonic() - last_status > 30.0:
                    last_status = time.monotonic()
                    got_first = False
                    seen = asm.status["in_view"]
                    self._log(f"No fix yet ({seen if seen is not None else '?'} satellites in view). "
                              f"Keep the antenna facing the open sky.")
        finally:
            reader.close()


def start_usb_gps(gps_filename="latest_gps.json", port="auto", baud=None, verbose=True):
    """Start the background USB GPS reader (returns the thread, or None when disabled)."""
    if port in (None, "", "off", "none", "false", False):
        return None
    reader = UsbGpsReader(gps_filename=gps_filename, port=port, baud=baud, verbose=verbose)
    reader.start()
    return reader


def main(argv=None):
    """Print live fixes - a quick check that the GPS is wired correctly."""
    argv = list(sys.argv[1:] if argv is None else argv)
    port = argv[0] if argv else "auto"
    baud = int(argv[1]) if len(argv) > 1 else None
    print("Looking for a GPS on", port if port != "auto" else ", ".join(candidate_ports()) or "(no serial ports found)")
    found = find_gps(port, baud)
    if not found:
        print("No NMEA data found. Check the wiring (GPS TX -> adapter RX), the port name and power.")
        return 1
    port, baud = found
    print(f"GPS found on {port} at {baud} baud. Press Ctrl+C to stop.")
    reader = SerialLineReader(port, baud)
    asm = NmeaFixAssembler()
    try:
        while True:
            line = reader.readline(timeout=2.0)
            if line is None:
                print("...no data")
                continue
            fix = asm.feed(line)
            if fix:
                print(f"FIX  {fix['lat']:.6f}, {fix['lon']:.6f}  accuracy ~{fix['accuracy']:.1f} m  "
                      f"sats={fix['sats']}  hdop={fix['hdop']}  speed={fix['speed']}")
            elif line.startswith("$") and line[3:6] == "GGA" and not asm.status["has_fix"]:
                print(f"no fix yet - satellites in view: {asm.status['in_view']}")
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
