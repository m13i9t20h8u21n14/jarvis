"""USB GPS reader (gps_serial.py), USB/phone source choice, and the map refresh tool."""
import json
import os
import pty
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gps_receiver  # noqa: E402
import gps_serial  # noqa: E402
from gps_serial import NmeaFixAssembler, nmea_checksum_ok, parse_nmea  # noqa: E402


def nmea(body):
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}"


# Siddaganga Mutt area: 13.3205 N, 77.1495 E  -> 1319.230 N, 07708.970 E
GGA_FIX = nmea("GPGGA,091500.00,1319.23000,N,07708.97000,E,1,08,1.2,820.5,M,-88.0,M,,")
GGA_NOFIX = nmea("GPGGA,091501.00,,,,,0,00,99.99,,,,,,")
RMC_FIX = nmea("GPRMC,091500.00,A,1319.23000,N,07708.97000,E,0.80,45.0,211226,,,A")
GSV = nmea("GPGSV,3,1,11,01,40,083,32,03,23,316,30,04,57,154,35,08,10,050,20")


def test_checksum_and_parse():
    assert nmea_checksum_ok(GGA_FIX)
    assert not nmea_checksum_ok(GGA_FIX[:-1] + "0")
    g = parse_nmea(GGA_FIX)
    assert g["type"] == "GGA" and g["quality"] == 1 and g["sats"] == 8 and g["hdop"] == 1.2
    assert g["lat"] == pytest.approx(13.3205, abs=1e-6)
    assert g["lon"] == pytest.approx(77.1495, abs=1e-6)
    r = parse_nmea(RMC_FIX)
    assert r["valid"] and r["speed"] == pytest.approx(0.8 * 0.514444) and r["course"] == 45.0
    assert parse_nmea(GSV)["in_view"] == 11


def test_assembler_builds_one_fix_per_second_with_hdop_accuracy():
    asm = NmeaFixAssembler(now=lambda: 1000.0)
    assert asm.feed(RMC_FIX) is None           # wait for GGA instead of a rough RMC-only fix
    fix = asm.feed(GGA_FIX)
    assert fix is not None
    assert fix["accuracy"] == pytest.approx(6.0)        # HDOP 1.2 x 5 m
    assert fix["bearing"] == 45.0 and fix["source"] == "usb_gps"
    assert fix["fix_time"] == 1000.0
    assert asm.feed(GGA_FIX) is None                   # same UTC second -> no duplicate


def test_assembler_no_fix_and_gst_accuracy():
    asm = NmeaFixAssembler(now=time.time)
    assert asm.feed(GGA_NOFIX) is None and asm.status["has_fix"] is False
    asm.feed(nmea("GPGST,091502.00,1.1,2.0,1.5,30.0,2.4,1.8,3.0"))
    fix = asm.feed(nmea("GPGGA,091502.00,1319.23000,N,07708.97000,E,1,08,1.2,820.5,M,-88.0,M,,"))
    assert fix["accuracy"] == pytest.approx(3.0, abs=0.01)  # sqrt(2.4^2 + 1.8^2)


def test_rmc_only_receiver():
    clock = [50.0]
    asm = NmeaFixAssembler(now=lambda: clock[0])
    assert asm.feed(RMC_FIX) is None           # first seconds: maybe GGA is coming
    clock[0] = 54.0
    fix = asm.feed(nmea("GPRMC,091504.00,A,1319.23000,N,07708.97000,E,0.80,45.0,211226,,,A"))
    assert fix is not None and fix["accuracy"] == gps_serial.UNKNOWN_ACCURACY_M


def _write_fix(path, lat, lon, acc, age_s=0.0):
    t = time.time() - age_s
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"lat": lat, "lon": lon, "accuracy": acc, "fix_time": t, "received_at": t}, f)


def test_usb_fix_preferred_and_phone_fallback(tmp_path):
    phone = tmp_path / "latest_gps.json"
    usb = tmp_path / "latest_gps_usb.json"
    _write_fix(phone, 13.0, 77.0, 20.0)
    assert gps_receiver.get_current_location(str(phone)).lat == 13.0      # no USB file yet
    _write_fix(usb, 13.1, 77.1, 5.0)
    assert gps_receiver.get_current_location(str(phone)).lat == 13.1      # fresh USB wins
    best = gps_receiver.get_best_recent_location(str(phone), max_age=10, max_accuracy_m=30)
    assert best.lat == 13.1
    _write_fix(usb, 13.1, 77.1, 5.0, age_s=6.0)                           # USB went stale
    assert gps_receiver.get_current_location(str(phone), max_age=10).lat == 13.0
    _write_fix(usb, 13.1, 77.1, 50.0)                                     # USB much worse
    assert gps_receiver.get_current_location(str(phone)).lat == 13.0
    best = gps_receiver.get_best_recent_location(str(phone), max_age=10, max_accuracy_m=30)
    assert best.lat == 13.0                                               # 50 m > 30 m cap


def test_reader_end_to_end_over_virtual_serial_port(tmp_path):
    master, slave = pty.openpty()
    port = os.ttyname(slave)
    stop = threading.Event()

    def feed():
        sec = 0
        while not stop.is_set():
            t = f"0915{sec % 60:02d}.00"
            for body in (f"GPGGA,{t},1319.23000,N,07708.97000,E,1,07,1.4,820.5,M,-88.0,M,,",
                         f"GPRMC,{t},A,1319.23000,N,07708.97000,E,0.50,90.0,211226,,,A"):
                os.write(master, (nmea(body) + "\r\n").encode())
            sec += 1
            time.sleep(0.2)

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    gps_file = tmp_path / "latest_gps.json"
    reader = gps_serial.UsbGpsReader(gps_filename=str(gps_file), port=port, baud=9600, verbose=False)
    reader.start()
    try:
        out = tmp_path / "latest_gps_usb.json"
        deadline = time.time() + 10
        while time.time() < deadline and not out.exists():
            time.sleep(0.1)
        assert out.exists(), "reader never wrote a fix"
        loc = gps_receiver.get_current_location(str(gps_file), max_age=10)
        assert loc is not None
        assert loc.lat == pytest.approx(13.3205, abs=1e-5) and loc.accuracy == pytest.approx(7.0)
        assert reader.connected_port == port
    finally:
        reader.stop()
        stop.set()
        reader.join(timeout=5)
        os.close(master)
        os.close(slave)


def test_disabled_reader_returns_none():
    assert gps_serial.start_usb_gps(port="off") is None


# ---------------------------------------------------------------------------
# Map refresh (internet download mocked)
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_refresh_map_installs_new_file_and_keeps_backup(tmp_path):
    from tools import refresh_campus_map as rcm

    src = ROOT / "siddaganga.osm"
    osm = tmp_path / "siddaganga.osm"
    shutil.copy(src, osm)
    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append(req.full_url)
        return _Resp(src.read_bytes())

    files = {"key": "siddaganga_mutt", "display_name": "Siddaganga Mutt", "osm_file": str(osm)}
    rc = rcm.refresh(files=files, urlopen=fake_urlopen, export_graph=False, log=lambda m: None)
    assert rc == 0
    assert "api.openstreetmap.org" in calls[0] and "bbox=77.14582,13.3168,77.15323,13.32459" in calls[0]
    backups = list(tmp_path.glob("siddaganga.osm.bak-*"))
    assert len(backups) == 1 and osm.exists()


def test_refresh_map_keeps_old_file_when_download_fails(tmp_path):
    from tools import refresh_campus_map as rcm

    osm = tmp_path / "siddaganga.osm"
    shutil.copy(ROOT / "siddaganga.osm", osm)
    before = osm.read_bytes()

    def broken(req, timeout=0):
        raise OSError("no internet")

    files = {"key": "siddaganga_mutt", "display_name": "Siddaganga Mutt", "osm_file": str(osm)}
    assert rcm.refresh(files=files, urlopen=broken, export_graph=False, log=lambda m: None) == 3
    assert osm.read_bytes() == before and not list(tmp_path.glob("*.bak-*"))


def test_refresh_map_rejects_map_without_paths(tmp_path):
    from tools import refresh_campus_map as rcm

    osm = tmp_path / "siddaganga.osm"
    shutil.copy(ROOT / "siddaganga.osm", osm)
    empty = b'<?xml version="1.0"?><osm version="0.6"><bounds minlat="1" minlon="1" maxlat="2" maxlon="2"/></osm>'
    files = {"key": "siddaganga_mutt", "display_name": "Siddaganga Mutt", "osm_file": str(osm)}
    rc = rcm.refresh(files=files, urlopen=lambda req, timeout=0: _Resp(empty), export_graph=False, log=lambda m: None)
    assert rc == 4 and not list(tmp_path.glob("*.bak-*"))


def test_jetson_header_uart_is_searched_last(monkeypatch):
    monkeypatch.setattr(gps_serial.glob, "glob", lambda pat: ["/dev/ttyUSB0"] if "USB" in pat else [])
    real_exists = os.path.exists
    monkeypatch.setattr(gps_serial.os.path, "exists",
                        lambda p: True if p == gps_serial.JETSON_HEADER_UART else real_exists(p))
    assert gps_serial.candidate_ports() == ["/dev/ttyUSB0", "/dev/ttyTHS1"]


def test_satellites_in_view_adds_gps_and_beidou():
    asm = NmeaFixAssembler(now=lambda: 1000.0)
    asm.feed("$GPGSV,1,1,01,04,,,25,0*67")   # real lines from the project's module
    asm.feed("$BDGSV,1,1,00,0*74")
    assert asm.status["in_view"] == 1
