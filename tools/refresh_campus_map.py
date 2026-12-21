"""
Download the latest OpenStreetMap data for a campus and replace its .osm file.

Use this after you add or fix paths on openstreetmap.org: Jarvis keeps routing offline, but the
map it routes on comes fresh from the internet. The old file is kept as a timestamped backup and
the new map is only installed if it loads as a walking graph.

    python3 tools/refresh_campus_map.py                 # active campus (config.json)
    python3 tools/refresh_campus_map.py --campus college
    python3 tools/refresh_campus_map.py --dry-run       # download + check, keep the old file
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config_manager import get_campus_files  # noqa: E402

OSM_API_URL = "https://api.openstreetmap.org/api/0.6/map?bbox={w},{s},{e},{n}"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "SugamDrishti-Jarvis/1.0 (campus map refresh; student project)"
WALKABLE = {"footway", "path", "pedestrian", "steps", "service", "residential", "unclassified",
            "tertiary", "secondary", "primary", "living_street", "track", "corridor"}


def read_bounds(osm_path):
    """(south, west, north, east) from the file's <bounds>, else from its nodes."""
    root = ET.parse(osm_path).getroot()
    b = root.find("bounds")
    if b is not None:
        return (float(b.get("minlat")), float(b.get("minlon")), float(b.get("maxlat")), float(b.get("maxlon")))
    lats = [float(n.get("lat")) for n in root.findall("node")]
    lons = [float(n.get("lon")) for n in root.findall("node")]
    if not lats:
        raise ValueError(f"No bounds or nodes in {osm_path}")
    return (min(lats), min(lons), max(lats), max(lons))


def _get(url, data=None, timeout=90, urlopen=urllib.request.urlopen):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def download_osm(bounds, urlopen=urllib.request.urlopen, log=print):
    """Download raw OSM XML for the bounds: OpenStreetMap API first, Overpass as a fallback."""
    s, w, n, e = bounds
    try:
        log("[Map] Downloading from the OpenStreetMap API...")
        return _get(OSM_API_URL.format(s=s, w=w, n=n, e=e), urlopen=urlopen)
    except Exception as exc:
        log(f"[Map] OpenStreetMap API failed ({exc}); trying Overpass...")
    query = (f"[out:xml][timeout:60];(node({s},{w},{n},{e});way({s},{w},{n},{e});"
             f"relation({s},{w},{n},{e}););(._;>;);out meta;")
    raw = _get(OVERPASS_URL, data=urllib.parse.urlencode({"data": query}).encode(), urlopen=urlopen)
    # Overpass has no <bounds>; add one so the campus outline fallback still works.
    root = ET.fromstring(raw)
    if root.find("bounds") is None:
        bel = ET.Element("bounds", minlat=str(s), minlon=str(w), maxlat=str(n), maxlon=str(e))
        root.insert(0, bel)
        raw = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    return raw


def summarize(osm_bytes_or_path):
    """Counts used to compare old and new maps."""
    if isinstance(osm_bytes_or_path, (bytes, bytearray)):
        root = ET.fromstring(osm_bytes_or_path)
    else:
        root = ET.parse(osm_bytes_or_path).getroot()
    ways = root.findall("way")
    walk = 0
    names = set()
    for w in ways:
        tags = {t.get("k"): t.get("v") for t in w.findall("tag")}
        if tags.get("highway") in WALKABLE:
            walk += 1
        if tags.get("name"):
            names.add(tags["name"])
    return {"nodes": len(root.findall("node")), "ways": len(ways), "walkable_ways": walk, "named": len(names)}


def check_graph_loads(osm_path):
    """Return (ok, message). Uses osmnx like the route optimizer; skipped if osmnx is missing."""
    try:
        import osmnx as ox
    except Exception:
        return True, "osmnx not installed here - skipped the graph check"
    try:
        g = ox.graph_from_xml(osm_path, simplify=False, retain_all=True)
    except Exception as exc:
        return False, f"could not build a walking graph: {exc}"
    if g.number_of_nodes() == 0 or g.number_of_edges() == 0:
        return False, "the walking graph is empty"
    return True, f"walking graph OK ({g.number_of_nodes()} nodes, {g.number_of_edges()} edges)"


def refresh(campus=None, dry_run=False, urlopen=urllib.request.urlopen, export_graph=True, log=print,
            files=None):
    files = files or get_campus_files(campus=campus)
    osm_path = files["osm_file"]
    if not os.path.exists(osm_path):
        log(f"[Map] {osm_path} not found.")
        return 2
    bounds = read_bounds(osm_path)
    log(f"[Map] Campus: {files['display_name']}  area S{bounds[0]:.5f} W{bounds[1]:.5f} N{bounds[2]:.5f} E{bounds[3]:.5f}")
    try:
        raw = download_osm(bounds, urlopen=urlopen, log=log)
    except Exception as exc:
        log(f"[Map] Download failed ({exc}). Check the internet connection (phone hotspot data). Old map kept.")
        return 3
    try:
        new = summarize(raw)
    except ET.ParseError as exc:
        log(f"[Map] Downloaded data is not valid OSM XML ({exc}). Old map kept.")
        return 4
    old = summarize(osm_path)
    log(f"[Map] Old map: {old['ways']} ways ({old['walkable_ways']} walkable), {old['nodes']} nodes")
    log(f"[Map] New map: {new['ways']} ways ({new['walkable_ways']} walkable), {new['nodes']} nodes")
    if new["walkable_ways"] == 0:
        log("[Map] The new map has no walkable paths. Old map kept.")
        return 4

    tmp = f"{osm_path}.download"
    with open(tmp, "wb") as f:
        f.write(raw)
    ok, msg = check_graph_loads(tmp)
    log(f"[Map] Check: {msg}")
    if not ok:
        os.remove(tmp)
        log("[Map] Old map kept.")
        return 5
    if dry_run:
        os.remove(tmp)
        log("[Map] Dry run - old map kept.")
        return 0

    backup = f"{osm_path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.copy2(osm_path, backup)
    os.replace(tmp, osm_path)
    log(f"[Map] Installed the new map. Backup of the old one: {os.path.basename(backup)}")

    exporter = os.path.join(ROOT, "tools", "export_campus_graph.py")
    if export_graph and os.path.exists(exporter):
        log("[Map] Rebuilding the campus graph file...")
        res = subprocess.run([sys.executable, exporter, "--campus", files["key"]], cwd=ROOT)
        if res.returncode != 0:
            log("[Map] Graph export reported an error - Jarvis still routes on the new .osm file.")
    log("[Map] Done. Restart Jarvis to use the new map.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download the latest OpenStreetMap data for a campus.")
    parser.add_argument("--campus", default=None, help="'siddaganga_mutt' (default from config.json) or 'college'")
    parser.add_argument("--dry-run", action="store_true", help="Download and check, but keep the old map")
    args = parser.parse_args(argv)
    return refresh(campus=args.campus, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
