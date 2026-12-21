import cv2
import pyttsx3
import os
import threading
import time
from datetime import datetime
import argparse
import hashlib
import torch
import sys
import logging
import math
import queue
import urllib.request
import asyncio
import csv
import heapq
import tempfile
import edge_tts
from collections import deque
from itertools import count
from voice_engine import (
    VoiceEngine,
    build_nav_command_grammar,
    ensure_critical_warning_beep_file,
    ensure_listening_beep_file,
    format_voice_failure_console,
    format_voice_failure_reply,
    play_critical_warning_beep,
    play_listening_beep,
    resolve_wake_phrase,
)
from compass_heading import HeadingProvider
try:
    from tools.adb_gps_bridge import resolve_adb_path as find_adb_path
except ImportError:
    find_adb_path = lambda: "adb"
from gps_receiver import (
    GPS_FILENAME,
    ensure_gps_receiver,
    get_best_recent_location,
    get_current_location,
    get_gpslogger_url,
    get_lan_ips,
    start_gps_server,
)
from audio_beacon import AudioBeacon
from api_keys import get_gemini_api_key
from risk_scoring import RiskScoringEngine
from hazard_database import HazardDatabase
from route_optimizer import RouteOptimizer, compute_calibrated_step_length
from turn_by_turn import TurnByTurnNavigator, format_landmark_ref, format_road_name
from turn_by_turn_core import (
    DEFAULT_UNMATCHED_LOG_PATH,
    NAV_STEP_VALUES,
    log_unmatched_command,
    quantize_nav_steps,
)
from floor_tracker import FloorTracker
from ultralytics import YOLO
from gtts import gTTS
import pygame
import uuid
import numpy as np

# TensorRT 8.2 (Jetson Nano, JetPack 4) still uses np.bool, which numpy >= 1.24 removed.
# Restore the old alias so YOLO .engine files load; harmless on the laptop.
if not hasattr(np, "bool"):
    np.bool = bool
import re
import json

# Link the 3D Vision modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'Vision'))
try:
    from perception.depth import DepthEstimator
    DEPTH_IMPORT_ERROR = None
except Exception as _depth_exc:  # transformers missing/too old (e.g. Jetson Nano container)
    DepthEstimator = None
    DEPTH_IMPORT_ERROR = _depth_exc
from perception.distance_engine import DistanceEngine
from perception.free_space_engine import FreeSpaceEngine
from perception.stair_detector import StairDetector
from haptics import HapticFeedback
from camera_health import (
    CameraHealthMonitor,
    HEALTHY as CAM_HEALTHY,
    TOO_DARK as CAM_TOO_DARK,
    STATE_MESSAGES as CAM_STATE_MESSAGES,
    CLEAR_MESSAGE as CAM_CLEAR_MESSAGE,
    draw_camera_health_hud,
)

def parse_args(argv=None):
    """Parse CLI flags for display mode, camera URL, microphone, and wake debug."""
    parser = argparse.ArgumentParser(description="Jarvis Navigation Assistant")
    parser.add_argument("--show", dest="show", action="store_true", default=None, help="Display annotated Jarvis View window (default)")
    parser.add_argument("--no-show", "--headless", dest="show", action="store_false", help="Disable Jarvis View display window for headless low-latency mode")
    parser.add_argument("--camera", type=str, default=None, help="Camera stream URL (overrides config.json camera_url)")
    parser.add_argument("--mic", type=str, default=None, help="Microphone device index or name substring, 'phone' for the phone's mic via IP Webcam, or an audio URL (overrides config.json microphone)")
    parser.add_argument("--wake-engine", type=str, default=None, help="Wake engine: 'vosk' (default), 'porcupine', 'oww', or 'whisper'")
    parser.add_argument("--wake-phrase", type=str, default=None, help="Bundled openWakeWord fallback phrase/model (hey_jarvis, alexa, hey_mycroft)")
    parser.add_argument("--wake-model", type=str, default=None, help="Custom openWakeWord .onnx/.tflite model path (overrides config.json wake_model_path)")
    parser.add_argument("--nav-only", dest="nav_only", action="store_true", default=None, help="Navigation-only mode (disable Gemini & 8s follow-up; keep obstacle alerts + Vosk grammar)")
    parser.add_argument("--no-nav-only", dest="nav_only", action="store_false", help="Enable full Gemini + follow-up mode (overrides nav_only in config.json)")
    parser.add_argument("--no-camera", dest="no_camera", action="store_true", default=False, help="Skip camera, YOLO, and depth models (GPS + voice + TTS navigation only)")
    parser.add_argument("--campus", type=str, default=None, help="Active campus: 'siddaganga_mutt' (default) or 'college'")
    parser.add_argument("--jetson", dest="jetson", action="store_true", default=None, help="Use the Jetson profile (TensorRT, lighter depth, Vosk instead of Whisper). Auto-detected on a Jetson")
    parser.add_argument("--no-jetson", dest="jetson", action="store_false", help="Force the laptop profile even on a Jetson")
    parser.add_argument("--debug-wake", dest="debug_wake", action="store_true", default=False, help="Print live wake diagnostics and speech-end-to-wake delay")
    parser.add_argument("--gps-port", type=str, default=None, help="USB GPS serial port, e.g. /dev/ttyUSB0. 'auto' (default) searches for one, 'off' uses only the phone GPS")
    parser.add_argument("--gps-baud", type=int, default=None, help="USB GPS baud rate (default: detected automatically)")
    parser.add_argument("--goto", type=str, default=None, help="Demo: start navigating to this place by itself as soon as GPS is good (e.g. --goto \"rice mill\"). Uses the phone GPS only")
    args, _unknown = parser.parse_known_args(argv)
    return args


def resolve_active_campus(args, config_data):
    """Return resolved campus file metadata from CLI --campus override or config.json active_campus."""
    cli_campus = getattr(args, "campus", None) if args is not None else None
    return get_campus_files(campus=cli_campus, config_data=config_data)


def resolve_nav_only(args, config_data, device=None):
    """
    Return CLI --nav-only/--no-nav-only override if supplied, otherwise the device profile's
    nav_only (Jetson: vision mode), otherwise config nav_only.
    """
    cli_val = getattr(args, "nav_only", None) if args is not None else None
    if cli_val is not None:
        return bool(cli_val)
    if device and device.get("nav_only") is not None:
        return bool(device["nav_only"])
    return get_nav_only(config_data)


def phone_audio_url(camera_url):
    """IP Webcam microphone URL from the camera URL: http://PHONE:8080/video -> http://PHONE:8080/audio.wav"""
    from urllib.parse import urlsplit

    parts = urlsplit(str(camera_url or "").strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    return f"{parts.scheme}://{parts.netloc}/audio.wav"


def resolve_phone_microphone(mic, camera_url):
    """Turn --mic phone into the phone's audio stream URL (other values are returned unchanged)."""
    if isinstance(mic, str) and mic.strip().lower() == "phone":
        url = phone_audio_url(camera_url)
        if url is None:
            print("[Voice] --mic phone needs the phone camera URL (--camera http://PHONE-IP:8080/video).")
            return "auto"
        return url
    return mic


def resolve_microphone(args, config_data):
    """Return CLI --mic override (parsed as int if numeric) or config microphone."""
    cli_mic = getattr(args, "mic", None) if args is not None else None
    raw = cli_mic if (cli_mic is not None and str(cli_mic).strip() != "") else get_microphone(config_data)
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    return s


def resolve_show_window(args, config_data):
    """Return CLI --show/--no-show override if supplied, otherwise config show_window (default True)."""
    cli_show = getattr(args, "show", None) if args is not None else None
    if cli_show is not None:
        return bool(cli_show)
    return get_show_window(config_data)


def resolve_camera_url(args, config_data):
    """Return CLI --camera override if supplied, otherwise config camera_url."""
    cli_url = getattr(args, "camera", None) if args is not None else None
    if cli_url and str(cli_url).strip():
        return str(cli_url).strip()
    return get_camera_url(config_data)

# Dynamic navigation class mapper
def build_nav_class_names(nav_names):
    """Dynamically map nav_model classes to canonical obstacle labels (ignoring traffic lights)."""
    if not nav_names:
        return {}
    mapped = {}
    for cls_id, raw_name in nav_names.items():
        name_lower = str(raw_name).lower().strip()
        if ("green" in name_lower or "red" in name_lower or "yellow" in name_lower) and ("light" in name_lower or "traffic" in name_lower):
            continue
        elif "door" in name_lower:
            mapped[cls_id] = "door"
        elif "sidewalk" in name_lower or "side_walk" in name_lower:
            mapped[cls_id] = "sidewalk"
        elif "pothole" in name_lower:
            mapped[cls_id] = "pothole"
        elif "stair" in name_lower:
            mapped[cls_id] = "stair"
        else:
            mapped[cls_id] = name_lower.replace("_", " ")
    return mapped

def unpack_yolo_box(box):
    """Unpack YOLO box coordinates, class, track id, and confidence into Python primitives."""
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    coords = (float(x1), float(y1), float(x2), float(y2))
    cls_id = int(box.cls[0].item())
    obj_id = int(box.id[0].item()) if box.id is not None else -1
    conf = float(box.conf[0].item()) if getattr(box, "conf", None) is not None else 1.0
    return coords, cls_id, obj_id, conf

def compute_camera_motion(all_boxes, last_frame_object_centers, frame_width):
    """Compute horizontal median shift across tracked objects using Python floats."""
    x_shifts = []
    all_object_centers = {}
    for coords, _obs_type, obj_id in all_boxes:
        if obj_id != -1:
            x1, _, x2, _ = coords
            cx = float((x1 + x2) / 2.0)
            all_object_centers[obj_id] = cx
            if obj_id in last_frame_object_centers:
                x_shifts.append(float(cx - last_frame_object_centers[obj_id]))

    median_shift = float(np.median(x_shifts)) if x_shifts else 0.0
    significant_camera_motion = abs(median_shift) > (frame_width * 0.05)
    return significant_camera_motion, all_object_centers

def update_object_history(object_history, obj_id, obs_type, box_area, center_x, frame_count, frame_width, significant_camera_motion):
    """Update tracked object area/center history as Python floats and detect receding/passing."""
    moving_away = False
    passing_safely = False

    if obj_id != -1 and obs_type in ['car', 'person', 'bicycle', 'motorcycle', 'bus', 'truck']:
        if obj_id not in object_history:
            object_history[obj_id] = {"areas": deque(maxlen=8), "xs": deque(maxlen=8), "last_seen": frame_count}

        hist = object_history[obj_id]
        hist["last_seen"] = frame_count
        hist["areas"].append(float(box_area))
        hist["xs"].append(float(center_x))

        # Need at least 5 frames of history for logic
        if not significant_camera_motion and len(hist["areas"]) >= 5:
            # 1. moving_away: last 4 areas each < 0.97 * previous
            areas = list(hist["areas"])[-5:]
            shrinking = True
            for i in range(1, 5):
                if areas[i] >= areas[i-1] * 0.97:
                    shrinking = False
                    break
            moving_away = shrinking

            # 2. passing_safely
            xs = list(hist["xs"])[-5:]
            # Monotonic shift in one direction
            dxs = [xs[i] - xs[i-1] for i in range(1, 5)]
            is_monotonic = all(d > 0 for d in dxs) or all(d < 0 for d in dxs)

            if is_monotonic:
                total_shift = abs(xs[-1] - xs[-5])
                is_wide_shift = total_shift > (frame_width * 0.10)

                # Outside central band and moving further out
                is_outside = (xs[-1] < frame_width * 0.35) or (xs[-1] > frame_width * 0.65)
                moving_out = (xs[-1] - xs[-2]) * (xs[-1] - (frame_width / 2.0)) > 0

                # Not growing (last area not > 1.05 * first area)
                not_growing = areas[-1] <= areas[-5] * 1.05

                passing_safely = is_wide_shift and is_outside and moving_out and not_growing

    return moving_away, passing_safely


class ObstacleStabilizer:
    """
    Hysteresis filter preventing spoken obstacle flip-flop when competing objects alternate,
    plus absence debounce (>= clear_delay_s before 'Path is clear.') and same-hazard
    cooldown (no repeat within repeat_cooldown unless the obstacle gets closer).
    """

    def __init__(
        self,
        streak_required=5,
        urgent_steps=2,
        risk_margin=0.20,
        repeat_cooldown=10.0,
        hazard_cooldown=1.5,
        clear_delay_s=3.0,
    ):
        self.streak_required = int(streak_required)
        self.urgent_steps = int(urgent_steps)
        self.risk_margin = float(risk_margin)
        self.repeat_cooldown = float(repeat_cooldown)
        self.hazard_cooldown = float(hazard_cooldown)
        self.clear_delay_s = float(clear_delay_s)
        self.reset()

    def reset_active(self):
        self.current = None
        self.challenger_type = None
        self.challenger_streak = 0

    def reset(self):
        self.reset_active()
        self._last_seen_time = None
        self._absent_since = None
        self.last_spoken_obstacle = ""
        self.last_spoken_distance = 0
        self.last_spoken_time = -1e9

    def update(
        self,
        detected,
        obs_type=None,
        steps=0,
        location="ahead",
        command="Stop",
        risk_score=0.0,
        time_since_last_spoken=0.0,
        fallback_candidate=None,
        now=None,
    ):
        cur_now = time.time() if now is None else float(now)
        if not detected or not obs_type:
            if self._absent_since is None:
                self._absent_since = cur_now
            self.reset_active()
            return False, None

        self._last_seen_time = cur_now
        self._absent_since = None

        top = {
            "obs_type": obs_type,
            "steps": int(steps),
            "location": location,
            "command": command,
            "risk_score": float(risk_score),
        }

        if self.current is None:
            self.current = top
            self.challenger_type = None
            self.challenger_streak = 0
            return True, dict(self.current)

        if obs_type == self.current["obs_type"]:
            self.current = top
            self.challenger_type = None
            self.challenger_streak = 0
            return True, dict(self.current)

        if self.challenger_type == obs_type:
            self.challenger_streak += 1
        else:
            self.challenger_type = obs_type
            self.challenger_streak = 1

        if fallback_candidate is not None:
            self.current = dict(fallback_candidate)

        allow_switch = (
            (self.challenger_streak >= self.streak_required)
            or (top["steps"] <= self.urgent_steps)
            or (top["risk_score"] > self.current["risk_score"] * (1.0 + self.risk_margin))
            or (time_since_last_spoken >= self.repeat_cooldown)
        )
        if allow_switch:
            self.current = top
            self.challenger_type = None
            self.challenger_streak = 0
            return True, dict(self.current)

        return True, dict(self.current)

    def evaluate_alert(
        self,
        detected,
        obs_type=None,
        steps=0,
        location="ahead",
        command="Stop",
        risk_score=0.0,
        fallback_candidate=None,
        now=None,
        safe_floor_ok=True,
        has_bad_floor=False,
        zero_step_silenced=False,
        muted_while_listening=False,
        suppress_clear=False,
    ):
        """
        Decide what alert/clear action (if any) to emit on the current frame.
        Enforces:
          - Same hazard is NOT repeated within repeat_cooldown (10 s) unless closer.
          - Hazard must stay continuously absent >= clear_delay_s (3 s) before 'Path is clear.'.
          - When muted_while_listening=True, only 'Stop ...' critical alerts trigger (haptic-only).
        """
        cur_now = time.time() if now is None else float(now)
        detected_out, stabilized = self.update(
            detected,
            obs_type=obs_type,
            steps=steps,
            location=location,
            command=command,
            risk_score=risk_score,
            time_since_last_spoken=(cur_now - self.last_spoken_time),
            fallback_candidate=fallback_candidate,
            now=cur_now,
        )

        if detected_out and stabilized is not None:
            o_type = stabilized["obs_type"]
            o_steps = int(stabilized["steps"])
            o_loc = stabilized["location"]
            o_cmd = stabilized["command"]
            elapsed = cur_now - self.last_spoken_time
            same_hazard = (o_type == self.last_spoken_obstacle)
            got_closer = same_hazard and (o_steps < self.last_spoken_distance)
            is_urgent = (
                (o_steps <= self.urgent_steps and o_type != "Path Blocked")
                or (o_type == "stairs down" and o_steps <= 2)
            )

            should_speak = False
            preempt = False
            if same_hazard:
                if got_closer and (is_urgent or elapsed >= self.hazard_cooldown):
                    should_speak = True
                    preempt = is_urgent
                elif elapsed >= self.repeat_cooldown:
                    should_speak = True
                    preempt = is_urgent
            else:
                if is_urgent:
                    should_speak = True
                    preempt = True
                elif elapsed >= self.hazard_cooldown:
                    should_speak = True

            if not should_speak:
                return {"action": "none", "stabilized": stabilized, "msg": "", "haptic_only": False, "preempt": False}

            if o_type == "Path Blocked":
                msg = "Caution, surface change ahead."
            elif o_steps == 0:
                msg = f"{o_cmd}, {o_type.lower()} {o_loc}, very close."
            else:
                spoken_steps = min(o_steps, 10)
                step_word = "step" if spoken_steps == 1 else "steps"
                msg = f"{o_cmd}, {o_type.lower()} {o_loc}, {spoken_steps} {step_word}."

            is_critical_stop = str(o_cmd or "").strip().lower().startswith("stop") or msg.lower().startswith("stop")
            if muted_while_listening:
                if not is_critical_stop:
                    return {
                        "action": "suppressed_listening",
                        "stabilized": stabilized,
                        "msg": msg,
                        "haptic_only": False,
                        "preempt": False,
                    }
                self.last_spoken_time = cur_now
                self.last_spoken_obstacle = o_type
                self.last_spoken_distance = o_steps
                return {
                    "action": "hazard",
                    "stabilized": stabilized,
                    "msg": msg,
                    "haptic_only": True,
                    "preempt": False,
                }

            self.last_spoken_time = cur_now
            self.last_spoken_obstacle = o_type
            self.last_spoken_distance = o_steps
            return {
                "action": "hazard",
                "stabilized": stabilized,
                "msg": msg,
                "haptic_only": bool(zero_step_silenced),
                "preempt": bool(preempt and not zero_step_silenced),
            }

        if muted_while_listening:
            return {"action": "suppressed_listening", "stabilized": None, "msg": "", "haptic_only": False, "preempt": False}

        had_active_hazard = bool(self.last_spoken_obstacle) and (self.last_spoken_obstacle != "Clear")
        absent_duration = (cur_now - self._absent_since) if self._absent_since is not None else 0.0
        if (not suppress_clear) and had_active_hazard and safe_floor_ok and (not has_bad_floor) and (absent_duration >= self.clear_delay_s):
            self.last_spoken_obstacle = "Clear"
            self.last_spoken_distance = 0
            return {
                "action": "clear",
                "stabilized": None,
                "msg": "Path is clear.",
                "haptic_only": False,
                "preempt": False,
            }

        return {"action": "none", "stabilized": None, "msg": "", "haptic_only": False, "preempt": False}


def route_user_command(
    question,
    navigator,
    loc=None,
    calibration_active=False,
    nav_only=False,
    voice_confidence=None,
    heading=None,
    force_confirm=False,
    heard_text=None,
):
    """
    Route a user query explicitly to calibration, turn-by-turn navigation, or Gemini.
    Only explicit navigation patterns trigger TurnByTurnNavigator; in nav_only mode,
    nothing ever routes to Gemini.
    Returns (route_target, payload):
      - ('calibrate_start', None)
      - ('calibrate_done', None)
      - ('nav', list_of_messages)
      - ('gemini', None)
    """
    q_lower = " ".join(str(question or "").lower().strip().split())
    if not q_lower:
        if nav_only:
            return "nav", ["Say take me to, then a place name.", "Or say list places."]
        return "gemini", None

    if re.search(r"\bcalibrate\s+steps?\b", q_lower):
        return "calibrate_start", None

    if calibration_active and re.search(r"\bdone\b", q_lower):
        return "calibrate_done", None

    try:
        handled_nav, nav_msgs = navigator.handle_command(
            question,
            loc=loc,
            voice_confidence=voice_confidence,
            heading=heading,
            force_confirm=force_confirm,
            heard_text=heard_text,
        )
    except TypeError:
        try:
            handled_nav, nav_msgs = navigator.handle_command(
                question,
                loc=loc,
                voice_confidence=voice_confidence,
                heading=heading,
            )
        except TypeError:
            try:
                handled_nav, nav_msgs = navigator.handle_command(question, loc=loc, voice_confidence=voice_confidence)
            except TypeError:
                handled_nav, nav_msgs = navigator.handle_command(question, loc=loc)
    if handled_nav:
        if nav_only and nav_msgs == ["I don't know that place."]:
            return "nav", ["I don't know that place.", "Say list places to hear them."]
        return "nav", nav_msgs

    if nav_only:
        log_unmatched_command(
            question,
            best_guess="",
            confidence=voice_confidence,
            yes_no="",
            log_path=getattr(navigator, "unmatched_log_path", DEFAULT_UNMATCHED_LOG_PATH),
        )
        return "nav", ["Say take me to, then a place name.", "Or say list places."]

    return "gemini", None

# Ensure the script runs in its own directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Load configuration via shared config manager
from config_manager import (
    load_config,
    save_config,
    get_active_mode,
    get_active_profile,
    set_active_mode,
    get_step_length,
    set_step_length,
    get_nav_only,
    get_nav_tuning,
    get_active_campus,
    get_campus_files,
    get_camera_url,
    get_show_window,
    get_microphone,
    get_wake_phrase,
    get_wake_model_path,
    get_wake_fallback_enabled,
    get_wake_threshold,
    get_vad_min_rms,
    get_wake_engine,
    get_wake_keyword,
    get_picovoice_key,
    get_porcupine_sensitivity,
    get_vosk_model_dir,
    get_vosk_grammar,
    get_vosk_debounce_s,
    get_whisper_chunk_s,
    resolve_device_settings,
)

APP_CONFIG = load_config()
DEBUG_DEPTH = APP_CONFIG.get("debug_depth", False) or os.environ.get("DEBUG_DEPTH", "false").lower() in ("1", "true")
DEBUG_STAIRS = APP_CONFIG.get("debug_stairs", False) or os.environ.get("DEBUG_STAIRS", "false").lower() in ("1", "true")

# Disable ultralytics logging
logging.getLogger("ultralytics").setLevel(logging.ERROR)

# Initialize pygame mixer for audio
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
AUDIO_OUTPUT_ERROR = None
try:
    pygame.mixer.init()
except Exception as _audio_exc:  # no speaker/headset (e.g. Jetson without a USB headset)
    AUDIO_OUTPUT_ERROR = _audio_exc
    print(
        f"[Audio] No speaker or headset found ({_audio_exc}). Jarvis keeps running and prints "
        "what it would say as [Silent]. Plug in a USB headset and restart Jarvis for sound."
    )

# Queue & disk cache for TTS (priority: 0=hazard, 1=system/QA, 2=navigation)
PRIORITY_HAZARD = 0
PRIORITY_SYSTEM = 1
PRIORITY_NAV = 2
TTS_CACHE_DIR = "tts_cache"
DEFAULT_TTS_FALLBACK_LOG_PATH = os.path.join("logs", "tts_fallback.csv")
EDGE_TTS_VOICE = "en-US-JennyNeural"
EDGE_TTS_RATE = "+25%"
tts_queue = queue.PriorityQueue()
_tts_seq = count()
tts_playback_lock = threading.Lock()
_tts_fallback_log_lock = threading.Lock()
_active_offline_engine = None
current_tts_priority = 99
last_hazard_spoken_time = 0.0
_voice_listening_lock = threading.Lock()
_voice_listening_active = False
_active_haptics = None


def set_voice_listening(active):
    """Pause non-critical speech while wake-word capture or yes/no confirmation is active."""
    global _voice_listening_active
    with _voice_listening_lock:
        _voice_listening_active = bool(active)


def is_voice_listening():
    """Return True while command capture or yes/no confirmation is active."""
    with _voice_listening_lock:
        return bool(_voice_listening_active)


def _trigger_critical_haptic_or_beep(haptics_obj, cache_dir=TTS_CACHE_DIR):
    """
    Trigger both haptic motors for critical 'Stop' alerts during voice capture.
    When haptics run in stub mode (e.g. on a laptop without RPi.GPIO), play a
    short sharp warning beep instead of speech so the user is still warned.
    """
    if haptics_obj is not None:
        try:
            haptics_obj.trigger_both()
        except Exception:
            pass
    if haptics_obj is None or not getattr(haptics_obj, "enabled", False):
        play_critical_warning_beep(cache_dir=cache_dir)

def get_tts_cache_path(phrase, cache_dir=TTS_CACHE_DIR):
    """Return a deterministic MP3 path for a normalized phrase in cache_dir."""
    norm = " ".join(str(phrase).strip().split())
    digest = hashlib.sha1(norm.lower().encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^a-z0-9]+", "_", norm.lower()).strip("_")[:32] or "phrase"
    return os.path.join(cache_dir, f"{slug}_{digest}.mp3")


def _load_spoken_destinations(destinations_path="destinations.json"):
    """Load (spoken_name, is_water) tuples from destinations.json."""
    if not destinations_path or not os.path.exists(destinations_path):
        resolved = os.path.join(os.path.dirname(os.path.abspath(__file__)), "destinations.json")
        if os.path.exists(resolved):
            destinations_path = resolved
        else:
            return []
    try:
        with open(destinations_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_list = data.get("destinations", []) if isinstance(data, dict) else data
        out = []
        for item in raw_list:
            sn = str(item.get("spoken_name") or item.get("osm_name") or "").strip()
            if sn:
                out.append((sn, item.get("natural") == "water"))
        return out
    except Exception as exc:
        print(f"[TTS Cache] Failed reading destinations from '{destinations_path}': {exc}")
        return []


def resolve_goto_destination(name, destinations_path="destinations.json"):
    """Return the spoken name of the destination matching `name` (spoken name, OSM name or alias), else None."""
    want = " ".join(str(name or "").lower().split())
    if not want:
        return None
    try:
        with open(destinations_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    items = data.get("destinations", []) if isinstance(data, dict) else data
    for item in items:
        names = [item.get("spoken_name"), item.get("osm_name")] + list(item.get("aliases") or [])
        if want in {" ".join(str(n).lower().split()) for n in names if n}:
            return str(item.get("spoken_name") or item.get("osm_name"))
    return None


def _load_destination_aliases(destinations_path="destinations.json"):
    """Load lowercase destination aliases (e.g. 'city library', 'dining') from destinations.json."""
    if not destinations_path or not os.path.exists(destinations_path):
        resolved = os.path.join(os.path.dirname(os.path.abspath(__file__)), "destinations.json")
        if os.path.exists(resolved):
            destinations_path = resolved
        else:
            return []
    try:
        with open(destinations_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_list = data.get("destinations", []) if isinstance(data, dict) else data
        aliases = []
        seen = set()
        for item in raw_list:
            for a in item.get("aliases", []):
                clean = " ".join(str(a or "").strip().lower().split())
                if clean and clean not in seen:
                    seen.add(clean)
                    aliases.append(clean)
        return aliases
    except Exception:
        return []


def _load_campus_road_names(graph_path="campus_graph.json"):
    """Load unique formatted road names from campus_graph.json edges."""
    if not graph_path or not os.path.exists(graph_path):
        resolved = os.path.join(os.path.dirname(os.path.abspath(__file__)), "campus_graph.json")
        if os.path.exists(resolved):
            graph_path = resolved
        else:
            return []
    try:
        with open(graph_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        roads = set()
        for edge in data.get("edges", []):
            formatted = format_road_name(edge.get("name"))
            if formatted:
                roads.add(formatted)
        return sorted(roads)
    except Exception as exc:
        print(f"[TTS Cache] Failed reading road names from '{graph_path}': {exc}")
        return []


def _recorded_landmark_names(routes_dir):
    """Landmark names typed while recording routes (tools/record_route.py), for the voice cache."""
    if not routes_dir:
        return []
    try:
        from recorded_routes import load_landmark_names

        return load_landmark_names(routes_dir)
    except Exception as exc:
        print(f"[TTS Cache] Failed reading recorded route landmarks from '{routes_dir}': {exc}")
        return []


def build_nav_vocabulary(destinations_path="destinations.json", graph_path="campus_graph.json", routes_dir=None):
    """
    Build the fixed campus navigation phrase & fragment set for tts_cache:
    - 'In N steps, turn left/right' (plus U-turn) for N in 1-30 and 40-500 by tens
    - 'Turn left/right now', 'Continue straight', 'Recalculating.', 'Waiting for location.',
      'Navigation is only available inside Siddaganga Mutt.', 'Starting.', 'N steps.'
    - Every building in destinations.json: '<building>.', 'You have arrived at <building>.',
      'to <building>.', '<building> entrance.', water tank caution, and Gadduge disambiguation
    - Every named road in campus_graph.json: 'onto <road>.'
    """
    phrases = {
        "Turn left now.",
        "Turn right now.",
        "Make a U-turn now.",
        "Turn left.",
        "Turn right.",
        "Turn around.",
        "Keep turning left.",
        "Keep turning right.",
        "Bear left.",
        "Bear right.",
        "Make a U-turn.",
        "Walk straight.",
        "Continue straight.",
        "to the next turn.",
        "From you.",
        "Starting.",
        "Recalculating.",
        "I can't find a path from here. Move to the nearest road and try again.",
        "Waiting for location.",
        "Waiting for GPS.",
        "GPS signal too weak. Move to open sky and try again.",
        "Compass readings are unstable. Calibrate compass.",
        "Compass not available.",
        "Navigation is only available inside Siddaganga Mutt.",
        "Navigation is only available inside Siddaganga Institute of Technology.",
        "You have left Siddaganga Mutt.",
        "You have left Siddaganga Institute of Technology.",
        "Siddaganga Mutt.",
        "Siddaganga Institute of Technology.",
        "You are about.",
        "outside Siddaganga Mutt.",
        "outside Siddaganga Institute of Technology.",
        "Navigation stopped.",
        "I don't know that place.",
        "No active navigation.",
        "Straight ahead.",
        "To your left.",
        "To your right.",
        "Behind you.",
        "Caution: water tank ahead.",
        "Stop here.",
        "Water tank ahead in about 20 steps, slow down.",
        "Say take me to, then a place name.",
        "Or say list places.",
        "Say list places to hear them.",
        "Say list places, or take me to, then a place.",
        "Say the command again.",
        "GPS connected.",
        "GPS not connected.",
        "GPS not connected, I can't tell where you are yet.",
        "Audio beacon on.",
        "Audio beacon off.",
        "Callouts on.",
        "Callouts off.",
    }

    for n in NAV_STEP_VALUES:
        step_word = "step" if n == 1 else "steps"
        phrases.add(f"{n} {step_word}.")
        phrases.add(f"In {n} {step_word}, turn left.")
        phrases.add(f"In {n} {step_word}, turn right.")
        phrases.add(f"In {n} {step_word}, make a U-turn.")

    for hr in range(1, 13):
        phrases.add(f"{hr} o'clock.")

    spoken_dests = _load_spoken_destinations(destinations_path)
    for building, is_water in spoken_dests:
        phrases.add(f"{building}.")
        phrases.add(f"{building} is at.")
        phrases.add(f"to {building}.")
        phrases.add(f"Did you mean {building}? Say yes or no.")
        phrases.add(f"Take you to {building}? Say yes or no.")
        if is_water:
            phrases.add(f"You are near {building}.")
            phrases.add(f"You are near {building}. Caution: water tank ahead. Stop here.")
        else:
            phrases.add(f"You have arrived at {building}.")
            phrases.add(f"{building} entrance.")
            phrases.add(f"{building} entrance is right in front of you.")
        lm_ref = format_landmark_ref(building)
        if lm_ref:
            phrases.add(f"after {lm_ref}.")
            phrases.add(f"Passing {lm_ref} on your left.")
            phrases.add(f"Passing {lm_ref} on your right.")
            phrases.add(f"Passing {lm_ref} ahead.")
    phrases.add("Say the place name again.")

    for cmd in (
        "where am i",
        "how far",
        "repeat",
        "stop navigation",
        "list places",
        "beacon on",
        "beacon off",
        "callouts on",
        "callouts off",
    ):
        phrases.add(f"Did you mean {cmd}? Say yes or no.")

    for alias in _load_destination_aliases(destinations_path):
        phrases.add(f"Did you mean {alias}? Say yes or no.")

    if spoken_dests:
        names = ", ".join(b for b, _w in spoken_dests)
        phrases.add(f"Campus destinations are: {names}.")
    for m_val in list(range(1, 31)) + list(range(40, 501, 10)) + list(range(600, 5001, 100)):
        phrases.add(f"{m_val} {'metre' if m_val == 1 else 'metres'}.")

    gadduges = [b for b, _w in spoken_dests if "gadduge" in b.lower()]
    if len(gadduges) >= 2:
        phrases.add(f"Did you mean {gadduges[0]} or {gadduges[1]}?")
        phrases.add(f"Did you mean {gadduges[1]} or {gadduges[0]}?")

    for road_name in _load_campus_road_names(graph_path):
        phrases.add(f"onto {road_name}.")

    # Landmarks the helper typed while recording a route ("Passing the notice board on your left.")
    for lm_name in _recorded_landmark_names(routes_dir):
        lm_ref = format_landmark_ref(lm_name)
        if lm_ref:
            phrases.add(f"after {lm_ref}.")
            phrases.add(f"Passing {lm_ref} on your left.")
            phrases.add(f"Passing {lm_ref} on your right.")
            phrases.add(f"Passing {lm_ref} ahead.")

    return sorted(phrases)


def _step_fragment(steps):
    q_n = quantize_nav_steps(steps)
    return f"{q_n} {'step' if q_n == 1 else 'steps'}."


def decompose_tts_fragments(sentence, cache_dir=TTS_CACHE_DIR):
    """
    Decompose a single sentence into pre-cached navigation fragments when possible so
    longer navigation prompts play from tts_cache without network latency.
    Returns [sentence] unchanged when exact match is already cached or outside the set.
    """
    norm = " ".join(str(sentence).strip().split())
    if not norm:
        return []

    direct = get_tts_cache_path(norm, cache_dir=cache_dir)
    if os.path.exists(direct) and os.path.getsize(direct) > 0:
        return [norm]

    # "<N> steps." (quantize N > 30 into 40..500 by tens)
    m = re.match(r"^(\d+)\s+steps?\.?$", norm, flags=re.IGNORECASE)
    if m:
        return [_step_fragment(int(m.group(1)))]

    # "<N> steps to <building>."
    m = re.match(r"^(\d+)\s+steps?\s+to\s+(.+?)\.?$", norm, flags=re.IGNORECASE)
    if m:
        return [_step_fragment(int(m.group(1))), f"to {m.group(2).strip()}."]

    # "Walk straight, <N> steps <target>."
    m = re.match(
        r"^Walk straight,\s+(\d+)\s+steps?\s+(to\s+.+?)\.?$",
        norm,
        flags=re.IGNORECASE,
    )
    if m:
        return ["Walk straight.", _step_fragment(int(m.group(1))), f"{m.group(2).strip()}."]

    # "<building> is at <H> o'clock, <N> steps[ from you]."
    m = re.match(
        r"^(.+?)\s+is at\s+(\d+)\s+o'clock,\s+(\d+)\s+steps?(\s+from you)?\.?$",
        norm,
        flags=re.IGNORECASE,
    )
    if m:
        bldg = m.group(1).strip()
        hr = max(1, min(12, int(m.group(2))))
        raw_n = int(m.group(3))
        step_frag = "0 steps." if raw_n == 0 else _step_fragment(raw_n)
        parts = [f"{bldg} is at.", f"{hr} o'clock.", step_frag]
        if m.group(4):
            parts.append("From you.")
        return parts

    # "In <N> steps, turn left/right/make a U-turn [onto <road>] [after <landmark>][, <H> o'clock]."
    tail_norm = norm
    clock_part = None
    m_clk = re.match(r"^(.+?),\s*(\d+)\s+o'clock\.?$", tail_norm, flags=re.IGNORECASE)
    if m_clk:
        tail_norm = m_clk.group(1).strip()
        clock_part = f"{max(1, min(12, int(m_clk.group(2))))} o'clock."
    m = re.match(
        r"^In\s+(\d+)\s+steps?,\s+(turn left|turn right|make a U-turn)(.*)$",
        tail_norm.rstrip("."),
        flags=re.IGNORECASE,
    )
    if m:
        q_n = quantize_nav_steps(int(m.group(1)))
        step_word = "step" if q_n == 1 else "steps"
        action = m.group(2).lower()
        if action == "make a u-turn":
            action = "make a U-turn"
        parts = [f"In {q_n} {step_word}, {action}."]
        rest = " ".join(m.group(3).strip().split())
        if rest:
            after_part = None
            onto_part = None
            m_after = re.split(r"\s*\bafter\s+", rest, maxsplit=1, flags=re.IGNORECASE)
            if len(m_after) == 2:
                before_after = m_after[0].strip()
                after_part = m_after[1].strip()
                if before_after.lower().startswith("onto "):
                    onto_part = before_after[5:].strip()
            elif rest.lower().startswith("onto "):
                onto_part = rest[5:].strip()
            if onto_part:
                parts.append(f"onto {onto_part}.")
            if after_part:
                parts.append(f"after {after_part}.")
        if clock_part:
            parts.append(clock_part)
        return parts

    # "Turn left/right/Make a U-turn onto <road> now."
    m = re.match(
        r"^(Turn left|Turn right|Make a U-turn)\s+onto\s+(.+?)\s+now\.?$",
        norm,
        flags=re.IGNORECASE,
    )
    if m:
        raw_act = m.group(1).lower()
        act_cap = "Make a U-turn" if "u-turn" in raw_act else raw_act.capitalize()
        return [f"{act_cap} now.", f"onto {m.group(2).strip()}."]

    # "<building> entrance, <N> steps <rel_dir>."
    m = re.match(
        r"^(.+?)\s+entrance,\s+(\d+)\s+steps?\s+(straight ahead|to your left|to your right|behind you)\.?$",
        norm,
        flags=re.IGNORECASE,
    )
    if m:
        bldg = m.group(1).strip()
        n = int(m.group(2))
        rel = m.group(3).lower()
        rel_cap = "Straight ahead." if rel == "straight ahead" else f"{rel.capitalize()}."
        return [f"{bldg} entrance.", _step_fragment(n), rel_cap]

    # "You are about <N> metres outside <campus>."
    m = re.match(r"^You are about\s+(\d+)\s+metres?\s+outside\s+(.+?)\.?$", norm, flags=re.IGNORECASE)
    if m:
        raw_m = max(1, int(m.group(1)))
        if raw_m <= 30:
            q_m = raw_m
        elif raw_m <= 500:
            q_m = min(500, max(40, int(round(raw_m / 10.0) * 10)))
        else:
            q_m = min(5000, max(600, int(round(raw_m / 100.0) * 100)))
        unit = "metre" if q_m == 1 else "metres"
        return ["You are about.", f"{q_m} {unit}.", f"outside {m.group(2).strip()}."]

    return [norm]


def build_alert_vocabulary(config_data, class_names=None, destinations_path=None, graph_path=None, routes_dir=None):
    """Build the fixed hazard, status, and campus navigation vocabulary for Edge-TTS caching."""
    campus_files = get_campus_files(config_data=config_data)
    destinations_path = destinations_path or campus_files["destinations_file"]
    graph_path = graph_path or campus_files["graph_file"]
    routes_dir = routes_dir or campus_files.get("routes_dir")
    phrases = set()
    commands = ["Stop.", "Move left.", "Move right."]
    locations = ["ahead", "left", "right"]

    obstacle_names = {
        "Wall",
        "Large structure",
        "obstacle",
        "stairs down",
        "stairs up",
        "door",
        "pothole",
    }
    modes = (config_data or {}).get("modes", {})
    for mode_prof in modes.values():
        for cls_name in mode_prof.get("valid_nav_classes", []):
            if cls_name not in ("traffic light", "stop sign"):
                obstacle_names.add(cls_name)
    if class_names:
        for obs_name in class_names.values():
            if obs_name not in ("sidewalk", "green light", "red light", "yellow light"):
                obstacle_names.add(obs_name)

    for cmd in commands:
        phrases.add(cmd)

    for obs in obstacle_names:
        for loc in locations:
            phrases.add(f"{obs.capitalize()} {loc}.")

    # Complete single-file alert sentences so hazards never play with multi-fragment gaps
    valid_cmd_loc_pairs = [
        ("Stop", "ahead"),
        ("Move right", "left"),
        ("Move left", "right"),
    ]
    for obs in obstacle_names:
        obs_lower = obs.lower()
        for cmd, loc in valid_cmd_loc_pairs:
            phrases.add(f"{cmd}, {obs_lower} {loc}, very close.")
            for step in range(1, 11):
                step_word = "step" if step == 1 else "steps"
                phrases.add(f"{cmd}, {obs_lower} {loc}, {step} {step_word}.")

    phrases.add("Very close.")
    for step in range(0, 11):
        step_word = "step" if step == 1 else "steps"
        phrases.add(f"{step} {step_word}.")

    _model_arg, _model_key, wake_display = resolve_wake_phrase((config_data or {}).get("wake_phrase", "hey_jarvis"))
    fixed_phrases = [
        "Path is clear.",
        "Caution.",
        "Caution, surface change ahead.",
        "Surface change ahead.",
        "Sidewalk curves left ahead.",
        "Sidewalk curves right ahead.",
        "Drifting right.",
        "Step left.",
        "Drifting right. Step left.",
        "Drifting left.",
        "Step right.",
        "Drifting left. Step right.",
        "Indoor mode.",
        "Outdoor mode.",
        "Mode switch error.",
        "Location not available.",
        "Microphone not available.",
        "Gemini key not set.",
        "I didn't catch that.",
        "Walk twenty steps and say done.",
        "Calibration failed, try again on a straight road.",
        "Camera is disabled in no-camera mode.",
        "Yes, sir?",
        "Shutting down.",
        "Goodbye, sir.",
        "Camera not available.",
        "Camera blocked.",
        "Too dark for the camera.",
        "Camera not updating.",
        "Phone is lying flat.",
        "Camera clear.",
        "Retrying.",
        "Initializing protocols, sir.",
        "Please wait while I load the 3D vision systems.",
        "This may take a moment.",
        "Systems online.",
        "Jarvis online.",
        "Nav only mode.",
        "Say Jarvis.",
        "Say Hey Jarvis.",
        "Say computer.",
        f"Say {wake_display}.",
        "I am scanning the area.",
        f"Say '{wake_display}' if you need my assistance.",
        "Say 'Jarvis' if you need my assistance.",
        "Say 'Hey Jarvis' if you need my assistance.",
        "Say 'computer' if you need my assistance.",
    ]
    phrases.update(fixed_phrases)
    phrases.update(build_nav_vocabulary(destinations_path=destinations_path, graph_path=graph_path, routes_dir=routes_dir))
    return sorted(phrases)

def trim_mp3_silence(mp3_path, threshold_s16=350, pad_ms=20, min_save_ms=60):
    """Strip leading and trailing silence from a cached MP3 file in-place via PyAV."""
    if not os.path.exists(mp3_path) or os.path.getsize(mp3_path) == 0:
        return False
    try:
        import av
    except ImportError:
        return False

    tmp_path = f"{mp3_path}.trim.mp3"
    try:
        in_container = av.open(mp3_path)
        resampler = av.AudioResampler(format="s16", layout="mono")
        chunks = []
        sr = 24000
        for frame in in_container.decode(audio=0):
            if frame.sample_rate:
                sr = int(frame.sample_rate)
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray().reshape(-1))
        for rf in resampler.resample(None):
            chunks.append(rf.to_ndarray().reshape(-1))
        in_container.close()

        if not chunks:
            return False
        pcm = np.concatenate(chunks).astype(np.int16)
        nz = np.where(np.abs(pcm) > int(threshold_s16))[0]
        if len(nz) == 0:
            return False

        pad_samples = max(0, int(sr * float(pad_ms) / 1000.0))
        start = max(0, int(nz[0]) - pad_samples)
        end = min(len(pcm), int(nz[-1]) + pad_samples + 1)
        min_save_samples = int(sr * float(min_save_ms) / 1000.0)
        if (len(pcm) - (end - start)) < min_save_samples:
            return False

        trimmed = np.ascontiguousarray(pcm[start:end], dtype=np.int16)
        out_container = av.open(tmp_path, mode="w")
        out_stream = out_container.add_stream("libmp3lame", rate=sr)
        out_stream.layout = "mono"
        step = 1152
        for i in range(0, len(trimmed), step):
            chunk = trimmed[i : i + step]
            af = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="s16", layout="mono")
            af.sample_rate = sr
            for pkt in out_stream.encode(af):
                out_container.mux(pkt)
        for pkt in out_stream.encode(None):
            out_container.mux(pkt)
        out_container.close()

        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            os.replace(tmp_path, mp3_path)
            return True
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return False


def trim_all_cached_tts(cache_dir=TTS_CACHE_DIR):
    """Trim leading/trailing silence across all existing MP3s inside cache_dir."""
    if not os.path.isdir(cache_dir):
        return 0
    trimmed_count = 0
    for fn in os.listdir(cache_dir):
        if fn.lower().endswith(".mp3") and not fn.lower().endswith(".trim.mp3"):
            if trim_mp3_silence(os.path.join(cache_dir, fn)):
                trimmed_count += 1
    return trimmed_count


def adb_path_or_default():
    """adb location for the phone compass fallback; plain 'adb' when it is not installed (e.g. Jetson container)."""
    try:
        return find_adb_path()
    except Exception:
        return "adb"


def tts_network_available(host="speech.platform.bing.com", port=443, timeout=3.0):
    """Quick check that the Edge-TTS server is reachable (avoids hundreds of slow failures offline)."""
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def pregenerate_tts_cache(
    phrases,
    cache_dir=TTS_CACHE_DIR,
    voice=EDGE_TTS_VOICE,
    rate=EDGE_TTS_RATE,
    max_concurrency=16,
    force_regenerate=False,
):
    """Pre-generate vocabulary phrases into cache_dir using Edge-TTS and trim silence."""
    os.makedirs(cache_dir, exist_ok=True)
    missing = []
    for phrase in phrases:
        path = get_tts_cache_path(phrase, cache_dir=cache_dir)
        if force_regenerate or not (os.path.exists(path) and os.path.getsize(path) > 0):
            missing.append((phrase, path))

    cached_count = len(phrases) - len(missing)
    if not missing:
        print(f"[TTS Cache] All {cached_count} alert phrases already cached in '{cache_dir}'.")
        return cached_count, 0

    if not tts_network_available():
        print(
            f"[TTS Cache] {cached_count}/{len(phrases)} cached; {len(missing)} missing, but there is no internet "
            "to create them. Jarvis starts anyway (missing phrases use the backup voice). "
            "Connect to the internet and restart once to create them."
        )
        return cached_count, 0

    print(f"[TTS Cache] {cached_count}/{len(phrases)} cached; generating {len(missing)} phrases (rate={rate})...")

    async def _generate_all():
        sem = asyncio.Semaphore(max_concurrency)
        generated = 0

        async def _gen_one(phrase, out_path):
            nonlocal generated
            async with sem:
                tmp_path = f"{out_path}.tmp"
                try:
                    communicate = edge_tts.Communicate(phrase, voice, rate=rate)
                    await communicate.save(tmp_path)
                    if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                        os.replace(tmp_path, out_path)
                        trim_mp3_silence(out_path)
                        generated += 1
                    elif os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except Exception as exc:
                    print(f"[TTS Cache] Failed '{phrase}': {exc}")
                    try:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    except OSError:
                        pass

        await asyncio.gather(*(_gen_one(p, out) for p, out in missing))
        return generated

    try:
        generated_count = asyncio.run(_generate_all())
    except Exception as exc:
        print(f"[TTS Cache] Async cache warmup error: {exc}")
        generated_count = 0

    print(f"[TTS Cache] Ready ({cached_count + generated_count}/{len(phrases)} phrases available).")
    return cached_count, generated_count

def _enqueue_tts(text, allow_network=True, priority=PRIORITY_SYSTEM, enqueued_at=None):
    """
    Push a speech sentence onto the priority queue with FIFO sequence tie-breaking.
    Deduplicates identical PRIORITY_HAZARD sentences already queued.
    """
    clean = str(text or "").strip()
    if not clean:
        return False
    if enqueued_at is None:
        enqueued_at = time.perf_counter()
    prio = int(priority)
    entry = (prio, next(_tts_seq), clean, enqueued_at, bool(allow_network))
    with tts_queue.mutex:
        if prio == PRIORITY_HAZARD:
            if any(it[0] == PRIORITY_HAZARD and it[2] == clean for it in tts_queue.queue):
                return False
        else:
            if any(it[0] != PRIORITY_HAZARD and it[2] == clean for it in tts_queue.queue):
                return False
        tts_queue._put(entry)
        tts_queue.unfinished_tasks += 1
        tts_queue.not_empty.notify()
    return True

SAFETY_NEVER_STALE_PHRASES = frozenset({
    "camera blocked",
    "camera not updating",
    "phone is lying flat",
    "gps not connected",
})


def is_safety_never_stale_phrase(text):
    """Return True if text is a persistent camera/GPS safety status that must never be dropped as stale."""
    norm = " ".join(str(text or "").strip().lower().rstrip(".!? ").split())
    return norm in SAFETY_NEVER_STALE_PHRASES


def log_tts_fallback(phrase, reason="cache_miss", log_path=DEFAULT_TTS_FALLBACK_LOG_PATH):
    """Append a phrase that fell back to pyttsx3 into logs/tts_fallback.csv."""
    clean_phrase = " ".join(str(phrase or "").strip().split())
    if not clean_phrase:
        return
    try:
        with _tts_fallback_log_lock:
            parent = os.path.dirname(os.path.abspath(log_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            needs_header = (not os.path.exists(log_path)) or os.path.getsize(log_path) == 0
            with open(log_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if needs_header:
                    writer.writerow(["time", "phrase", "reason"])
                writer.writerow([
                    datetime.now().isoformat(timespec="milliseconds"),
                    clean_phrase,
                    str(reason or "cache_miss"),
                ])
    except Exception as exc:
        print(f"[TTS Fallback Log Error]: {exc}")


def stop_active_tts_playback():
    """Interrupt whichever TTS engine (pygame or pyttsx3) is currently speaking."""
    try:
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
    except Exception:
        pass
    eng = _active_offline_engine
    if eng is not None:
        try:
            eng.stop()
        except Exception:
            pass


def handle_empty_voice_command(tx_info=None):
    """Speak a cached failure reply (+ 3-failure tip) and print what was heard to the console."""
    info = tx_info if isinstance(tx_info, dict) else {}
    print(format_voice_failure_console(info.get("heard_text", ""), info.get("suggestion", "")))
    msg = format_voice_failure_reply(
        heard_text=info.get("heard_text", ""),
        suggestion=info.get("suggestion", ""),
        failure_count=info.get("failure_count", 1),
    )
    speak(msg, allow_network=False)


def speak(text, allow_network=True, priority=PRIORITY_SYSTEM):
    now = time.perf_counter()
    full_norm = " ".join(str(text or "").strip().split())
    if not full_norm:
        return

    if is_safety_never_stale_phrase(full_norm):
        priority = PRIORITY_HAZARD

    if is_voice_listening():
        is_critical_stop = (
            int(priority) == PRIORITY_HAZARD
            and full_norm.lower().startswith("stop")
        )
        if is_critical_stop:
            print(f"[Haptic-Only (Listening)]: {full_norm}")
            _trigger_critical_haptic_or_beep(_active_haptics)
        return

    if int(priority) == PRIORITY_HAZARD:
        drop_non_hazard_tts()
        if is_speaking and current_tts_priority != PRIORITY_HAZARD:
            stop_active_tts_playback()

    print(f"\nJarvis: {full_norm}")

    # Play complete cached sentences (and complete hazard alerts) as ONE file without splitting
    full_cache = get_tts_cache_path(full_norm)
    if int(priority) == PRIORITY_HAZARD or (os.path.exists(full_cache) and os.path.getsize(full_cache) > 0):
        _enqueue_tts(full_norm, allow_network=allow_network, priority=priority, enqueued_at=now)
        return

    # Split non-cached multi-sentence replies and decompose navigation prompts into cached fragments
    sentences = re.split(r'(?<=[.!?]) +', full_norm)
    for sentence in sentences:
        if sentence.strip():
            for fragment in decompose_tts_fragments(sentence):
                _enqueue_tts(fragment, allow_network=allow_network, priority=priority, enqueued_at=now)

def clear_tts_queue():
    # Clear all pending messages in the queue
    while not tts_queue.empty():
        try:
            tts_queue.get_nowait()
        except queue.Empty:
            break
    # Stop whichever voice (pygame or pyttsx3) is currently playing right now
    stop_active_tts_playback()


def has_queued_hazard(tts_q=None):
    """Return True if any PRIORITY_HAZARD sentence is waiting in tts_q."""
    q = tts_queue if tts_q is None else tts_q
    with q.mutex:
        return any(item[0] == PRIORITY_HAZARD for item in q.queue)


def drop_non_hazard_tts(tts_q=None):
    """Drop PRIORITY_NAV and PRIORITY_SYSTEM entries while keeping PRIORITY_HAZARD."""
    q = tts_queue if tts_q is None else tts_q
    with q.mutex:
        before = len(q.queue)
        kept = [item for item in q.queue if item[0] == PRIORITY_HAZARD]
        dropped = before - len(kept)
        if dropped > 0:
            q.queue[:] = kept
            heapq.heapify(q.queue)
            q.unfinished_tasks = max(0, q.unfinished_tasks - dropped)
    return dropped


def prepare_tts_for_wake(max_wait_s=2.0):
    """
    On wake detection: keep PRIORITY_HAZARD entries, drop NAV/SYSTEM entries,
    stop non-hazard playback, and wait up to max_wait_s for hazard speech to finish.
    """
    drop_non_hazard_tts()

    if is_speaking and current_tts_priority != PRIORITY_HAZARD:
        stop_active_tts_playback()

    deadline = time.monotonic() + float(max_wait_s)
    while time.monotonic() < deadline:
        active_hazard = is_speaking and (current_tts_priority == PRIORITY_HAZARD)
        if not active_hazard and not has_queued_hazard():
            break
        time.sleep(0.02)

# Global state
quit_flag = False
is_speaking = False
question_queue = queue.Queue()

class CameraFeed:
    def __init__(self, url, width=640, height=480, reconnect_after_s=3.0):
        self.url = url
        self.reconnect_after_s = float(reconnect_after_s)
        self.lost_since = None
        self.last_reconnect = 0.0
        self.cap = cv2.VideoCapture(url)
        self.target_width = width
        self.target_height = height
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ret = False
        self.frame = None
        self.frame_seq = 0
        self.last_read_seq = -1
        self.running = bool(self.cap.isOpened())
        self.cond = threading.Condition()
        self.thread = None
        if self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                self.ret = ret
                self.frame = frame
                self.frame_seq = 1
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()
        
    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if not self.running:
                break
            if ret and frame is not None:
                if frame.shape[1] != self.target_width or frame.shape[0] != self.target_height:
                    frame = cv2.resize(frame, (self.target_width, self.target_height))
                with self.cond:
                    self.ret = ret
                    self.frame = frame
                    self.frame_seq += 1
                    self.cond.notify_all()
            else:
                with self.cond:
                    self.ret = False
                if self.lost_since is None:
                    self.lost_since = time.monotonic()
                elif time.monotonic() - self.lost_since >= self.reconnect_after_s:
                    self._reconnect()
                time.sleep(0.005)
                continue
            self.lost_since = None

    def _reconnect(self):
        """The phone stream stopped (app closed or backgrounded): reopen it every few seconds."""
        now = time.monotonic()
        if now - self.last_reconnect < self.reconnect_after_s:
            time.sleep(0.2)
            return
        self.last_reconnect = now
        print(f"[Camera] Stream lost; reconnecting to {self.url} ...")
        try:
            self.cap.release()
        except Exception:
            pass
        cap = cv2.VideoCapture(self.url)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print("[Camera] Reconnected.")
            self.lost_since = None
        self.cap = cap
                
    def read(self, timeout=0.5):
        with self.cond:
            if self.frame_seq <= self.last_read_seq and self.running:
                self.cond.wait(timeout=timeout)
            self.last_read_seq = self.frame_seq
            return self.ret, self.frame
            
    def release(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.cap.release()
        
    def isOpened(self):
        return self.cap.isOpened()


def connect_camera_with_retry(
    camera_url,
    width=640,
    height=480,
    max_wait_s=60.0,
    retry_interval_s=5.0,
    camera_factory=CameraFeed,
    speak_fn=speak,
    monotonic_fn=time.monotonic,
    sleep_fn=time.sleep,
):
    """Try opening camera_url; on failure speak notice and retry every 5 s up to 60 s."""
    start = monotonic_fn()
    print(f"[Camera] Trying stream URL: {camera_url}")
    cap = camera_factory(camera_url, width=width, height=height)
    if cap.isOpened():
        return cap

    if hasattr(cap, "release"):
        cap.release()
    speak_fn("Camera not available. Retrying.")

    while True:
        elapsed = monotonic_fn() - start
        remaining = max_wait_s - elapsed
        if remaining <= 0:
            break
        sleep_fn(min(retry_interval_s, remaining))
        elapsed = monotonic_fn() - start
        print(f"[Camera] Retrying stream URL ({elapsed:.0f}s/{max_wait_s:.0f}s): {camera_url}")
        cap = camera_factory(camera_url, width=width, height=height)
        if cap.isOpened():
            return cap
        if hasattr(cap, "release"):
            cap.release()

    return None

def _play_pygame_audio_locked(audio_path, text_to_speak, enqueued_at, label="CACHE"):
    """Play an audio file via pygame under the single shared tts_playback_lock."""
    if not pygame.mixer.get_init():
        print(f"[Silent] {text_to_speak}")
        return
    with tts_playback_lock:
        if quit_flag:
            return
        pygame.mixer.music.load(audio_path)
        pygame.mixer.music.play()
        if enqueued_at is not None:
            tts_ms = (time.perf_counter() - enqueued_at) * 1000.0
            print(f"[TTS Latency] {tts_ms:.1f} ms [{label}] -> \"{text_to_speak}\"")
        while pygame.mixer.music.get_busy() and not quit_flag:
            time.sleep(0.02)
        pygame.mixer.music.unload()


def _play_pyttsx3_locked(offline_engine, text_to_speak, enqueued_at, reason="cache_miss", log_path=DEFAULT_TTS_FALLBACK_LOG_PATH):
    """Log fallback phrase to logs/tts_fallback.csv and speak via pyttsx3 under tts_playback_lock."""
    log_tts_fallback(text_to_speak, reason=reason, log_path=log_path)
    if not offline_engine:
        print(f"[TTS Cache Miss - Offline]: {text_to_speak}")
        return
    with tts_playback_lock:
        if quit_flag:
            return
        if enqueued_at is not None:
            tts_ms = (time.perf_counter() - enqueued_at) * 1000.0
            print(f"[TTS Latency] {tts_ms:.1f} ms [PYTTSX3] -> \"{text_to_speak}\"")
        offline_engine.say(text_to_speak)
        offline_engine.runAndWait()


def tts_loop():
    global quit_flag, is_speaking, current_tts_priority, _active_offline_engine

    # Initialize offline fallback engine (for when internet drops)
    try:
        import pyttsx3
        offline_engine = pyttsx3.init()
        voices = offline_engine.getProperty('voices')
        if len(voices) > 1:
            offline_engine.setProperty('voice', voices[1].id)
        offline_engine.setProperty('rate', 175)
    except Exception:
        offline_engine = None
    _active_offline_engine = offline_engine

    try:
        while not quit_flag:
            try:
                item = tts_queue.get(timeout=0.05)
                if isinstance(item, tuple) and len(item) == 5:
                    item_priority, _seq, text_to_speak, enqueued_at, allow_network = item
                elif isinstance(item, tuple) and len(item) == 3:
                    text_to_speak, enqueued_at, allow_network = item
                    item_priority = PRIORITY_SYSTEM
                elif isinstance(item, tuple):
                    text_to_speak, enqueued_at = item
                    allow_network = True
                    item_priority = PRIORITY_SYSTEM
                else:
                    text_to_speak, enqueued_at, allow_network, item_priority = item, None, True, PRIORITY_SYSTEM

                if item_priority == PRIORITY_HAZARD and enqueued_at is not None and not is_safety_never_stale_phrase(text_to_speak):
                    age_s = time.perf_counter() - enqueued_at
                    if age_s > 2.0:
                        print(f"[TTS Drop Stale Hazard] age={age_s:.2f}s -> \"{text_to_speak}\"")
                        continue

                if item_priority == PRIORITY_NAV and enqueued_at is not None:
                    age_s = time.perf_counter() - enqueued_at
                    if age_s > 3.0:
                        print(f"[TTS Drop Stale Nav] age={age_s:.2f}s -> \"{text_to_speak}\"")
                        continue

                current_tts_priority = item_priority
                is_speaking = True

                cache_path = get_tts_cache_path(text_to_speak)
                if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
                    try:
                        _play_pygame_audio_locked(cache_path, text_to_speak, enqueued_at, label="CACHE")
                    except Exception as e:
                        print(f"[TTS Cache Playback Error]: {e}")
                    current_tts_priority = 99
                    is_speaking = False
                    continue

                if not allow_network:
                    _play_pyttsx3_locked(offline_engine, text_to_speak, enqueued_at, reason="cache_miss")
                    current_tts_priority = 99
                    is_speaking = False
                    continue

                async def generate_and_play():
                    communicate = edge_tts.Communicate(text_to_speak, EDGE_TTS_VOICE, rate=EDGE_TTS_RATE)

                    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
                    temp_file.close()

                    try:
                        await communicate.save(temp_file.name)
                        _play_pygame_audio_locked(temp_file.name, text_to_speak, enqueued_at, label="LIVE")
                    except Exception as e:
                        print(f"[Edge TTS Error]: {e}")
                        print("[System]: Network dropped. Falling back to offline voice engine.")
                        _play_pyttsx3_locked(offline_engine, text_to_speak, enqueued_at, reason="network_fallback")
                    finally:
                        try:
                            os.remove(temp_file.name)
                        except Exception:
                            pass

                asyncio.run(generate_and_play())
                current_tts_priority = 99
                is_speaking = False
            except queue.Empty:
                pass
            except Exception as e:
                print(f"[TTS Error]: {e}")
                current_tts_priority = 99
                is_speaking = False
    finally:
        _active_offline_engine = None
        current_tts_priority = 99
        is_speaking = False

def listen_loop(voice_engine=None):
    global quit_flag, question_queue

    if voice_engine is None:
        voice_engine = VoiceEngine(
            wake_engine=get_wake_engine(APP_CONFIG),
            wake_keyword=get_wake_keyword(APP_CONFIG),
            vosk_model_dir=get_vosk_model_dir(APP_CONFIG),
            vosk_grammar=get_vosk_grammar(APP_CONFIG),
            vosk_debounce_s=get_vosk_debounce_s(APP_CONFIG),
            whisper_chunk_s=get_whisper_chunk_s(APP_CONFIG),
            picovoice_key=get_picovoice_key(APP_CONFIG),
            porcupine_sensitivity=get_porcupine_sensitivity(APP_CONFIG),
            wake_phrase=get_wake_phrase(APP_CONFIG),
            wake_model_path=get_wake_model_path(APP_CONFIG),
            fallback_to_bundled=get_wake_fallback_enabled(APP_CONFIG),
            wake_threshold=get_wake_threshold(APP_CONFIG),
            microphone=get_microphone(APP_CONFIG),
            vad_min_rms=get_vad_min_rms(APP_CONFIG),
            on_mic_error=lambda _err: speak("Microphone not available.", allow_network=False),
            on_empty_command=handle_empty_voice_command,
            is_tts_busy_fn=lambda: (is_speaking or not tts_queue.empty()),
            clear_tts_fn=prepare_tts_for_wake,
            on_listening_state_change=set_voice_listening,
        )

    # Also start a keyboard thread as backup
    def keyboard_listener():
        global quit_flag, question_queue
        while not quit_flag:
            user_input = sys.stdin.readline().strip()
            if user_input.lower() == 'quit':
                quit_flag = True
            elif user_input == '':
                question_queue.put(("Look at the image. Give me a 2-word navigation command.", False))
            else:
                question_queue.put((user_input, False))

    threading.Thread(target=keyboard_listener, daemon=True).start()

    # Callback when a wake-word utterance or follow-up question has been captured
    def on_voice_command(text=""):
        command = str(text or "").strip()
        if not command:
            return
        tx_info = getattr(voice_engine, "last_transcript_info", None) or {}
        print(f"You asked: {command}")
        drop_non_hazard_tts()
        question_queue.put((
            {
                "text": command,
                "confidence": tx_info.get("confidence"),
                "needs_confirmation": bool(tx_info.get("needs_confirmation")),
                "heard_text": tx_info.get("heard_text"),
            },
            True,
        ))

    # Start continuous openWakeWord background listening
    voice_engine.start_listening_for_wakeword(on_voice_command)

    # Keep the thread alive until quit_flag
    while not quit_flag:
        time.sleep(1)
    voice_engine.stop()

def load_yolo_model(weights_path, prefer_tensorrt=False):
    """
    Load a YOLO model. With prefer_tensorrt, use '<name>.engine' next to the .pt when it exists
    (create it on the Jetson with: python tools/export_tensorrt.py).
    """
    engine_path = os.path.splitext(weights_path)[0] + ".engine"
    if prefer_tensorrt and os.path.exists(engine_path):
        print(f"[YOLO] Using TensorRT engine {engine_path}")
        return YOLO(engine_path, task="detect")
    if prefer_tensorrt:
        print(f"[YOLO] No TensorRT engine for {weights_path} - using the slower .pt (run tools/export_tensorrt.py)")
    return YOLO(weights_path)


def gemini_rest_generate(api_key, question, image_path, system_prompt, model="gemini-2.5-flash", timeout=30.0, urlopen=None):
    """
    Ask Gemini about an image with a plain HTTPS request (no google-genai package needed,
    e.g. Python 3.8 on the Jetson). Returns the answer text ('' if none).
    """
    import base64
    import urllib.request

    ext = os.path.splitext(image_path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("ascii")
    body = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{
            "role": "user",
            "parts": [{"text": question}, {"inline_data": {"mime_type": mime, "data": img_b64}}],
        }],
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    opener = urlopen or urllib.request.urlopen
    with opener(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    texts = []
    for cand in data.get("candidates") or []:
        for part in (cand.get("content") or {}).get("parts") or []:
            if part.get("text"):
                texts.append(part["text"])
    return " ".join(texts).strip()


def _speak_gemini_answer(text):
    """Queue a full Gemini answer sentence by sentence."""
    print(text)
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if sentence.strip():
            _enqueue_tts(sentence.strip(), allow_network=True, priority=PRIORITY_SYSTEM)


def ask_gemini(question, image_path):
    system_prompt = (
        "You are Jarvis, a helpful AI assistant. You can see images from the user's camera. "
        "The user will ask you questions about what is in front of them. "
        "Give a conversational, descriptive answer in one or two short sentences."
    )
    
    api_key = get_gemini_api_key()
    if not api_key:
        print("[Gemini] GEMINI_API_KEY is not set. Set GEMINI_API_KEY env var or add it to your local .env file.")
        speak("Gemini key not set.", allow_network=False)
        return

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        # Python 3.8 (Jetson container) cannot install google-genai: use the REST API directly.
        try:
            answer = gemini_rest_generate(api_key, question, image_path, system_prompt)
            if answer:
                _speak_gemini_answer(answer)
            else:
                speak("I could not get an answer.", allow_network=True)
        except Exception as e:
            print(f"\nError communicating with Gemini: {e}")
            speak("I apologize, sir. I seem to be having trouble connecting to Google's servers.")
        return

    try:
        import PIL.Image
        
        # Initialize the new SDK client
        client = genai.Client(api_key=api_key)
        
        # Open the image and ensure it gets closed when done to prevent file locking
        with PIL.Image.open(image_path) as img:
            response = client.models.generate_content_stream(
                model='gemini-2.5-flash',
                contents=[question, img],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
                )
            )
            
            buffer = ""
            for chunk in response:
                content = chunk.text
                if not content:
                    continue
                print(content, end='', flush=True)
                buffer += content
                
                # If we hit punctuation, flush buffer to TTS
                if any(punc in buffer for punc in ['.', '!', '?']):
                    sentences = re.split(r'(?<=[.!?]) +', buffer.strip())
                    if len(sentences) > 1:
                        # Keep the last incomplete sentence in buffer
                        buffer = sentences[-1]
                        for sentence in sentences[:-1]:
                            if sentence.strip():
                                _enqueue_tts(sentence.strip(), allow_network=True, priority=PRIORITY_SYSTEM)
                    elif buffer.endswith('.') or buffer.endswith('!') or buffer.endswith('?'):
                        _enqueue_tts(buffer.strip(), allow_network=True, priority=PRIORITY_SYSTEM)
                        buffer = ""
            
            # Flush any remaining text
            if buffer.strip():
                _enqueue_tts(buffer.strip(), allow_network=True, priority=PRIORITY_SYSTEM)
                
            print() # New line after generation
            
    except Exception as e:
        print(f"\nError communicating with Gemini: {e}")
        speak("I apologize, sir. I seem to be having trouble connecting to Google's servers.")

def main():
    global quit_flag, question_queue, APP_CONFIG, DEBUG_DEPTH, DEBUG_STAIRS, last_hazard_spoken_time

    args = parse_args()
    campus_files = resolve_active_campus(args, APP_CONFIG)
    no_camera = bool(getattr(args, "no_camera", False))
    show_window = False if no_camera else resolve_show_window(args, APP_CONFIG)
    device = resolve_device_settings(APP_CONFIG, force_jetson=getattr(args, "jetson", None))
    active_nav_only = resolve_nav_only(args, APP_CONFIG, device=device)
    use_cuda_half = torch.cuda.is_available()
    yolo_imgsz = int(device["yolo_imgsz"])
    depth_every = max(1, int(device["depth_every_n_frames"]))
    print(f"[Campus] Active campus: {campus_files['display_name']} ({campus_files['key']})")
    print(
        f"[Device] Profile: {device['name']} | YOLO {yolo_imgsz}px"
        f"{' TensorRT' if device['prefer_tensorrt'] else ''} | depth "
        f"{'every ' + str(depth_every) + ' frames' if device['depth_enabled'] else 'off'} | "
        f"speech: {'Whisper + Vosk' if device['whisper_enabled'] else 'Vosk only'} | CUDA: {use_cuda_half}"
    )

    active_mode = get_active_mode(APP_CONFIG)
    active_profile = get_active_profile(APP_CONFIG, active_mode)
    if no_camera:
        print("[No-Camera Mode] Skipping camera, YOLO, and 3D depth models.")
        dist_engine = DistanceEngine(APP_CONFIG, mode=active_mode)
        free_space_engine = None
        depth_estimator = None
        stair_detector = None
        yolo_model = None
        nav_model = None
        class_names = {}
    else:
        speak("Initializing protocols, sir. Please wait while I load the 3D vision systems. This may take a moment.", allow_network=False)

        print("Loading 3D Depth Engine...")
        try:
            dist_engine = DistanceEngine(APP_CONFIG, mode=active_mode)
            if not device["depth_enabled"]:
                raise RuntimeError("depth turned off in the device profile")
            if DepthEstimator is None:
                raise RuntimeError(f"depth library not installed ({DEPTH_IMPORT_ERROR})")
            free_space_engine = FreeSpaceEngine(dist_engine, APP_CONFIG, mode=active_mode)
            depth_estimator = DepthEstimator(APP_CONFIG, active_mode=active_mode)
            stair_detector = StairDetector(APP_CONFIG, mode=active_mode)
        except Exception as e:
            print(f"Warning: Could not load 3D Depth Engine. {e}")
            dist_engine = DistanceEngine(APP_CONFIG, mode=active_mode)
            depth_estimator = None
            free_space_engine = None
            stair_detector = None

        print("Loading Standard YOLO model...")
        yolo_model = load_yolo_model('yolov8n.pt', prefer_tensorrt=device["prefer_tensorrt"])
        print("Loading Custom Navigation model...")
        try:
            nav_model = load_yolo_model('runs/detect/train-6/weights/best.pt', prefer_tensorrt=device["prefer_tensorrt"])
            class_names = build_nav_class_names(nav_model.names)
        except Exception as e:
            print(f"Warning: Could not load custom navigation model. {e}")
            nav_model = None
            class_names = {}

    # Pre-generate fixed alert vocabulary audio cache & listening/warning beeps before starting live scan
    ensure_listening_beep_file(TTS_CACHE_DIR)
    ensure_critical_warning_beep_file(TTS_CACHE_DIR)
    pregenerate_tts_cache(
        build_alert_vocabulary(
            APP_CONFIG,
            class_names,
            destinations_path=campus_files["destinations_file"],
            graph_path=campus_files["graph_file"],
            routes_dir=campus_files.get("routes_dir"),
        )
    )

    # Start TTS loop thread early so camera retry & startup notices are spoken
    tts_thread = threading.Thread(target=tts_loop, daemon=True)
    tts_thread.start()
    
    # --- INITIALIZE ADVANCED NAVIGATION MODULES ---
    print("Checking GPS Receiver on port 8081...")
    _gps_srv, started_gps = ensure_gps_receiver(port=8081, filename=GPS_FILENAME, print_urls=False)
    if started_gps:
        print("[GPS] Started local GPS receiver on http://127.0.0.1:8081")
        # No bridge is running: keep the USB tunnel (adb reverse) alive ourselves so Traccar can
        # reach this receiver. Without it the phone silently buffers fixes (Traccar backlog).
        try:
            from tools.adb_gps_bridge import start_adb_reverse_keeper_thread

            start_adb_reverse_keeper_thread(port=8081, log=lambda m: print(m, flush=True))
        except Exception as exc:
            print(f"[GPS] Could not start automatic USB tunnel ({exc}). Run tools/adb_gps_bridge.py.")
    else:
        print("[GPS] Existing GPS receiver detected on port 8081; reusing it.")

    # USB GPS module (NEO-6M / NEO-M8N via USB-TTL, VK-172, ...): preferred over the phone when it has a fix.
    usb_gps_port = args.gps_port if getattr(args, "gps_port", None) else APP_CONFIG.get("gps_port", "auto")
    if getattr(args, "goto", None) and not getattr(args, "gps_port", None):
        usb_gps_port = "off"  # demo: phone GPS only
    usb_gps_baud = getattr(args, "gps_baud", None) or APP_CONFIG.get("gps_baud")
    try:
        from gps_serial import start_usb_gps
        if start_usb_gps(gps_filename=GPS_FILENAME, port=usb_gps_port, baud=usb_gps_baud) is None:
            print("[USB GPS] Disabled (--gps-port off); using the phone GPS only.")
    except Exception as exc:
        print(f"[USB GPS] Not started ({exc}); using the phone GPS only.")

    risk_engine = RiskScoringEngine()
    hazard_db = HazardDatabase()
    nav_tuning = get_nav_tuning(APP_CONFIG)
    route_optimizer = RouteOptimizer(
        hazard_db,
        osm_file=campus_files["osm_file"],
        graph_json_file=campus_files["graph_file"],
        campus_name=campus_files["display_name"],
        max_fix_accuracy_m=nav_tuning["gps_max_accuracy_m"],
        start_max_accuracy_m=nav_tuning["gps_start_max_accuracy_m"],
    )
    navigator = TurnByTurnNavigator(
        route_optimizer,
        step_length=get_step_length(APP_CONFIG),
        destinations_path=campus_files["destinations_file"],
        arrival_radius_m=nav_tuning["arrival_radius_m"],
        turn_now_distance_m=nav_tuning["turn_now_distance_m"],
        water_caution_radius_m=nav_tuning["water_caution_radius_m"],
        recorded_routes_dir=campus_files.get("routes_dir"),
    )
    haptics = HapticFeedback()
    global _active_haptics
    _active_haptics = haptics
    audio_beacon = AudioBeacon()
    audio_beacon.start()
    floor_tracker = FloorTracker()
    
    camera_url = resolve_camera_url(args, APP_CONFIG)
    heading_provider = HeadingProvider(camera_url=camera_url, adb_path=adb_path_or_default())
    heading_provider.probe_startup_source()
    heading_provider.start()

    if no_camera:
        cap = None
    else:
        cap = connect_camera_with_retry(camera_url, width=640, height=480)
        if cap is None:
            audio_beacon.stop()
            heading_provider.stop()
            speak("Error, sir. I am unable to access the phone camera feed at that IP address.")
            return

    # Initialize Voice Engine (Vosk default; also supports porcupine, oww, and whisper fallback)
    wake_engine_cfg = getattr(args, "wake_engine", None) or get_wake_engine(APP_CONFIG)
    wake_phrase_cfg = getattr(args, "wake_phrase", None) or get_wake_phrase(APP_CONFIG)
    wake_model_cfg = getattr(args, "wake_model", None) or get_wake_model_path(APP_CONFIG)
    nav_command_grammar, nav_whisper_prompt = build_nav_command_grammar(
        campus_files["destinations_file"],
        campus_name=campus_files["display_name"],
        include_vision=not active_nav_only,
    )
    voice_engine = VoiceEngine(
        wake_engine=wake_engine_cfg,
        wake_keyword=get_wake_keyword(APP_CONFIG),
        vosk_model_dir=get_vosk_model_dir(APP_CONFIG),
        vosk_grammar=get_vosk_grammar(APP_CONFIG),
        vosk_debounce_s=get_vosk_debounce_s(APP_CONFIG),
        whisper_chunk_s=get_whisper_chunk_s(APP_CONFIG),
        picovoice_key=get_picovoice_key(APP_CONFIG),
        porcupine_sensitivity=get_porcupine_sensitivity(APP_CONFIG),
        wake_phrase=wake_phrase_cfg,
        wake_model_path=wake_model_cfg,
        fallback_to_bundled=get_wake_fallback_enabled(APP_CONFIG),
        wake_threshold=get_wake_threshold(APP_CONFIG),
        microphone=resolve_phone_microphone(resolve_microphone(args, APP_CONFIG), camera_url),
        vad_min_rms=get_vad_min_rms(APP_CONFIG),
        debug_wake=getattr(args, "debug_wake", False),
        command_grammar=nav_command_grammar if (active_nav_only or not device["whisper_enabled"]) else None,
        whisper_initial_prompt=nav_whisper_prompt,
        nav_only=active_nav_only,
        use_whisper=device["whisper_enabled"],
        on_mic_error=lambda _err: speak("Microphone not available.", allow_network=False),
        on_empty_command=handle_empty_voice_command,
        is_tts_busy_fn=lambda: (is_speaking or not tts_queue.empty()),
        clear_tts_fn=prepare_tts_for_wake,
        on_listening_state_change=set_voice_listening,
    )

    # Start audio listener thread
    t = threading.Thread(target=listen_loop, args=(voice_engine,), daemon=True)
    t.start()
    
    cam_height = float(active_profile.get("camera_height_meters", 1.25))
    wake_display = voice_engine.display_phrase
    nav_mode_note = "Nav only mode. " if active_nav_only else ""
    speak(
        f"Jarvis online. {campus_files['display_name']}. {nav_mode_note}Say {wake_display}.",
        allow_network=False,
    )
    print("\n" + "="*60)
    print(f"CAMPUS: {campus_files['display_name']} ({campus_files['key']})")
    print(f"SAY '{wake_display.upper()}' to issue a command, or press ENTER as a backup.")
    print(f"MODE: {active_mode.capitalize()} | NAV-ONLY: {'ON (no Gemini)' if active_nav_only else 'OFF'} | CAMERA HEIGHT: {cam_height:.2f} m")
    print(f"DISPLAY WINDOW (--no-show to hide): {'ON' if show_window else 'OFF (headless low-latency)'}")
    print("USB GPS BRIDGE: python tools/adb_gps_bridge.py -> http://127.0.0.1:8081")
    print("Type 'quit' and press ENTER to exit.")
    print("="*60 + "\n")

    # Announce GPS connection status once at startup (immediately if valid, or within 30 s)
    def check_initial_gps():
        deadline = time.time() + 30.0
        while not quit_flag:
            cur = get_best_recent_location(max_accuracy_m=route_optimizer.start_max_accuracy_m)
            valid_fix, _ = route_optimizer.validate_gps_fix(cur, for_start=True)
            if valid_fix:
                speak("GPS connected.", allow_network=False)
                return
            if time.time() >= deadline:
                speak("GPS not connected.", allow_network=False, priority=PRIORITY_HAZARD)
                return
            time.sleep(0.5)

    threading.Thread(target=check_initial_gps, daemon=True).start()

    goto_name = getattr(args, "goto", None)
    if goto_name:
        goto_dest = resolve_goto_destination(goto_name, campus_files["destinations_file"])
        if goto_dest is None:
            print(f"[Demo] Unknown place '{goto_name}'. Places: "
                  + ", ".join(n for n, _ in _load_spoken_destinations(campus_files["destinations_file"])))
        else:
            print(f"[Demo] Will start navigation to {goto_dest} as soon as the GPS fix is good.")

            def auto_goto():
                last_note = 0.0
                while not quit_flag:
                    cur = get_best_recent_location(max_accuracy_m=route_optimizer.start_max_accuracy_m)
                    valid_fix, _ = route_optimizer.validate_gps_fix(cur, for_start=True)
                    if valid_fix:
                        print(f"[Demo] GPS ready (accuracy {getattr(cur, 'accuracy', None)} m) - starting route to {goto_dest}.")
                        question_queue.put((f"take me to {goto_dest}", False))
                        return
                    if time.time() - last_note > 20.0:
                        print("[Demo] Waiting for a good phone GPS fix (Traccar running? standing outdoors?)")
                        last_note = time.time()
                    time.sleep(1.0)

            threading.Thread(target=auto_goto, daemon=True).start()
    
        # Alert Cooldown Constants
    HAZARD_COOLDOWN = 1.5  # Cooldown for new/different obstacles
    REPEAT_COOLDOWN = 10.0 # Cooldown for the exact same obstacle, unless closer
    URGENT_STEPS = 2       # Distance threshold for urgent hazards

    last_hazard_time = 0   # Time when the last hazard was announced
    last_clear_time = 0    # Time when "Path is clear." was last announced

    # State tracking to avoid spamming the exact same warning
    last_spoken_obstacle = ""
    last_spoken_distance = 0
    last_spoken_is_urgent = False # Track if the last spoken hazard was urgent
    obstacle_stabilizer = ObstacleStabilizer(
        streak_required=5,
        urgent_steps=URGENT_STEPS,
        risk_margin=0.20,
        repeat_cooldown=REPEAT_COOLDOWN,
        hazard_cooldown=HAZARD_COOLDOWN,
        clear_delay_s=3.0,
    )
    camera_health = CameraHealthMonitor()

    # Advanced Navigation Feature States
    object_history = {} # Tracks temporal box sizes for collision prediction
    highest_y_history = deque(maxlen=5) # Tracker for floor drop-off
    frame_count = 0 # Frame counter for object_history cleanup
    all_object_centers = {} # Tracks current frame centers for camera motion guard
    last_frame_object_centers = {} # Centers from previous frame for motion guard
    last_drift_warning = 0 # Cooldown for sidewalk drift
    zero_step_obstacle_type = None # Type of obstacle currently at 0 steps
    zero_step_start_time = None # Continuous 0-step timer for silent mode
    prev_raw_depth = None
    prev_safe_floor_mask = None
    prev_stair_result = None
    prev_path_blocked = False
    calibration_start_fix = None
    last_waiting_gps_warning = 0.0

    # Per-stage latency profiling accumulators (printed every 50 frames)
    perf_keys = ("capture", "yolo_std", "yolo_nav", "depth", "stair", "floor", "display", "total")
    perf_totals = {k: 0.0 for k in perf_keys}
    perf_count = 0
    
    while not quit_flag:
        t_loop_start = time.perf_counter()
        t_stage = time.perf_counter()
        if no_camera or cap is None:
            ret, frame = False, None
            t_capture = 0.0
        else:
            ret, frame = cap.read()
            t_capture = time.perf_counter() - t_stage
            if not ret:
                frame = None

        # Turn-by-turn campus navigation & pending-GPS route start (paused during voice capture; hazards take priority)
        if (navigator.active or getattr(navigator, "pending_route", None) is not None) and not is_voice_listening():
            is_pending_only = (not navigator.active) and (getattr(navigator, "pending_route", None) is not None)
            acc_cap = route_optimizer.start_max_accuracy_m if is_pending_only else route_optimizer.max_fix_accuracy_m
            cur_loc = get_best_recent_location(max_accuracy_m=acc_cap)
            h_info = heading_provider.get_heading(gps_fix=cur_loc)
            heading_ok = bool(h_info.get("reliable", h_info.get("heading") is not None))
            unstable_hint = heading_provider.consume_unstable_hint()
            if unstable_hint:
                speak(unstable_hint, allow_network=False, priority=PRIORITY_NAV)
            if navigator.active:
                unavail_hint = heading_provider.consume_unavailable_hint(heading_info=h_info)
                if unavail_hint:
                    speak(unavail_hint, allow_network=False, priority=PRIORITY_NAV)
            hazard_active = (is_speaking and current_tts_priority == PRIORITY_HAZARD) or (
                (time.time() - last_hazard_spoken_time) < 1.5
            )
            if navigator.active:
                valid_fix, _fix_err = route_optimizer.validate_gps_fix(cur_loc, for_start=False)
                if not valid_fix and (time.time() - last_waiting_gps_warning > 10.0):
                    speak("Waiting for location.", allow_network=False, priority=PRIORITY_NAV)
                    last_waiting_gps_warning = time.time()
            nav_events = navigator.update(
                cur_loc,
                hazard_active=hazard_active,
                heading=h_info.get("heading") if heading_ok else None,
            )
            for ev_type, nav_msg, _nav_allow_net in nav_events:
                if ev_type == "align_beep":
                    play_listening_beep(TTS_CACHE_DIR)
                elif nav_msg:
                    speak(nav_msg, allow_network=False, priority=PRIORITY_NAV)
            if navigator.active and navigator.beacon_enabled and cur_loc is not None:
                wp = navigator.get_beacon_target(lat=cur_loc.lat, lon=cur_loc.lon)
                if wp is not None:
                    audio_beacon.update_state(
                        active=True,
                        enabled=True,
                        user_heading=h_info.get("heading") if heading_ok else None,
                        heading_reliable=heading_ok,
                        user_lat=cur_loc.lat,
                        user_lon=cur_loc.lon,
                        waypoint_lat=wp["lat"],
                        waypoint_lon=wp["lon"],
                        dist_to_turn_m=wp["dist_to_turn_m"],
                        hazard_active=hazard_active,
                        speaking=bool(is_speaking or not tts_queue.empty()),
                    )
                else:
                    audio_beacon.update_state(active=False, enabled=navigator.beacon_enabled)
            else:
                audio_beacon.update_state(active=False, enabled=navigator.beacon_enabled)
        else:
            haz_active = (is_speaking and current_tts_priority == PRIORITY_HAZARD) or (
                (time.time() - last_hazard_spoken_time) < 1.5
            )
            audio_beacon.update_state(
                active=False,
                enabled=getattr(navigator, "beacon_enabled", True),
                hazard_active=haz_active,
                speaking=bool(is_speaking or not tts_queue.empty() or is_voice_listening()),
            )
            
        # Check if the user asked a question
        if not question_queue.empty():
            raw_item = question_queue.get()
            if isinstance(raw_item, tuple) and len(raw_item) == 2:
                raw_payload, from_voice = raw_item
            else:
                raw_payload, from_voice = raw_item, False
            if isinstance(raw_payload, dict):
                question = str(raw_payload.get("text") or "")
                voice_confidence = raw_payload.get("confidence")
                force_confirm = bool(raw_payload.get("needs_confirmation"))
                heard_text = raw_payload.get("heard_text")
            else:
                question = str(raw_payload)
                voice_confidence = None
                force_confirm = False
                heard_text = None
            question_lower = question.lower().strip()

            try:
                voice_engine.set_confirmation_active(False)
                # --- INDOOR / OUTDOOR MODE COMMANDS (Parsed locally before Gemini) ---
                # Tolerate Whisper mis-transcriptions like "in door", "out door"
                normalized_mode_cmd = re.sub(r"\bin\s+door\b", "indoor", question_lower)
                normalized_mode_cmd = re.sub(r"\bout\s+door\b", "outdoor", normalized_mode_cmd)

                if re.search(r"\bwhich\s+mode\b", normalized_mode_cmd):
                    speak(f"{active_mode.capitalize()} mode.")
                    continue

                target_mode = None
                if re.search(r"\b(switch\s+to\s+indoor|indoor\s+mode)\b", normalized_mode_cmd):
                    target_mode = "indoor"
                elif re.search(r"\b(switch\s+to\s+outdoor|outdoor\s+mode)\b", normalized_mode_cmd):
                    target_mode = "outdoor"

                if target_mode:
                    active_mode = target_mode
                    set_active_mode(active_mode)
                    APP_CONFIG = load_config()
                    DEBUG_DEPTH = APP_CONFIG.get("debug_depth", False) or os.environ.get("DEBUG_DEPTH", "false").lower() in ("1", "true")
                    DEBUG_STAIRS = APP_CONFIG.get("debug_stairs", False) or os.environ.get("DEBUG_STAIRS", "false").lower() in ("1", "true")
                    active_profile = get_active_profile(APP_CONFIG, active_mode)
                    if depth_estimator:
                        depth_estimator.set_mode(active_mode)
                    dist_engine.update_profile(active_profile)
                    if stair_detector:
                        stair_detector.update_mode(active_mode, APP_CONFIG)
                        stair_detector.reset()
                    switch_ok = True
                    if free_space_engine:
                        free_space_engine.update_profile(active_profile)
                        expected_scale = float(active_profile.get("depth_scale", 1.0))
                        if (free_space_engine.dist_engine is not dist_engine or
                                free_space_engine.dist_engine.depth_scale != expected_scale or
                                dist_engine.depth_scale != expected_scale):
                            print(f"[ModeSwitch ERROR] Engine or depth_scale mismatch: "
                                  f"shared={free_space_engine.dist_engine is dist_engine}, "
                                  f"fse_scale={getattr(free_space_engine.dist_engine, 'depth_scale', None)}, "
                                  f"dist_scale={getattr(dist_engine, 'depth_scale', None)}, "
                                  f"expected={expected_scale}")
                            speak("Mode switch error.", allow_network=False)
                            switch_ok = False

                    # Clear tracking histories and cached depth/floor state
                    object_history.clear()
                    highest_y_history.clear()
                    prev_raw_depth = None
                    prev_safe_floor_mask = None
                    prev_stair_result = None
                    prev_path_blocked = False

                    if switch_ok:
                        speak(f"{active_mode.capitalize()} mode.", allow_network=False)
                    continue

                # --- ROUTE EXPLICIT COMMANDS (Calibration / Navigation) vs GEMINI ---
                cur_start_loc = get_best_recent_location(max_accuracy_m=route_optimizer.start_max_accuracy_m)
                h_start_info = heading_provider.get_heading(gps_fix=cur_start_loc)
                route_target, route_payload = route_user_command(
                    question,
                    navigator,
                    loc=cur_start_loc,
                    calibration_active=(calibration_start_fix is not None),
                    nav_only=active_nav_only,
                    voice_confidence=voice_confidence,
                    heading=h_start_info.get("heading"),
                    force_confirm=force_confirm,
                    heard_text=heard_text,
                )
                if route_target == "calibrate_start":
                    loc = get_current_location()
                    valid_fix, fix_err = route_optimizer.validate_gps_fix(loc)
                    if not valid_fix:
                        speak(fix_err)
                    else:
                        calibration_start_fix = (loc.lat, loc.lon)
                        speak("Walk twenty steps and say done.")
                    continue

                if route_target == "calibrate_done":
                    loc = get_current_location()
                    valid_fix, fix_err = route_optimizer.validate_gps_fix(loc)
                    if not valid_fix:
                        speak(fix_err)
                        continue
                    step_len = compute_calibrated_step_length(
                        calibration_start_fix[0], calibration_start_fix[1],
                        loc.lat, loc.lon, num_steps=20,
                    )
                    calibration_start_fix = None
                    if step_len is None:
                        speak("Calibration failed, try again on a straight road.")
                    else:
                        APP_CONFIG = set_step_length(step_len)
                        dist_engine.set_step_length(step_len)
                        navigator.step_length = step_len
                        speak(f"Step length calibrated to {step_len:.2f} meters.")
                    continue

                if route_target == "nav":
                    for nav_msg in route_payload:
                        speak(nav_msg, allow_network=False, priority=PRIORITY_NAV)
                    last_warning_time = time.time()
                    continue

                if active_nav_only:
                    speak("Say take me to, then a place name.", allow_network=False)
                    speak("Or say list places.", allow_network=False)
                    last_warning_time = time.time()
                    continue

                if frame is None:
                    if no_camera:
                        speak("Camera is disabled in no-camera mode.", allow_network=False)
                    else:
                        speak("I cannot see the camera right now. Keep the phone camera app open.", allow_network=False)
                    continue

                # Save current frame
                image_path = "temp_capture.jpg"
                cv2.imwrite(image_path, frame)

                speak("Processing visual data, sir.")
                print("Jarvis is thinking... (Gemini 2.5 Flash)")
                print("Jarvis: ", end='', flush=True)
                ask_gemini(question, image_path)

                # Cleanup
                if os.path.exists(image_path):
                    os.remove(image_path)

                print("\nResuming navigation scan...")
                last_warning_time = time.time()
                continue
            finally:
                pending_conf = getattr(navigator, "pending_confirmation", None) is not None
                voice_engine.set_confirmation_active(pending_conf)
                if from_voice and not quit_flag:
                    if pending_conf:
                        voice_engine.open_confirmation_window()
                    elif not active_nav_only:
                        voice_engine.open_followup_window()

        if no_camera:
            time.sleep(0.05)
            continue

        # --- Camera Health Check (runs BEFORE YOLO/depth/floor/stair alerts) ---
        cam_health_res = camera_health.update(
            frame=frame,
            gravity=heading_provider.get_latest_gravity(),
            now=time.monotonic(),
        )
        cam_state = cam_health_res["state"]
        if cam_health_res["double_haptic"]:
            haptics.trigger_double_both()
        if cam_health_res["speak_msg"] and not is_voice_listening():
            cam_msg = cam_health_res["speak_msg"]
            cam_prio = PRIORITY_HAZARD if is_safety_never_stale_phrase(cam_msg) else PRIORITY_NAV
            speak(cam_msg, allow_network=False, priority=cam_prio)

        if cam_health_res["suppress_all_hazards"] or frame is None:
            obstacle_stabilizer.reset()
            prev_raw_depth = None
            prev_safe_floor_mask = None
            prev_stair_result = None
            prev_path_blocked = False
            highest_y_history.clear()
            zero_step_obstacle_type = None
            zero_step_start_time = None
            if show_window:
                ts_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                paused_frame = frame.copy() if frame is not None else None
                paused_banner = CAM_STATE_MESSAGES.get(cam_state, "Camera paused.") + " Alerts paused"
                canvas = draw_camera_health_hud(
                    paused_frame,
                    cam_state,
                    hud_text=f"{active_mode.upper()} | {paused_banner}",
                    hud_color=(0, 0, 255),
                    ts_str=ts_str,
                )
                cv2.imshow("Jarvis View", canvas)
                cv2.waitKey(1)
            else:
                time.sleep(0.03)
            continue

        # --- Navigation Mode ---
        min_yolo_conf = cam_health_res.get("min_yolo_conf")
        run_depth_frame = (frame_count % depth_every == 0)

        t_stage = time.perf_counter()
        results_standard = yolo_model.track(frame, persist=True, imgsz=yolo_imgsz, half=use_cuda_half, verbose=False)
        t_yolo_std = time.perf_counter() - t_stage

        t_stage = time.perf_counter()
        results_nav = nav_model(frame, imgsz=yolo_imgsz, half=use_cuda_half, verbose=False) if nav_model else None
        t_yolo_nav = time.perf_counter() - t_stage
        
        height, width, _ = frame.shape
        screen_area = height * width
        
        obstacle_detected = False
        obstacle_location = "ahead"
        distance_steps = 0
        obstacle_type = "obstacle"
        nav_command = "Stop"
        
        # Combine boxes from both models
        all_boxes = []
        # Filter objects based on active profile valid navigation classes
        current_valid_classes = active_profile.get('valid_nav_classes', [
            'car', 'person', 'bicycle', 'motorcycle', 'bus', 'truck', 
            'fire hydrant', 'bench', 'dog', 'cat'
        ])
        
        for result in results_standard:
            for box in result.boxes:
                coords, cls_id, obj_id, conf = unpack_yolo_box(box)
                if min_yolo_conf is not None and conf < min_yolo_conf:
                    continue
                cls_name = yolo_model.names[cls_id]
                if cls_name not in current_valid_classes:
                    continue # Skip objects not in active profile
                all_boxes.append((coords, cls_name, obj_id))
                
        if results_nav:
            for result in results_nav:
                for box in result.boxes:
                    coords, cls_id, _obj_id, conf = unpack_yolo_box(box)
                    if min_yolo_conf is not None and conf < min_yolo_conf:
                        continue
                    if cls_id not in class_names:
                        continue # Ignore ignored classes (e.g., traffic lights)
                    obs_name = class_names[cls_id]
                    all_boxes.append((coords, obs_name, -1))
                    
        # --- Pre-calculate Depth for filtering (every 2nd frame; reuse previous in between) ---
        t_stage = time.perf_counter()
        if run_depth_frame and depth_estimator:
            raw_depth = depth_estimator.estimate(frame)
            prev_raw_depth = raw_depth
            t_depth = time.perf_counter() - t_stage
        else:
            raw_depth = prev_raw_depth
            t_depth = 0.0
        
        # --- PERCEPTUAL RISK SCORING ---
        # --- CAMERA MOTION GUARD ---
        # Compute median x-shift of all tracked boxes vs last frame
        significant_camera_motion, all_object_centers = compute_camera_motion(
            all_boxes, last_frame_object_centers, width
        )
        last_frame_object_centers = all_object_centers

        highest_risk_score = 0
        largest_box_area = 0.0
        largest_detection = None
        candidates_by_type = {}

        # UI display cap (applied before announcing to user)
        def display_score(score):
            return min(100.0, score)

        for coords, obs_type, obj_id in all_boxes:
            x1, y1, x2, y2 = coords
            x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)

            center_x = float((x1 + x2) / 2.0)
            box_area = float((x2 - x1) * (y2 - y1))
            ratio = float(box_area / screen_area)

            # --- SIDEWALK DRIFT & TURN DETECTION ---
            if obs_type == 'sidewalk':
                if is_voice_listening():
                    continue
                current_time = time.time()
                box_w = float(x2 - x1)
                box_h = float(y2 - y1)
                is_turn = False
                if box_w > box_h * 1.5:
                    if current_time - last_drift_warning > 7.0:
                        if center_x < width * 0.4:
                            speak("Sidewalk curves left ahead.", allow_network=False)
                            last_drift_warning = current_time
                            is_turn = True
                        elif center_x > width * 0.6:
                            speak("Sidewalk curves right ahead.", allow_network=False)
                            last_drift_warning = current_time
                            is_turn = True
                if not is_turn and current_time - last_drift_warning > 7.0:
                    if center_x < width * 0.35:
                        speak("Drifting right. Step left.", allow_network=False)
                        last_drift_warning = current_time
                    elif center_x > width * 0.65:
                        speak("Drifting left. Step right.", allow_network=False)
                        last_drift_warning = current_time
                continue

            # --- REGION OF INTEREST (ROI) FILTER ---
            if center_x < width * 0.25 or center_x > width * 0.75:
                continue

            # --- PRE-CALCULATE STEPS FOR URGENCY BYPASS ---
            steps = 999
            dist_src = "bbox"
            if raw_depth is not None and ratio > 0:
                box_w = x2_i - x1_i
                box_h = y2_i - y1_i
                if obs_type == "pothole":
                    # For pothole: sample bottom 15% of the box (ground contact point)
                    sample_y1 = max(y1_i, int(y2_i - box_h * 0.15))
                    sample_y2 = y2_i
                    sample_x1 = x1_i
                    sample_x2 = x2_i
                else:
                    # Central 50% of the box (x from 25%–75%, y from 25%–75% of the box)
                    sample_y1 = y1_i + int(box_h * 0.25)
                    sample_y2 = y1_i + int(box_h * 0.75)
                    sample_x1 = x1_i + int(box_w * 0.25)
                    sample_x2 = x1_i + int(box_w * 0.75)

                # Clamp within frame boundaries
                sample_y1 = max(0, min(sample_y1, raw_depth.shape[0]))
                sample_y2 = max(0, min(sample_y2, raw_depth.shape[0]))
                sample_x1 = max(0, min(sample_x1, raw_depth.shape[1]))
                sample_x2 = max(0, min(sample_x2, raw_depth.shape[1]))

                if sample_y2 > sample_y1 and sample_x2 > sample_x1:
                    box_depth_region = raw_depth[sample_y1:sample_y2, sample_x1:sample_x2]
                    if box_depth_region.size > 0:
                        # 25th percentile gives near side of object in metric depth (lower = closer, higher = farther)
                        depth_val = float(np.percentile(box_depth_region, 25))
                        dist_meters = dist_engine.raw_depth_to_meters(depth_val)
                        steps = dist_engine.meters_to_steps(dist_meters)
                        dist_src = "depth"
                    else:
                        steps = int(1.5 / math.sqrt(ratio))
                        dist_meters = steps * dist_engine.step_length
                        depth_val = dist_meters / max(1e-4, dist_engine.depth_scale)
                        dist_src = "bbox"
                else:
                    steps = int(1.5 / math.sqrt(ratio))
                    dist_meters = steps * dist_engine.step_length
                    depth_val = dist_meters / max(1e-4, dist_engine.depth_scale)
                    dist_src = "bbox"
            elif ratio > 0:
                steps = int(1.5 / math.sqrt(ratio))
                dist_meters = steps * dist_engine.step_length
                depth_val = dist_meters / max(1e-4, dist_engine.depth_scale)
                dist_src = "bbox"
            else:
                dist_meters = 999.0
                depth_val = 999.0
                dist_src = "bbox"

            if box_area > largest_box_area:
                largest_box_area = float(box_area)
                largest_detection = (obs_type, depth_val, dist_meters, steps, dist_src)

            # --- COLLISION VECTOR PREDICTION (Temporal Tracking) ---
            moving_away, passing_safely = update_object_history(
                object_history,
                obj_id,
                obs_type,
                box_area,
                center_x,
                frame_count,
                width,
                significant_camera_motion,
            )

            # NEVER suppress urgent objects (steps <= 2)
            if (moving_away or passing_safely) and steps > URGENT_STEPS:
                continue # Ignore this object, it's safe!

            # If object is > 0.2% of screen, we calculate risk
            if ratio > 0.002:
                warning_distance = active_profile.get("warning_distance_steps", 5)
                if steps <= warning_distance:
                    if center_x < width * 0.33:
                        temp_location, temp_command = "left", "Move right"
                    elif center_x > width * 0.66:
                        temp_location, temp_command = "right", "Move left"
                    else:
                        temp_location, temp_command = "ahead", "Stop"

                    risk_score = risk_engine.calculate_risk(obs_type, steps, temp_location)
                    prev_c = candidates_by_type.get(obs_type)
                    if prev_c is None or risk_score > prev_c["risk_score"]:
                        candidates_by_type[obs_type] = {
                            "obs_type": obs_type,
                            "steps": int(steps),
                            "location": temp_location,
                            "command": temp_command,
                            "risk_score": float(risk_score),
                        }
                    if risk_score > highest_risk_score or (risk_score == highest_risk_score and steps < distance_steps):
                        highest_risk_score, obstacle_detected, distance_steps = risk_score, True, steps
                        obstacle_type, obstacle_location, nav_command = obs_type, temp_location, temp_command
                        
        # Calibration aid: print reported dist_meters and steps for the largest detection each frame
        if DEBUG_DEPTH:
            if largest_detection:
                l_type, l_raw, l_scaled, l_steps, l_src = largest_detection
                print(f"[DEBUG_DEPTH] Largest: '{l_type}' | raw={l_raw:.2f}m scaled={l_scaled:.2f}m steps={l_steps} src={l_src}")
            else:
                print("[DEBUG_DEPTH] Largest: None")

        # --- 3D Depth Engine (Generic Obstacles & Walls) ---
        has_yolo_obstacle = any(obs_name != "sidewalk" for _c, obs_name, _oid in all_boxes)
        allow_depth_wall = (not cam_health_res.get("require_yolo_for_wall", False)) or has_yolo_obstacle
        if (not obstacle_detected) and allow_depth_wall and (raw_depth is not None) and free_space_engine:
            corridors = free_space_engine.estimate(raw_depth)
            if corridors:
                wall = corridors.get("wall_geometry", {})
                # Check for Wall First
                if wall.get("detected", False):
                    wall_steps = free_space_engine.dist_engine.calculate_safe_forward_steps(wall.get("distance_meters", 999))
                    # Warn if the wall is 0 to 4 steps away
                    if 0 <= wall_steps <= 4:
                        wall_risk = risk_engine.calculate_risk("Wall", wall_steps, "ahead")
                        candidates_by_type["Wall"] = {
                            "obs_type": "Wall",
                            "steps": int(wall_steps),
                            "location": "ahead",
                            "command": "Stop",
                            "risk_score": float(wall_risk),
                        }
                        highest_risk_score = wall_risk
                        obstacle_detected = True
                        obstacle_type = "Wall"
                        obstacle_location = "ahead"
                        distance_steps = wall_steps
                        nav_command = "Stop"
                
                # Check generic blockages if no wall
                if not obstacle_detected:
                    for direction in ["CENTER", "LEFT", "RIGHT"]:
                        steps = corridors[direction].get("safe_steps", 999)
                        if steps <= 3: # Generic solid objects closer threshold
                            obstacle_detected = True
                            obstacle_type = "Large structure"
                            distance_steps = steps
                            
                            if direction == "LEFT":
                                obstacle_location = "left"
                                nav_command = "Move right"
                            elif direction == "RIGHT":
                                obstacle_location = "right"
                                nav_command = "Move left"
                            else:
                                obstacle_location = "ahead"
                                nav_command = "Stop"
                            highest_risk_score = risk_engine.calculate_risk(obstacle_type, distance_steps, obstacle_location)
                            candidates_by_type[obstacle_type] = {
                                "obs_type": obstacle_type,
                                "steps": int(distance_steps),
                                "location": obstacle_location,
                                "command": nav_command,
                                "risk_score": float(highest_risk_score),
                            }
                            break

        # --- 3D Depth-Based Stair & Step-Edge Detector (same frames as depth) ---
        t_stage = time.perf_counter()
        if run_depth_frame:
            stair_result = stair_detector.detect(raw_depth, dist_engine) if (raw_depth is not None and stair_detector) else None
            prev_stair_result = stair_result
            t_stair = time.perf_counter() - t_stage
        else:
            stair_result = prev_stair_result
            t_stair = 0.0

        if stair_result:
            s_type = stair_result["obs_type"]
            s_steps = stair_result["steps"]
            s_location = "ahead"
            s_command = "Stop"
            s_risk = risk_engine.calculate_risk(s_type, s_steps, s_location)
            candidates_by_type[s_type] = {
                "obs_type": s_type,
                "steps": int(s_steps),
                "location": s_location,
                "command": s_command,
                "risk_score": float(s_risk),
            }
            # Stair detector has highest priority over generic obstacles and surface changes
            if s_risk > highest_risk_score or not obstacle_detected or obstacle_type in ("Wall", "Large structure", "Path Blocked"):
                highest_risk_score = s_risk
                obstacle_detected = True
                obstacle_type = s_type
                obstacle_location = s_location
                distance_steps = s_steps
                nav_command = s_command
                            
        # --- FLOOR TRACKER (Region Growing; same frames as depth) ---
        t_stage = time.perf_counter()
        if run_depth_frame:
            safe_floor_mask, highest_y = floor_tracker.process_frame(frame)
            prev_safe_floor_mask = safe_floor_mask
            t_floor = time.perf_counter() - t_stage
            if safe_floor_mask is not None:
                highest_y_history.append(highest_y)
                # Trigger "Path Blocked" only if median of last 5 > 0.6*height AND at least 4 of the 5 frames individually exceed it
                if len(highest_y_history) == 5:
                    median_y = np.median(highest_y_history)
                    exceeds_threshold_count = sum(1 for y in highest_y_history if y > height * 0.60)
                    prev_path_blocked = (median_y > height * 0.60 and exceeds_threshold_count >= 4)
                else:
                    prev_path_blocked = False
            else:
                highest_y_history.clear()
                prev_path_blocked = False
        else:
            safe_floor_mask = prev_safe_floor_mask
            t_floor = 0.0

        # Stair detector takes priority over surface change in the same frame
        if prev_path_blocked and not obstacle_detected and not stair_result:
            obstacle_detected = True
            obstacle_type = "Path Blocked"
            obstacle_location = "ahead"
            distance_steps = 0 # No step count
            nav_command = "Stop"
            highest_risk_score = risk_engine.calculate_risk("Path Blocked", 0, "ahead")

        # Hysteresis filter, alert cooldown, and 'Path is clear.' 3s absence debounce
        current_time = time.time()
        cur_type = obstacle_stabilizer.current["obs_type"] if obstacle_stabilizer.current else None

        ZERO_STEP_SILENT_TYPES = ["Wall", "Large structure", "obstacle", "bench", "door", "stairs up"]
        is_silenced = False
        if obstacle_detected:
            if distance_steps == 0 and obstacle_type in ZERO_STEP_SILENT_TYPES:
                if zero_step_obstacle_type == obstacle_type:
                    pass
                else:
                    zero_step_obstacle_type = obstacle_type
                    zero_step_start_time = current_time
            else:
                zero_step_obstacle_type = None
                zero_step_start_time = None
            is_silenced = (
                distance_steps == 0
                and obstacle_type in ZERO_STEP_SILENT_TYPES
                and zero_step_start_time is not None
                and (current_time - zero_step_start_time > 5.0)
            )
        else:
            zero_step_obstacle_type = None
            zero_step_start_time = None

        has_bad_floor = bool(stair_detector and stair_detector.has_bad_floor_fit)
        alert_res = obstacle_stabilizer.evaluate_alert(
            obstacle_detected,
            obs_type=obstacle_type if obstacle_detected else None,
            steps=distance_steps,
            location=obstacle_location,
            command=nav_command,
            risk_score=highest_risk_score,
            fallback_candidate=candidates_by_type.get(cur_type) if cur_type else None,
            now=current_time,
            safe_floor_ok=(safe_floor_mask is not None),
            has_bad_floor=has_bad_floor,
            zero_step_silenced=is_silenced,
            muted_while_listening=is_voice_listening(),
            suppress_clear=bool(cam_health_res.get("suppress_path_clear", False)),
        )
        stabilized = alert_res.get("stabilized")
        if stabilized is not None:
            obstacle_detected = True
            obstacle_type = stabilized["obs_type"]
            distance_steps = stabilized["steps"]
            obstacle_location = stabilized["location"]
            nav_command = stabilized["command"]
            highest_risk_score = stabilized["risk_score"]
        else:
            obstacle_detected = False

        if alert_res["action"] == "hazard":
            msg = alert_res["msg"]
            cmd_lower = nav_command.lower()
            listening_stop_haptic = False
            if alert_res["preempt"]:
                clear_tts_queue()
            if alert_res["haptic_only"]:
                tag = "[Haptic-Only (Listening)]" if is_voice_listening() else "[Haptic-Only]"
                print(f"{tag}: {msg}")
                if is_voice_listening() and "stop" in cmd_lower:
                    _trigger_critical_haptic_or_beep(haptics)
                    listening_stop_haptic = True
            else:
                speak(msg, allow_network=False, priority=PRIORITY_HAZARD)
                last_hazard_spoken_time = time.time()
                navigator.on_hazard_spoken(msg, loc=get_current_location())
                if highest_risk_score >= 70:
                    hazard_db.log_hazard(obstacle_type, display_score(highest_risk_score))

            if "left" in cmd_lower:
                haptics.trigger_left()
            elif "right" in cmd_lower:
                haptics.trigger_right()
            elif "stop" in cmd_lower and not listening_stop_haptic:
                haptics.trigger_both()

            last_hazard_time = current_time
            last_spoken_obstacle = obstacle_stabilizer.last_spoken_obstacle
            last_spoken_distance = obstacle_stabilizer.last_spoken_distance
            last_spoken_is_urgent = (distance_steps <= URGENT_STEPS)
        elif alert_res["action"] == "clear":
            speak(alert_res["msg"], allow_network=False)
            last_clear_time = current_time
            last_spoken_obstacle = "Clear"
            last_spoken_distance = 0
            last_spoken_is_urgent = False
                
        # Display the frame only when --show is passed
        if show_window:
            t_stage = time.perf_counter()
            annotated_frame = results_standard[0].plot()
            
            # --- Draw Floor Segmentation (Green Carpet) ---
            if safe_floor_mask is not None:
                green_overlay = np.zeros_like(annotated_frame)
                green_overlay[safe_floor_mask > 0] = (0, 255, 0) # Solid green where safe
                # Blend it translucently over the camera feed
                cv2.addWeighted(green_overlay, 0.3, annotated_frame, 1.0, 0, annotated_frame)
            
            # 1. Draw Drift Lines (The "Blue Lines" you wanted)
            cv2.line(annotated_frame, (int(width * 0.35), 0), (int(width * 0.35), height), (255, 0, 0), 2)
            cv2.line(annotated_frame, (int(width * 0.65), 0), (int(width * 0.65), height), (255, 0, 0), 2)
            
            # 2. Draw Collision Vector Status
            for coords, obs_type, obj_id in all_boxes:
                if obj_id != -1 and obj_id in object_history:
                    x1, y1, x2, y2 = map(int, coords)
                    current_area = float((x2 - x1) * (y2 - y1))
                    current_center_x = float((x1 + x2) / 2.0)

                    hist = object_history[obj_id]
                    areas = list(hist["areas"])
                    xs = list(hist["xs"])

                    status = None
                    color = (255, 255, 255)
                    if len(areas) >= 5:
                        prev_area = areas[-2]
                        prev_center_x = xs[-2]

                        if current_area < prev_area * 0.97:
                            status = "SAFE (Moving Away)"
                            color = (0, 255, 0) # Green
                        elif abs(current_center_x - prev_center_x) > (width * 0.03):
                            status = "SAFE (Passing By)"
                            color = (255, 255, 0) # Yellow/Cyan-ish
                        else:
                            status = "WARNING (Approaching)"
                            color = (0, 0, 255) # Red

                    if status:
                        # Draw the status text under the bounding box
                        cv2.putText(annotated_frame, status, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # 3. Draw custom detections (Sidewalks, Doors) in Orange
            if results_nav:
                for box in results_nav[0].boxes:
                    coords, cls_id, _obj_id, _conf = unpack_yolo_box(box)
                    if cls_id not in class_names:
                        continue
                    x1, y1, x2, y2 = map(int, coords)
                    obs_name = class_names[cls_id].capitalize()
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 165, 255), 3) # Orange
                    cv2.putText(annotated_frame, obs_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

            # Draw active detection summary HUD (shows depth/stair/floor & YOLO hazards)
            if obstacle_detected:
                if obstacle_type == "Path Blocked":
                    hud_text = f"{active_mode.upper()} | Surface change ahead"
                else:
                    hud_steps = f"{min(int(distance_steps), 10)}st" if distance_steps > 0 else "CLOSE"
                    hud_text = f"{active_mode.upper()} | {nav_command}: {obstacle_type} {obstacle_location} ({hud_steps})"
                hud_color = (0, 0, 255) if distance_steps <= 2 else (0, 200, 255)
            else:
                hud_text = f"{active_mode.upper()} | Path clear"
                hud_color = (0, 255, 0)
            ts_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            draw_camera_health_hud(
                annotated_frame,
                cam_state,
                hud_text=hud_text,
                hud_color=hud_color,
                ts_str=ts_str,
            )

            cv2.imshow("Jarvis View", annotated_frame)
            cv2.waitKey(1)
            t_display = time.perf_counter() - t_stage
        else:
            t_display = 0.0
        t_total = time.perf_counter() - t_loop_start

        perf_totals["capture"] += t_capture
        perf_totals["yolo_std"] += t_yolo_std
        perf_totals["yolo_nav"] += t_yolo_nav
        perf_totals["depth"] += t_depth
        perf_totals["stair"] += t_stair
        perf_totals["floor"] += t_floor
        perf_totals["display"] += t_display
        perf_totals["total"] += t_total
        perf_count += 1
        if perf_count % 50 == 0:
            avg_ms = {k: (perf_totals[k] / 50.0) * 1000.0 for k in perf_keys}
            fps = 1000.0 / avg_ms["total"] if avg_ms["total"] > 0 else 0.0
            print(
                f"[PERF frame {perf_count}] "
                f"capture={avg_ms['capture']:.1f}ms | "
                f"yolo_std={avg_ms['yolo_std']:.1f}ms | "
                f"yolo_nav={avg_ms['yolo_nav']:.1f}ms | "
                f"depth={avg_ms['depth']:.1f}ms | "
                f"floor={avg_ms['floor']:.1f}ms | "
                f"stair={avg_ms['stair']:.1f}ms | "
                f"display={avg_ms['display']:.1f}ms | "
                f"total={avg_ms['total']:.1f}ms ({fps:.2f} FPS)"
            )
            perf_totals = {k: 0.0 for k in perf_keys}

        # --- Increment frame counter and prune stale object_history entries ---
        frame_count += 1
        stale_ids = [oid for oid, hist in object_history.items() if frame_count - hist.get("last_seen", 0) > 30]
        for oid in stale_ids:
            del object_history[oid]

    audio_beacon.stop()
    heading_provider.stop()
    if cap is not None:
        cap.release()
    if show_window:
        cv2.destroyAllWindows()
    speak("Shutting down. Goodbye, sir.", allow_network=False)

if __name__ == "__main__":
    main()
