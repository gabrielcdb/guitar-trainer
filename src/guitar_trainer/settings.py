"""User settings: defaults, validation, JSON persistence in the user's home directory.

The settings file lives in ``~/.guitar-trainer/settings.json`` (override the folder with the
``GUITAR_TRAINER_HOME`` environment variable, or the file with ``--settings``). Files written by the
original French version of the app are migrated transparently.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from .audio import DEFAULT_SENSITIVITY, SENSITIVITY
from .exercise import MAX_LEVEL
from .game import MODES

log = logging.getLogger(__name__)

DEMO_INPUT = "Demo (virtual guitarist)"
DEFAULT_INPUT = "Default microphone"
DEFAULT_OUTPUT = "Default output"

DEFAULTS: dict = {
    "mode": "chords",
    "bpm": 60,
    "level": 1,
    "beats_per_chord": 1,
    "auto_level": True,
    "duration": 2,
    "metronome": True,
    "input": DEFAULT_INPUT,
    "output": DEFAULT_OUTPUT,
    "sensitivity": DEFAULT_SENSITIVITY,
    "latency_ms": 0,
    "best": {},
    "play_note": False,
    "french": False,
}
BPM_RANGE = (30, 200)
LATENCY_RANGE = (-200, 200)
BEATS_PER_CHORD = (1, 2, 4)
DURATIONS = (1, 2, 3, 5, 10, 0)  # minutes, 0 = endless

# values written by the original French version
_LEGACY_MODES = {"Accords": "chords", "Arpèges": "arpeggios", "Rythmique": "rhythm", "Accordeur": "chords"}
_LEGACY_SENSITIVITY = {"Basse": "Low", "Moyenne": "Medium", "Haute": "High"}
_LEGACY_INPUTS = {"Micro par défaut": DEFAULT_INPUT, "Démo (guitare synthétique)": DEMO_INPUT}
_LEGACY_OUTPUTS = {"Sortie par défaut": DEFAULT_OUTPUT}
_LEGACY_TUNER_MODES = {"manuel": "manual", "guide": "guided"}


def settings_dir() -> Path:
    env = os.environ.get("GUITAR_TRAINER_HOME")
    return Path(env) if env else Path.home() / ".guitar-trainer"


def default_settings_path() -> Path:
    return settings_dir() / "settings.json"


def _clamp(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


def normalize(raw: dict) -> dict:
    """Merge with the defaults, migrate legacy values and clamp everything to valid ranges."""
    s = dict(DEFAULTS)
    s["best"] = {}
    s.update(raw or {})
    s["mode"] = _LEGACY_MODES.get(s["mode"], s["mode"])
    if s["mode"] not in MODES:
        s["mode"] = DEFAULTS["mode"]
    s["sensitivity"] = _LEGACY_SENSITIVITY.get(s["sensitivity"], s["sensitivity"])
    if s["sensitivity"] not in SENSITIVITY:
        s["sensitivity"] = DEFAULT_SENSITIVITY
    s["input"] = _LEGACY_INPUTS.get(s["input"], s["input"])
    s["output"] = _LEGACY_OUTPUTS.get(s["output"], s["output"])
    s["bpm"] = _clamp(s["bpm"], *BPM_RANGE, DEFAULTS["bpm"])
    s["level"] = _clamp(s["level"], 1, MAX_LEVEL, 1)
    s["latency_ms"] = _clamp(s["latency_ms"], *LATENCY_RANGE, 0)
    if s["beats_per_chord"] not in BEATS_PER_CHORD:
        s["beats_per_chord"] = DEFAULTS["beats_per_chord"]
    if s["duration"] not in DURATIONS:
        s["duration"] = DEFAULTS["duration"]
    best = s["best"] if isinstance(s["best"], dict) else {}
    s["best"] = {}
    for k, v in best.items():
        k = _LEGACY_MODES.get(k, k)
        if k in MODES and isinstance(v, int):
            s["best"][k] = max(v, s["best"].get(k, 0))
    if "tuner_mode" in s:
        s["tuner_mode"] = _LEGACY_TUNER_MODES.get(s["tuner_mode"], s["tuner_mode"])
    for key in ("auto_level", "metronome", "play_note", "french"):
        s[key] = bool(s[key])
    return s


def load_settings(path: str | Path | None = None) -> dict:
    path = Path(path) if path else default_settings_path()
    raw = {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raw = {}
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        log.warning("Could not read settings %s (%s): using defaults", path, exc)
    return normalize(raw)


def save_settings(s: dict, path: str | Path | None = None, keep_input: str | None = None) -> bool:
    """Write the settings; keep_input replaces the input (--demo must not overwrite the menu choice)."""
    path = Path(path) if path else default_settings_path()
    if keep_input is not None:
        s = dict(s, input=keep_input)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf-8")
        return True
    except OSError as exc:
        log.warning("Could not save settings to %s: %s", path, exc)
        return False
