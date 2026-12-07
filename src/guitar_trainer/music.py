"""Music theory: note names, frequencies, standard tuning and chord formulas."""

from __future__ import annotations

import math
import re

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FR = ["Do", "Do#", "Ré", "Ré#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
FLAT_TO_SHARP = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}

# Standard tuning, low string (index 0, "6th string") -> high string (index 5, "1st string")
TUNING = [40, 45, 50, 55, 59, 64]  # E2 A2 D3 G3 B3 E4 (MIDI)
STRING_LABELS = ["E", "A", "D", "G", "B", "e"]
STRING_LABELS_FR = ["Mi", "La", "Ré", "Sol", "Si", "mi"]
N_STRINGS = 6

# Intervals (semitones above the root) of each chord type: (required, optional)
CHORD_FORMULAS: dict[str, tuple[set[int], set[int]]] = {
    "": ({0, 4, 7}, set()),
    "m": ({0, 3, 7}, set()),
    "5": ({0, 7}, set()),
    "6": ({0, 4, 9}, {7}),
    "7": ({0, 4, 10}, {7}),
    "9": ({0, 4, 10, 2}, {7}),
    "11": ({0, 10, 5}, {2, 4, 7}),
    "13": ({0, 4, 10, 9}, {2, 7}),
    "7sus4": ({0, 5, 10}, {7}),
    "Maj7": ({0, 4, 11}, {7}),
    "add9": ({0, 4, 2}, {7}),
    "aug": ({0, 4, 8}, set()),
    "dim": ({0, 3, 6}, {9}),
    "m6": ({0, 3, 9}, {7}),
    "m7": ({0, 3, 10}, {7}),
    "m7b5": ({0, 3, 6, 10}, set()),
    "m9": ({0, 3, 10, 2}, {7}),
    "sus2": ({0, 2, 7}, set()),
    "sus4": ({0, 5, 7}, set()),
}

_CHORD_RE = re.compile(r"^([A-G][#b]?)(.*)$")


def midi_to_freq(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def freq_to_midi(f: float) -> float:
    return 69 + 12 * math.log2(f / 440.0)


def midi_name(m: float, fr: bool = False) -> str:
    """MIDI note (possibly fractional) -> name with octave, e.g. 64 -> 'E4'."""
    names = NOTE_NAMES_FR if fr else NOTE_NAMES
    m = int(round(m))
    return f"{names[m % 12]}{m // 12 - 1}"


def pc_name(pc: int, fr: bool = False) -> str:
    """Pitch class (0..11) -> name."""
    return (NOTE_NAMES_FR if fr else NOTE_NAMES)[pc % 12]


# --- Displayed notation: English letters (C D E) or French solfège (Do Ré Mi), chosen in the menu.
_french = False


def set_french(on: bool) -> None:
    global _french
    _french = bool(on)


def is_french() -> bool:
    return _french


def note_label(m: float) -> str:
    """Note name with octave in the selected notation."""
    return midi_name(m, fr=_french)


def pc_label(pc: int) -> str:
    return pc_name(pc, fr=_french)


def string_label(s: int) -> str:
    return (STRING_LABELS_FR if _french else STRING_LABELS)[s]


def chord_label(name: str) -> str:
    """'A#m7' -> 'La#m7' in French notation; returns the text unchanged if it is not a chord."""
    if not _french:
        return name
    try:
        root, suffix = parse_chord_name(name)
    except ValueError:
        return name
    return NOTE_NAMES_FR[root] + suffix


def parse_chord_name(name: str) -> tuple[int, str]:
    """'A#m7b5' -> (10, 'm7b5'). Flats are accepted ('Bbm' -> (10, 'm'))."""
    m = _CHORD_RE.match(name)
    if not m:
        raise ValueError(name)
    root, suffix = m.groups()
    root = FLAT_TO_SHARP.get(root, root)
    if root not in NOTE_NAMES:  # e.g. 'Cb', 'Fb'
        raise ValueError(name)
    return NOTE_NAMES.index(root), suffix


def chord_name(root_pc: int, suffix: str) -> str:
    return NOTE_NAMES[root_pc % 12] + suffix


def voicing_midis(frets: list[int]) -> list[int]:
    """frets: 6 integers (-1 = muted) -> MIDI notes played (low -> high)."""
    return [TUNING[s] + f for s, f in enumerate(frets) if f >= 0]


def check_voicing(name: str, frets: list[int]) -> tuple[bool, str]:
    """Compare a fingering with the chord's theoretical formula -> (ok, message)."""
    root, suffix = parse_chord_name(name)
    if suffix not in CHORD_FORMULAS:
        return False, f"unknown chord type '{suffix}'"
    req, opt = CHORD_FORMULAS[suffix]
    played = {(m - root) % 12 for m in voicing_midis(frets)}
    extra = played - req - opt
    missing = req - played
    if extra:
        return False, "foreign notes: " + ",".join(pc_name(root + i) for i in sorted(extra))
    # tolerance: extended chords may omit a single required note (other than the root)
    if missing - {0} and (len(missing) > 1 or suffix in ("", "m", "5", "sus2", "sus4", "aug", "dim")):
        return False, "missing: " + ",".join(pc_name(root + i) for i in sorted(missing))
    return True, ""
