"""Chord database, difficulty, and musical exercise generation (not pure randomness).

Chords follow real harmonic progressions (I-V-vi-IV, ii-V-I, Andalusian cadence, circle of
fifths...) in a key that drifts slowly (neighbouring fifths). The level sets the vocabulary
(triads -> sevenths -> barre chords -> extended chords) and how much the fingers have to move
between chords, which also increases during a session.
"""

from __future__ import annotations

import json
import math
import random
from importlib import resources
from pathlib import Path

from .music import CHORD_FORMULAS, NOTE_NAMES, TUNING, parse_chord_name

ALL_SUFFIXES = set(CHORD_FORMULAS)
# level -> (name, allowed suffixes, max difficulty, open chords only, target move cost)
LEVELS = {
    1: ("First chords", {"", "m"}, 2.9, True, 1.6),
    2: ("Pop changes", {"", "m"}, 3.2, True, 2.4),
    3: ("Sevenths & colours", {"", "m", "7", "m7", "Maj7", "sus2", "sus4", "add9"}, 3.8, True, 3.0),
    4: ("Barre chords", {"", "m", "7", "m7", "Maj7", "sus2", "sus4", "add9", "5"}, 5.6, False, 3.8),
    5: (
        "Jazz & extended",
        {
            "",
            "m",
            "7",
            "m7",
            "Maj7",
            "sus2",
            "sus4",
            "add9",
            "5",
            "6",
            "m6",
            "9",
            "m9",
            "7sus4",
            "m7b5",
            "dim",
        },
        6.8,
        False,
        4.5,
    ),
    6: ("Fretboard master", ALL_SUFFIXES, 99, False, 5.3),
}
MAX_LEVEL = max(LEVELS)

SUFFIX_COST = {
    "": 0, "m": 0, "5": 0.2, "7": 0.3, "m7": 0.3, "sus2": 0.3, "sus4": 0.3, "Maj7": 0.4,
    "add9": 0.5, "6": 0.6, "m6": 0.7, "7sus4": 0.6, "9": 0.9, "m9": 0.9, "11": 1.1,
    "13": 1.1, "dim": 1.0, "aug": 1.0, "m7b5": 1.0,
}  # fmt: skip


class Chord:
    def __init__(self, name: str, d: dict):
        self.name = name
        self.root, self.suffix = parse_chord_name(name)
        self.frets: list[int] = d["frets"]
        self.barre: dict | None = d.get("barre")
        self.source: str = d.get("source", "")
        self.midis = [TUNING[s] + f for s, f in enumerate(self.frets) if f >= 0]
        pressed = [f for f in self.frets if f > 0]
        self.position = min(pressed) if pressed else 0
        self.top = max(pressed) if pressed else 0
        self.is_open = not self.barre and self.top <= 4 and 0 in self.frets
        self.difficulty = self._difficulty(pressed)

    def _difficulty(self, pressed: list[int]) -> float:
        if self.barre:
            fingers = 1 + sum(1 for f in self.frets if f > self.barre["fret"])
        else:
            fingers = len(pressed)
        span = (self.top - self.position) if pressed else 0
        d = 1.0 + 0.5 * max(0, fingers - 2) + 0.7 * max(0, span - 2) + 0.25 * max(0, self.position - 3)
        d += 2.0 if self.barre else 0.0
        d += 2.5 if fingers > 4 else 0.0
        played = [s for s, f in enumerate(self.frets) if f >= 0]
        # muted strings in the middle of the voicing are harder
        d += 0.4 * sum(1 for s in range(played[0], played[-1]) if self.frets[s] < 0)
        return d + SUFFIX_COST.get(self.suffix, 1.0)

    def bass_string(self) -> int:
        """Lowest string playing the root (among the 3 low strings), else the lowest played string."""
        played = [s for s in range(6) if self.frets[s] >= 0]
        for s in played:
            if s <= 2 and (TUNING[s] + self.frets[s]) % 12 == self.root:
                return s
        return played[0]

    def __repr__(self) -> str:
        return f"<{self.name} {self.frets}>"


def move_cost(a: Chord, b: Chord) -> float:
    """Effort to go from chord a to chord b (fingers moving, position jumps)."""
    cost = 0.0
    for fa, fb in zip(a.frets, b.frets):
        if fa == fb:
            continue
        if fa > 0 and fb > 0:
            cost += 0.5 + 0.25 * abs(fa - fb)
        elif fa > 0 or fb > 0:
            cost += 0.6
        else:
            cost += 0.2
    cost += 0.3 * abs(a.position - b.position)
    if (a.barre is None) != (b.barre is None):
        cost += 1.0
    return cost


def load_chord_data(path: str | Path | None = None) -> dict:
    """Raw chord fingerings: the bundled chords.json unless another path is given."""
    if path is None:
        text = resources.files(__package__).joinpath("chords.json").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    return json.loads(text)


class ChordDB:
    def __init__(self, path: str | Path | None = None):
        raw = load_chord_data(path)
        self.chords = {n: Chord(n, d) for n, d in raw.items() if "warning" not in d}

    def __getitem__(self, name: str) -> Chord:
        return self.chords[name]

    def __contains__(self, name: str) -> bool:
        return name in self.chords

    def __len__(self) -> int:
        return len(self.chords)

    def names(self) -> list[str]:
        return list(self.chords)

    def pool(self, level: int) -> dict[str, Chord]:
        _, suffixes, dmax, open_only, _ = LEVELS[level]
        return {
            n: c
            for n, c in self.chords.items()
            if c.suffix in suffixes and c.difficulty <= dmax and (c.is_open or not open_only)
        }


# --------------------------------------------------------------------------- progressions

# degree -> (semitones above the major tonic, function)
DEGREES = {
    "I": (0, "maj"), "ii": (2, "min"), "iii": (4, "min"), "IV": (5, "maj"), "V": (7, "dom"),
    "vi": (9, "min"), "vii": (11, "dim"), "bVII": (10, "maj"), "II": (2, "dom"), "III": (4, "dom"),
    "VI": (9, "dom"), "iv": (5, "min"), "bVI": (8, "maj"),
}  # fmt: skip
# (minimum level, name, degrees)
TEMPLATES = [
    (1, "Duo I-V", ["I", "V"]),
    (1, "Duo I-IV", ["I", "IV"]),
    (1, "Duo vi-IV", ["vi", "IV"]),
    (1, "Duo vi-V", ["vi", "V"]),
    (1, "Duo I-vi", ["I", "vi"]),
    (1, "Duo ii-V", ["ii", "V"]),
    (1, "Duo vi-iii", ["vi", "iii"]),
    (1, "Trio I-IV-V", ["I", "IV", "V"]),
    (2, "Pop I-V-vi-IV", ["I", "V", "vi", "IV"]),
    (2, "Fifties I-vi-IV-V", ["I", "vi", "IV", "V"]),
    (2, "Sensitive vi-IV-I-V", ["vi", "IV", "I", "V"]),
    (2, "Rock I-IV-V-IV", ["I", "IV", "V", "IV"]),
    (2, "Ballad I-V-IV-V", ["I", "V", "IV", "V"]),
    (2, "Minor vi-V-IV-V", ["vi", "V", "IV", "V"]),
    (2, "Folk I-IV-I-V", ["I", "IV", "I", "V"]),
    (3, "Cadence ii-V-I-vi", ["ii", "V", "I", "vi"]),
    (3, "Climb I-iii-IV-V", ["I", "iii", "IV", "V"]),
    (3, "Fifths vi-ii-V-I", ["vi", "ii", "V", "I"]),
    (3, "Turnaround I-vi-ii-V", ["I", "vi", "ii", "V"]),
    (3, "Andalusian vi-V-IV-III", ["vi", "V", "IV", "III"]),
    (3, "Minor vi-IV-V-III", ["vi", "IV", "V", "III"]),
    (3, "Mixolydian I-bVII-IV-V", ["I", "bVII", "IV", "V"]),
    (4, "Pachelbel", ["I", "V", "vi", "iii", "IV", "I", "IV", "V"]),
    (4, "Creep I-III-IV-iv", ["I", "III", "IV", "iv"]),
    (4, "Epic vi-IV-V-I", ["vi", "IV", "V", "I"]),
    (4, "Dominants I-VI-ii-V", ["I", "VI", "ii", "V"]),
    (5, "Circle of fifths", ["I", "IV", "vii", "iii", "vi", "ii", "V", "I"]),
    (5, "Jazz iii-vi-ii-V", ["iii", "vi", "ii", "V"]),
    (5, "Secondary I-II-ii-V", ["I", "II", "ii", "V"]),
    (6, "Borrowed I-bVI-IV-V", ["I", "bVI", "IV", "V"]),
    (6, "Chromatic I-III-vi-bVI", ["I", "III", "vi", "bVI"]),
]

# possible chord colours per function and minimum level: (level, suffix, weight)
COLORS = {
    "maj": [(1, "", 3.0), (3, "Maj7", 1.0), (3, "add9", 0.8), (3, "sus2", 0.6), (3, "sus4", 0.5),
            (4, "5", 0.3), (5, "6", 0.7), (6, "aug", 0.15)],
    "min": [(1, "m", 3.0), (3, "m7", 1.2), (5, "m9", 0.6), (5, "m6", 0.4)],
    "dom": [(1, "", 2.0), (3, "7", 2.0), (3, "sus4", 0.4), (5, "9", 0.8), (5, "7sus4", 0.6),
            (6, "13", 0.7), (6, "11", 0.3)],
    "dim": [(3, "m7b5", 1.0), (5, "dim", 1.0)],
}  # fmt: skip


def keys_for_level(level: int) -> list[int]:
    if level <= 3:
        return [0, 7, 2, 9, 4]  # C, G, D, A, E: open-string guitar keys
    if level == 4:
        return [0, 7, 2, 9, 4, 5, 10, 11]
    return list(range(12))


class ProgressionGenerator:
    def __init__(self, db: ChordDB, level: int = 1, seed=None):
        self.db = db
        self.level = level
        self.rng = random.Random(seed)
        self.key: int | None = None
        self.last_chord: Chord | None = None
        self.last_template: str | None = None
        self.phrases = 0
        self.current_name = ""

    def _realize(self, degrees: list[str], key: int, pool: dict[str, Chord]) -> list[Chord] | None:
        """Choose a chord colour per degree (consistent over the whole phrase)."""
        chosen: dict[str, Chord] = {}
        out = []
        for deg in degrees:
            if deg not in chosen:
                off, func = DEGREES[deg]
                root = (key + off) % 12
                opts = [(NOTE_NAMES[root] + suf, w) for lvl, suf, w in COLORS[func] if lvl <= self.level]
                opts = [(n, w) for n, w in opts if n in pool]
                if not opts:
                    return None
                names, weights = zip(*opts)
                chosen[deg] = pool[self.rng.choices(names, weights)[0]]
            out.append(chosen[deg])
        return out

    def next_phrase(self, min_len: int = 8) -> list[Chord]:
        """A phrase of chords (a repeated progression) with no two identical consecutive chords."""
        level = self.level
        pool = self.db.pool(level)
        keys = keys_for_level(level)
        target = LEVELS[level][4] + min(0.6, 0.05 * self.phrases)
        if self.key is None or self.key not in keys:
            self.key = self.rng.choice(keys)
        elif self.phrases and self.rng.random() < 0.4:
            near = [k for k in keys if (k - self.key) % 12 in (5, 7, 3, 9)]  # fifths and relatives
            self.key = self.rng.choice(near or keys)
        cands = []
        for key in [self.key] + [k for k in keys if k != self.key]:
            for lvl, name, degrees in TEMPLATES:
                if lvl > level or (level >= 2 and len(degrees) < 3):  # duos: level 1 only
                    continue
                for _ in range(2):
                    chords = self._realize(degrees, key, pool)
                    if chords is None:
                        break
                    seq = [c.name for c in chords]
                    if any(seq[i] == seq[(i + 1) % len(seq)] for i in range(len(seq))):
                        continue
                    cost = sum(
                        move_cost(chords[i], chords[(i + 1) % len(chords)]) for i in range(len(chords))
                    ) / len(chords)
                    w = math.exp(-((cost - target) ** 2) / (2 * 1.1**2)) + 0.02
                    w *= 0.25 if name == self.last_template else 1.0
                    w *= 1.0 if key == self.key else 0.08
                    w *= 1.0 + 0.4 * (lvl == level)  # favour what is new at this level
                    cands.append((w, key, name, chords))
            if len(cands) >= 6:
                break
        _, key, name, chords = self.rng.choices(cands, [c[0] for c in cands])[0]
        self.key, self.last_template, self.current_name = key, name, name
        # start the loop on a chord whose root differs from the previous chord
        if self.last_chord is not None:
            for k in range(len(chords)):
                rot = chords[k:] + chords[:k]
                if rot[0].root != self.last_chord.root:
                    chords = rot
                    break
        reps = max(1, math.ceil(min_len / len(chords)))
        phrase = chords * reps
        self.last_chord = phrase[-1]
        self.phrases += 1
        return phrase


# --------------------------------------------------------------------------- arpeggios

# (level, name, notes per beat, voices); "B" = bass, "A" = alternate bass, 3/4/5 = G/B/high-e strings
ARP_PATTERNS = [
    (1, "Simple climb", 1, ["B", 3, 4, 5]),
    (2, "Up and down", 1, ["B", 3, 4, 5, 4, 3]),
    (3, "Up and down in eighths", 2, ["B", 3, 4, 5, 4, 3, 4, 3]),
    (4, "Alternating bass", 2, ["B", 4, "A", 5, "B", 4, "A", 3]),
    (5, "Crossings", 2, ["B", 4, 3, 5, "A", 4, 3, 5]),
    (6, "String skipping", 2, ["B", 5, 3, 4, "A", 5, "B", 4, 3, 5, 4, 3]),
]


def pattern_for_level(level: int, rng):
    exact = [p for p in ARP_PATTERNS if p[0] == level]
    below = [p for p in ARP_PATTERNS if p[0] < level]
    if below and rng.random() < 0.25:
        return rng.choice(below)
    return rng.choice(exact or below)


def arpeggio_strings(chord: Chord, voices: list) -> list[int]:
    """Map the voices of a pattern to strings actually played in the chord's fingering."""
    played = [s for s in range(6) if chord.frets[s] >= 0]
    bass = chord.bass_string()
    if bass + 1 in played and bass + 1 <= 3:
        alt = bass + 1
    else:
        alt = bass - 1 if bass - 1 in played else bass
    out = []
    for v in voices:
        if v == "B":
            s = bass
        elif v == "A":
            s = alt
        elif v in played:
            s = v
        else:
            s = min((p for p in played if p > bass), key=lambda p: abs(p - v), default=bass)
        out.append(s)
    return out
