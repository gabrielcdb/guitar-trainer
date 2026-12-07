"""Game session: events generated at tempo, judgement (timing + pitch), score and combos."""

from __future__ import annotations

import random

import numpy as np

from .audio import Analyzer, harmonic_template
from .exercise import LEVELS, MAX_LEVEL, ChordDB, ProgressionGenerator, arpeggio_strings, pattern_for_level
from .music import TUNING, note_label
from .strum import CHORD_LEVEL, RHYTHM_LEVEL_NAMES, StrumModel, slot_direction
from .strum import pattern_for_level as rhythm_pattern_for_level

# Game modes (internal ids) and their displayed names
MODES = {"chords": "Chords", "arpeggios": "Arpeggios", "rhythm": "Strumming"}

# (name, threshold, colour), Just Dance style
GRADES = [
    ("PERFECT", 0.88, (255, 205, 40)),
    ("GREAT", 0.72, (80, 230, 120)),
    ("GOOD", 0.52, (70, 190, 255)),
    ("OK", 0.32, (190, 120, 255)),
    ("MISS", -1, (240, 70, 80)),
]
GRADE_COLOR = {g: c for g, _, c in GRADES}
COMBO_GRADES = ("PERFECT", "GREAT", "GOOD")
COUNT_IN_BEATS = 4
# small handicap of coloured chords in the "chord heard" display (simple chords win ties)
DISPLAY_PENALTY = {
    "": 0.0, "m": 0.0, "7": 0.03, "m7": 0.03, "5": 0.04, "sus2": 0.04, "sus4": 0.04,
    "Maj7": 0.04, "add9": 0.05,
}  # fmt: skip


def grade_of(total: float) -> str:
    for name, thr, _ in GRADES:
        if total >= thr:
            return name
    return "MISS"


def stars_of(accuracy: float) -> int:
    """Average accuracy (0..1) -> number of stars (0..5), 6 = MEGASTAR."""
    n = sum(accuracy >= t for t in (0.25, 0.4, 0.55, 0.68, 0.8))
    return 6 if accuracy >= 0.9 else n


class Event:
    """Something to play at time t: a chord, a single note (arpeggio) or a strum."""

    __slots__ = (
        "beat", "beats", "chord", "demo_sent", "direction", "fret", "group_start", "guide_done",
        "judge_w", "kind", "midi", "phrase", "result", "string", "t", "template", "template_up",
    )  # fmt: skip

    def __init__(self, t, beat, beats, kind, chord, string=None, group_start=True):
        self.t, self.beat, self.beats, self.kind, self.chord = t, beat, beats, kind, chord
        self.string = string
        self.fret = chord.frets[string] if string is not None else None
        self.midi = TUNING[string] + self.fret if string is not None else None
        self.group_start = group_start
        self.result: Judgment | None = None
        self.template = harmonic_template(chord.midis) if kind in ("chord", "strum") else None
        # upstroke: often only the 4 high strings
        self.template_up = harmonic_template(chord.midis[-4:]) if kind == "strum" else None
        self.direction: str | None = None
        self.demo_sent = False
        self.guide_done = False
        self.judge_w = 0.15
        self.phrase = ""

    def label(self) -> str:
        return self.chord.name if self.kind in ("chord", "strum") else note_label(self.midi)

    def notes(self) -> list[tuple[int, int]]:
        return [(s, TUNING[s] + f) for s, f in enumerate(self.chord.frets) if f >= 0]


class Judgment:
    def __init__(self, grade, total, pitch, timing, dt, expected, detected, cents=None, sim=None):
        self.grade, self.total, self.pitch, self.timing, self.dt = grade, total, pitch, timing, dt
        self.expected, self.detected, self.cents, self.sim = expected, detected, cents, sim
        self.detected_midi: float | None = None
        self.dir_expected = self.dir_detected = self.dir_state = None
        self.dir_conf = 0.0


class Session:
    def __init__(
        self,
        db: ChordDB,
        analyzer: Analyzer,
        settings: dict,
        now: float,
        demo_source=None,
        strum_model: StrumModel | None = None,
        seed=None,
    ):
        self.db = db
        self.an = analyzer
        self.mode = settings["mode"]  # "chords" / "arpeggios" / "rhythm"
        if self.mode not in MODES:
            raise ValueError(f"unknown mode {self.mode!r}")
        self.strum_model = strum_model or StrumModel()
        self.air: list[tuple[float, str, object]] = []  # air strums (display only): (t, dir, chord)
        self.dir_stats = {"ok": 0, "wrong": 0, "?": 0}
        analyzer.flux_scale = 0.75 if self.mode == "rhythm" else 1.0  # upstrokes are softer
        self.bpm = settings["bpm"]
        self.spb = 60.0 / self.bpm
        self.level = settings["level"]
        self.auto_level = settings["auto_level"]
        self.beats_per_chord = settings["beats_per_chord"] if self.mode == "chords" else None
        self.duration = settings["duration"] * 60 if settings["duration"] else None
        self.demo = demo_source
        self.rng = random.Random(seed)
        self.gen = ProgressionGenerator(db, self.level, seed=self.rng.random())
        self.t_start = now + 0.6 + COUNT_IN_BEATS * self.spb
        self.events: list[Event] = []
        self.next_beat = 0.0
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.counts = {g: 0 for g, _, _ in GRADES}
        self.totals: list[float] = []
        self.recent: list[float] = []  # accuracy of the last events (level-up)
        self.since_level = 0
        self.level_time = now
        self.messages: list[tuple[str, tuple, float]] = []  # announcements (level, combo...)
        self.feedback: list[tuple[Event, Judgment, float]] = []  # recent judgements for the display
        self.last_judgment: tuple[Event, Judgment, float] | None = None
        self.pattern = None
        self.phrase_name = ""
        self.finished = False
        self.paused_at: float | None = None
        self.ensure_events(now)
        # chords recognised for the "chord heard" display (simple chords + common colours)
        self.display_pool = [n for n, c in db.chords.items() if c.suffix in DISPLAY_PENALTY]
        self.display_templates = np.array([harmonic_template(db[n].midis) for n in self.display_pool])
        self.display_penalty = np.array([DISPLAY_PENALTY[db[n].suffix] for n in self.display_pool])

    def recognize(self, chroma: np.ndarray, expected: str | None = None) -> tuple[str, float]:
        """Most similar chord (simple chords are preferred when similarity is nearly equal)."""
        sims = self.display_templates @ chroma
        k = int(np.argmax(sims - self.display_penalty))
        name, sim = self.display_pool[k], float(sims[k])
        if expected is not None and expected in self.db:
            s_exp = float(harmonic_template(self.db[expected].midis) @ chroma)
            if s_exp >= sim - 0.05:
                return expected, s_exp
        return name, sim

    # ------------------------------------------------------------------ time
    def beat_time(self, b: float) -> float:
        return self.t_start + b * self.spb

    def end_time(self) -> float | None:
        return self.t_start + self.duration if self.duration else None

    def multiplier(self) -> int:
        return min(4, 1 + self.combo // 10)

    def pause(self, now: float) -> None:
        self.paused_at = now

    def resume(self, now: float) -> None:
        """Shift the whole schedule by the pause duration (+ 2 beats to get back in)."""
        if self.paused_at is None:
            return
        shift = now - self.paused_at + 2 * self.spb
        self.t_start += shift
        for e in self.events:
            e.t += shift
        self.air = [(t + shift, d, c) for t, d, c in self.air]
        for o in self.an.onsets:
            o.used = True
        self.paused_at = None

    # ------------------------------------------------------------------ generation
    def ensure_events(self, now: float) -> None:
        horizon = now + 9 * self.spb
        end = self.end_time()
        while (not self.events or self.events[-1].t < horizon) and not (
            end and self.beat_time(self.next_beat) >= end
        ):
            self._append_phrase()

    def _append_phrase(self) -> None:
        self.gen.level = self.level
        if self.mode == "rhythm":
            self._append_rhythm()
        elif self.mode == "chords":
            phrase = self.gen.next_phrase(min_len=8 if self.beats_per_chord == 1 else 4)
            for ch in phrase:
                b = self.next_beat
                ev = Event(self.beat_time(b), b, self.beats_per_chord, "chord", ch)
                self._set_window(ev, self.beats_per_chord * self.spb)
                self.events.append(ev)
                self.next_beat += self.beats_per_chord
        else:
            if self.pattern is None or self.pattern[0] != self.level or self.rng.random() < 0.3:
                self.pattern = pattern_for_level(self.level, self.rng)
            _, _, per_beat, voices = self.pattern
            phrase = self.gen.next_phrase(min_len=4)
            for ch in phrase:
                strings = arpeggio_strings(ch, voices)
                for k, s in enumerate(strings):
                    b = self.next_beat + k / per_beat
                    ev = Event(self.beat_time(b), b, 1 / per_beat, "note", ch, string=s, group_start=(k == 0))
                    self._set_window(ev, self.spb / per_beat)
                    self.events.append(ev)
                self.next_beat += len(strings) / per_beat
        self.phrase_name = self.gen.current_name
        end = self.end_time()
        if end:  # a phrase may run past the end of the session: cut it at the end
            self.events = [e for e in self.events if e.t < end]
            self.air = [a for a in self.air if a[0] < end]

    def _append_rhythm(self) -> None:
        """One bar (4 beats) per chord, split by the pattern: D = down, U = up, - = air strum."""
        self.gen.level = CHORD_LEVEL[self.level]
        if self.pattern is None or self.pattern[0] != self.level or self.rng.random() < 0.35:
            self.pattern = rhythm_pattern_for_level(self.level, self.rng)
        pat = self.pattern[2]
        per_beat = len(pat) / 4
        phrase = self.gen.next_phrase(min_len=4)
        for ch in phrase:
            first = True
            for k, c in enumerate(pat):
                b = self.next_beat + k / per_beat
                if c == "-":
                    self.air.append((self.beat_time(b), slot_direction(pat, k), ch))
                    continue
                ev = Event(self.beat_time(b), b, 1 / per_beat, "strum", ch, group_start=first)
                ev.direction = c
                first = False
                self._set_window(ev, self.spb / per_beat)
                self.events.append(ev)
            self.next_beat += 4

    def _set_window(self, ev: Event, gap: float) -> None:
        ev.judge_w = min(0.2, 0.45 * gap)
        ev.phrase = self.gen.current_name

    def phrase_at(self, now: float) -> str:
        e = self.expected_now(now)
        return e.phrase if e is not None else self.phrase_name

    # ------------------------------------------------------------------ main loop
    def update(self, now: float) -> None:
        if self.paused_at is not None:
            return
        self.ensure_events(now)
        if self.demo is not None:
            for e in self.events:
                if not e.demo_sent and e.t < now + 0.5:
                    e.demo_sent = True
                    if e.kind == "chord":
                        self.demo.schedule(e.t, e.notes(), strum=0.012)
                    elif e.kind == "strum":
                        self.demo.schedule(e.t, e.notes(), direction=e.direction)
                    else:
                        self.demo.schedule(e.t, [(e.string, e.midi)])
        for e in self.events:
            if e.result is None and now > e.t - e.judge_w and not self._try_judge(e, now):
                break
        # drop old events (keep a bit of history for the display)
        while self.events and self.events[0].result is not None and self.events[0].t < now - 6:
            self.events.pop(0)
        self.air = [a for a in self.air if a[0] > now - 6]
        end = self.end_time()
        if end and now > end + 1.0 and all(e.result is not None for e in self.events):
            self.finished = True

    def _try_judge(self, e: Event, now: float) -> bool:
        """Return False if we must wait (the analysis of the onset is not finished yet)."""
        w = e.judge_w
        cands = [o for o in self.an.onsets if not o.used and abs(o.t - e.t) <= w]
        if cands:
            o = min(cands, key=lambda o: abs(o.t - e.t))
            if not o.ready:
                return False
            for other in cands:  # the other onsets of the same strum
                other.used = True
            self._judge(e, o, now)
            return True
        if now > e.t + w + 0.03:
            self._apply(e, Judgment("MISS", 0.0, 0.0, 0.0, None, e.label(), "nothing heard"), now)
            return True
        return False

    def _judge(self, e: Event, o, now: float) -> None:
        dt = o.t - e.t
        adt = abs(dt)
        timing = 1.0 if adt <= 0.04 else max(0.25, 1.0 - 0.75 * (adt - 0.04) / max(0.01, e.judge_w - 0.04))
        if e.kind == "chord":
            sim = float(o.chroma @ e.template)
            pitch = float(np.clip((sim - 0.62) / (0.9 - 0.62), 0, 1))
            detected = self.recognize(o.chroma, e.chord.name)[0] if np.linalg.norm(o.chroma) > 0 else "?"
            j = Judgment(None, 0, pitch, timing, dt, e.chord.name, detected, sim=sim)
        elif e.kind == "strum":
            sim = max(float(o.chroma @ e.template), float(o.chroma @ e.template_up))
            pitch = float(np.clip((sim - 0.6) / (0.88 - 0.6), 0, 1))
            detected = self.recognize(o.chroma, e.chord.name)[0] if np.linalg.norm(o.chroma) > 0 else "?"
            j = Judgment(None, 0, pitch, timing, dt, e.chord.name, detected, sim=sim)
            p = self.strum_model.p_down(self.an.strum_features(o, e.notes()))
            j.dir_expected = e.direction
            if p is not None:
                j.dir_detected = "D" if p >= 0.5 else "U"
                j.dir_conf = max(p, 1 - p)
                p_ok = p if e.direction == "D" else 1 - p
                # rewarded from 65 % confidence, penalised only above 80 % (no unfair penalty)
                j.dir_state = "ok" if p_ok >= 0.65 else ("wrong" if p_ok <= 0.2 else "?")
            else:
                j.dir_detected, j.dir_state = "?", "?"
        else:
            cents, detected, pitch, det_midi = None, "?", 0.0, o.pitch
            if o.pitch is not None:
                detected = note_label(o.pitch)
                diff = o.pitch - e.midi
                octave = round(diff / 12)
                if round(diff) % 12 == 0:
                    cents = (diff - 12 * octave) * 100
                    pitch = (1.0 - 0.5 * min(1.0, abs(cents) / 50)) * (1.0 if octave == 0 else 0.85)
            # detection landed exactly on a harmonic of the expected note (3rd, 5th, 6th): it is that note
            harmonic = o.pitch is not None and any(
                abs(o.pitch - e.midi - h) < 0.35 for h in (19.02, 27.86, 31.02)
            )
            if pitch == 0.0 and (harmonic or self.an.salience(o.N, e.midi) >= 0.8):
                m = self.an.measure_at(o.L_after, e.midi)
                cents = (m - e.midi) * 100
                pitch = 0.9 * (1.0 - 0.5 * min(1.0, abs(cents) / 50))
                detected, det_midi = note_label(e.midi), m
            j = Judgment(None, 0, pitch, timing, dt, note_label(e.midi), detected, cents=cents)
            j.detected_midi = det_midi
        j.total = j.pitch * (0.6 + 0.4 * timing) if j.pitch > 0 else 0.0
        if j.dir_state is not None:
            self.dir_stats[j.dir_state] += 1
            if j.dir_state == "?":
                j.total *= 0.92  # uncertain direction: almost no penalty
            elif j.dir_state == "wrong":
                j.total = min(j.total * 0.5, 0.5)  # confidently wrong direction: OK at best
        j.grade = grade_of(j.total)
        self._apply(e, j, now)

    def _apply(self, e: Event, j: Judgment, now: float) -> None:
        e.result = j
        self.last_judgment = (e, j, now)
        self.counts[j.grade] += 1
        self.totals.append(j.total)
        if j.grade in COMBO_GRADES:
            self.combo += 1
            self.max_combo = max(self.max_combo, self.combo)
            if self.combo in (10, 20, 30) or (self.combo > 30 and self.combo % 25 == 0):
                self.messages.append((f"COMBO x{self.combo}!", (255, 205, 40), now))
        else:
            if self.combo >= 10:
                self.messages.append(("Combo lost...", (240, 70, 80), now))
            self.combo = 0
        self.score += int(round(100 * j.total * self.multiplier()))
        self.feedback.append((e, j, now))
        self.feedback = [f for f in self.feedback if now - f[2] < 1.5]
        self._maybe_level_up(j, now)

    def _maybe_level_up(self, j: Judgment, now: float) -> None:
        self.recent.append(j.total)
        self.recent = self.recent[-16:]
        self.since_level += 1
        if (
            self.auto_level
            and self.level < MAX_LEVEL
            and self.since_level >= 24
            and now - self.level_time >= 32 * self.spb
            and len(self.recent) >= 16
            and sum(self.recent) / len(self.recent) >= 0.68
        ):
            self.level += 1
            self.since_level = 0
            self.level_time = now
            self.recent = []
            self.messages.append((f"LEVEL {self.level}: {self.level_name()}", (120, 220, 255), now))

    def level_name(self, level: int | None = None) -> str:
        level = self.level if level is None else level
        return RHYTHM_LEVEL_NAMES[level] if self.mode == "rhythm" else LEVELS[level][0]

    # ------------------------------------------------------------------ summary
    def accuracy(self) -> float:
        return sum(self.totals) / len(self.totals) if self.totals else 0.0

    def star_progress(self, now: float) -> float:
        """Stars are earned during the session (accuracy x progress), like in Just Dance."""
        if not self.duration:
            return self.accuracy()
        progress = min(1.0, max(0.0, (now - self.t_start) / self.duration))
        return self.accuracy() * progress

    def current_chord_event(self, now: float) -> tuple[Event | None, list[Event]]:
        """Last chord start already reached (for the big diagram) and the following ones."""
        cur, upcoming = None, []
        for e in self.events:
            if not e.group_start:
                continue
            if e.t <= now + 0.08:
                cur = e
            else:
                upcoming.append(e)
        return cur, upcoming

    def expected_now(self, now: float) -> Event | None:
        """Current event: the first one whose half interval has not elapsed yet."""
        for e in self.events:
            if e.t + 0.5 * e.beats * self.spb > now:
                return e
        return None
