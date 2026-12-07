"""Tuner: instruments and tunings, drawn headstock, automatic / manual / guided string selection."""

from __future__ import annotations

import collections
import itertools
import math
import random
import statistics

import pygame

from .audio import Analyzer, SynthSource, guide_sound
from .music import midi_name, note_label, pc_label
from .render import DIM, GOLD, STRING_COLORS, TEXT, H, W, darken, lighten

GUITAR = {
    "Standard": [40, 45, 50, 55, 59, 64],
    "Drop D": [38, 45, 50, 55, 59, 64],
    "Half step down": [39, 44, 49, 54, 58, 63],
    "Whole step down": [38, 43, 48, 53, 57, 62],
    "DADGAD": [38, 45, 50, 55, 57, 62],
    "Open G": [38, 43, 50, 55, 59, 62],
    "Open D": [38, 45, 50, 54, 57, 62],
    "Open E": [40, 47, 52, 56, 59, 64],
}
ELECTRIC = dict(GUITAR, **{"Drop C": [36, 43, 48, 53, 57, 62], "Drop B": [35, 42, 47, 52, 56, 61]})

# name -> (tuning-peg layout (left, right, on the neck), tunings (low -> high), string labels)
INSTRUMENTS = {
    "Classical guitar": ((3, 3, 0), GUITAR, None),
    "Acoustic guitar": ((3, 3, 0), GUITAR, None),
    "Electric guitar": ((6, 0, 0), ELECTRIC, None),
    "7-string guitar": (
        (7, 0, 0),
        {"Standard": [35, 40, 45, 50, 55, 59, 64], "Drop A": [33, 40, 45, 50, 55, 59, 64]},
        None,
    ),
    "12-string guitar": (
        (6, 6, 0),
        {"Standard": [40, 52, 45, 57, 50, 62, 55, 67, 59, 59, 64, 64]},
        ["6", "6'", "5", "5'", "4", "4'", "3", "3'", "2", "2'", "1", "1'"],
    ),
    "4-string bass": (
        (4, 0, 0),
        {"Standard": [28, 33, 38, 43], "Drop D": [26, 33, 38, 43], "Half step down": [27, 32, 37, 42]},
        None,
    ),
    "5-string bass": ((5, 0, 0), {"Standard": [23, 28, 33, 38, 43]}, None),
    "Ukulele": (
        (2, 2, 0),
        {
            "Standard (GCEA)": [67, 60, 64, 69],
            "Low G": [55, 60, 64, 69],
            "D tuning (ADF#B)": [69, 62, 66, 71],
            "Baritone (DGBE)": [50, 55, 59, 64],
        },
        None,
    ),
    "Violin": (
        (2, 2, 0),
        {
            "Standard (GDAE)": [55, 62, 69, 76],
            "Scordatura (AEAE)": [57, 64, 69, 76],
            "Cross G (GDGD)": [55, 62, 67, 74],
        },
        None,
    ),
    "Viola": ((2, 2, 0), {"Standard (CGDA)": [48, 55, 62, 69]}, None),
    "Cello": ((2, 2, 0), {"Standard (CGDA)": [36, 43, 50, 57]}, None),
    "Double bass": (
        (4, 0, 0),
        {"Orchestral (EADG)": [28, 33, 38, 43], "Solo (F#BEA)": [30, 35, 40, 45]},
        None,
    ),
    "Mandolin": ((2, 2, 0), {"Standard (GDAE)": [55, 62, 69, 76]}, None),
    "5-string banjo": (
        (2, 2, 1),
        {"Open G (gDGBD)": [67, 50, 55, 59, 62], "Double C (gCGCD)": [67, 48, 55, 60, 62]},
        ["5", "4", "3", "2", "1"],
    ),
}
DEFAULT_INSTRUMENT = "Electric guitar"
MODES = [
    ("auto", "Auto", "detects the string played"),
    ("manual", "Manual", "I choose the string"),
    ("guided", "Guided", "string by string, moves on by itself"),
]
IN_TUNE = 4.0  # cents
HOLD = 0.8  # seconds of stability to validate a string
GREEN, ORANGE, RED = (90, 230, 120), (250, 200, 60), (240, 90, 90)
WOOD, WOOD_DARK = (125, 82, 48), (70, 44, 25)


def cents_color(c):
    a = abs(c)
    return GREEN if a < IN_TUNE + 1 else (ORANGE if a < 20 else RED)


class Tuner:
    def __init__(self, app):
        self.app = app
        s = app.settings
        s.setdefault("tuner_instrument", DEFAULT_INSTRUMENT)
        s.setdefault("tuner_tunings", {})
        s.setdefault("tuner_a4", 440)
        s.setdefault("tuner_mode", "auto")
        if s["tuner_instrument"] not in INSTRUMENTS:
            s["tuner_instrument"] = DEFAULT_INSTRUMENT
        if s["tuner_mode"] not in [m for m, _, _ in MODES]:
            s["tuner_mode"] = "auto"
        if not isinstance(s["tuner_tunings"], dict):
            s["tuner_tunings"] = {}
        self.an = None
        self.an_key = None
        self.needle = 0.0
        self.has_pitch = False
        self.last_midi = None
        self.cents = 0.0
        self.string = 0
        self.history = collections.deque(maxlen=400)
        self.hit = []
        self.demo_next = 0.0
        self.reset()

    # ------------------------------------------------------------------ settings
    @property
    def instrument(self):
        return self.app.settings["tuner_instrument"]

    @property
    def tuning(self):
        tunings = INSTRUMENTS[self.instrument][1]
        name = self.app.settings["tuner_tunings"].get(self.instrument)
        return name if name in tunings else next(iter(tunings))

    @property
    def notes(self):
        return INSTRUMENTS[self.instrument][1][self.tuning]

    @property
    def n(self):
        return len(self.notes)

    @property
    def mode(self):
        return self.app.settings["tuner_mode"]

    @property
    def a4(self):
        return self.app.settings["tuner_a4"]

    def a4_offset(self):
        """Offset (in semitones) of the A reference relative to 440 Hz."""
        return 12 * math.log2(self.a4 / 440)

    def label(self, s):
        labels = INSTRUMENTS[self.instrument][2]
        return labels[s] if labels else str(self.n - s)

    def color(self, s):
        if self.instrument == "12-string guitar":
            return STRING_COLORS[s // 2]
        if self.n == 1:
            return STRING_COLORS[0]
        return STRING_COLORS[round(s * 5 / (self.n - 1))]

    def reset(self):
        self.tuned = [False] * self.n
        self.in_tune_since = None
        self.done_t = None
        self.target = 0
        self.demo_offsets = None
        if hasattr(self, "history"):
            self.history.clear()

    def change_instrument(self, d):
        names = list(INSTRUMENTS)
        s = self.app.settings
        s["tuner_instrument"] = names[(names.index(self.instrument) + d) % len(names)]
        self.reset()

    def change_tuning(self, d):
        names = list(INSTRUMENTS[self.instrument][1])
        self.app.settings["tuner_tunings"][self.instrument] = names[
            (names.index(self.tuning) + d) % len(names)
        ]
        self.reset()

    def change_a4(self, d):
        self.app.settings["tuner_a4"] = max(415, min(466, self.a4 + d))
        self.reset()

    def set_mode(self, mode):
        self.app.settings["tuner_mode"] = mode
        self.in_tune_since = None
        if mode == "guided":
            rest = [k for k in range(self.n) if not self.tuned[k]]
            self.target = rest[0] if rest else 0

    def select(self, s):
        if self.mode == "auto":
            self.app.settings["tuner_mode"] = "manual"
        self.target = s
        self.tuned[s] = False
        self.in_tune_since = None

    def play_reference(self, s=None):
        s = self.active_string() if s is None else s
        key = ("ref", self.notes[s], self.a4)
        snd = self.app.guide_cache.get(key)
        if snd is None:
            snd = self.app.guide_cache[key] = guide_sound(
                [self.notes[s]], detune_cents=100 * self.a4_offset(), dur=3.0
            )
        if snd is not None:
            snd.play()

    # ------------------------------------------------------------------ audio
    def feed(self, blocks):
        """Dedicated analyser: long window (accuracy in the bass), range adapted to the instrument."""
        src = self.app.source
        n_long = 16384 if min(self.notes) < 26 else 8192
        key = (id(src), n_long)
        if self.an is None or self.an_key != key:
            self.an = Analyzer(src.sr, self.app.settings["sensitivity"], n_long=n_long)
            self.an_key = key
        self.an.set_sensitivity(self.app.settings["sensitivity"])
        self.an.set_range(min(self.notes) - 4, max(self.notes) + 5)
        self.an.feed(blocks)

    def measure(self, now):
        """Median pitch over the last 0.3 s (stable, insensitive to isolated frames)."""
        an = self.an
        if an is None:
            return None
        vals = [
            f.pitch
            for f in an.frames
            if now - f.t < 0.3 and f.pitch is not None and f.conf > 0.35 and f.rms_db > an.gate_db
        ]
        if len(vals) < 3:
            return None
        return statistics.median(vals) - self.a4_offset()

    def active_string(self, midi=None):
        if self.mode != "auto":
            return self.target
        if midi is None:
            return self.string
        return min(range(self.n), key=lambda k: abs(self.notes[k] - midi))

    def update(self, now, dt):
        if len(self.tuned) != self.n:
            self.reset()
        self._demo(now)
        m = self.measure(now)
        self.has_pitch = m is not None
        if m is None:
            self.needle += (0 - self.needle) * min(1.0, dt * 3)
            self.in_tune_since = None
            return
        self.last_midi = m
        s = self.active_string(m)
        cents = (m - self.notes[s]) * 100
        self.cents, self.string = cents, s
        self.needle += (max(-55, min(55, cents)) - self.needle) * min(1.0, dt * 10)
        self.history.append((now, cents))
        if abs(cents) > IN_TUNE:
            self.in_tune_since = None
            return
        if self.in_tune_since is None:
            self.in_tune_since = now
        elif now - self.in_tune_since >= HOLD and not self.tuned[s]:
            for k in range(self.n):  # unison strings (12-string) are validated together
                if self.notes[k] == self.notes[s]:
                    self.tuned[k] = True
            if self.app.clicks:
                self.app.clicks[1].play()
            rest = [k for k in range(self.n) if not self.tuned[k]]
            if self.mode == "guided" and rest:
                self.target = min(rest, key=lambda k: (k - s) % self.n)
                self.in_tune_since = None
            if not rest:
                self.done_t = now

    def _demo(self, now):
        """Demo: a virtual guitarist tunes the strings, closer and closer to pitch."""
        src = self.app.source
        if not isinstance(src, SynthSource) or now < self.demo_next:
            return
        if self.demo_offsets is None:
            rnd = random.Random(7)
            self.demo_offsets = [rnd.choice([-1, 1]) * rnd.uniform(15, 45) for _ in range(self.n)]
            self.set_mode("guided")
        s = self.target
        off = self.demo_offsets[s]
        src.pluck_now(now + 0.05, s, self.notes[s], off + 100 * self.a4_offset())
        self.demo_offsets[s] = off * 0.35 if abs(off) > 2 else 0.5  # turning the peg...
        self.demo_next = now + 1.8

    # ------------------------------------------------------------------ input
    def handle_key(self, key):
        if key in (pygame.K_ESCAPE, pygame.K_RETURN):
            return "menu"
        digits = {pygame.K_1 + i: i + 1 for i in range(9)}
        digits.update({getattr(pygame, f"K_KP{i}"): i for i in range(1, 10)})
        if key in digits and digits[key] <= self.n:
            self.select(self.n - digits[key])  # key 1 = 1st string (the highest)
        elif key == pygame.K_a:
            self.set_mode(MODES[([m for m, _, _ in MODES].index(self.mode) + 1) % 3][0])
        elif key == pygame.K_i:
            self.change_instrument(1)
        elif key == pygame.K_LEFT:
            self.change_tuning(-1)
        elif key == pygame.K_RIGHT:
            self.change_tuning(1)
        elif key in (pygame.K_UP, pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS):
            self.change_a4(1)
        elif key in (pygame.K_DOWN, pygame.K_MINUS, pygame.K_KP_MINUS):
            self.change_a4(-1)
        elif key in (pygame.K_r, pygame.K_SPACE):
            self.play_reference()
        elif key == pygame.K_BACKSPACE:
            self.reset()
        return None

    def handle_click(self, pos):
        for kind, arg, rect in self.hit:
            if rect.collidepoint(pos):
                if kind == "string":
                    self.select(arg)
                    self.play_reference(arg)
                elif kind == "instrument":
                    self.change_instrument(arg)
                elif kind == "tuning":
                    self.change_tuning(arg)
                elif kind == "a4":
                    self.change_a4(arg)
                elif kind == "mode":
                    self.set_mode(arg)
                elif kind == "ref":
                    self.play_reference()
                elif kind == "reset":
                    self.reset()
                return None
        return None

    # ------------------------------------------------------------------ drawing
    def _button(self, surf, text, rect, kind, arg=None, active=False, size=18, sub=None):
        f = self.app.fonts
        pygame.draw.rect(surf, (55, 55, 100) if active else (35, 35, 65), rect, border_radius=10)
        pygame.draw.rect(surf, GOLD if active else (80, 80, 120), rect, 2, border_radius=10)
        if sub:
            f.blit(surf, text, size, (rect.centerx, rect.y + 6), TEXT, active, "midtop")
            f.blit(surf, sub, 12, (rect.centerx, rect.bottom - 6), DIM, False, "midbottom")
        else:
            f.blit(surf, text, size, rect.center, TEXT, active, "center")
        self.hit.append((kind, arg, rect))

    def _selector(self, surf, x, y, w, title, value, kind):
        f = self.app.fonts
        f.blit(surf, title, 12, (x + w // 2, y), DIM, True, "midtop")
        self._button(surf, "‹", pygame.Rect(x, y + 16, 36, 36), kind, -1, size=24)
        self._button(surf, "›", pygame.Rect(x + w - 36, y + 16, 36, 36), kind, 1, size=24)
        f.blit(surf, value, 19, (x + w // 2, y + 34), TEXT, True, "center")

    def draw(self, surf, now):
        f = self.app.fonts
        surf.blit(self.app.bg, (0, 0))
        self.hit = []
        f.blit(surf, "TUNER", 40, (W // 2, 8), GOLD, True, "midtop")
        f.blit(surf, f"Input: {self.app.source.name[:60]}", 13, (W // 2, 56), DIM, False, "midtop")
        notes_txt = " ".join(pc_label(m % 12) for m in self.notes)
        self._selector(surf, 40, 78, 520, "INSTRUMENT (I)", self.instrument, "instrument")
        self._selector(surf, 720, 78, 520, "TUNING (arrows)", f"{self.tuning}  ·  {notes_txt}", "tuning")
        self._draw_headstock(surf, pygame.Rect(30, 150, 300, 390), now)
        self._draw_dial(surf, now)
        self._draw_side(surf)
        self._draw_strings(surf)
        self._draw_history(surf, now, pygame.Rect(820, 632, 430, 140))
        if self.an is not None:
            s = self.active_string(self.last_midi if self.has_pitch else None)
            lo = min(min(self.notes) - 3, 38)
            self.app.renderer.draw_spectrum(
                surf,
                self.an,
                self.an.current(),
                pygame.Rect(30, 632, 775, 140),
                [self.notes[s] + self.a4_offset()],
                title="SPECTRUM (Fourier transform)",
                lo=lo,
                hi=min(110, max(self.notes) + 32),
            )
        f.blit(
            surf,
            "digits: string · A: auto/manual/guided · I: instrument · ←→: tuning · +/−: A4 · "
            "R: listen · Backspace: start over · Esc: menu",
            12,
            (W // 2, H - 6),
            DIM,
            False,
            "midbottom",
        )

    def _draw_side(self, surf):
        f = self.app.fonts
        x, w = 960, 290
        f.blit(surf, "STRING SELECTION (A)", 12, (x + w // 2, 152), DIM, True, "midtop")
        for i, (m, name, sub) in enumerate(MODES):
            self._button(
                surf,
                name,
                pygame.Rect(x, 168 + i * 54, w, 48),
                "mode",
                m,
                active=self.mode == m,
                size=18,
                sub=sub,
            )
        self._draw_level(surf, x, 334, w)
        f.blit(surf, "REFERENCE", 12, (x + w // 2, 360), DIM, True, "midtop")
        self._button(surf, "−", pygame.Rect(x, 376, 44, 38), "a4", -1, size=24)
        f.blit(surf, f"A4 = {self.a4} Hz", 19, (x + w // 2, 395), TEXT, True, "center")
        self._button(surf, "+", pygame.Rect(x + w - 44, 376, 44, 38), "a4", 1, size=24)
        s = self.active_string(self.last_midi if self.has_pitch else None)
        self._button(
            surf, f"Listen to string {self.label(s)} (R)", pygame.Rect(x, 424, w, 42), "ref", size=17
        )
        done = sum(self.tuned)
        f.blit(
            surf,
            f"{done}/{self.n} strings tuned",
            17,
            (x + w // 2, 476),
            GREEN if done == self.n else TEXT,
            True,
            "midtop",
        )
        self._button(surf, "Start over", pygame.Rect(x + 60, 504, w - 120, 32), "reset", size=15)

    def _draw_level(self, surf, x, y, w):
        """Microphone level: if the needle does not move, you immediately see whether sound arrives."""
        f = self.app.fonts
        an = self.an
        fr = an.current() if an is not None else None
        db = fr.rms_db if fr is not None else -99
        pygame.draw.rect(surf, (40, 40, 70), (x, y, w, 8), border_radius=4)
        k = max(0.0, min(1.0, (db + 70) / 60))
        ok = an is not None and db > an.gate_db
        pygame.draw.rect(surf, GREEN if ok else (110, 120, 200), (x, y, int(w * k), 8), border_radius=4)
        if an is not None:
            gx = x + int(w * max(0.0, min(1.0, (an.gate_db + 70) / 60)))
            pygame.draw.line(surf, GOLD, (gx, y - 3), (gx, y + 10), 2)
        f.blit(surf, f"mic level {db:.0f} dB", 11, (x, y + 11), DIM)
        self.signal_ok = ok

    def _draw_headstock(self, surf, rect, now):
        """Headstock seen from the front: pegs laid out per instrument, the peg to turn highlighted."""
        f = self.app.fonts
        left, right, neck = INSTRUMENTS[self.instrument][0]
        n = self.n
        active = self.active_string(self.last_midi if self.has_pitch else None)
        nut_y = rect.bottom - 70
        nut_w = min(150, 34 + 13 * n)
        cx = rect.centerx if right else rect.centerx + 30
        nut_x0, nut_x1 = cx - nut_w / 2, cx + nut_w / 2
        xs = [nut_x0 + 10 + (nut_w - 20) * (i / (n - 1) if n > 1 else 0.5) for i in range(n)]
        per_side = max(left, right)
        step = min(52, (nut_y - rect.y - 50) / per_side)
        top = nut_y - 30 - step * per_side
        # neck below the nut
        pygame.draw.rect(surf, (60, 40, 25), (nut_x0, nut_y, nut_w, rect.bottom - nut_y))
        for k in (1, 2):
            pygame.draw.line(surf, (190, 190, 200), (nut_x0, nut_y + 26 * k), (nut_x1, nut_y + 26 * k), 2)
        # headstock body
        if right:
            body = [
                (nut_x0, nut_y),
                (nut_x0 - 34, top + 10),
                (cx - 30, top - 14),
                (cx + 30, top - 14),
                (nut_x1 + 34, top + 10),
                (nut_x1, nut_y),
            ]
        else:
            body = [
                (nut_x0, nut_y),
                (nut_x0 - 70, top + 20),
                (nut_x0 - 40, top - 14),
                (nut_x1 + 6, top - 4),
                (nut_x1 + 6, top + 80),
                (nut_x1, nut_y),
            ]
        pygame.draw.polygon(surf, WOOD, body)
        pygame.draw.polygon(surf, WOOD_DARK, body, 3)
        pygame.draw.line(surf, (235, 230, 215), (nut_x0, nut_y), (nut_x1, nut_y), 6)
        # peg positions: (post, knob) per string
        pegs = {}
        order = list(range(neck, n))
        lefts, rights = order[:left], order[left:]
        for k, s in enumerate(lefts):  # lowest strings closest to the nut
            y = nut_y - 50 - k * step
            px = (nut_x0 - 18) if right else (nut_x0 - 32 + k * 4)
            pegs[s] = ((px, y), (px - 44, y))
        for k, s in enumerate(reversed(rights)):  # highest string closest to the nut
            y = nut_y - 50 - k * step
            pegs[s] = ((nut_x1 + 18, y), (nut_x1 + 62, y))
        for s in range(neck):  # banjo: 5th string, peg on the neck
            pegs[s] = ((nut_x0 - 4, rect.bottom - 14), (nut_x0 - 44, rect.bottom - 14))
        for s in range(n):
            post, knob = pegs[s]
            on = s == active
            col = self.color(s)
            start = (xs[s], rect.bottom if s >= neck else rect.bottom - 14)
            pygame.draw.line(
                surf, lighten(col, 0.2) if on else darken(col, 0.25), start, (xs[s], nut_y), 4 if on else 2
            )
            if s >= neck:
                pygame.draw.line(
                    surf, lighten(col, 0.2) if on else darken(col, 0.25), (xs[s], nut_y), post, 4 if on else 2
                )
            pygame.draw.line(surf, (170, 170, 180), post, knob, 5)
            kc = GOLD if on else ((70, 180, 100) if self.tuned[s] else (205, 205, 215))
            if on:
                pygame.draw.ellipse(surf, (*GOLD,), (knob[0] - 22, knob[1] - 16, 44, 32), 0)
            pygame.draw.ellipse(surf, kc, (knob[0] - 16, knob[1] - 11, 32, 22))
            pygame.draw.circle(surf, (225, 225, 230), post, 6)
            f.blit(surf, self.label(s), 13, knob, (20, 20, 30), True, "center")
            if on and self.has_pitch:
                if abs(self.cents) <= IN_TUNE:
                    hint, hc = "OK", GREEN
                elif self.cents < 0:
                    hint, hc = "tighten", ORANGE
                else:
                    hint, hc = "loosen", ORANGE
                f.blit(surf, hint, 13, (knob[0], knob[1] + 13), hc, True, "midtop")

    def _draw_dial(self, surf, now):
        f = self.app.fonts
        cx, cy, R = W // 2, 452, 225
        rect = pygame.Rect(cx - R, cy - R, 2 * R, 2 * R)

        def ang(c):  # -50 c -> 160°, +50 c -> 20°
            return math.radians(90 - c * 1.4)

        pygame.draw.arc(surf, (45, 45, 80), rect, ang(55), ang(-55), 14)
        pygame.draw.arc(surf, (40, 120, 70), rect, ang(IN_TUNE + 1), ang(-IN_TUNE - 1), 14)
        for c in range(-50, 51, 5):
            a = ang(c)
            r1 = R - (26 if c % 25 == 0 else (18 if c % 10 == 0 else 10))
            pygame.draw.line(
                surf,
                TEXT if c % 25 == 0 else DIM,
                (cx + (R - 8) * math.cos(a), cy - (R - 8) * math.sin(a)),
                (cx + r1 * math.cos(a), cy - r1 * math.sin(a)),
                2 if c % 25 == 0 else 1,
            )
            if c % 25 == 0:
                f.blit(
                    surf,
                    f"{c:+d}" if c else "0",
                    13,
                    (cx + (R - 42) * math.cos(a), cy - (R - 42) * math.sin(a)),
                    DIM,
                    False,
                    "center",
                )
        f.blit(surf, "too low", 14, (cx - R + 6, cy + 10), DIM, False, "topleft")
        f.blit(surf, "too high", 14, (cx + R - 6, cy + 10), DIM, False, "topright")
        if self.has_pitch:
            cents, s = self.cents, self.string
            col = cents_color(cents)
            a = ang(self.needle)
            pygame.draw.line(
                surf, col, (cx, cy), (cx + (R - 14) * math.cos(a), cy - (R - 14) * math.sin(a)), 5
            )
            pygame.draw.circle(surf, col, (cx, cy), 12)
            played = round(self.last_midi)
            f.blit(surf, note_label(played), 84, (cx, cy - 172), col, True, "midtop")
            hz = 440 * 2 ** ((self.last_midi + self.a4_offset() - 69) / 12)
            f.blit(
                surf,
                f"{hz:.2f} Hz   ·   {midi_name(played, fr=not self.app.settings['french'])}",
                16,
                (cx, cy - 76),
                DIM,
                False,
                "midtop",
            )
            if abs(cents) > 60:
                f.blit(surf, f"{cents / 100:+.1f} semitones", 24, (cx, cy - 50), RED, True, "midtop")
            else:
                f.blit(surf, f"{cents:+.1f} cents", 24, (cx, cy - 50), col, True, "midtop")
            if abs(cents) <= IN_TUNE:
                hold = 0 if self.in_tune_since is None else min(1.0, (now - self.in_tune_since) / HOLD)
                msg, mcol = ("In tune!" if hold >= 1 or self.tuned[s] else "Hold it..."), GREEN
                if hold < 1 and not self.tuned[s]:
                    pygame.draw.arc(
                        surf,
                        GREEN,
                        pygame.Rect(cx - 22, cy - 22, 44, 44),
                        math.pi / 2,
                        math.pi / 2 + 2 * math.pi * hold,
                        4,
                    )
            elif cents < 0:
                msg, mcol = "Too low: tighten the string", ORANGE if cents > -20 else RED
            else:
                msg, mcol = "Too high: loosen the string", ORANGE if cents < 20 else RED
            f.blit(surf, msg, 22, (cx, cy + 26), mcol, True, "midtop")
            f.blit(
                surf,
                f"target: string {self.label(s)} = {note_label(self.notes[s])}",
                15,
                (cx, cy + 56),
                DIM,
                False,
                "midtop",
            )
        else:
            a = ang(self.needle)
            pygame.draw.line(
                surf, (90, 90, 120), (cx, cy), (cx + (R - 14) * math.cos(a), cy - (R - 14) * math.sin(a)), 4
            )
            pygame.draw.circle(surf, (90, 90, 120), (cx, cy), 12)
            if self.mode == "auto":
                txt = "Play a string..."
            else:
                txt = f"Play string {self.label(self.target)} ({note_label(self.notes[self.target])})"
            f.blit(surf, txt, 34, (cx, cy - 140), DIM, True, "midtop")
            fr = self.an.current() if self.an is not None else None
            if fr is not None and fr.rms_db <= self.an.gate_db:
                f.blit(
                    surf,
                    "No sound loud enough: move the instrument closer to the mic, check the audio input",
                    15,
                    (cx, cy + 26),
                    ORANGE,
                    False,
                    "midtop",
                )
                f.blit(
                    surf,
                    'in the menu or raise "Mic sensitivity".',
                    15,
                    (cx, cy + 46),
                    ORANGE,
                    False,
                    "midtop",
                )
            elif fr is not None:
                f.blit(
                    surf,
                    "Sound heard, but no clear note: play a single string and let it ring.",
                    15,
                    (cx, cy + 26),
                    ORANGE,
                    False,
                    "midtop",
                )
        if self.done_t is not None:
            f.blit(surf, "Instrument in tune!", 26, (cx, cy + 80), GREEN, True, "midtop")

    def _draw_strings(self, surf):
        f = self.app.fonts
        n = self.n
        gap = 10
        bw = min(150, (W - 80 - gap * (n - 1)) // n)
        x0 = W // 2 - (n * bw + (n - 1) * gap) // 2
        y = 560
        active = self.active_string(self.last_midi if self.has_pitch else None)
        for s in range(n):
            r = pygame.Rect(x0 + s * (bw + gap), y, bw, 46)
            on = s == active
            pygame.draw.rect(surf, (50, 50, 90) if on else (30, 30, 58), r, border_radius=12)
            pygame.draw.rect(
                surf,
                GOLD if on else ((70, 180, 100) if self.tuned[s] else (70, 70, 110)),
                r,
                3 if on else 2,
                border_radius=12,
            )
            pygame.draw.circle(surf, self.color(s), (r.x + 20, r.centery), 12)
            f.blit(surf, self.label(s), 13, (r.x + 20, r.centery), (15, 15, 25), True, "center")
            f.blit(
                surf,
                note_label(self.notes[s]),
                18 if bw > 100 else 15,
                (r.x + 38, r.centery),
                TEXT,
                on,
                "midleft",
            )
            if self.tuned[s]:
                pygame.draw.lines(
                    surf,
                    GREEN,
                    False,
                    [(r.right - 26, r.centery), (r.right - 19, r.centery + 7), (r.right - 8, r.centery - 8)],
                    4,
                )
            self.hit.append(("string", s, r))
        f.blit(surf, "click a string to hear it and select it", 12, (W // 2, y + 50), DIM, False, "midtop")

    def _draw_history(self, surf, now, rect):
        f = self.app.fonts
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        panel.fill((12, 12, 30, 170))
        surf.blit(panel, rect.topleft)
        pygame.draw.rect(surf, (60, 60, 100), rect, 1, border_radius=6)
        f.blit(surf, "STABILITY (last 4 seconds)", 12, (rect.x + 10, rect.y + 6), DIM, True)
        x0, x1 = rect.x + 34, rect.right - 10
        y0, y1 = rect.y + 26, rect.bottom - 10
        ymid = (y0 + y1) / 2

        def ypos(c):
            return ymid - max(-50, min(50, c)) / 50 * (y1 - y0) / 2

        pygame.draw.rect(surf, (35, 80, 55), (x0, ypos(IN_TUNE), x1 - x0, ypos(-IN_TUNE) - ypos(IN_TUNE)))
        for c in (-50, -25, 0, 25, 50):
            pygame.draw.line(surf, (50, 50, 85), (x0, ypos(c)), (x1, ypos(c)), 1)
            f.blit(surf, f"{c:+d}" if c else "0", 10, (x0 - 4, ypos(c)), DIM, False, "midright")
        pts = [(x1 - (now - t) / 4 * (x1 - x0), ypos(c), c) for t, c in self.history if now - t < 4]
        for (xa, ya, _), (xb, yb, cb) in itertools.pairwise(pts):
            if xb - xa < 30:  # no line between two notes separated by silence
                pygame.draw.line(surf, cents_color(cb), (xa, ya), (xb, yb), 2)
