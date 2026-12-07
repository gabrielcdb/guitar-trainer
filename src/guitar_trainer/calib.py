"""Strum-direction calibration: alternating down / up eighth notes with the metronome, on two chords."""

from __future__ import annotations

import math
import time

import pygame

from .audio import SynthSource
from .music import TUNING, chord_label
from .render import DIM, GOLD, GREEN_OK, PHASE_COLORS, TEXT, W, draw_arrow, draw_chord_diagram
from .strum import FEATURE_NAMES, StrumModel

CALIB_CHORDS = ["Em", "C"]
STRUMS = 16
BPM = 70


class Calibration:
    def __init__(self, app, then_play=False):
        self.app = app
        self.then_play = then_play  # start the strumming session afterwards
        self.spb = 60.0 / BPM
        self.restart()

    def restart(self, now=None):
        self.step = 0
        self.samples = {"D": [], "U": []}
        self.model = None
        self.done = False
        self._start_step(now)

    def _start_step(self, now=None):
        now = time.perf_counter() if now is None else now
        self.t0 = now + 0.8 + 4 * self.spb  # one bar of count-in
        self.slots = [self.t0 + k * self.spb / 2 for k in range(STRUMS)]
        self.status = [None] * STRUMS  # None = upcoming, True = measured, False = not heard
        self.last_beat = None
        self.demo_sent = False

    @property
    def chord(self):
        return self.app.db[CALIB_CHORDS[self.step]]

    def notes(self):
        return [(s, TUNING[s] + f) for s, f in enumerate(self.chord.frets) if f >= 0]

    # ------------------------------------------------------------------ main loop
    def update(self, now):
        if self.done:
            return
        an = self.app.analyzer
        src = self.app.source
        if isinstance(src, SynthSource) and not self.demo_sent:  # demo: the virtual guitarist calibrates
            self.demo_sent = True
            for k, t in enumerate(self.slots):
                src.schedule(t, self.notes(), direction="D" if k % 2 == 0 else "U")
        b = math.floor((now - self.t0) / self.spb)
        if b != self.last_beat and -4 <= b < STRUMS // 2 and self.app.clicks:
            self.app.clicks[0 if b % 4 == 0 else 1].play()
            self.last_beat = b
        for k, t in enumerate(self.slots):
            if self.status[k] is not None or now < t + 0.12:
                continue
            cands = [o for o in an.onsets if abs(o.t - t) < 0.12 and not o.used]
            if cands and not all(o.ready for o in cands):
                continue
            o = min(cands, key=lambda o: abs(o.t - t)) if cands else None
            feat = an.strum_features(o, self.notes()) if o is not None else None
            if o is not None:
                o.used = True
            self.status[k] = feat is not None
            if feat is not None:
                self.samples["D" if k % 2 == 0 else "U"].append(feat)
        if all(s is not None for s in self.status):
            if self.step + 1 < len(CALIB_CHORDS):
                self.step += 1
                self._start_step(now + 0.6)
            else:
                self._finish()

    def _finish(self):
        self.done = True
        if len(self.samples["D"]) >= 4 and len(self.samples["U"]) >= 4:
            self.model = StrumModel.fit(self.samples["D"], self.samples["U"])

    def save(self):
        if self.model is not None:
            self.app.settings["strum_calib"] = self.model.to_dict()
            self.app.strum_model = self.model

    # ------------------------------------------------------------------ drawing
    def draw(self, surf, now):
        f = self.app.fonts
        surf.blit(self.app.bg, (0, 0))
        f.blit(surf, "STRUM DIRECTION CALIBRATION", 36, (W // 2, 20), GOLD, True, "midtop")
        if self.done:
            self._draw_result(surf)
            return
        f.blit(
            surf,
            f"Chord {self.step + 1}/{len(CALIB_CHORDS)}: play {chord_label(self.chord.name)} in eighth "
            f"notes, down – up – down – up... with the metronome ({BPM} BPM)",
            19,
            (W // 2, 74),
            TEXT,
            False,
            "midtop",
        )
        f.blit(
            surf,
            "Strum normally, as in a song: the calibration learns the sound of YOUR guitar.",
            15,
            (W // 2, 102),
            DIM,
            False,
            "midtop",
        )
        draw_chord_diagram(surf, f, (70, 170, 230, 290), self.chord, highlight=True, name_size=40)
        beat = (now - self.t0) / self.spb
        if beat < 0:
            n = math.ceil(-beat)
            f.blit(surf, str(n) if n <= 4 else "Ready?", 90, (W // 2 + 120, 300), TEXT, True, "center")
        # the 16 strums: yellow arrow = now
        x0, step = 380, 52
        for k, t in enumerate(self.slots):
            x = x0 + (k % 8) * step
            row = k // 8
            y_top = 230 + row * 150
            down = k % 2 == 0
            y_a, y_b = (y_top, y_top + 90) if down else (y_top + 90, y_top)
            st = self.status[k]
            cur = abs(now - t) < self.spb / 4
            if cur:
                col = PHASE_COLORS["yellow"]
            elif st is True:
                col = GREEN_OK
            elif st is False:
                col = (110, 70, 80)
            elif now < t:
                col = (190, 190, 215)
            else:
                col = (120, 120, 150)
            draw_arrow(surf, x + 10, y_a, y_b, 34, col)
            f.blit(surf, "D" if down else "U", 13, (x + 10, y_top + 98), DIM, True, "midtop")
        heard = sum(1 for s in self.status if s)
        f.blit(surf, f"{heard} of {STRUMS} strums measured", 18, (x0 + 4 * step, 545), TEXT, True, "midtop")
        f.blit(
            surf,
            "Esc: cancel" + ("   ·   S: skip (play without calibration)" if self.then_play else ""),
            14,
            (W // 2, 760),
            DIM,
            False,
            "midtop",
        )

    def _draw_result(self, surf):
        f = self.app.fonts
        nd, nu = len(self.samples["D"]), len(self.samples["U"])
        if self.model is None:
            f.blit(
                surf,
                f"Not enough strums heard ({nd} down, {nu} up).",
                24,
                (W // 2, 200),
                (240, 110, 110),
                True,
                "midtop",
            )
            f.blit(
                surf,
                "Move the guitar closer to the mic or raise the sensitivity, then retry.",
                18,
                (W // 2, 240),
                TEXT,
                False,
                "midtop",
            )
        else:
            acc = self.model.accuracy or 0
            col = GREEN_OK if acc >= 0.85 else ((250, 200, 60) if acc >= 0.7 else (240, 110, 110))
            f.blit(
                surf,
                f"Direction recognised on your calibration: {100 * acc:.0f}%",
                34,
                (W // 2, 150),
                col,
                True,
                "midtop",
            )
            f.blit(
                surf,
                f"({nd} downstrokes and {nu} upstrokes measured, leave-one-out validation)",
                15,
                (W // 2, 196),
                DIM,
                False,
                "midtop",
            )
            advice = (
                "Excellent: the direction will be tracked well."
                if acc >= 0.85
                else "Fair: doubtful strums will not be counted."
                if acc >= 0.7
                else "Weak: strum more firmly (upstrokes especially, on the high strings) and retry."
            )
            f.blit(surf, advice, 19, (W // 2, 230), TEXT, False, "midtop")
            # how well each feature separates down from up
            m = self.model
            for i, name in enumerate(FEATURE_NAMES):
                y = 300 + i * 56
                dprime = abs(m.mu_d[i] - m.mu_u[i]) / m.sd[i]
                f.blit(surf, name, 17, (W // 2 - 360, y), TEXT, False, "topleft")
                pygame.draw.rect(surf, (40, 40, 70), (W // 2 + 20, y + 4, 300, 16), border_radius=6)
                pygame.draw.rect(
                    surf,
                    GREEN_OK if dprime > 1.5 else (250, 200, 60) if dprime > 0.7 else (150, 150, 180),
                    (W // 2 + 20, y + 4, int(300 * min(1.0, dprime / 3)), 16),
                    border_radius=6,
                )
                f.blit(surf, f"{dprime:.1f}", 15, (W // 2 + 330, y + 2), DIM, False, "topleft")
            f.blit(
                surf,
                "down / up separating power of each feature",
                13,
                (W // 2 + 170, 528),
                DIM,
                False,
                "midtop",
            )
        if self.model:
            keys = "Enter: save" + (" and play" if self.then_play else "")
        else:
            keys = "Enter: back"
        f.blit(surf, f"{keys}   ·   R: retry   ·   Esc: cancel", 18, (W // 2, 700), TEXT, False, "midtop")
