"""pygame drawing: 6-string karaoke highway, chord diagrams, analysis panel, HUD."""

from __future__ import annotations

import math
import random

import numpy as np
import pygame

from .audio import GRID_LO, GRID_RES
from .game import COUNT_IN_BEATS, GRADE_COLOR, GRADES, MODES, stars_of
from .music import chord_label, note_label, pc_label, string_label

W, H = 1280, 800
HIT_X = 250
STR_Y0, STR_GAP = 150, 46
PX_PER_BEAT = 190
STRIP_Y = 418
PANEL_Y = 592

BG_TOP, BG_BOT = (14, 16, 34), (34, 18, 52)
TEXT = (235, 236, 245)
DIM = (130, 135, 165)
GOLD = (255, 205, 40)
GREEN_OK = (90, 230, 120)
# string colours, from the 6th (low E) to the 1st (high e)
# (no yellow / orange / green: those colours are reserved for the note to play right now)
STRING_COLORS = [
    (230, 60, 75),
    (225, 85, 200),
    (70, 120, 245),
    (40, 195, 225),
    (150, 105, 250),
    (185, 190, 215),
]
PHASE_COLORS = {"yellow": (255, 225, 40), "orange": (255, 140, 20), "green": (60, 230, 90)}


def string_y(s):
    return STR_Y0 + (5 - s) * STR_GAP


def lighten(c, k=0.4):
    return tuple(int(v + (255 - v) * k) for v in c)


def darken(c, k=0.5):
    return tuple(int(v * (1 - k)) for v in c)


class Fonts:
    def __init__(self):
        self.cache = {}
        self.text_cache = {}
        names = pygame.font.get_fonts()
        self.face = next(
            (f for f in ("segoeui", "segoeuisemibold", "arial", "dejavusans") if f in names), None
        )

    def get(self, size, bold=False):
        key = (size, bold)
        if key not in self.cache:
            self.cache[key] = pygame.font.SysFont(self.face, size, bold=bold)
        return self.cache[key]

    def render(self, text, size, color=TEXT, bold=False):
        key = (text, size, color, bold)
        surf = self.text_cache.get(key)
        if surf is None:
            if len(self.text_cache) > 600:
                self.text_cache.clear()
            surf = self.get(size, bold).render(text, True, color)
            self.text_cache[key] = surf
        return surf

    def blit(self, dest, text, size, pos, color=TEXT, bold=False, anchor="topleft", alpha=None):
        surf = self.render(text, size, color, bold)
        if alpha is not None and alpha < 255:
            surf = surf.copy()
            surf.set_alpha(int(alpha))
        rect = surf.get_rect(**{anchor: pos})
        dest.blit(surf, rect)
        return rect


def make_background():
    bg = pygame.Surface((W, H))
    for y in range(H):
        k = y / H
        pygame.draw.line(bg, tuple(int(a + (b - a) * k) for a, b in zip(BG_TOP, BG_BOT)), (0, y), (W, y))
    return bg


def star_points(cx, cy, r_out, r_in, n=5, rot=-math.pi / 2):
    pts = []
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = rot + i * math.pi / n
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def draw_arrow(surf, cx, y_from, y_to, w, color, outline=0):
    """Vertical arrow from y_from to y_to (tip at y_to)."""
    down = y_to > y_from
    h = abs(y_to - y_from)
    head = min(h * 0.45, w * 1.1)
    yb = y_to - head if down else y_to + head
    sw = w * 0.36
    pts = [
        (cx - sw / 2, y_from),
        (cx + sw / 2, y_from),
        (cx + sw / 2, yb),
        (cx + w / 2, yb),
        (cx, y_to),
        (cx - w / 2, yb),
        (cx - sw / 2, yb),
    ]
    pygame.draw.polygon(surf, color, pts, outline)


def draw_star(surf, cx, cy, r, fill):
    pts = star_points(cx, cy, r, r * 0.45)
    pygame.draw.polygon(surf, GOLD if fill >= 1 else (70, 70, 95), pts)
    if 0 < fill < 1:
        clip = surf.get_clip()
        surf.set_clip(pygame.Rect(cx - r, cy - r, int(2 * r * fill), 2 * r))
        pygame.draw.polygon(surf, GOLD, pts)
        surf.set_clip(clip)
    pygame.draw.polygon(surf, (255, 240, 180) if fill >= 1 else (110, 110, 140), pts, 2)


# --------------------------------------------------------------------------- chord diagram


def draw_chord_diagram(
    surf, fonts, rect, chord, alpha=255, highlight=False, active_string=None, pulse=0.0, name_size=None
):
    """Draw a chord diagram (chord-chart style) in rect."""
    x, y, w, h = rect
    layer = pygame.Surface((w, h), pygame.SRCALPHA)
    bgc = (40, 44, 78, 235) if highlight else (28, 30, 55, 215)
    pygame.draw.rect(layer, bgc, (0, 0, w, h), border_radius=12)
    if highlight:
        pygame.draw.rect(layer, (*GOLD, 255), (0, 0, w, h), 3, border_radius=12)
    name_size = name_size or max(16, int(h * 0.15))
    nm = fonts.render(chord_label(chord.name), name_size, GOLD if highlight else TEXT, True)
    layer.blit(nm, nm.get_rect(midtop=(w // 2, 4)))
    pressed = [f for f in chord.frets if f > 0]
    top = max(pressed) if pressed else 0
    start = 1 if top <= 5 else min(pressed)
    rows = 5 if start == 1 else max(4, top - start + 1)
    gx0, gx1 = int(w * 0.2), int(w * 0.84)
    gy0, gy1 = int(h * 0.36), int(h * 0.95)
    sx = [gx0 + (gx1 - gx0) * i / 5 for i in range(6)]
    fy = [gy0 + (gy1 - gy0) * i / rows for i in range(rows + 1)]
    grid = (170, 175, 205, 255)
    for i in range(rows + 1):
        pygame.draw.line(layer, grid, (gx0, fy[i]), (gx1, fy[i]), 2)
    if start == 1:
        pygame.draw.rect(layer, (235, 235, 245, 255), (gx0 - 1, gy0 - 5, gx1 - gx0 + 3, 6))
    else:
        lab = fonts.render(f"{start}", max(12, int(h * 0.1)), (120, 200, 255), True)
        layer.blit(lab, lab.get_rect(midleft=(gx1 + 6, (fy[0] + fy[1]) / 2)))
    for s in range(6):
        col = STRING_COLORS[s]
        width = 3 if s < 2 else 2
        pygame.draw.line(layer, (*lighten(col, 0.25), 255), (sx[s], gy0), (sx[s], gy1), width)
    r = max(4, int(min((gx1 - gx0) / 5, (gy1 - gy0) / rows) * 0.36))
    my = gy0 - r - 6
    for s, f in enumerate(chord.frets):
        if f < 0:
            d = r * 0.7
            pygame.draw.line(layer, (230, 90, 100, 255), (sx[s] - d, my - d), (sx[s] + d, my + d), 2)
            pygame.draw.line(layer, (230, 90, 100, 255), (sx[s] - d, my + d), (sx[s] + d, my - d), 2)
        elif f == 0:
            pygame.draw.circle(layer, (*lighten(STRING_COLORS[s], 0.3), 255), (sx[s], my), int(r * 0.75), 2)
    if chord.barre and chord.barre["fret"] >= start:
        b = chord.barre
        row = b["fret"] - start
        cy = (fy[row] + fy[row + 1]) / 2
        pygame.draw.rect(
            layer,
            (215, 215, 230, 255),
            (sx[b["from"]] - r, cy - r * 0.8, sx[b["to"]] - sx[b["from"]] + 2 * r, r * 1.6),
            border_radius=int(r),
        )
    for s, f in enumerate(chord.frets):
        if f > 0:
            row = f - start
            cy = (fy[row] + fy[row + 1]) / 2
            col = STRING_COLORS[s]
            rr = r
            if active_string == s:
                rr = int(r * (1.25 + 0.25 * pulse))
                pygame.draw.circle(layer, (*lighten(col, 0.6), 120), (sx[s], cy), rr + 5)
            pygame.draw.circle(layer, (*col, 255), (sx[s], cy), rr)
            pygame.draw.circle(layer, (255, 255, 255, 255), (sx[s], cy), rr, 2)
    if active_string is not None and chord.frets[active_string] == 0:
        pygame.draw.circle(
            layer, (255, 255, 255, 255), (sx[active_string], my), int(r * (1.0 + 0.3 * pulse)), 3
        )
    if alpha < 255:
        layer.set_alpha(int(alpha))
    surf.blit(layer, (x, y))


# --------------------------------------------------------------------------- effects


class Effects:
    def __init__(self):
        self.particles = []  # [x, y, vx, vy, life, color]
        self.popups = []  # [text, color, x, y, t0, size]

    def burst(self, x, y, color, n=18):
        for _ in range(n):
            a = random.uniform(0, 2 * math.pi)
            v = random.uniform(80, 320)
            self.particles.append(
                [x, y, v * math.cos(a), v * math.sin(a) - 60, random.uniform(0.4, 0.8), color]
            )

    def popup(self, text, color, x, y, now, size=34):
        self.popups = [p for p in self.popups if now - p[4] < 0.12]  # the new verdict replaces the old one
        self.popups.append([text, color, x, y, now, size])

    def draw(self, surf, fonts, now, dt):
        alive = []
        for p in self.particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[3] += 400 * dt
            p[4] -= dt
            if p[4] > 0:
                pygame.draw.circle(surf, p[5], (int(p[0]), int(p[1])), max(1, int(5 * p[4])))
                alive.append(p)
        self.particles = alive
        keep = []
        for text, color, x, y, t0, size in self.popups:
            age = now - t0
            if age > 0.9:
                continue
            keep.append([text, color, x, y, t0, size])
            scale = 1.35 - 0.35 * min(1.0, age / 0.12)
            alpha = 255 if age < 0.55 else 255 * (1 - (age - 0.55) / 0.35)
            s = fonts.render(text, int(size * scale), color, True)
            sh = fonts.render(text, int(size * scale), (0, 0, 0), True)
            sh.set_alpha(int(alpha * 0.6))
            s = s.copy()
            s.set_alpha(int(max(0, alpha)))
            yy = y - 40 * min(1.0, age / 0.5)
            surf.blit(sh, sh.get_rect(center=(x + 2, yy + 2)))
            surf.blit(s, s.get_rect(center=(x, yy)))
        self.popups = keep


# --------------------------------------------------------------------------- game screen


class GameRenderer:
    def __init__(self, fonts):
        self.fonts = fonts
        self.bg = make_background()
        self.fx = Effects()
        self.seen = set()
        self.chroma_smooth = np.zeros(12)
        self.spec_smooth = None
        self.live_chord = ("", 0.0, 0.0)

    def x_of(self, session, t, now):
        return HIT_X + (t - now) / session.spb * self.px_per_beat(session)

    def px_per_beat(self, session):
        if session.mode == "rhythm" and session.pattern and len(session.pattern[2]) > 8:
            return PX_PER_BEAT * 1.6  # sixteenth notes: more room between the arrows
        return PX_PER_BEAT if session.mode == "chords" else PX_PER_BEAT * 1.25

    def draw(self, surf, session, an, now, dt):
        f = self.fonts
        surf.blit(self.bg, (0, 0))
        self._collect_feedback(session, now)
        self._draw_highway(surf, session, now)
        self._draw_strip(surf, session, now)
        self._draw_panel(surf, session, an, now)
        self._draw_hud(surf, session, now)
        self.fx.draw(surf, f, now, dt)
        self._draw_countdown(surf, session, now)
        self._draw_messages(surf, session, now)

    # -- visual feedback (popups, particles) for each new judgement
    def _collect_feedback(self, session, now):
        for e, j, _ in session.feedback:
            if id(j) in self.seen:
                continue
            self.seen.add(id(j))
            col = GRADE_COLOR[j.grade]
            y = string_y(e.string) if e.kind == "note" else (STR_Y0 + string_y(0)) / 2
            label = j.grade if j.grade != "MISS" else "X"
            self.fx.popup(
                label, col, 156, (STR_Y0 + string_y(0)) // 2 + 20, now, 38 if j.grade == "PERFECT" else 32
            )
            if j.grade in ("PERFECT", "GREAT"):
                self.fx.burst(HIT_X, y, col, 26 if j.grade == "PERFECT" else 14)
        if len(self.seen) > 2000:
            self.seen = set(list(self.seen)[-500:])

    def _draw_highway(self, surf, session, now):
        f = self.fonts
        top, bot = STR_Y0 - 50, string_y(0) + 28
        lane = pygame.Surface((W, bot - top), pygame.SRCALPHA)
        lane.fill((10, 10, 25, 150))
        surf.blit(lane, (0, top))
        ppb = self.px_per_beat(session)
        # beat lines
        b0 = math.floor((now - session.t_start) / session.spb) - 2
        for b in range(b0, b0 + int(W / ppb) + 4):
            x = self.x_of(session, session.beat_time(b), now)
            if 0 <= x <= W:
                strong = b % 4 == 0
                pygame.draw.line(
                    surf,
                    (70, 70, 110) if strong else (42, 42, 72),
                    (x, top + 8),
                    (x, bot - 6),
                    2 if strong else 1,
                )
        # strings
        for s in range(6):
            y = string_y(s)
            pygame.draw.line(surf, darken(STRING_COLORS[s], 0.35), (0, y), (W, y), 4 - s // 2)
        # hit line
        glow = pygame.Surface((26, bot - top), pygame.SRCALPHA)
        for i in range(13):
            pygame.draw.line(glow, (255, 255, 255, 8 + i * 6), (i, 0), (i, bot - top))
            pygame.draw.line(glow, (255, 255, 255, 8 + i * 6), (25 - i, 0), (25 - i, bot - top))
        surf.blit(glow, (HIT_X - 13, top))
        pygame.draw.line(surf, (255, 255, 255), (HIT_X, top), (HIT_X, bot), 3)
        # events (farthest first so that the nearest are drawn on top)
        evs = [e for e in session.events if -80 < self.x_of(session, e.t, now) < W + 80]
        groups = [e for e in session.events if e.group_start]
        tgt, phase, d = self._target(session, now)
        for t_air, d_air, _ in session.air:  # air strums (strumming mode)
            x = self.x_of(session, t_air, now)
            if 0 < x < W + 40:
                self._draw_strum_arrow(surf, x, d_air, None, None, air=True)
        for e in reversed(evs):
            if e is tgt:
                continue
            x = self.x_of(session, e.t, now)
            if e.kind == "chord":
                self._draw_chord_event(surf, e, x, now)
            elif e.kind == "strum":
                self._draw_strum_event(surf, e, x, now)
            else:
                self._draw_note_event(surf, e, x, now)
        if tgt is not None and -80 < self.x_of(session, tgt.t, now) < W + 80:  # the target, on top of all
            x = self.x_of(session, tgt.t, now)
            if tgt.kind == "chord":
                self._draw_chord_event(surf, tgt, x, now, phase, d, session)
            elif tgt.kind == "strum":
                self._draw_strum_event(surf, tgt, x, now, phase, d, session)
            else:
                self._draw_note_event(surf, tgt, x, now, phase, d, session)
        # chord names (the karaoke "lyrics") above the strings
        for i, e in enumerate(groups):
            x = self.x_of(session, e.t, now)
            nxt = groups[i + 1].t if i + 1 < len(groups) else e.t + e.beats * session.spb
            x2 = self.x_of(session, nxt, now) - 12
            if x2 < 0 or x > W:
                continue
            active = e.t <= now + 0.05 < nxt
            col = GOLD if active else TEXT
            if session.mode != "chords" and x2 > HIT_X:
                pygame.draw.line(
                    surf, col if active else DIM, (max(x, HIT_X), STR_Y0 - 30), (x2, STR_Y0 - 30), 2
                )
                if x >= HIT_X:
                    pygame.draw.line(surf, col if active else DIM, (x, STR_Y0 - 36), (x, STR_Y0 - 24), 2)
            if session.mode == "chords":
                if x < HIT_X - 30:
                    continue  # past chord: its name makes room for the verdict
            else:
                if x2 < HIT_X:
                    continue
                x = max(x, HIT_X + 40)
            f.blit(
                surf,
                chord_label(e.chord.name),
                26 if active else 22,
                (x, STR_Y0 - 34),
                col,
                True,
                "midbottom",
            )
        # string labels over what has already passed
        side = pygame.Surface((62, bot - top), pygame.SRCALPHA)
        side.fill((10, 10, 25, 225))
        surf.blit(side, (0, top))
        for s in range(6):
            y = string_y(s)
            pygame.draw.circle(surf, STRING_COLORS[s], (22, y), 14)
            lab = string_label(s)
            f.blit(
                surf,
                lab,
                17 if len(lab) == 1 else (13 if len(lab) == 2 else 11),
                (22, y),
                (15, 15, 25),
                True,
                "center",
            )
            f.blit(surf, str(6 - s), 12, (44, y), DIM, False, "midleft")

    def _target(self, session, now):
        """Note (or chord) to play now, and its phase:
        yellow as soon as it is next, orange just before the beat, green right on the beat."""
        for e in session.events:
            if e.result is not None:
                continue
            gap = e.beats * session.spb
            if e.t + min(0.12, 0.4 * gap) >= now:
                d = e.t - now
                if d > min(0.22, 0.5 * gap):
                    return e, "yellow", d
                return e, ("orange" if d > 0 else "green"), d
        return None, None, 0.0

    def _note_circle(self, surf, x, y, fret, color, judged=None, r=19, phase=None):
        f = self.fonts
        txt_col = (255, 255, 255)
        if judged:
            gc = GRADE_COLOR[judged.grade]  # past: dark, ring in the verdict colour
            pygame.draw.circle(surf, (36, 36, 56), (x, y), r - 2)
            pygame.draw.circle(surf, darken(gc, 0.5), (x, y), r - 2, 3)
            txt = "×" if judged.grade == "MISS" else str(fret)
            txt_col = (150, 150, 175)
        elif phase:
            pc = PHASE_COLORS[phase]
            halo = pygame.Surface((2 * r + 24, 2 * r + 24), pygame.SRCALPHA)
            pygame.draw.circle(halo, (*pc, 70), (r + 12, r + 12), r + 11)
            pygame.draw.circle(halo, (*pc, 120), (r + 12, r + 12), r + 6)
            surf.blit(halo, (x - r - 12, y - r - 12))
            pygame.draw.circle(surf, pc, (x, y), r)
            pygame.draw.circle(surf, (255, 255, 255), (x, y), r, 3)
            txt = str(fret)
            txt_col = (25, 20, 10)
        else:
            pygame.draw.circle(surf, darken(color, 0.55), (x + 2, y + 3), r)
            pygame.draw.circle(surf, color, (x, y), r)
            pygame.draw.circle(surf, lighten(color, 0.6), (x, y), r, 3)
            txt = str(fret)
        f.blit(surf, txt, 22, (x, y - 1), txt_col, True, "center")

    def _approach_ring(self, surf, x, y, r, phase, d, session):
        """Ring that tightens around the target and reaches it right on the beat."""
        if phase == "green":
            return
        k = max(0.0, min(1.0, d / max(0.25, min(1.0, session.spb))))
        pygame.draw.circle(surf, PHASE_COLORS[phase], (x, y), int(r + 4 + 34 * k), 3)

    def _draw_note_event(self, surf, e, x, now, phase=None, d=0.0, session=None):
        y = string_y(e.string)
        if phase:
            self._approach_ring(surf, int(x), y, 23, phase, d, session)
        self._note_circle(
            surf, int(x), y, e.fret, STRING_COLORS[e.string], e.result, 23 if phase else 19, phase
        )

    def _strum_span(self, direction):
        """(y low, y high) covered by the arrow: all strings for a downstroke,
        the 4 high ones (D to high e) for an upstroke."""
        if direction == "D":
            return string_y(0) + 14, STR_Y0 - 14
        return string_y(2) + 14, STR_Y0 - 14

    def _draw_strum_arrow(self, surf, x, direction, color, judged, air=False, big=False):
        y_lo, y_hi = self._strum_span(direction)
        # strumming-chart convention: arrow pointing down = downstroke (towards the floor)
        y_from, y_to = (y_hi, y_lo) if direction == "D" else (y_lo, y_hi)
        w = 40 if big else 32
        if air:
            draw_arrow(surf, x, y_from, y_to, w - 6, (85, 85, 120), 2)
            return
        if judged is not None:
            gc = darken(GRADE_COLOR[judged.grade], 0.5)
            draw_arrow(surf, x, y_from, y_to, w, (40, 40, 62))
            draw_arrow(surf, x, y_from, y_to, w, gc, 3)
            if judged.dir_state == "wrong":
                self.fonts.blit(surf, "×", 30, (x, (y_from + y_to) / 2), (240, 80, 90), True, "center")
            return
        draw_arrow(surf, x + 2, y_from + 3, y_to + 3, w, (10, 10, 20))
        draw_arrow(surf, x, y_from, y_to, w, color)
        draw_arrow(surf, x, y_from, y_to, w, (255, 255, 255), 2)

    def _draw_strum_event(self, surf, e, x, now, phase=None, d=0.0, session=None):
        if e.result is not None:
            self._draw_strum_arrow(surf, x, e.direction, None, e.result)
            return
        if phase:
            pc = PHASE_COLORS[phase]
            y_lo, y_hi = self._strum_span(e.direction)
            halo = pygame.Surface((90, y_lo - y_hi + 40), pygame.SRCALPHA)
            pygame.draw.rect(halo, (*pc, 60), halo.get_rect(), border_radius=22)
            surf.blit(halo, (x - 45, y_hi - 20))
            if phase != "green":
                k = max(0.0, min(1.0, d / max(0.25, min(1.0, session.spb))))
                g = int(28 * k)
                pygame.draw.rect(
                    surf,
                    pc,
                    (x - 30 - g, y_hi - 14 - g, 60 + 2 * g, y_lo - y_hi + 28 + 2 * g),
                    3,
                    border_radius=20,
                )
            self._draw_strum_arrow(surf, x, e.direction, pc, None, big=True)
        else:
            self._draw_strum_arrow(
                surf, x, e.direction, (215, 215, 235) if e.direction == "D" else (140, 185, 255), None
            )

    def _draw_chord_event(self, surf, e, x, now, phase=None, d=0.0, session=None):
        top, bot = STR_Y0 - 22, string_y(0) + 22
        if e.result:
            col, alpha = darken(GRADE_COLOR[e.result.grade], 0.55), 40
        elif phase:
            col, alpha = PHASE_COLORS[phase], 70
        else:
            col, alpha = (200, 200, 230), 38
        w = 62 if phase else 54
        box = pygame.Surface((w, bot - top), pygame.SRCALPHA)
        pygame.draw.rect(box, (*col, alpha), (0, 0, w, bot - top), border_radius=16)
        pygame.draw.rect(box, (*col, 230), (0, 0, w, bot - top), 3 if phase else 2, border_radius=16)
        surf.blit(box, (x - w // 2, top))
        if phase and phase != "green":
            k = max(0.0, min(1.0, d / max(0.25, min(1.0, session.spb))))
            grow = int(30 * k)
            pygame.draw.rect(
                surf,
                PHASE_COLORS[phase],
                (x - w // 2 - grow, top - grow, w + 2 * grow, bot - top + 2 * grow),
                3,
                border_radius=18,
            )
        for s, fr in enumerate(e.chord.frets):
            y = string_y(s)
            if fr < 0:
                self.fonts.blit(surf, "×", 22, (x, y), (150, 150, 170), True, "center")
            else:
                self._note_circle(surf, int(x), y, fr, STRING_COLORS[s], e.result, 19 if phase else 17, phase)

    # -- karaoke strip of chord diagrams
    def _draw_strip(self, surf, session, now):
        f = self.fonts
        cur, upcoming = session.current_chord_event(now)
        pulse = 0.5 + 0.5 * math.sin(now * 10)
        tgt, _, _ = self._target(session, now)
        if tgt is not None and now > session.t_start - session.spb:
            # the big diagram follows the target: it changes as soon as the next chord turns yellow
            groups = [e for e in session.events if e.group_start and e.t <= tgt.t]
            if groups:
                cur = groups[-1]
                upcoming = [e for e in upcoming if e.t > cur.t]
        if cur is not None:
            active_string = None
            if session.mode != "chords" and tgt is not None:
                active_string = tgt.string
            draw_chord_diagram(
                surf,
                f,
                (16, STRIP_Y, 205, 168),
                cur.chord,
                highlight=True,
                active_string=active_string,
                pulse=pulse,
                name_size=30,
            )
        else:
            f.blit(surf, "Ready?", 30, (118, STRIP_Y + 80), DIM, True, "center")
        dw, dh = 112, 150
        for i, e in enumerate(upcoming[:10]):
            x = self.x_of(session, e.t, now)
            if x < HIT_X + 40 or x > W + dw:
                continue
            alpha = 255 if x < W - 140 else max(0, 255 * (W + dw / 2 - x) / (140 + dw / 2))
            soon = e.t - now < session.spb * (e.beats if session.mode == "chords" else 1) and i == 0
            draw_chord_diagram(
                surf, f, (int(x - dw / 2), STRIP_Y + 10, dw, dh), e.chord, alpha=alpha, highlight=soon
            )
        f.blit(surf, "NOW", 12, (118, STRIP_Y - 2), GOLD, True, "midbottom")
        f.blit(surf, "COMING UP  ›", 12, (HIT_X + 50, STRIP_Y - 2), DIM, True, "bottomleft")

    # -- analysis panel (FFT)
    def _draw_panel(self, surf, session, an, now):
        for rx, rw in ((12, 520), (544, 362), (918, 350)):
            panel = pygame.Surface((rw, H - PANEL_Y - 12), pygame.SRCALPHA)
            panel.fill((12, 12, 30, 170))
            surf.blit(panel, (rx, PANEL_Y))
            pygame.draw.rect(surf, (60, 60, 100), (rx, PANEL_Y, rw, H - PANEL_Y - 12), 1, border_radius=6)
        target = self._target(session, now)[0] or session.expected_now(now)
        expected_midis = []
        if target is not None:
            expected_midis = target.chord.midis if target.kind != "note" else [target.midi]
        fr = an.current()
        last = self._recent_note_judgment(session, now)
        detected = last[1].detected_midi if last is not None and last[1].detected_midi is not None else None
        self.draw_spectrum(
            surf, an, fr, pygame.Rect(12, PANEL_Y, 520, H - PANEL_Y - 12), expected_midis, detected
        )
        # centre: note / chord heard
        cx, cy = 544 + 181, PANEL_Y
        if session.mode == "chords":
            self._draw_live_chord(surf, session, an, fr, now, cx, cy)
        elif session.mode == "rhythm":
            self._draw_live_strum(surf, session, target, now, cx, cy)
        else:
            self._draw_live_note(surf, an, target, last, now, cx, cy)
        # right: chroma of the notes heard
        self._draw_chroma(surf, fr, target, 918, PANEL_Y)

    def draw_spectrum(
        self,
        surf,
        an,
        fr,
        rect,
        expected_midis=(),
        detected=None,
        title="SPECTRUM (Fourier transform)",
        lo=38,
        hi=96,
    ):
        f = self.fonts
        x0, y0, w, h = rect.x + 10, rect.y + 26, rect.w - 20, rect.h - 50
        f.blit(surf, title, 12, (rect.x + 10, rect.y + 6), DIM, True)
        if fr is None:
            return
        i0 = int((lo - GRID_LO) * GRID_RES)
        i1 = int((hi - GRID_LO) * GRID_RES)
        P = fr.P[i0:i1]
        if self.spec_smooth is None or len(self.spec_smooth) != len(P):
            self.spec_smooth = P.copy()
        self.spec_smooth = np.maximum(P, self.spec_smooth * 0.82)
        Ps = self.spec_smooth
        n = len(Ps)
        step = max(1, n // w)
        vals = Ps[: n - n % step].reshape(-1, step).max(axis=1)
        m = max(4.0, float(vals.max()))
        pts = [(x0, y0 + h)]
        for k, v in enumerate(vals):
            pts.append((x0 + k * w / len(vals), y0 + h - h * min(1.0, float(v) / m)))
        pts.append((x0 + w, y0 + h))
        pygame.draw.polygon(surf, (60, 120, 230), pts)
        pygame.draw.lines(surf, (150, 200, 255), False, pts[1:-1], 1)
        for mid in expected_midis:
            x = x0 + (mid - lo) / (hi - lo) * w
            pygame.draw.line(surf, GOLD, (x, y0), (x, y0 + h), 2)
        det = an.recent_pitch(now=fr.t + 0.01) if detected is None else detected
        if det is not None:
            mid = float(det.pitch if hasattr(det, "pitch") else det)
            x = x0 + (mid - lo) / (hi - lo) * w
            pygame.draw.line(surf, (255, 255, 255), (x, y0), (x, y0 + h), 2)
        for mid in [m for m in (28, 33, 40, 45, 50, 55, 59, 64, 69, 76, 83, 88, 95, 100) if lo <= m <= hi]:
            x = x0 + (mid - lo) / (hi - lo) * w
            f.blit(surf, note_label(mid), 11, (x, y0 + h + 4), DIM, False, "midtop")
        f.blit(surf, "| expected", 11, (rect.right - 140, rect.y + 7), GOLD)
        f.blit(surf, "| played", 11, (rect.right - 70, rect.y + 7), (255, 255, 255))

    @staticmethod
    def _recent_note_judgment(session, now, max_age=1.5):
        lj = session.last_judgment
        if lj is None or lj[0].kind != "note" or now - lj[2] > max_age:
            return None
        return lj

    def _draw_live_note(self, surf, an, target, last, now, cx, cy):
        """Arpeggios: the note isolated at the last onset (spectral difference before/after),
        compared with the expected note. Without a recent onset: continuous pitch (like a tuner)."""
        f = self.fonts
        f.blit(surf, "NOTE PLAYED", 12, (cx, cy + 8), DIM, True, "midtop")
        fr = an.recent_pitch(max_age=0.35, now=now)
        if last is not None:
            _, j, _ = last
            col = GRADE_COLOR[j.grade]
            f.blit(
                surf,
                j.detected if j.detected_midi is not None else "?",
                50,
                (cx, cy + 26),
                col,
                True,
                "midtop",
            )
            f.blit(surf, j.grade, 16, (cx + 150, cy + 30), col, True, "topright")
            if j.detected_midi is not None:
                f.blit(
                    surf,
                    f"{440 * 2 ** ((j.detected_midi - 69) / 12):.1f} Hz · expected {j.expected}",
                    14,
                    (cx, cy + 86),
                    DIM,
                    False,
                    "midtop",
                )
            else:
                f.blit(surf, f"expected {j.expected} · {j.detected}", 14, (cx, cy + 86), DIM, False, "midtop")
            self.draw_gauge(surf, cx, cy + 128, 300, j.cents)
            if j.dt is not None:
                f.blit(surf, f"{j.dt * 1000:+.0f} ms", 14, (cx - 150, cy + 32), DIM, False, "topleft")
        elif fr is not None:
            name = note_label(fr.pitch)
            ref = round(fr.pitch)
            if target is not None and target.kind == "note" and abs(fr.pitch - target.midi) < 0.6:
                ref = target.midi
            cents = (fr.pitch - ref) * 100
            ok = target is not None and target.kind == "note" and round(fr.pitch) % 12 == target.midi % 12
            col = (90, 230, 120) if ok else (240, 110, 110)
            f.blit(surf, name, 50, (cx, cy + 26), col, True, "midtop")
            f.blit(
                surf, f"{440 * 2 ** ((fr.pitch - 69) / 12):.1f} Hz", 14, (cx, cy + 86), DIM, False, "midtop"
            )
            self.draw_gauge(surf, cx, cy + 128, 300, cents)
        else:
            f.blit(surf, "—", 50, (cx, cy + 26), DIM, True, "midtop")
            self.draw_gauge(surf, cx, cy + 128, 300, None)
        if target is not None and target.kind == "note":
            f.blit(
                surf,
                f"Play: {note_label(target.midi)}  (string {6 - target.string}, fret {target.fret})",
                14,
                (cx, cy + 170),
                GOLD,
                False,
                "midtop",
            )

    def _draw_live_chord(self, surf, session, an, fr, now, cx, cy):
        f = self.fonts
        f.blit(surf, "CHORD HEARD", 12, (cx, cy + 8), DIM, True, "midtop")
        if fr is not None and fr.rms_db > an.gate_db and np.linalg.norm(fr.chroma) > 0:
            target = self._target(session, now)[0] or session.expected_now(now)
            name, sim = session.recognize(fr.chroma, target.chord.name if target is not None else None)
            self.live_chord = (name, sim, now)
        name, sim, t = self.live_chord
        if name and now - t < 1.2:
            alpha = 255 if now - t < 0.6 else 255 * (1.2 - (now - t)) / 0.6
            f.blit(surf, chord_label(name), 50, (cx, cy + 26), TEXT, True, "midtop", alpha=alpha)
        else:
            f.blit(surf, "—", 50, (cx, cy + 26), DIM, True, "midtop")
        lj = session.last_judgment
        if lj is not None:
            _, j, _ = lj
            col = GRADE_COLOR[j.grade]
            f.blit(
                surf,
                f"Expected {chord_label(j.expected)}  ·  Heard {chord_label(j.detected)}",
                15,
                (cx, cy + 92),
                TEXT,
                False,
                "midtop",
            )
            sim_txt = f"Similarity {100 * j.sim:.0f}%" if j.sim is not None else "No onset"
            f.blit(surf, sim_txt, 15, (cx, cy + 114), col, True, "midtop")
            self._draw_timing(surf, cx, cy + 150, j)

    def _draw_live_strum(self, surf, session, target, now, cx, cy):
        """Strumming: direction detected on the last strum + pattern of the current bar."""
        f = self.fonts
        f.blit(surf, "STRUM DIRECTION", 12, (cx, cy + 8), DIM, True, "midtop")
        lj = session.last_judgment
        if lj is not None and lj[0].kind == "strum" and now - lj[2] < 1.5:
            e, j, _ = lj
            st = j.dir_state
            col = (90, 230, 120) if st == "ok" else ((240, 90, 90) if st == "wrong" else (150, 150, 180))
            det = j.dir_detected
            if det in ("D", "U"):
                y0, y1 = (cy + 30, cy + 92) if det == "D" else (cy + 92, cy + 30)
                draw_arrow(surf, cx - 120, y0, y1, 38, col)
                word = "DOWN" if det == "D" else "UP"
                f.blit(surf, f"{word}  {100 * j.dir_conf:.0f}%", 30, (cx - 90, cy + 40), col, True, "topleft")
            else:
                f.blit(surf, "direction ?", 30, (cx - 90, cy + 40), col, True, "topleft")
            verdict = {"ok": "right direction", "wrong": "wrong direction!", "?": "unsure: not counted"}[
                st or "?"
            ]
            want = "down" if j.dir_expected == "D" else "up"
            f.blit(surf, f"expected: {want}  ·  {verdict}", 14, (cx - 90, cy + 80), TEXT, False, "topleft")
            if j.dt is not None:
                f.blit(
                    surf,
                    f"timing {j.dt * 1000:+.0f} ms · chord {chord_label(j.detected)} "
                    f"({100 * (j.sim or 0):.0f}%)",
                    13,
                    (cx, cy + 104),
                    DIM,
                    False,
                    "midtop",
                )
        # pattern of the current bar
        if target is None or target.kind != "strum":
            return
        bar = int(target.beat // 4)
        slots = [
            (e.beat, e.direction, e) for e in session.events if e.kind == "strum" and int(e.beat // 4) == bar
        ]
        t0 = session.beat_time(bar * 4)
        slots += [
            ((t - session.t_start) / session.spb, dd, None)
            for t, dd, _ in session.air
            if t0 - 1e-6 <= t < t0 + 4 * session.spb - 1e-6
        ]
        slots.sort(key=lambda s: s[0])
        n = len(slots)
        if not n:
            return
        step = min(30, 330 / n)
        x0 = cx - step * (n - 1) / 2
        for i, (b, dd, e) in enumerate(slots):
            x = x0 + i * step
            y_a, y_b = (cy + 132, cy + 172) if dd == "D" else (cy + 172, cy + 132)
            if e is None:
                draw_arrow(surf, x, y_a, y_b, step * 0.7, (85, 85, 120), 2)
            elif e is target:
                draw_arrow(surf, x, y_a, y_b, step * 0.8, PHASE_COLORS["yellow"])
            elif e.result is not None:
                draw_arrow(surf, x, y_a, y_b, step * 0.7, darken(GRADE_COLOR[e.result.grade], 0.2))
            else:
                draw_arrow(surf, x, y_a, y_b, step * 0.7, (200, 200, 225))
            if b % 1 == 0:
                f.blit(surf, str(int(b % 4) + 1), 11, (x, cy + 176), DIM, False, "midtop")

    def draw_gauge(self, surf, cx, cy, w, cents):
        f = self.fonts
        x0 = cx - w // 2
        pygame.draw.rect(surf, (40, 40, 70), (x0, cy - 8, w, 16), border_radius=8)
        pygame.draw.rect(surf, (50, 120, 70), (cx - w * 10 / 100, cy - 8, w * 20 / 100, 16))
        for c in (-50, -25, 0, 25, 50):
            x = cx + c / 50 * w / 2
            pygame.draw.line(surf, (120, 120, 160), (x, cy - 12), (x, cy + 12), 1)
            f.blit(surf, f"{c:+d}" if c else "0", 10, (x, cy + 14), DIM, False, "midtop")
        if cents is not None:
            c = max(-50, min(50, cents))
            x = cx + c / 50 * w / 2
            col = (
                (90, 230, 120) if abs(cents) < 10 else ((250, 200, 60) if abs(cents) < 25 else (240, 90, 90))
            )
            pygame.draw.polygon(surf, col, [(x, cy - 10), (x - 8, cy - 22), (x + 8, cy - 22)])
            pygame.draw.line(surf, col, (x, cy - 10), (x, cy + 10), 3)
            f.blit(surf, f"{cents:+.0f} cents", 13, (cx + w // 2, cy - 26), col, True, "bottomright")

    def _draw_timing(self, surf, cx, cy, j):
        f = self.fonts
        if j.dt is None:
            f.blit(surf, "Timing: —", 14, (cx, cy), DIM, False, "midtop")
            return
        ms = j.dt * 1000
        txt = "on time!" if abs(ms) < 25 else ("early" if ms < 0 else "late")
        f.blit(surf, f"Timing {ms:+.0f} ms ({txt})", 14, (cx, cy), TEXT, False, "midtop")

    def _draw_chroma(self, surf, fr, target, x0, y0):
        f = self.fonts
        f.blit(surf, "NOTES HEARD (chroma)", 12, (x0 + 10, y0 + 6), DIM, True)
        ch = fr.chroma if fr is not None and fr.chroma is not None else np.zeros(12)
        self.chroma_smooth = np.maximum(ch, self.chroma_smooth * 0.85)
        expected = set()
        if target is not None:
            expected = {m % 12 for m in (target.chord.midis if target.kind != "note" else [target.midi])}
        bw = 24
        base = y0 + 118
        for pc in range(12):
            x = x0 + 16 + pc * (bw + 4)
            v = float(self.chroma_smooth[pc])
            hh = int(86 * min(1.0, v / 0.7))
            col = (90, 230, 120) if pc in expected else (110, 120, 200)
            pygame.draw.rect(surf, (35, 35, 60), (x, base - 86, bw, 86), border_radius=4)
            if hh > 0:
                pygame.draw.rect(surf, col, (x, base - hh, bw, hh), border_radius=4)
            if pc in expected:
                pygame.draw.rect(surf, GOLD, (x - 1, base - 87, bw + 2, 88), 2, border_radius=4)
            f.blit(
                surf,
                pc_label(pc),
                11,
                (x + bw / 2, base + 3),
                GOLD if pc in expected else DIM,
                False,
                "midtop",
            )

    # -- HUD
    def _draw_hud(self, surf, session, now):
        f = self.fonts
        hud = pygame.Surface((W, 88), pygame.SRCALPHA)
        hud.fill((8, 8, 20, 190))
        surf.blit(hud, (0, 0))
        f.blit(surf, "SCORE", 13, (20, 8), DIM, True)
        f.blit(surf, f"{session.score:,}".replace(",", " "), 40, (18, 22), TEXT, True)
        # combo + multiplier
        combo_col = GOLD if session.combo >= 10 else TEXT
        f.blit(surf, "COMBO", 13, (W // 2 - 80, 8), DIM, True, "midtop")
        size = 40 + (6 if session.combo and session.feedback and now - session.feedback[-1][2] < 0.15 else 0)
        f.blit(surf, str(session.combo), size, (W // 2 - 80, 22), combo_col, True, "midtop")
        mult = session.multiplier()
        mcol = [(150, 150, 180), (70, 190, 255), (80, 230, 120), (255, 205, 40)][mult - 1]
        pygame.draw.circle(surf, mcol, (W // 2 + 5, 46), 24)
        f.blit(surf, f"x{mult}", 22, (W // 2 + 5, 46), (15, 15, 25), True, "center")
        # stars
        acc = session.star_progress(now)
        st = stars_of(acc)
        for i in range(5):
            fill = 1.0 if st > i else 0.0
            draw_star(surf, W // 2 + 60 + i * 30, 46, 13, fill)
        if st == 6:
            f.blit(surf, "MEGASTAR", 12, (W // 2 + 120, 66), GOLD, True, "midtop")
        # info on the right
        f.blit(
            surf,
            f"{MODES[session.mode]} · Level {session.level}: {session.level_name()}",
            16,
            (W - 16, 10),
            TEXT,
            True,
            "topright",
        )
        info = f"Tempo {session.bpm}   ·   {session.phrase_at(now)}"
        if session.mode != "chords" and session.pattern:
            info += f'   ·   pattern "{session.pattern[1]}"'
        f.blit(surf, info, 14, (W - 16, 34), DIM, False, "topright")
        end = session.end_time()
        if end:
            left = max(0, end - max(now, session.t_start))
            f.blit(surf, f"{int(left // 60)}:{int(left % 60):02d}", 14, (W - 16, 56), DIM, False, "topright")
            frac = 1 - left / (end - session.t_start)
            pygame.draw.rect(surf, (40, 40, 70), (0, 86, W, 3))
            pygame.draw.rect(surf, (120, 200, 255), (0, 86, int(W * frac), 3))

    def _draw_countdown(self, surf, session, now):
        b = (now - session.t_start) / session.spb
        if -COUNT_IN_BEATS - 0.3 < b < 0.6:
            k = math.floor(b)
            txt = "GO!" if k >= 0 else str(-k)
            frac = b - k
            size = int(110 - 30 * frac)
            col = GOLD if k >= 0 else TEXT
            self.fonts.blit(
                surf,
                txt,
                size,
                (W // 2 + 100, (STR_Y0 + string_y(0)) // 2),
                col,
                True,
                "center",
                alpha=255 * (1 - 0.6 * frac),
            )

    def _draw_messages(self, surf, session, now):
        msgs = [m for m in session.messages if now - m[2] < 2.2]
        session.messages = msgs
        for i, (text, col, t) in enumerate(msgs[-2:]):
            age = now - t
            alpha = 255 if age < 1.6 else 255 * (2.2 - age) / 0.6
            band = pygame.Surface((W, 64), pygame.SRCALPHA)
            band.fill((0, 0, 0, int(alpha * 0.4)))
            y = 300 + i * 70
            surf.blit(band, (0, y - 32))
            self.fonts.blit(surf, text, 40, (W // 2, y), col, True, "center", alpha=alpha)


# --------------------------------------------------------------------------- results screen


def draw_results(surf, fonts, bg, session, best, now):
    surf.blit(bg, (0, 0))
    acc = session.accuracy()
    st = stars_of(acc)
    title = (
        "MEGASTAR!" if st == 6 else ("BRAVO!" if st >= 4 else ("WELL PLAYED" if st >= 2 else "KEEP GOING!"))
    )
    fonts.blit(surf, title, 64, (W // 2, 70), GOLD, True, "midtop")
    for i in range(5):
        draw_star(surf, W // 2 - 140 + i * 70, 200, 28, 1.0 if st > i else 0.0)
    fonts.blit(surf, f"{session.score:,}".replace(",", " ") + " pts", 46, (W // 2, 250), TEXT, True, "midtop")
    if best and session.score >= best:
        fonts.blit(surf, "NEW HIGH SCORE!", 22, (W // 2, 310), (80, 230, 120), True, "midtop")
    elif best:
        fonts.blit(surf, f"High score: {best:,}".replace(",", " "), 18, (W // 2, 312), DIM, False, "midtop")
    fonts.blit(
        surf,
        f"Accuracy {100 * acc:.0f}%   ·   Max combo {session.max_combo}   ·   Level reached {session.level}",
        22,
        (W // 2, 350),
        TEXT,
        False,
        "midtop",
    )
    if session.mode == "rhythm":
        ds = session.dir_stats
        fonts.blit(
            surf,
            f"Strum direction: {ds['ok']} right · {ds['wrong']} reversed · {ds['?']} unrecognised",
            18,
            (W // 2, 380),
            DIM,
            False,
            "midtop",
        )
    total = max(1, sum(session.counts.values()))
    for i, (g, _, col) in enumerate(GRADES):
        y = 410 + i * 44
        n = session.counts[g]
        fonts.blit(surf, g, 24, (W // 2 - 180, y), col, True, "topright")
        pygame.draw.rect(surf, (40, 40, 70), (W // 2 - 160, y + 6, 340, 22), border_radius=6)
        pygame.draw.rect(surf, col, (W // 2 - 160, y + 6, int(340 * n / total), 22), border_radius=6)
        fonts.blit(surf, str(n), 22, (W // 2 + 195, y + 2), TEXT, True)
    fonts.blit(surf, "Enter: play again   ·   Esc: menu", 20, (W // 2, H - 50), DIM, False, "midtop")
