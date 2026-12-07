"""pygame application: menu, game (chords / arpeggios / strumming), tuner, calibration, results."""

from __future__ import annotations

import argparse
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import pygame

from . import __version__
from .audio import SENSITIVITY, Analyzer, MicSource, SynthSource, guide_sound
from .calib import Calibration
from .exercise import LEVELS, MAX_LEVEL, ChordDB
from .game import COUNT_IN_BEATS, MODES, Session
from .music import set_french
from .render import (
    DIM,
    GOLD,
    TEXT,
    Fonts,
    GameRenderer,
    H,
    W,
    draw_chord_diagram,
    draw_results,
    make_background,
)
from .settings import (
    BEATS_PER_CHORD,
    BPM_RANGE,
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    DEMO_INPUT,
    DURATIONS,
    LATENCY_RANGE,
    default_settings_path,
    load_settings,
    save_settings,
)
from .strum import RHYTHM_LEVEL_NAMES, StrumModel
from .tuner import Tuner

log = logging.getLogger(__name__)

ENTER_KEYS = (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)


def make_click(freq: float, sr: int, dur: float = 0.05, vol: float = 0.5, channels: int = 2):
    """Short metronome click as a pygame Sound."""
    t = np.arange(int(sr * dur)) / sr
    sig = np.sin(2 * np.pi * freq * t) * np.exp(-t * 90) * vol
    pcm = (sig * 32767).astype(np.int16)
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1)
    return pygame.sndarray.make_sound(np.ascontiguousarray(pcm))


def list_outputs() -> list[str]:
    """Names of the audio outputs (SDL); the mixer must be initialised."""
    try:
        from pygame._sdl2 import audio as sdl_audio

        return list(sdl_audio.get_audio_device_names(False))
    except Exception:
        return []


def cycle(opts, cur, d: int):
    i = opts.index(cur) if cur in opts else 0
    return opts[(i + d) % len(opts)]


class Menu:
    def __init__(self, app: App):
        self.app = app
        self.sel = 0
        self.hit: list[tuple[str, int, pygame.Rect]] = []

    def items(self) -> list[tuple[str, str, str]]:
        """[(key, label, displayed value)]"""
        s = self.app.settings
        dur = f"{s['duration']} min" if s["duration"] else "Endless"
        level_name = RHYTHM_LEVEL_NAMES[s["level"]] if s["mode"] == "rhythm" else LEVELS[s["level"]][0]
        if s["mode"] == "chords":
            beats = str(s["beats_per_chord"])
        elif s["mode"] == "rhythm":
            beats = "1 bar (4 beats)"
        else:
            beats = "— (arpeggios)"
        if s["play_note"]:
            play_note = "Yes" + ("" if s["input"] == DEMO_INPUT else " (headphones advised)")
        else:
            play_note = "No"
        return [
            ("mode", "Mode", MODES[s["mode"]]),
            ("bpm", "Tempo", f"{s['bpm']} BPM"),
            ("level", "Starting level", f"{s['level']} – {level_name}"),
            ("beats_per_chord", "Beats per chord", beats),
            ("auto_level", "Auto level-up", "Yes" if s["auto_level"] else "No"),
            ("duration", "Duration", dur),
            ("metronome", "Metronome", "Yes" if s["metronome"] else "No"),
            ("input", "Audio input (mic)", s["input"]),
            ("output", "Audio output (sound)", s["output"]),
            ("sensitivity", "Mic sensitivity", s["sensitivity"]),
            ("latency_ms", "Latency offset", f"{s['latency_ms']:+d} ms"),
            ("play_note", "Play the expected note", play_note),
            ("french", "Notation", "French (Do Ré Mi)" if s["french"] else "English (C D E)"),
            ("calib", "Strum direction calibration", self.calib_text()),
        ]

    def calib_text(self) -> str:
        m = self.app.strum_model
        if m.calibrated:
            return f"done ({100 * (m.accuracy or 0):.0f}% recognised) – redo ›"
        return "not done (recommended) ›"

    def change(self, idx: int, d: int) -> None:
        s = self.app.settings
        key = self.items()[idx][0]
        if key == "mode":
            s["mode"] = cycle(list(MODES), s["mode"], d)
        elif key == "bpm":
            s["bpm"] = max(BPM_RANGE[0], min(BPM_RANGE[1], s["bpm"] + 5 * d))
        elif key == "level":
            s["level"] = max(1, min(MAX_LEVEL, s["level"] + d))
        elif key == "beats_per_chord":
            s["beats_per_chord"] = cycle(list(BEATS_PER_CHORD), s["beats_per_chord"], d)
        elif key == "duration":
            s["duration"] = cycle(list(DURATIONS), s["duration"], d)
        elif key == "input":
            names = [DEFAULT_INPUT] + [n for _, n in self.app.devices] + [DEMO_INPUT]
            s["input"] = cycle(names, s["input"], d)
            self.app.reopen_source = True
        elif key == "output":
            s["output"] = cycle([DEFAULT_OUTPUT, *self.app.outputs], s["output"], d)
            self.app.init_mixer()
            if self.app.clicks:
                self.app.clicks[0].play()  # short click to hear the selected output
        elif key == "sensitivity":
            s["sensitivity"] = cycle(list(SENSITIVITY), s["sensitivity"], d)
        elif key == "latency_ms":
            s["latency_ms"] = max(LATENCY_RANGE[0], min(LATENCY_RANGE[1], s["latency_ms"] + 10 * d))
        elif key == "french":
            s["french"] = not s["french"]
            set_french(s["french"])
        elif key == "calib":
            self.app.open_calib()
        elif key in ("auto_level", "metronome", "play_note"):
            s[key] = not s[key]

    def handle(self, ev) -> None:
        n = len(self.items())
        if ev.type == pygame.KEYDOWN:
            if ev.key in (pygame.K_UP, pygame.K_w):
                self.sel = (self.sel - 1) % (n + 2)
            elif ev.key in (pygame.K_DOWN, pygame.K_s):
                self.sel = (self.sel + 1) % (n + 2)
            elif ev.key == pygame.K_t or (ev.key in ENTER_KEYS and self.sel == n + 1):
                self.app.open_tuner()
            elif ev.key in (pygame.K_LEFT, pygame.K_a) and self.sel < n:
                self.change(self.sel, -1)
            elif ev.key in (pygame.K_RIGHT, pygame.K_d) and self.sel < n:
                self.change(self.sel, +1)
            elif ev.key in ENTER_KEYS:
                self.app.start()
            elif ev.key == pygame.K_ESCAPE:
                self.app.running = False
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            for kind, idx, rect in self.hit:
                if rect.collidepoint(ev.pos):
                    if kind == "play":
                        self.app.start()
                    elif kind == "tuner":
                        self.app.open_tuner()
                    else:
                        self.sel = idx
                        self.change(idx, -1 if kind == "left" else 1)
                    break
        elif ev.type == pygame.MOUSEWHEEL and self.sel < n:
            self.change(self.sel, 1 if ev.y > 0 else -1)

    def draw_level(self, surf, x: int, y: int, w: int) -> None:
        """Level meter of the selected input: checks that the mic actually hears the guitar."""
        an = self.app.analyzer
        fr = an.current() if an is not None else None
        pygame.draw.rect(surf, (40, 40, 70), (x, y, w, 4), border_radius=2)
        if fr is None:
            return
        k = max(0.0, min(1.0, (fr.rms_db + 70) / 60))
        col = (90, 230, 120) if fr.rms_db > an.gate_db else (110, 120, 200)
        pygame.draw.rect(surf, col, (x, y, int(w * k), 4), border_radius=2)
        gx = x + int(w * max(0.0, min(1.0, (an.gate_db + 70) / 60)))
        pygame.draw.line(surf, GOLD, (gx, y - 2), (gx, y + 5), 1)

    def draw(self, surf, now: float) -> None:
        f = self.app.fonts
        surf.blit(self.app.bg, (0, 0))
        # scrolling chord diagrams in the background (decoration)
        names = ["C", "G", "Am", "F", "D", "Em", "A7", "Bm", "Cadd9", "E"]
        for i, n in enumerate(names):
            x = (i * 150 - now * 40) % (len(names) * 150) - 120
            draw_chord_diagram(surf, f, (int(x), H - 152, 90, 118), self.app.db[n], alpha=55)
        f.blit(surf, "GUITAR KARAOKE", 64, (W // 2, 34), GOLD, True, "midtop")
        f.blit(
            surf,
            "Chords, arpeggios & strumming · live Fourier analysis · score and combos",
            20,
            (W // 2, 112),
            DIM,
            False,
            "midtop",
        )
        self.hit = []
        items = self.items()
        y0 = 146
        for i, (key, label, value) in enumerate(items):
            y = y0 + i * 31
            sel = i == self.sel
            if sel:
                pygame.draw.rect(surf, (45, 45, 90), (W // 2 - 360, y - 2, 720, 30), border_radius=8)
            f.blit(surf, label, 22, (W // 2 - 340, y), TEXT if sel else DIM, sel)
            lr = f.blit(surf, "‹", 28, (W // 2 + 20, y - 4), GOLD if sel else DIM, True)
            vr = f.blit(surf, value[:42], 22, (W // 2 + 50, y), TEXT, sel)
            rr = f.blit(surf, "›", 28, (W // 2 + 340, y - 4), GOLD if sel else DIM, True, "topright")
            self.hit += [("left", i, lr.inflate(20, 10)), ("right", i, rr.inflate(20, 10)), ("right", i, vr)]
            if key == "input":
                self.draw_level(surf, W // 2 + 50, y + 26, 270)
        y = y0 + len(items) * 31 + 10
        sel = self.sel == len(items)
        play = pygame.Rect(W // 2 - 275, y, 260, 50)
        pygame.draw.rect(surf, GOLD if sel else (200, 160, 30), play, border_radius=14)
        f.blit(surf, "PLAY", 30, play.center, (20, 15, 30), True, "center")
        self.hit.append(("play", -1, play))
        sel = self.sel == len(items) + 1
        tun = pygame.Rect(W // 2 + 15, y, 260, 50)
        pygame.draw.rect(surf, (90, 200, 140) if sel else (50, 140, 100), tun, border_radius=14)
        f.blit(surf, "TUNER", 28, tun.center, (15, 25, 20), True, "center")
        self.hit.append(("tuner", -1, tun))
        mode = self.app.settings["mode"]
        best = self.app.settings["best"].get(mode)
        if best:
            f.blit(
                surf,
                f"High score {MODES[mode]}: {best:,}".replace(",", " "),
                16,
                (W // 2 + 295, y + 25),
                DIM,
                False,
                "midleft",
            )
        if self.app.error:
            f.blit(surf, self.app.error, 16, (W // 2, y + 58), (240, 110, 110), False, "midtop")
        f.blit(
            surf,
            "↑↓ select · ←→ adjust · Enter play · T tuner · Esc quit   |   in game: Space pause, Esc menu",
            14,
            (W // 2, H - 22),
            DIM,
            False,
            "midbottom",
        )


class App:
    def __init__(self, args: argparse.Namespace):
        pygame.mixer.pre_init(44100, -16, 2, 512, allowedchanges=0)
        pygame.init()
        self.outputs = list_outputs()
        headless = os.environ.get("SDL_VIDEODRIVER") == "dummy"
        try:
            flags = 0 if headless else pygame.SCALED | pygame.RESIZABLE
            self.screen = pygame.display.set_mode((W, H), flags)
        except pygame.error:
            self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Guitar Karaoke – chords, arpeggios & strumming")
        self.clock = pygame.time.Clock()
        self.fonts = Fonts()
        self.bg = make_background()
        self.db = ChordDB()
        self.args = args
        self.settings_path = Path(args.settings) if args.settings else default_settings_path()
        self.settings = load_settings(self.settings_path)
        set_french(self.settings["french"])
        self.guide_cache: dict = {}
        mode = args.mode if args.mode != "tuner" else None
        for k, v in (("mode", mode), ("bpm", args.bpm), ("level", args.level)):
            if v is not None:
                self.settings[k] = v
        self.keep_input: str | None = None
        if args.demo:
            self.keep_input = self.settings["input"]
            self.settings["input"] = DEMO_INPUT
        self.devices = MicSource.list_devices()
        self.error = ""
        self.source: MicSource | SynthSource | None = None
        self.analyzer: Analyzer | None = None
        self.reopen_source = True
        self.menu = Menu(self)
        self.tuner = Tuner(self)
        self.strum_model = StrumModel(self.settings.get("strum_calib"))
        self.calib: Calibration | None = None
        self.renderer = GameRenderer(self.fonts)
        self.session: Session | None = None
        self.prev_best = 0
        self.state = "menu"
        self.running = True
        self.clicks = None
        self.last_beat = None
        self.shot_t = 0.0
        self.shot_n = 0
        self.frames = 0
        self.init_mixer()

    def save(self) -> None:
        save_settings(self.settings, self.settings_path, self.keep_input)

    # ------------------------------------------------------------------ audio
    def init_mixer(self) -> None:
        """(Re)open the selected sound output, forcing 16-bit stereo (SDL converts for the card)."""
        name = self.settings["output"]
        dev = None if name == DEFAULT_OUTPUT else name
        try:
            pygame.mixer.quit()
            pygame.mixer.init(44100, -16, 2, 512, devicename=dev, allowedchanges=0)
        except Exception as exc:
            self.error = f'Output "{name[:40]}" unavailable ({exc}) → default output'
            self.settings["output"] = DEFAULT_OUTPUT
            try:
                pygame.mixer.init(44100, -16, 2, 512, allowedchanges=0)
            except Exception:
                log.warning("No sound output available")
        self.guide_cache = {}  # sounds are tied to the mixer format
        self.clicks = None
        if pygame.mixer.get_init():
            pygame.mixer.set_num_channels(32)  # overlapping guide notes
            freq, _, ch = pygame.mixer.get_init()
            try:
                self.clicks = (
                    make_click(1500, freq, vol=0.45, channels=ch),
                    make_click(1000, freq, vol=0.3, channels=ch),
                )
            except Exception:
                self.clicks = None

    def open_source(self) -> None:
        if self.source is not None:
            self.source.close()
        self.source = None
        self.error = ""
        name = self.settings["input"]
        if name != DEMO_INPUT:
            try:
                dev = None
                if name != DEFAULT_INPUT:
                    dev = next((i for i, n in self.devices if n == name), None)
                self.source = MicSource(dev)
            except Exception as exc:
                self.error = f"Microphone unavailable ({exc.__class__.__name__}: {str(exc)[:60]}) → demo mode"
                log.warning(self.error)
        if self.source is None:
            self.source = SynthSource(audible=True)
        self.analyzer = Analyzer(self.source.sr, self.settings["sensitivity"])
        self.reopen_source = False

    def pump_audio(self, now: float) -> None:
        if self.state in ("menu", "tuner") and self.reopen_source:
            self.open_source()  # menu level meter: the selected input listens right away
        if self.source is None:
            return
        self.analyzer.set_sensitivity(self.settings["sensitivity"])
        self.analyzer.latency_offset = -self.settings["latency_ms"] / 1000
        blocks = self.source.read(now)
        self.analyzer.feed(blocks)
        if self.state == "tuner":
            self.tuner.feed(blocks)  # dedicated analyser with a long window (bass notes)

    # ------------------------------------------------------------------ states
    def start(self, skip_calib: bool = False) -> None:
        self.save()
        if self.reopen_source or self.source is None:
            self.open_source()
        if (
            self.settings["mode"] == "rhythm"
            and not skip_calib
            and not self.strum_model.calibrated
            and not self.settings.get("calib_skipped")
        ):
            self.open_calib(then_play=True)  # first time: offer the calibration
            return
        now = time.perf_counter()
        demo = self.source if isinstance(self.source, SynthSource) else None
        self.session = Session(
            self.db, self.analyzer, self.settings, now, demo_source=demo, strum_model=self.strum_model
        )
        self.renderer = GameRenderer(self.fonts)
        self.last_beat = None
        self.state = "play"

    def open_calib(self, then_play: bool = False) -> None:
        if self.reopen_source or self.source is None:
            self.open_source()
        for o in self.analyzer.onsets:
            o.used = True
        self.calib = Calibration(self, then_play)
        self.state = "calib"

    def open_tuner(self) -> None:
        self.save()
        if self.reopen_source or self.source is None:
            self.open_source()
        self.state = "tuner"

    def finish(self) -> None:
        s = self.session
        best = self.settings["best"].get(s.mode, 0)
        self.prev_best = best
        if s.score > best and s.demo is None:  # the demo does not set high scores
            self.settings["best"][s.mode] = s.score
        self.save()
        self.state = "results"

    def metronome(self, now: float) -> None:
        if not self.settings["metronome"] or self.clicks is None or self.session is None:
            return
        s = self.session
        if s.paused_at is not None:
            return
        b = math.floor((now - s.t_start) / s.spb)
        if b != self.last_beat and b >= -COUNT_IN_BEATS:
            end = s.end_time()
            if not end or now < end:
                self.clicks[0 if b % 4 == 0 else 1].play()
            self.last_beat = b

    def guide(self, now: float) -> None:
        """ "Play the expected note" option: plays the reference sound when it is time to play."""
        s = self.session
        if not self.settings["play_note"] or s is None or s.demo is not None or s.paused_at is not None:
            return
        built = False
        for e in s.events:
            if e.guide_done:
                continue
            if e.t > now + 2.0:
                break
            key = tuple(e.chord.midis) if e.kind != "note" else (e.midi,)
            snd = self.guide_cache.get(key)
            if snd is None:
                if built:  # synthesise at most one sound per frame, ahead of time
                    continue
                snd = self.guide_cache[key] = guide_sound(list(key))
                built = True
            if now >= e.t - 0.01:
                if snd is not None and now - e.t < 0.15:
                    snd.play()
                e.guide_done = True

    # ------------------------------------------------------------------ main loop
    def step(self, now: float, dt: float) -> None:
        """Process events, audio and drawing for one frame."""
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif self.state == "menu":
                self.menu.handle(ev)
            elif self.state == "tuner" and ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                self.tuner.handle_click(ev.pos)
            elif ev.type == pygame.KEYDOWN:
                self.handle_key(ev.key, now)
        self.pump_audio(now)
        if self.state == "menu":
            self.menu.draw(self.screen, now)
        elif self.state == "play":
            self.session.update(now)
            self.metronome(now)
            self.guide(now)
            self.renderer.draw(self.screen, self.session, self.analyzer, now, dt)
            if self.session.paused_at is not None:
                self.draw_pause()
            if self.session.finished:
                self.finish()
        elif self.state == "results":
            draw_results(self.screen, self.fonts, self.bg, self.session, self.prev_best, now)
        elif self.state == "tuner":
            self.tuner.update(now, dt)
            self.tuner.draw(self.screen, now)
        elif self.state == "calib":
            self.calib.update(now)
            self.calib.draw(self.screen, now)
        self.frames += 1

    def run(self) -> None:
        t_prev = time.perf_counter()
        t_begin = t_prev
        try:
            while self.running:
                now = time.perf_counter()
                dt = min(0.05, now - t_prev)
                t_prev = now
                self.step(now, dt)
                pygame.display.flip()
                self.automation(now, t_begin)
                self.clock.tick(60)
        finally:
            if self.source:
                self.source.close()
            self.save()
            pygame.quit()

    def handle_key(self, key: int, now: float) -> None:
        if self.state == "play":
            s = self.session
            if key == pygame.K_SPACE:
                if s.paused_at is None:
                    s.pause(now)
                else:
                    s.resume(now)
            elif key == pygame.K_ESCAPE:
                if s.paused_at is None:
                    s.pause(now)
                else:
                    self.state = "menu"
        elif self.state == "results":
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.start()
            elif key == pygame.K_ESCAPE:
                self.state = "menu"
        elif self.state == "calib":
            c = self.calib
            if key == pygame.K_ESCAPE:
                self.state = "menu"
            elif key == pygame.K_r:
                c.restart()
            elif key == pygame.K_s and c.then_play:
                self.settings["calib_skipped"] = True  # play without calibration (default values)
                self.start(skip_calib=True)
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER) and c.done:
                c.save()
                self.save()
                if c.then_play and c.model is not None:
                    self.start(skip_calib=True)
                else:
                    self.state = "menu"
        elif self.state == "tuner" and self.tuner.handle_key(key) == "menu":
            self.save()
            self.state = "menu"

    def draw_pause(self) -> None:
        veil = pygame.Surface((W, H), pygame.SRCALPHA)
        veil.fill((0, 0, 0, 160))
        self.screen.blit(veil, (0, 0))
        self.fonts.blit(self.screen, "PAUSED", 72, (W // 2, H // 2 - 50), GOLD, True, "center")
        self.fonts.blit(
            self.screen, "Space: resume   ·   Esc: menu", 22, (W // 2, H // 2 + 20), TEXT, False, "center"
        )

    # ------------------------------------------------------------------ automation (tests, screenshots)
    def automation(self, now: float, t_begin: float) -> None:
        a = self.args
        if a.autostart and self.state == "menu":
            a.autostart = False
            if a.mode == "tuner":
                self.open_tuner()
            else:
                self.start()
        if a.shots and self.state != "menu" and now - self.shot_t > a.shot_every:
            self.shot_t = now
            folder = Path(a.shots)
            folder.mkdir(parents=True, exist_ok=True)
            pygame.image.save(self.screen, str(folder / f"shot_{self.shot_n:03d}.png"))
            self.shot_n += 1
        if a.seconds and now - t_begin > a.seconds:
            if self.session is not None and a.report:
                print(self.report())
            self.running = False

    def report(self) -> str:
        s = self.session
        lines = [
            f"score={s.score} max_combo={s.max_combo} level={s.level} accuracy={s.accuracy():.2f} "
            f"grades={dict(s.counts)}"
        ]
        for e in [e for e in s.events if e.result][-12:]:
            j = e.result
            dt = None if j.dt is None else round(j.dt * 1000)
            cents = None if j.cents is None else round(j.cents)
            lines.append(
                f"  {e.label():8s} {j.grade:8s} total={j.total:.2f} pitch={j.pitch:.2f} "
                f"timing={j.timing:.2f} dt={dt}ms heard={j.detected} cents={cents}"
            )
        return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="guitar-trainer",
        description="Guitar karaoke trainer: chords, arpeggios and strumming with live Fourier analysis.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--demo", action="store_true", help="virtual guitarist instead of the microphone")
    p.add_argument("--mode", choices=[*MODES, "tuner"], help="game mode (or the tuner)")
    p.add_argument("--bpm", type=int, help=f"tempo ({BPM_RANGE[0]}-{BPM_RANGE[1]})")
    p.add_argument("--level", type=int, choices=range(1, MAX_LEVEL + 1), help="starting level")
    p.add_argument("--autostart", action="store_true", help="skip the menu and start right away")
    p.add_argument("--seconds", type=float, default=0, help="quit after N seconds (tests, captures)")
    p.add_argument("--shots", help="folder where screenshots are saved")
    p.add_argument("--shot-every", type=float, default=3.0, help="seconds between screenshots")
    p.add_argument("--report", action="store_true", help="print a session summary when quitting")
    p.add_argument("--settings", help="settings file (default: ~/.guitar-trainer/settings.json)")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bpm is not None:
        args.bpm = max(BPM_RANGE[0], min(BPM_RANGE[1], args.bpm))
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s"
    )
    App(args).run()
    return 0
