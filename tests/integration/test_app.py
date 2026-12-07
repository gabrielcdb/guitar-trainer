"""Run the pygame application headless (dummy SDL drivers) in simulated time.

The virtual guitarist (--demo) plays instead of a microphone, so every screen can be exercised
end to end: menu navigation, a game session up to the results screen, the tuner and the
strum-direction calibration.
"""

from __future__ import annotations

import json

import numpy as np
import pygame
import pytest

from guitar_trainer.app import App, build_parser, main
from guitar_trainer.audio import MicSource, SynthSource
from guitar_trainer.settings import DEMO_INPUT

FPS = 60


@pytest.fixture
def make_app():
    apps = []

    def factory(*argv):
        app = App(build_parser().parse_args(list(argv)))
        apps.append(app)
        return app

    yield factory
    for app in apps:
        if app.source is not None:
            app.source.close()
    pygame.quit()


def run_for(app, seconds, until=None):
    """Advance the app frame by frame in simulated time (much faster than real time)."""
    now = getattr(app, "_sim_now", None) or (app.source.t0 if app.source else 0.0) + 0.01
    for _ in range(int(seconds * FPS)):
        now += 1 / FPS
        app.step(now, 1 / FPS)
        if until is not None and until(app):
            break
    app._sim_now = now
    return now


def press(key):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0, unicode=""))


def test_demo_chords_session_scores_points(make_app):
    app = make_app("--demo", "--mode", "chords", "--bpm", "90")
    app.start()
    assert app.state == "play" and isinstance(app.source, SynthSource)
    run_for(app, 12)
    s = app.session
    judged = [e for e in s.events if e.result is not None]
    assert len(judged) >= 8
    assert s.score > 0 and s.max_combo >= 3
    assert s.counts["PERFECT"] + s.counts["GREAT"] + s.counts["GOOD"] > s.counts["MISS"]
    frame = pygame.surfarray.array3d(app.screen)
    assert frame.std() > 10  # something was drawn
    assert "score=" in app.report()


@pytest.mark.parametrize("mode", ["arpeggios", "rhythm"])
def test_other_modes_run(make_app, mode):
    app = make_app("--demo", "--mode", mode, "--level", "2")
    app.settings["calib_skipped"] = True  # go straight to the game in strumming mode
    app.start()
    assert app.state == "play"
    run_for(app, 8)
    assert any(e.result is not None for e in app.session.events)
    assert app.session.score > 0


def test_session_reaches_results_then_restarts(make_app, isolated_home):
    app = make_app("--demo", "--mode", "arpeggios", "--bpm", "120")
    app.settings["duration"] = 0.2  # 12-second session
    app.start()
    run_for(app, 30, until=lambda a: a.state == "results")
    assert app.state == "results"
    assert app.settings["best"] == {}  # the demo does not set high scores
    saved = json.loads((isolated_home / "settings.json").read_text(encoding="utf-8"))
    assert saved["mode"] == "arpeggios" and saved["input"] != DEMO_INPUT  # --demo is not persisted
    press(pygame.K_RETURN)
    run_for(app, 0.1)
    assert app.state == "play"
    press(pygame.K_ESCAPE)  # first Esc pauses
    run_for(app, 0.1)
    assert app.session.paused_at is not None and app.state == "play"
    press(pygame.K_ESCAPE)  # second Esc goes back to the menu
    run_for(app, 0.1)
    assert app.state == "menu"


def test_pause_and_resume(make_app):
    app = make_app("--demo")
    app.start()
    run_for(app, 1)
    press(pygame.K_SPACE)
    run_for(app, 0.5)
    assert app.session.paused_at is not None
    press(pygame.K_SPACE)
    run_for(app, 0.1)
    assert app.session.paused_at is None


def test_menu_keyboard_navigation(make_app):
    app = make_app("--demo")
    run_for(app, 0.2)
    assert app.state == "menu" and app.settings["mode"] == "chords"
    press(pygame.K_RIGHT)  # Mode: chords -> arpeggios
    press(pygame.K_DOWN)
    press(pygame.K_RIGHT)  # Tempo +5
    press(pygame.K_DOWN)
    press(pygame.K_RIGHT)  # Level 2
    run_for(app, 0.1)
    assert app.settings["mode"] == "arpeggios" and app.settings["bpm"] == 65 and app.settings["level"] == 2
    for _ in range(10):
        press(pygame.K_DOWN)
    press(pygame.K_RIGHT)  # 13th row: notation
    run_for(app, 0.1)
    assert app.settings["french"] is True
    press(pygame.K_t)
    run_for(app, 0.1)
    assert app.state == "tuner"
    press(pygame.K_ESCAPE)
    run_for(app, 0.1)
    assert app.state == "menu"
    press(pygame.K_RETURN)
    run_for(app, 0.1)
    assert app.state == "play" and app.session.mode == "arpeggios"


def test_menu_mouse_click_changes_value(make_app):
    app = make_app("--demo")
    run_for(app, 0.1)
    _kind, _idx, rect = next(h for h in app.menu.hit if h[0] == "right" and h[1] == 0)
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center))
    run_for(app, 0.1)
    assert app.settings["mode"] == "arpeggios"


def test_escape_in_menu_quits(make_app):
    app = make_app("--demo")
    press(pygame.K_ESCAPE)
    run_for(app, 0.1)
    assert app.running is False


def test_tuner_demo_detects_pitch(make_app):
    app = make_app("--demo", "--mode", "tuner")
    app.open_tuner()
    seen = []
    run_for(app, 8, until=lambda a: seen.append(a.tuner.has_pitch) or False)
    assert any(seen)
    assert app.tuner.mode == "guided"
    assert app.tuner.last_midi is not None


def test_strum_calibration_with_the_virtual_guitarist(make_app, isolated_home):
    app = make_app("--demo", "--mode", "rhythm")
    app.start()
    assert app.state == "calib" and app.calib.then_play  # first strumming session: calibrate
    run_for(app, 40, until=lambda a: a.calib.done)
    assert app.calib.done and app.calib.model is not None
    n_down, n_up = len(app.calib.samples["D"]), len(app.calib.samples["U"])
    assert n_down >= 10 and n_up >= 10  # 16 down + 16 up strums over the two chords
    press(pygame.K_RETURN)  # save and play
    run_for(app, 0.1)
    assert app.state == "play" and app.strum_model.calibrated
    saved = json.loads((isolated_home / "settings.json").read_text(encoding="utf-8"))
    assert saved["strum_calib"]["calibrated"] is True


def test_calibration_can_be_skipped(make_app):
    app = make_app("--demo", "--mode", "rhythm")
    app.start()
    press(pygame.K_s)
    run_for(app, 0.1)
    assert app.state == "play" and app.settings["calib_skipped"]


def test_microphone_input_uses_sounddevice(make_app):
    app = make_app("--mode", "chords")
    run_for(app, 0.1)
    assert isinstance(app.source, MicSource) and app.source.name == "Fake USB mic"
    assert app.devices == [(0, "Fake USB mic")]
    assert app.error == ""


def test_missing_microphone_falls_back_to_demo(make_app, fake_sounddevice, monkeypatch):
    def no_mic(*a, **k):
        raise RuntimeError("no input device")

    monkeypatch.setattr(fake_sounddevice, "InputStream", no_mic)
    app = make_app()
    run_for(app, 0.1)
    assert isinstance(app.source, SynthSource)
    assert "Microphone unavailable" in app.error


def test_main_runs_in_real_time_and_saves_screenshots(tmp_path, isolated_home):
    shots = tmp_path / "shots"
    assert (
        main(["--demo", "--autostart", "--seconds", "2.5", "--shots", str(shots), "--shot-every", "1"]) == 0
    )
    images = sorted(shots.glob("shot_*.png"))
    assert len(images) >= 1
    img = pygame.image.load(str(images[-1]))
    assert img.get_size() == (1280, 800)
    assert (isolated_home / "settings.json").exists()


def test_custom_settings_file(tmp_path):
    path = tmp_path / "custom.json"
    path.write_text(json.dumps({"mode": "Rythmique", "bpm": 100, "french": True}), encoding="utf-8")
    assert main(["--demo", "--seconds", "0.3", "--settings", str(path)]) == 0
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["mode"] == "rhythm" and saved["bpm"] == 100 and saved["french"] is True


def test_screen_is_drawn_in_every_state(make_app):
    app = make_app("--demo")
    sums = {}
    run_for(app, 0.2)
    sums["menu"] = pygame.surfarray.array3d(app.screen).sum()
    app.open_tuner()
    run_for(app, 0.2)
    sums["tuner"] = pygame.surfarray.array3d(app.screen).sum()
    assert len(set(sums.values())) == 2 and all(np.isfinite(v) and v > 0 for v in sums.values())
