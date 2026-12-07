"""Tuner logic (string detection, cents, validation) driven by synthetic plucks."""

import types

import numpy as np
import pygame
import pytest

from guitar_trainer.audio import SynthSource, pluck
from guitar_trainer.tuner import HOLD, INSTRUMENTS, MODES, Tuner, cents_color


def make_tuner(instrument="Electric guitar", mode="auto"):
    app = types.SimpleNamespace(
        settings={"sensitivity": "Medium", "tuner_instrument": instrument, "tuner_mode": mode},
        clicks=None,
        guide_cache={},
        source=types.SimpleNamespace(sr=44100),
    )
    return Tuner(app)


def feed_note(tuner, midi, cents, seconds=0.8, t0=0.0):
    sig = pluck(midi, 44100, dur=seconds, detune_cents=cents, seed=1) * 0.3
    tuner.feed([(sig, t0)])
    return t0 + seconds


def test_instruments_are_consistent():
    for name, (pegs, tunings, labels) in INSTRUMENTS.items():
        left, right, neck = pegs
        for tuning, notes in tunings.items():
            assert len(notes) == left + right + neck, (name, tuning)
            assert all(20 <= m <= 80 for m in notes)
        if labels:
            assert all(len(labels) == len(n) for n in tunings.values())


def test_unknown_settings_fall_back_to_defaults():
    t = make_tuner(instrument="Guitare classique", mode="manuel")
    assert t.instrument == "Electric guitar" and t.mode == "auto"
    assert t.tuning == "Standard" and t.notes == [40, 45, 50, 55, 59, 64]
    assert [t.label(s) for s in range(6)] == ["6", "5", "4", "3", "2", "1"]


@pytest.mark.parametrize(("string", "cents"), [(0, 20), (2, -15), (5, 8)])
def test_auto_mode_finds_string_and_cents(string, cents):
    t = make_tuner()
    midi = t.notes[string]
    now = feed_note(t, midi, cents)
    t.update(now, 0.016)
    assert t.has_pitch and t.string == string
    assert t.cents == pytest.approx(cents, abs=6)


def test_string_is_validated_after_holding_in_tune():
    t = make_tuner(mode="guided")
    now = 0.0
    sig = pluck(45, 44100, dur=2.5, seed=4) * 0.3  # A string, in tune
    step = 2048
    t.target = 1
    for k in range(0, len(sig), step):
        t.feed([(sig[k : k + step], k / 44100)])
        now = (k + step) / 44100
        t.update(now, step / 44100)
    assert t.tuned[1] and not t.tuned[0]
    assert t.target != 1  # guided mode moved on to another string
    assert now > HOLD


def test_a4_reference_shifts_the_target():
    t = make_tuner()
    t.change_a4(+2)  # A4 = 442 Hz
    assert t.a4 == 442 and t.a4_offset() == pytest.approx(12 * np.log2(442 / 440))
    now = feed_note(t, 55, 100 * t.a4_offset())  # a G3 tuned relative to A4 = 442 Hz
    t.update(now, 0.016)
    assert abs(t.cents) < 6
    for _ in range(100):
        t.change_a4(+1)
    assert t.a4 == 466


def test_cycling_instruments_tunings_and_modes():
    t = make_tuner()
    seen = set()
    for _ in range(len(INSTRUMENTS)):
        t.change_instrument(1)
        seen.add(t.instrument)
        assert len(t.tuned) == t.n
        t.change_tuning(1)
        assert t.tuning in INSTRUMENTS[t.instrument][1]
    assert seen == set(INSTRUMENTS)
    for mode, _, _ in MODES:
        t.set_mode(mode)
        assert t.mode == mode
    t.set_mode("auto")
    t.select(2)  # choosing a string switches to manual
    assert t.mode == "manual" and t.target == 2 and t.active_string() == 2


def test_keyboard_shortcuts():
    pygame.init()
    t = make_tuner()
    assert t.handle_key(pygame.K_ESCAPE) == "menu"
    t.handle_key(pygame.K_1)
    assert t.mode == "manual" and t.target == 5  # key 1 = 1st (highest) string
    t.handle_key(pygame.K_a)
    assert t.mode == "guided"
    t.handle_key(pygame.K_i)
    assert t.instrument != "Electric guitar"
    t.handle_key(pygame.K_UP)
    assert t.a4 == 441


def test_demo_tunes_closer_and_closer():
    t = make_tuner()
    src = SynthSource(audible=False)
    t.app.source = src
    t._demo(src.t0)
    first = abs(t.demo_offsets[t.target])
    t._demo(src.t0 + 2.0)
    assert t.mode == "guided"
    assert abs(t.demo_offsets[t.target]) < first


def test_cents_color():
    assert cents_color(1) != cents_color(10) != cents_color(40)
