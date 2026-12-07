"""Strum direction: patterns, classifier, and recognition on realistic synthetic strums.

The synthetic part is ported from the original ``tests/test_strum.py`` script (which printed
results without asserting anything); thresholds sit comfortably below the measured values.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from guitar_trainer.audio import Analyzer, pluck
from guitar_trainer.music import TUNING
from guitar_trainer.strum import (
    CHORD_LEVEL,
    FEATURE_NAMES,
    RHYTHM_LEVEL_NAMES,
    RHYTHM_PATTERNS,
    StrumModel,
    pattern_for_level,
    sigmoid,
    slot_direction,
    strum_features,
)

SR = 44100
CHORDS = ["C", "G", "D", "Am", "Em", "E", "A", "Dm", "F", "Bm", "G7", "Cadd9"]


def notes_of(chord):
    return [(s, TUNING[s] + f) for s, f in enumerate(chord.frets) if f >= 0]


def render(seq, chords, gap, rng):
    """seq of 'D'/'U' (a re-plucked string stops its previous note, the others keep ringing)."""
    out = np.random.default_rng(rng.randrange(999)).normal(0, 0.0008, int((len(seq) * gap + 2) * SR))
    voices = {}
    times = []
    for k, (d, ch) in enumerate(zip(seq, chords)):
        t = 0.3 + k * gap + rng.gauss(0, 0.008)
        times.append(t)
        notes = notes_of(ch)
        if d == "U":
            notes = list(reversed(notes if rng.random() < 0.35 else notes[-4:]))
        spread = rng.uniform(0.003, 0.009)
        amp = rng.uniform(0.14, 0.24) * (0.8 if d == "U" else 1.0)
        for i, (s, m) in enumerate(notes):
            n0 = int((t + i * spread) * SR)
            if s in voices:
                a, sig = voices[s]
                if n0 - a < len(sig):
                    out[n0 : a + len(sig)] -= sig[n0 - a :]
            sig = pluck(m, SR, seed=rng.randrange(9999), bright=rng.uniform(0.4, 0.8)) * amp
            sig = sig[: len(out) - n0]
            out[n0 : n0 + len(sig)] += sig
            voices[s] = (n0, sig)
    return out.astype(np.float32), times


def features(sig, times, chords):
    an = Analyzer(SR)
    for i in range(0, len(sig), 256):
        an.feed([(sig[i : i + 256], i / SR)])
    out = []
    for t, ch in zip(times, chords):
        o = min(an.onsets, key=lambda o: abs(o.t - t))
        out.append(an.strum_features(o, notes_of(ch)) if abs(o.t - t) < 0.05 and o.ready else None)
    return out


def evaluate(model, feats, seq):
    ok = bad = unsure = 0
    for f, d in zip(feats, seq):
        p = model.p_down(f)
        if p is None or 0.35 < p < 0.65:
            unsure += 1
        elif (p >= 0.5) == (d == "D"):
            ok += 1
        else:
            bad += 1
    return ok, bad, unsure


@pytest.fixture(scope="module")
def calibration(db):
    """Calibration as in the app: alternating down/up eighths at 70 BPM, 16 strums on Em then C."""
    rng = random.Random(5)
    downs, ups = [], []
    for name in ("Em", "C"):
        seq = "DU" * 8
        chords = [db[name]] * len(seq)
        sig, times = render(seq, chords, 60 / 70 / 2, rng)
        for f, d in zip(features(sig, times, chords), seq):
            if f is not None:
                (downs if d == "D" else ups).append(f)
    return StrumModel.fit(downs, ups), downs, ups, rng


def test_calibration_collects_features(calibration):
    model, downs, ups, _ = calibration
    assert len(downs) >= 12 and len(ups) >= 12
    assert all(len(f) == len(FEATURE_NAMES) for f in downs + ups)
    assert model.calibrated and 0.5 <= model.accuracy <= 1.0
    # downstrokes start on the low strings: the "low string" feature separates the classes
    assert model.mu_d[2] > model.mu_u[2]


def test_direction_recognition_when_confident(calibration, db):
    model, _, _, rng = calibration
    seq = "".join(rng.choice("DU") for _ in range(96))
    chords = [db[CHORDS[k // 8 % len(CHORDS)]] for k in range(len(seq))]
    sig, times = render(seq, chords, 60 / 90 / 2, rng)
    feats = features(sig, times, chords)
    for m in (model, StrumModel()):
        ok, bad, _ = evaluate(m, feats, seq)
        assert ok + bad >= 10
        assert ok / (ok + bad) >= 0.85
    ok_cal, bad_cal, _ = evaluate(model, feats, seq)
    ok_def, bad_def, _ = evaluate(StrumModel(), feats, seq)
    assert ok_cal + bad_cal >= ok_def + bad_def  # calibration makes the model more decisive


def test_strum_features_rejects_short_or_thin_input():
    x = np.zeros(1000)
    assert strum_features(x, SR, 500, [(0, 40), (1, 45), (2, 50)]) is None
    assert strum_features(np.zeros(SR // 4), SR, 3000, [(0, 40), (1, 45)]) is None
    assert strum_features(np.zeros(SR // 4), SR, 3000, [(0, 40), (1, 45), (2, 50)]) is None  # silence


def test_model_round_trip_and_probabilities():
    m = StrumModel()
    assert not m.calibrated and m.p_down(None) is None
    assert m.p_down(m.mu_d) > 0.5 > m.p_down(m.mu_u)
    m2 = StrumModel(m.to_dict())
    assert np.allclose(m2.mu_d, m.mu_d) and m2.to_dict() == m.to_dict()


def test_fit_on_separable_data():
    rng = np.random.default_rng(0)
    downs = rng.normal([2, 5, 0, 10], 0.5, (10, 4))
    ups = rng.normal([-2, -5, -1, 0], 0.5, (10, 4))
    m = StrumModel.fit(downs, ups)
    assert m.accuracy == 1.0
    assert m.p_down([2, 5, 0, 10]) > 0.99 and m.p_down([-2, -5, -1, 0]) < 0.01


def test_sigmoid_is_bounded():
    assert sigmoid(0) == 0.5
    assert sigmoid(1e9) == pytest.approx(1.0) and sigmoid(-1e9) == pytest.approx(0.0)


def test_rhythm_patterns_are_well_formed():
    for level, name, pat in RHYTHM_PATTERNS:
        assert level in RHYTHM_LEVEL_NAMES and level in CHORD_LEVEL and name
        assert len(pat) in (8, 16) and set(pat) <= set("DU-")
        if name == "Reggae skank":
            continue  # the skank is taught as an upstroke on the off-beat, against the 16th-note motion
        for k, c in enumerate(pat):
            # D on even slots, U on odd ones: the hand keeps its down/up motion
            if c != "-":
                assert slot_direction(pat, k) == c
                assert c == ("D" if k % 2 == 0 else "U"), (name, k)


def test_slot_direction_for_air_strums():
    assert [slot_direction("D---", k) for k in range(4)] == ["D", "U", "D", "U"]


@pytest.mark.parametrize("level", range(1, 7))
def test_rhythm_pattern_for_level(level):
    rng = random.Random(level)
    for _ in range(20):
        p = pattern_for_level(level, rng)
        assert p[0] <= level
