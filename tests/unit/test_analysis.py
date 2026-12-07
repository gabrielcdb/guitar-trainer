"""Fourier analysis on synthetic (Karplus-Strong) strings: pitch, onsets, arpeggios, chords.

Ported from the original ``tests/test_analyse.py`` script, with the same thresholds.
"""

from __future__ import annotations

import zlib

import numpy as np
import pytest

from guitar_trainer.audio import Analyzer, harmonic_template, pluck
from guitar_trainer.music import TUNING, midi_name

SR = 44100


def render(events, dur, noise=0.0008, seed=0):
    """events: [(t, [midis], amplitude)] -> signal."""
    out = np.random.default_rng(seed).normal(0, noise, int(dur * SR)).astype(np.float32)
    for t, midis, amp in events:
        for i, m in enumerate(midis):
            sig = pluck(m, SR, seed=m + i) * amp
            n0 = int((t + 0.012 * i) * SR)
            k = min(len(sig), len(out) - n0)
            out[n0 : n0 + k] += sig[:k]
    return out


def analyse(sig):
    an = Analyzer(SR)
    blocks = [(sig[i : i + 256], i / SR) for i in range(0, len(sig), 256)]
    for k in range(0, len(blocks), 8):
        an.feed(blocks[k : k + 8])
    return an


def stable_seed(text: str) -> int:
    # the original used hash(name), which changes between runs (PYTHONHASHSEED)
    return zlib.crc32(text.encode()) % 1000


@pytest.mark.parametrize("string", range(6))
def test_isolated_notes_pitch_and_onset(string):
    for fret in (0, 1, 3, 5, 7, 12):
        m = TUNING[string] + fret
        an = analyse(render([(0.3, [m], 0.3)], 1.0, seed=m))
        ons = [o for o in an.onsets if o.ready]
        assert ons and ons[0].pitch is not None, f"{midi_name(m)} missed"
        o = ons[0]
        cents = (o.pitch - m) * 100
        assert abs(cents) <= 25, f"{midi_name(m)} -> {midi_name(o.pitch)} ({cents:+.0f}c)"
        assert abs(o.t - 0.3) <= 0.03, f"{midi_name(m)} onset off by {1000 * (o.t - 0.3):+.0f} ms"


def test_arpeggio_with_ringing_strings():
    """Ringing bass + successive high notes: the spectral difference must isolate each note."""
    seq = [45, 57, 60, 64, 60, 57, 52, 55, 59, 64]
    events = [(0.3 + 0.25 * i, [m], 0.3) for i, m in enumerate(seq)]
    an = analyse(render(events, 3.5))
    got = [(o.t, o.pitch) for o in an.onsets if o.ready]
    ok = 0
    for t, ms, _ in events:
        match = [p for ot, p in got if abs(ot - t) < 0.05]
        ok += bool(match and match[0] is not None and abs(match[0] - ms[0]) < 0.3)
    assert ok >= len(seq) - 1


def test_chords_are_closer_to_their_template_than_to_neighbours(db):
    names = ["C", "G", "D", "Am", "Em", "E", "A", "Dm", "F", "Bm", "G7", "Cadd9", "FMaj7", "B7", "A7"]
    templates = {n: harmonic_template(db[n].midis) for n in db.names()}
    sims = []
    for n in names:
        an = analyse(render([(0.3, db[n].midis, 0.22)], 1.0, seed=stable_seed(n)))
        ons = [o for o in an.onsets if o.ready]
        assert ons, f"{n}: no onset"
        sims.append(float(ons[0].chroma @ templates[n]))
    wrong = []
    for a, b in [("C", "Am"), ("G", "Em"), ("D", "Bm"), ("Am", "F"), ("E", "A"), ("C", "G")]:
        an = analyse(render([(0.3, db[a].midis, 0.22)], 1.0))
        ch = next(o for o in an.onsets if o.ready).chroma
        wrong.append(float(ch @ templates[b]))
    assert np.mean(sims) > 0.85
    assert min(sims) > max(wrong)


def test_silence_produces_no_onset():
    an = analyse(render([], 1.0))
    assert not an.onsets
    assert an.current() is not None and an.current().pitch is None
    assert an.recent_pitch() is None


def test_harmonic_template_is_unit_vector():
    t = harmonic_template([48, 52, 55])
    assert t.shape == (12,)
    assert np.linalg.norm(t) == pytest.approx(1.0)
    assert set(np.argsort(t)[-3:]) == {0, 4, 7}  # C, E, G dominate a C major triad
    assert not harmonic_template([]).any()


@pytest.mark.parametrize("midi", [40, 57, 69, 76.5])
def test_pluck_has_the_requested_frequency(midi):
    sig = pluck(midi, SR, dur=1.0, seed=1)
    assert sig.dtype == np.float32 and len(sig) == SR
    assert np.abs(sig).max() == pytest.approx(1.0, abs=1e-3)
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), 8 * SR))
    freqs = np.fft.rfftfreq(8 * SR, 1 / SR)
    f0 = 440 * 2 ** ((midi - 69) / 12)
    band = (freqs > f0 * 0.9) & (freqs < f0 * 1.1)
    peak = freqs[band][np.argmax(spec[band])]
    assert 1200 * np.log2(peak / f0) == pytest.approx(0, abs=5)  # within 5 cents


def test_detune_cents_shifts_pitch():
    an = analyse(
        np.concatenate([np.zeros(SR // 4, np.float32), pluck(57, SR, dur=1.0, detune_cents=30, seed=2) * 0.3])
    )
    o = next(o for o in an.onsets if o.ready)
    assert (o.pitch - 57) * 100 == pytest.approx(30, abs=10)


def test_sensitivity_and_range_settings():
    an = Analyzer(SR, "High")
    high_gate = an.gate_db
    an.set_sensitivity("Low")
    assert an.gate_db > high_gate
    an.set_sensitivity("nonsense")
    assert an.gate_db == Analyzer(SR).gate_db  # falls back to Medium
    an.set_range(20, 200)
    lo, hi = an.cand_range
    assert lo >= 19 and hi <= 100


def test_latency_offset_shifts_onset_times():
    sig = render([(0.3, [57], 0.3)], 1.0)
    an = Analyzer(SR)
    an.latency_offset = -0.05
    an.feed([(sig, 0.0)])
    o = next(o for o in an.onsets if o.ready)
    assert o.t == pytest.approx(0.25, abs=0.03)
