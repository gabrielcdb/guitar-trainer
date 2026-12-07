from __future__ import annotations

import numpy as np
import pytest

from guitar_trainer.audio import Analyzer, Onset, harmonic_template
from guitar_trainer.game import (
    COMBO_GRADES,
    COUNT_IN_BEATS,
    GRADES,
    MODES,
    Judgment,
    Session,
    grade_of,
    stars_of,
)

SETTINGS = {"mode": "chords", "bpm": 60, "level": 1, "auto_level": False, "beats_per_chord": 1, "duration": 1}


def make_session(db, now=100.0, **overrides):
    return Session(db, Analyzer(44100), dict(SETTINGS, **overrides), now, seed=1)


def test_grade_thresholds():
    assert [grade_of(x) for x in (1.0, 0.88, 0.8, 0.6, 0.4, 0.1, 0.0)] == [
        "PERFECT", "PERFECT", "GREAT", "GOOD", "OK", "MISS", "MISS",
    ]  # fmt: skip
    assert [g for g, _, _ in GRADES][-1] == "MISS"
    assert "MISS" not in COMBO_GRADES and "OK" not in COMBO_GRADES


def test_stars():
    assert stars_of(0.0) == 0
    assert stars_of(0.5) == 2
    assert stars_of(0.85) == 5
    assert stars_of(0.95) == 6


@pytest.mark.parametrize("mode", list(MODES))
def test_session_generates_events_in_every_mode(db, mode):
    s = make_session(db, mode=mode, level=3)
    assert s.events and s.t_start == pytest.approx(100.0 + 0.6 + COUNT_IN_BEATS)
    times = [e.t for e in s.events]
    assert times == sorted(times)
    assert s.events[-1].t >= 100.0 + 9 * s.spb - 4  # filled up to the horizon
    kinds = {e.kind for e in s.events}
    assert kinds == {"chords": {"chord"}, "arpeggios": {"note"}, "rhythm": {"strum"}}[mode]
    assert s.level_name()
    if mode == "rhythm":
        assert all(e.direction in ("D", "U") for e in s.events)
    if mode == "arpeggios":
        assert all(e.chord.frets[e.string] == e.fret for e in s.events)


def test_unknown_mode_is_rejected(db):
    with pytest.raises(ValueError):
        make_session(db, mode="Accords")


def test_events_stop_at_the_end_of_the_session(db):
    s = make_session(db, duration=1)
    for t in np.arange(100.0, 200.0, 1.0):
        s.ensure_events(t)
    assert s.events[-1].t < s.end_time()


def test_nothing_heard_is_a_miss_and_breaks_the_combo(db):
    s = make_session(db)
    s.combo = 12
    first = s.events[0]
    s.update(first.t + first.judge_w + 0.1)
    assert first.result is not None and first.result.grade == "MISS"
    assert first.result.detected == "nothing heard"
    assert s.combo == 0 and s.score == 0
    assert any("Combo lost" in m[0] for m in s.messages)


def _ready_onset(t, chroma):
    o = Onset(t, 50.0)
    o.ready = True
    o.chroma = chroma
    return o


def test_right_chord_on_time_scores_perfect(db):
    s = make_session(db)
    e = s.events[0]
    s.an.onsets.append(_ready_onset(e.t + 0.01, harmonic_template(e.chord.midis)))
    s.update(e.t + 0.05)
    j = e.result
    assert j.grade == "PERFECT" and j.detected == e.chord.name and j.sim == pytest.approx(1.0)
    assert s.combo == 1 and s.score == 100 and s.multiplier() == 1


def test_wrong_chord_is_penalised(db):
    s = make_session(db)
    e = s.events[0]
    other = next(c for n, c in db.chords.items() if c.suffix == "" and c.root != e.chord.root
                 and (c.root - e.chord.root) % 12 in (1, 6))  # fmt: skip
    s.an.onsets.append(_ready_onset(e.t, harmonic_template(other.midis)))
    s.update(e.t + 0.05)
    assert e.result.grade in ("MISS", "OK")


def test_late_onset_lowers_timing(db):
    s = make_session(db)
    e = s.events[0]
    s.an.onsets.append(_ready_onset(e.t + 0.9 * e.judge_w, harmonic_template(e.chord.midis)))
    s.update(e.t + e.judge_w)
    assert e.result.timing < 1.0 and e.result.dt > 0


def test_unready_onset_waits(db):
    s = make_session(db)
    e = s.events[0]
    o = _ready_onset(e.t, harmonic_template(e.chord.midis))
    o.ready = False
    s.an.onsets.append(o)
    s.update(e.t + 0.05)
    assert e.result is None


def test_combo_multiplier_and_messages(db):
    s = make_session(db)
    for _ in range(25):
        s._apply(s.events[0], Judgment("PERFECT", 1.0, 1.0, 1.0, 0.0, "C", "C"), 101.0)
    assert s.combo == 25 and s.max_combo == 25 and s.multiplier() == 3
    assert [m[0] for m in s.messages] == ["COMBO x10!", "COMBO x20!"]
    s.combo = 100
    assert s.multiplier() == 4


def test_pause_and_resume_shift_the_schedule(db):
    s = make_session(db)
    t0 = [e.t for e in s.events]
    s.pause(101.0)
    s.update(500.0)  # nothing is judged while paused
    assert all(e.result is None for e in s.events)
    s.resume(111.0)
    shift = 10.0 + 2 * s.spb
    assert [e.t for e in s.events] == pytest.approx([t + shift for t in t0])
    assert s.paused_at is None
    s.resume(120.0)  # resuming twice is harmless


def test_auto_level_up(db):
    s = make_session(db, auto_level=True)
    now = 100.0
    for _ in range(30):
        now += 2.0
        s._apply(s.events[0], Judgment("PERFECT", 0.95, 0.95, 1.0, 0.0, "C", "C"), now)
    assert s.level == 2
    assert any(m[0].startswith("LEVEL 2") for m in s.messages)


def test_session_finishes_after_the_end(db):
    s = make_session(db, duration=1)
    now = 100.0
    while not s.finished and now < 200:
        now += 0.5
        s.update(now)
    assert s.finished
    assert sum(s.counts.values()) == len(s.totals) > 0
    assert s.accuracy() == 0.0  # nobody played
    assert s.star_progress(now) == 0.0


def test_current_and_expected_events(db):
    s = make_session(db)
    cur, upcoming = s.current_chord_event(100.0)
    assert cur is None and upcoming
    e = s.events[0]
    assert s.expected_now(e.t) is e
    cur, _ = s.current_chord_event(e.t)
    assert cur is e
    assert s.phrase_at(e.t) == e.phrase


def test_recognize_prefers_expected_chord(db):
    s = make_session(db)
    chroma = harmonic_template(db["C"].midis)
    assert s.recognize(chroma)[0] == "C"
    name, sim = s.recognize(harmonic_template(db["Am"].midis), expected="Am")
    assert name == "Am" and sim == pytest.approx(1.0)
