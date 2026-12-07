"""Full sessions in simulated time (no window) with an imperfect virtual guitarist.

Ported from the original ``tests/test_session.py`` script: correct notes must be rewarded and
wrong / missed notes penalised. The strumming simulation existed but was never run; it is now
checked too.
"""

from __future__ import annotations

import collections

import pytest

from guitar_trainer.audio import Analyzer, SynthSource
from guitar_trainer.game import Session


def simulate(db, mode, bpm, level, skill, minutes=0.5):
    src = SynthSource(skill=skill, audible=False)
    an = Analyzer(src.sr)
    settings = {"mode": mode, "bpm": bpm, "level": level, "auto_level": False, "beats_per_chord": 1,
                "duration": minutes}  # fmt: skip
    now = src.t0
    sess = Session(db, an, settings, now, demo_source=src, seed=0)
    judged = {}
    while not sess.finished and now < src.t0 + minutes * 60 + 15:
        now += 0.016
        an.feed(src.read(now))
        sess.update(now)
        for e in sess.events:
            if e.result:
                judged[id(e)] = e
    return sess, src, list(judged.values())


@pytest.mark.parametrize(
    ("mode", "bpm", "level"), [("chords", 70, 2), ("arpeggios", 90, 3), ("arpeggios", 120, 6)]
)
def test_mistakes_are_penalised_and_good_notes_rewarded(db, mode, bpm, level):
    sess, src, judged = simulate(db, mode, bpm, level, skill=0.3)
    assert sess.finished
    played = {round(t, 3): kind for t, kind in src.log}
    table = collections.defaultdict(collections.Counter)
    for e in judged:
        table[played.get(round(e.t, 3), "?")][e.result.grade] += 1
    good = table["correct"]
    bad = table["wrong"] + table["missed"]
    assert sum(good.values()) > 20 and sum(bad.values()) > 0
    good_rate = (good["PERFECT"] + good["GREAT"] + good["GOOD"]) / sum(good.values())
    bad_rate = (bad["MISS"] + bad["OK"]) / sum(bad.values())
    assert good_rate > 0.85, dict(table)
    assert bad_rate > 0.8, dict(table)
    assert 0 < sess.accuracy() < 1 and sess.score > 0 and sess.max_combo > 0


def test_strumming_direction_is_tracked(db):
    sess, src, judged = simulate(db, "rhythm", 80, 3, skill=0.6)
    assert sess.finished and judged
    conf = collections.Counter()
    for e in judged:
        j = e.result
        played = src.dir_log.get(e.t)
        if j.dir_state is None or played is None:
            conf["not judged"] += 1
        elif j.dir_state == "?":
            conf["unsure"] += 1
        else:
            conf["right" if j.dir_detected == played else "wrong"] += 1
    sure = conf["right"] + conf["wrong"]
    assert sure >= 10, dict(conf)
    assert conf["right"] / sure >= 0.8, dict(conf)
    assert sum(sess.dir_stats.values()) == sum(v for k, v in conf.items() if k != "not judged")
    grades = collections.Counter(e.result.grade for e in judged)
    assert grades["PERFECT"] + grades["GREAT"] + grades["GOOD"] > grades["MISS"]


def test_auto_level_up_with_a_good_player(db):
    src = SynthSource(skill=1.0, audible=False)
    an = Analyzer(src.sr)
    settings = {
        "mode": "chords",
        "bpm": 120,
        "level": 1,
        "auto_level": True,
        "beats_per_chord": 1,
        "duration": 1,
    }
    now = src.t0
    sess = Session(db, an, settings, now, demo_source=src, seed=0)
    while not sess.finished and now < src.t0 + 75:
        now += 0.016
        an.feed(src.read(now))
        sess.update(now)
    assert sess.level >= 2
