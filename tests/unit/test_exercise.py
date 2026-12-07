import itertools
import random

import pytest

from guitar_trainer.exercise import (
    ARP_PATTERNS,
    LEVELS,
    MAX_LEVEL,
    TEMPLATES,
    ChordDB,
    ProgressionGenerator,
    arpeggio_strings,
    keys_for_level,
    load_chord_data,
    move_cost,
    pattern_for_level,
)
from guitar_trainer.music import check_voicing


def test_bundled_chord_data_is_valid():
    raw = load_chord_data()
    assert len(raw) == 224
    for name, entry in raw.items():
        assert len(entry["frets"]) == 6, name
        assert all(-1 <= f <= 15 for f in entry["frets"]), name
        assert entry["source"] in {"chart", "corrected", "added"}, name
        assert "warning" not in entry, name
        assert check_voicing(name, entry["frets"])[0], name
        if "barre" in entry:
            b = entry["barre"]
            assert 0 <= b["from"] < b["to"] <= 5, name


def test_all_twelve_roots_have_major_and_minor(db):
    for root in ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"):
        assert root in db and root + "m" in db


def test_chord_properties(db):
    c = db["C"]
    assert c.root == 0 and c.suffix == ""
    assert c.is_open and c.barre is None
    assert c.bass_string() == 1  # C on the A string
    f = db["F"]
    assert not f.is_open
    assert f.difficulty > c.difficulty
    assert db["E"].bass_string() == 0
    assert "C" in repr(c)


def test_load_from_custom_path(tmp_path):
    p = tmp_path / "chords.json"
    p.write_text('{"C": {"frets": [-1, 3, 2, 0, 1, 0]}, "X": {"frets": [0,0,0,0,0,0], "warning": "bad"}}')
    small = ChordDB(p)
    assert small.names() == ["C"] and len(small) == 1


def test_move_cost(db):
    a, b = db["C"], db["Am"]
    assert move_cost(a, a) == 0
    assert move_cost(a, b) == pytest.approx(move_cost(b, a))
    assert move_cost(db["C"], db["F"]) > move_cost(db["C"], db["Am"])  # barre chord jump


@pytest.mark.parametrize("level", range(1, MAX_LEVEL + 1))
def test_level_pools_grow_and_respect_rules(db, level):
    _, suffixes, dmax, open_only, _ = LEVELS[level]
    pool = db.pool(level)
    assert len(pool) >= 6
    for c in pool.values():
        assert c.suffix in suffixes and c.difficulty <= dmax
        if open_only:
            assert c.is_open
    if level > 1:
        assert set(db.pool(level - 1)) <= set(pool)  # a level never removes chords


def test_keys_for_level():
    assert keys_for_level(1) == [0, 7, 2, 9, 4]
    assert len(keys_for_level(4)) == 8
    assert sorted(keys_for_level(6)) == list(range(12))


def test_templates_are_valid():
    from guitar_trainer.exercise import DEGREES

    for lvl, name, degrees in TEMPLATES:
        assert 1 <= lvl <= MAX_LEVEL and name
        assert all(d in DEGREES for d in degrees)


@pytest.mark.parametrize("level", range(1, MAX_LEVEL + 1))
def test_progressions_never_repeat_a_chord_back_to_back(db, level):
    gen = ProgressionGenerator(db, level, seed=level)
    pool = db.pool(level)
    prev = None
    for _ in range(25):
        phrase = gen.next_phrase(min_len=8)
        assert len(phrase) >= 8
        names = [c.name for c in phrase]
        assert all(n in pool for n in names)
        assert all(a != b for a, b in itertools.pairwise(names))
        if prev is not None:
            assert phrase[0].root != prev.root or len({c.root for c in phrase}) == 1
        prev = phrase[-1]
        assert gen.current_name


def test_generator_is_deterministic_with_seed(db):
    a = ProgressionGenerator(db, 3, seed=42)
    b = ProgressionGenerator(db, 3, seed=42)
    for _ in range(5):
        assert [c.name for c in a.next_phrase()] == [c.name for c in b.next_phrase()]


@pytest.mark.parametrize("level", range(1, MAX_LEVEL + 1))
def test_arpeggio_pattern_for_level(level):
    rng = random.Random(level)
    for _ in range(20):
        p = pattern_for_level(level, rng)
        assert p in ARP_PATTERNS and p[0] <= level


def test_arpeggio_strings_are_played_strings(db):
    for name in ("C", "G", "Am", "D", "F", "Bm", "E7", "Cadd9"):
        chord = db[name]
        for _, _, _, voices in ARP_PATTERNS:
            strings = arpeggio_strings(chord, voices)
            assert len(strings) == len(voices)
            assert all(chord.frets[s] >= 0 for s in strings), (name, strings)
            assert strings[0] == chord.bass_string()
