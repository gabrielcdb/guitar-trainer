import pytest

from guitar_trainer import music
from guitar_trainer.music import (
    CHORD_FORMULAS,
    check_voicing,
    chord_label,
    freq_to_midi,
    midi_name,
    midi_to_freq,
    note_label,
    parse_chord_name,
    set_french,
    string_label,
    voicing_midis,
)


def test_frequency_round_trip():
    assert midi_to_freq(69) == pytest.approx(440.0)
    assert midi_to_freq(40) == pytest.approx(82.4069, abs=1e-3)  # low E
    for m in (28, 40, 64, 88.5):
        assert freq_to_midi(midi_to_freq(m)) == pytest.approx(m)


def test_midi_name_english_and_french():
    assert midi_name(40) == "E2"
    assert midi_name(64.4) == "E4"
    assert midi_name(61) == "C#4"
    assert midi_name(69, fr=True) == "La4"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("C", (0, "")),
        ("A#m7b5", (10, "m7b5")),
        ("Bbm", (10, "m")),
        ("F#Maj7", (6, "Maj7")),
        ("Gsus4", (7, "sus4")),
    ],
)
def test_parse_chord_name(name, expected):
    assert parse_chord_name(name) == expected


@pytest.mark.parametrize("bad", ["", "H7", "x", "Cbm"])
def test_parse_chord_name_rejects_garbage(bad):
    with pytest.raises(ValueError):
        parse_chord_name(bad)


def test_voicing_midis_skips_muted_strings():
    assert voicing_midis([-1, 3, 2, 0, 1, 0]) == [48, 52, 55, 60, 64]  # open C


@pytest.mark.parametrize(
    ("name", "frets"),
    [
        ("C", [-1, 3, 2, 0, 1, 0]),
        ("Am", [-1, 0, 2, 2, 1, 0]),
        ("G7", [3, 2, 0, 0, 0, 1]),
        ("E", [0, 2, 2, 1, 0, 0]),
        ("Dsus2", [-1, -1, 0, 2, 3, 0]),
        ("A5", [-1, 0, 2, 2, -1, -1]),
    ],
)
def test_check_voicing_accepts_standard_shapes(name, frets):
    assert check_voicing(name, frets) == (True, "")


def test_check_voicing_detects_errors():
    ok, msg = check_voicing("C", [-1, 3, 2, 0, 0, 0])  # B instead of C on the B string
    assert not ok and "foreign" in msg
    ok, msg = check_voicing("Am", [-1, 0, 2, -1, -1, -1])  # A E only: no third
    assert not ok and "missing" in msg
    ok, msg = check_voicing("Cweird", [-1, 3, 2, 0, 1, 0])
    assert not ok and "unknown" in msg


def test_formulas_contain_root_or_tolerate():
    for suffix, (req, opt) in CHORD_FORMULAS.items():
        assert 0 in req, suffix
        assert not req & opt, suffix


def test_french_notation_switch():
    assert note_label(64) == "E4" and chord_label("A#m7") == "A#m7" and string_label(0) == "E"
    set_french(True)
    assert music.is_french()
    assert note_label(64) == "Mi4"
    assert chord_label("A#m7") == "La#m7"
    assert chord_label("not a chord") == "not a chord"
    assert string_label(0) == "Mi" and string_label(5) == "mi"
