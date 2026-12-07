import json

from guitar_trainer.settings import (
    DEFAULT_INPUT,
    DEFAULTS,
    DEMO_INPUT,
    default_settings_path,
    load_settings,
    normalize,
    save_settings,
)


def test_defaults_when_no_file(isolated_home):
    s = load_settings()
    assert s == normalize({})
    assert s["mode"] == "chords" and s["input"] == DEFAULT_INPUT
    assert default_settings_path() == isolated_home / "settings.json"


def test_round_trip(tmp_path):
    p = tmp_path / "sub" / "s.json"
    s = load_settings(p)
    s.update(bpm=120, mode="rhythm", french=True, best={"rhythm": 5000})
    assert save_settings(s, p)
    assert load_settings(p) == s


def test_keep_input_is_saved_instead_of_demo(tmp_path):
    p = tmp_path / "s.json"
    s = dict(DEFAULTS, input=DEMO_INPUT)
    save_settings(s, p, keep_input="Fake USB mic")
    assert json.loads(p.read_text(encoding="utf-8"))["input"] == "Fake USB mic"
    assert s["input"] == DEMO_INPUT  # the in-memory settings are untouched


def test_corrupted_file_falls_back_to_defaults(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json", encoding="utf-8")
    assert load_settings(p) == normalize({})
    p.write_text("[1, 2, 3]", encoding="utf-8")
    assert load_settings(p) == normalize({})


def test_values_are_clamped_and_validated():
    s = normalize({"bpm": 999, "level": 0, "latency_ms": -1000, "beats_per_chord": 3, "duration": 7,
                   "mode": "karaoke", "sensitivity": "Ultra", "best": "oops", "metronome": 0})  # fmt: skip
    assert s["bpm"] == 200 and s["level"] == 1 and s["latency_ms"] == -200
    assert s["beats_per_chord"] == 1 and s["duration"] == 2
    assert s["mode"] == "chords" and s["sensitivity"] == "Medium"
    assert s["best"] == {} and s["metronome"] is False
    assert normalize({"bpm": "fast"})["bpm"] == 60


def test_legacy_french_settings_are_migrated(tmp_path):
    legacy = {
        "mode": "Arpèges", "bpm": 40, "level": 3, "beats_per_chord": 4, "auto_level": True,
        "duration": 2, "metronome": True, "input": "Micro par défaut", "sensitivity": "Haute",
        "latency_ms": 0, "best": {"Arpèges": 2352, "Accords": 8035}, "play_note": False,
        "french": False, "output": "Sortie par défaut", "tuner_mode": "manuel",
        "tuner_instrument": "Guitare classique",
    }  # fmt: skip
    p = tmp_path / "s.json"
    p.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    s = load_settings(p)
    assert s["mode"] == "arpeggios" and s["sensitivity"] == "High"
    assert s["input"] == DEFAULT_INPUT and s["output"] == "Default output"
    assert s["best"] == {"arpeggios": 2352, "chords": 8035}
    assert s["tuner_mode"] == "manual"
    assert normalize({"mode": "Accordeur"})["mode"] == "chords"


def test_unwritable_location_does_not_crash(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert save_settings(dict(DEFAULTS), blocker / "s.json") is False
