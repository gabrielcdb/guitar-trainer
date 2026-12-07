"""Audio sources: the microphone wrapper (with the fake sounddevice) and the virtual guitarist."""

import numpy as np
import pytest

from guitar_trainer.audio import DEMO_SOURCE_NAME, Analyzer, MicSource, SynthSource, guide_sound, mix_to_sound


def test_list_devices_keeps_inputs_of_the_default_host_api():
    assert MicSource.list_devices() == [(0, "Fake USB mic")]


def test_list_devices_without_portaudio(monkeypatch, fake_sounddevice):
    def boom(*a, **k):
        raise OSError("PortAudio library not found")

    monkeypatch.setattr(fake_sounddevice, "query_devices", boom)
    assert MicSource.list_devices() == []


def test_mic_source_delivers_timestamped_blocks():
    from tests.conftest import FakeInputStream

    mic = MicSource()
    stream = FakeInputStream.instances[-1]
    assert mic.name == "Fake USB mic" and mic.sr == 44100 and stream.started
    stream.feed(np.ones(1000, np.float32) * 0.1)
    blocks = mic.read(0.0)
    assert sum(len(b) for b, _ in blocks) == 1000
    assert len(blocks) == 4 and all(b.dtype == np.float32 for b, _ in blocks)
    times = [t for _, t in blocks]
    assert times == sorted(times)
    assert mic.read(0.0) == []  # the queue is drained
    mic.close()
    assert stream.closed


def test_mic_signal_reaches_the_analyzer():
    from guitar_trainer.audio import pluck
    from tests.conftest import FakeInputStream

    mic = MicSource()
    stream = FakeInputStream.instances[-1]
    sig = np.concatenate([np.zeros(2205, np.float32), pluck(57, 44100, dur=0.4, seed=3) * 0.3])
    stream.feed(sig)
    an = Analyzer(mic.sr)
    an.feed(mic.read(0.0))
    onsets = [o for o in an.onsets if o.ready]
    assert len(onsets) == 1 and onsets[0].pitch == pytest.approx(57, abs=0.25)


def test_synth_source_plays_scheduled_notes():
    src = SynthSource(skill=1.0, audible=False)
    assert src.name == DEMO_SOURCE_NAME
    t = src.t0 + 0.2
    src.schedule(t, [(1, 45), (2, 52)], strum=0.01)
    assert src.log and src.log[0][0] == t
    blocks = src.read(src.t0 + 0.6)
    ((sig, t_first),) = blocks
    assert t_first == pytest.approx(src.t0)
    assert len(sig) == pytest.approx(0.6 * 44100, abs=1)
    assert np.abs(sig[: int(0.15 * 44100)]).max() < 0.01  # silence before the strum
    assert np.abs(sig[int(0.25 * 44100) :]).max() > 0.1
    assert src.read(src.t0 + 0.6) == []  # nothing new


def test_synth_source_upstroke_direction_is_logged():
    src = SynthSource(skill=1.0, audible=False, seed=3)
    notes = [(s, 40 + 5 * s) for s in range(6)]
    for k in range(20):
        src.schedule(src.t0 + k * 0.3, notes, direction="U" if k % 2 else "D")
    assert set(src.dir_log.values()) <= {"D", "U"} and len(src.dir_log) >= 15


def test_clumsy_guitarist_makes_mistakes():
    src = SynthSource(skill=0.0, audible=False, seed=2)
    for k in range(200):
        src.schedule(src.t0 + k * 0.1, [(0, 40)])
    kinds = {k for _, k in src.log}
    assert kinds == {"correct", "wrong", "missed"}


def test_sounds_need_an_initialised_mixer():
    import pygame

    pygame.mixer.quit()
    assert mix_to_sound([(0.0, np.zeros(100, np.float32))], 44100) is None
    assert guide_sound([60]) is None
