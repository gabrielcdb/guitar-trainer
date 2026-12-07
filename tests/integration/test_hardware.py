"""Tests that need real audio hardware. Deselected by default: run with ``pytest -m hardware``."""

import time

import pytest

pytestmark = pytest.mark.hardware


def test_real_microphone_delivers_audio():
    sd = pytest.importorskip("sounddevice")
    try:
        sd.query_devices(kind="input")
    except Exception as exc:  # pragma: no cover - depends on the machine
        pytest.skip(f"no input device: {exc}")
    from guitar_trainer.audio import Analyzer, MicSource

    mic = MicSource()
    try:
        time.sleep(0.5)
        blocks = mic.read(time.perf_counter())
    finally:
        mic.close()
    assert sum(len(b) for b, _ in blocks) > 0.2 * mic.sr
    an = Analyzer(mic.sr)
    an.feed(blocks)
    assert an.current() is not None
