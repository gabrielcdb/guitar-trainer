"""Shared test setup: headless SDL, isolated settings folder and a fake ``sounddevice`` module.

The fake microphone means the default suite never touches real audio hardware (and works on CI
machines without PortAudio). Tests marked ``hardware`` opt out and use the real library.
"""

from __future__ import annotations

import os
import sys
import types
from typing import ClassVar

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

SR = 44100


class FakeInputStream:
    """Minimal stand-in for sounddevice.InputStream: tests push audio with ``feed``."""

    instances: ClassVar[list[FakeInputStream]] = []

    def __init__(self, device=None, channels=1, samplerate=SR, blocksize=256, dtype="float32",
                 latency="low", callback=None):  # fmt: skip
        self.device, self.samplerate, self.blocksize = device, samplerate, blocksize
        self.callback = callback
        self.latency = 0.01
        self.started = self.closed = False
        FakeInputStream.instances.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True

    def feed(self, samples: np.ndarray) -> None:
        """Deliver samples to the callback in blocks, like the audio thread would.

        All blocks are delivered at once, so each one reports the capture lag it would have had
        in real time (the stream API only trusts lags below 0.5 s: keep feeds shorter than that).
        """
        for k in range(0, len(samples), self.blocksize):
            block = samples[k : k + self.blocksize].astype(np.float32)[:, None]
            lag = (len(samples) - k) / self.samplerate
            info = types.SimpleNamespace(inputBufferAdcTime=1.0, currentTime=1.0 + lag)
            self.callback(block, len(block), info, None)


DEVICES = [
    {"name": "Fake USB mic", "max_input_channels": 1, "hostapi": 0, "default_samplerate": SR},
    {"name": "Fake speakers", "max_input_channels": 0, "hostapi": 0, "default_samplerate": SR},
    {"name": "Fake mic (other API)", "max_input_channels": 2, "hostapi": 1, "default_samplerate": SR},
]


def _query_devices(device=None, kind=None):
    if device is None and kind is None:
        return DEVICES
    if device is None:
        return DEVICES[0]
    return DEVICES[device]


@pytest.fixture(autouse=True)
def fake_sounddevice(request, monkeypatch):
    if request.node.get_closest_marker("hardware"):
        yield None
        return
    mod = types.ModuleType("sounddevice")
    mod.query_devices = _query_devices
    mod.InputStream = FakeInputStream
    FakeInputStream.instances = []
    monkeypatch.setitem(sys.modules, "sounddevice", mod)
    yield mod


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Settings are written to a temporary folder, never to the real home directory."""
    home = tmp_path / "home"
    monkeypatch.setenv("GUITAR_TRAINER_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def english_notation():
    from guitar_trainer.music import set_french

    set_french(False)
    yield
    set_french(False)


@pytest.fixture(scope="session")
def db():
    from guitar_trainer.exercise import ChordDB

    return ChordDB()
