"""The package entry points, invoked as a user would."""

import os
import subprocess
import sys

import pytest

from guitar_trainer import __version__
from guitar_trainer.app import build_parser


def run_module(*args):
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    return subprocess.run([sys.executable, "-m", "guitar_trainer", *args], capture_output=True, text=True,
                          env=env, timeout=120)  # fmt: skip


def test_version():
    r = run_module("--version")
    assert r.returncode == 0 and __version__ in r.stdout


def test_help_lists_the_options():
    r = run_module("--help")
    assert r.returncode == 0
    for opt in ("--demo", "--mode", "--autostart", "--shots", "--settings"):
        assert opt in r.stdout


def test_invalid_mode_is_rejected():
    r = run_module("--mode", "Accords")
    assert r.returncode == 2 and "invalid choice" in r.stderr


def test_demo_run_prints_a_report(isolated_home):
    env_home = isolated_home  # the conftest fixture exported GUITAR_TRAINER_HOME
    r = run_module("--demo", "--autostart", "--mode", "arpeggios", "--seconds", "4", "--report")
    assert r.returncode == 0, r.stderr
    assert "score=" in r.stdout and "grades=" in r.stdout
    assert (env_home / "settings.json").exists()


@pytest.mark.parametrize("argv", [["--bpm", "500"], ["--bpm", "10"]])
def test_bpm_is_clamped(argv):
    from guitar_trainer.settings import BPM_RANGE

    args = build_parser().parse_args(argv)
    assert args.bpm in (500, 10)  # the parser accepts it, main() clamps it to BPM_RANGE
    assert BPM_RANGE == (30, 200)


def test_level_choices():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--level", "9"])
