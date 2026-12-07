"""Audio capture and Fourier analysis.

Processing chain (every HOP samples, ~11 ms):
  - short window (1024)  -> RMS + spectral flux -> onset detection
  - long window (4096, FFT zero-padded to 16384) -> log-compressed spectrum
      -> resampled on a logarithmic grid (1/10 of a semitone)
      -> harmonic sum (h = 1..6) = fundamental pitch detection
      -> chroma (12 pitch classes) for chord recognition
At each onset the spectrum just before / just after is compared: the difference isolates the
note that was just plucked, even while previous strings keep ringing (arpeggios).
"""

from __future__ import annotations

import collections
import math
import random
import threading
import time

import numpy as np

HOP = 512
N_LONG = 4096
N_SHORT = 1024
NFFT = 16384
GRID_RES = 10  # grid cells per semitone
GRID_LO, GRID_HI = 18.0, 112.0  # grid in MIDI notes (F#0 .. E8: bass guitars included)
CAND_LO, CAND_HI = 36.0, 90.0  # candidate fundamentals (C2 .. F#6, low tunings included)
HARM_W = np.array([1.0, 0.8, 0.6, 0.45, 0.35, 0.25])
CHROMA_LO, CHROMA_HI = 40, 100  # semitones taken into account for the chroma

SENSITIVITY = {  # name -> (RMS gate in dBFS, spectral-flux floor for an onset)
    "Low": (-40.0, 14.0),
    "Medium": (-50.0, 9.0),
    "High": (-58.0, 6.0),
}
DEFAULT_SENSITIVITY = "Medium"


def harmonic_template(midis: list[int]) -> np.ndarray:
    """Expected chroma profile (unit vector) for a set of notes, including their harmonics."""
    t = np.zeros(12)
    for m in midis:
        for h, w in ((1, 1.0), (2, 0.7), (3, 0.45), (4, 0.35), (5, 0.2), (6, 0.15)):
            mm = m + 12 * math.log2(h)
            if mm <= CHROMA_HI + 0.5:
                t[int(round(mm)) % 12] += w
    n = np.linalg.norm(t)
    return t / n if n else t


# --------------------------------------------------------------------------- audio sources

Block = tuple[np.ndarray, float]  # (mono float32 samples, time of the first sample)


class MicSource:
    """Microphone input through sounddevice. Blocks are timestamped with time.perf_counter()."""

    def __init__(self, device: int | None = None):
        import sounddevice as sd

        info = sd.query_devices(device, "input")
        self.name = info["name"]
        self.sr = int(info["default_samplerate"])
        self.queue: collections.deque[Block] = collections.deque()
        self.stream = sd.InputStream(
            device=device,
            channels=1,
            samplerate=self.sr,
            blocksize=256,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )
        self.stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        now = time.perf_counter()
        lag = None
        try:
            if time_info.inputBufferAdcTime > 0:
                lag = time_info.currentTime - time_info.inputBufferAdcTime
        except Exception:
            pass
        if lag is None or not 0 <= lag < 0.5:
            lag = frames / self.sr + float(self.stream.latency)
        self.queue.append((indata[:, 0].copy(), now - lag))

    def read(self, now: float) -> list[Block]:
        out = []
        while self.queue:
            out.append(self.queue.popleft())
        return out

    def close(self) -> None:
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass

    @staticmethod
    def list_devices() -> list[tuple[int, str]]:
        """[(index, name)] of audio inputs (only one host API, to avoid duplicates)."""
        try:
            import sounddevice as sd

            devs = sd.query_devices()
            default_api = sd.query_devices(kind="input")["hostapi"]
        except Exception:  # no PortAudio library, no device...
            return []
        return [
            (i, d["name"])
            for i, d in enumerate(devs)
            if d["max_input_channels"] > 0 and d["hostapi"] == default_api
        ]


def pluck(
    midi: float,
    sr: int,
    dur: float = 2.6,
    detune_cents: float = 0.0,
    bright: float = 0.6,
    seed: int | None = None,
) -> np.ndarray:
    """Plucked string (Karplus-Strong), tuned to the exact frequency (to the cent)."""
    rng = np.random.default_rng(seed)
    f = 440.0 * 2 ** ((midi + detune_cents / 100 - 69) / 12)
    p = sr / f - 0.5  # the averaging filter adds half a sample of delay
    pi = int(p)
    n = int(dur * sr * pi / p) + pi
    decay = 0.001 ** (1.0 / (f * (3.5 if midi < 55 else 2.5)))
    y = np.zeros(n + 1)  # y[0] = dummy zero sample
    exc = rng.uniform(-1, 1, pi)
    for _ in range(int((1 - bright) * 4)):  # softened excitation
        exc = 0.5 * (exc + np.roll(exc, 1))
    y[1 : pi + 1] = exc
    for start in range(pi + 1, n + 1, pi):
        end = min(start + pi, n + 1)
        k = end - start
        y[start:end] = decay * 0.5 * (y[start - pi : start - pi + k] + y[start - pi - 1 : start - pi - 1 + k])
    # resample: integer period pi -> exact period p
    idx = np.arange(int(dur * sr)) * (pi / p)
    y = np.interp(idx, np.arange(n), y[1:])
    att = min(len(y), int(0.003 * sr))
    y[:att] *= np.linspace(0, 1, att)
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def mix_to_sound(mix: list[tuple[float, np.ndarray]], sr: int, gain: float = 0.8):
    """[(offset in s, signal)] -> pygame.mixer.Sound (None if sound output is unavailable)."""
    try:
        import pygame

        if not pygame.mixer.get_init():
            return None
        freq, _, ch = pygame.mixer.get_init()
        length = max(int(o * sr) + len(s) for o, s in mix)
        buf = np.zeros(length, np.float32)
        for o, s in mix:
            buf[int(o * sr) : int(o * sr) + len(s)] += s
        if freq != sr:
            buf = np.interp(np.arange(int(length * freq / sr)) * sr / freq, np.arange(length), buf).astype(
                np.float32
            )
        pcm = (np.clip(buf * gain, -1, 1) * 32767).astype(np.int16)
        if ch > 1:
            pcm = np.repeat(pcm[:, None], ch, axis=1)
        return pygame.sndarray.make_sound(np.ascontiguousarray(pcm))
    except Exception:
        return None


def guide_sound(midis: list[int], sr: int = 44100, strum: float = 0.015, detune_cents: float = 0.0, dur=1.6):
    """Reference sound: the expected note or chord, strummed from low to high."""
    amp = 0.35 if len(midis) == 1 else 0.7 / len(midis) ** 0.5
    mix = [
        (i * strum, pluck(m, sr, dur=dur, detune_cents=detune_cents, seed=m) * amp)
        for i, m in enumerate(midis)
    ]
    return mix_to_sound(mix, sr)


DEMO_SOURCE_NAME = "Demo (virtual guitarist)"


class SynthSource:
    """Demo source: a "virtual guitarist" plays the expected notes with a few mistakes
    (timing, intonation, wrong notes, missed notes) so the scoring can be shown without a guitar."""

    def __init__(self, sr: int = 44100, skill: float = 0.8, audible: bool = True, seed: int = 1):
        self.sr = sr
        self.name = DEMO_SOURCE_NAME
        self.t0 = time.perf_counter()
        self.n = 0
        self.skill = skill
        self.voices: list[list] = []  # [n_start, n_stop, signal, string]
        self.to_play: list[tuple[float, object]] = []  # [(t, pygame.Sound)]
        self.audible = audible
        self.rng = random.Random(seed)
        self.noise = np.random.default_rng(seed)
        self._cache: dict[tuple[float, int], np.ndarray] = {}
        self.log: list[tuple[float, str]] = []  # [(event time, "correct" / "wrong" / "missed")]
        self.dir_log: dict[float, str] = {}  # event time -> strum direction actually played

    def _note(self, midi: float, detune: float) -> np.ndarray:
        key = (midi, round(detune))
        if key not in self._cache:
            self._cache[key] = pluck(midi, self.sr, detune_cents=round(detune), seed=int(midi))
        return self._cache[key]

    def _add_voice(self, n0: int, sig: np.ndarray, string: int) -> None:
        for v in self.voices:  # a string only plays one note at a time
            if v[3] == string and v[0] < n0 < v[1]:
                v[1] = n0
        self.voices.append([n0, n0 + len(sig), sig, string])

    def pluck_now(self, t: float, string: int, midi: float, detune_cents: float) -> None:
        """Pluck a string with an exact detuning (tuner demo), without random mistakes."""
        sig = pluck(midi, self.sr, detune_cents=detune_cents, seed=int(midi)) * 0.35
        self._add_voice(int((t - self.t0) * self.sr), sig, string)
        if self.audible:
            self._queue_playback(t, [(0.0, sig)])

    def schedule(self, t: float, notes: list[tuple[int, int]], strum: float = 0.0, direction=None) -> None:
        """notes: [(string, midi)] played at time t (strum = delay between strings).
        direction "D" / "U": downstroke (low -> high) or upstroke (4 high strings, high -> low)."""
        r = self.rng
        t_event = t
        if r.random() > 0.97 + 0.03 * self.skill:
            self.log.append((t_event, "missed"))
            return
        t += r.gauss(0, 0.045 * (1.15 - self.skill))
        wrong = r.random() > 0.9 + 0.1 * self.skill
        self.log.append((t_event, "wrong" if wrong else "correct"))
        amp = 1.0
        if direction:
            if r.random() > 0.94 + 0.06 * self.skill:  # wrong direction
                direction = "U" if direction == "D" else "D"
            self.dir_log[t_event] = direction
            strum = r.uniform(0.008, 0.025)
            if direction == "U":
                notes = list(reversed(notes[-4:]))
                amp = 0.8
        mix = []
        for i, (s, m) in enumerate(notes):
            if wrong:
                m += r.choice([-2, -1, 1, 2])
            level = 0.22 if len(notes) > 1 else 0.35
            sig = self._note(m, r.gauss(0, 12 * (1.1 - self.skill))) * level * amp
            self._add_voice(int((t + i * strum - self.t0) * self.sr), sig, s)
            mix.append((i * strum, sig))
        if self.audible:
            self._queue_playback(t, mix)

    def _queue_playback(self, t: float, mix) -> None:
        snd = mix_to_sound(mix, self.sr)
        if snd is not None:
            self.to_play.append((t, snd))

    def read(self, now: float) -> list[Block]:
        target = int((now - self.t0) * self.sr)
        if target <= self.n:
            return []
        n0, n1 = self.n, target
        out = self.noise.normal(0, 0.0004, n1 - n0).astype(np.float32)
        alive = []
        for v in self.voices:
            a, b = max(v[0], n0), min(v[1], n1)
            if a < b:
                out[a - n0 : b - n0] += v[2][a - v[0] : b - v[0]]
            if v[1] > n1:
                alive.append(v)
        self.voices = alive
        self.n = n1
        # play the sounds that are due
        due = [p for p in self.to_play if p[0] <= now]
        self.to_play = [p for p in self.to_play if p[0] > now]
        for _, snd in due:
            snd.play()
        return [(out, self.t0 + n0 / self.sr)]

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- analysis


class Frame:
    __slots__ = ("L", "P", "chroma", "conf", "flux", "n", "pitch", "rms_db", "t")


class Onset:
    __slots__ = (
        "D",
        "L_after",
        "N",
        "P_after",
        "chroma",
        "conf",
        "n",
        "pitch",
        "raw",
        "raw_i0",
        "ready",
        "strength",
        "t",
        "used",
    )

    def __init__(self, t: float, strength: float):
        self.t, self.strength = t, strength
        self.n = None
        self.raw = None  # raw samples around the onset (for the strum direction)
        self.raw_i0 = 0
        self.ready = self.used = False
        self.pitch = None
        self.conf = 0.0


class Analyzer:
    def __init__(self, sr: int, sensitivity: str = DEFAULT_SENSITIVITY, n_long: int = N_LONG):
        """n_long: pitch analysis window (longer = more accurate in the bass, less responsive)."""
        self.sr = sr
        self.n_long = n_long
        self.nfft = 4 * n_long
        self.set_sensitivity(sensitivity)
        self.w_long = np.hanning(self.n_long).astype(np.float32)
        self.w_short = np.hanning(N_SHORT).astype(np.float32)
        self.freqs = np.fft.rfftfreq(self.nfft, 1 / sr)
        self.nb = int(np.searchsorted(self.freqs, 440 * 2 ** ((GRID_HI + 1 - 69) / 12)))
        self.ref_long = self.n_long / 4 * 1e-3  # amplitude 0.001 -> log1p(1)
        sf = np.fft.rfftfreq(N_SHORT, 1 / sr)
        # up to 8 kHz: includes the pick noise
        self.s_lo, self.s_hi = int(np.searchsorted(sf, 60)), int(np.searchsorted(sf, 8000))
        self.ref_short = N_SHORT / 4 * 2e-3
        # logarithmic grid
        self.grid_midi = np.arange(GRID_LO, GRID_HI + 1e-9, 1 / GRID_RES)
        self.grid_f = 440 * 2 ** ((self.grid_midi - 69) / 12)
        self.cand_range: tuple[float, float] | None = None
        self.set_range()
        self.h_off = [int(round(GRID_RES * 12 * math.log2(h))) for h in range(1, len(HARM_W) + 1)]
        semis = np.arange(CHROMA_LO, CHROMA_HI + 1)
        centers = ((semis - GRID_LO) * GRID_RES).astype(int)
        self.semi_idx = centers[:, None] + np.arange(-4, 5)[None, :]
        self.semi_pc = semis % 12
        # state
        self.buf = np.zeros(self.nfft, np.float32)
        self.n_total = 0
        self.n_proc = 0
        self.t0: float | None = None
        self.prev_Ls = None
        self.frames: collections.deque[Frame] = collections.deque(maxlen=int(4 * sr / HOP))
        self.flux_hist: collections.deque[float] = collections.deque(maxlen=int(0.6 * sr / HOP))
        self.onsets: collections.deque[Onset] = collections.deque(maxlen=64)
        self.last_onset_t = -1e9
        self.refractory = 0.07
        self.latency_offset = 0.0  # user setting (s)
        self.flux_scale = 1.0  # strumming mode lowers the threshold a bit (soft upstrokes)
        self.lock = threading.Lock()

    def set_range(self, lo: float = CAND_LO, hi: float = CAND_HI) -> None:
        """Range of fundamentals searched (the tuner widens it for bass, ukulele...)."""
        lo, hi = max(GRID_LO + 1, lo), min(CAND_HI + 10, hi)
        if self.cand_range == (lo, hi):
            return
        self.cand_range = (lo, hi)
        self.cand_lo = lo
        self.cand_idx = np.arange(int((lo - GRID_LO) * GRID_RES), int((hi - GRID_LO) * GRID_RES) + 1)

    def set_sensitivity(self, name: str) -> None:
        self.gate_db, self.flux_floor = SENSITIVITY.get(name, SENSITIVITY[DEFAULT_SENSITIVITY])

    # -- time
    def sample_time(self, n: int) -> float:
        return self.t0 + n / self.sr + self.latency_offset

    # -- input
    def feed(self, blocks: list[Block]) -> None:
        # after a display freeze (window being moved...), only analyse the last second
        backlog = sum(len(d) for d, _ in blocks)
        skip = max(0, backlog - self.sr)
        for data, t_first in blocks:
            est = t_first - self.n_total / self.sr
            # the callback can only be late: keep the minimum (with a slight allowed drift)
            self.t0 = est if self.t0 is None else min(self.t0 + 2e-5, est)
            for k in range(0, len(data), HOP):
                chunk = data[k : k + HOP]
                self.buf = np.concatenate((self.buf, chunk))[-self.nfft :]
                self.n_total += len(chunk)
                if skip > 0:
                    skip -= len(chunk)
                    self.n_proc = self.n_total
                    continue
                while self.n_total - self.n_proc >= HOP:
                    self.n_proc += HOP
                    back = self.n_total - self.n_proc
                    seg = self.buf[len(self.buf) - back - self.n_long : len(self.buf) - back]
                    self._process(seg, self.sample_time(self.n_proc), self.n_proc)
        self._finalize_onsets()

    # -- one frame
    def _process(self, seg: np.ndarray, t_end: float, n_end: int = 0) -> None:
        fr = Frame()
        fr.t = t_end
        fr.n = n_end
        short = seg[-N_SHORT:]
        fr.rms_db = 10 * math.log10(float(np.mean(short * short)) + 1e-12)
        ms = np.abs(np.fft.rfft(short * self.w_short))[self.s_lo : self.s_hi]
        Ls = np.log1p(ms / self.ref_short)
        fr.flux = 0.0 if self.prev_Ls is None else float(np.maximum(0, Ls - self.prev_Ls).sum())
        self.prev_Ls = Ls
        ml = np.abs(np.fft.rfft(seg * self.w_long, self.nfft))[: self.nb]
        fr.L = np.log1p(ml / self.ref_long).astype(np.float32)
        fr.P = np.interp(self.grid_f, self.freqs[: self.nb], fr.L).astype(np.float32)
        if fr.rms_db > self.gate_db - 6:
            fr.pitch, fr.conf = self.detect_pitch(fr.P, fr.L)
            fr.chroma = self.chroma(fr.P)
        else:
            fr.pitch, fr.conf, fr.chroma = None, 0.0, np.zeros(12)
        self.frames.append(fr)
        self._detect_onset()

    def _detect_onset(self) -> None:
        if len(self.frames) < 3:
            return
        f0, f1, f2 = self.frames[-3], self.frames[-2], self.frames[-1]
        hist = self.flux_hist
        med = float(np.median(hist)) if hist else 0.0
        hist.append(f2.flux)
        thr = max(2.0 * med, self.flux_floor * self.flux_scale)
        t = f1.t - N_SHORT / 2 / self.sr
        if (
            f1.flux > thr
            and f1.flux >= f0.flux
            and f1.flux >= f2.flux
            and max(f1.rms_db, f2.rms_db) > self.gate_db
            and t - self.last_onset_t > self.refractory
        ):
            o = Onset(t, f1.flux)
            o.n = f1.n - N_SHORT // 2
            self.onsets.append(o)
            self.last_onset_t = t

    def _finalize_onsets(self) -> None:
        if not self.frames:
            return
        t_last = self.frames[-1].t
        win = self.n_long / self.sr
        for o in self.onsets:
            if o.ready or t_last < o.t + max(win + 0.06, 0.15):
                continue
            # long windows starting just after the onset
            after = [f for f in self.frames if o.t - 0.01 <= f.t - win <= o.t + 0.05]
            before = [f for f in self.frames if f.t <= o.t - 0.005]
            if not after:
                o.ready = True
                continue
            o.P_after = np.mean([f.P for f in after], axis=0)
            o.L_after = np.mean([f.L for f in after], axis=0)
            P_before = before[-1].P if before else np.zeros_like(o.P_after)
            o.D = np.maximum(0, o.P_after - P_before)
            # novelty (what just appeared) + some presence (re-plucking a string that still rings)
            o.N = o.D + 0.35 * o.P_after
            o.pitch, o.conf = self.detect_pitch(o.N, o.L_after, support=o.P_after)
            o.chroma = self.chroma(o.P_after)
            self._keep_raw(o)
            o.ready = True

    def _keep_raw(self, o: Onset) -> None:
        """Keep the raw samples of the onset: the strum direction is computed at judgement time."""
        from .strum import POST, PRE

        if o.n is None:
            return
        buf_start = self.n_total - len(self.buf)
        a = o.n - int(PRE * self.sr) - buf_start
        b = o.n + int(POST * self.sr) - buf_start
        if a >= 0 and b <= len(self.buf):
            o.raw = self.buf[a:b].astype(np.float64)
            o.raw_i0 = int(PRE * self.sr)

    def strum_features(self, o: Onset, notes: list[tuple[int, int]]):
        from .strum import strum_features

        if o.raw is None:
            return None
        try:
            return strum_features(o.raw, self.sr, o.raw_i0, notes)
        except Exception:
            return None

    # -- pitch
    def harmonic_sum(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Pt = P.copy()
        for k in (1, 2):
            Pt[k:] = np.maximum(Pt[k:], P[:-k])
            Pt[:-k] = np.maximum(Pt[:-k], P[k:])
        S = np.zeros(len(self.cand_idx))
        for w, off in zip(HARM_W, self.h_off):
            idx = self.cand_idx + off
            ok = idx < len(P)
            S[ok] += w * Pt[idx[ok]]
        return S, Pt

    def detect_pitch(self, P, L=None, support=None) -> tuple[float | None, float]:
        """-> (fractional MIDI note, confidence 0..1) or (None, 0).
        support: spectrum on which the presence of the fundamental is checked (default P)."""
        S, Pt = self.harmonic_sum(P)
        Ps = Pt if support is None else self.harmonic_sum(support)[1]
        i = int(np.argmax(S))
        peak = float(Pt.max())
        if peak < 0.4 or S[i] <= 0:
            return None, 0.0
        # On a compressed spectrum a harmonic (2f, 3f...) gets almost the same sum as f: take the
        # lowest candidate whose sum is nearly maximal AND whose fundamental is actually present.
        for j in np.nonzero(0.72 * S[i] <= S)[0]:
            c = self.cand_idx[j]
            partials = [Ps[c + off] for off in self.h_off[:3] if c + off < len(Ps)]
            if Ps[c] >= 0.4 * max(partials) and Pt[c] >= 0.3 * Pt.max():
                lo = max(0, j - 2)
                i = lo + int(np.argmax(S[lo : j + 7]))  # centre of the peak, not its lower edge
                break
        c = self.cand_idx[i]
        midi = GRID_LO + c / GRID_RES
        if L is not None:
            midi = self._refine(midi, L, Pt, c)
        conf = float(S[i] / (HARM_W.sum() * peak + 1e-9))
        return midi, min(1.0, conf * 1.6)

    def _refine(self, midi: float, L, Pt, c: int) -> float:
        """Parabolic interpolation on the linear spectrum (strongest harmonic among 1..3)."""
        best = None
        for h in (1, 2, 3):
            cc = c + self.h_off[h - 1]
            if cc >= len(Pt):
                break
            if best is None or Pt[cc] > best[1] * 1.15:
                best = (h, Pt[cc])
        h = best[0]
        f = 440 * 2 ** ((midi - 69) / 12) * h
        df = self.freqs[1]
        lo, hi = int(f * 0.975 / df), int(f * 1.025 / df) + 1
        if hi + 1 >= len(L) or lo < 1:
            return midi
        k = lo + int(np.argmax(L[lo:hi]))
        a, b, g = math.log(L[k - 1] + 1e-9), math.log(L[k] + 1e-9), math.log(L[k + 1] + 1e-9)
        den = a - 2 * b + g
        delta = 0.5 * (a - g) / den if den < 0 else 0.0
        fr = (k + max(-0.5, min(0.5, delta))) * df / h
        m2 = 69 + 12 * math.log2(fr / 440)
        return m2 if abs(m2 - midi) < 0.6 else midi

    def measure_at(self, L, midi: float) -> float:
        """Precise pitch measured around an expected note (for the "+/- cents" display)."""
        P = np.interp(self.grid_f, self.freqs[: self.nb], L)
        _, Pt = self.harmonic_sum(P)
        c = int(round((midi - GRID_LO) * GRID_RES))
        return self._refine(midi, L, Pt, c)

    def salience(self, P, midi: float) -> float:
        """Harmonic sum of the target note relative to the maximum (0..1)."""
        S, _ = self.harmonic_sum(P)
        i = int(round((midi - self.cand_lo) * GRID_RES))
        if not 0 <= i < len(S) or S.max() <= 0:
            return 0.0
        return float(S[max(0, i - 3) : i + 4].max() / S.max())

    # -- chords
    def chroma(self, P) -> np.ndarray:
        E = P[self.semi_idx].max(axis=1)
        peak = (np.roll(E, 1) <= E) & (np.roll(E, -1) <= E)
        E = np.where(peak, E, 0.0)
        E = np.maximum(0.0, E - 0.25 * E.max())
        ch = np.zeros(12)
        np.add.at(ch, self.semi_pc, E)
        n = np.linalg.norm(ch)
        return ch / n if n else ch

    # -- accessors for the display
    def current(self) -> Frame | None:
        return self.frames[-1] if self.frames else None

    def recent_pitch(self, max_age: float = 0.12, now: float | None = None) -> Frame | None:
        """Last reliable pitch (for the tuner and the "note played" display)."""
        for f in reversed(self.frames):
            if now is not None and now - f.t > max_age:
                break
            if f.pitch is not None and f.conf > 0.35 and f.rms_db > self.gate_db:
                return f
        return None
