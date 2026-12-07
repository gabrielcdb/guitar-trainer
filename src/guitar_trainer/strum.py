"""Strum direction (down / up) and strumming patterns.

A downstroke hits the low strings first (low E -> high e, within 10 to 40 ms); an upstroke does the
opposite and often only hits the 3-4 high strings. Around each onset we analyse the *new* energy
(spectrum minus what was already ringing) between 70 and 1200 Hz, where the string fundamentals are
(above that, the pick noise arrives on all strings at once):
  - slope: order in which the low -> high strings start,
  - offset between the "temporal centre" of the high strings and that of the low strings,
  - energy of the lowest string relative to the high ones (only a downstroke reliably hits it),
  - drift of the spectral centre of gravity during the attack.
A calibration (alternating down / up strums) learns what your guitar and microphone produce.
On synthetic strums: about 90 % correct answers when the upstroke hits all 6 strings, 70-75 % when it
only hits 4. The game therefore only penalises directions detected with confidence.
"""

from __future__ import annotations

import math
import random
from typing import ClassVar

import numpy as np

PRE, POST = 0.08, 0.12  # seconds analysed before / after the onset
WIN, STEP = 2048, 64
FMAX = 1200
BANDS = [(70, 130), (130, 230), (230, 400), (400, 700), (700, 1200)]
FEATURE_NAMES = [
    "string order (ms/string)",
    "high - low strings (ms)",
    "lowest string (log)",
    "low -> high drift (strings/s)",
]


def _novelty(x: np.ndarray, sr: int, i0: int):
    """Per-frequency "complex" novelty: difference between the spectrum and what the phase of the
    previous frames predicts. A string that is already vibrating and gets strummed again changes
    phase even if its energy barely rises: this is what identifies the strings actually hit."""
    w = np.hanning(WIN)
    starts = np.arange(0, len(x) - WIN, STEP)
    X = np.fft.rfft(np.stack([x[k : k + WIN] * w for k in starts]), axis=1)
    t = (starts + WIN / 2 - i0) / sr
    pred = np.zeros_like(X)
    ph1, ph2 = np.angle(X[1:-1]), np.angle(X[:-2])
    pred[2:] = np.abs(X[1:-1]) * np.exp(1j * (2 * ph1 - ph2))
    N = np.abs(X - pred)
    N[:2] = 0
    N = N - np.median(N[t < -0.03], axis=0) if (t < -0.03).sum() > 3 else N
    return np.maximum(N, 0.0), t, np.fft.rfftfreq(WIN, 1 / sr)


def string_activations(N: np.ndarray, fr: np.ndarray, notes, iters: int = 40) -> np.ndarray:
    """Decompose the novelty N (frames x frequencies) into per-string activations:
    each string = a fixed harmonic "comb" (NMF with fixed templates, multiplicative updates)."""
    band = (fr >= 70) & (fr < FMAX)
    f = fr[band]
    df = fr[1]
    W = []
    for _, m in notes:
        f0 = 440 * 2 ** ((m - 69) / 12)
        comb = np.zeros(len(f))
        h = 1
        while h * f0 < FMAX:
            comb += h**-0.8 * np.exp(-0.5 * ((f - h * f0) / (0.8 * df)) ** 2)
            h += 1
        W.append(comb / (np.linalg.norm(comb) + 1e-12))
    W = np.array(W)  # strings x frequencies
    V = N[:, band]  # frames x frequencies
    A = np.full((V.shape[0], len(W)), V.mean() + 1e-9)
    WWt = W @ W.T
    VWt = V @ W.T
    for _ in range(iters):
        A *= VWt / (A @ WWt + 1e-12)
    return A


def strum_features(x: np.ndarray, sr: int, i0: int, notes) -> np.ndarray | None:
    """x: samples around the onset (i0 = index of the onset), notes: [(string, midi)] of the chord.
    -> [string order (ms/string), high - low offset (ms), lowest string hit (log),
        low -> high drift (strings/s)] (positive values = downstroke) or None."""
    if len(x) < WIN + 20 * STEP or len(notes) < 3:
        return None
    N, t, fr = _novelty(x, sr, i0)
    band = (fr >= 70) & (fr < FMAX)
    tot = N[:, band].sum(axis=1)
    search = (t > -0.06) & (t < 0.1)
    if tot[search].max() <= 0:
        return None
    k0 = np.nonzero(search & (tot >= 0.2 * tot[search].max()))[0][0]
    t = t - t[k0]  # realign on the actual start of the strum
    zone = (t > -0.015) & (t < 0.08)
    A = string_activations(N, fr, notes)
    idx = np.array([s_ for s_, _ in notes], float)
    mass = A[zone].sum(axis=0)
    if mass.max() <= 0:
        return None
    cen = (A[zone] * t[zone, None]).sum(axis=0) / (mass + 1e-12) * 1000
    hit = mass >= 0.15 * mass.max()
    if hit.sum() >= 2:
        wts = mass[hit]
        xi, yi = idx[hit], cen[hit]
        xm, ym = np.average(xi, weights=wts), np.average(yi, weights=wts)
        den = np.average((xi - xm) ** 2, weights=wts)
        slope = float(np.average((xi - xm) * (yi - ym), weights=wts) / den) if den > 0 else 0.0
        order = np.argsort(xi)
        half = max(1, len(order) // 2)
        lo_t = np.average(yi[order[:half]], weights=wts[order[:half]])
        hi_t = np.average(yi[order[-half:]], weights=wts[order[-half:]])
        gap = float(hi_t - lo_t)
    else:
        slope, gap = 0.0, 0.0
    srt = np.argsort(idx)
    low = float(math.log((mass[srt[0]] + 1e-9) / (mass[srt[-3:]].mean() + 1e-9)))
    early = np.nonzero((t >= -0.005) & (t < 0.04))[0]
    act = A[early]
    ic = (act * idx).sum(axis=1) / (act.sum(axis=1) + 1e-12)
    islope = float(np.polyfit(t[early], ic, 1)[0]) if len(early) >= 3 else 0.0
    return np.array([slope, gap, low, islope])


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class StrumModel:
    """Down / up classifier: Gaussian naive Bayes with shared variance, learnt by calibration."""

    # without calibration: values measured on synthetic strums, with widened std devs (caution)
    DEFAULT: ClassVar[dict] = {
        "mu_d": [-0.3, -2.8, -0.43, 13.0],
        "mu_u": [-2.6, -8.7, -1.0, 7.0],
        "sd": [3.3, 11.8, 0.9, 30.0],
        "calibrated": False,
        "accuracy": None,
    }

    def __init__(self, data: dict | None = None):
        d = dict(self.DEFAULT, **(data or {}))
        self.mu_d, self.mu_u, self.sd = (np.array(d[k], float) for k in ("mu_d", "mu_u", "sd"))
        self.calibrated = bool(d["calibrated"])
        self.accuracy = d.get("accuracy")

    def to_dict(self) -> dict:
        return {
            "mu_d": self.mu_d.tolist(),
            "mu_u": self.mu_u.tolist(),
            "sd": self.sd.tolist(),
            "calibrated": self.calibrated,
            "accuracy": self.accuracy,
        }

    def p_down(self, f) -> float | None:
        """Probability that the strum is a downstroke (None if there is no measurement)."""
        if f is None:
            return None
        mid = (self.mu_d + self.mu_u) / 2
        z = float(((self.mu_d - self.mu_u) * (np.asarray(f) - mid) / self.sd**2).sum())
        return sigmoid(0.5 * z)  # 0.5: the features are correlated, temper the confidence

    @classmethod
    def fit(cls, downs, ups) -> StrumModel:
        m = cls.fit_raw(downs, ups)
        # leave-one-out cross-validated accuracy
        ok = 0
        samples = [(np.asarray(f, float), True) for f in downs] + [(np.asarray(f, float), False) for f in ups]
        for i, (f, is_down) in enumerate(samples):
            rest_d = [g for j, (g, dd) in enumerate(samples) if dd and j != i]
            rest_u = [g for j, (g, dd) in enumerate(samples) if not dd and j != i]
            if len(rest_d) < 2 or len(rest_u) < 2:
                continue
            sub = cls.fit_raw(rest_d, rest_u)
            ok += (sub.p_down(f) >= 0.5) == is_down
        m.accuracy = ok / len(samples) if samples else None
        return m

    @classmethod
    def fit_raw(cls, downs, ups) -> StrumModel:
        D, U = np.array(downs, float), np.array(ups, float)
        mu_d, mu_u = D.mean(axis=0), U.mean(axis=0)
        var = (((D - mu_d) ** 2).sum(axis=0) + ((U - mu_u) ** 2).sum(axis=0)) / max(1, len(D) + len(U) - 2)
        sd = np.maximum(np.sqrt(var), np.abs(mu_d - mu_u) * 0.15 + 1e-3)
        return cls({"mu_d": mu_d.tolist(), "mu_u": mu_u.tolist(), "sd": sd.tolist(), "calibrated": True})


# --------------------------------------------------------------------------- strumming patterns
# One bar of eighth notes (8 slots) or sixteenth notes (16). D = down, U = up, "-" = air strum
# (the hand keeps moving without touching the strings: down on even slots, up on odd slots).
RHYTHM_PATTERNS = [
    (1, "Quarter notes", "D-D-D-D-"),
    (1, "Half notes", "D---D---"),
    (2, "Straight eighths", "DUDUDUDU"),
    (2, "Folk waltz", "D-DUD-DU"),
    (3, 'Pop "D DU UDU"', "D-DU-UDU"),
    (3, "Ballad", "D-D-DUDU"),
    (4, "Offbeats", "-U-U-U-U"),
    (4, "Syncopated pop", "D-DU-U-U"),
    (5, "Light funk", "D-DUDU-UD-DU-UDU"),
    (5, "Sixteenths", "DUDUD-DUDUDUD-DU"),
    (6, "Funk", "D--UD-DU-UD-DU-U"),
    (6, "Reggae skank", "--U---U---U---U-"),
]
RHYTHM_LEVEL_NAMES = {
    1: "First strums",
    2: "Eighth notes",
    3: "Pop",
    4: "Offbeats",
    5: "Sixteenth notes",
    6: "Funk & reggae",
}
# rhythm level -> chord level (chords stay simple: the focus is the strumming hand)
CHORD_LEVEL = {1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3}


def pattern_for_level(level: int, rng=random):
    """Pick a strumming pattern of this level (sometimes an easier one for variety)."""
    exact = [p for p in RHYTHM_PATTERNS if p[0] == level]
    below = [p for p in RHYTHM_PATTERNS if p[0] < level]
    if below and rng.random() < 0.25:
        return rng.choice(below)
    return rng.choice(exact or below)


def slot_direction(pattern: str, k: int) -> str:
    """Direction of slot k (air strums follow the hand: down on even slots, up on odd ones)."""
    c = pattern[k]
    if c in "DU":
        return c
    return "D" if k % 2 == 0 else "U"
