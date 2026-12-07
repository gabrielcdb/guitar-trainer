"""Rebuild ``src/guitar_trainer/chords.json`` from a folder of chord-chart images.

This is a one-off maintenance tool: the app only needs the bundled ``chords.json``. The original
charts (206 PNG files, ~29 MB, named after the chord: ``A#m7.PNG``...) are not part of the repository.

All charts share the same layout (567x720 px): nut at the top, 6 strings, 5 frets. The grid is
sampled to find the finger dots, barres, open and muted strings; then every fingering is checked
against music theory (``guitar_trainer.music.check_voicing``). The blue fret-number label of
charts higher up the neck is identified by its glyph: each glyph gets the fret value that makes
the most chords consistent with theory.

Usage:
    pip install pillow
    python tools/extract_chords.py path/to/chord_charts [--out src/guitar_trainer/chords.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from guitar_trainer.music import check_voicing

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "src" / "guitar_trainer" / "chords.json"

STRING_X = [66, 129, 201, 263, 334, 406]  # 6th string (low E) -> 1st (high e)
FRET_Y = [264, 343, 435, 526, 618]  # middle of frets 1..5
MARKER_Y = 160  # row of the X / diamond markers
DOT_DARK = 150

# Original charts that are wrong (checked against theory) -> standard fingerings
CORRECTIONS = {
    "C7sus4": {"frets": [-1, 3, 3, 3, 1, 1], "barre": {"fret": 1, "from": 4, "to": 5}},  # chart: x33322
    "C9": {"frets": [-1, 3, 2, 3, 3, 3]},  # chart: x32331
    "G#add9": {"frets": [4, -1, 1, 3, 1, 4]},  # chart: xx6564
}

# No chart for the C# family (except C#13): A-shape barre chords at the 4th fret
SUPPLEMENTS = {
    "C#": [-1, 4, 6, 6, 6, 4],
    "C#m": [-1, 4, 6, 6, 5, 4],
    "C#7": [-1, 4, 6, 4, 6, 4],
    "C#m7": [-1, 4, 6, 4, 5, 4],
    "C#Maj7": [-1, 4, 6, 5, 6, 4],
    "C#sus2": [-1, 4, 6, 6, 4, 4],
    "C#sus4": [-1, 4, 6, 6, 7, 4],
    "C#7sus4": [-1, 4, 6, 4, 7, 4],
    "C#5": [-1, 4, 6, 6, -1, -1],
    "C#6": [-1, 4, 3, 3, 2, 4],
    "C#m6": [-1, 4, 2, 3, 2, 4],
    "C#9": [-1, 4, 3, 4, 4, 4],
    "C#m9": [-1, 4, 2, 4, 4, 4],
    "C#11": [-1, 4, 4, 4, 4, 4],
    "C#add9": [-1, 4, 3, 1, 4, 4],
    "C#aug": [-1, 4, 3, 2, 2, -1],
    "C#dim": [-1, 4, 5, 6, 5, -1],
    "C#m7b5": [-1, 4, 5, 4, 5, -1],
}


def _patch(a: np.ndarray, x: int, y: int, r: int) -> float:
    return a[y - r : y + r + 1, x - r : x + r + 1].mean()


def label_key(rgb: np.ndarray) -> bytes | None:
    """Binary fingerprint of the blue fret number right of the grid (None if absent)."""
    crop = rgb[230:320, 420:500]
    blue = (crop[..., 2] - crop[..., 0]) > 60
    if blue.sum() < 30:
        return None
    ys, xs = np.nonzero(blue)
    glyph = blue[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(float)
    # coarse 8x6 sampling so that the same digit gives the same fingerprint
    h, w = glyph.shape
    coarse = np.array(
        [
            [
                glyph[int(i * h / 8) : int((i + 1) * h / 8), int(j * w / 6) : int((j + 1) * w / 6)].mean()
                > 0.5
                for j in range(6)
            ]
            for i in range(8)
        ]
    )
    return np.packbits(coarse).tobytes() + bytes([min(w // 10, 255)])


def parse_image(path: Path):
    """-> (relative frets 1..5 / 0 open / -1 muted, relative barre, fret-number fingerprint)"""
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(int)
    a = rgb.mean(axis=2)
    grey = a.copy()
    grey[(rgb[..., 2] - rgb[..., 0]) > 40] = 255  # ignore the blue text (title, fret number)
    frets = []
    for x in STRING_X:
        pressed = [i + 1 for i, y in enumerate(FRET_Y) if _patch(a, x, y, 7) < DOT_DARK]
        if pressed:
            frets.append(max(pressed))  # the highest finger wins over the barre
            continue
        box = grey[MARKER_Y - 28 : MARKER_Y + 33, x - 32 : x + 29]
        ys, xs = np.nonzero(box < 170)
        if len(ys) == 0:
            frets.append(-1)  # no marker: not played
            continue
        cy, cx = int(ys.mean()), int(xs.mean())
        if box[cy - 2 : cy + 3, cx - 2 : cx + 3].mean() < 170:
            frets.append(-1)  # X (filled centre): muted string
        else:
            frets.append(0)  # diamond (hollow): open string
    # barre: dark area BETWEEN two strings on the same fret
    barre = None
    for i, y in enumerate(FRET_Y):
        between = [_patch(a, (STRING_X[s] + STRING_X[s + 1]) // 2, y, 4) < DOT_DARK for s in range(5)]
        if sum(between) >= 2:
            idx = [s for s in range(5) if between[s]]
            barre = {"fret": i + 1, "from": idx[0], "to": idx[-1] + 1}
            break
    return frets, barre, label_key(rgb)


def to_absolute(rel: list[int], barre: dict | None, base: int):
    """Row 1 of the grid = fret `base` (base=1: the nut)."""
    frets = [f if f <= 0 else f + base - 1 for f in rel]
    if barre:
        barre = dict(barre, fret=barre["fret"] + base - 1)
    return frets, barre


def build(img_dir: Path) -> tuple[dict, list]:
    parsed = {p.stem: parse_image(p) for p in sorted(img_dir.iterdir()) if p.suffix.upper() == ".PNG"}
    if not parsed:
        raise SystemExit(f"no PNG chord charts found in {img_dir}")

    # value of each fret-number glyph: the one that makes the most chords consistent with theory
    label_value = {}
    for key in {p[2] for p in parsed.values() if p[2] is not None}:
        group = [(n, p) for n, p in parsed.items() if p[2] == key]

        def score(base, group=group):
            return sum(check_voicing(n, to_absolute(p[0], p[1], base)[0])[0] for n, p in group)

        label_value[key] = max(range(2, 13), key=score)
        print(
            f"fret label -> {label_value[key]:2d}  ({score(label_value[key])}/{len(group)} consistent chords)"
        )

    chords, bad = {}, []
    for name, (rel, barre, key) in parsed.items():
        base = 1 if key is None else label_value[key]
        frets, barre = to_absolute(rel, barre, base)
        source = "chart"
        if name in CORRECTIONS:
            frets, barre, source = CORRECTIONS[name]["frets"], CORRECTIONS[name].get("barre"), "corrected"
        entry = {"frets": frets, "base": base, "source": source}
        if barre:
            entry["barre"] = barre
        chords[name] = entry
    for name, frets in SUPPLEMENTS.items():
        if name not in chords:
            chords[name] = {"frets": frets, "base": 1, "source": "added"}
            if frets[1] == 4 and frets[5] == 4:
                chords[name]["barre"] = {"fret": 4, "from": 1, "to": 5}
    for name, entry in chords.items():
        ok, msg = check_voicing(name, entry["frets"])
        if not ok:
            entry["warning"] = msg  # chords with a warning are ignored by the app
            bad.append((name, entry["frets"], msg))
    return chords, bad


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("images", type=Path, help="folder of chord-chart PNG files")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output JSON (default: {DEFAULT_OUT})")
    args = p.parse_args(argv)
    chords, bad = build(args.images)
    args.out.write_text(json.dumps(chords, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(chords)} chords extracted -> {args.out}")
    for name, frets, msg in bad:
        print(f"  ! {name:8s} {frets}: {msg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
