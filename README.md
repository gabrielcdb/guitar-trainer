# Guitar Trainer: karaoke for chords, arpeggios and strumming

[![CI](https://github.com/gabrielcdb/guitar-trainer/actions/workflows/ci.yml/badge.svg)](https://github.com/gabrielcdb/guitar-trainer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A guitar practice game. It listens to your guitar through the microphone, analyses the sound with a
Fourier transform, and scores every chord, note or strum you play on **pitch** and **timing**. The
scoring works like Just Dance, with combos, multipliers and stars. Notes scroll on a 6-string
"karaoke highway", and the chord diagrams for the coming chords scroll underneath.

No guitar nearby? `--demo` starts a **virtual guitarist** who plays along and makes a few mistakes,
so you can see how the scoring behaves.

![Chords mode, played by the virtual guitarist](docs/screenshot.png)

| Arpeggios | Tuner |
|---|---|
| ![Arpeggios mode](docs/arpeggios.png) | ![Tuner](docs/tuner.png) |

*(All screenshots were rendered headlessly in `--demo` mode, see [Screenshots](#screenshots).)*

## Features

- **Chords mode**: one chord per beat (or every 2 or 4 beats). The chords follow real progressions
  (I-V-vi-IV, ii-V-I, Andalusian cadence, circle of fifths...) in a key that changes gradually.
- **Arpeggios mode**: one note at a time, with patterns that get harder: simple climb, up and down,
  eighth notes, alternating bass, string crossings, string skipping.
- **Strumming mode**: down (↓) and up (↑) arrows scroll past, one bar per chord.
  - The patterns get harder with the level: quarter notes, eighths, "D DU UDU", offbeats,
    sixteenths, funk, reggae. Air strums (the hand moves without touching the strings) are drawn as outlines.
  - Each strum is judged on timing, chord **and strum direction**. A correct direction is rewarded
    when the app is confident. A wrong direction is only penalised when it is clearly wrong (the grade
    is then capped at OK). When the direction is uncertain, it barely counts.
  - **Calibration** (offered the first time, or from the menu): 16 down-up eighth notes on Em, then
    on C, with the metronome. The app learns how your guitar and microphone sound and shows the
    recognition rate it reaches.
- **Tuner** (TUNER button or `T`): 14 instruments (classical, acoustic, electric, 7- and 12-string
  guitars, 4/5-string bass, ukulele, violin, viola, cello, double bass, mandolin, banjo), each with
  its common tunings (Standard, Drop D, DADGAD, Open G...).
  - The tuner draws the instrument's headstock and highlights the peg to turn, with a "tighten" or
    "loosen" hint.
  - The string can be detected automatically (**Auto**), picked by click or number key (**Manual**),
    or tuned in order (**Guided**). A string counts as tuned once it stays within ±4 cents for 0.8 s.
  - The A4 reference can be set from 415 to 466 Hz, you can play the reference note (`R`), and a
    level meter shows whether the mic hears the instrument.
- **Scoring**: each event gets a pitch score and a timing score, which combine into a grade:
  PERFECT, GREAT, GOOD, OK or MISS. Combos raise the multiplier from x1 to x4. Six levels of
  difficulty are available, and the app can level up automatically when your average accuracy
  goes above 68 %.
- **Notation**: English letter names (C D E, Am) or French solfège (Do Ré Mi, Lam).

## Install

Requires Python 3.10+ and a microphone (or use `--demo`).

```bash
git clone https://github.com/gabrielcdb/guitar-trainer.git
cd guitar-trainer
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e .
```

On Linux, the `sounddevice` package needs the PortAudio library: `sudo apt install libportaudio2`.

## Usage

```bash
guitar-trainer             # with the microphone
guitar-trainer --demo      # no guitar needed: a virtual guitarist plays (and makes a few mistakes)
python -m guitar_trainer   # same as guitar-trainer
```

Useful options:

| Option | Effect |
|---|---|
| `--demo` | use the virtual guitarist instead of the mic (the menu's input choice is kept) |
| `--mode {chords,arpeggios,rhythm,tuner}` | preselect a mode (`rhythm` is the strumming mode) |
| `--bpm N`, `--level 1..6` | tempo and starting level |
| `--autostart` | skip the menu |
| `--seconds N` | quit after N seconds (for scripts) |
| `--shots DIR`, `--shot-every S` | save screenshots of the game screens |
| `--report` | print a session summary when quitting |
| `--settings FILE` | use another settings file |

### Controls

| Where | Keys |
|---|---|
| Menu | `↑` `↓` select a row, `←` `→` (or mouse wheel / click) change the value, `Enter` play, `T` tuner, `Esc` quit |
| In game | `Space` pause / resume, `Esc` pause, then `Esc` again for the menu |
| Results | `Enter` play again, `Esc` menu |
| Tuner | `1`-`9` pick a string, `A` auto / manual / guided, `I` instrument, `←` `→` tuning, `+` `−` A4 reference, `R` play reference, `Backspace` start over, `Esc` menu |
| Calibration | `Enter` save, `R` retry, `S` skip (first strumming session), `Esc` cancel |

## Configuration

Settings are changed in the menu and saved to `~/.guitar-trainer/settings.json` (set the
`GUITAR_TRAINER_HOME` environment variable to use another folder). High scores and the strum
calibration are stored there too.

| Setting | Effect |
|---|---|
| Tempo | 30 to 200 BPM |
| Starting level 1 → 6 | open chords, then sevenths, barre chords, extended chords... |
| Auto level-up | moves to the next level when your average accuracy goes above 68 % |
| Audio input (mic) | the mic or sound card that listens to the guitar, or "Demo". The line under it is a level meter: it turns green when the sound is loud enough to be detected (small yellow mark) |
| Audio output (sound) | speakers or headphones for the metronome and the guide note. A click plays each time you change it |
| Mic sensitivity | raise it if pick attacks are not detected |
| Latency offset | adjust it if everything is consistently judged "late" or "early" |
| Play the expected note | the app plays the note or chord when it is due. **Use headphones**, or the mic hears that sound and counts it as yours |
| Notation | English (C D E, Am) or French (Do Ré Mi, Lam) for notes, chords and strings |

## How it works

Every ~11 ms (512 samples at 44.1 kHz), the analyser (`audio.py`) runs two FFTs:

- a **short window** (1024 samples) gives the RMS level and the spectral flux, which are used to
  detect **onsets** (pick attacks);
- a **long window** (4096 samples, zero-padded to 16384) gives a log-compressed spectrum. It is
  resampled on a logarithmic grid (1/10 of a semitone), then a **harmonic sum** (harmonics 1 to 6)
  finds the fundamental pitch, and a **chroma** vector (12 pitch classes) is used to recognise chords.

At each onset, the spectrum just after the attack is compared with the spectrum just before it. The
difference isolates the note that was just plucked, even while earlier strings keep ringing
(arpeggios). How the result is judged depends on the event:

- **Notes (arpeggios)**: the deviation in cents from the expected note. Detections that land on a
  harmonic of the expected note (an octave and a fifth above, for example) are recognised as that note.
- **Chords**: the cosine similarity between the chroma heard and the chord's expected harmonic profile.
- **Strum direction** (`strum.py`): around the onset, the new energy between 70 and 1200 Hz is
  split into per-string activations (NMF with fixed harmonic combs). Four features (string order,
  high-vs-low onset delay, lowest-string energy, spectral drift) feed a small Gaussian naive Bayes
  classifier, which the calibration fits to your guitar.

## Project structure

```
src/guitar_trainer/
  __main__.py     python -m guitar_trainer
  app.py          pygame application: menu, states, main loop, command line
  audio.py        mic capture (sounddevice), Karplus-Strong synth / virtual guitarist, FFT analyser
  music.py        note names, tuning, chord formulas, voicing checks, English/French notation
  exercise.py     chord database and difficulty, progression generator, arpeggio patterns
  game.py         session: events at tempo, judgement, score, combos, levels
  strum.py        strum-direction features and classifier, strumming patterns
  settings.py     settings defaults, validation, migration, JSON persistence
  calib.py        strum calibration screen
  tuner.py        tuner (instruments, tunings, headstock drawing)
  render.py       game drawing: highway, chord diagrams, spectrum/chroma panels, HUD, results
  chords.json     224 chord fingerings used by the app
tools/
  extract_chords.py   rebuilds chords.json from chord-chart images (maintenance only)
tests/
  unit/           music theory, chord data, generators, FFT analysis on synthetic strings,
                  strum classifier, scoring, settings, audio sources, tuner logic
  integration/    full simulated sessions with the virtual guitarist, the app run headless
                  (menu, game, results, tuner, calibration), command line
```

### Chord data

`chords.json` was extracted from a set of 206 chord-chart images (567x720 PNG, about 29 MB). Those
images are not part of the repository, because the app only reads `chords.json`. The extractor
samples each chart's grid for finger dots, barres, and open or muted strings. It then checks every
fingering against music theory. Three wrong charts are replaced by standard fingerings, and 18
C# chords that had no chart are added as barre shapes. To regenerate the file from your own charts
in the same layout:

```bash
pip install -e .[tools]
python tools/extract_chords.py path/to/chord_charts      # writes src/guitar_trainer/chords.json
```

## Testing

```bash
pip install -e .[dev]
ruff check . && ruff format --check .
pytest                       # 151 tests, ~1 minute, no audio hardware needed
pytest -m hardware           # optional: checks the real microphone
```

The default test suite never touches audio hardware. A fake `sounddevice` module stands in for the
microphone, SDL runs with its dummy video and audio drivers, and most of the analysis is tested on
synthetic Karplus-Strong strings. The integration tests drive the real application frame by frame
in simulated time, with the virtual guitarist playing.

### Screenshots

The screenshots above are generated without a window:

```bash
SDL_VIDEODRIVER=dummy guitar-trainer --demo --autostart --mode chords --bpm 80 --seconds 22 --shots shots --shot-every 5
```

## License

[MIT](LICENSE) © gabrielcdb

---

### En français

**Guitar Trainer** est un karaoké pour guitare. L'appli écoute la guitare au micro, analyse le son
par transformée de Fourier et note chaque accord, note d'arpège ou coup de médiator selon la
justesse et le rythme, avec des combos à la Just Dance. Elle propose quatre modes : Accords, Arpèges,
Rythmique (le sens du grattage est détecté après une calibration) et un accordeur pour 14
instruments. L'option `--demo` lance un guitariste virtuel, pour essayer sans guitare. L'interface
est en anglais, et la notation française (Do Ré Mi) se choisit dans le menu.
