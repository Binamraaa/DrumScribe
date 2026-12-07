"""Make a synthetic test song (drums + bass + chords) with known drum hit times.

Usage: python tests/make_test_song.py out_dir
Writes test_song.wav (full mix), test_drums.wav (drums only) and truth.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
BPM = 100
BARS = 8
rng = np.random.default_rng(0)


def env(n, decay):
    return np.exp(-np.arange(n) / (decay * SR))


def kick():
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    freq = 50 + 90 * np.exp(-t * 30)
    return 0.9 * np.sin(2 * np.pi * np.cumsum(freq) / SR) * env(n, 0.12)


def snare():
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    tone = 0.3 * np.sin(2 * np.pi * 190 * t) * env(n, 0.05)
    noise = 0.6 * rng.standard_normal(n) * env(n, 0.07)
    return tone + noise


def hihat():
    n = int(0.06 * SR)
    noise = rng.standard_normal(n)
    noise = np.diff(np.concatenate([[0], noise]))  # crude high-pass
    return 0.25 * noise * env(n, 0.015)


def crash():
    n = int(1.5 * SR)
    noise = np.diff(np.concatenate([[0], rng.standard_normal(n)]))
    return 0.35 * noise * env(n, 0.5)


def tom(f):
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    return 0.7 * np.sin(2 * np.pi * f * (1 + 0.3 * np.exp(-t * 20)) * t) * env(n, 0.15)


def place(track, sound, t):
    i = int(t * SR)
    end = min(len(track), i + len(sound))
    track[i:end] += sound[: end - i]


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    beat = 60 / BPM
    length = BARS * 4 * beat + 2
    drums = np.zeros(int(length * SR))
    music = np.zeros_like(drums)
    truth = []

    for bar in range(BARS):
        b0 = bar * 4 * beat
        last = bar == BARS - 1
        for eighth in range(8):
            t = b0 + eighth * beat / 2
            if not (last and eighth >= 4):
                place(drums, hihat(), t); truth.append((t, "hihat"))
        for k in (0, 2.5):
            place(drums, kick(), b0 + k * beat); truth.append((b0 + k * beat, "kick"))
        snare_beats = (1,) if last else (1, 3)
        for s in snare_beats:
            place(drums, snare(), b0 + s * beat); truth.append((b0 + s * beat, "snare"))
        if bar == 0:
            place(drums, crash(), b0); truth.append((b0, "cymbal"))
        if last:  # tom fill on beats 3-4
            for j, f in enumerate([220, 180, 140, 110]):
                t = b0 + 2 * beat + j * beat / 2
                place(drums, tom(f), t); truth.append((t, "tom"))
        # bass + chord "guitar" for the full mix
        n = int(4 * beat * SR)
        tt = np.arange(n) / SR
        root = [55, 55, 49, 41.2][bar % 4]
        bass = 0.25 * np.sign(np.sin(2 * np.pi * root * tt)) * 0.6
        chord = sum(0.08 * ((2 * ((tt * f * root / 55 * 110) % 1)) - 1) for f in (1, 1.26, 1.5, 2))
        i = int(b0 * SR)
        music[i:i + n] += (bass + chord)[: len(music) - i]

    mix = drums + music
    mix /= np.abs(mix).max() * 1.1
    sf.write(out / "test_song.wav", np.stack([mix, mix], 1), SR)
    sf.write(out / "test_drums.wav", drums / (np.abs(drums).max() * 1.1), SR)
    with open(out / "truth.csv", "w", newline="") as f:
        csv.writer(f).writerows(sorted(truth))
    print(f"wrote test song with {len(truth)} drum hits to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "test_audio"))
