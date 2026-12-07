"""drumscribe: full song in -> drum stem + drum MIDI out."""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

from . import __version__
from .drummaps import MAPS, build_map
from .separate import DEFAULT_MODEL, separate

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aiff", ".aif"}


def pick_device(choice: str) -> str:
    if choice != "auto":
        return choice
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="drumscribe",
        description="Extract the drums from a mixed song and transcribe them to MIDI.",
    )
    p.add_argument("inputs", nargs="+", type=Path, help="Song file(s) or folder(s) of songs")
    p.add_argument("-o", "--out", type=Path, default=Path("drumscribe_out"),
                   help="Output folder (default: ./drumscribe_out)")
    p.add_argument("--drums-only", action="store_true",
                   help="Input is already a drum stem: skip separation")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Separation model (default: {DEFAULT_MODEL}; lighter: htdemucs_ft.yaml)")
    p.add_argument("--drums-stem-only", action="store_true",
                   help="Delete the non-drum stems instead of keeping them for the remix")
    p.add_argument("--map", default="gm", choices=sorted(MAPS), help="Drum note map (default: gm)")
    p.add_argument("--note", action="append", metavar="DRUM=NOTE",
                   help="Override one note, e.g. --note tom=45 (repeatable)")
    p.add_argument("--sensitivity", type=float, default=1.0,
                   help="Above 1 catches quieter hits, below 1 keeps only clear hits (default: 1.0)")
    p.add_argument("--bpm", type=float, default=None,
                   help="Song tempo for the MIDI file (default: estimated from the drums)")
    p.add_argument("--velocity", type=int, default=None,
                   help="Use one fixed velocity instead of dynamics from the audio")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--version", action="version", version=f"drumscribe {__version__}")
    return p.parse_args(argv)


def collect_inputs(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files += sorted(f for f in path.iterdir() if f.suffix.lower() in AUDIO_EXTS)
        elif path.is_file():
            files.append(path)
        else:
            sys.exit(f"Not found: {path}")
    if not files:
        sys.exit("No audio files found.")
    return files


def process(song: Path, args: argparse.Namespace, note_map: dict[str, int], device: str) -> None:
    from .transcribe import detect_hits, estimate_tempo, write_midi

    t0 = time.time()
    print(f"\n== {song.name}")
    song_out = args.out / song.stem

    if args.drums_only:
        stem = song
    else:
        print(f"  [1/3] separating stems with {args.model} (first run downloads the model)...")
        stem = separate(song, song_out, model=args.model, keep_other_stems=not args.drums_stem_only)
        print(f"        drum stem: {stem}")

    print("  [2/3] transcribing drum hits...")
    hits = detect_hits(stem, device=device, sensitivity=args.sensitivity)
    counts = Counter(h.drum for h in hits)
    print("        " + ", ".join(f"{d}: {counts.get(d, 0)}" for d in note_map))

    bpm = args.bpm or estimate_tempo(stem)
    midi_path = song_out / f"{song.stem}_drums.mid"
    print(f"  [3/3] writing MIDI at {bpm} BPM...")
    write_midi(hits, note_map, midi_path, bpm=bpm, fixed_velocity=args.velocity)
    print(f"        MIDI: {midi_path}")
    print(f"  done in {time.time() - t0:.0f}s")


def main(argv=None) -> None:
    args = parse_args(argv)
    try:
        note_map = build_map(args.map, args.note)
    except ValueError as e:
        sys.exit(str(e))
    device = pick_device(args.device)
    songs = collect_inputs(args.inputs)
    print(f"drumscribe {__version__} | device: {device} | songs: {len(songs)}")
    failed = []
    for song in songs:
        try:
            process(song, args, note_map, device)
        except Exception as e:  # keep going on batch runs
            print(f"  FAILED: {e}")
            failed.append(song.name)
    if failed:
        sys.exit(f"\n{len(failed)} song(s) failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
