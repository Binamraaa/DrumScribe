"""Score a drumscribe MIDI against truth.csv from make_test_song.py.

Usage: python tests/evaluate.py truth.csv drums.mid
"""
import csv
import sys

import pretty_midi

from drumscribe.drummaps import MAPS

TOL = 0.05  # a hit counts if it is within 50 ms
note_to_drum = {v: k for k, v in MAPS["gm"].items()}

truth = {}
for t, drum in csv.reader(open(sys.argv[1])):
    truth.setdefault(drum, []).append(float(t))

found = {}
for note in pretty_midi.PrettyMIDI(sys.argv[2]).instruments[0].notes:
    found.setdefault(note_to_drum.get(note.pitch, "?"), []).append(note.start)

print(f"{'drum':8} {'truth':>5} {'found':>5} {'hit':>4}  precision  recall")
for drum in ["kick", "snare", "tom", "hihat", "cymbal"]:
    ref, est = sorted(truth.get(drum, [])), sorted(found.get(drum, []))
    used, hit = set(), 0
    for r in ref:
        for i, e in enumerate(est):
            if i not in used and abs(e - r) <= TOL:
                used.add(i); hit += 1; break
    p = hit / len(est) if est else float("nan")
    r = hit / len(ref) if ref else float("nan")
    print(f"{drum:8} {len(ref):5} {len(est):5} {hit:4}  {p:9.2f}  {r:6.2f}")
