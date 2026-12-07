"""Step 2: turn a drum stem into MIDI notes with the ADTOF drum-transcription model."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 100  # ADTOF outputs 100 activation frames per second
# ADTOF's tuned per-class thresholds, in model output order: kick, snare, tom, hihat, cymbal
DEFAULT_THRESHOLDS = [0.22, 0.24, 0.32, 0.22, 0.30]
MODEL_CLASSES = ["kick", "snare", "tom", "hihat", "cymbal"]


@dataclass
class Hit:
    time: float      # seconds from the start of the song
    drum: str        # one of MODEL_CLASSES
    strength: float  # model confidence at the hit, 0..1 (used for velocity)


def _load_model(device: str):
    import torch
    from adtof_pytorch import (
        calculate_n_bins,
        create_frame_rnn_model,
        get_default_weights_path,
        load_pytorch_weights,
    )

    model = create_frame_rnn_model(calculate_n_bins())
    weights = get_default_weights_path()
    if not weights or not Path(weights).exists():
        raise RuntimeError("ADTOF model weights not found. Reinstall adtof-pytorch.")
    model = load_pytorch_weights(model, weights, strict=False)
    model.eval().to(device)
    return model


def detect_hits(drum_stem: Path, device: str = "cpu", sensitivity: float = 1.0) -> list[Hit]:
    """Run the model on a drum stem and return every detected hit.

    sensitivity > 1 catches quieter hits (more ghost notes, more false hits);
    sensitivity < 1 keeps only confident hits.
    """
    import torch
    from adtof_pytorch import PeakPicker, load_audio_for_model

    model = _load_model(device)
    x = load_audio_for_model(str(drum_stem)).to(device)
    with torch.no_grad():
        act = model(x).cpu().numpy()[0]  # [frames, 5]

    thresholds = [min(0.95, max(0.02, t / sensitivity)) for t in DEFAULT_THRESHOLDS]
    picker = PeakPicker(thresholds=thresholds, fps=FPS)
    peaks = picker.pick(act, labels=list(range(len(MODEL_CLASSES))))[0]

    hits: list[Hit] = []
    for idx, times in peaks.items():
        for t in times:
            frame = min(int(round(t * FPS)), len(act) - 1)
            # take the strongest activation right around the peak
            window = act[max(0, frame - 2): frame + 3, idx]
            hits.append(Hit(time=float(t), drum=MODEL_CLASSES[idx], strength=float(window.max())))
    hits.sort(key=lambda h: h.time)
    return hits


def estimate_tempo(drum_stem: Path) -> float:
    """Rough BPM from the drum stem, so the MIDI lines up with Reaper's grid."""
    import librosa

    y, sr = librosa.load(str(drum_stem), sr=22050, mono=True)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(np.atleast_1d(tempo)[0])
    return round(bpm, 2) if bpm > 0 else 120.0


def strength_to_velocity(strength: float, lo: int = 45, hi: int = 120) -> int:
    s = float(np.clip(strength, 0.0, 1.0)) ** 0.5  # lift quiet hits a bit
    return int(round(lo + (hi - lo) * s))


def write_midi(hits: list[Hit], note_map: dict[str, int], out_path: Path, bpm: float = 120.0,
               fixed_velocity: int | None = None) -> Path:
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    for h in hits:
        vel = fixed_velocity or strength_to_velocity(h.strength)
        drums.notes.append(pretty_midi.Note(velocity=vel, pitch=note_map[h.drum],
                                            start=h.time, end=h.time + 0.1))
    midi.instruments.append(drums)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(out_path))
    return out_path
