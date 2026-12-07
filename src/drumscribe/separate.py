"""Step 1: split a full mix into stems with an AI separation model."""
from __future__ import annotations

import logging
from pathlib import Path

DEFAULT_MODEL = "BS-Roformer-SW.ckpt"  # 6 stems (vocals, drums, bass, guitar, piano, other)
FALLBACK_MODEL = "htdemucs_ft.yaml"     # Demucs v4, 4 stems, lighter

MODEL_DIR = Path.home() / ".cache" / "drumscribe" / "models"
STEM_NAMES = ["Vocals", "Drums", "Bass", "Guitar", "Piano", "Other", "Instrumental"]


def separate(song: Path, out_dir: Path, model: str = DEFAULT_MODEL,
             keep_other_stems: bool = True) -> Path:
    """Separate `song` into stems in `out_dir` and return the drum stem path.

    Files are named <song>_drums.wav, <song>_bass.wav, ... The non-drum stems are
    kept by default because they are what you rebuild the remix from.
    """
    from audio_separator.separator import Separator

    out_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    names = {s: f"{song.stem}_{s.lower()}" for s in STEM_NAMES}
    separator = Separator(log_level=logging.WARNING, model_file_dir=str(MODEL_DIR),
                          output_dir=str(out_dir))
    separator.load_model(model_filename=model)
    outputs = [Path(p) if Path(p).is_absolute() else out_dir / p
               for p in separator.separate(str(song), custom_output_names=names)]

    drums = next((p for p in outputs if p.stem == names["Drums"]), None)
    if drums is None or not drums.exists():
        raise RuntimeError(f"Model '{model}' produced no drum stem (got: {[p.name for p in outputs]})")
    if not keep_other_stems:
        for p in outputs:
            if p != drums:
                p.unlink(missing_ok=True)
    return drums
