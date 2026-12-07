"""Which MIDI note each detected drum class is written to.

The AI model detects 5 classes. Most free drum samplers (AVL Drumkits, DrumGizmo kits,
MT Power Drum Kit, Steven Slate Drums) follow the General MIDI drum layout, so `gm` is the
default. If your kit uses other notes, override them with --note, e.g. --note tom=45.
"""

CLASSES = ["kick", "snare", "tom", "hihat", "cymbal"]

MAPS = {
    # General MIDI: kick 36, snare 38, low-mid tom 47, closed hi-hat 42, crash 49
    "gm": {"kick": 36, "snare": 38, "tom": 47, "hihat": 42, "cymbal": 49},
    # Same notes the original ADTOF model writes (acoustic bass drum 35 instead of 36)
    "adtof": {"kick": 35, "snare": 38, "tom": 47, "hihat": 42, "cymbal": 49},
}


def build_map(preset: str, overrides: list[str] | None = None) -> dict[str, int]:
    if preset not in MAPS:
        raise ValueError(f"Unknown drum map '{preset}'. Choose from: {', '.join(MAPS)}")
    mapping = dict(MAPS[preset])
    for item in overrides or []:
        name, _, note = item.partition("=")
        name = name.strip().lower()
        if name not in mapping or not note.strip().isdigit():
            raise ValueError(f"Bad --note '{item}'. Use e.g. --note tom=45 (classes: {', '.join(CLASSES)})")
        mapping[name] = int(note)
    return mapping
