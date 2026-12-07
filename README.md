# drumscribe

Pull the drums out of a finished, mixed song and turn them into a MIDI file you can play through any drum sampler.

Made for remixing songs when the original multitrack stems are gone. You only need the final WAV. drumscribe separates the drums with an AI model, transcribes every hit to MIDI and keeps the other stems (vocals, bass, guitar...) so you can rebuild the mix around a new drum kit.

```
song.wav  ──►  [1] AI stem separation  ──►  song_drums.wav (+ vocals, bass, guitar, piano, other)
                                     │
                                     ▼
               [2] AI drum transcription  ──►  [3] song_drums.mid  ──►  Reaper + DrumGizmo / AVL Drumkits
```

## How it works

| Step | Model | What it does |
|---|---|---|
| 1. Separate | [BS-Roformer-SW](https://github.com/nomadkaraoke/python-audio-separator) (default) or Demucs v4 `htdemucs_ft` | Splits the mix into drums, bass, vocals, guitar, piano and other |
| 2. Transcribe | [ADTOF](https://github.com/MZehren/ADTOF) via [ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch) | Detects kick, snare, toms, hi-hat and cymbal hits |
| 3. Write MIDI | pretty_midi | Maps hits to General MIDI drum notes, sets velocity from hit strength, estimates the tempo so the notes sit on Reaper's grid |

## Install (Ubuntu)

```bash
sudo apt install ffmpeg python3-venv
git clone https://github.com/Binamraaa/DrumScribe && cd drumscribe
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # CPU
pip install -e ".[gpu]"     # NVIDIA GPU (much faster separation)
```

The separation model (~700 MB) downloads on the first run into `~/.cache/drumscribe/models`.

## Use

```bash
drumscribe song.wav                       # one song
drumscribe album/ -o remix/               # every song in a folder
drumscribe drums.wav --drums-only         # already have a drum stem: skip separation
drumscribe song.wav --model htdemucs_ft.yaml   # lighter, faster separation model
drumscribe song.wav --sensitivity 1.4     # catch quieter hits / ghost notes
drumscribe song.wav --note tom=45         # move a drum to another MIDI note
drumscribe song.wav --bpm 128             # set the tempo instead of estimating it
```

Output for each song lands in `drumscribe_out/<song>/`:

- `<song>_drums.mid`: the drum MIDI
- `<song>_drums.wav`: the separated drum stem
- `<song>_vocals.wav`, `_bass.wav`, `_guitar.wav`, ...: the other stems (skip with `--drums-stem-only`)

### Drum notes (General MIDI, works with AVL Drumkits, DrumGizmo kits, MT Power Drum Kit, SSD)

| Drum | Note |
|---|---|
| Kick | 36 |
| Snare | 38 |
| Tom | 47 |
| Hi-hat (closed) | 42 |
| Cymbal (crash) | 49 |

## Into Reaper

1. Set the project tempo to the BPM drumscribe printed, or tick "import tempo map" when inserting the MIDI.
2. Drag `<song>_drums.mid` onto a track with DrumGizmo or AVL Drumkits (LV2) loaded.
3. Drag the other stems onto their own tracks so you can mix around the new drums.
4. Clean up by ear: toms and cymbals need the most attention.

## Limits to expect

- The model knows 5 classes only. All toms land on one note and all cymbals on one note (crash), and open vs. closed hi-hat isn't split. Spread fills across toms and pick ride vs. crash by hand.
- Separation is never perfect on dense mixes with heavy, distorted guitars. The stem only needs to be clean enough to find hits.
- Separation on CPU is slow (roughly 5–6× the song length). A GPU makes it far faster.

## Tests

```bash
python tests/make_test_song.py test_audio     # synthetic song with known hit times
drumscribe test_audio/test_song.wav -o test_out
python tests/evaluate.py test_audio/truth.csv test_out/test_song/test_song_drums.mid
```

On the synthetic song: snare 100%, hi-hat 98%, kick 88% recall with no false hits. The crude synthetic toms and crash aren't detected; real recorded drums are what the model is trained on.

## Roadmap

- [ ] Split toms (high/mid/floor) and cymbals (crash/ride) with the MDX23C DrumSep model
- [ ] Open vs. closed hi-hat
- [ ] Drag-and-drop desktop window
- [ ] Reaper script: drop a song in, get tracks with stems + drum MIDI set up

## License

drumscribe's own code is MIT. The models it downloads keep their own licenses. Notably, the ADTOF model weights are released under **CC BY-NC-SA 4.0 (non-commercial)**, so drumscribe as a whole is fine for personal and open-source use but not for selling as-is.

## Acknowledgements

ADTOF by Zehren, Alunno & Bientinesi; ADTOF-pytorch by Xavier Riley; python-audio-separator by Andrew Beveridge and the UVR community. Built with help from Claude (Anthropic).
