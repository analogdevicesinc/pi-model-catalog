Bundled 16 kHz mono clips for the YAMNet demo:

- `music_16k.wav` - 2.0 s of self-synthesised instrumental music (Karplus-Strong plucked string playing C-G-Am-F); top AudioSet tag is `Music`.
- `speech_clean_16k.wav` - 3.18 s of clean speech, LibriSpeech dev-clean utterance `1272-135031-0011` from a public-domain LibriVox reading, derived corpus under CC-BY 4.0; top AudioSet tag is `Speech`.

These two clips are a smoke test, not an accuracy measurement.

Any 16 kHz mono wav works: `python3 python/demo.py path/to/clip.wav`.
