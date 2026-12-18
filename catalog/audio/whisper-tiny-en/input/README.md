# Demo inputs

Seven 16 kHz mono, 16-bit PCM clips: a synthesized sentence, one LibriSpeech utterance with three degradations of it, and two 30 s recordings. `manifest.json` lists each with its sha256 and a reference transcript.

| File | Duration | What it is | Reference transcript |
|---|---|---|---|
| `speech_clean_16k.wav` (default) | 3.80 s | Synthesized clean-speech weather forecast, authored for this catalog | The forecast calls for cloudy skies and a chance of light rain by morning. |
| `clean_speech.wav` | 3.18 s | LibriSpeech dev-clean utterance `1272-135031-0011`, read speech | NOT EXACTLY RETURNED KALIKO |
| `accented_speech.wav` | 4.00 s | `clean_speech.wav` time-stretched and slightly pitch-shifted, a cheap accent proxy | same utterance |
| `noisy_cafe.wav` | 3.18 s | the same utterance mixed with crowd chatter at +5 dB SNR (RMS over the clip), peak-normalised to -3 dBFS; the same file ships in `audio/gtcrn` | same utterance |
| `phone_quality.wav` | 3.18 s | `clean_speech.wav` band-limited to 8 kHz narrowband, telephone style | same utterance |
| `librispeech_1089.wav` | 30.00 s | LibriSpeech test-clean speaker 1089, utterances 1089-134686-0000 onwards joined and cut at 30 s | in `manifest.json`, covering 0000 to 0004 (0 to 28.23 s) |
| `librispeech_2830.wav` | 30.00 s | LibriSpeech test-clean speaker 2830, utterances 2830-3980-0000 onwards joined and cut at 30 s | in `manifest.json`, covering 0000 to 0006 (0 to 28.85 s) |

Each 30 s recording ends part way into its next utterance, which the reference leaves out. On the Alif E8 a recording longer than 10 s is decoded as windows of at most 10 s of audio, 7.5 s apart, so these two take four windows each.

What this model decodes, through `python/demo.py`:

| File | Decoded |
|---|---|
| `speech_clean_16k.wav` | The forecast calls for cloudy skies and a chance of light rain by morning. |
| `clean_speech.wav` | Not exactly. Turned in Calico. |
| `accented_speech.wav` | Not exactly return callagull. |
| `noisy_cafe.wav` | Not exactly. Turned in, Calico. |
| `phone_quality.wav` | not exactly turn calico. |

The casing and punctuation come from Whisper's mixed-case tokenizer. "Kaliko" is a proper name from *Tik-Tok of Oz*.

The short clips are smoke tests, not an accuracy measurement. The word error rate in `../performance.yaml` is measured on LibriSpeech test-clean, a public download that is not bundled here. `clean_speech.wav` comes from dev-clean, which shares no utterance with test-clean.

## Sources and licences

`speech_clean_16k.wav` is synthesized speech, authored for this catalog.

The speech in the four LibriSpeech-derived clips comes from a LibriVox reading of L. Frank Baum's *Tik-Tok of Oz* (public domain), and the two 30 s recordings are LibriSpeech test-clean readings, also from LibriVox; all are distributed in the LibriSpeech corpus under CC BY 4.0 (Panayotov et al., ICASSP 2015, https://www.openslr.org/12).

The background in `noisy_cafe.wav` is FSD50K clip 50915 (https://zenodo.org/records/4060432), Freesound sound 50915 "maastricht vrijthof noisy 2.wav" by RutgerMuller, dedicated to the public domain under CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/), downmixed to mono, resampled to 16 kHz and cut to the first 3.18 s.

## Using your own audio

`demo.py path/to/your.wav` accepts any sample rate and channel count; the demo resamples to 16 kHz mono, pads or truncates to 30 s, and runs. For production, gate with a VAD (see `catalog/audio/vad-cnn/`) so the encoder fires only on speech.
