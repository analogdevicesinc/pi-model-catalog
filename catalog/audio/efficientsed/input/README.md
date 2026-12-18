# Demo input

Five mono clips at 16 kHz, PCM16. The demo resamples any other rate to 16 kHz itself.

| file | what it is | length | licence |
| --- | --- | --- | --- |
| `scene_speech_alarm_music.wav` (default) | assembled scene over digital silence: recorded male speech at 0.80 to 3.02 s, synthesised T3 smoke-alarm beeps at 4.00 to 5.31 s, a synthesised plucked-string phrase at 6.80 to 8.80 s | 10.00 s | speech CC BY 4.0 (LibriSpeech), the rest generated |
| `frying_bacon.wav` | recorded bacon sizzling in a frying pan | 10.00 s | CC0 |
| `birds_and_wind.wav` | recorded rural morning: birdsong under steady wind | 10.00 s | CC BY 4.0 |
| `knock_office_door.wav` | recorded knocking on an office door in a quiet room | 8.01 s | CC0 |
| `silence.wav` | digital silence | 4.00 s | generated |

## Sources

- `scene_speech_alarm_music.wav`: the speech is LibriSpeech dev-clean utterance `1272-135031-0011` (male speaker 1272), public domain at the LibriVox source and CC BY 4.0 as the corpus is distributed (Panayotov et al., ICASSP 2015, https://www.openslr.org/12). The beeps are a 3.2 kHz sine in the three-pulse pattern smoke alarms use, and the music is a Karplus-Strong plucked string playing C-G-Am-F; both are generated from numpy and carry no third-party rights. Each event is trimmed to its active region and placed at the stated time, so the times in the table are the ground truth.
- `frying_bacon.wav`: 10 s from 5 s into "frying bacon" by martats, https://freesound.org/s/156973/, dedicated to the public domain under Creative Commons 0, as distributed in the FSD50K development set (https://zenodo.org/records/4060432). Resampled from 44.1 kHz.
- `birds_and_wind.wav`: 10 s from 10 s into "estate Netherlands 1153 AM 220509_0343" by klankbeeld, https://freesound.org/s/753523/, Creative Commons Attribution 4.0. Downmixed to mono and resampled from 48 kHz.
- `knock_office_door.wav`: "Knock on office door" by giddster, https://freesound.org/s/360481/, Creative Commons 0. Downmixed to mono and resampled from 44.1 kHz.
- `silence.wav`: 64,000 zero samples.

The bird and knock recordings are among the demo files the EfficientSED authors attach to their v0.0.1 release.
