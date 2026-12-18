# Demo input

Four 16 kHz mono PCM WAV files: two noisy mixtures and the clean recording behind each. Each `noisy_X.wav` is measured against the `clean_X.wav` beside it, as SI-SDR into and out of the enhancer rather than only how much level it removed. A `clean_X.wav` given as the input is measured against itself, which shows how much the enhancer changes speech that has no noise in it.

| file | what it is | what it shows |
|---|---|---|
| `noisy_p232_013.wav` | VCTK utterance p232_013, 3.94 s, over a recorded street-traffic background at 7.5 dB SNR. The default input | noise removal on a test speaker |
| `clean_p232_013.wav` | the clean recording of the same utterance | as input: how little clean speech from a VoiceBank test speaker changes |
| `noisy_babble.wav` | a LibriSpeech utterance under synthetic babble at about 5 dB SNR, 3.18 s | a same-voice interferer it barely reduces |
| `clean_babble.wav` | the clean LibriSpeech utterance behind `noisy_babble.wav` | as input: how much clean speech from outside the training corpus changes |

`noisy_p232_013.wav` pairs speech of the kind this checkpoint was trained on with a background it was not: p232 is one of the two VoiceBank-DEMAND test speakers held out of its training set, and the traffic recording is from FSD50K, not from the noise set the checkpoint was trained with. The upstream FastEnhancer repository ships the same utterance as a test input (`onnx/p232_013.wav`).

`noisy_babble.wav` is the hard case. Its babble is eight time- and pitch-shifted copies of the target utterance plus pink noise, so the interference is the talker's own voice, and a single-channel enhancer has no cue that separates a voice from shifted copies of itself. The enhancer gains far less SI-SDR on it than on `noisy_p232_013.wav`.

`clean_babble.wav` given as the input shows how much the enhancer changes clean speech from outside its training corpus: much more than it changes `clean_p232_013.wav`. `performance.yaml` holds the SI-SDR of each clip.

## Sources and licences

- `clean_p232_013.wav`: the clean test recording of VCTK speaker p232, utterance 013, from the clean test set of VoiceBank-DEMAND ("Noisy speech database for training speech enhancement algorithms and TTS models", C. Valentini-Botinhao, University of Edinburgh, 2017, https://datashare.ed.ac.uk/handle/10283/2791), CC BY 4.0. The speech is from the CSTR VCTK corpus (https://doi.org/10.7488/ds/1994), CC BY 4.0. Downsampled to 16 kHz and normalised to a full-scale peak.
- `noisy_p232_013.wav`: `clean_p232_013.wav` plus the first 3.94 s of FSD50K clip 50920, "traffic outside car.wav" by RutgerMuller on Freesound (https://freesound.org/s/50920/), CC0 1.0, decoded to 16 kHz mono. The noise is scaled to 7.5 dB SNR over the whole utterance and the sum normalised to a 0.99 peak, 16-bit PCM. SI-SDR is unaffected by the two files' different gains.
- `clean_babble.wav`: LibriSpeech dev-clean utterance `1272-135031-0011` ("NOT EXACTLY RETURNED KALIKO", male speaker 1272), https://www.openslr.org/12. Public domain at the LibriVox source, CC BY 4.0 as the corpus is distributed. Normalised to a 0.9 peak.
- `noisy_babble.wav`: the same utterance plus babble generated from shifted copies of it and pink noise. Same terms as the utterance.

Any other 16 kHz mono WAV works as input; other sample rates are resampled to 16 kHz first.
