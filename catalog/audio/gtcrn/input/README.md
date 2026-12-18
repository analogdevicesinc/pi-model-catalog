# Demo input

Three 16 kHz mono mixtures, 3.18 s each, and the clean speech they were built from.

Each mixture is one utterance under one background at +5 dB SNR (RMS over the clip), peak-normalised to -3 dBFS. All three share one clean track, `speech.clean.wav`, so what the mask did to the speech is measured against it rather than only how much level it removed. `noisy_cafe.wav` is the default `python3 demo.py` input.

| file | background | source | licence |
|---|---|---|---|
| `noisy_cafe.wav` | crowd chatter, non-stationary | FSD50K clip 50915, Freesound sound 50915 "maastricht vrijthof noisy 2.wav" by RutgerMuller, first 3.18 s | CC0 1.0 |
| `noisy_keyboard.wav` | keyboard typing, transient | FSD50K clip 250390, Freesound sound 250390 "Keyboard Typing Tapping.wav" by Psykophobia, first 3.18 s | CC0 1.0 |
| `noisy_traffic.wav` | road traffic, broadband | FSD50K clip 50920, Freesound sound 50920 "traffic outside car.wav" by RutgerMuller, first 3.18 s | CC0 1.0 |
| `speech.clean.wav` | none (the clean reference) | LibriSpeech dev-clean utterance `1272-135031-0011` ("NOT EXACTLY RETURNED KALIKO", speaker 1272), the whole utterance at a fixed gain | CC BY 4.0 |

The speech is LibriSpeech (https://www.openslr.org/12, CC BY 4.0, from LibriVox public-domain recordings). The backgrounds are FSD50K (https://zenodo.org/records/4060432) clips whose own licence is CC0 1.0; each was downmixed to mono and resampled to 16 kHz.

Their SI-SDR improvements are rows in `performance.yaml`. Turning the mixture down cannot raise SI-SDR, so those numbers separate enhancement from attenuation. None of these files is a calibration item or an item of the test sets the published figures are measured on.

Replace with any 16 kHz mono WAV; the demo also accepts other sample rates and resamples on the fly.
