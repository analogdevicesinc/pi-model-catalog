# Demo input

`speech_noisy_48k.wav`: 3.18 s of 48 kHz mono noisy speech. Built from two parts; `speech_clean_48k.wav` ships in this directory as its clean reference:

- `speech_clean_48k.wav`: LibriSpeech dev-clean utterance `1272-135031-0011`, polyphase-resampled to 48 kHz. Public domain LibriVox source, corpus CC BY 4.0.
- A synthetic babble residual (band-shifted LibriVox copies plus pink noise) built at 16 kHz over the same utterance, upsampled 3x to 48 kHz with `scipy.signal.resample_poly` and added back to the clean 48 kHz signal. SNR ends up close to the 5 dB of the 16 kHz source.

Both halves come from 16 kHz sources, so 99.9 percent of the committed file's energy sits below 8 kHz. It exercises the 48 kHz signal path at the model's own rate, and it does not exercise the band above 8 kHz that separates this model from a 16 kHz enhancer. No bundled fixture does; bring a native 48 kHz recording to see that part of the model work.

Three further clips ship at 16 kHz mono PCM16, 3.18 s each, and the demo resamples them to 48 kHz on load, so there is nothing above 8 kHz in them to restore. All three carry the same LibriSpeech utterance the 48 kHz fixture is built from, over a different background at about +5 dB SNR:

| file | background | measured |
|---|---|---|
| `noisy_cafe.wav` | stationary broadband hiss, 52 percent of its energy above 3 kHz | +4.95 dB SNR, background RMS varying 3.5 percent frame to frame |
| `noisy_keyboard.wav` | transient clicks, crest factor 22 | +5.44 dB SNR, background RMS varying 177 percent frame to frame |
| `noisy_traffic.wav` | stationary rumble, 78 percent of its energy below 300 Hz | +4.99 dB SNR, background RMS varying 5.1 percent frame to frame |

`noisy_cafe.wav` is named for the scene it stands in for, not for what is in it: its background is a stationary broadband hiss rather than recorded multi-talker babble. Every 16 kHz enhancer in this catalog carries a fixture under the same three names, built to the same recipe over the same utterance, but each holds its own noise draw, so numbers across entries compare in kind and not clip for clip.

The backgrounds are generated. Only the LibriSpeech utterance is third-party, public domain LibriVox source under a CC BY 4.0 corpus licence, and no other part of that corpus is redistributed here.

Replace with any 48 kHz mono WAV; `python/demo.py` will resample other rates on the fly.
