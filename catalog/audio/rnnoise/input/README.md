# Input samples

- `noisy_48k.wav`: 2.0 s, 48 kHz mono, 16-bit PCM. The first 2 s of real LibriSpeech dev-clean utterance `1272-135031-0011` (`speech_clean_48k.wav` in this directory, which `generate_input.py` reads) mixed with pink noise at ~5 dB SNR. RNNoise is a *speech* denoiser, so the sample is real noisy speech: it exercises the speech/noise band classifier the way the model was trained to operate.
- `clean_48k.wav`: the speech component of `noisy_48k.wav`, after the identical peak-limiting factor, so it is the ground truth for that exact mixture. The demo picks it up automatically and reports the SI-SDR of the denoised output against the SI-SDR of the untouched input: 8.0 dB against 5.0 dB, so the model is worth +3.0 dB here. Without it the demo can only report that the output got quieter, which a volume control also achieves. It also runs as an input on its own, which is the fastest way to see whether the model damages speech it should leave alone: the output comes back 0.24 dB quieter overall.
- `enhanced.wav`: the denoised result for `noisy_48k.wav`, committed so the before and after can be heard side by side without running anything. It is an output, not an input, so it is not offered as a sample: denoising it again answers no question.

Source: LibriSpeech dev-clean (Panayotov, Chen, Povey and Khudanpur, ICASSP 2015; <https://www.openslr.org/12>), CC BY 4.0, built from public-domain LibriVox recordings. The corpus itself is not distributed with the catalog. The noise is generated, not recorded.

Regenerate the noisy input with:

```bash
python3 generate_input.py
```
