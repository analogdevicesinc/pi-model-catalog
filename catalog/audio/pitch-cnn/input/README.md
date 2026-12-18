# Input

Seven 16 kHz mono PCM_16 clips: a known tone, chords, and voices at two ends of the speech range. The tracker is monophonic, so the chord clip is outside what it is built for and is bundled to show what that costs, not as a case it handles.

| file | what it is | what the model reports |
|---|---|---|
| `pitch_tone.wav` | 1.5 s sustained 220 Hz tone with a small vibrato, synthesised with `numpy` (CC0) | 220.27 Hz, all 144 frames voiced |
| `music_tonal.wav` | 2 s of synthesised plucked-string chords, two or three notes sounding at once | one note of the chord at a time, jumping between clusters near 103, 443 and 520 Hz over 57 of 194 frames; the clip median, 102.67 Hz, names only the lowest |
| `speech_voiced.wav` | 3.2 s of read speech, LibriSpeech dev-clean utterance `1272-135031-0011` (speaker 1272) | 116.32 Hz over 125 of 312 frames, the rest being pauses and unvoiced consonants |
| `speakerA_take1.wav`, `speakerA_take2.wav` | the first 5 s of LibriSpeech test-clean utterances `1089-134691-0023` and `1089-134691-0008`, a low-pitched talker (speaker 1089) | 96.04 Hz and 103.83 Hz |
| `speakerB_take1.wav`, `speakerB_take2.wav` | the first 5 s of LibriSpeech test-clean utterances `121-121726-0000` and `121-127105-0033`, a higher-pitched talker (speaker 121) | 181.37 Hz and 151.34 Hz |

The five voice clips are LibriSpeech read speech (V. Panayotov, G. Chen, D. Povey, S. Khudanpur, "LibriSpeech: an ASR corpus based on public domain audio books", ICASSP 2015, https://www.openslr.org/12), Creative Commons Attribution 4.0 International over public-domain LibriVox recordings, trimmed as the table says. `pitch_tone.wav` and `music_tonal.wav` are synthesised and carry no third-party material.

The two pitch ranges are there so a run covers both ends of the speech fundamental. None of these clips sets an int8 activation scale: the programs are calibrated on frames from the training data.

`python3 demo.py <path>` accepts any 16 kHz mono `.wav`; anything at another rate is resampled on load.
