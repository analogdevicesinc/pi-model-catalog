# Demo input

`real_yes.wav` and `real_no.wav`: two recordings from the Google Speech Commands v2 official test split, copied in unmodified at 1.0 s, 16 kHz mono PCM_16. They are `yes/bb05582b_nohash_3.wav` and `no/bb05582b_nohash_3.wav`, the first clip of each of those two words in `testing_list.txt` order and both from speaker `bb05582b`, picked by that rule rather than by what the model does with them. They peak at 0.64 and 0.69. Corpus licence CC BY 4.0. `python/demo.py` reads `real_yes.wav` when you pass it no argument; the shipped checkpoint returns `yes` for it and `no` for `real_no.wav`.

Each of those is one clip, so read the per-class recall in `performance.yaml` beside the confidence. A single confident clip shows what a correct answer looks like, not how often the answer is correct.

`sc_yes.wav`, `sc_no.wav`, `sc_stop.wav` and `sc_up.wav`: four more recordings from the same Speech Commands v2 official test split, copied in unmodified (1.0 s, 16 kHz mono PCM_16), all from a second speaker, `0cb74144`. The speaker is picked by rule: the first speaker hash in sorted order, other than `bb05582b`, with a test-split clip of each of the four words; each file is that speaker's first clip of the word in `testing_list.txt` order. Corpus licence CC BY 4.0. Like `real_yes.wav` and `real_no.wav`, they are part of the test split the published accuracy is measured on.

| file | corpus file | speaker | licence |
|---|---|---|---|
| `sc_yes.wav` | `yes/0cb74144_nohash_2.wav` | `0cb74144` | CC BY 4.0 |
| `sc_no.wav` | `no/0cb74144_nohash_4.wav` | `0cb74144` | CC BY 4.0 |
| `sc_stop.wav` | `stop/0cb74144_nohash_1.wav` | `0cb74144` | CC BY 4.0 |
| `sc_up.wav` | `up/0cb74144_nohash_2.wav` | `0cb74144` | CC BY 4.0 |

The shipped checkpoint returns `yes`, `stop` and `up` for three of them with high confidence. For `sc_no.wav` it returns `no` with `go` a close second: `no` and `go` differ mainly in their first consonant, and `no` is the keyword with the lowest per-class recall in `performance.yaml`.

`synth_tone.wav`: 1 s of synthetic audio at 16 kHz mono, PCM16, generated with numpy: a 300 Hz tone with harmonics under an attack-sustain-release envelope. It contains no speech. The model returns `silence` for it, a non-detection rather than a keyword miss.

`non_command_music.wav` and `non_command_speech.wav` are the two negatives: music, a common false trigger, and speech carrying none of the ten keywords. The model returns `unknown` for both. One clip cannot carry a rate: on longer music the model does answer a keyword on some one-second windows. A 12-way softmax always names a class, so a product on continuous audio needs a confidence floor or a voice-activity gate ahead of the classifier.

| file | source |
|---|---|
| `synth_tone.wav` | Generated with numpy. Catalog licence |
| `non_command_music.wav` | Generated: a Karplus-Strong plucked string playing C-G-Am-F. Catalog licence |
| `non_command_speech.wav` | LibriSpeech dev-clean utterance `1272-135031-0011`, public domain LibriVox source, corpus CC BY 4.0 |

The int8 programs in `arm/npu/` take their activation ranges from 256 one-second windows of the Speech Commands v2 official train list, stratified over the twelve classes and read through the same front end the demo computes. None of the files in this directory is in that set, and no speaker of the validation or test split is.

Drop in any other `.wav` to classify it. It must be 16 kHz mono; longer input is truncated to its first second and shorter input is zero-padded.
