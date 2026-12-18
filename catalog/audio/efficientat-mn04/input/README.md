# Demo input

Seven mono clips. The laptop demo resamples whatever it is given to 32 kHz; the DK-E8 image reads WAVs at 32 kHz.

Six of the clips start below that rate, at 22.05 kHz or 16 kHz, so upsampling leaves the top of the model's mel range empty; `event_dog_32k.wav` is one of them resampled. AudioSet, which these weights come from, is 32 kHz throughout. A clip recorded at 32 kHz shows the tagger with its full band populated.

| file | what it is | top AudioSet tags |
| --- | --- | --- |
| `event_dog.wav` (default) | recorded dog bark, Freesound 361544 from the FSDKaggle2018 evaluation set, CC0 1.0, 4 s at 22.05 kHz | Animal, Dog, Bark, Domestic animals/pets |
| `event_glass_breaking.wav` | recorded glass smash, Freesound 376462 from the FSDKaggle2018 evaluation set, CC0 1.0, 4 s at 22.05 kHz | Chink/clink, Glass, Breaking, all at low confidence for a short transient in a 4 s clip |
| `scene_speech.wav` | recorded speech, LibriSpeech dev-clean 1272-135031-0011 peak-normalised, CC BY 4.0, 3.18 s at 16 kHz | Speech, Speech synthesizer, Narration/monologue, Male speech |
| `scene_music.wav` | a synthesised plucked string (Karplus-Strong) playing G3, B3, D4, G4, not a recording of an instrument, 2 s at 16 kHz | Music, Synthesizer, Musical instrument |
| `event_baby_cry.wav` | a synthesised harmonic tone whose pitch follows a cry-like contour (three bursts rising from 380 Hz to 520 Hz and back, with vibrato), not a recorded cry, 2 s at 16 kHz | Sine wave, Theremin, Music, all at low confidence |
| `event.wav` | synthesis: a 500 to 4000 Hz rising chirp under a broadband noise burst, 2 s at 16 kHz | Music, Plop, Sound effect, Synthesizer |
| `event_dog_32k.wav` | `event_dog.wav` resampled to 32 kHz with the demo's linear resampler and stored as 16-bit PCM: the default input of the DK-E8 image | the same tags as `event_dog.wav` |

`scene_music.wav`, `event_baby_cry.wav` and `event.wav` are generated from code at fixed seeds and carry no recorded audio. `event_baby_cry.wav` and `event.wav` carry no recorded event. The tagger's answer on them is the point: a synthesised contour reads as a musical tone, not as the class the contour imitates.

The int8 programs in `arm/npu/` take their activation ranges from 200 CC0 FSD50K development-set clips, one 2 s window each, none of them bundled here. Their file names are in each program's manifest.
