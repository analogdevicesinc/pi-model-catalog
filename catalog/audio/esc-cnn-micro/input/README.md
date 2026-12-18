# Demo input

Four real recordings, each exactly 1 second of 16 kHz mono PCM16, which is the model's own window, so what you hear is what it scores. Each holds a sound from a different corner of the label set: an animal call, an impulsive knock, a click train and a human non-speech sound. Peak-normalised to 0.9.

| file | class | source | uploader | licence |
|---|---|---|---|---|
| `dog.wav` | `dog` | [Freesound 379181](https://freesound.org/s/379181/) | 13GPanska_Dubnova_Magdalena | CC0 1.0 |
| `knock.wav` | `knock` | [Freesound 351144](https://freesound.org/s/351144/), "Triple Knock on Door" | Tombombadil1988 | CC0 1.0 |
| `keyboard_typing.wav` | `keyboard_typing` | [Freesound 380702](https://freesound.org/s/380702/), "typing and click" | vckhaze | CC0 1.0 |
| `coughing.wav` | `coughing` | [Freesound 146873](https://freesound.org/s/146873/), "Male sick cough" | tgfcoder | CC0 1.0 |

All four are dedicated to the public domain under CC0 1.0 and come from the FSD50K evaluation set, which is this model's test split: no clip and no Freesound uploader among them is in the training or validation data. Each is the one second of its clip with the most energy. Each clip carries exactly one of the 30 classes, and of the clips that do, it is the one the model separates most clearly from its second choice, so these four show the model at its best rather than its typical case.

`dog.wav` is the default `python3 demo.py` input.

All four hold a sound the taxonomy has a name for, so none of them shows the closed set. The head has 30 classes and no "none of these", so audio outside the taxonomy, speech included, is still given one of the 30 names. Drop any other clip in here to see that for yourself.
