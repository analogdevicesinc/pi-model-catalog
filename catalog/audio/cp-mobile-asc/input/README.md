# Demo input

Eight mono clips at 16 kHz, 16-bit PCM. The first four each hold one of the 30 sound classes and are what the demo is meant to be judged on. The last four hold audio from outside the taxonomy and show what a closed-set head does when the right answer is not on the list.

## Labelled events

Each is the loudest second of a Freesound recording from the FSD50K evaluation set, by an uploader whose recordings were not used to train or select the model. `glass_breaking.wav` is the whole recording, which is 0.864 s long; the demo pads it to one second.

| file | class | source | uploader | licence | top-1 the model returns |
|---|---|---|---|---|---|
| `dog.wav` | `dog` | [Freesound 274471](https://freesound.org/s/274471/) "Dog Barking" | nick121087 | CC0 1.0 | `dog` 0.9446 |
| `coughing.wav` | `coughing` | [Freesound 146873](https://freesound.org/s/146873/) "Male sick cough" | tgfcoder | CC0 1.0 | `coughing` 0.9945 |
| `knock.wav` | `knock` | [Freesound 181923](https://freesound.org/s/181923/) "Door Knocks.wav" | CapsLok | CC0 1.0 | `knock` 0.9925 |
| `glass_breaking.wav` | `glass_breaking` | [Freesound 267889](https://freesound.org/s/267889/) "Breaking-Glass.wav" | wjl | CC0 1.0 | `glass_breaking` 0.9918 |

Each filename names its true class, so a run either agrees with it or does not.

`dog.wav` is the default `python3 demo.py` input.

## Out-of-taxonomy clips

None of the 30 classes covers music, speech or road traffic, and the head has no reject option, so each of these still returns a top-1.

| file | what it is | source | licence | top-1 the model returns |
|---|---|---|---|---|
| `scene_music.wav` | harmonica, 2 s | [Freesound 233214](https://freesound.org/s/233214/) "harp3.wav", uploader smuz | CC0 1.0 | `car_horn` 0.7017 |
| `scene_speech.wav` | read speech, 3 s | LibriSpeech test-clean utterance 121-121726-0011 (speaker 121), [openslr.org/12](https://www.openslr.org/12) | CC BY 4.0 | `dog` 0.1538 |
| `scene_traffic.wav` | road traffic, 2 s | [Freesound 26792](https://freesound.org/s/26792/) "traffic clip.wav", uploader Walter_Odington | CC0 1.0 | `engine` 0.4465 |
| `ambient.wav` | near-silent lead-in, 2 s at -57.6 dBFS | the first 2 s of [Freesound 30174](https://freesound.org/s/30174/) "glass_slide_on_acoustic_guitar_2.wav", uploader UncleSigmund | CC0 1.0 | `wind` 0.0908 |

Speech and room tone score low, but music can score as high as a real event: the harmonica reads as a car horn at 0.70. A confidence threshold does not separate these from the labelled clips, so a product that has to reject audio outside the taxonomy needs a rejection stage of its own.

Anything longer than 1 second is cropped to the first 100 mel columns, so only the opening second of the longer clips is scored.

LibriSpeech is by Panayotov, Chen, Povey and Khudanpur, from LibriVox audiobooks, and is used under CC BY 4.0. The Freesound clips are dedicated to the public domain under CC0 1.0 by their uploaders.
