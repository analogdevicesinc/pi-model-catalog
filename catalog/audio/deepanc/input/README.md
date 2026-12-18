# Demo input

`noise_ref_16k.wav`: 3 seconds of synthetic hearable-scenario noise at 16 kHz mono, PCM16:

- a slow-vibrato engine rumble around 55-80 Hz,
- HVAC-style pink noise shaped below 400 Hz with a ~120 Hz tonal peak,
- mid-band office babble envelope-modulated at 1-2 Hz.

The mix matches what a feedforward reference mic clipped to an over-ear cup would pick up in a commute or open-office scenario: low-frequency, tonal and slowly varying, which is the part of the band a feedforward loop can do something about.

It is also easy: narrowband, tonal and generated, so a forecaster with a 16-sample receptive field and a GRU tracks it far more readily than real noise. The demo reads much more attenuation on this clip than the same checkpoint reaches on held-out recorded noise, both with the anti-noise emitted one hop late as the firmware does. Plan against the corpus figure in the entry README, not the demo clip.

Four more single-scenario clips ship beside it, 4 s each at 16 kHz mono PCM16 and generated the same way. None is a recording: `noise_engine.wav` has almost no energy above 4 kHz, which no microphone produces. Each is dominated by the band its name implies, and the attenuation the demo reads on it follows from that band:

| file | where its energy sits | steadiness | attenuation |
|---|---|---|---|
| `noise_engine.wav` | mostly below 100 Hz, the rest up to 300 Hz, tonal | slowly varying | highest of the four |
| `noise_hvac.wav` | below 300 Hz, with a 120 Hz tone | slowly varying | high |
| `noise_fan.wav` | almost all below 100 Hz | steady | high |
| `noise_babble.wav` | mostly above 1 kHz, much of it above 4 kHz | non-stationary | none |

`noise_babble.wav` is the counterexample. Its energy is high-band and it moves too fast to forecast across the 16-sample hop, so the controller leaves it alone rather than adding to it. That is the correct answer, and it is what feedforward ANC does with anything outside the low, slowly varying band.

All five clips are generated. No corpus is drawn on and none is redistributed here, so they carry the catalog's own licence.
