# Demo inputs

Five labelled 224x224 renders ship with this entry, with their label sidecar.

## Source and licence

`synth_gaze_*.png` are renders from the same procedural face generator the shipped checkpoint was fitted with, at seeds 903001 to 903005. Those seeds sit outside the training, validation, held-out and test ranges, so none of the five was trained on. Each carries its true (pitch, yaw) in its filename and in `synth_gaze_truth.json`, which is what lets an error in degrees be measured rather than only that the output is non-zero.

They are drawings, not photographs. They are generated in this repository and ship under the entry's own licence (MIT). `synth_gaze_truth.json` is the label sidecar for the five, not an input.

| File | Source | Item | Licence | Pitch (deg) | Yaw (deg) |
|---|---|---|---|---|---|
| synth_gaze_p+00_y+00.png | this entry's face generator | seed 903001 | MIT | 0 | 0 |
| synth_gaze_p-40_y+00.png | this entry's face generator | seed 903002 | MIT | -40 | 0 |
| synth_gaze_p+40_y+00.png | this entry's face generator | seed 903003 | MIT | +40 | 0 |
| synth_gaze_p+00_y-45.png | this entry's face generator | seed 903004 | MIT | 0 | -45 |
| synth_gaze_p+00_y+45.png | this entry's face generator | seed 903005 | MIT | 0 | +45 |

Transform: each render is drawn at 224x224 with its stated angles and saved as an 8-bit RGB PNG; no other processing.

`synth_gaze_p+00_y-45.png` is what `python/demo.py` runs with no argument.

## Your own frames

The model takes a tight face crop. A whole camera frame shifts the answer by tens of degrees; crop to the face first, for example with `vision/yunet`.
