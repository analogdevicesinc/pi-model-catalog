# Demo inputs

Three images. The demo centre-crops each to a square, builds a 512x512 reference, degrades it to a 128x128 low-res input, and upscales x4.

| File | What it is | Source and terms |
|---|---|---|
| `cat.jpg` (default) | 512x512 photograph of a tabby cat lying on a blanket: Open Images V7 image b8c0ae4efd87781b, [Flickr photograph](https://www.flickr.com/photos/aschaf/15392704144) by [Andrea Schaffer](https://www.flickr.com/people/aschaf/), centre-cropped and resized | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/); credit Andrea Schaffer, as in this entry's `NOTICE` |
| `street.jpg` | 512x384 urban scene drawn with Pillow: flat-shaded buildings, dashed centre line. It shares a filename with the detector entries' `street.jpg` and is not the same image | rendered in this repository from PIL primitives and a fixed-seed RNG, CC0-equivalent |
| `face.jpg` | 256x256 cartoon face drawn with Pillow: filled ellipses, hard edges | rendered in this repository from PIL primitives and a fixed-seed RNG, CC0-equivalent |

Only `cat.jpg` is a photograph. The two drawings are flat regions bounded by hard synthetic edges, which is the content a learned upscaler reconstructs most easily and a fixed interpolation kernel handles worst, so their gain over bicubic runs several times higher than on photographs. `performance.yaml` gives the per-image and photograph figures. Point `demo.py` at your own camera output for a number that describes your content.

None of these three images is in the int8 calibration set. The Ethos-U programs are calibrated on 200 Open Images V7 photographs (CC BY 2.0), credited in this entry's `NOTICE`.
