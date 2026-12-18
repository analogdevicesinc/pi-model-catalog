# XLSR: laptop demo

```bash
python3 -m pip install -r requirements.txt
python3 demo.py                 # default sample, ../input/cat.jpg
python3 demo.py image.jpg       # your own image
```

`demo.py` builds a 512x512 reference from the image, degrades it to a 128x128 low-res input (area downsample), runs XLSR to upscale x4, and reports the PSNR of the super-resolved image against the reference beside the bicubic baseline. `--out sr.png` saves the super-resolved image.
