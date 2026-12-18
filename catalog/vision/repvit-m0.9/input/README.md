# Demo input

Two bundled images, both Pexels photographs reused byte-identically from the catalog's other vision entries, plus a reduced copy of the dog for the DK-E8 image in `alif-e8/`.

| File | Source | Licence | Top-3 from `demo.py` |
|---|---|---|---|
| `cat.jpg` | ginger tabby cat portrait, [Pexels 34634567](https://www.pexels.com/photo/close-up-portrait-of-a-ginger-tabby-cat-34634567/) by [Anderson Martins](https://www.pexels.com/@anderson-martinsz/), byte-identical to the `ginger-cat.jpg` of the catalog's classifier entries | [Pexels licence](https://www.pexels.com/license/), free for commercial use, no attribution required | `tiger cat` (64.9%), `Egyptian cat` (25.8%), `tabby` (2.8%) |
| `dog.jpg` (default) | [Pexels 33757042](https://www.pexels.com/photo/adorable-golden-retriever-puppy-sitting-outdoors-33757042/) by [Haberdoedas Photography](https://www.pexels.com/@haberdoedas/) | [Pexels licence](https://www.pexels.com/license/), free for commercial use, no attribution required | `golden retriever` (97.0%), `Labrador retriever` (0.8%), `beagle` (0.2%) |
| `alif-e8/golden-retriever-small.jpg` | `dog.jpg`'s Pexels photograph (ID 33757042) reduced to 400x300, byte-identical to `catalog/vision/mobilenetv3-large/input/alif-e8/golden-retriever-small.jpg`; the default input of the DK-E8 image (`boards/alif-e8/run.py`); `run.py` refuses an image larger than the board image's input buffer and names the largest size it takes | [Pexels licence](https://www.pexels.com/license/), free for commercial use, no attribution required | `golden retriever` (97.2%), `Labrador retriever` (0.7%), `beagle` (0.2%) |

Both photographs are in the int8 calibration set: the ginger cat as itself and the dog as the classifier gallery's `golden-retriever.jpg`, a different encoding of the same Pexels photograph. The other 208 calibration photographs do not ship; they are credited in this entry's `NOTICE`. The int8 agreement figures in `../performance.yaml` are measured on photographs outside that set.

Replace with any RGB image. The demo handles arbitrary sizes: it applies timm's eval transform (resize shortest side to 235, center-crop 224x224, ImageNet normalization, bicubic).
