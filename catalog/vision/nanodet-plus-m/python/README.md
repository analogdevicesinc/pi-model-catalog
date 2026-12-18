# NanoDet-Plus-m: Python demo

```bash
python3 -m pip install -r requirements.txt
python3 demo.py                     # uses ../input/dog.jpg
python3 demo.py path/to/my.jpg      # any JPG/PNG
python3 demo.py --json              # structured output
```

Prints detected COCO objects with class, score, and bbox (original image pixels). The score threshold is 0.35 and the NMS IoU is 0.6, for the command line and for `run()` alike; tune with `--score 0.2` for dense scenes or `--score 0.5` to trim false positives.

The demo loads the upstream ONNX weights from `../weights/nanodet-plus-m_320.onnx` and runs on CPU via `onnxruntime`. The prebuilt ExecuTorch `.pte` is under `../arm/prebuilt/`.
