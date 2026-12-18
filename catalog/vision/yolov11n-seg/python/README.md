# YOLOv11n-seg - laptop demo

```bash
python3 -m pip install -r requirements.txt
python3 demo.py
```

The demo runs `../weights/yolo11n-seg_dynamic.onnx` with onnxruntime. It letterboxes the bundled `../input/street_654e1dbd150d1887.jpg` to 640 on the long side (rectangular, padded to a multiple of 32), runs instance segmentation, and prints each instance with its COCO class label, confidence and mask coverage. It also reports the free-space fraction, and emits a 64x64 obstacle occupancy grid in the result dict. With `--out DIR` it also writes a colorized mask-overlay PNG.

`../weights/yolo11n-seg_dynamic.onnx` is the checkpoint exported to an fp32 ONNX graph (opset 20) with the input height and width left free, so a photo runs at its own aspect ratio. Its input `images` is [1, 3, h, w], RGB scaled to [0, 1]; `output0` is [1, 116, anchors] (box centre x, centre y, width and height in input pixels, the 80 class scores, then 32 mask coefficients) and `output1` the [1, 32, h/4, w/4] mask prototypes. `model.py` does the letterbox, the decode, the NMS and the masks in NumPy and OpenCV, so the demo needs no PyTorch. `../weights/yolo11n-seg.pt` is the upstream checkpoint the ONNX file was exported from.

Flags:
- `--conf 0.3` - confidence threshold (default 0.25).
- `--iou 0.7` - NMS IoU threshold.
- `--out DIR` - write the overlay PNG to this directory (no PNG without it).
- `--json` - machine-readable output.
