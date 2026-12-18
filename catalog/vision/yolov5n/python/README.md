# YOLOv5n: laptop demo

```bash
python3 -m pip install -r requirements.txt
python3 demo.py
```

The demo runs `../weights/yolov5nu_dynamic.onnx` with onnxruntime. It letterboxes the bundled `../input/street_654e1dbd150d1887.jpg` to 640 on the long side (rectangular, padded to a multiple of 32), runs detection, and prints each detected box with its COCO class label and confidence.

`../weights/yolov5nu_dynamic.onnx` is the checkpoint exported to an fp32 ONNX graph (opset 20) with the input height and width left free, so a photo runs at its own aspect ratio. Its input `images` is [1, 3, h, w], RGB scaled to [0, 1]; `output0` is [1, 84, anchors]: per anchor the box centre x, centre y, width and height in input pixels, then the 80 class scores, with no NMS applied. `model.py` does the letterbox, the decode and the NMS in NumPy and OpenCV, so the demo needs no PyTorch. `../weights/yolov5nu.pt` is the upstream checkpoint both ONNX files were exported from.

`../weights/yolov5nu.onnx` is the same checkpoint as `yolov5nu.pt` exported to an fp32 ONNX graph (opset 20) for runtimes that take ONNX. Its input `images` is [1, 3, 640, 640], RGB scaled to [0, 1]. `output0` is [1, 84, 8400]: per anchor the box centre x, centre y, width and height as fractions of the 640 input side, then the 80 class scores after the sigmoid, with no NMS applied. The demo does not use it.

Flags:
- `--conf 0.3`: confidence threshold (default 0.25).
- `--iou 0.7`: NMS IoU threshold.
- `--json`: machine-readable output.
