# YOLOv10n: laptop demo

```bash
python3 -m pip install -r requirements.txt
python3 demo.py
```

The demo runs `../weights/yolov10n_dynamic.onnx` with onnxruntime. It letterboxes the bundled `../input/street_654e1dbd150d1887.jpg` to 640 on the long side (rectangular, padded to a multiple of 32), runs detection, and prints each detected box with its COCO class label and confidence.

`../weights/yolov10n_dynamic.onnx` is the checkpoint exported to an fp32 ONNX graph (opset 20) with the input height and width left free, so a photo runs at its own aspect ratio. Its input `images` is [1, 3, h, w], RGB scaled to [0, 1]; `output0` is [1, 300, 6], rows of `[x1, y1, x2, y2, score, class]` in input pixels from the NMS-free one-to-one head. `model.py` does the letterbox, the decode and the NMS in NumPy and OpenCV, so the demo needs no PyTorch. `../weights/yolov10n.pt` is the upstream checkpoint both ONNX files were exported from.

`../weights/yolov10n.onnx` is the same checkpoint as `yolov10n.pt` exported to an fp32 ONNX graph (opset 20) for runtimes that take ONNX. Its input `images` is [1, 3, 640, 640], RGB scaled to [0, 1]. It ends in the NMS-free one-to-one head: `output0` is [1, 300, 6], rows of `[x1, y1, x2, y2, score, class]` with the box corners as fractions of the 640 input side. The demo does not use it.

Flags:
- `--conf 0.3`: confidence threshold (default 0.25).
- `--iou 0.7`: accepted for parity with the other YOLO entries and echoed as `nms_iou_threshold`; the checkpoint's end-to-end head runs no NMS, so it does not change the boxes.
- `--json`: machine-readable output.
