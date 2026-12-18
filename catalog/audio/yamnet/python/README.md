`demo.py` - tag a 16 kHz mono clip with YAMNet (int8 ONNX via onnxruntime). Runs the log-mel frontend + MobileNetV1 over 0.96 s patches and reports the AudioSet top-K tags, the mean-pooled 1024-D embedding, and the top tag of each patch. Run `python3 demo.py [clip_16k.wav]`. It loads the committed `weights/yamnet_int8.onnx` and never downloads.

`model.py` - the same network in PyTorch with fp32 weights from `weights/yamnet.safetensors`, and the log-mel front end as numpy (`log_mel_patches`). `YAMNet.forward` takes one `[1, 1, 96, 64]` patch and returns logits `[1, 521]` and the embedding `[1, 1024]`; it is the graph the Ethos-U85 program is compiled from. Needs `torch` and `safetensors`.

```python
import soundfile as sf, model
wav, _ = sf.read("../input/music_16k.wav", dtype="float32")
scores, emb = model.scores(model.load_yamnet(), model.log_mel_patches(wav))
```
