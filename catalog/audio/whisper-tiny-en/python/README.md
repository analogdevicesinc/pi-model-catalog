# Whisper-tiny.en: Python demo

```bash
python3 -m pip install -r requirements.txt
python3 demo.py
```

The `openai/whisper-tiny.en` checkpoint is bundled under `../weights/hf/` (git-lfs); the demo loads it offline from there (run `git lfs pull` if missing). Nothing is downloaded at runtime. The demo pads or truncates the input audio to 30 s, runs the encoder-decoder pipeline under `torch.inference_mode()`, and prints the transcription.

Pass `path/to/your.wav` to transcribe your own audio.
