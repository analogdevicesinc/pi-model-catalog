# python/: laptop demo

One file matters: `demo.py`. It runs the published DeepFilterNet3 model on a 48 kHz mono WAV and writes the enhanced output next to it.

```bash
python3 -m pip install -r requirements.txt
python3 demo.py
```

Expected output on the bundled `input/speech_noisy_48k.wav`:

```
input:      speech_noisy_48k.wav (3.18 s, -18.23 dBFS)
enhanced:   output_enhanced.wav (-20.96 dBFS)
```

## Files

- `demo.py`: entry point; loads WAV, calls `df.enhance.enhance()`, writes `output_enhanced.wav`.
- `ta_shim.py`: torchaudio-2.0 compatibility stubs so the `deepfilternet` pip package imports cleanly on torch 2.6 and later (the range `requirements.txt` pins). I/O and resampling go through `soundfile` and `scipy`, so every code path the shim stubs out is genuinely unused.
- `requirements.txt`: pins `deepfilternet==0.5.6` and `deepfilterlib==0.5.6`, with `torch`, `numpy`, `soundfile`, `scipy` and `loguru`.

## Notes

- The DFN3 checkpoint and its `config.ini` ship in `../weights/dfn3/DeepFilterNet3/`. `demo.py` loads them from there, so it downloads nothing and runs offline.
- DFN3 is a hybrid DSP+NN model. The DSP stages (STFT, ERB filter bank, complex iSTFT) and the Rust-native deep filter convolution all live inside `libdf`. The Python demo calls through to that; the ARM build re-implements the same DSP in C against the shared audio DSP C code and runs the NN core through ExecuTorch. See `../arm/README.md` for details.
