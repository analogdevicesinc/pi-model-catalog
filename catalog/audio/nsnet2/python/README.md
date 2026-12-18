# python/: laptop demo

Three files: `model.py` (NSNet2 architecture), `stft.py` (STFT and overlap-add iSTFT) and `demo.py` (entry point).

```bash
python3 -m pip install -r requirements.txt
python3 demo.py
```

Runs noise suppression on the bundled `input/noisy_cafe.wav` and writes `enhanced.wav`, then prints RMS and mask statistics. The trained mask is sparse: most bins are closed and the ones carrying signal are kept, so the average mask gain reads low (0.096 on that clip) while the energy-weighted gain is 0.70.

## Files

- `model.py`: ~1.9 M-param NSNet2 (2x GRU + linear sigmoid mask).
- `stft.py`: periodic-Hann STFT and overlap-add iSTFT, no centering.
- `demo.py`: loads noisy WAV, runs frame-by-frame STFT masking, overlap-add reconstruction, writes enhanced WAV, prints RMS + gain stats.
- `requirements.txt`: torch, numpy, soundfile.
