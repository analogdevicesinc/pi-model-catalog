# python/

Laptop demo + tiny architecture.

```bash
python3 -m pip install -r requirements.txt
python3 demo.py
```

Reads `../input/noise_ref_16k.wav`, runs the DeepANC net in 16-sample streaming blocks (1 ms), predicts anti-noise, convolves the reference through a fixed primary-path IR to simulate what the earcanal hears, and prints the achieved attenuation in dB.
