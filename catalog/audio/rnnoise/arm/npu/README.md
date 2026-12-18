# Ethos-U85 program

`rnnoise_ethosu85.pte` is the whole network for the Ethos-U85-256 of Alif Ensemble E4 / E6 / E8 (`alif-e8`), one 10 ms hop per call. `rnnoise_ethosu85_manifest.json` and `manifest.json` describe it. No Ethos-U55 program ships.

## What one call computes

```
ifm[1603] = frames[3 x 65] | conv2_hist[2 x 128] | gru1[384] | gru2[384] | gru3[384]
ofm[1441] = gains[32] | vad[1] | conv2_hist[2 x 128] | gru1[384] | gru2[384] | gru3[384]
```

Each convolution runs once per hop over its own three-frame history, which is how the reference C library computes the network. `frames` is the feature of the two previous hops and of this one, oldest first, each feature multiplied by the fixed power of two in `arm/rnnoise_npu.h` (`rnnoise_feat_inv_scale`) so that features and states share one input range; the inverse is folded into conv1's weights. `conv2_hist` is conv1's output for the two previous hops, and the program returns it already advanced by one hop. The application keeps the feature window and copies the state slice of the output, `ofm[33:1441]`, over the state slice of the input, `ifm[195:1603]`, between hops. A fresh stream starts with zero features, zero GRU states and both `conv2_hist` frames at `rnnoise_conv1_rest`, conv1's response to zero input.

In float this is the same function as `python/model.py` over a sliding five-frame window; `arm/app.c` drives it with the offsets in `arm/pre_post.h` and the tables in `arm/rnnoise_npu.h`.

Every operator is one the Ethos-U85 executes: the two convolutions as fully connected layers over their flattened windows, the three GRUs as fully connected layers with sigmoid, tanh, multiply and add, and the two dense heads as one fully connected layer per member of their 1536-wide input, summed. One delegate holds all 320 delegated nodes; the only operators outside it are the quantize on the input and the dequantize on the output.

## Quantization

8-bit activations and 8-bit per-channel weights, PT2E with the Ethos-U quantizer. The activation ranges come from 512 hops of 32 training mixtures, VCTK speech under FSD50K CC0 and CC BY noise, run through this entry's own front end with every state carried hop to hop.

Accuracy against the fp32 checkpoint is in the entry's `performance.yaml`.

## Firmware

`python3 boards/alif-e8/build.py audio/rnnoise` links this program into the DK-E8 firmware image with the ExecuTorch runtime and the board support in `boards/alif-e8/`; `arm/README.md` has the steps.

## Not shipped

- No Ethos-U55 program, so the Ethos-U55-256 and Ethos-U55-128 have no NPU path for this entry.
- No 16-bit-activation program. Built with 16-bit activations under the same toolchain, every sigmoid and tanh of this graph lowers to a table that returns zero, so the program returns zero gains on every hop while the quantized graph it was traced from scores normally on the host.
