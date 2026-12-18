# Upstream runtime

`llm.h` is `runtime/llm.h` from [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) at commit `97018d50c9dd73cf1fec78a11f9f0c44563b9bff`, unmodified. sha256 `866756e03a06e03862930c74e148791f645acac70c00108fff449901dfa291cf`. It is MIT licensed; the text is the first block of the root [`LICENSE`](../../LICENSE).

Nothing includes it directly. `arm/llm_cfg.h` is the one place it is configured, for the firmware and for the host reference `python/tiny_slm/ref/slm_ref.c`:

- `LLM_INT8_ACT`: int8 activations for every staged matvec.
- `LLM_PROFILE` with `LLM_PROFILE_NOW`: the input, attention, FFN, PLE and head cycle buckets.
- `expf` and `erff` mapped to `slm_expf` and `slm_erff` (`arm/fastmath.c`) when `SLM_FAST_MATH` is 1.

The firmware plugs in through the model's hooks and staging helpers: `Model::layer_matvec` (Helium int8 matvec, `arm/kernels/kern_dispatch.c`), `Model::head_matvec` (Cortex-M55 or Ethos-U85 head, `arm/head.c`) and `llm_stage_core_int8_alloc` (core staged to int8 in DTCM, `arm/model.c`). `arm/forward_e8.c` is a copy of `llm_forward` with a row-major attention loop; building with `SLM_FORWARD_E8=0` calls `llm_forward` from this file instead.

To check or refresh the copy:

```bash
git clone https://github.com/slvDev/esp32-ai /tmp/esp32-ai
git -C /tmp/esp32-ai checkout 97018d50c9dd
diff /tmp/esp32-ai/runtime/llm.h arm/runtime/llm.h && shasum -a 256 arm/runtime/llm.h
```
