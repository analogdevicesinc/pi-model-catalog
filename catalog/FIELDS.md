# Entry fields

Every entry carries `format: 3` in its `metadata.yaml` and describes itself in three YAML files and a README, each with one job:

| file | written | holds |
|---|---|---|
| `metadata.yaml` | by hand | what the model is: names, task, interface, licence, provenance, samples, limitations. No measured or derived number |
| `artifacts.yaml` | generated from the shipped files | what ships: every program with its hash, size, NPU, graph placement, memory and fit; the board image; the checkpoint; the capabilities |
| `performance.yaml` | generated from the measurement records | what was measured: latency on silicon and on the simulator, accuracy on the host, the simulator or silicon |
| `README.md` | generated from the three files | the entry's page |

A field that does not apply to an entry is left out rather than set to zero.

## Units

- Clocks are the part's own: the Cortex-M55-HP, the Ethos-U85-256 and the Ethos-U55-256 at 400 MHz, the Cortex-M55-HE and the Ethos-U55-128 at 160 MHz. A cycle count divided by the clock gives the time.
- `ms` is milliseconds per call, the median when the call was repeated.
- Sizes are bytes (`bytes`, `arena`, `method`, `weights`, `cmd_stream`) or KB of 1,024 bytes where the name ends in `_kb`.
- `macs` is multiply-accumulate operations for one call at the declared input shape. FLOPs are 2 x MACs.

## metadata.yaml

| field | meaning |
|---|---|
| `format` | `3`. |
| `id`, `name` | `id` is the folder path under `catalog/`. |
| `headline` | What it does, in one line. |
| `description` | How it works, in one sentence. |
| `intended_use` | What the model is for, in one line: the task and the kind of product or study it suits. A released entry states it. |
| `shows` | What running it shows about the part, in one sentence. |
| `needs_ethos_u85` | `true` when the graph needs operators only the Ethos-U85 runs. |
| `domain`, `task`, `architecture`, `framework` | What the model is. |
| `input` | The program's input tensor: `type`, `shape` (the input of a shipped program), and where they apply `layout`, `sample_rate` (Hz), `channels`, `mean`, `std`, `description`; `features` holds any other fixed fact about the input (mel bands, window length, tokenizer). |
| `output` | What the entry returns: `type`, and where they apply `shape`, `classes`, `threshold`, `sample_rate`, `description`; `details` holds any other fixed fact about the output (tensor order, decode). |
| `post_processing` | The work the Cortex-M55 does around the NPU call, in one line. |
| `streaming` | Present when the application runs frame by frame, one hop per call: `frame_ms` (the window), `hop_ms` (the step between calls), and `budget_ms`, the design budget for one call when the entry publishes one. A call has to finish within the smaller of `hop_ms` and `budget_ms` for the stream to keep up, so `budget_ms` is at most `hop_ms`; the validator warns on one above it. |
| `frontend` | The C front end's framing in input samples, where the program's input shape does not say it alone: `window_samples`, `advance_samples`, `channels`. |
| `quantization.weights`, `scheme`, `calibration` | Format of the checkpoint in `weights/`, which the laptop demo runs; how the device programs were quantized (`ptq`, `qat`, ...); and, when a program's own record does not say, what they were calibrated on (`entry_input`, `corpus` or `generator`). |
| `program_caveats` | Per program file in `arm/npu/`, one line when that program computes less than the model or misses its fp32 reference. |
| `license` | `spdx`, `url`, `tier` (see [Licence](#licence)), and a one-line `note` when the tier needs one. |
| `attribution` | Who made the model, printed as a fixed statement under Source and licence: `kind` is `developed` (developed here), `modified` (based on an upstream model and modified here) or `redistributed` (an upstream model, unmodified); the last two also take `model` and `holder`, the upstream model and its rights holder. |
| `upstream` | `source` (repository, or `trained`), `paper`, `weights` (`upstream-pretrained`, `fine-tuned`, `trained-here`, `synthetic`, `random-init`), `weights_note`, and `training_corpora`: each corpus behind the weights and whether it reached them `upstream`, `here` or only as int8 `calibration` data. For a checkpoint taken from a published release file: `weights_url` (where it is downloaded), `weights_sha256` and `weights_size_bytes` (of the file as published) and `weights_hf_id` (its Hugging Face repository). A checkpoint a library fetches by name (torchvision, timm, Ultralytics) names the library, its version and the weights tag in `weights_note` instead. |
| `samples` | The files in `input/`: `filename`, a short `label`, an optional one-line `description`; `default: true` marks the one the laptop demo runs. The DK-E8 image's input is the one its sidecar names (`run.default_input`), which need not be a listed sample. |
| `notices` | Notices the card carries as fixed text, such as the one on a model whose output is AI-generated. Present only in the entries that have them, and the validator checks the wording. |
| `use_restrictions` | Uses the model must not be put to, as fixed sentences. Present only in the entries that have them, and the validator checks the wording. |
| `limitations` | Up to five one-line limitations that change a decision. |
| `references`, `related`, `tags` | Citations, related entries, search tags. |
| `status` | `built`: everything listed ships. `wip`: runs, still under development. `seed`: a scaffold whose fields are drafts; the scaffolder writes it. The validator also accepts `planned`, `stable` and `deprecated`, which no entry uses. | <!-- catalog-lint: allow roadmap -- names a status value the validator accepts, not a plan -->

Keys appear in the order of the table above, and an entry in another order is refused. Required in every entry: `format`, `id`, `name`, `headline`, `description`, `shows`, `domain`, `task`, `architecture`, `framework`, `input`, `output`, `quantization`, `license`, `upstream`, `samples`, `limitations` and `status`, and `intended_use` in every released entry. The others are present only where they apply.

## artifacts.yaml

| field | meaning |
|---|---|
| `model.params`, `model.macs` | Parameter count and MACs per call, measured on the shipped graph. |
| `model.act_peak_mb` | Peak activation memory, measured: the largest single layer output plus the graph inputs, in MiB of 2^20 bytes (a lower bound, since overlapping lifetimes are not added). |
| `app.state_bytes` | Bytes of state the C application carries from one call to the next. |
| `programs[]` | One row per program in `arm/npu/`. |
| `.file`, `.sha256`, `.bytes` | The program file, its hash and its size. |
| `.npu`, `.core`, `.clock_mhz` | The NPU it is compiled for, the Cortex-M55 that NPU is attached to (absent for the Ethos-U85, which the cores share) and the NPU clock. |
| `.quant` | Numeric format: `int8-sym-per-channel` (8-bit weights and activations, weights symmetric per output channel), `int8-sym-per-tensor` (the same with one weight scale per tensor) or `a16w8-sym-per-channel` (16-bit activations, 8-bit weights symmetric per channel). |
| `.input_shape`, `.input_size` | The program's input tensor; `input_size` on an entry with one program per input size. |
| `.build_default` | The program the entry's C build links. |
| `.graph` | `partitions` (NPU partitions), `npu_ops` (graph nodes delegated to the NPU), `cpu_ops` (operator calls the Cortex-M55 runs per inference, including the quantize and dequantize at a float input or output), and the operators left on the Cortex-M55 that do arithmetic (`cpu_compute_ops`, `cpu_operators`). One partition and no compute operators means the whole graph runs on the NPU. |
| `.memory` | `mode`: `Sram_Only` (everything in on-chip SRAM) or `Shared_Sram` (weights and command stream read in place from MRAM); `arena` (NPU working memory), `method` (ExecuTorch method memory), `weights`, `cmd_stream`, in bytes. |
| `.fit` | `verdict` (see [Fit](#fit)), `placement` (`fits_as_shipped`, `fits_shared_sram`, `fits_at_resolution`, `no_fit`), `on_chip_kb` (the on-chip SRAM the program occupies) and `external_ram`. |
| `.calibration`, `.toolchain` | The calibration data (`entry_input`, `corpus` or `generator`) and its size; the ExecuTorch and Vela versions. |
| `board_images[]` | The prebuilt DK-E8 image under `arm/prebuilt/`, its hash, the program it runs, its memory layout, and `needs_full_sram: true` when it uses all 8 MiB of SRAM, so the kit's SRAM1 must be powered. |
| `files[]` | The shipped files in `weights/`, `arm/prebuilt/` and `arm/cpu/` that no other section lists (checkpoints, the Cortex-M CPU programs, and CPU programs for other runtimes), with hash and size. |
| `capabilities` | What the entry shows about the part, each by a fixed rule: `npu-whole-graph` (the board program runs whole on the NPU), `fits-sram`, `needs-ethos-u85`, `streaming`, `real-time` (a measured call fits the stream's hop, and its budget when it has one), `multi-resolution` (one graph shipped at several input sizes), `low-power-core` (an Ethos-U55-128 program for the Cortex-M55-HE ships without a caveat). |

### Fit

`fit.verdict` is `yes` when all of these hold, and `no` otherwise:

1. The program's NPU regions fit the 8,192 KB on-chip SRAM window: the arena, plus the weights and command stream unless the program reads them in place from MRAM.
2. Its ExecuTorch method memory fits what the window has left, or the DTCM of the core the NPU is attached to: 1,024 KB on the Cortex-M55-HP (which also runs the Ethos-U85), 256 KB on the Cortex-M55-HE.
3. When the program reads its weights and command stream from MRAM, they fit the 5,632 KB of MRAM.
4. The program file fits the MRAM it boots from.

The 9,984 KB SRAM total of the part includes memory private to each core and is not the limit used here.

### Program manifests

Each program in `arm/npu/` has a JSON manifest beside it that Vela's sizes come from. Its `sizes.sram_bytes` is the sum of `cmd_stream_bytes`, `weights_bytes`, `arena_bytes` and `runtime_bytes`, the whole program resident, whatever `vela.memory_mode` says; `sizes.nvm_bytes` is `cmd_stream_bytes + weights_bytes`. Under `Shared_Sram` the weights and command stream are read in place from MRAM, so the on-chip share is the arena and the method memory alone, which is what `fit.on_chip_kb` in `artifacts.yaml` states.

## performance.yaml

### latency

Each row is one program measured one way. Every row has the same keys, plus the keys its kind adds.

| field | meaning |
|---|---|
| `program`, `program_sha256` | The program measured, bound to its bytes. |
| `npu` | `ethos-u85-256`, `ethos-u55-256` or `ethos-u55-128`. |
| `measured_on`, `device` | `silicon` on `alif-e8`: an Alif Ensemble E8 on the DK-E8 kit. `fvp` on `corstone-fvp`: the Arm Corstone Fixed Virtual Platform, a simulator that models the NPU's cycles; its Cortex-M55 is not cycle-accurate, so the CPU share of a call reads lower than on silicon. |
| `scope` | `whole_call`: one call of the program, NPU and Cortex-M55 together, input quantize and output dequantize included; the application's own pre- and post-processing is not. `npu_only`: the NPU's cycles alone. Compare rows of the same scope only. |
| `clock_mhz`, `ms` | The clock the time is at, and the time. |
| `cycles` | `{npu, cpu, call}`, null where the run does not give that count: a silicon NPU-only run counts `npu`; a silicon whole call counts the Cortex-M55-HP cycles of the `call`; the simulator counts `npu` and `cpu` apart. |
| `calls` | On silicon rows: how many calls the median is over. One call is the first of the run, so its caches start cold. |
| `input`, `memory_layout` | On silicon whole calls: the bundled input the board ran and the image's memory layout. Every layout (`zoneAB`, `full8`) holds the whole program in on-chip SRAM, so a program whose `memory.mode` is `Shared_Sram` in `artifacts.yaml`, which ships to read its weights and command stream from MRAM, was timed with them in SRAM, like the `sram_staged` NPU-only rows. |
| `frontend` | On a silicon whole call, when the image's application times it: the Cortex-M55 work the application does per window before the call (for an audio entry, the level gate and the feature computation), timed on the same run with the core's cycle counter. `cycles` is the median over `windows` windows of the bundled input, `ms` is `cycles` at the row's clock. When the application's windows differ in cost (a first window that computes every feature frame, later ones that compute only the new frames), `max_cycles` and `max_ms` give the slowest window of the same run. |
| `placement`, `reference_check` | On silicon NPU-only rows: `sram_staged` (the whole program was staged in SRAM for the run) and how the NPU's output compared with the reference model of the quantized graph (`bit-exact`, `within-lsb` or `weak`, over `elements` values and `inputs` inputs). |

### accuracy

| field | meaning |
|---|---|
| `id`, `metric`, `unit`, `value` | One measured figure. |
| `model` | `fp32` (the fp32 model), the program file it was measured on, or the checkpoint file in `weights/` when the checkpoint is an integer format. |
| `data`, `n` | What it was measured on, and how many items. |
| `measured_on`, `source` | `host`, `fvp` (the program run on the Corstone FVP) or `silicon`; `measured` here or `upstream` as the authors report it. |
| `headline` | `true` for the figures an entry is judged by; `false` for breakdowns and secondary sets. |
| `vs_fp32`, `verdict` | On a program row: the fp32 row it compares with, and whether the program is usable against it. |
| `baselines` | What a do-nothing answer scores on the same data, and whether the model beats it. |

## Licence

`license.spdx` is an SPDX expression, a `LicenseRef-` name defined in the folder's `LICENSE`, or `unspecified`. A name such as `LicenseRef-ADI-MIT-NCRE` is a modified licence: a permissive base licence applied to the whole entry with one added term (non-commercial, research-only or share-alike), whose text heads the folder's `LICENSE`; `license.note` repeats the term in one line. `license.tier` sums up what the licence and the training data allow:

- `commercial`: a permissive licence, and no training-data term reaches the weights beyond attribution.
- `restricted`: a permissive licence for the code, but a corpus the weights were fitted on adds a non-commercial or share-alike term, so nothing grants commercial use of the weights.
- `copyleft`: the licence is GPL, AGPL or CC BY-SA; commercial use is allowed under its share-alike obligations.
- `research`: the licence is non-commercial or grants nothing, or the weights come from research-only training data.

A corpus the weights were fitted on that publishes no terms does not set the tier: `license.note` says so, and the entry may declare `commercial` or take the strict reading and declare `restricted`. A corpus behind an upstream checkpoint whose terms are non-commercial is disclosed on the entry's page without setting the tier, because whether those terms reach trained weights is not settled. The folder's `LICENSE` is the authority; the tier is a summary of it.
