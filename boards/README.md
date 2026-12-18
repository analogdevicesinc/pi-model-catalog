# Boards

Each folder here supports one development kit: it runs a catalog entry's prebuilt firmware on the kit and builds that firmware from source. The folder name is the kit's target id, and an entry that supports the kit ships `arm/prebuilt/<entry>_<target-id>.elf` with a `.json` sidecar.

| folder | kit | to run a prebuilt image | to build one |
|---|---|---|---|
| `alif-e8/` | Alif Ensemble E8 development kit (DK-E8) | SEGGER J-Link software, `pip install pylink-square` | `python3 boards/alif-e8/build.py <domain>/<entry>` (fetches the Arm GNU Toolchain, ExecuTorch and the CMSIS packs on first use), Python 3.10+ |

See each folder's README for usage and the list of supported entries. The code here is under the Apache License 2.0 (`LICENSE`); each folder's `NOTICE` lists the third-party code its images contain.
