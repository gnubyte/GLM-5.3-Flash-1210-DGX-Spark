<h1 align="center">GLM-5.3-Flash 1210 for DGX Spark with TensorFold</h1>

<p align="center">
  <strong>Release Version: 1210</strong>
</p>

<img src=".github/image.jpg" alt="GLM-5.3-Flash 1210 for DGX Spark with TensorFold" width="100%">

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serves **GLM-5.3-Flash** from an EXL3 checkpoint on **1× or 2× NVIDIA DGX Spark** (GB10, `sm_121`, 128 GB unified memory per Spark, `TP=1` via `./start.sh` or `TP=2` over ConnectX-7 RoCE v2 + NFS via `./start-tp2.sh`) using TensorFold's native Zig/CUDA server (`tensorfold-native`), with FP8 paged KV cache, DFlash2 speculative decoding, and vision support.

- **Engine:** [TensorFold](https://github.com/ashhart/TensorFold) commit `81de26f6` + **96 engine patches** ([patches/engine/](patches/engine/)), built in Docker with Zig `0.17.0` for `sm_121`.
- **Dual-path EXL3 (`mcg` + `mul1`):** Automatically detects the loaded checkpoint's codebook at startup (`mcg` vs `mul1`) and dispatches dedicated GB10-tuned prefill, decode, L2 prefetch, and DFlash2 cost-table paths for each.
- **Checkpoints (auto-downloaded from Hugging Face by default):**
  - `QUANT=2.5bpw` (default for both `TP=1` and `TP=2`): [`Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw`](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw) (`mul1` 2.5bpw routed experts + native 5/6-bit `mul1` EXL3 dense/attention/`lm_head`, ~94.8 GiB on disk, ~100.3 GiB in memory at `TP=1` / ~54.9 GiB per Spark at `TP=2`)
  - `QUANT=4bpw` (`TP=2` only): [`Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw`](https://huggingface.co/Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw) (`mul1` 4bpw routed experts + native 5/6-bit `mul1` EXL3 dense/attention/`lm_head`, ~150 GiB on disk, ~81.4 GiB per Spark at `TP=2`)
  - Optional: `MODEL_SOURCE=local` with `MODEL_DIR`

## Spark Swapper's fork

This branch (`spark-swapper-stability`, on `ccfc2be6`) is the recipe as [Spark Swapper](https://github.com/gnubyte/DGX-Spark-Swapper) runs it on a single Spark. A box serving one agent (prompts of 134K-158K tokens, mostly cached) went down hard after 15-35 minutes: no OOM-killer line, no thermal line, the journal simply ends, and the old memory guard never fired. With the old `4.5 GiB` reserve the host kept only about `4 GiB` free. The cause is not proven (a memory spike faster than the guard, a thermal or power cut, or a GB10 firmware fault), so these changes do two things: they give a spike room and something that can still act while the box thrashes, and they make the next crash leave evidence on disk. Nothing here touches `docker/` or `patches/engine/`, so the image tag (`tf.patches`, `d9244d16f2dc` at the defaults) and a built image stay as they were. All defaults below are `TP=1`; `TP=2` keeps its earlier values unless noted.

| Change | Variable (default at `TP=1`) | Why |
| :--- | :--- | :--- |
| Larger host reserve | `MEMORY_RESERVE_GIB=7` (was `4.5`; `TP=2` stays `6.5`) | Unified memory: CUDA allocations come out of system RAM and cannot be swapped, so the engine's reserve is all the host has for a burst. Costs ~2.5 GiB of KV pool (see the table below). |
| Memory guard rewritten ([scripts/memguard.sh](scripts/memguard.sh)) | `MEMGUARD=1`, `MEMGUARD_INTERVAL_S=1`, `MEMGUARD_PANIC_GIB=2`, `MEMGUARD_FLOOR_GIB=3.5`, `MEMGUARD_HOLD_S=2`, `MEMGUARD_PSI_FULL=25` (`0`: no PSI test), `MEMGUARD_PSI_HOLD_S=8` | The old guard forked `docker`, `awk` and `python3` every 2 s and stopped the server gracefully (25-60 s); a thrashing box has neither. The new loop runs bash builtins only (no program per tick), counts memory as the engine does (MemAvailable plus parked per-CPU pages) and reads PSI. Each `/proc` file is read in one pass (`mapfile`) and parsed from memory, and `/proc/zoneinfo` is read every tick only within 1 GiB of the floor (else every `MEMGUARD_SAMPLE_S`): a line-by-line `read` seeks back after every line, which makes `/proc/zoneinfo` regenerate itself under the zone locks for every line. One sample under the panic floor, the floor held `MEMGUARD_HOLD_S`, or PSI `full avg10` held `MEMGUARD_PSI_HOLD_S` SIGKILLs the container's init (then `docker kill`), then runs `./stop.sh` to archive the logs. `memguard.log` holds the reason and a copy of `/proc/meminfo` and `/proc/pressure/memory`. One guard at a time (`.state/memguard.pid`); `./start.sh` on a running server starts it again if it died, and `./stop.sh` ends it. `TP=2` keeps its two-Spark loop (`2.5 GiB` / `4 s` / `2 s`). |
| Evidence that survives a crash | `LOG_DIR/memguard-samples.log`, `MEMGUARD_SAMPLE_S=5`, `MEMGUARD_SAMPLES_KB=8192` | A line every 5 s, and every second under twice the floor: time (UTC), available and MemAvailable KiB, parked KiB, PSI `some`/`full avg10`, the hottest thermal zone and the ACPI fans' rpm (both `0` on a running box is the GB10 fan-controller fault). Outside the run directory, so `./stop.sh` keeps it; moved to `.1` past 8 MiB. Appends are not fsync'd, so the kernel's writeback delay can still lose the last seconds. |
| `CONTEXT=auto` retries the engine's TooMany refusal | `CONTEXT_FIT_MARGIN=0.93`, `PROMPT_CACHE_GIB=1` | At the `7 GiB` reserve the 768K first start leaves too little room for the other 3 streams' fixed parts, and the engine refuses with `--parallel 4 needs X GiB for its other streams' fixed parts ... leaves R GiB`. `start.sh` exited silently on that line (a `grep` under `pipefail`); now it retries once at `floor((R - X - PROMPT_CACHE_GIB - 0.25 GiB) / 6963 bytes x 0.93)` tokens, rounded down to 1024, and keeps that window for the boot in `.state/context-fit.tsv`. The NoStream refusal's retry takes the other streams' fixed parts and the cache out before scaling, so its next start does not meet TooMany. An explicit `CONTEXT` still stops with `E_START`. |
| OOM killer picks the engine | `--oom-score-adj 1000` on every rank | If the kernel's OOM killer runs, the engine (much of whose memory is CUDA memory its RSS may not show) goes first instead of `sshd` or `dockerd`. |
| Optional cgroup limit | `CONTAINER_MEMORY_GIB=` (empty: none; `auto`: MemTotal less `CONTAINER_MEMORY_HOST_GIB=5`; or GiB) | `--memory`/`--memory-swap` for the container. Untested on GB10: whether the driver charges CUDA memory to the cgroup is not known. |
| Video budget | `VIDEO_TOKENS=4096` (`16384`, the engine's default, elsewhere) | `--vision-video-tokens` with `WITH_VIDEO=1` (`64` with `WITH_VIDEO=0`, as before): a video's frames take scratch from the same pool as the KV pages. |
| Admission cap | `MAX_INFLIGHT=PARALLEL+2` (`6`; `0`: no cap, the default elsewhere) | `--max-inflight`: requests past it get HTTP 429 before their body is read, so a burst cannot queue more prompts than the box holds. |
| Heat wait | `TF_HEAT_HIGH=90`, `TF_HEAT_LOW=82` (empty or `0`: off, the default elsewhere) | Before each prompt chunk the engine waits while the hottest thermal zone is over 90 C, until it is at or under 82 C. The GB10's only trip point is critical (~104 C) and its fans are the embedded controller's, not Linux's. |
| Engine PSI governor | `MEMORY_PRESSURE=1` (`TENSORFOLD_MEMORY_PRESSURE=1`; `0`: off, the default elsewhere) | Under memory pressure the engine admits one stream, keeps no new prompt states and sheds its prompt cache; at PSI `full avg10 >= 10` it refuses new requests with 503 until it eases. |
| Optional CPU pinning | `CPUSET=` (empty: every core) | `--cpuset-cpus`, e.g. the GB10's efficiency cores after checking `lscpu`, so the host keeps the performance cores. Untested here. |

Every new setting is in the context-fit key, so a change probes the window again. Tests: `scripts/tests/memguard-guard.sh` (the guard on a planted `/proc`), `scripts/tests/stability-config.sh` (the defaults and the flags), `scripts/tests/memguard-detached.sh` and `scripts/tests/context-retry.sh` (the retry on planted TooMany and NoStream refusals).

A separate GB10 firmware fault can also look like trouble here: after the kernel writes the hardware clock, or after a warm reboot 10-30 s after a long GPU load, the embedded controller's thermal task can fail to restart, leaving the SoC at a ~20 W fail-safe and the GPU near 611 MHz until AC power is removed for a few minutes. Its signs are both fans reading `0` rpm on a running box (`cat /sys/bus/acpi/devices/PNP0C0B:0*/fan_speed_rpm`, also in the samples log) and boots ~1.5x slower (`systemd-analyze`). Give the box a minute or two of idle after heavy GPU work before a reboot.

## Quick Start

```sh
# Single DGX Spark (TP=1, auto-downloads 2.5bpw from HF)
./start.sh            # check Spark, build image, check/download weights, launch server, run smoke test
./stop.sh             # drain and stop container, archive logs (logs/glm53-spark-*.tar.gz)
DRY_RUN=1 ./start.sh  # print the full plan without changing anything

# Two DGX Sparks (TP=2, auto-downloads from HF, weights over NFS from head)
WORKER=spark6 ./start-tp2.sh              # default 2.5bpw (or set WORKER=... in scripts/local.sh)
QUANT=4bpw WORKER=spark6 ./start-tp2.sh   # 4bpw (Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw)
./stop-tp2.sh                             # stop both ranks and archive logs (STOP_NFS=1 removes NFS sidecar)
```

`./start.sh restart` / `./start-tp2.sh restart` rebuilds if needed and restarts cleanly. The OpenAI-compatible API listens on `http://0.0.0.0:8888/v1` (model name `GLM-5.3-Flash`).

## Performance (sparkDash)

All benchmarks below were measured via **sparkDash** on `GLM-5.3-Flash-EXL3-2.5bpw` (`mul1` + native 5/6-bit EXL3) with `KV=fp8` (`KV_PAGES=on`), DFlash2 4-bit drafter, `L2PF=1`, `PARALLEL=4`, and `ABSORB_MMA=1`.

### Single DGX Spark (`TP=1`, 1× GB10)

#### Decode (`GLM-5.3-Flash`, Prose · `temp 1` · `thinking on` · `top_k 20`)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
| :--- | ---: | ---: | ---: |
| **×1** | **44.7** | 44.7 | 243 ms |
| **×2** | **64.7** | 33.4 | 412 ms |
| **×3** | **70.3** | 24.7 | 563 ms |
| **×4** | **76.0** | 20.6 | 712 ms |

#### Prefill (`GLM-5.3-Flash`)

| Context | Prefill tok/s | TTFT | Prompt tokens |
| :--- | ---: | ---: | ---: |
| **4K** | **1,944.0** | 2.42 s | 4,120 |
| **8K** | **1,893.5** | 4.64 s | 8,217 |
| **16K** | **1,872.6** | 9.06 s | 16,411 |
| **32K** | **1,865.0** | 17.88 s | 32,794 |
| **64K** | **1,841.1** | 35.91 s | 65,560 |
| **128K** | **1,801.6** | 73.06 s | 131,096 |
| **256K** | **1,727.6** | 152.05 s | 262,166 |

### Dual DGX Spark (`TP=2`, 2× GB10, ConnectX-7 RoCE v2 + NFS)

#### Decode (`GLM-5.3-Flash`, Prose · `temp 1` · `thinking on` · `top_k 20`)

| Concurrency | Aggregate tok/s | Per-stream tok/s | TTFT |
| :--- | ---: | ---: | ---: |
| **×1** | **57.7** | 57.7 | 198 ms |
| **×2** | **73.8** | 41.1 | 315 ms |
| **×3** | **89.2** | 31.1 | 427 ms |
| **×4** | **96.0** | 26.5 | 544 ms |

#### Prefill (`GLM-5.3-Flash`)

| Context | Prefill tok/s | TTFT | Prompt tokens |
| :--- | ---: | ---: | ---: |
| **4K** | **2,900.4** | 1.65 s | 4,119 |
| **8K** | **2,904.7** | 3.05 s | 8,217 |
| **16K** | **2,956.9** | 5.77 s | 16,408 |
| **32K** | **3,008.1** | 11.13 s | 32,792 |
| **64K** | **2,972.5** | 22.28 s | 65,562 |
| **128K** | **2,920.5** | 45.11 s | 131,096 |
| **256K** | **2,803.4** | 93.74 s | 262,166 |

## Requirements

- **1× NVIDIA DGX Spark** (GB10, 128 GB unified memory, `aarch64`, CUDA 13 driver)
- Docker with NVIDIA Container Toolkit + BuildKit
- Standard host tools: `curl`, `python3`, `flock`, `tar`, `gzip`, `sha256sum`, `nvidia-smi`, `awk` (and `hf` if using `MODEL_SOURCE=download`)
- **Disk:** ~40 GiB for the Docker image, ~105–115 GiB for the checkpoint, ~10 GiB for DFlash2
- **Drafter note:** `incoai/GLM-5.3-Flash-DFlash2` is CC BY-NC-ND 4.0 (non-commercial). For commercial use set `DRAFTER=mtp` or `DRAFTER=none`.

## Memory, Context & Concurrency (`TP=1` vs `TP=2`)

VRAM and system RAM share one 128 GB unified LPDDR5X pool per Spark. The engine budgets from `MemAvailable` plus parked per-CPU pages minus `MEMORY_RESERVE_GIB`. Every stream draws from one shared pool of 512-row FP8 KV pages (`3.40 MiB`/page, `6.80 KiB`/token); `CONTEXT` is the per-request cap (`prompt + max_tokens`).

| Mode / Quant | Model / Spark | Max Context (per request) | Max Concurrent (`PARALLEL`) | Total Shared FP8 KV Pool | Prompt Cache / Reserve |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`TP=1` · `2.5bpw`** (`./start.sh`) | `100.29 GiB` | **`768K`** (`786,432`)\* | **4 streams** (`638 MiB` fixed/stream) | **`~806K` tokens** (`1,574` pages · `5.22 GiB`)\* | `1.0 GiB` / `7 GiB` |
| **`TP=2` · `2.5bpw`** (`./start-tp2.sh`) | `54.86 GiB` | **`1M`** (`1,048,576`) | **4 streams** (`431 MiB` fixed/stream; 4× full `1M`) | **`4.20M` tokens** (`8,196` pages · `27.20 GiB`) | `5.0 GiB` / `6.5 GiB` |
| **`TP=2` · `4bpw`** (`QUANT=4bpw ./start-tp2.sh`) | `81.44 GiB` | **`1M`** (`1,048,576`) | **4 streams** (`455 MiB` fixed/stream; 2× full `1M`) | **`2.77M` tokens** (`5,415` pages · `17.97 GiB`) | `5.0 GiB` / `6.5 GiB` |

\* Measured at the earlier `4.5 GiB` reserve. At `7 GiB` the pool is `2.5 GiB` smaller: about `2.7 GiB` (~800 pages, ~420K tokens at most). The 768K first start then gets the engine's TooMany refusal, and with `PARALLEL=4`, `KV_SHARE=2` and `PROMPT_CACHE_GIB=1` the retry's window works out to about `330K`-`370K` (about `337K` at ~`5.47 GiB` of room and `3 x 638 MiB` of fixed parts; estimated from that arithmetic, not measured), once a boot. Set `CONTEXT` to skip the probe, or `MEMORY_RESERVE_GIB=4.5` for the old window.

- **Prompt cache (`CACHE_FIRST=1`, `KV_SHARE=2` on `TP=1`):** Reserves `PROMPT_CACHE_GIB` (`1.0 GiB` at `TP=1`, `5.0 GiB` at `TP=2`) on device before sizing KV windows. With `KV_SHARE=2` (`TF_KV_SHARE=2`), kept prompts reference pages directly in the shared KV pool while only their fixed recurrent snapshot (`~438 MiB` per state) counts against `PROMPT_CACHE_GIB`—avoiding the ~91.5K-token copy-cache cliff where `438 MiB + 6.80 KiB/tok` exceeds `1024 MiB`. For 3–4 heavy concurrent agent streams at `TP=1`, set `KV_SHARE=4` with `PROMPT_CACHE_GIB=2` (`~1.4 GiB` of KV pool pages); set `KV_SHARE=0` to revert to copy-based caching.
- **Host tier (`HOST_CACHE_GIB=0`):** Kept off on GB10 because host RAM and GPU memory are the same physical LPDDR5X pool.
- **Disk prompt cache (`LEARN_GIB=0`):** Set e.g. `LEARN_GIB=30` to persist prompt states under `CACHE_DIR/learn` across evictions/restarts.
- **Memory guard (`MEMGUARD=1`):** At `TP=1`, [scripts/memguard.sh](scripts/memguard.sh) checks every `1s` with bash builtins only and SIGKILLs the container under `2 GiB` at once, under `3.5 GiB` held `2s`, or at PSI `full avg10 >= 25` held `8s`, then archives the logs; it writes `logs/memguard-samples.log` (see [Spark Swapper's fork](#spark-swappers-fork)). At `TP=2` it samples both Sparks every `2s` and runs `./stop.sh` if one stays below `2.5 GiB` for `4s`.

## Configuration

Settings load in order: [scripts/config.sh](scripts/config.sh) defaults < `.env` < `scripts/local.sh` (gitignored) < exported environment variables.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_SOURCE` | `download` | `download` (HuggingFace) or `local` (use `MODEL_DIR`) |
| `QUANT` | `2.5bpw` | `2.5bpw` (`Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw`) or `4bpw` (`Mia-AiLab/GLM-5.3-Flash-EXL3-v2-4bpw`, `TP=2` only) |
| `MODEL_DIR` | `$DATA_DIR/model` | Path to checkpoint directory (`model-4bpw` when `QUANT=4bpw`) |
| `DRAFTER` | `dflash2` | `dflash2`, `mtp`, or `none` |
| `DRAFTER_BITS` | `4` | `4` or `0` (BF16) |
| `PARALLEL` | `4` | Concurrent request slots (`510 MiB` fixed state per stream) |
| `CONTEXT` | `auto` | `auto` (up to `786432` at `TP=1`, `1048576` at `TP=2`) or explicit token cap |
| `KV` / `KV_PAGES` | `fp8` / `on` | Shared FP8 KV page pool |
| `DENSE` / `HEAD` | `q8` / `q8` (`TP=1`) or `bf16` (`TP=2`) | Quantization for BF16 dense/head linears (native EXL3 dense/head stays native EXL3) |
| `MEMORY_RESERVE_GIB` | `7` (`TP=1`) / `6.5` (`TP=2`) | Memory reserved for OS/host |
| `MEMGUARD_PANIC_GIB` / `MEMGUARD_FLOOR_GIB` / `MEMGUARD_HOLD_S` / `MEMGUARD_INTERVAL_S` | `2` / `3.5` / `2` / `1` (`TP=1`); floor `2.5`, hold `4`, interval `2` (`TP=2`) | Memory guard thresholds (`MEMGUARD=0` turns it off) |
| `MEMGUARD_PSI_FULL` / `MEMGUARD_PSI_HOLD_S` | `25` / `8` | `TP=1` guard: PSI memory `full avg10` percent held `MEMGUARD_PSI_HOLD_S` seconds fires it (`0` = off). avg10 moves every 2 s, so keep the hold at 6 or more (3 updates) |
| `VIDEO_TOKENS` | `4096` (`TP=1`) / `16384` | `--vision-video-tokens` with `WITH_VIDEO=1` |
| `MAX_INFLIGHT` | `PARALLEL+2` (`TP=1`) / `0` | `--max-inflight` (HTTP 429 past it; `0` = no cap) |
| `TF_HEAT_HIGH` / `TF_HEAT_LOW` | `90` / `82` (`TP=1`) / empty | Engine waits before a prompt chunk while the hottest zone is over HIGH, until LOW (empty or `0` = off) |
| `MEMORY_PRESSURE` | `1` (`TP=1`) / `0` | `TENSORFOLD_MEMORY_PRESSURE=1`: the engine's PSI governor |
| `CONTAINER_MEMORY_GIB` | empty | `--memory`/`--memory-swap` GiB, `auto` = MemTotal less `CONTAINER_MEMORY_HOST_GIB` (`5`) |
| `CPUSET` | empty | `--cpuset-cpus` for the engine's container |
| `PROMPT_CACHE_GIB` | `1` (`TP=1`) / `5` (`TP=2`) | Device prompt cache budget in GiB (`CACHE_FIRST=1`; holds recurrent snapshots when `KV_SHARE>0`) |
| `KV_SHARE` | `2` (`TP=1`) / `0` (`TP=2`) | Prompt states kept over the shared KV page pool (`TF_KV_SHARE`); avoids the ~91.5K `1 GiB` copy-cache cliff (`0` = off; use `4` with `PROMPT_CACHE_GIB=2` for 4 concurrent sessions) |
| `PREFILL_SHARE` | `0.68` | Prefill share when decoding runs concurrently (`1` = no decode interleaving) |
| `L2PF` / `L2PF_SITES` | `1` / `f` | L2 weight prefetch on decode (`f` site is tuned for `TP=1` GB10) |
| `VISION` | `1` | Enable image + video inputs (`WITH_VIDEO=1` by default, `VISION_MAX_IMAGES=50`, max `64`) |
| `THINKING` | `0` | Default `--no-thinking` (`1` enables thinking by default) |
| `REASONING_EFFORT` | `xhigh` | Default reasoning effort (`low`, `medium`, `high`, `xhigh`) |
| `EFFORT_LINE` | `thinking` | Write `Reasoning Effort` line only when thinking is enabled |
| `EXTRA_EOS` | `<\|assistant\|>` | Extra stop token so replies never echo a second turn |
| `ABSORB_MMA` | `1` | Tensor-core `absorb_q`/`expand_v` prefill speedup |
| `W8A8` | `0` | Off by default (int8 prompt activations reduce accuracy) |
| `PORT` / `HOST` | `8888` / `0.0.0.0` | API listen address and port |

Any exported `TF_*` or `TENSORFOLD_*` variable (including `TENSORFOLD_API_KEY`) is forwarded into the container, except the names the recipe sets itself (among them `TF_HEAT_HIGH`, `TF_HEAT_LOW` and `TENSORFOLD_MEMORY_PRESSURE`, which come from the variables above).

## Engine Patches (`patches/engine/`)

96 patches applied cleanly to TensorFold `81de26f6` during `docker build`:

- **0001–0054 (`mcg` GB10 stack):** FP8 paged KV, KDA/MLA/HC kernel fusions, L2 prefetch, DFlash2 drafter + concurrency-aware cost tables, prefill `shx`/`contig_xd`/`shared_to_ey`, solo `4096`-row prompt passes, tool-call guard, `EFFORT_LINE`, and `EXTRA_EOS`.
- **0055–0058 (`mul1` dual-path foundation):** EXL3 `mul1` (half-step bitwidths such as `2.5 bpw`), native 5/6-bit `mul1` EXL3 dense/attention/shared/`lm_head` (`exl3_linear` + `exl3_pfdense`), GPU `glm_mm_qpack`, and runtime `mcg` vs `mul1` dispatch.
- **0059–0073 (`TP=1` `mul1` decode & prefill stack):** Vectorized `wc10` + 4×2 FWHT `pfdense`, FP8 Tensor Core (`QMMA.16832`) `pfdense` / `gu` / `mla`, `down_k5_m2_atomic` L2 tiling, `rerank128` + batched MLA, KDA multi-round deferred journal, and calibrated `TP=1` `mul1` DFlash2 cost tables.
- **0074–0093 (`TP=2` `mul1` & `4bpw` stack):** `TP=2` `mla32` FP8-TC prefill, Exact-MC RoCE sampler + Q4 DFlash2 + `rerank128`, calibrated `TP=2` `mul1` cost tables + `global_lambda`, `pair4096` zero-copy BF16 partials, sharded native-EXL3 dense/`lm_head`, large-tile `pfd_fp8_256` + interleaved `down_k5_m1_fp8`, fused `keep_and_block` + post-verify RoCE control IPC, fused HC/KDA QKV decode, and `mul1` `K2=8` (`4bpw`) kernels.
- **0094 (`TP=2` overlap correctness):** MLA early pieces defer `absorb_q`; after the tail completes `q_b`, one full-range absorb produces valid queries. Fixes tool-call failures and 145–191 token prompt corruption while keeping dense, shared-expert, KDA and the other MLA overlap work enabled (issues #3, #6). `scripts/tests/pieced_overlap_live.py` is the live forced/automatic tool-call regression.
- **0095 (`TP=2` pieced BF16-partial deadlock fix):** `useBf16Part` now decides BF16-vs-fp32 partial exchange on the smallest rank share (`n / world`) instead of the calling rank's own share, fixing the deterministic 127-row piece NCCL/RoCE deadlock where rank 0 (64 rows) chose BF16 and rank 1 (63 rows) chose fp32 (issue #5).
- **0096 (`TP=2` paired prefill prompt-cache mark fix):** `pairedRows` (`tailPairRa` and non-tail `pair4096`) and `takesTwo` now check `hasMarkIn` across the full paired span `(start, start + ra + rb)` rather than only chunk `a` `(start, start + ra]`, fixing skipped prompt-cache checkpoints (`cached_tokens: 0`) on TP=2 prompts whose marks land in chunk `b`.

## Your own variant (private LoRA)

TensorFold serves whole checkpoints: it neither loads LoRA adapters nor trains. A GLM-5.3-Flash of your own therefore reaches this Spark as a checkpoint: your LoRA merged into the weights, requantized to EXL3 the way the stock `2.5bpw` one is, and served with `MODEL_SOURCE=local`. [scripts/variant.sh](scripts/variant.sh) does the last steps (convert, check, switch) and switches back.

**Why the training happens elsewhere.** GLM-5.3-Flash is a 320B-total / 18B-active MoE. Unsloth's documentation says bitsandbytes 4-bit QLoRA is not supported for MoE models (not re-read for this section), so the LoRA is a 16-bit one: about 640 GB of bf16 weights before activations and optimizer state. That means a rented multi-GPU box (8x H200/B200 class), never one 128 GB Spark. Z.AI's release (`zai-org/GLM-5.3-Flash`, config.sh `FP8=1`) is block FP8 (~306 GiB): the bf16 base you train on is that release dequantized, on the rented box. The merge needs no bf16 copy: Periscope's `lora merge` reads the FP8 release as it is (step 3).

| Step | Where | How | Status |
| :--- | :--- | :--- | :--- |
| 1. Training data and recipe | your machine | `python -m periscope.packs lora recipe --model glm --route cloud --packs a,b --out DIR` | Periscope's side (its README) |
| 2. Train a 16-bit LoRA | rented multi-GPU box | the recipe folder's training script; Periscope's `lora cloud plan RECIPE --provider ssh` (or `hf-jobs`), `lora cloud submit` and `lora cloud fetch JOB` can start it and bring the adapter back (Periscope's docs/cloud-training.md) | not run here |
| 3. Merge it, shard by shard | the rented box, or the Spark | `python -m periscope.packs lora merge --base-hf BASE_DIR --adapter ADAPTER_DIR --out MERGED_DIR --dtype bf16`, `BASE_DIR` being the checkpoint the adapter was trained on: the FP8 release as downloaded, or a bf16 copy | low memory (one shard at a time). From the FP8 release: ~306 GiB in and ~306-323 GiB out with the recipe's attention-only targets (more with expert LoRAs: below); from a bf16 copy, ~640 GB each |
| 4. Convert to EXL3 | wherever `MERGED_DIR` is, on a CUDA GPU | `DRY_RUN=1 ./scripts/variant.sh convert MERGED_DIR OUT_DIR`, then the same without `DRY_RUN` | flags from exllamav3's docs and source; never run here |
| 5. Check it | the Spark | `./scripts/variant.sh check OUT_DIR` | tested here on planted checkpoints |
| 6. Score the stock, while it still serves | any machine that reaches the Spark | `python -m periscope.packs lora eval --url http://<spark>:8888/v1 --model GLM-5.3-Flash --kind tensorfold --packs a,b --recipe-dir RECIPE --save-base-report` (below) | Periscope's side; not run against a GLM-5.3-Flash server here |
| 7. Serve the variant | the Spark | `./scripts/variant.sh use OUT_DIR mine`, then `./start.sh restart` | the switch is tested here; the load on a GB10 is to check on the Spark |
| 8. Compare it with the stock's report | where step 6 ran | `python -m periscope.packs lora eval --url http://<spark>:8888/v1 --model GLM-5.3-Flash-mine --kind tensorfold --recipe-dir RECIPE --against-report latest`, with the same `--recipe-dir` (or none) as step 6 | Periscope's side; not run against a GLM-5.3-Flash server here |
| 9. Back to the stock | the Spark | `./scripts/variant.sh stock`, then `./start.sh restart` | tested here |

`./scripts/variant.sh status` says what `./start.sh` would serve and where each setting comes from. `DRY_RUN=1` before any subcommand prints what it would change or run and changes nothing; as for `./start.sh`, `DRY_RUN` (and `VARIANT_FORCE`) must be `0` or `1`, and any other value (`true`, `yes`) is refused before anything is read, written or run. Nothing in `variant.sh` downloads or uploads anything.

### Merge (step 3)

Periscope's `lora merge` takes Z.AI's block-FP8 release as it is (read in Periscope's `lora_merge.py` on 2026-12-21). Tensors the adapter does not touch are copied byte for byte, still FP8 with their `weight_scale_inv`. Each tensor it does touch is dequantized with its 128 x 128 block scales, given the LoRA delta and written in bf16 (`--dtype`) without a scale, and `config.json`'s `quantization_config.modules_to_not_convert` lists those modules. A merged tensor never goes back to FP8: e4m3 rounds in steps of about 6%, more than a typical LoRA delta.

So `MERGED_DIR` is not ~640 GB of bf16 but the release's ~306 GiB plus one byte a weight for the tensors the adapter touched (FP8 to bf16). How many it touches is the adapter's choice. Periscope's GLM recipe trains the attention projections only; attention is part of the 18B active parameters, so with the recipe's targets the merged copy is at most ~17 GiB larger than the release: about 306-323 GiB (reasoned from the parameter counts, not measured), and ~612-630 GiB of disk for step 3 with the release beside it. The merge does not hold you to those targets: it refuses only fused 3-D expert LoRA factors and expert modules that match no base tensor. GLM-5.3-Flash stores its routed experts one 2-D tensor per expert (`...mlp.experts.N.gate_proj.weight`), and a LoRA trained on those merges with no error or warning. Each routed-expert tensor it touches is then written in bf16 too, so such a merge grows towards the size of a full bf16 copy (~640 GB, about 600 GiB, with every expert touched), and those tensors are requantized to 2.5 bpw in step 4 (see Limits). A merge into a bf16 copy writes ~640 GB whatever the adapter touched.

exllamav3's `convert.py` reads both kinds: a weight with a `weight_scale_inv` beside it is dequantized as it loads, one without is read as plain floats (`modules/linear.py`, read at the pinned commit below). `variant.sh convert` recognizes such a merge (block FP8, modules listed in `modules_to_not_convert`, and Periscope's `periscope-merge.json` beside them) and warns about a block-FP8 folder that lacks either of the two, which is usually the release itself. `periscope-merge.json` also says, per merged tensor, how much of the delta survived rounding to bf16 (`retained`); merge again with `--dtype fp32` when a lot of it rounded away (only those tensors get bigger).

### Convert (step 4)

`./scripts/variant.sh convert MERGED_DIR OUT_DIR` checks that `MERGED_DIR` is a merged GLM-5.3-Flash checkpoint not yet converted (`config.json` with `Glm5NextForConditionalGeneration`, `tokenizer.json`, `*.safetensors`, no LoRA tensors left, not already EXL3; bf16, or a merge on the FP8 release as in step 3), warns when it lacks `tokenizer_config.json`, `generation_config.json` or `chat_template.jinja` (`convert.py` copies the input's non-tensor files into `OUT_DIR` and nothing else, so copy them in from the base or stock checkpoint first), writes an exllamav3 per-tensor recipe to `.state/variant/recipe-<OUT_DIR name>.yaml` and runs exllamav3's `convert.py`. The recipe copies the stock checkpoint's widths tensor by tensor (read from its safetensors headers) when the stock is on disk (`VARIANT_STOCK_DIR`, default `$DATA_DIR/model` once `./start.sh` downloaded it); `./scripts/variant.sh recipe` prints it. Without the stock it follows this README's description: routed experts 2.5 bpw, everything else 6 bpw. (Periscope's `lora exl3-command --merged DIR --out DIR` prints a command for this step too; `variant.sh convert` is the one that copies the stock's widths and checks the result.)

The command, as `DRY_RUN=1` prints it with the stock on disk:

```sh
$EXL3_PYTHON $EXL3_DIR/convert.py -i MERGED_DIR -o OUT_DIR -w OUT_DIR-work -rcp .state/variant/recipe-OUT.yaml \
  -hb 6 -mb 4 -vb 16 -cb mul1 --out_scales auto
```

| Flag | Value | Rests on |
| :--- | :--- | :--- |
| `-i` / `-o` / `-w` | input, output, work dir | [doc/convert.md](https://github.com/turboderp-org/exllamav3/blob/master/doc/convert.md) (read at exllamav3 `4a6d9e22`, 1.7.5). `convert.py` overwrites `-o`, so `variant.sh` refuses a non-empty one, the stock checkpoint's directory and `MODEL_DIR`. |
| `-rcp` | the recipe above | doc/convert.md and `conversion/allocation.py`: exact keys or wildcards, the last matching entry wins; half-bit widths (1.5/2.5/3.5) only on `mul1`. With the stock on disk: its own widths. Without: which non-expert tensors the stock keeps at 5 bits and which at 6 is not published, so all get 6 (**unconfirmed**). |
| `-cb` | `mul1` | `convert.py`'s default; the stock is `mul1` (this README), and the engine reads `mcg` or `mul1` (patch 0055). |
| `-hb` | `6`, or the stock's `lm_head` width (or `EXL3_RECIPE`'s own `head_bits`) | `convert.py`'s default (6); the README calls the stock's head 5/6-bit. An explicit `-hb` outranks a recipe's `head_bits` in `convert.py`, so `variant.sh` passes the recipe's own. |
| `-vb` | `16` (bf16 tower), or the stock's tower width | `convert.py` would make GLM's vision tower 6-bit by default (`architecture/glm4v.py`). Whether this engine serves an EXL3 tower was not checked (**unconfirmed**), so it stays bf16 unless the stock's tower is EXL3. |
| `-mb` | `4`, or the stock's MTP width | `convert.py`'s default; the MTP layers serve only with `DRAFTER=mtp`. |
| `--out_scales` | the stock's setting when its `config.json` records one | exllamav3 folds output scales into `svh` and writes no `.out_scales` tensor, which the engine's loader refuses (patch 0055; read in exllamav3's `quantize.py`). Without the stock, the flag is left out (`convert.py`'s default, `auto`). |
| `-d` | `EXL3_DEVICES` | e.g. `0,1,2,3,4,5,6,7` on the rented box; empty: GPU 0. |
| `--no_swap` | not passed | `convert.py` turns it on by itself on integrated GPUs such as the GB10. |

If `convert.py` stops with `Recipe is missing bitrates for ...`, exllamav3 quantizes tensors the stock keeps unquantized: add those key groups to a copy of the recipe (`16` keeps a tensor unquantized) and pass it as `EXL3_RECIPE=/path/recipe.yaml`.

**Where to run it.** The rented box is the natural place: the merged copy is already there, exllamav3 publishes x86_64 CUDA wheels, and `EXL3_DEVICES` spreads the work over its GPUs; then copy only `OUT_DIR` (about the stock's ~95 GiB) to the Spark. The stock checkpoint is normally not on the rented box, and without it `convert` falls back to the README recipe (every non-expert tensor at 6 bits, head 6, MTP 4: unconfirmed). Take the stock's widths with you instead: on the Spark, where the stock is, run `./scripts/variant.sh recipe > recipe-stock.yaml`, copy that file to the box and convert there with `EXL3_RECIPE=recipe-stock.yaml ./scripts/variant.sh convert MERGED_DIR OUT_DIR`. The copied recipe keeps its `# variant.sh:` line, so the head, MTP, vision and output-scale settings follow the stock too (tested here with planted checkpoints). On the Spark itself (aarch64, CUDA 13, `sm_121`), the torch wheel and exllamav3's CUDA extension (built at first import, needs `nvcc`) are **to check on the Spark**, and `MERGED_DIR` (~306-323 GiB from the FP8 release with the recipe's attention-only targets, ~640 GB in bf16) has to be on its disk.

**Set-up** (once, by hand; `variant.sh` prints these when exllamav3 is missing and never runs them; exllamav3's README, "Option 4 - With pip", with `cu130` chosen here for CUDA 13):

```sh
git clone https://github.com/turboderp-org/exllamav3.git ~/.cache/glm53-single-spark/exllamav3
git -C ~/.cache/glm53-single-spark/exllamav3 checkout 4a6d9e2255f475bad2dee41a3e07c7e6783f3733
python3 -m venv ~/.cache/glm53-single-spark/exllamav3-venv
~/.cache/glm53-single-spark/exllamav3-venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
~/.cache/glm53-single-spark/exllamav3-venv/bin/python -m pip install -r ~/.cache/glm53-single-spark/exllamav3/requirements.txt
```

**Disk and time.** The output is about the stock's size, and the work dir needs as much again beside it (doc/convert.md); a real run checks the free space first. Conversion time was not measured, on one GB10 or on a rented box. An interrupted run resumes from its last checkpoint (every 120 s): `EXL3_RESUME=1 ./scripts/variant.sh convert MERGED_DIR OUT_DIR`. On a resume `convert.py` restores the widths, recipe and directories from the work dir's `args.json`, but takes `--out_scales`, `-cb` and `-d` from the command line again (their defaults `auto`, `mul1`, GPU 0; read in exllamav3's `prepare()` and checked here by running that function on a saved job): a job started with `--out_scales never` would quietly finish its other modules in `auto`. So `variant.sh` reads the job's own output-scale mode, codebook and devices from `args.json` and passes them again (`EXL3_DEVICES` still outranks the saved devices), and refuses a resume whose `MERGED_DIR`/`OUT_DIR` are not the job's. A finished run checks `OUT_DIR` at once.

| Variable | Default | |
| :--- | :--- | :--- |
| `EXL3_RUNNER` | `venv` | `venv`: `EXL3_PYTHON` runs `EXL3_DIR/convert.py`; `docker`: the same inside `EXL3_IMAGE` (with `--gpus all`) |
| `EXL3_DIR` / `EXL3_PYTHON` | `$DATA_DIR/exllamav3` / `$DATA_DIR/exllamav3-venv/bin/python` | the exllamav3 checkout (at `EXL3_REF`) and a Python with torch and its requirements |
| `EXL3_REF` | `4a6d9e22...` | the commit whose flags were read; a checkout elsewhere gets a warning |
| `EXL3_IMAGE` | empty | `EXL3_RUNNER=docker` needs one; none is named here because none was checked on a Spark |
| `EXL3_DEVICES`, `EXL3_WORK_DIR` | empty | `-d`; `-w` (default `OUT_DIR-work`) |
| `EXL3_RECIPE` | empty | a recipe of your own. One with a `# variant.sh:` line (from `./scripts/variant.sh recipe`) sets `-hb`, `-mb`, `-vb`, `-cb` and `--out_scales` as for the stock. One without (hand-written, or from exllamav3's `sc_optimize.py`): `-hb` is its own `head_bits` (left out when it names none, so `convert.py` takes 6), `-mb` and `--out_scales` are left to `convert.py` (4, `auto`), `-vb 16` keeps the vision tower bf16, `-cb mul1` |
| `EXL3_HEAD_BITS`, `EXL3_MTP_BITS`, `EXL3_VISION_BITS` | empty | override `-hb` (also a recipe's own `head_bits`), `-mb`, `-vb` |
| `EXL3_RESUME`, `EXL3_EXTRA_ARGS` | `0`, empty | resume the job in the work dir (with its own output-scale mode, codebook and devices); more `convert.py` flags |
| `VARIANT_STOCK_DIR` | `$DATA_DIR/model` | the stock checkpoint to copy widths from and compare with |
| `VARIANT_FORCE` | `0` | `1`: `use` a checkpoint `check` refuses; convert into a non-empty `OUT_DIR` or short of disk |

### Check (step 5)

`./scripts/variant.sh check OUT_DIR` reads `config.json`, the tokenizer files and the safetensors headers (never the weights), and runs `start.sh`'s own reading of the checkpoint (prepare.sh's `inspect_model`). It refuses (exit 1) what the engine or one Spark would refuse:

- `model_type` other than `glm5_next`, no `tokenizer.json`, a truncated shard or a shard the index names that is missing;
- not EXL3, a codebook other than `mcg`/`mul1`, `bits`/`avg_bits` outside 1-8 (patch 0055 `admit`);
- a trellis that is not int16 `[K/16, N/16, 8 x k2]`, a module without its `.mcg`/`.mul1` marker, half-bit widths on `mcg`, the routed experts of one layer on more than one codebook (`load()` reads one a layer), any `.out_scales` tensor, non-expert linears whose sides are not multiples of 128 or lack fp16 `suh`/`svh` (patch 0055);
- a size that leaves no KV pool on one Spark: the estimate is the README's measured stock figures (100.29 GiB in memory, ~2.7 GiB of pool at `MEMORY_RESERVE_GIB=7`) plus the difference in bytes on disk, plus what the engine dequantizes to bf16 at load. It warns under 1.5 GiB of pool; `MEMORY_RESERVE_GIB` moves it;
- with `VISION=0` and `EFFORT_LINE=thinking`, a `chat_template.jinja` without the effort line `start.sh` rewrites (`start.sh` would stop).

It warns, without guessing which is right, when non-expert linears are not 5/6-bit `mul1` (patch 0057 loads those natively; others are dequantized to bf16: more memory, slower prompts), routed experts are at widths the GB10 kernels here were not written for (2, 2.5 and 4 bpw are), the vision tower is EXL3, the tokenizer lacks a special token the served template writes or differs from the stock's, or `chat_template.jinja` differs from the stock checkpoint's: with `VISION=1` `start.sh` serves [templates/glm-5.3-flash-vision.jinja](templates/glm-5.3-flash-vision.jinja) (the stock's own template with a media branch), so a LoRA trained with a template of its own needs `CHAT_TEMPLATE=/absolute/path`. Passing `check` means the files are what the engine reads; only the first `./start.sh` loads them on the GPU.

### Use, stock and status (steps 7 and 9)

`./scripts/variant.sh use OUT_DIR mine` runs `check` (and refuses on failure, unless `VARIANT_FORCE=1`), then writes this block at the end of `scripts/local.sh`:

```sh
# >>> scripts/variant.sh: your own variant (./scripts/variant.sh stock takes this block out) >>>
MODEL_SOURCE=local
MODEL_DIR=/data/glm-mine-exl3
SERVED_NAME=GLM-5.3-Flash-mine
# <<< scripts/variant.sh <<<
```

- `SERVED_NAME` is the engine's `--name`: clients (and the smoke test) ask for `GLM-5.3-Flash-mine`. `use OUT_DIR GLM-5.3-Flash` keeps the stock name for clients that expect it.
- Every change first copies `scripts/local.sh` (it may hold `TENSORFOLD_API_KEY` or `HF_TOKEN`) to `.state/variant/local.sh.<UTC time>`, mode 600. Your own lines stay as they were, trailing blank lines and a missing final newline included: `use` adds a newline and the block after the file's last byte, and `stock` takes exactly that out again, so the file comes back byte for byte (tested; if you edit the file around the block in between, the backups hold every earlier version). The same `use` twice changes nothing.
- The layering stays config.sh's: the block in `scripts/local.sh` outranks `.env`, and an exported `MODEL_DIR` (or `MODEL_SOURCE`, `SERVED_NAME`) outranks the block, which `use` and `status` point out. After writing, `use` reruns `validate_config` as `./start.sh` would and puts `scripts/local.sh` back if it refuses (for example `ABLIT=1`, which needs `MODEL_SOURCE=download`).
- `MODEL_DIR` is in the context-fit key, so `CONTEXT=auto` probes the variant's window once. At `TP=2` the worker reads `WORKER_MODEL_DIR` (default: the same path): the variant has to be there too (untested).
- `stock` takes the block out (and `scripts/local.sh` with it when nothing else is left); `./start.sh restart` downloads the published checkpoint first if it is not on disk.

### Compare the variant with the stock (steps 6 and 8)

One Spark holds one ~100 GiB checkpoint, so the stock and the variant take turns. Periscope's `lora eval` handles that with a saved base report (read in Periscope's `adapter_eval.py` and CLI on 2026-12-21; `python -m periscope.packs lora eval --help` in your version): `--save-base-report` scores the stock model alone while it serves and saves the result; after the switch, `--against-report` scores the variant alone and pairs its answers with the report's, item by item. The verdict is the one two live endpoints get, KEEP or DON'T KEEP with the reasons: the packs' held-out tests closed-book and with retrieval, the controls the adapter must not break, a regression set, and the Godot suite when a Godot 4 is on the machine running Periscope (without one it is skipped and the report says so).

```sh
# Step 6, while the stock serves (before ./scripts/variant.sh use): score it once and save it
python -m periscope.packs lora eval --url http://<spark>:8888/v1 --model GLM-5.3-Flash --kind tensorfold \
  --packs a,b --recipe-dir RECIPE --n 3 --save-base-report
# Step 7, on the Spark: switch (./start.sh returns once the variant answers)
./scripts/variant.sh use OUT_DIR mine && ./start.sh restart
# Step 8: the variant, asked exactly what the report asked (its packs, conditions and Godot settings), then compared
python -m periscope.packs lora eval --url http://<spark>:8888/v1 --model GLM-5.3-Flash-mine --kind tensorfold \
  --recipe-dir RECIPE --against-report latest
```

- `--against-report` takes the report's path, its id (printed when it is saved) or `latest`: the newest base report in `--recipe-dir`, else `--out-dir`, else Periscope's `lora-evals` folder, so give step 8 the same `--recipe-dir` (or none) as step 6: with a recipe the held-out set is the training export's, without one the packs' current tests, and the two reports would not match. It is refused before any request when the packs' prompts or held-out sets, the regression set or the Godot tasks would be asked differently from the report; after changing a pack, save a new stock report (step 9, then step 6 again).
- `--recipe-dir` (the folder `lora recipe` made, or its slug) takes the held-out set from the training export and saves both reports beside its `recipe.json`. If your GLM recipe's README prints these two commands as `python -m periscope.packs.adapter_eval ...`, run them as `python -m periscope.packs lora eval` with the same arguments instead: the module form takes no recipe slug (only the recipe's folder), no `--pack-root` and no `--allow-hosted`, and it does not refuse hosted servers for packs built from books (Private data, below).
- Add `--api-key-env TENSORFOLD_API_KEY` to both when the server has a key: the key is read from that variable and never written down.
- What the difference measures: the stock checkpoint was quantized by someone else (Mia-AiLab's EXL3, maybe with another exllamav3 version and other settings), so against it the difference is your adapter **and** two quantizations. For the adapter alone, convert the unmerged FP8 release with the same settings (`./scripts/variant.sh convert BASE_DIR BASE_OUT`; the block-FP8 warning is expected there), serve that for step 6 (`./scripts/variant.sh use BASE_OUT base`, then `--model GLM-5.3-Flash-base`) and go on with step 7. That is a second conversion.

From Python, one call does steps 6 to 8: `evaluate_adapter` calls `between_sides` after the stock side and before the variant side, on the same URL. Run on the Spark (from another machine, wrap the command in `ssh`):

```python
import subprocess
from periscope.packs import adapter_eval as ae

URL = "http://<spark>:8888/v1"
swap = lambda: subprocess.run("./scripts/variant.sh use OUT_DIR mine && ./start.sh restart", shell=True,
                              cwd="/path/to/glm-5.3-flash-1210-dgx-spark", check=True)
res = ae.evaluate_adapter(["a", "b"], base=ae.TargetSpec(URL, "GLM-5.3-Flash", kind="tensorfold"),
                          adapter=ae.TargetSpec(URL, "GLM-5.3-Flash-mine", kind="tensorfold"),
                          between_sides=swap, recipe_dir="/path/to/RECIPE_DIR")
print(ae.summary_text(res))
```

The report records that `between_sides` ran but cannot tell whether the swap happened; when every answer came out the same on both sides it says so.

**The Godot bench alone** (the Godot suite only, no verdict): `godot bench` scores one model at a time and saves its report, so it takes turns the same way:

```sh
python -m periscope.packs godot bench --target-url http://<spark>:8888/v1 --model GLM-5.3-Flash --kind tensorfold --n 3
./scripts/variant.sh use OUT_DIR mine && ./start.sh restart
python -m periscope.packs godot bench --target-url http://<spark>:8888/v1 --model GLM-5.3-Flash-mine --kind tensorfold --n 3
python -m periscope.packs godot bench-list                         # the two report names, newest first
python -m periscope.packs godot bench-compare STOCK_REPORT.json VARIANT_REPORT.json
```

Each try's seed comes from the task, the condition and the try number, so both runs ask the same questions with the same seeds; `bench-compare` gives per task and condition the pass rates before and after and notes settings that differ (Godot version, `--n`, rules, packs, temperature). Add `--api-key-env TENSORFOLD_API_KEY` to both `bench` runs when the server has a key. Periscope's `score` and `compare` still give per-pack deltas one model at a time, without the verdict. Nothing of steps 6 and 8 was run against a GLM-5.3-Flash server here.

### Private data

Packs built from personal copies (books) are for your private training only. The exported training data, the adapter, the merged checkpoint and the EXL3 one all carry that content: keep them on machines you control (a rented box only while you hold it, and wipe it after), and never push them to a model hub or share the variant's endpoint. On Periscope's side: `lora cloud submit` uploads nothing without consent that names the provider, and data with book text needs a second opt-in; `lora eval` sends test questions from such packs only to servers on your machines or network unless you add `--allow-hosted` (that check is the CLI's: `python -m periscope.packs.adapter_eval` and `evaluate_adapter` from Python send to whatever URL they are given, so point them only at your own servers); and its reports (the saved stock report included) are marked private when a pack holds personal copies.

### Limits

- Nothing here was run on a Spark, on GLM-5.3-Flash weights or with a real conversion. [scripts/tests/variant.sh](scripts/tests/variant.sh) runs `check`, `use`, `stock`, `status`, `recipe` and `convert` on planted checkpoints (headers over zero bytes; sparse files stand in for the large ones; a bf16 merge, a merge on the FP8 release, the release itself, and FP8 folders with only one of the merge's two signs) and a stand-in `convert.py`. The one piece of exllamav3 that was run is its `prepare()` (argument parsing and the job file), on CPU, to check what a resume keeps.
- The stock checkpoint may have been made with another tool or exllamav3 version than the pinned one: `check` finds format-level differences; whether TensorFold's GB10 kernels serve exllamav3 1.7.5's output as they serve the stock is **to check on the Spark** (start it, then compare in step 8).
- Without the stock on disk, the 5-vs-6-bit split, the vision tower's and the MTP layers' widths are this README's reading, not the stock's.
- The memory estimate comes from the README's measured stock figures, not from a measurement of your checkpoint.
- Conversion time, and building exllamav3 on aarch64 with CUDA 13, are unmeasured.
- Periscope's recipe trains attention only, so with its targets the merged tensors are requantized at the stock's 5/6 bits. Its merge refuses fused 3-D expert LoRAs but merges per-expert 2-D ones (GLM-5.3-Flash's layout) without a warning: a LoRA of your own on the routed experts would be requantized to 2.5 bpw with them, and small expert deltas may not survive. That is reasoning, not a measurement.
- The merged copy's size from the FP8 release (~306-323 GiB with the recipe's attention-only targets, towards a bf16 copy's ~640 GB with every routed expert adapted) is reasoned from the parameter counts, not measured on the real checkpoint.

## Logs & Troubleshooting

- **Logs:** `logs/current/rank0.log` (archived on `./stop.sh` to `logs/glm53-spark-*.tar.gz`, keeping the newest 10).
- **Container OOM / `memguard`:** Raise `MEMORY_RESERVE_GIB`, lower `CONTEXT` or `PARALLEL`, or set `VISION=0`. The guard's reason and the memory it saw are in the archived `memguard.log`; the minutes before (and before a crash) are in `logs/memguard-samples.log`.
- **Raw `<tool_call>` text in agent replies:** Export `TF_TOOL_CALL_GUARD=1` in `scripts/local.sh` and `./start.sh restart`.
- **Long-context (>300K) retrieval with thinking off:** Pass `enable_thinking: true` on the request or set `THINKING=1`.
- **Sustained long-context thermals on DGX Spark:** GB10 decode is LPDDR5X-bandwidth bound, so capping the GPU boost clock with `sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 300,2200` (or `2000`) cuts peak prefill power (`-29%` to `-45%`) and ACPI SoC temps (`-9 °C` to `-18 °C`) with virtually zero decode `tok/s` impact (`+5%` to `+12%` on cold prefills only).

## Credits & License

- Engine: [ashhart/TensorFold](https://github.com/ashhart/TensorFold)
- Checkpoints: Mia's AI Lab (from `zai-org/GLM-5.3-Flash`); DFlash2 by `incoai`
- Full attributions in [CREDITS.md](CREDITS.md) and [NOTICE.md](NOTICE.md).
- Recipe code is licensed under [Apache License 2.0](LICENSE). Downloaded model weights keep their own licenses (`GLM-5.3-Flash-DFlash2` is CC BY-NC-ND 4.0).
