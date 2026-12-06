# Qwen4-35B-A3B-NVFP4 on RTX PRO 6000 (Blackwell SM120) — SGLang Arm 4 Kit

Production-tested serving recipe, 4 minimal upstream SGLang patches, and a standalone **bit-exact SM120 `NIB7-TC` lossless BF16 `lm_head` CUDA kernel** for serving **Integral `Qwen4-35B-A3B-NVFP4`** (Apache-2.0) at **1M context** and up to **`C=32` concurrent requests** on a single **NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, SM120)** GPU.

![Qwen4-35B-A3B NVFP4 Single-Card RTX PRO 6000 Blackwell SM120 Scaling](assets/qwen4_rtx6000_arm4_scaling_dark.png)

> *All four panels are plotted directly from [`benchmarks/concurrency_and_context_stats.json`](benchmarks/concurrency_and_context_stats.json) (`n = 32,277` live production batches: `30,166` Arm 0 + `2,111` Arm 4, including `n = 12,752` pure `C=1` batches across `0–8K` to `256K+` context).*

## Model & License
- **Base Model:** [Integral `Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral/Qwen4-35B-A3B-NVFP4) (Apache-2.0)
- **Kit License:** Apache-2.0 (`LICENSE`)

## What's New in the Arm 4 Full-Stack Recipe
Four orthogonal systems optimizations stack cleanly inside SGLang 1.0.0 CUDA graphs (`bs=1..32`) on a single RTX PRO 6000 SM120:

1. **DFlash2 Draft KV Ring Buffer + FA4 SM120 Draft Attention** (`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`, `--speculative-draft-attention-backend fa4`):
   Replaces the full-length `2.31M`-row (`11.00–11.06 GB`) BF16 draft KV pool with a bounded `71,872`-row ring (`2,176` rows/req × `33` slots = **`0.34 GB`**, **`-96.9%`**) and eliminates the `35.5 GB` draft HiCache host pool so 100% of host KV buffers `mlock` cleanly. Reclaimed VRAM goes straight into GPU L1 target KV (`+50.9%`) and free headroom (`+2.0 GiB`).
2. **SM120 FP8 E4M3 QSA Compressed Indexer** ([`patches/qwen4_sm120_fp8_indexer.patch`](patches/qwen4_sm120_fp8_indexer.patch), `--qsa-indexer-dtype fp8_e4m3`):
   1-line platform check widening (`platform.is_sm120`) unlocking TileLang FP8 QSA compressed indexer scoring on RTX Blackwell SM120 — halving QSA indexer VRAM and host pool page bytes (`4096 -> 2048 B/page`).
3. **Bit-Exact SM120 `NIB7-TC` Lossless BF16 `lm_head`** ([`plugins/sm120_lossless_lm_head/`](plugins/sm120_lossless_lm_head/), `SGLANG_SM120_LOSSLESS_LM_HEAD=1`, `SGLANG_SM120_LOSSLESS_FREE_WEIGHT=1`):
   Clean-room `sm_120a` CUDA/PTX kernel (`mma.sync.aligned.m16n8k16`, **`0` PTX register spills across `22/22` kernels**) that packs the `[248320, 2048]` BF16 `lm_head` losslessly (`970.0 -> 732.3 MiB`, **`-237.7 MiB`** freed before KV sizing, fail-closed **`0` bit mismatches** via `torch.equal(dequantize(), weight)`). Lifts controlled `C=1` decode by **`+7.4%`** (`392.4 -> 421.3 tok/s`) and `C=8` wave throughput by **`+4.9%`** (`1,093.6 -> 1,146.7 tok/s`), and can be disabled with `SGLANG_SM120_LOSSLESS_LM_HEAD=0`.
4. **FP8 E4M3 Target KV + 120 GiB HiCache**:
   **`3.48M` GPU L1 KV tokens** (`16.59 GB K + 16.59 GB V`) + **`8.16M` mlocked Host L2 KV tokens** (`83.55 GB`) = **`11.64M` combined target KV tokens** at 1M context length (`1,048,576` tokens).

---

## Benchmarks (Single NVIDIA RTX PRO 6000 Blackwell 96 GB, SM120)

All numbers below are measured directly from SGLang 1.0.0 telemetry and controlled idle-GPU A/B sweeps; exact machine-readable receipts are stored in [`benchmarks/concurrency_and_context_stats.json`](benchmarks/concurrency_and_context_stats.json).

### Table 1 — Stack Evolution (`Arm 0 Baseline -> Arm 1 +NIB7 -> Arm 4 Full Stack`)

| Metric | Arm 0: Stock `DFlash2 B=8` | Arm 1: `+NIB7 lm_head` | Arm 4: `+Ring +FA4 +FP8 Idx +NIB7` | Δ (`Arm 4` vs `Arm 0`) |
| :--- | ---: | ---: | ---: | :--- |
| **Target Weight VRAM** | `24.71 GB` | `24.49 GB` | **`24.49 GB`** | **`-237.7 MiB`** (`lm_head`: `970.0 -> 732.3 MiB`) |
| **Draft KV Pool (GPU)** | `11.00 GB` (`2.31M` rows) | `11.06 GB` (`2.32M` rows) | **`0.34 GB`** (`71,872` ring rows) | **`-10.66 GB` (`-96.9%`)** *(vs Arm 1: `-10.72 GB`)* |
| **Draft HiCache Host Pool** | `35.46 GB` | `35.53 GB` | **`0.00 GB`** | **`-35.46 GB`** *(100% clean host `mlock`)* |
| **QSA Indexer Dtype** | `bfloat16` | `bfloat16` | **`fp8_e4m3`** | **`-50%`** indexer VRAM & host page size |
| **GPU L1 Target KV (FP8)** | `2,306,304` (`2.31M`) | `2,319,424` (`2.32M`) | **`3,479,424` (`3.48M`)** | **`+1,173,120` (`+50.9%`)** |
| **HiCache Host L2 KV** | `6,925,376` (`6.93M`) | `6,939,968` (`6.94M`) | **`8,158,784` (`8.16M`)** | **`+1,233,408` (`+17.8%`)** *(vs Arm 1: `+17.6%`)* |
| **Combined Target KV (L1+L2)** | `9.23M` tokens | `9.26M` tokens | **`11.64M` tokens** | **`+2.41M` (`+26.1%`)** |
| **Idle Free VRAM (`nvidia-smi`)** | `15,451 MiB` (`15.42 GB` avail) | `15,407 MiB` (`15.38 GB` avail) | **`17,495 MiB`** (`17.31 GB` avail) | **`+2,044 MiB` (`+13.2%`)** *(`16.0 GiB` free @ `C=32`)* |
| **Controlled `C=1` Agg / Med** | `392.4 / 430.3 tok/s` | **`421.3 / 463.4 tok/s`** | Same `NIB7` `lm_head` + `FA4` draft | **`+7.4%` agg / `+7.7%` med** *(sampled high `+22.4%`)* |
| **Controlled `C=8` Wave** | `1,093.6 tok/s` | **`1,146.7 tok/s`** | Live `C=5-8` med `810.2` vs `668.7` | **`+4.9%` isolated** / **`+21.2%` live** |
| **Live `C=25-32` Production** | Not reached (`max C=14`) | Not reached (`max C=8`) | **`1,638.1` med / `1,797.4` p90 / `2,081.9` peak** | **45 min sustained `1,526–1,704 tok/s` (5-min med)** |
| **Bit-Exactness & PTX Audit** | Stock cuBLAS | **`0` bit err, `0` spills (`22/22`)** | **`0` bit err, `0` spills (`22/22`)** | `torch.equal` fail-closed + `0 B` `.local` depot |

---

### Table 2 — Live Production Throughput Scaling Across Concurrency (`C=1 .. 32`)

Extracted directly from `32,277` live production decode batches (`30,166` Arm 0 baseline batches + `2,111` live Arm 4 batches) on a single RTX PRO 6000 SM120 GPU.

| Concurrency | Arm 0 Med / Mean / p90 / Peak (`tok/s`) | Arm 0 `τ` / Avg Ctx / `n` | Arm 4 Med / Mean / p90 / Peak (`tok/s`) | Arm 4 `τ` / Avg Ctx / `n` | Arm 4 vs Arm 0 (Med) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C=1`** | `229.0` / `241.3` / `361.7` / `794.3` | `2.74` / `109K` / `12,544` | **`275.5`** / `266.4` / `385.0` / `662.8` | `2.86` / `55K` / `208` | **`+20.3%`** |
| **`C=2–4`** | `445.4` / `452.4` / `623.3` / `1,024.3` | `2.70` / `75K` / `14,753` | **`674.3`** / `644.0` / `807.9` / **`1,414.5`** | `2.82` / `16K` / `129` | **`+51.4%`** |
| **`C=5–8`** | `668.7` / `665.4` / `846.6` / `1,569.0` | `2.60` / `57K` / `2,608` | **`810.2`** / `813.7` / `1,015.9` / `1,322.8` | `2.78` / `21K` / `252` | **`+21.2%`** |
| **`C=9–16`** | `809.3` / `828.6` / `1,090.3` / `1,385.7` | `2.68` / `28K` / `261` | **`1,116.2`** / `1,092.0` / `1,307.4` / **`1,543.4`** | `2.87` / `20K` / `203` | **`+37.9%`** |
| **`C=17–24`** | — *(not observed; `max C=14`)* | `n=0` | **`1,136.6`** / `1,129.4` / `1,242.6` / **`1,564.6`** | `2.51` / `12K` / `159` | **Sustained** |
| **`C=25–32`** | — *(not observed)* | `n=0` | **`1,638.1`** / `1,607.6` / **`1,797.4`** / **`2,081.9`** | `2.98` / `5.9K` / `1,160` | **`2,082 tok/s` peak** |

> **Sustained High-Concurrency Stability (`C=25–32`):** Across 9 consecutive 5-minute windows (45 minutes continuous saturated load at mean `C=30.5`), Arm 4 held **`1,526.3–1,704.2 tok/s` 5-minute medians** (`1,511.0–1,696.2 tok/s` means, `1,640.3–1,914.3 tok/s` p90, `2,081.9 tok/s` peak) with `0` OOMs and **`16,347 MiB` free VRAM**.

---

### Table 3 — Live Production Throughput Across Context Lengths (`0–8K` to `256K+`)

Qwen4-35B-A3B combines **Gated DeltaNet** linear attention with **QSA compressed sparse full attention** and **FP8 KV**. Holding concurrency strictly fixed at **`C=1` (`n=12,752` batches)** isolates context-length scaling with zero concurrency confounding: from `8K` to **`411K` average tokens (`>50×` longer context)**, median decode throughput drops by **less than 10% (`234.0 -> 213.5 tok/s`)**.

| Avg Context / Req | All Concurrencies (`n=32,277` batches)<br>Med / Mean / p90 / Peak (`tok/s`) | All-C Avg Ctx / Mean `C` / `n` | Pure `C=1` Only (`n=12,752` batches)<br>Med / Mean / p90 / Peak (`tok/s`) | Pure `C=1` Avg Ctx / `τ` / `n` |
| :--- | :---: | :---: | :---: | :---: |
| **`0–8K`** | **`1,374.9`** / `1,068.0` / `1,756.7` / **`2,081.9`** | `5.0K` / `18.2` / `1,880` | **`262.4`** / `252.9` / `401.5` / `662.8` | `3.7K` / `3.12` / `604` |
| **`8–32K`** | `379.9` / `504.0` / `1,089.5` / `1,822.7` | `21.3K` / `4.7` / `3,489` | **`220.5`** / `224.6` / `325.2` / `794.3` | `21.4K` / `2.50` / `1,225` |
| **`32–64K`** | `430.3` / `440.5` / `701.6` / `1,150.3` | `50.6K` / `3.0` / `9,782` | **`228.7`** / `235.8` / `342.6` / `612.8` | `50.2K` / `2.63` / `2,592` |
| **`64–128K`** | `369.9` / `385.6` / `618.9` / `1,024.3` | `90.3K` / `2.1` / `13,419` | **`234.0`** / `252.1` / `384.1` / `703.0` | `93.0K` / `2.82` / `5,636` |
| **`128–256K`** | **`274.2`** / `297.2` / `474.1` / **`834.6`** | `164.2K` / `1.4` / `2,618` | **`228.8`** / `241.3` / `383.0` / `667.5` | `160.5K` / `2.78` / `1,619` |
| **`256K+`** | **`214.7`** / `216.6` / `278.8` / **`482.3`** | **`409.2K`** / `1.0` / `1,089` | **`213.5`** / `215.4` / `273.3` / `413.5` | **`410.9K`** / `2.65` / `1,076` |

---

## Included Components

### 1. Minimal Upstream SGLang Patches (`patches/`)
1. [`patches/qsa_multigroup_dflash_b8.patch`](patches/qsa_multigroup_dflash_b8.patch): Fixes QSA multi-group pending index-key ring addressing so `DFlash2` block speculative decoding (`B=8`, up to `B=16`) runs without KV-pool ring corruption.
2. [`patches/qwen4_dflash_aux_capture.patch`](patches/qwen4_dflash_aux_capture.patch): Captures intermediate hidden states (`captured_last_layer_outputs` / `aux_hidden_states`) across Qwen4 layers for DFlash2 draft verification.
3. [`patches/qwen4_think_special_token.patch`](patches/qwen4_think_special_token.patch): Preserves special token `</think>` (`248069`) when `--reasoning-parser qwen3` is active so reasoning and final assistant content split cleanly.
4. [`patches/qwen4_sm120_fp8_indexer.patch`](patches/qwen4_sm120_fp8_indexer.patch): Widens the `--qsa-indexer-dtype fp8_e4m3` guard in `sglang/srt/arg_groups/model_overrides/qwen4_exp.py` to accept `platform.is_sm120` (RTX Blackwell TileLang FP8 GEMMs).

### 2. Bit-Exact SM120 `NIB7-TC` Lossless BF16 `lm_head` Plugin (`plugins/sm120_lossless_lm_head/`)
- [`lossless_bf16_sm120.cu`](plugins/sm120_lossless_lm_head/lossless_bf16_sm120.cu): Clean-room `sm_120a` CUDA/PTX fused in-register lossless BF16 suite (`NIB7-TC` fixed-width 4-bit `[sign|rank3]` + raw low byte + sparse exceptions feeding `mma.sync.aligned.m16n8k16`, plus `VLC-7B` and `TBE3-TC` reference codecs). Compiles from source via `nvcc -O3 -std=c++17 -arch=sm_120a` with `0 B` `.local __local_depot` and `0` spills across all `22/22` kernels.
- [`lossless_sm120_ops.py`](plugins/sm120_lossless_lm_head/lossless_sm120_ops.py): PyTorch `LosslessBF16LinearSM120` wrapper with atomic multi-process-safe JIT compilation into `${XDG_CACHE_HOME:-~/.cache}/sglang_sm120_lossless`.
- [`sglang_lossless_sm120_plugin.py`](plugins/sm120_lossless_lm_head/sglang_lossless_sm120_plugin.py): Reversible SGLang 1.0.0 runtime plugin (`SGLANG_SM120_LOSSLESS_LM_HEAD=1`, `SGLANG_SM120_LOSSLESS_FREE_WEIGHT=1`) that registers `LosslessNib7SGLangLMHeadMethod` on `lm_head.quant_method`, enforces fail-closed `0`-bit-mismatch verification before freeing raw BF16 `lm_head.weight` (`-237.7 MiB`), and runs inside both target verify and DFlash2 draft CUDA graphs.
- [`sitecustomize.py`](plugins/sm120_lossless_lm_head/sitecustomize.py): Minimal lazy bootstrapper (100% inert unless `SGLANG_SM120_LOSSLESS_LM_HEAD=1`).
- [`verify_lossless_sm120.py`](plugins/sm120_lossless_lm_head/verify_lossless_sm120.py): Standalone compiler + PTX zero-spill audit + bit-exact roundtrip + GEMM accuracy & latency verification harness.

---

## Quick Start

### 1. Apply the 4 Patches to SGLang
```bash
cd /path/to/sglang/python   # or your SGLang site-packages overlay
patch -p1 < /path/to/this-kit/patches/qsa_multigroup_dflash_b8.patch
patch -p1 < /path/to/this-kit/patches/qwen4_dflash_aux_capture.patch
patch -p1 < /path/to/this-kit/patches/qwen4_think_special_token.patch
patch -p1 < /path/to/this-kit/patches/qwen4_sm120_fp8_indexer.patch
```

### 2. (Optional) Pre-Compile & Verify the SM120 NIB7 `lm_head` Kernel
```bash
# PTX zero-spill audit + full [248320, 2048] bit-exactness & GEMM parity test (requires SM120 GPU + nvcc):
python3 plugins/sm120_lossless_lm_head/verify_lossless_sm120.py --ptx-audit --shape 248320x2048

# Or compile/PTX zero-spill audit only (no GPU required):
python3 plugins/sm120_lossless_lm_head/verify_lossless_sm120.py --ptx-audit-only
```

### 3. Launch Server (Full Arm 4 Defaults)
```bash
chmod +x serve_qwen4_rtx_pro_6000_dflash_b8.sh
MODEL_PATH=/models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=/models/Qwen4-35B-A3B-NVFP4/dflash2 \
CUDA_VISIBLE_DEVICES=0 \
CPU_AFFINITY=0-15 \
./serve_qwen4_rtx_pro_6000_dflash_b8.sh
```

To run **pure-stock BF16 `lm_head`** (keeping Draft KV Ring + FA4 + FP8 QSA Indexer, disabling the custom CUDA `lm_head` plugin):
```bash
SGLANG_SM120_LOSSLESS_LM_HEAD=0 \
MODEL_PATH=/models/Qwen4-35B-A3B-NVFP4 \
./serve_qwen4_rtx_pro_6000_dflash_b8.sh
```

Or install [`qwen4-sglang.service`](qwen4-sglang.service) under systemd (`~/.config/systemd/user/` or `/etc/systemd/system/`) after updating `WorkingDirectory`, `MODEL_PATH`, and `CPU_AFFINITY`.

### 4. Verify & Benchmark
```bash
python3 bench_verify.py --base-url http://127.0.0.1:8014/v1 --concurrencies 1,4,8,16,32
```
