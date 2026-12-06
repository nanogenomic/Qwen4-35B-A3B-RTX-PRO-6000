# Qwen4-35B-A3B-NVFP4 on RTX PRO 6000 (Blackwell SM120) — SGLang + DFlash2 B=8 Kit

Production-tested configuration and 3 minimal upstream SGLang bugfix patches for serving **Integral `Qwen4-35B-A3B-NVFP4`** (Apache-2.0) with **DFlash2 (`B=8`) speculative decoding**, **FP8 (`fp8_e4m3`) KV cache**, and **120 GiB HiCache** (`~9.23M` total KV tokens) at **1M context** on a single **NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120)** GPU.

## Model & License
- **Base Model:** [Integral `Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral/Qwen4-35B-A3B-NVFP4) (Apache-2.0)
- **Kit License:** Apache-2.0 (`LICENSE`)

## Measured Throughput (Single RTX PRO 6000 SM120, `DFlash2 B=8`)
| Concurrency | Aggregate Decode | Speculative Accept Length | Config Highlights |
| ---: | ---: | ---: | :--- |
| `C=1` | **263 tok/s** | `4.47` | FP8 KV + `chunked-prefill=8192` + `PDI=8` |
| `C=4` | **972 tok/s** | `4.47` | `SGLANG_QSA_MULTIGROUP_RING=1` |
| `C=8` | **1,043 tok/s** | `4.47` | 120 GiB HiCache (`9.23M` KV pool) |
| `C=16` | **1,734 tok/s** | `4.47` | Up to `32` concurrent running requests |

## Included Upstream Bugfix Patches (`patches/`)
1. [`patches/qsa_multigroup_dflash_b8.patch`](patches/qsa_multigroup_dflash_b8.patch): Fixes QSA multi-group pending index-key ring addressing so `DFlash2` block speculative decoding (`B=8`, up to `B=16`) runs without KV-pool ring corruption.
2. [`patches/qwen4_dflash_aux_capture.patch`](patches/qwen4_dflash_aux_capture.patch): Captures intermediate hidden states (`captured_last_layer_outputs` / `aux_hidden_states`) across Qwen4 layers for DFlash2 draft verification.
3. [`patches/qwen4_think_special_token.patch`](patches/qwen4_think_special_token.patch): Preserves special token `</think>` (`248069`) when `--reasoning-parser qwen3` is active so reasoning and final assistant content split cleanly.

## Quick Start

### 1. Apply the 3 patches to SGLang
```bash
cd /path/to/sglang/python   # or site-packages overlay
patch -p1 < /path/to/this-kit/patches/qsa_multigroup_dflash_b8.patch
patch -p1 < /path/to/this-kit/patches/qwen4_dflash_aux_capture.patch
patch -p1 < /path/to/this-kit/patches/qwen4_think_special_token.patch
```

### 2. Launch Server
```bash
chmod +x serve_qwen4_rtx_pro_6000_dflash_b8.sh
MODEL_PATH=/models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=/models/Qwen4-35B-A3B-NVFP4/dflash2 \
CUDA_VISIBLE_DEVICES=0 \
CPU_AFFINITY=0-15 \
./serve_qwen4_rtx_pro_6000_dflash_b8.sh
```

Or install `qwen4-sglang.service` under systemd (`~/.config/systemd/user/` or `/etc/systemd/system/`) after updating `WorkingDirectory`, `MODEL_PATH`, and `CPU_AFFINITY`.

### 3. Verify & Benchmark
```bash
python3 bench_verify.py --base-url http://127.0.0.1:8014/v1 --concurrencies 1,4,8,16
```
