#!/usr/bin/env python3
"""Build, PTX zero-spill audit, and bit-exact verification for SM120 NIB7 lm_head.

Checks:
  1. Compiles `lossless_bf16_sm120.cu` for `sm_120a` and audits PTX + ptxas output
     to verify 0 `.local __local_depot` and 0 register spills across all kernels.
  2. Encodes a BF16 weight matrix with `LosslessBF16LinearSM120(codec="nib7")` and
     verifies 0 bit mismatches (`torch.equal(dequantize(), weight)`).
  3. Verifies fused Tensor-Core GEMM output parity vs `F.linear` across M=1,8,32,64
     and reports compressed VRAM footprint + CUDA-event latency.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Tuple

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from lossless_sm120_ops import _resolve_nvcc


def run_ptx_audit() -> dict:
    cu_path = _HERE / "lossless_bf16_sm120.cu"
    nvcc = _resolve_nvcc()
    with tempfile.TemporaryDirectory(prefix="nib7_ptx_") as tmp:
        ptx_out = Path(tmp) / "lossless_bf16_sm120.ptx"
        cubin_out = Path(tmp) / "lossless_bf16_sm120.cubin"

        subprocess.run(
            [nvcc, "-O3", "-std=c++17", "-arch=sm_120a", "-ptx", str(cu_path), "-o", str(ptx_out)],
            check=True,
        )
        ptx_text = ptx_out.read_text(errors="replace")
        local_depots = len(re.findall(r"\.local\s+[^\n]*__local_depot", ptx_text))

        proc = subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "-arch=sm_120a",
                "-cubin",
                "-Xptxas",
                "-v",
                str(cu_path),
                "-o",
                str(cubin_out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        ptxas_log = proc.stdout + "\n" + proc.stderr
        entries = re.findall(r"Compiling entry function '([^']+)'", ptxas_log)
        spills = re.findall(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", ptxas_log)
        nonzero_spills = sum(1 for st, ld in spills if int(st) > 0 or int(ld) > 0)

    result = {
        "nvcc": nvcc,
        "local_depot_count": local_depots,
        "ptxas_kernel_entries": len(entries),
        "nonzero_spills": nonzero_spills,
    }
    print(f"PTX audit: {result}")
    if local_depots != 0 or nonzero_spills != 0:
        raise RuntimeError(f"PTX spill gate FAILED: {result}")
    return result


def _time_cuda_op(fn, warmup: int, iters: int) -> float:
    import torch

    for _ in range(warmup):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / float(iters)


def _check_single_m(mod, weight, m: int, k_cols: int, warmup: int, iters: int) -> Tuple[float, float, float, float]:
    import torch
    import torch.nn.functional as F

    x = torch.randn((m, k_cols), device="cuda", dtype=torch.bfloat16)
    ref = F.linear(x, weight)
    out = mod(x)
    diff = (out.float() - ref.float()).abs()
    cos_t = F.cosine_similarity(out.float().reshape(1, -1), ref.float().reshape(1, -1))
    metrics = torch.stack([cos_t.reshape(()), diff.max().reshape(())]).cpu().tolist()
    cos, max_abs = float(metrics[0]), float(metrics[1])

    nib7_ms = _time_cuda_op(lambda: mod(x), warmup, iters)
    cublas_ms = _time_cuda_op(lambda: F.linear(x, weight), warmup, iters)
    print(
        f"  M={m:>2}: cos={cos:.7f} max_abs={max_abs:.5f} | "
        f"NIB7={nib7_ms:.3f} ms vs cuBLAS={cublas_ms:.3f} ms ({cublas_ms / max(nib7_ms, 1e-6):.2f}x)"
    )
    if cos < 0.9999:
        raise RuntimeError(f"GEMM parity check FAILED at M={m}: cos={cos}")
    return cos, max_abs, nib7_ms, cublas_ms


def run_gpu_verify(n_rows: int, k_cols: int, codec: str, warmup: int, iters: int) -> None:
    import torch
    from lossless_sm120_ops import LosslessBF16LinearSM120

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available; pass --ptx-audit-only to run compile/PTX check only.")

    torch.manual_seed(0)
    # Realistic LLM lm_head weight distribution (Gaussian std~0.02 in BF16)
    weight = (torch.randn((n_rows, k_cols), device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16)
    mod = LosslessBF16LinearSM120(weight, codec=codec)

    deq = mod.dequantize()
    exact = bool(torch.equal(deq, weight))
    raw_mib = weight.nbytes / (1024.0 * 1024.0)
    cmp_mib = mod.compressed_bytes / (1024.0 * 1024.0)
    ratio = mod.compressed_bytes / float(weight.nbytes)
    print(
        f"Codec={codec} shape={n_rows}x{k_cols}: "
        f"{raw_mib:.1f} -> {cmp_mib:.1f} MiB ({ratio * 100.0:.2f}%, saved {raw_mib - cmp_mib:.1f} MiB), "
        f"bit_exact={exact}"
    )
    if not exact:
        mismatches = int((deq.view(torch.uint16) != weight.view(torch.uint16)).sum().cpu().tolist())
        raise RuntimeError(f"Bit-exact verification FAILED: {mismatches} mismatched BF16 elements")
    del deq

    _check_single_m(mod, weight, 1, k_cols, warmup, iters)
    _check_single_m(mod, weight, 8, k_cols, warmup, iters)
    _check_single_m(mod, weight, 32, k_cols, warmup, iters)
    _check_single_m(mod, weight, 64, k_cols, warmup, iters)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build and verify SM120 bit-exact NIB7 lm_head kernel")
    ap.add_argument("--shape", default="248320x2048", help="Weight matrix shape NxK (default: Qwen4 lm_head)")
    ap.add_argument("--codec", default="nib7", choices=("nib7", "vlc"))
    ap.add_argument("--ptx-audit", action="store_true", help="Run nvcc PTX & ptxas zero-spill audit")
    ap.add_argument("--ptx-audit-only", action="store_true", help="Only run compile & PTX audit (no GPU needed)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    if args.ptx_audit or args.ptx_audit_only:
        run_ptx_audit()
    if not args.ptx_audit_only:
        n_str, k_str = args.shape.lower().split("x")
        run_gpu_verify(int(n_str), int(k_str), args.codec, args.warmup, args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
