#!/usr/bin/env python3
"""
Clean-Room Drop-In PyTorch / SGLang Module for SM120 Lossless BF16 GEMV/GEMM
(VLC-7B / NIB7-TC) for NVIDIA RTX PRO 6000 Blackwell (SM120).

Compiles from source on first use (`nvcc -O3 -std=c++17 -arch=sm_120a`)
using atomic temp-file replacement so multi-process SGLang startups never race.
Zero precompiled binaries. 100% bit-exact weight reconstruction guaranteed.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = os.path.dirname(os.path.abspath(__file__))
_T1_LIB: Optional[ctypes.CDLL] = None
_DEFAULT_CACHE_DIR = os.environ.get(
    "SGLANG_SM120_LOSSLESS_CACHE_DIR",
    os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
        "sglang_sm120_lossless",
    ),
)


def _resolve_cache_dir(cache_dir: Optional[str] = None) -> str:
    d = cache_dir or _DEFAULT_CACHE_DIR
    try:
        os.makedirs(d, exist_ok=True)
        return d
    except OSError:
        return "/tmp"


def _resolve_nvcc() -> str:
    nvcc_bin = os.environ.get("NVCC_BIN", "").strip()
    if nvcc_bin:
        return nvcc_bin
    cuda_home = os.environ.get("CUDA_HOME", "").strip()
    if cuda_home:
        cand = os.path.join(cuda_home, "bin", "nvcc")
        if os.path.isfile(cand):
            return cand
    if os.path.isfile("/usr/local/cuda/bin/nvcc"):
        return "/usr/local/cuda/bin/nvcc"
    return "nvcc"


def _compile_if_needed(cu_name: str, so_path: str) -> str:
    cu_path = os.path.join(_HERE, cu_name)
    if not os.path.isfile(cu_path):
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")
    if not os.path.isfile(so_path) or os.path.getmtime(cu_path) > os.path.getmtime(so_path):
        nvcc_bin = _resolve_nvcc()
        tmp_path = f"{so_path}.{os.getpid()}.tmp"
        cmd = [
            nvcc_bin,
            "-O3",
            "-std=c++17",
            "-arch=sm_120a",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            cu_path,
            "-o",
            tmp_path,
        ]
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, so_path)
    return so_path


def get_track1_lib(cache_dir: Optional[str] = None) -> ctypes.CDLL:
    global _T1_LIB
    if _T1_LIB is None:
        cdir = _resolve_cache_dir(cache_dir)
        so = _compile_if_needed("lossless_bf16_sm120.cu", os.path.join(cdir, "liblossless_bf16_sm120.so"))
        lib = ctypes.CDLL(so)
        u32p = ctypes.POINTER(ctypes.c_uint32)
        u64p = ctypes.POINTER(ctypes.c_uint64)
        u16p = ctypes.POINTER(ctypes.c_uint16)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        vp = ctypes.c_void_p

        lib.sm120_vlc_layout.argtypes = [ctypes.c_uint32, ctypes.c_uint32, u64p]
        lib.sm120_vlc_encode_bf16.argtypes = [
            u16p, ctypes.c_uint32, ctypes.c_uint32, u16p, u32p, u32p, u8p, u8p, ctypes.c_uint64, u8p
        ]
        lib.sm120_vlc_encode_bf16.restype = ctypes.c_int64
        lib.sm120_vlc_dequant_launch.argtypes = [vp, vp, vp, vp, vp, vp, vp, ctypes.c_uint32, ctypes.c_uint32]
        lib.sm120_vlc_dequant_launch.restype = ctypes.c_int
        lib.sm120_vlc_gemv_launch.argtypes = [
            vp, vp, vp, vp, vp, vp, vp, vp, vp, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32
        ]
        lib.sm120_vlc_gemv_launch.restype = ctypes.c_int

        lib.sm120_nib7_layout.argtypes = [ctypes.c_uint32, ctypes.c_uint32, u64p]
        lib.sm120_nib7_encode_bf16.argtypes = [
            u16p, ctypes.c_uint32, ctypes.c_uint32, u32p, u8p, u8p, u32p, u16p, u8p, ctypes.c_uint64
        ]
        lib.sm120_nib7_encode_bf16.restype = ctypes.c_int64
        lib.sm120_nib7_dequant_launch.argtypes = [
            vp, ctypes.c_uint32, ctypes.c_uint32, vp, vp, vp, vp, vp, vp, ctypes.c_uint32, ctypes.c_uint32
        ]
        lib.sm120_nib7_dequant_launch.restype = ctypes.c_int
        lib.sm120_nib7_gemm_launch.argtypes = [
            vp, ctypes.c_uint32, ctypes.c_uint32, vp, vp, vp, vp, vp, vp, vp, vp,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.sm120_nib7_gemm_launch.restype = ctypes.c_int
        _T1_LIB = lib
    return _T1_LIB


class LosslessBF16LinearSM120(nn.Module):
    """Drop-in lossless BF16 Linear replacement for Qwen4-35B-A3B lm_head on SM120."""

    def __init__(self, weight_bf16: torch.Tensor, codec: str = "nib7", bias: Optional[torch.Tensor] = None):
        super().__init__()
        if weight_bf16.dtype != torch.bfloat16 or weight_bf16.ndim != 2:
            raise ValueError(f"Expected 2D bfloat16 weight, got {weight_bf16.dtype} {tuple(weight_bf16.shape)}")
        self.N, self.K = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
        self.codec = codec
        self.lib = get_track1_lib()
        dev = weight_bf16.device if weight_bf16.is_cuda else torch.device("cuda")
        self.register_buffer("bias", bias.detach().to(device=dev, dtype=torch.bfloat16) if bias is not None else None)
        # One-time startup host staging (never runs in decode hot path)
        w_u16 = np.ascontiguousarray(weight_bf16.detach().to("cpu").view(torch.uint16).numpy(), dtype=np.uint16)
        out6 = (ctypes.c_uint64 * 6)()

        if codec == "nib7":
            self.lib.sm120_nib7_layout(self.N, self.K, out6)
            nb, nib_b, raw_b, self.K_pad, self.CB, self.Np = [int(x) for x in out6]
            tab2 = np.zeros(2, dtype=np.uint32)
            nib_h = np.empty(nib_b, dtype=np.uint8)
            raw_h = np.empty(raw_b, dtype=np.uint8)
            ebases_h = np.zeros(nb, dtype=np.uint32)
            ecnt_h = np.zeros(nb * 32, dtype=np.uint16)
            ecap = max(int(self.N * self.K * 0.15 * 3), 1024 * 1024)
            edata_h = np.empty(ecap, dtype=np.uint8)
            elen = self.lib.sm120_nib7_encode_bf16(
                w_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.N,
                self.K,
                tab2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                nib_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                raw_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ebases_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ecnt_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                edata_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ecap,
            )
            if elen <= 0:
                raise RuntimeError(f"sm120_nib7_encode_bf16 failed rc={elen} on {self.N}x{self.K}")
            self.T0, self.T1 = int(tab2[0]), int(tab2[1])
            self.register_buffer("nib_plane", torch.from_numpy(nib_h).to(dev))
            self.register_buffer("raw_plane", torch.from_numpy(raw_h).to(dev))
            self.register_buffer("exc_data", torch.from_numpy(edata_h[:elen].copy()).to(dev))
            self.register_buffer("exc_bases", torch.from_numpy(ebases_h).to(dev))
            self.register_buffer("exc_cnt", torch.from_numpy(ecnt_h).to(dev))
            self.compressed_bytes = int(
                self.nib_plane.nbytes
                + self.raw_plane.nbytes
                + self.exc_data.nbytes
                + self.exc_bases.nbytes
                + self.exc_cnt.nbytes
            )
        elif codec == "vlc":
            self.lib.sm120_vlc_layout(self.N, self.K, out6)
            nb, low_b, _, self.K_pad, self.CB, self.Np = [int(x) for x in out6]
            h7 = np.zeros(16, dtype=np.uint16)
            lut = np.zeros(4096, dtype=np.uint32)
            bases = np.zeros(nb, dtype=np.uint32)
            hdr = np.zeros(nb * 32, dtype=np.uint8)
            dcap = int(self.N * self.K) + 65536
            data_h = np.empty(dcap, dtype=np.uint8)
            low_h = np.empty(low_b, dtype=np.uint8)
            dlen = self.lib.sm120_vlc_encode_bf16(
                w_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.N,
                self.K,
                h7.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                bases.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                hdr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                data_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                dcap,
                low_h.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            if dlen <= 0:
                raise RuntimeError(f"sm120_vlc_encode_bf16 failed rc={dlen} on {self.N}x{self.K}")
            self.register_buffer("vlc_data", torch.from_numpy(data_h[:dlen].copy()).to(dev))
            self.register_buffer("vlc_bases", torch.from_numpy(bases).to(dev))
            self.register_buffer("vlc_hdr", torch.from_numpy(hdr).to(dev))
            self.register_buffer("vlc_lut", torch.from_numpy(lut).to(dev))
            self.register_buffer("vlc_low", torch.from_numpy(low_h).to(dev))
            self.compressed_bytes = int(
                self.vlc_data.nbytes
                + self.vlc_bases.nbytes
                + self.vlc_hdr.nbytes
                + self.vlc_lut.nbytes
                + self.vlc_low.nbytes
            )
        else:
            raise ValueError(f"Unsupported codec: {codec}")

    def dequantize(self) -> torch.Tensor:
        stream = torch.cuda.current_stream().cuda_stream
        if self.codec == "nib7":
            dev = self.nib_plane.device
            out = torch.empty((self.N, self.K), dtype=torch.uint16, device=dev)
            rc = self.lib.sm120_nib7_dequant_launch(
                stream,
                self.T0,
                self.T1,
                self.nib_plane.data_ptr(),
                self.raw_plane.data_ptr(),
                self.exc_data.data_ptr(),
                self.exc_bases.data_ptr(),
                self.exc_cnt.data_ptr(),
                out.data_ptr(),
                self.N,
                self.K,
            )
            if rc != 0:
                raise RuntimeError(f"sm120_nib7_dequant_launch failed rc={rc}")
            return out.view(torch.bfloat16)
        dev = self.vlc_data.device
        out = torch.empty((self.N, self.K_pad), dtype=torch.uint16, device=dev)
        rc = self.lib.sm120_vlc_dequant_launch(
            stream,
            self.vlc_data.data_ptr(),
            self.vlc_bases.data_ptr(),
            self.vlc_hdr.data_ptr(),
            self.vlc_lut.data_ptr(),
            self.vlc_low.data_ptr(),
            out.data_ptr(),
            self.N,
            self.K,
        )
        if rc != 0:
            raise RuntimeError(f"sm120_vlc_dequant_launch failed rc={rc}")
        return out[:, : self.K].contiguous().view(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.K)
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        M = int(x2d.shape[0])
        if M == 0:
            return torch.empty((*orig_shape[:-1], self.N), dtype=torch.bfloat16, device=x.device)

        stream = torch.cuda.current_stream().cuda_stream
        if self.codec == "nib7":
            xp = x2d if self.K == self.K_pad else F.pad(x2d, (0, self.K_pad - self.K))
            out = torch.empty((M, self.N), dtype=torch.bfloat16, device=x.device)
            if M <= 256:
                rc = self.lib.sm120_nib7_gemm_launch(
                    stream,
                    self.T0,
                    self.T1,
                    self.nib_plane.data_ptr(),
                    self.raw_plane.data_ptr(),
                    self.exc_data.data_ptr(),
                    self.exc_bases.data_ptr(),
                    self.exc_cnt.data_ptr(),
                    xp.data_ptr(),
                    0,
                    out.data_ptr(),
                    M,
                    self.N,
                    self.K,
                    1,
                )
                if rc != 0:
                    raise RuntimeError(f"sm120_nib7_gemm_launch failed rc={rc} M={M}")
            else:
                for m0 in range(0, M, 64):
                    m1 = min(M, m0 + 64)
                    rc = self.lib.sm120_nib7_gemm_launch(
                        stream,
                        self.T0,
                        self.T1,
                        self.nib_plane.data_ptr(),
                        self.raw_plane.data_ptr(),
                        self.exc_data.data_ptr(),
                        self.exc_bases.data_ptr(),
                        self.exc_cnt.data_ptr(),
                        xp[m0:m1].data_ptr(),
                        0,
                        out[m0:m1].data_ptr(),
                        m1 - m0,
                        self.N,
                        self.K,
                        1,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sm120_nib7_gemm_launch(chunk) failed rc={rc} M={m1 - m0}")
        else:
            w = self.dequantize()
            out = F.linear(x2d, w)

        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.N)
