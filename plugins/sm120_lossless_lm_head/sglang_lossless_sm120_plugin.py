#!/usr/bin/env python3
"""
Clean, reversible SGLang 1.0.0 runtime plugin attaching bit-exact SM120
`LosslessBF16LinearSM120(codec="nib7")` onto Qwen4-35B-A3B's BF16 `lm_head`
(`[248320, 2048]`) for both target verify (`LogitsProcessor._compute_lm_head`)
and DFlash2 draft candidate projection (`dflash._project_candidate_logits`).

Env toggles (100% inert unless `SGLANG_SM120_LOSSLESS_LM_HEAD=1`):
  - `SGLANG_SM120_LOSSLESS_LM_HEAD=1`: enable bit-exact NIB7-TC `lm_head`.
  - `SGLANG_SM120_LOSSLESS_FREE_WEIGHT=1` (default `1`):
      Attach `LosslessNib7SGLangLMHeadMethod` to `lm_head.quant_method`,
      verify 0 bit mismatches fail-closed, and free raw BF16 `lm_head.weight`
      (`970.0 -> 732.3 MiB`, saving `-237.7 MiB` VRAM BEFORE KV cache sizing).
      Uses SGLang's native `should_apply_lm_head_quant_method` dispatch so both
      `LogitsProcessor` (via fast `cast_to_float32_logits`) and `DFlash2`
      `_SelectorDraftSampler` run 100% inside CUDA graphs with zero extra copy.
  - `SGLANG_SM120_LOSSLESS_FREE_WEIGHT=0`:
      Keep raw BF16 `lm_head.weight` intact, dispatch `NIB7-TC` for
      `1 <= M <= SGLANG_SM120_LOSSLESS_MAX_M` (default `48`) and fall back to
      stock cuBLAS for `M > MAX_M` (`C >= 7`).
"""
from __future__ import annotations

import gc
import importlib.abc
import importlib.util
import inspect
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional, Tuple

_HERE = str(Path(__file__).resolve().parent)
_PATCHED: set[str] = set()
_LOGGED: set[str] = set()
# Module-level registry avoids attaching nn.Module attributes onto SGLang modules
# (prevents circular _modules references during model.eval()).
_LOSSLESS_BY_HEAD_ID: dict[int, Any] = {}


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _max_m() -> int:
    return int(os.environ.get("SGLANG_SM120_LOSSLESS_MAX_M", "48"))


def _free_weight_enabled() -> bool:
    return _flag("SGLANG_SM120_LOSSLESS_FREE_WEIGHT", "1")


def _log(msg: str) -> None:
    print(f"[SGLANG_LOSSLESS_SM120 pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def _log_once(tag: str, msg: str) -> None:
    if tag not in _LOGGED:
        _LOGGED.add(tag)
        _log(f"FIRST_CALL {tag}: {msg}")


def _run_lossless_nib7(lossless: Any, x: Any, bias: Any = None):
    import torch
    import torch.nn.functional as F

    orig_shape = x.shape
    x2d = x.reshape(-1, lossless.K)
    if x2d.dtype != torch.bfloat16:
        x2d = x2d.to(torch.bfloat16)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M = int(x2d.shape[0])
    if M == 0:
        return torch.empty((*orig_shape[:-1], lossless.N), dtype=torch.bfloat16, device=x.device)

    stream = torch.cuda.current_stream().cuda_stream
    xp = x2d if lossless.K == lossless.K_pad else F.pad(x2d, (0, lossless.K_pad - lossless.K))
    out = torch.empty((M, lossless.N), dtype=torch.bfloat16, device=x.device)

    if M <= 256:
        rc = lossless.lib.sm120_nib7_gemm_launch(
            stream,
            lossless.T0,
            lossless.T1,
            lossless.nib_plane.data_ptr(),
            lossless.raw_plane.data_ptr(),
            lossless.exc_data.data_ptr(),
            lossless.exc_bases.data_ptr(),
            lossless.exc_cnt.data_ptr(),
            xp.data_ptr(),
            0,
            out.data_ptr(),
            M,
            lossless.N,
            lossless.K,
            1,
        )
        if rc != 0:
            raise RuntimeError(
                f"sm120_nib7_gemm_launch failed rc={rc} M={M} N={lossless.N} K={lossless.K}"
            )
    else:
        for m0 in range(0, M, 64):
            m1 = min(M, m0 + 64)
            rc = lossless.lib.sm120_nib7_gemm_launch(
                stream,
                lossless.T0,
                lossless.T1,
                lossless.nib_plane.data_ptr(),
                lossless.raw_plane.data_ptr(),
                lossless.exc_data.data_ptr(),
                lossless.exc_bases.data_ptr(),
                lossless.exc_cnt.data_ptr(),
                xp[m0:m1].data_ptr(),
                0,
                out[m0:m1].data_ptr(),
                m1 - m0,
                lossless.N,
                lossless.K,
                1,
            )
            if rc != 0:
                raise RuntimeError(
                    f"sm120_nib7_gemm_launch(chunk) failed rc={rc} M={m1 - m0} N={lossless.N} K={lossless.K}"
                )

    if bias is not None:
        out = out + bias.to(out.dtype)
    return out.reshape(*orig_shape[:-1], lossless.N)


class LosslessNib7SGLangLMHeadMethod:
    """SGLang-compatible lm_head quant_method running 100% bit-exact SM120 NIB7-TC.

    Class name intentionally sits outside SGLang's `_UNQUANTIZED_LM_HEAD_METHODS`
    so `should_apply_lm_head_quant_method(lm_head, lm_head.quant_method)` returns
    True across `LogitsProcessor._compute_lm_head`, `dflash.candidate_topk`, and
    `DFlashWorkerV2._build_draft_sampler` (`_SelectorDraftSampler` CUDA-graph path).
    """

    def __init__(self, lossless: Any) -> None:
        self._lossless = lossless

    def process_weights_after_loading(self, layer: Any) -> None:
        return None

    def create_weights(self, *args: Any, **kwargs: Any) -> None:
        return None

    def apply(self, layer: Any, x: Any, bias: Optional[Any] = None) -> Any:
        import torch

        capturing = torch.cuda.is_current_stream_capturing() if x.is_cuda else False
        M = int(x.numel() // self._lossless.K) if x.numel() > 0 else 0
        tag = f"nib7_quant_method_{'capture' if capturing else 'live'}_m{min(M, 256)}"
        _log_once(
            tag,
            f"active LosslessNib7SGLangLMHeadMethod M={M} N={self._lossless.N} capturing={capturing}",
        )
        return _run_lossless_nib7(self._lossless, x, bias=bias)


def _init_lossless_on_lm_head(lm_head: Any, *, eager: bool = False) -> Optional[Any]:
    hid = id(lm_head)
    existing = _LOSSLESS_BY_HEAD_ID.get(hid)
    if existing is not None:
        return existing

    import torch
    from torch import nn

    if torch.cuda.is_current_stream_capturing():
        return None
    if getattr(lm_head, "_sm120_lossless_failed", False):
        return None

    w = getattr(lm_head, "weight", None)
    if w is None or w.dtype != torch.bfloat16 or w.ndim != 2 or not w.is_cuda:
        lm_head._sm120_lossless_failed = True
        return None
    if int(w.shape[0]) < 65536 or int(w.shape[1]) % 32 != 0:
        lm_head._sm120_lossless_failed = True
        return None

    try:
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        from lossless_sm120_ops import LosslessBF16LinearSM120

        t0 = time.time()
        lossless = LosslessBF16LinearSM120(w, codec="nib7")

        # Mandatory fail-closed 0-bit-mismatch verification OUTSIDE CUDA graph capture
        dq = lossless.dequantize()
        exact = bool(torch.equal(dq, w))
        del dq
        if not exact:
            _log("ERROR: LosslessBF16LinearSM120 bit-exact check FAILED -- keeping stock cuBLAS lm_head")
            lm_head._sm120_lossless_failed = True
            return None

        # Pre-warm sm120_nib7_gemm_launch across low-M and high-M kernels BEFORE graph capture
        dev = w.device
        for wm in (1, 7, 8, 32, 64):
            dx = torch.zeros((wm, lossless.K), dtype=torch.bfloat16, device=dev)
            _ = _run_lossless_nib7(lossless, dx)
            del dx

        raw_mb = w.nbytes / (1024.0 * 1024.0)
        cmp_mb = lossless.compressed_bytes / (1024.0 * 1024.0)
        _LOSSLESS_BY_HEAD_ID[hid] = lossless

        free_w = _free_weight_enabled()
        if free_w:
            lm_head.quant_method = LosslessNib7SGLangLMHeadMethod(lossless)
            lm_head.weight = nn.Parameter(
                torch.empty((0,), dtype=torch.bfloat16, device=dev),
                requires_grad=False,
            )
            del w
            gc.collect()
            torch.cuda.empty_cache()
            _log(
                f"Initialized BIT-EXACT LosslessBF16LinearSM120(codec=nib7, free_weight=True, eager={eager}) "
                f"on lm_head ({lossless.N}x{lossless.K}) in {time.time()-t0:.2f}s: "
                f"{raw_mb:.1f} -> {cmp_mb:.1f} MiB (NET -{raw_mb - cmp_mb:.1f} MiB VRAM freed BEFORE KV sizing, "
                f"0 bit mismatches, pre-warmed M=1,7,8,32,64)"
            )
        else:
            _log(
                f"Initialized BIT-EXACT LosslessBF16LinearSM120(codec=nib7, free_weight=False, eager={eager}) "
                f"on lm_head ({lossless.N}x{lossless.K}) in {time.time()-t0:.2f}s: "
                f"raw={raw_mb:.1f} MiB kept + packed={cmp_mb:.1f} MiB (hybrid 1<=M<={_max_m()} -> NIB7, M>{_max_m()} -> cuBLAS, "
                f"0 bit mismatches, pre-warmed M=1,7,8,32,64)"
            )
        return lossless
    except Exception as exc:
        _log(f"WARNING: LosslessBF16LinearSM120 init failed ({exc!r}); keeping stock cuBLAS lm_head")
        lm_head._sm120_lossless_failed = True
        return None


def _find_lm_head(model: Any) -> Optional[Any]:
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "language_model"):
        lm_head = getattr(model.language_model, "lm_head", None)
    if lm_head is None:
        for name, mod in model.named_modules():
            w = getattr(mod, "weight", None)
            if "lm_head" in name and w is not None and w.ndim == 2 and int(w.shape[0]) >= 65536:
                lm_head = mod
                break
    return lm_head


def patch_qwen4_exp(mod: Any) -> None:
    if "qwen4_exp" in _PATCHED or not _flag("SGLANG_SM120_LOSSLESS_LM_HEAD", "0"):
        return
    _PATCHED.add("qwen4_exp")

    cls = getattr(mod, "Qwen4ExpForConditionalGeneration", None)
    if cls is None or not hasattr(cls, "load_weights"):
        return
    orig_load_weights = cls.load_weights

    def patched_load_weights(self, weights: Iterable[Tuple[str, Any]]):
        res = orig_load_weights(self, weights)
        lm_head = _find_lm_head(self)
        if lm_head is not None:
            _init_lossless_on_lm_head(lm_head, eager=True)
        else:
            _log("WARNING: Could not find BF16 lm_head on Qwen4ExpForConditionalGeneration after load_weights")
        return res

    cls.load_weights = patched_load_weights
    _log(
        f"Patched Qwen4ExpForConditionalGeneration.load_weights -> eager LosslessBF16LinearSM120(nib7) "
        f"(free_weight={_free_weight_enabled()}, max_M={_max_m()})"
    )


def patch_logits_processor(mod: Any) -> None:
    if "logits_processor" in _PATCHED or not _flag("SGLANG_SM120_LOSSLESS_LM_HEAD", "0"):
        return
    if _free_weight_enabled():
        # In free_weight=1 mode, LogitsProcessor._compute_lm_head natively dispatches
        # via `should_apply_lm_head_quant_method` -> LosslessNib7SGLangLMHeadMethod.apply.
        _PATCHED.add("logits_processor")
        _log("LogitsProcessor will dispatch natively via LosslessNib7SGLangLMHeadMethod (free_weight=True)")
        return
    _PATCHED.add("logits_processor")

    import torch

    cls = getattr(mod, "LogitsProcessor", None)
    if cls is None or not hasattr(cls, "_compute_lm_head"):
        return
    orig_compute = cls._compute_lm_head
    max_m = _max_m()

    def patched_compute_lm_head(
        self,
        hidden_states: torch.Tensor,
        lm_head: Any,
        embedding_bias=None,
        *,
        out=None,
    ) -> torch.Tensor:
        lossless = _LOSSLESS_BY_HEAD_ID.get(id(lm_head))
        if (
            lossless is not None
            and embedding_bias is None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and 1 <= int(hidden_states.shape[0]) <= max_m
            and not getattr(self, "use_fp32_lm_head", False)
        ):
            M = int(hidden_states.shape[0])
            capturing = torch.cuda.is_current_stream_capturing()
            tag = "lossless_hybrid_target_capture" if capturing else "lossless_hybrid_target_live"
            _log_once(tag, f"active hybrid NIB7-TC target lm_head M={M} capturing={capturing}")
            # Return BF16 directly so LogitsProcessor._copy_logits_to_buffer uses
            # SGLang's fast `cast_to_float32_logits` kernel.
            return _run_lossless_nib7(lossless, hidden_states)
        return orig_compute(self, hidden_states, lm_head, embedding_bias, out=out)

    cls._compute_lm_head = patched_compute_lm_head
    _log(f"Patched LogitsProcessor._compute_lm_head -> hybrid NIB7-TC for 1<=M<={max_m} (free_weight=False)")


def patch_dflash(mod: Any) -> None:
    if "dflash" in _PATCHED or not _flag("SGLANG_SM120_LOSSLESS_LM_HEAD", "0"):
        return
    if _free_weight_enabled():
        _PATCHED.add("dflash")
        _log("dflash._project_candidate_logits will dispatch natively via LosslessNib7SGLangLMHeadMethod (free_weight=True)")
        return
    _PATCHED.add("dflash")

    import torch

    max_m = _max_m()
    wrapped = 0
    for fn_name, obj in list(vars(mod).items()):
        if not inspect.isfunction(obj):
            continue
        try:
            params = set(inspect.signature(obj).parameters.keys())
        except Exception:
            continue
        if not {"hidden", "lm_head", "num_org", "use_quant_head"}.issubset(params):
            continue

        def _make_wrapper(fn, name):
            def _wrapped(hidden, lm_head, *args, **kwargs):
                use_quant_head = kwargs.get("use_quant_head", False)
                num_org = kwargs.get("num_org", None)
                lossless = _LOSSLESS_BY_HEAD_ID.get(id(lm_head))
                if (
                    lossless is not None
                    and not use_quant_head
                    and hidden.is_cuda
                    and hidden.dtype == torch.bfloat16
                    and hidden.ndim == 2
                    and 1 <= int(hidden.shape[0]) <= max_m
                ):
                    capturing = torch.cuda.is_current_stream_capturing()
                    tag = f"lossless_hybrid_dflash_{name}_{'capture' if capturing else 'live'}"
                    _log_once(tag, f"active hybrid NIB7-TC DFlash2 draft lm_head M={int(hidden.shape[0])} capturing={capturing}")
                    logits = _run_lossless_nib7(lossless, hidden)
                    if num_org is not None and int(logits.shape[-1]) > int(num_org):
                        logits = logits[:, : int(num_org)].contiguous()
                    return logits
                return fn(hidden, lm_head, *args, **kwargs)

            return _wrapped

        setattr(mod, fn_name, _make_wrapper(obj, fn_name))
        wrapped += 1
        _log(f"Patched dflash.{fn_name} -> hybrid NIB7-TC for 1<=M<={max_m} (free_weight=False)")
    if wrapped == 0:
        _log("WARNING: No matching _project_candidate_logits helper found in sglang.srt.models.dflash")


_PATCHERS = {
    "sglang.srt.models.qwen4_exp": patch_qwen4_exp,
    "sglang.srt.layers.logits_processor": patch_logits_processor,
    "sglang.srt.models.dflash": patch_dflash,
}


class _LosslessPostLoadFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _PATCHERS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module
        patch_fn = _PATCHERS[fullname]

        def wrapped_exec(module):
            orig_exec(module)
            try:
                patch_fn(module)
            except Exception as exc:
                _log(f"ERROR patching {module.__name__}: {exc!r}")

        spec.loader.exec_module = wrapped_exec  # type: ignore[method-assign]
        return spec


def install_import_hooks() -> None:
    if not _flag("SGLANG_SM120_LOSSLESS_LM_HEAD", "0"):
        return
    for name, fn in _PATCHERS.items():
        if name in sys.modules:
            try:
                fn(sys.modules[name])
            except Exception as exc:
                _log(f"ERROR patching loaded {name}: {exc!r}")
    if not any(type(f).__name__ == "_LosslessPostLoadFinder" for f in sys.meta_path):
        sys.meta_path.insert(0, _LosslessPostLoadFinder())
        _log(
            f"Installed SGLang SM120 lossless lm_head import hooks "
            f"(free_weight={_free_weight_enabled()}, max_M={_max_m()})"
        )
