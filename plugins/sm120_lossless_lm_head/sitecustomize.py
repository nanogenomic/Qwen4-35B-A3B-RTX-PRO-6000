"""Lazy sitecustomize bootstrap for the SM120 bit-exact NIB7 lm_head SGLang plugin."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_PLUGIN_DIR = str(Path(__file__).resolve().parent)
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)


def _truthy(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


if _truthy("SGLANG_SM120_LOSSLESS_LM_HEAD"):
    try:
        from sglang_lossless_sm120_plugin import install_import_hooks as _install_lossless_hooks

        _install_lossless_hooks()
    except Exception as _exc:
        print(
            f"[SGLANG_LOSSLESS_SM120] sitecustomize hook error: {_exc!r}",
            file=sys.stderr,
            flush=True,
        )
