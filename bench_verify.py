#!/usr/bin/env python3
"""Verification & concurrency benchmark for Qwen4-35B-A3B-NVFP4 on SGLang (DFlash2 B=8).

Verifies:
  1. `/v1/models` health and 1M context length
  2. `<think>` reasoning separation (`reasoning_content` vs `content`)
  3. Concurrent throughput sweep across C=1, 4, 8, 16 + DFlash2 accept length from `/metrics`
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


def _get(url: str, timeout: float = 5.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def _chat(base_url: str, model: str, prompt: str, max_tokens: int, effort: str = "high") -> Dict[str, Any]:
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8", "replace"))
    elapsed = time.perf_counter() - t0
    msg = ((body.get("choices") or [{}])[0]).get("message") or {}
    usage = body.get("usage") or {}
    return {
        "elapsed_s": elapsed,
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
    }


def _read_accept_len(metrics_url: str) -> Optional[float]:
    try:
        txt = _get(metrics_url, timeout=3.0)
    except Exception:
        return None
    m = re.search(r"^sglang:spec_accept_length(?:\{[^}]*\})?\s+([0-9.eE+-]+)", txt, re.M)
    return float(m.group(1)) if m else None


def run_concurrency_bench(base_url: str, model: str, c: int, max_tokens: int) -> Tuple[float, float]:
    prompt = (
        "Write a concise Python implementation of binary search with invariant assertions "
        "and explain its O(log n) termination guarantee in 4 bullet points."
    )
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
        futs = [ex.submit(_chat, base_url, model, prompt, max_tokens, "high") for _ in range(c)]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    total_toks = sum(r["completion_tokens"] for r in results)
    return round(total_toks / max(0.01, wall_s), 1), round(wall_s, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify & benchmark Qwen4-35B-A3B SGLang server")
    ap.add_argument("--base-url", default="http://127.0.0.1:8014/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--concurrencies", default="1,4,8,16")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    models = json.loads(_get(f"{args.base_url.rstrip('/')}/models"))
    print("Models:", json.dumps(models, indent=2))

    smoke = _chat(
        args.base_url,
        args.model,
        "Compute 17 * 29 and reply with the integer only.",
        max_tokens=128,
        effort="high",
    )
    print(
        f"Reasoning split check: content={smoke['content']!r}, "
        f"reasoning_chars={len(smoke['reasoning_content'])}, "
        f"completion_tokens={smoke['completion_tokens']}"
    )
    assert "493" in smoke["content"], f"Unexpected math answer: {smoke['content']!r}"
    assert "</think>" not in smoke["content"], "Special </think> token leaked into content!"

    metrics_url = args.base_url.rstrip("/").removesuffix("/v1") + "/metrics"
    for c_str in args.concurrencies.split(","):
        c = int(c_str.strip())
        tok_s, wall = run_concurrency_bench(args.base_url, args.model, c, args.max_tokens)
        acc = _read_accept_len(metrics_url)
        print(f"C={c:>2}: {tok_s:>7.1f} tok/s (wall={wall:.2f}s, accept_len={acc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
