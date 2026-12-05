#!/usr/bin/env python3
"""Measure a self-hosted model: time-to-first-token and tokens/sec. Standard library only.

  python scripts/bench_local_llm.py --url http://127.0.0.1:11434/v1 --model qwen3:4b
  python scripts/bench_local_llm.py --url http://100.x.y.z:11434/v1 --model qwen3:8b --runs 3

Rule of thumb for chat: <5 tok/s feels broken, 8-15 is fine, 20+ is snappy.
"""
import argparse
import json
import statistics
import time
import urllib.request

PROMPTS = [
    "Explain in 120 words how a hash map handles collisions.",
    "Write a Python function that merges two sorted lists, with a short explanation.",
    "List 5 risks of running an always-on assistant that can control my PC, and one mitigation each.",
]


def run(url, model, prompt, key, max_tokens):
    body = json.dumps({"model": model, "stream": True, "max_tokens": max_tokens, "temperature": 0.3,
                       "messages": [{"role": "user", "content": prompt + (" /no_think" if "qwen3" in model.lower() else "")}]}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key or 'local'}"})
    t0 = time.time(); first = None; n = 0
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            try:
                tok = json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
            except Exception:
                continue
            if tok:
                n += 1
                first = first or time.time()
    end = time.time()
    return (first - t0 if first else None), (n / (end - first) if first and end > first else 0.0), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--key", default=""); ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=200)
    a = ap.parse_args()
    run(a.url, a.model, "Say hi.", a.key, 8)  # warm-up (loads the model into RAM)
    ttft, tps = [], []
    for i in range(a.runs):
        for p in PROMPTS:
            f, s, n = run(a.url, a.model, p, a.key, a.max_tokens)
            if f is not None:
                ttft.append(f); tps.append(s)
            print(f"  run {i+1}: first-token {f:.2f}s  {s:.1f} tok/s  ({n} chunks)" if f else "  run failed")
    if tps:
        print(f"\n{a.model}: median {statistics.median(tps):.1f} tok/s, median first-token {statistics.median(ttft):.2f}s")
        print("verdict:", "too slow for chat" if statistics.median(tps) < 5 else "usable" if statistics.median(tps) < 15 else "snappy")


if __name__ == "__main__":
    main()
