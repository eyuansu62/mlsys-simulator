#!/usr/bin/env python3
"""Phase C — runtime profiling of Qwen3-4B serving on the Ryzen AI MAX+ 395 iGPU.

Queries the OpenAI-compatible vLLM endpoint (default http://127.0.0.1:8000) with
streaming completions and measures:

  A. TTFT vs prompt length (prefill cost)          — concurrency=1, max_tokens=1
  B. Decode TPOT vs concurrency (batching effect)  — fixed prompt, ignore_eos, N tokens

Also samples iGPU GTT usage from sysfs before/after each group.

Stdlib-only (urllib), so it runs on the bare host with no pip installs.

Output: one JSON document on stdout AND written to --out.
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

GTT_PATH = "/sys/class/drm/card0/device/mem_info_gtt_used"


def gtt_gib():
    try:
        with open(GTT_PATH) as fh:
            return int(fh.read().strip()) / (1024 ** 3)
    except OSError:
        return None


# Prompt that reliably generates long output when ignore_eos is set.
PROMPT = ("Write a very long, detailed story about a small robot that learns to "
          "paint. Include many characters, vivid descriptions, and a slow build-up. "
          "Keep going with as much detail as possible. ")


def make_prompt(n_approx_tokens):
    # Each "word " is roughly one token; pad to reach ~n tokens.
    base = PROMPT
    rep = max(1, int(n_approx_tokens / 24))
    return (base * rep)


def one_streaming_request(base, model, prompt, max_tokens, ignore_eos, timeout=120):
    """Issue one streaming /v1/completions; return timing metrics dict."""
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "ignore_eos": bool(ignore_eos),
        "temperature": 0.0,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer none"},
        method="POST",
    )
    t0 = time.perf_counter()
    token_times = []
    n_prompt = None
    n_comp = None
    first_err = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage")
                if usage:
                    n_prompt = usage.get("prompt_tokens", n_prompt)
                    n_comp = usage.get("completion_tokens", n_comp)
                choices = obj.get("choices") or []
                if choices and choices[0].get("text"):
                    token_times.append(time.perf_counter())
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        first_err = f"{type(e).__name__}: {e}"
    t_end = time.perf_counter()

    ttft = (token_times[0] - t0) if token_times else None
    if len(token_times) >= 2:
        gaps = [token_times[i + 1] - token_times[i] for i in range(len(token_times) - 1)]
        tpot = statistics.mean(gaps)
        tpot_p99 = sorted(gaps)[min(len(gaps) - 1, int(0.99 * len(gaps)))]
    else:
        tpot, tpot_p99 = None, None

    return {
        "ok": first_err is None and bool(token_times),
        "error": first_err,
        "n_tokens": len(token_times),
        "n_prompt": n_prompt,
        "n_comp": n_comp,
        "ttft_s": ttft,
        "tpot_s": tpot,
        "tpot_p99_s": tpot_p99,
        "decode_tok_s": (len(token_times) / (t_end - t0)) if token_times else None,
        "wall_s": t_end - t0,
    }


def get_model(base):
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/v1/models", timeout=15) as r:
            return json.load(r)["data"][0]["id"]
    except Exception:
        return "qwen3-4b"


def run_prefill_sweep(base, model, prompt_lens, out):
    print(f"[A] TTFT vs prompt length (concurrency=1, max_tokens=1)", file=sys.stderr)
    rows = []
    for n in prompt_lens:
        mem_before = gtt_gib()
        r = one_streaming_request(base, model, make_prompt(n), max_tokens=1, ignore_eos=False)
        mem_after = gtt_gib()
        rows.append({"nominal_prompt_tokens": n, "actual_prompt_tokens": r["n_prompt"],
                     "ttft_s": r["ttft_s"], "wall_s": r["wall_s"], "ok": r["ok"],
                     "error": r["error"], "gtt_gib_before": mem_before, "gtt_gib_after": mem_after})
        print(f"    prompt~{n:>5} actual={r['n_prompt']:>5} ttft={r['ttft_s'] and round(r['ttft_s'],3)}s",
              file=sys.stderr)
    out["prefill_sweep"] = rows


def run_concurrency_sweep(base, model, concurrencies, prompt_tokens, n_tokens, out, max_workers=64):
    print(f"[B] Decode TPOT vs concurrency (prompt~{prompt_tokens}, max_tokens={n_tokens})", file=sys.stderr)
    rows = []
    prompt = make_prompt(prompt_tokens)
    for C in concurrencies:
        mem_before = gtt_gib()
        t0 = time.perf_counter()
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(one_streaming_request, base, model, prompt, n_tokens, True)
                    for _ in range(C)]
            for f in as_completed(futs):
                results.append(f.result())
        wall = time.perf_counter() - t0
        ok = [r for r in results if r["ok"]]
        total_tokens = sum(r["n_tokens"] for r in ok)
        agg_tok_s = total_tokens / wall if wall > 0 else None
        tpots = [r["tpot_s"] for r in ok if r["tpot_s"]]
        rows.append({
            "concurrency": C,
            "n_ok": len(ok),
            "total_tokens": total_tokens,
            "wall_s": wall,
            "aggregate_output_tok_s": agg_tok_s,
            "per_req_tpot_mean_s": statistics.mean(tpots) if tpots else None,
            "per_req_tpot_p99_s": (sorted([r["tpot_p99_s"] for r in ok if r["tpot_p99_s"]])[-1]
                                   if any(r["tpot_p99_s"] for r in ok) else None),
            "per_req_decode_tok_s_mean": (statistics.mean([r["decode_tok_s"] for r in ok if r["decode_tok_s"]])
                                          if any(r["decode_tok_s"] for r in ok) else None),
            "errors": [r["error"] for r in results if not r["ok"]][:3],
            "gtt_gib_before": mem_before, "gtt_gib_after": gtt_gib(),
        })
        print(f"    C={C:>3} ok={len(ok)}/{C} agg={agg_tok_s and round(agg_tok_s,1)} tok/s "
              f"tpot={rows[-1]['per_req_tpot_mean_s'] and round(rows[-1]['per_req_tpot_mean_s']*1000,1)}ms",
              file=sys.stderr)
    out["concurrency_sweep"] = rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="phase_c_results.json")
    ap.add_argument("--prompt-lens", default="128,512,2048,4096")
    ap.add_argument("--concurrencies", default="1,2,4,8,16,32")
    ap.add_argument("--sweep-prompt", type=int, default=512)
    ap.add_argument("--sweep-tokens", type=int, default=128)
    args = ap.parse_args()

    model = get_model(args.base)
    out = {"model": model, "base": args.base, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "gtt_gib_start": gtt_gib()}
    print(f"model={model}", file=sys.stderr)

    run_prefill_sweep(args.base, model, [int(x) for x in args.prompt_lens.split(",")], out)
    run_concurrency_sweep(args.base, model, [int(x) for x in args.concurrencies.split(",")],
                          args.sweep_prompt, args.sweep_tokens, out)
    out["gtt_gib_end"] = gtt_gib()

    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
