#!/usr/bin/env python3
"""Summarize Phase C profiling results + monitor TSV into a readable table.

Usage: analyze_phase_c.py results_<stamp>.json monitor_<stamp>.tsv
Prints prefill (TTFT) table, decode/TPOT-vs-concurrency table, and the
power/DRAM envelope seen during the run.
"""
import json
import statistics
import sys


def load_results(path):
    with open(path) as fh:
        return json.load(fh)


def load_monitor(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            try:
                rows.append({
                    "ts": float(parts[0]),
                    "socket_w": float(parts[1]),
                    "gfx_w": float(parts[2]),
                    "gfx_act": float(parts[3]),
                    "dram_r_mbps": float(parts[4]),
                    "dram_w_mbps": float(parts[5]),
                    "gtt_bytes": int(float(parts[6])),
                })
            except ValueError:
                continue
    return rows


def main():
    res = load_results(sys.argv[1])
    mon = load_monitor(sys.argv[2])

    print(f"# Phase C summary — model={res.get('model')}  ts={res.get('ts')}")
    print(f"GTt start={res.get('gtt_gib_start')} GiB  end={res.get('gtt_gib_end')} GiB\n")

    print("## A. TTFT vs prompt length (prefill, concurrency=1)")
    print(f"{'nominal':>8} {'actual':>8} {'ttft_s':>9} {'gtt_before':>11} {'gtt_after':>10}")
    for r in res.get("prefill_sweep", []):
        tt = r.get("ttft_s")
        print(f"{r['nominal_prompt_tokens']:>8} {str(r.get('actual_prompt_tokens')):>8} "
              f"{tt if tt is None else round(tt, 3):>9} "
              f"{r.get('gtt_gib_before') or 0:>11.2f} {r.get('gtt_gib_after') or 0:>10.2f}")

    print("\n## B. Decode TPOT vs concurrency (prompt~512, 128 tokens/req)")
    hdr = (f"{'C':>4} {'ok':>4} {'tok':>6} {'wall_s':>8} {'agg_tok_s':>10} "
           f"{'tpot_ms':>9} {'tpot_p99_ms':>11} {'per_req_tok_s':>13}")
    print(hdr)
    for r in res.get("concurrency_sweep", []):
        tp = r.get("per_req_tpot_mean_s")
        tp99 = r.get("per_req_tpot_p99_s")
        pr = r.get("per_req_decode_tok_s_mean")
        print(f"{r['concurrency']:>4} {r['n_ok']:>4} {r['total_tokens']:>6} "
              f"{round(r['wall_s'], 1):>8} "
              f"{(r['aggregate_output_tok_s'] or 0):>10.1f} "
              f"{(tp * 1000) if tp else 0:>9.1f} "
              f"{(tp99 * 1000) if tp99 else 0:>11.1f} "
              f"{(pr or 0):>13.2f}")

    print("\n## C. Power / DRAM envelope during run (monitor, n=%d)" % len(mon))
    if mon:
        def summ(name, key, unit=""):
            vals = [m[key] for m in mon if m[key] is not None]
            if not vals:
                return
            print(f"  {name}: min={min(vals):.2f} avg={sum(vals)/len(vals):.2f} "
                  f"max={max(vals):.2f} {unit}")
        summ("socket_power", "socket_w", "W")
        summ("gfx_power", "gfx_w", "W")
        summ("gfx_activity", "gfx_act", "%")
        summ("dram_read", "dram_r_mbps", "MB/s")
        summ("dram_write", "dram_w_mbps", "MB/s")
        gtt = [m["gtt_bytes"] / 1024**3 for m in mon]
        print(f"  gtt_used: min={min(gtt):.2f} avg={sum(gtt)/len(gtt):.2f} max={max(gtt):.2f} GiB")


if __name__ == "__main__":
    main()
