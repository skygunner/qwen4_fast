#!/usr/bin/env python3
"""S0.1 ABBA re-check: frozen token IDs from ../s0/inputs, debug OFF e2e baseline.

One invocation, --reps 2 => process order RAM, Direct, Direct, RAM (the script's
odd/even alternation only fires inside a single --reps 2 run; the original S0
error was two separate --reps 1 runs, both RAM-first).

Each fresh process: 1 warmup GEN (not counted) then 40K, 4K, short hybrid decode.
Cold KV/prefix per process (--no-prefix-cache); Direct PLE row cache starts empty
per process but is warmed by the warmup + 40K requests before later requests in
the same process -- reported as-is, no OS cache flush claimed.
Outputs (token IDs, DONE lines incl. TTFT-parallel fields) saved per process.
A separate Direct --debug=true snapshot run is diagnostic only, never merged.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
S0 = HERE.parent / "s0"
MODELS = Path.home() / ".qwen4_fast/models/iq3_xxs"


def load(name):
    return json.loads((S0 / "inputs" / f"{name}.ids.json").read_text())


def gpu_busy():
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30).stdout.strip()
    return [l for l in out.splitlines() if l.strip() and "kwin" not in l]


def engine_args(bin_path, io_mode, debug):
    args = [str(bin_path),
            "--model", str(MODELS / "qwen4_iq.q4iq"),
            "--ple-gguf", str(MODELS / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
            "--ple-io", io_mode,
            "--dflash", str(MODELS / "dflash2_q4.q4iq"),
            "--expert-profile", str(REPO / "profiles/expert_profile_q4ep.bin"),
            "--kv", "int8", "--vram-reserve-mb", "384",
            "--max-seq", "131072", "--pf-chunk", "4096",
            "--no-prefix-cache", "--serve-stdin"]
    if debug:
        args += ["--debug=true"]
    return args


def run_process(bin_path, io_mode, debug, requests, tag):
    out_p = HERE / "logs" / f"{tag}.stdout.log"
    err_p = HERE / "logs" / f"{tag}.stderr.log"
    id_p = HERE / "logs" / f"{tag}.outids.json"
    rows, all_out = [], {}
    with open(out_p, "w") as out_f, open(err_p, "w") as err_f:
        proc = subprocess.Popen(engine_args(bin_path, io_mode, debug),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err_f, text=True, bufsize=1)
        err_off = 0

        def ple_new():
            nonlocal err_off
            err_f.flush()
            with open(err_p, encoding="utf-8", errors="replace") as f:
                f.seek(err_off)
                data = f.read()
                err_off = f.tell()
            pf = dec = ""
            for line in data.splitlines():
                if "phase=prefill" in line:
                    pf = line.strip()
                if "phase=decode" in line:
                    dec = line.strip()
            return pf, dec

        try:
            while True:
                line = proc.stdout.readline()
                out_f.write(line); out_f.flush()
                if not line:
                    raise RuntimeError(f"died before READY ({tag}); {err_p}")
                if line.strip() == "READY":
                    break
            for req in requests:
                ids = req["ids"]
                t0 = time.perf_counter()
                proc.stdin.write(f"GEN {req['mode']} {req['max_new']} -1 {','.join(map(str, ids))}\n")
                proc.stdin.flush()
                toks, t_first, done = [], None, None
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError(f"died mid {req['label']} ({tag})")
                    out_f.write(line); out_f.flush()
                    s = line.strip()
                    if s.startswith("T "):
                        if t_first is None:
                            t_first = time.perf_counter()
                        toks.extend(int(x) for x in s[2:].split(","))
                    elif s.startswith("DONE "):
                        done = s
                        break
                    elif s.startswith("ERR"):
                        raise RuntimeError(f"{s} on {req['label']} ({tag})")
                t_end = time.perf_counter()
                p = done.split()
                pf_line, dec_line = ple_new()
                all_out[req["label"]] = toks
                rows.append({
                    "process": tag, "order_index": len(rows), "label": req["label"],
                    "phase": req["phase"], "mode": req["mode"], "io": io_mode,
                    "included": req["included"], "debug": debug,
                    "input_tokens": len(ids), "output_tokens": len(toks),
                    "ttft_wall_s": round(t_first - t0, 4) if t_first else None,
                    "total_wall_s": round(t_end - t0, 4),
                    "done_line": done, "done_n": int(p[1]),
                    "engine_pf_tok_s": float(p[2]), "engine_dec_tok_s": float(p[3]),
                    "avg_acc": float(p[4]),
                    "output_sha256": hashlib.sha256(",".join(map(str, toks)).encode()).hexdigest(),
                    "ple_prefill": pf_line, "ple_decode": dec_line,
                })
                print(f"[{tag}] {req['label']:14s} in={len(ids)} out={len(toks)} "
                      f"ttft={rows[-1]['ttft_wall_s']} pf={p[2]} dec={p[3]}", flush=True)
            proc.stdin.write("QUIT\n"); proc.stdin.flush()
            proc.wait(timeout=180)
        finally:
            if proc.poll() is None:
                proc.kill()
    id_p.write_text(json.dumps(all_out))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(REPO / "qwen4_fast_iq"))
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--debug-snapshot", action="store_true",
                    help="also run one Direct --debug=true process (diagnostic only)")
    args = ap.parse_args()
    if gpu_busy():
        sys.exit(f"GPU busy, refusing: {gpu_busy()}")

    warm, k4, k40, dec = (load(n) for n in ("warmup", "prefill_4k", "prefill_40k", "decode_short"))
    base_reqs = [
        {"label": "warmup", "phase": "warmup", "mode": "nospec", "ids": warm, "max_new": 8, "included": False},
        {"label": "prefill_40k", "phase": "prefill", "mode": "nospec", "ids": k40, "max_new": 32, "included": True},
        {"label": "prefill_4k", "phase": "prefill", "mode": "nospec", "ids": k4, "max_new": 32, "included": True},
        {"label": "decode_hybrid", "phase": "decode", "mode": "hybrid", "ids": dec, "max_new": 96, "included": True},
    ]

    all_rows, seq = [], []
    for rep in range(1, args.reps + 1):  # single invocation: rep1 RAM,Direct / rep2 Direct,RAM
        for io_mode in (["ram", "direct"] if rep % 2 == 1 else ["direct", "ram"]):
            if gpu_busy():
                sys.exit(f"GPU busy before {io_mode}; aborting")
            tag = f"abba-rep{rep}-{io_mode}"
            seq.append(tag)
            print(f"== {tag} (debug off) ==", flush=True)
            rows = run_process(Path(args.bin), io_mode, False, base_reqs, tag)
            for r in rows:
                r["rep"] = rep
                r["seq_pos"] = len(seq)
            all_rows.extend(rows)

    snap_rows = []
    if args.debug_snapshot:
        tag = "direct-debug-snapshot"
        print(f"== {tag} (diagnostic only, separated) ==", flush=True)
        snap_rows = run_process(Path(args.bin), "direct", True,
                                [r for r in base_reqs if r["included"]], tag)
        for r in snap_rows:
            r["rep"], r["seq_pos"] = "snap", 99

    cols = ["seq_pos", "rep", "process", "order_index", "label", "phase", "mode",
            "io", "included", "debug", "input_tokens", "output_tokens",
            "ttft_wall_s", "total_wall_s", "done_n", "engine_pf_tok_s",
            "engine_dec_tok_s", "avg_acc", "output_sha256", "done_line",
            "ple_prefill", "ple_decode"]
    with open(HERE / "s0-recheck-results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(all_rows)
    with open(HERE / "direct-debug-snapshot.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(snap_rows)
    (HERE / "execution-order.json").write_text(json.dumps(
        {"order": seq, "note": "single --reps 2 invocation; per-process warmup first (excluded)"}, indent=2))
    print(f"order={seq}\nsaved s0-recheck-results.csv ({len(all_rows)} rows, debug OFF)")


if __name__ == "__main__":
    main()
