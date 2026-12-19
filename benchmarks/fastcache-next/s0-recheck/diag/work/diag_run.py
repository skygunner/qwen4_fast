#!/usr/bin/env python3
"""Diag-only driver: 1 warmup + one 40K nospec (RAM). Captures full streams."""
import subprocess
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parent
M = Path.home() / ".qwen4_fast/models/iq3_xxs"
REPO = W.parents[4]  # diag/work is 4 levels below repo root; parents[3] pointed at benchmarks/
PROFILE = REPO / "profiles/expert_profile_q4ep.bin"
if not PROFILE.is_file():
    raise SystemExit(f"expert profile missing: {PROFILE} (REPO={REPO}); refusing to start")


def load_ids(name):
    return (W.parent.parent.parent / "s0" / "inputs" / f"{name}.ids.json").read_text()


def main():
    import json

    binp = W / "qwen4_fast_iq_diag"
    args = [str(binp), "--model", str(M / "qwen4_iq.q4iq"),
            "--ple-gguf", str(M / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
            "--ple-io", "ram", "--dflash", str(M / "dflash2_q4.q4iq"),
            "--expert-profile", str(REPO / "profiles/expert_profile_q4ep.bin"),
            "--kv", "int8", "--vram-reserve-mb", "384",
            "--max-seq", "131072", "--pf-chunk", "4096",
            "--no-prefix-cache", "--serve-stdin"]
    out_f = open(W / "diag-40k.stdout.log", "w")
    err_f = open(W / "diag-40k.stderr.log", "w")
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=err_f, text=True, bufsize=1)
    try:
        while True:
            line = p.stdout.readline()
            out_f.write(line); out_f.flush()
            if not line:
                raise SystemExit("died before READY")
            if line.strip() == "READY":
                break
        for label, name, mx in [("warmup", "warmup", 8), ("prefill_40k", "prefill_40k", 32)]:
            ids = ",".join(map(str, json.loads(load_ids(name))))
            t0 = time.perf_counter()
            p.stdin.write(f"GEN nospec {mx} -1 {ids}\n"); p.stdin.flush()
            tf = None
            while True:
                line = p.stdout.readline()
                out_f.write(line); out_f.flush()
                if not line:
                    raise SystemExit(f"died at {label}")
                if line.startswith("T ") and tf is None:
                    tf = time.perf_counter()
                if line.startswith("DONE "):
                    print(f"{label}: ttft_wall={tf - t0:.4f}s done={line.strip()}")
                    break
        p.stdin.write("QUIT\n"); p.stdin.flush()
        p.wait(timeout=120)
    finally:
        if p.poll() is None:
            p.kill()
        out_f.close(); err_f.close()


if __name__ == "__main__":
    main()
