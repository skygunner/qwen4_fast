#!/usr/bin/env python3
"""Regression: exact multimodal prefix cache (text + vision checkpoints).

The engine saves, per request, a final checkpoint at
``floor((N-1)/chunk)*chunk`` plus a pre-first-image checkpoint at
``floor(first_pad/chunk)*chunk``. A checkpoint covering an image may be
reused only when every covered image matches exactly (same pixels, w/h,
both video frames and p0); the text-only pre-image checkpoint stays
reusable across changed images.

One cache-off run is the token-parity reference; one cache-on run must
reproduce it token-for-token with exact reused/prefilled counts for:
long text-only prefix, first red image, repeated red across the final
checkpoint, blue switch, video with changed second frame, same pads
with changed p0, image removed (text-only), and red again after the
text-only request invalidated the deeper vision checkpoint.

Usage (from the repository root; M must point at the iq3_xxs directory
next to tokenizer-compat, context must cover the ~2*chunk prompt):
  python tests/check_iq_vision_prefix.py ./qwen4_fast_iq [engine args...]
With no engine args, defaults are derived from $M (the
check_iq_vision_rope.py example config). --pf-chunk (4096|8192, default
8192), --prefix-cache-slots (default 4), --mmproj (from $M) and
--vision-cpu are owned by this test; any supplied values are replaced.
"""
import argparse
import base64
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_iq_vision_rope import check_err, parse_out          # noqa: E402
from serve import LightweightQwen4Tokenizer                     # noqa: E402

W = H = 384
NX = NY = W // 32
CELLS = NX * NY
MAX_NEW = 16
RED, BLUE, GREEN = (255, 0, 0), (0, 0, 255), (0, 255, 0)


def make_ids(n, seed):
    ids, x = [], 12345 + seed * 99991
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        ids.append(200 + (x % 60000))
    return ids


def counts(text):
    return [(int(a), int(b)) for a, b in
            re.findall(r"\[prefix-cache\] reused=(\d+) prefilled=(\d+)", text)]


def clean_engine_args(args):
    """Drop empty strings and flags this test owns (pf-chunk/slots/mmproj)."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a == "":
            i += 1
        elif a in ("--pf-chunk", "--prefix-cache-slots", "--mmproj"):
            i += 2
        elif a in ("--no-prefix-cache", "--vision-cpu"):
            i += 1
        else:
            out.append(a)
            i += 1
    return out


def run_engine(engine, base_args, models, chunk, slots, on, wire, log):
    flags = base_args + [
        "--pf-chunk", str(chunk),
        *(["--prefix-cache-slots", str(slots)] if on else ["--no-prefix-cache"]),
        "--serve-stdin", "--mmproj", str(models / "mmproj-F16.gguf"),
        "--vision-cpu",
    ]
    with Path(log).open("w") as f:
        subprocess.run([engine, *flags], input=wire, stdout=f,
                       stderr=subprocess.STDOUT, text=True, check=True,
                       timeout=900)
    text = Path(log).read_text()
    check_err(text)
    assert "[visten]" in text, "vision splice did not run"
    return parse_out(text), text


def run(a):
    chunk, slots = a.pf_chunk, a.prefix_cache_slots
    pre, final = chunk, 2 * chunk
    p_len = chunk + 500                       # tokens before the first pad
    first_pad = p_len
    assert (first_pad // chunk) * chunk == pre
    tail_len = final + 52 - (p_len + CELLS)   # N_vis = final + 52
    assert tail_len > 0 and ((p_len + CELLS + tail_len - 1) // chunk) * chunk == final

    models = Path(os.environ["M"])
    tok = LightweightQwen4Tokenizer(models.parent / "tokenizer-compat")
    pad = tok.convert_tokens_to_ids("<|image_pad|>")
    assert pad >= 0
    base, tail = make_ids(p_len, 1), make_ids(tail_len, 2)
    assert pad not in base and pad not in tail
    vis_ids = base + [pad] * CELLS + tail
    text_ids = base + tail
    b64 = {c: base64.b64encode(bytes(c) * W ** 2).decode()
           for c in (RED, BLUE, GREEN)}

    # (name, ids, image or None, expected reused with cache on)
    # image: ("IMG", color, p0) or ("IMG2", (frame0, frame1), p0)
    reqs = [
        ("text-only long", text_ids, None, 0),
        ("red first", vis_ids, ("IMG", RED, first_pad), pre),
        ("red repeat", vis_ids, ("IMG", RED, first_pad), final),
        ("blue switch", vis_ids, ("IMG", BLUE, first_pad), pre),
        ("video red/blue", vis_ids, ("IMG2", (RED, BLUE), first_pad), pre),
        ("video 2nd frame changed", vis_ids, ("IMG2", (RED, GREEN), first_pad), pre),
        ("same pads, p0 changed", vis_ids, ("IMG2", (RED, GREEN), first_pad + 7), pre),
        ("image removed (text-only)", text_ids, None, pre),
        ("red after text-only", vis_ids, ("IMG", RED, first_pad), pre),
    ]
    wire = ""
    for _, ids, img, _ in reqs:
        if img is not None:
            kind, frames, p0 = img
            frames = frames if kind == "IMG2" else (frames,)
            wire += (f"{kind} {W} {H} {pad} {NX} {NY} {p0} "
                     + " ".join(b64[c] for c in frames) + "\n")
        wire += f"GEN hybrid {MAX_NEW} - {','.join(map(str, ids))}\n"
    wire += "QUIT\n"

    base_args = clean_engine_args(a.engine_args)
    if not base_args:  # e.g. invoked as: check_iq_vision_prefix.py <engine> ""
        base_args = ["--model", str(models / "qwen4_iq.q4iq"),
                     "--ple-gguf", str(models / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
                     "--ple-io", "ram",
                     "--dflash", str(models / "dflash2_q4.q4iq"),
                     "--max-seq", "32768", "--kv", "int8"]

    off, off_text = run_engine(a.engine, base_args, models, chunk, slots,
                               False, wire, f"{a.log}.off")
    on, on_text = run_engine(a.engine, base_args, models, chunk, slots,
                             True, wire, f"{a.log}.on")
    assert len(off) == len(on) == len(reqs), (len(off), len(on))
    assert counts(off_text) == [], "cache-off run printed prefix-cache counts"

    expected = [(exp, len(ids) - exp) for _, ids, _, exp in reqs]
    got = counts(on_text)
    fails = 0
    for (name, _, _, exp), (g_reuse, g_pref), ref, mine in zip(reqs, got, off, on):
        ok_reuse = (g_reuse, g_pref) == (exp, g_pref) and g_reuse == exp
        ok_tok = mine == ref
        print(f"{name}: reused={g_reuse} expected={exp} "
              f"prefilled={g_pref} tokens={'MATCH' if ok_tok else 'DIFF'} "
              f"{mine[:8]} vs {ref[:8]}", flush=True)
        fails += not (ok_reuse and ok_tok)
    if got != expected:
        print(f"counts mismatch:\n  got      {got}\n  expected {expected}",
              flush=True)
        fails += 1
    print("PASS" if fails == 0 else f"FAIL ({fails})", flush=True)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pf-chunk", type=int, choices=(4096, 8192), default=8192)
    ap.add_argument("--prefix-cache-slots", type=int, default=4)
    ap.add_argument("--log", default="vision-prefix-test.log")
    ap.add_argument("engine", help="path to the qwen4_fast_iq engine binary")
    ap.add_argument("engine_args", nargs=argparse.REMAINDER,
                    help="extra args forwarded to the engine")
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
