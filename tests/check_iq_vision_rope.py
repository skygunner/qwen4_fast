#!/usr/bin/env python3
"""Regression: vision RoPE delta must apply during prefill, not after it.

A 384x384 image splices 144 image pads into the prompt. Compressed positions
(resume at p0+12) make physical N exceed RoPE width by delta != 0. Text
generated after that request (and prefix-cache hits) was previously shifted
because c_iq_rope_delta was only uploaded after the chunk loop.

Run from the repository root with a 4096-token chunk and a 16K or larger context.
Export M pointing to the iq3_xxs directory next to tokenizer-compat, then run
  python tests/check_iq_vision_rope.py ./qwen4_fast_iq --model "$M/qwen4_iq.q4iq" \
      --ple-gguf "$M/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" --ple-io ram \
      --dflash "$M/dflash2_q4.q4iq" --max-seq 16384 --pf-chunk 4096 --kv int8
"""
import argparse
import base64
import os
import subprocess
import sys
from pathlib import Path

# check_iq_vision_prefix also imports this before loading the tokenizer.
if not __debug__:
    raise SystemExit("FAIL: acceptance checks require assertions. Disable -O/-OO and PYTHONOPTIMIZE.")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from bench_a2a_strata import build_16_prompts               # noqa: E402
from serve import LightweightQwen4Tokenizer                 # noqa: E402


def parse_out(text, expected_counts=None):
    out, ids = [], []
    for line in text.splitlines():
        if line.startswith("T "):
            ids += list(map(int, line[2:].split(",")))
        elif line.startswith("DONE "):
            if not ids or len(ids) != int(line.split()[1]):
                raise AssertionError(f"{line} after {len(ids)} streamed tokens")
            out.append(ids)
            ids = []
    if ids:
        raise AssertionError("missing DONE after streamed tokens")
    counts = [len(row) for row in out]
    if expected_counts is not None and counts != expected_counts:
        raise AssertionError(f"expected token counts {expected_counts}, got {counts}")
    return out


def check_err(text, expected=()):
    errs = tuple(line for line in text.splitlines() if line.startswith("ERR "))
    if errs != expected:
        raise AssertionError(f"expected engine errors {expected}, got {errs}")


def reused_values(text):
    vals = []
    for line in text.splitlines():
        if line.startswith("[prefix-cache] reused="):
            vals.append(int(line.split("reused=")[1].split()[0]))
    return vals


def run(a):
    models = Path(os.environ["M"])
    tok = LightweightQwen4Tokenizer(models.parent / "tokenizer-compat")
    pad = tok.convert_tokens_to_ids("<|image_pad|>")
    assert pad >= 0
    rows = build_16_prompts()
    short_row, long_row = rows[0], rows[12]
    short = ",".join(map(str, tok.apply_chat_template(
        [dict(role="user", content=short_row["prompt"])], enable_thinking=False)))
    long_ = ",".join(map(str, tok.apply_chat_template(
        [dict(role="user", content=long_row["prompt"])], enable_thinking=False)))
    if not short or len(short.split(",")) >= 512:
        raise AssertionError("short prompt must have 1..511 tokens")
    if len(long_.split(",")) <= 8192:
        raise AssertionError("long prompt must cross the 8192 checkpoint")

    img_ids = "57," + f"{pad}," * 144 + "88,45,76"
    red, blue = [base64.b64encode(bytes(c) * 384 ** 2).decode()
                 for c in ((255, 0, 0), (0, 0, 255))]

    def gen(ids, n=48):
        return f"GEN hybrid {n} - {ids}\n"

    img = f"IMG 384 384 {pad} 12 12 1 {red}\n"
    wire = "".join([
        gen(short),
        # The server resends IMG on a full retry. The short prefix is always <512.
        img, "GEN_D hybrid 2 - 512 00000000 -\n",
        img, gen(img_ids, 2),
        # A malformed sampling header must not attach its image to the next text turn.
        img, "GEN_S hybrid 1\n",
        gen(short), gen(short),
        gen(long_),
        f"IMG2 384 384 {pad} 12 12 1 {red} {blue}\n",
        gen(img_ids, 2), gen(long_), gen(long_),
        "QUIT\n",
    ])
    log = Path(a.log)
    with log.open("w") as f:
        subprocess.run([a.engine, *a.engine_args,
                        "--prefix-cache-slots", "4", "--stop-ids", "", "--serve-stdin",
                        "--mmproj", str(models / "mmproj-F16.gguf"), "--vision-cpu"],
                       input=wire, stdout=f, stderr=subprocess.STDOUT, text=True,
                       check=True, timeout=900)
    text = log.read_text()
    check_err(text, ("ERR prefix_mismatch", "ERR bad_request"))
    out = parse_out(text, expected_counts=[48, 2, 48, 48] * 2)
    vision = [line for line in text.splitlines() if line.startswith("[vis] prefill groups=")]
    if len(vision) != 2 or any("groups=1 " not in line for line in vision):
        raise AssertionError(f"expected one image per vision turn, got {vision}")
    if "[visten]" not in text:
        raise AssertionError("vision splice did not run")

    # out layout: short[48, img(2), 48, 48], long[48, img(2), 48, 48]
    s0, s2, s3 = out[0], out[2], out[3]
    l0, l2, l3 = out[4], out[6], out[7]
    fails = 0
    checks = (("short post-image A", s2, s0),
              ("short post-image B", s3, s0),
              ("long post-image A", l2, l0),
              ("long post-image B", l3, l0))
    for name, got, ref in checks:
        same = got == ref
        print(f"{name}: {'MATCH' if same else 'SHIFTED'} {got[:8]} vs {ref[:8]}", flush=True)
        fails += not same

    reused = reused_values(text)
    if len(reused) != len(out):
        raise AssertionError(f"expected {len(out)} prefix-cache counts, got {len(reused)}")
    hit = reused[-1] >= 8192
    print(f"prefix-cache reused(tail)={reused[-3:] if reused else []}: "
          f"{'HIT' if hit else 'NO-HIT (last long did not reach 8192)'}", flush=True)
    fails += not hit

    print("token-counts: short=%s long=%s"
          % ([len(x) for x in out[:4]], [len(x) for x in out[4:]]), flush=True)
    print("PASS" if fails == 0 else f"FAIL ({fails})", flush=True)
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", help="path to the qwen4_fast_iq engine binary")
    ap.add_argument("engine_args", nargs=argparse.REMAINDER,
                    help="extra args forwarded to the engine")
    ap.add_argument("--log", default="rope-test.log")
    sys.exit(run(ap.parse_args()))


if __name__ == "__main__":
    main()
