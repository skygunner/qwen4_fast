#!/usr/bin/env python3
"""Check IQ/Metal CLI parity near the context limit and the stdin reserve.

Run with the engine, model flags and --dflash. IQ may also take --temp and --seed.
  python tests/check_native_context_tail.py ./qwen4_fast_iq --model ... --ple-gguf ... --dflash ...
"""
import argparse
import subprocess


MAX_SEQ = 256
MAX_NEW = 16
SPACE = (0, 1, 2, 7, 8, 9, 15, 16, 24)


def check_output(mode, text):
    def rows(prefix):
        return [list(map(int, line[len(prefix):].split(",")))
                for line in text.splitlines() if line.startswith(prefix)]

    ref, spec = rows("ALL_NOSPEC_IDS:"), rows("ALL_DFLASH2_IDS:")
    if len(ref) != len(SPACE) or len(spec) != len(SPACE):
        raise AssertionError(f"{mode}: missing generation results (check --dflash)\n{text[-1000:]}")
    for space, expected, got in zip(SPACE, ref, spec):
        # Prefill always produces the first token, even for an exactly full prompt.
        count = max(1, min(space, MAX_NEW))
        if len(expected) != count or got != expected:
            raise AssertionError(f"{mode}: {space} slots, expected {count} tokens, "
                                 f"nospec={expected}, speculative={got}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("engine_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = [args.engine, *args.engine_args, "--max-seq", str(MAX_SEQ), "--max-new", str(MAX_NEW),
           "--stop-ids", ""]

    def prompt(space):
        return ",".join(str(200 + i) for i in range(MAX_SEQ - space))

    prompts = ";".join(map(prompt, SPACE))
    for mode in ("both", "hybrid-both"):
        result = subprocess.run([*cmd, "--mode", mode, "--ids-list", prompts],
                                stdout=subprocess.PIPE, text=True, check=True, timeout=900)
        check_output(mode, result.stdout)
        print(f"PASS {mode}: {len(SPACE)} context boundaries")

    wire = (f"GEN hybrid 20 - {prompt(16)}\nGEN hybrid 20 - 12x\n"
            f"GEN hybrid 20 - {prompt(18)}\nQUIT\n")
    result = subprocess.run([*cmd, "--serve-stdin"], input=wire, stdout=subprocess.PIPE,
                            text=True, check=True, timeout=900)
    lines = result.stdout.splitlines()
    errors = [line for line in lines if line.startswith("ERR ")]
    done = [int(line.split()[1]) for line in lines if line.startswith("DONE ")]
    streamed = sum(len(line[2:].split(",")) for line in lines if line.startswith("T "))
    expected = [f"ERR prompt_too_long {MAX_SEQ - 16} {MAX_SEQ}", "ERR invalid_token_id"]
    if errors != expected or done != [2] or streamed != 2:
        raise AssertionError(f"stdin: errors={errors}, done={done}, streamed={streamed}")
    print("PASS stdin: 16 reserved slots and recovery after rejected requests")


if __name__ == "__main__":
    main()
