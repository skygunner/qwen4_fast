"""GPU regression. Pass the IQ binary and its normal model, PLE and drafter arguments."""
import re
import subprocess
import sys

if not __debug__:
    raise SystemExit("FAIL: acceptance checks require assertions. Disable -O/-OO and PYTHONOPTIMIZE.")


def check(engine_args):
    # Short warm, a 512-token single-chunk overlap case, and a long input that
    # exercises prefetch at both 4096 and 8192 chunk sizes.
    requests = [
        f"GEN {mode} 16 - {','.join(['13', '198'] * pairs)}"
        for pairs in (20, 256, 4200)
        for mode in ("nospec", "dflash2", "hybrid")
    ]
    reference = None
    cases = [
        ([], None),
        (["--ple-io", "ram", "--no-ple-prefetch", "--ple-direct-cache", "0"], None),
        (["--ple-io", "direct"], (262144, "on")),
        (["--debug=true", "--ple-prefetch", "--ple-direct-cache", "262144", "--ple-io", "direct"], (262144, "on")),
        (["--debug=false", "--no-ple-prefetch", "--ple-io", "direct"], (262144, "off")),
        (["--ple-io", "direct", "--ple-direct-cache", "524288"], (524288, "on")),
        (["--ple-io", "direct", "--ple-direct-cache", "0"], (0, "on")),
        (["--ple-io", "direct", "--ple-direct-cache", "0", "--no-ple-prefetch"], (0, "off")),
    ]
    for flags, expected in cases:
        output = subprocess.run(engine_args + flags + ["--serve-stdin"], check=True,
                                input="\n".join(requests + ["QUIT", ""]), text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600).stdout
        match = re.search(r"^PLE direct: row cache (\d+) rows .* prefetch (on|off)$", output, re.M)
        actual = (int(match[1]), match[2]) if match else None
        assert actual == expected, (flags, actual, expected)
        if expected is None:
            assert "into zero-copy UVA RAM" in output
        stats = [dict(item.split("=") for item in line.split()[1:])
                 for line in output.splitlines() if line.startswith("[ple-debug] ")]
        if "--debug=true" in flags:
            if len(stats) != 2 * len(requests):
                raise AssertionError(f"expected {2 * len(requests)} PLE records, got {len(stats)}")
            for request, pf, dec in zip(requests, stats[::2], stats[1::2]):
                tokens = request.count(",") + 1
                assert pf["phase"] == "prefill" and int(pf["rows"]) == 16 * tokens, pf
                assert dec["phase"] == "decode" and int(dec["rows"]) > 0, dec
                if tokens == 512:  # single-chunk direct prefill still overlaps one staging batch
                    assert int(pf["prefetch_batches"]) == 1 and float(pf["sync_io_ms"]) == 0, pf
                else:
                    assert (int(pf["prefetch_batches"]) > 0) == (tokens > 4096), pf
                assert 0 <= float(pf["sync_io_ms"]) <= float(pf["io_ms"]), pf
            assert int(stats[2]["hits"]) == 40 * 16 and int(stats[2]["read_bytes"]) == 0
        else:
            assert not stats, flags
        streams = []
        tokens = []
        for line in output.splitlines():
            if line.startswith("T "):
                tokens.extend(map(int, line[2:].split(",")))
            elif line.startswith("DONE "):
                if len(tokens) != 16 or int(line.split()[1]) != 16:
                    raise AssertionError(f"{line} after {len(tokens)} tokens, expected 16")
                streams.append(tokens)
                tokens = []
        if tokens or len(streams) != len(requests):
            raise AssertionError(f"expected {len(requests)} streams, got {len(streams)} and {len(tokens)} trailing tokens")
        for i in range(0, len(streams), 3):
            if not streams[i] == streams[i+1] == streams[i+2]:
                raise AssertionError(f"nospec, dflash2 and hybrid differ at request {i}: {flags}")
        if reference is None:
            reference = streams
        elif streams != reference:
            raise AssertionError(f"streams differ from RAM reference: {flags}")
        print(f"PASS {flags or ['implicit RAM']}: {actual}, {len(streams)} matching streams", flush=True)
    for flags in (["--debug=1"], ["--ple-prefetch"], ["--ple-io", "ram", "--ple-direct-cache", "1"],
                  ["--ple-direct-cache", "-1"], ["--ple-direct-cache", "524289"]):
        r = subprocess.run(engine_args[:1] + flags, capture_output=True, text=True, timeout=15)
        assert r.returncode == 1 and "ERROR: " in r.stderr, flags
    print("PASS invalid options")


if __name__ == "__main__":
    check(sys.argv[1:])
