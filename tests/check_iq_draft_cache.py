"""GPU regression for valid DFlash prefill K/V across Prefix Cache settings.

Build a diagnostic-only source without modifying the normal engine:
  python tests/check_iq_draft_cache.py --instrument csrc/engine_iq.cu /tmp/iq-probe.cu
  nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_86 /tmp/iq-probe.cu -lcublas -o /tmp/iq-probe
  python tests/check_iq_draft_cache.py /tmp/iq-probe [model/PLE/DFlash/KV args]

The subprocess runs greedy hybrid, with each configuration starting a fresh
engine. All prompts exceed the 2048-token ring, so every ring slot is valid.
The probe reads the ring before the first decode and leaves the CUDA state untouched.
"""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from check_prefix_cache import counts, make_prompt, run_gen


DUMP_ENV = 'QWEN4_TEST_DRAFT_RING'
FIELDS = [f'{kind}{layer}' for kind in ('k', 'v') for layer in range(5)]
FIELD_BYTES = 2048 * 2 * 128 * 2


def instrument(source, destination):
    text = Path(source).read_text()
    anchor = '        if (hybrid_offload && N >= 128) {'
    assert text.count(anchor) == 1
    probe = r'''        if (const char* file = std::getenv("QWEN4_TEST_DRAFT_RING")) {
            if (N >= DF_SLIDING_WIN) {
                if (!has_dflash) std::abort();
                FILE* f = std::fopen(file, "ab");
                if (!f) std::abort();
                std::vector<__nv_bfloat16> data((size_t)DF_SLIDING_WIN * 2 * 128);
                for (auto caches : {d_df_k_cache, d_df_v_cache}) {
                    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                        CUDA_CHECK(cudaMemcpy(data.data(), caches[l], data.size() * 2, cudaMemcpyDeviceToHost));
                        if (std::fwrite(data.data(), 2, data.size(), f) != data.size()) std::abort();
                    }
                }
                if (std::fclose(f)) std::abort();
            }
        }
'''
    Path(destination).write_text(text.replace(anchor, probe + anchor))


def read_hashes(path, requests):
    assert path.stat().st_size == len(requests) * len(FIELDS) * FIELD_BYTES, path
    with path.open('rb') as f:
        return [{name: hashlib.sha256(f.read(FIELD_BYTES)).hexdigest() for name in FIELDS}
                for _ in requests]


def check(engine_args):
    # Both original failures and the 5376-token negative case; cache-on
    # repeats and appends exercise actual recovery at PF4096.
    requests = [make_prompt(n, seed) for n, seed in
                ((4608, 31), (4608, 31), (4844, 31), (5376, 107), (6099, 107),
                 (4844, 31), (6099, 107))]
    failures = []
    with tempfile.TemporaryDirectory(prefix='qwen4-draft-cache-') as temp:
        for chunk in (4096, 8192):
            results = []
            for enabled in (False, True):
                path = Path(temp) / f'{chunk}-{enabled}.ring'
                flags = ['--pf-chunk', str(chunk)] + (
                    ['--prefix-cache-slots', '4'] if enabled else ['--no-prefix-cache'])
                with patch.dict(os.environ, {DUMP_ENV: str(path)}):
                    streams, err = run_gen(engine_args, flags, requests)
                reused = [0, 4096, 4096, 0, 4096, 0, 0] if chunk == 4096 else [0] * 7
                expected = [(r, len(ids) - r) for r, ids in zip(reused, requests)] if enabled else []
                assert counts(err) == expected, (chunk, enabled, counts(err), expected)
                results.append((streams, read_hashes(path, requests)))
            (a, ah), (b, bh) = results
            for i, (x, y) in enumerate(zip(ah, bh)):
                diffs = [name for name in FIELDS if x[name] != y[name]]
                if a[i] != b[i] or diffs:
                    failures.append((chunk, i, len(requests[i]), a[i] == b[i], diffs))
            print(f'PF{chunk}: {len(requests)} paired requests, {len(FIELDS) * len(requests)} ring fields', flush=True)
    assert not failures, failures
    print('PASS cache-independent DFlash K/V and greedy hybrid outputs')


if __name__ == '__main__':
    if sys.argv[1] == '--instrument':
        instrument(*sys.argv[2:])
    else:
        check(sys.argv[1:])
