# CUDA IQ gray builds — 2026-12-13

Compare **A** (`261212-237aeb1`, original `237aeb1fefc06baf50b1e7124777300e3429c003`) with **B** (this revision, `261213-<seven-character commit>`). Dates identify cohorts, not commit timestamps. Resolve the exact revision with `git describe --tags --exact-match` at the tagged checkout. Use the matching binary and checksum from each prerelease, not a moving branch. Roll back by switching to A.

B defers resident MoE down until after cold batch 0 when at least three batches need staging; uses `prmt` for IQ3_S gate/up sign expansion; and rounds FP16 QKVZ to BF16 at the halo, convolution and Z gate reads on sm_86 WY prefill. The last change requires actual FP16 GEMM output, more than 64 rows and no verify. No QSA, sampling, Q4_K launch-bound or Direct PLE experiments are included.

## Direct measurements

RTX 3080 Ti 12 GiB, Core Ultra 7 265K, Linux x86_64, CUDA 13, IQ3_XXS mixed experts, IQ4_NL PLE in RAM, Q4EP `5975/10240, profile=yes`, INT8 KV, `--pf-chunk 4096 --max-seq 131072 --vram-reserve-mb 386 --no-prefix-cache`. Use identical weights and profile, verify actual residency and idle VRAM (59 MiB here). Other architectures were not runtime-tested.

Run independent processes B/A/A/B with a 128-token warmup (+8), then greedy nospec in table order, then short and code hybrid (+512/+256). The 4K and 16K prompts are frozen inputs, 16K is the first 16384 IDs of the 40960-token prompt. Source uses the first 40960 tokens of A's `csrc/engine_iq.cu`; the longest prompt repeats the frozen 40K IDs and truncates at 131024. Use identical prompt IDs within each comparison. These logs do not redistribute model weights or private prompts.

| Input (+generated) | TTFT seconds A → B | Reduction | Prefill tok/s A → B |
|---|---:|---:|---:|
| 4096 (+512) | 0.75033 → 0.72860 | 2.90% | 5466.00 → 5630.85 |
| 16384 (+512) | 3.16484 → 3.03902 | 3.98% | 5182.00 → 5396.75 |
| 40960 (+512) | 8.03093 → 7.72473 | 3.81% | 5104.75 → 5307.40 |
| Source 40960 (+64) | 8.05902 → 7.77471 | 3.53% | 5087.00 → 5273.25 |
| 131024 (+32) | 26.54341 → 25.61059 | 3.51% | 4940.15 → 5120.25 |

[Formal](formal.txt) medians are two processes per arm, client TTFT and engine throughput, not a sum of separate experiments. All four whole-card peaks were 11687 MiB sampled every 100 ms. [All runs](all.txt) include an earlier pair overlapping diagnostic compilation. [Request records](requests.jsonl) include SHA-256 of comma-separated decimal output IDs.

## Decode and release limits

16K decode initially fell 0.59% in BAAB. A [separate 1024-token ABBA](initial16.txt) also showed a 2.12% median drop, with one pair tied. Recheck with eight fresh processes ABBA/BAAB, three identical 16K +1024 requests each, no cache logging: hot mean 139.238 vs 139.450 tok/s, mean paired change +0.154% (exploratory 95% t interval −0.384% to +0.692%, four pairs, average repeats 2–3 within each process). [Pairs](pairs.txt) · [timings](stats.txt). [Fixed CPU 12 after READY](diag.txt) with `QWEN4_LOG_CACHE=1` showed identical cache counters across four processes. [Replaying 4K then 16K](check.txt) with 512 generated gave 137.60 vs 137.65 tok/s. No reproducible decode regression or speedup; prior variability remains unexplained.

[Greedy parity](parity.txt): 24/24 against frozen references (nospec/dflash2/hybrid, four board and four long prompts). [Logits](kld.json): diagnostic 3072-row prefill, byte-identical FP16 dumps, mean KLD 0 over 3071 predictions vs A, **not** an unquantized reference. [Resource extracts](resources.txt): nonzero stack counts remain 1/1/5 on sm_86/89/120a. **Not a zero-stack release**; use for controlled comparisons only.
