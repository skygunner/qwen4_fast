# RTX 3080 20 GB field test · Gray I

An external tester ran [Gray I, 261215-b7dbdfc](https://github.com/skygunner/qwen4_fast/releases/tag/261215-b7dbdfc) on 15 December 2026. This is a reanalysis of the submitted archive for [upstream PR #46](https://github.com/chenwainuo/qwen4_fast/pull/46). The upstream port was tested separately on a 12 GB card.

**At the same 512K configured window, both 16K and 64K GPU pools made room for all 10,240 experts.** With the 64K pool, mean server decode across 12 cold-prefix requests rose from 238.35 to 289.93 tok/s (+21.6%). The largest prompt was 273,917 tokens. Full-window inference at 524,288 tokens remains untested.

![GPU expert residency and all six decode comparisons](expert-residency.png)

## Environment and memory

Linux x86_64, RTX 3080 with 20,480 MiB (sm_86), Xeon E5-2643 v3, roughly 38 GiB RAM, cuBLAS 13. Qwen4-35B-A3B GSQ-RCO IQ3_XXS, IQ4_NL PLE in RAM (10.73 GiB), Hybrid with DFlash2, expert profile and vision projector loaded. Prompts were text only.

The three logged engine commands differ only in `--kv-resident`. Common flags include `--max-seq 524288 --kv int8 --pf-chunk 4096 --prefix-cache-slots 4 --vram-reserve-mb 1280 --ple-io ram`. Service thinking budget 16,384. Streaming Chat Completions, temperature 0, maximum 256 generated tokens. KV diagnostics enabled.

| Metric | A · off | B · 16,384 | C · 65,536 |
|---|---:|---:|---:|
| Experts in VRAM | 7,775 (75.9%) | 10,240 (100%) | 10,240 (100%) |
| Expert weights in VRAM | 8.53 GiB | 11.28 GiB | 11.28 GiB |
| Hybrid CPU expert offload | On | Off | Off |
| Pinned host KV | — | 5.31 GiB | 5.31 GiB |
| GPU KV pool across 10 layers | Full KV | 170 MiB | 680 MiB |
| Engine VRAM at ready | 18.51 GiB | 17.06 GiB | 17.10 GiB |
| Peak sampled whole-card use | 19,973 MiB | 18,153 MiB | 17,943 MiB |
| Mean server decode across 12 cold requests | 238.35 tok/s | 264.89 tok/s | 289.93 tok/s |

The allocator placed 2,465 more experts in VRAM. The 64K run also had a 2,030 MiB lower observed whole-card peak than A. Samples include other GPU activity and can miss short peaks. The 64K pool itself is larger than the 16K pool. Both use single-layer prefill scratch in addition to the GPU pool.

## Matched results

Each row averages two runs per setting on synthetic text. Decode is the server-reported rate in tok/s. First content is the client delay in seconds to visible text, including time before the answer. Each percentage compares the unrounded C and A means. The headline +21.6% compares the two unweighted means of all 12 request rates. Wall-clock time also includes prefill and time spent thinking.

| Actual input | Decode A | B | C | C vs A | First content A | B | C | C vs A |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,635 | 222.97 | 307.35 | 318.23 | +42.7% | 2.85 | 2.76 | 2.62 | -8.0% |
| 34,300 | 227.73 | 265.15 | 289.75 | +27.2% | 9.73 | 9.67 | 8.98 | -7.8% |
| 68,521 | 263.53 | 284.48 | 307.25 | +16.6% | 19.19 | 19.65 | 18.43 | -4.0% |
| 136,986 | 234.69 | 248.45 | 293.66 | +25.1% | 40.59 | 41.67 | 37.66 | -7.2% |
| 205,452 | 235.03 | 234.92 | 254.31 | +8.2% | 60.38 | 63.63 | 58.23 | -3.6% |
| 273,917 | 246.18 | 249.02 | 276.37 | +12.3% | 84.79 | 86.26 | 80.24 | -5.4% |

C decoded faster in 12/12 matched runs. First visible content arrived earlier in 10/12. The two off runs at 8,635 tokens varied from 188.75 to 257.19 tok/s. Test order was not randomized and some C requests were rerun after interruptions. These observations do not establish a universal gain or an optimal pool size.

**What changed along with expert placement?** The [Gray I engine](https://github.com/skygunner/qwen4_fast/blob/b7dbdfcfe12057b46a618007fbac157979af1765/csrc/engine_iq.cu#L4047-L4054) automatically changes speculative tree behavior when hybrid expert offload switches off. Mean logged acceptance rose from 3.79× in A to 4.17× in B and C. The benchmark measures the combined effect of the configuration. It cannot isolate CPU offload, KV traffic and speculation independently.

## Comparing the two fully resident runs

![KV pages copied at 16K and 64K residency](page-copies.png)

For the four largest input sizes C copied 38–44% fewer pages than B. Neither pool reported overflow. These are end-of-request counters for initially cold requests, including the thinking-to-answer transition. They are not PCIe bandwidth readings. The independent cold comparisons exclude the five follow-up requests per group.

## Correctness and audit trail

* [51 reviewed request rows](requests.csv) and [selected server log lines](server-excerpts.txt) include the original per-group line numbers. The archive contains extra attempts. Only rows matched to the final client records enter the tables. Matches use actual input and output lengths, prefill and decode rates at log precision, and finish reason. Four C page counts were corrected this way. Original host RAM and swap summaries were excluded because the collector misread vmstat columns.
* For 34/34 B and C comparisons against A, the first 16 hex digits of the visible response SHA-256, generated counts and finish reasons matched. No CUDA error, OOM or reported pool overflow appeared. This checks visible text only. Reasoning and full token IDs were not compared. 27/51 requests ended at the output cap.
* All three five-turn checks reused 8,192 tokens in turns 2–5. They used placeholder assistant history. C's first chat turn had an unexplained 12.16 s delay to first content. This was a short prefix test. Sustained conversation performance remains untested.
* Source archive `gray-i-RTX3080-20261215.tar.gz`, SHA-256 `c31693f03f521e18838b9b2173e913524fa9fdd121b56b2801b0bd5b83812e02`. Only sanitized measurements and selected log lines are published.
