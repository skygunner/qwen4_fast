# CUDA IQ visual prefix reuse · 多模态前缀复用

2026-12-14 · RTX 3080 Ti (sm_86) · Linux x86_64 · Core Ultra 7 265K · 20 threads

## Scope / 范围

The IQ engine keeps its original prefill chunk boundaries. With at least two prefix slots, it can save an additional checkpoint immediately before the first image, rounded down to a full chunk. The normal last checkpoint may now include images. Both checkpoints retain their own DFlash window tails. An unchanged request still processes at least one suffix token. A different request can overwrite deeper KV positions, so switching back to an old image does not guarantee a deep hit.

不改变计算分块。两个以上槽位时，如果图前有完整分块且末尾检查点更深，可额外保留图前检查点。图片内容、两帧输入、尺寸、位置和视觉 RoPE 起点都参与校验。图片缓存以最近最少使用方式逐项淘汰，当前最多 12 项。淘汰后重新编码会产生新的身份，旧检查点保守失效。原始 RGB 也会留在进程内存，12 个最大双帧组最多额外占约 72 MiB。不会写入磁盘。

We retained the existing checkpoint interval. Splitting a prefill call solely for a finer checkpoint changes compute geometry and adds state transfers (about 73 MiB per DFlash checkpoint here). This change instead adds the image boundary fallback and ports the single-chunk direct PLE overlap from upstream f8c70fc, reading from the resumed offset. Delta IPC, tokenizer changes and persistent cross-session KV are outside this change.

## Swift replay / 长请求复测

[Measurements](swift.tsv) · Swift GSQ-RCO IQ3_XXS GGUF trunk · matching BF16 PLE direct with prefetch and 524288 rows · hybrid · INT8 KV · max sequence 131072 · chunk 8192 · four slots · CPU mmproj F16. The replay is synthetic and contains no user prompts or screenshots.

A 70,000-token prefix (ID at index i = 42 + i mod 400) is followed in four requests by 1,000 pads (248056) and 3,500 copies of token 67. Each request generates 16 greedy tokens. The images are solid red, red, blue, red at 1280 × 800, grid 40 × 25, p0 = 70000. Compare the SHA-256 of the Python list of output IDs per row. The test isolates cache correctness and work saved. It does not measure answer quality.

| Request | Prior reuse | New reuse | New prefill | Visual groups in reused prefix |
|---|---:|---:|---:|---:|
| Text | 0 | 0 | 70000 | 0 |
| Red | 0 | 65536 | 8964 | 0 |
| Red repeated | 0 | 73728 | 772 | 1 |
| Blue | 0 | 65536 | 8964 | 0 |
| Red again | 0 | 65536 | 8964 | 0 |

四个带图请求原来一共预填充 298,000 个 Token，修改后为 27,664 个。语言模型预填充耗时近似等于 prefilled / prefill_tps，不含视觉编码、排队和生成。

| Run | LLM prefill, four image requests | Vision encoding, two misses | Output parity |
|---|---:|---:|---|
| before · previous project binary, cuBLAS 13 | 52.13 s | 119.25 s | reference |
| after · CUDA 12.8 | 5.07 s | 88.19 s | 5/5 |
| after13 · CUDA 13.5 | 5.07 s | 85.76 s | 5/5 |

Each row is one replay. LLM times are reconstructed from the token counts and rounded rates, excluding the initial text turn. Vision times use the separate encoder counter and vary with host load. The prior binary was already deployed. For a same-build-flags CPU comparison use the standalone check below.

每行是同一序列的一次回放。四次图片请求的预填充工作量减少 90.72%。切回红图时视觉编码已命中，但之前的红图 KV 已被蓝图覆盖，因此只能复用图前 65,536 个 Token。这里不承诺所有会话都获得相同收益。

## Checks / 验收

- [Integrated PF4096 test](pf4096.txt) · all 12 requests matched uncached token IDs and expected counters, including images spanning the first boundary. Existing text-only prefix, post-image RoPE and 147 Python checks passed.
- [Initial PF8192 test](initial.txt) on the first exact-match implementation. An independent [40-request comparison](cases.tsv) checks the integrated CUDA 12.8 build against the previous engine with caching disabled. It includes two images, changes to frame 2 and p0, grid shape, a prompt fork, LRU capacity and repeated requests across nospec, DFlash2 and hybrid. A turn with changed content before the first checkpoint must fully miss.
- [Gate A](gate.tsv) · four board prompts and eight long inputs, plus four fixed-seed samples (temperature 0.7, top-p 0.95, top-k 20, seed 42), each in three modes. All 48 generations matched the corresponding nospec output. Same IQ3_XXS and IQ4_NL RAM inputs as the [GGUF loader validation](../gguf-live-sm86/README.md). Columns are run, model side, case, prompt length, mode, output length, prefill and decode tok/s, TTFT in seconds, output ID digest.
- [CPU vision check](cpu.txt) · portable build, CUDA 12.8 host compiler g++-11, -O3, no global AVX2 flags. Four rows share a weight stream, preserving accumulation order. Single synthetic 80 × 50 patch input with RGB bytes from the high middle byte of a 32-bit LCG (seed 999, multiplier 1664525, increment 1013904223, shift 16). One run per build, 49.082 s → 43.840 s. All 2,048,000 FP16 elements matched. Wall time depends on host load.
- CUDA 12.8 reports 709/709 kernels with zero stack. CUDA 13.5 retains the previously documented 8-byte frame on k_moe_gu_silu_q8_pf<12>. No engine math, weight format, Metal or dedicated Blackwell changes.

## Reproduce / 复测

Run from the source root with a free GPU. Point M at the IQ assets next to tokenizer-compat. Set TRUNK and PLE to compatible local files. The harness launches two processes in sequence and compares every output token and the exact cache counters.

```bash
export M="$HOME/.qwen4_fast/models/iq3_xxs"
python3 tests/check_iq_vision_prefix.py --pf-chunk 8192 ./qwen4_fast_iq \
  --model "$TRUNK" --ple-gguf "$PLE" --ple-io direct --ple-prefetch \
  --dflash "$M/dflash2_q4.q4iq" --expert-profile profiles/expert_profile_q4ep.bin \
  --max-seq 131072 --kv int8
```

## OpenCode field run / OpenCode 实际任务

[Sanitized counters](opencode.tsv) from 16 image-bearing Chat Completions requests with the Swift configuration above. The CPU encoder used 20 threads, 72 × 54 patches per image. All 16 requests reused a prefix. Of 1,268,206 input tokens, 1,179,648 were reused (93.02%) and 88,558 prefilled. Eight checkpoints included two visual groups, one included one, seven included none. Separately, image encoding hit 22 of 29 times. Seven misses cost 290.77 s in total. This single workload measures work avoided, not end-to-end speedup or answer accuracy.

同一配置下，16 次带图片的请求全部命中前缀，合计复用 93.02% 的输入。图片编码缓存独立计数，29 次图片输入中命中 22 次，7 次未命中共耗时 290.77 秒。首次编码仍是瓶颈。此表仅含计数与耗时，未收录截图、提示词或工具输出。
