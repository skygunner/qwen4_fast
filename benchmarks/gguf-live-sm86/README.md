# GGUF live loading on RTX 3080 Ti

[Usage / 使用方法](../../docs/gguf-live.md) · 2026-12-14 · CUDA IQ, Linux x86_64 · f35ab9b → d58a763

## Scope / 验证范围

A uses `pack_target_gguf` from f35ab9b. B reads the same [GGUF v3 trunk](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) directly. The offline pack matched the original development Q4IQ byte for byte. Both runs used the same executable, expert profile, tokenizer, DFlash2 and IQ4_NL PLE. No other quantization or GPU was benchmarked.

| Input | Bytes | SHA-256 |
|---|---:|---|
| A · Q4IQ | 15040642368 | `6e264dfdf96fd8486e46be767340aece189225e4cbec0c2c1e214ecc32d44215` |
| B · GGUF | 15537914144 | `6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033` |
| PLE · IQ4_NL | 11520258240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

## Correctness / 正确性

- 834/834 entries matched by name, type, shape and bytes. The portable reader test runs without CUDA. Pass the original GGUF and its Q4IQ as positional arguments for the full comparison.
- All 65,536 FP16 bit patterns converted to BF16 as in the NumPy packer. The independent conversion check also matched on 1,024 blocks each of Q4_0, Q8_0, IQ4_NL, IQ4_XS, Q4_K, Q5_K and Q6_K.
- [96 generations](gate.tsv), 48 per format. Four board prompts and eight long inputs (18,376–20,694 tokens including 20,479/20,480/20,481) at temperature 0, plus four board prompts at temperature 0.7, top-p 0.95, top-k 20, seed 42. Each tested in nospec, dflash2 and hybrid. Four prefix slots. All token IDs agreed across paths and modes. Greedy also matched saved reference IDs.
- Both 3,072 × 248,320 FP16 logit files, including headers, matched with `cmp`. SHA-256 `ad6385abca70c28ef8620051504ef95655575b7af5b54c86bd23f97f0461f86b`. This tests equivalence to the same IQ weights. No BF16 quality study.
- CUDA 12.8, g++-11, sm_86, -O3, --use_fast_math, 709/709 kernels STACK:0. Binary SHA-256 `3d1b19b4cb3ecd8d3c45b690a65a7cd16f13ac10e495fbffe453ad24dee4c55e`. Final header differed from the build snapshot by three comment lines only, with identical preprocessor output.

```bash
g++ -std=c++17 -O3 -Icsrc tests/test_gguf_trunk.cpp -o test_gguf_trunk
./test_gguf_trunk
./test_gguf_trunk "$TRUNK" "$REFERENCE_Q4IQ"
```

## Performance / 性能

[Measurements](inference.tsv) use ABBA order, one fresh process per letter. INT8 KV, max sequence 131072, pf-chunk 4096, VRAM reserve 192 MiB, forced VRAM budget 11600 MiB, RAM PLE, prefix cache disabled. After a 4096-token warm-up, each process repeated three passes through nospec, hybrid and dflash2, each with a 36-token board input and a fixed 20,167-token input. The long input was kept local. Output limit 128, greedy, stop at EOS. TTFT runs from writing the request to receiving the first token batch over stdin/stdout. Throughput is engine-reported. Each cell uses six measurements per format. Δ = (B/A − 1) × 100%. Lower TTFT and higher throughput are better.

同一二进制，仅更换主干文件。下表是每组六次测量的中位数，首字延迟越低越好，预填充和解码速度越高越好。短提示对调度抖动敏感，重复请求共享进程内的专家缓存，不应把小幅差异解读为稳定提速或回退。

| Input | Mode | TTFT A/B ms | Δ | Prefill A/B tok/s | Δ | Decode A/B tok/s | Δ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 36 | nospec | 58.68 / 58.78 | +0.16% | 615.35 / 615.45 | +0.02% | 152.95 / 153.70 | +0.49% |
| 36 | dflash2 | 58.90 / 58.83 | -0.12% | 614.55 / 614.65 | +0.02% | 231.95 / 233.60 | +0.71% |
| 36 | hybrid | 58.14 / 58.10 | -0.06% | 622.55 / 622.20 | -0.06% | 235.40 / 236.35 | +0.40% |
| 20167 | nospec | 3674.48 / 3687.04 | +0.34% | 5494.30 / 5475.50 | -0.34% | 144.50 / 144.80 | +0.21% |
| 20167 | dflash2 | 3705.17 / 3720.61 | +0.42% | 5448.80 / 5426.00 | -0.42% | 185.55 / 186.10 | +0.30% |
| 20167 | hybrid | 3688.67 / 3697.38 | +0.24% | 5473.35 / 5460.40 | -0.24% | 179.50 / 181.25 | +0.97% |

**实测结论**　六组中位数对照中，首字延迟和预填充速度差异均在 0.42% 以内，解码速度差异在 0.97% 以内。两边各有 5,842 个专家常驻显存，均报告 11.16 GiB 显存用量。相同输入的生成结果逐 token 一致。这些数据支持该模型在本机加载后性能接近，不能据此断言所有平台都等速。

## Launch / 启动

[Process measurements](startup.tsv) time process creation to READY. Samples per cell = 2, ABBA order. The RAM run includes PLE loading and uses the existing OS cache state. For the dedicated trunk tests we switched to direct PLE, kept the draft warm and used two copies on the same SSD. Cold trials use POSIX_FADV_DONTNEED on test trunks only. The initial read-ahead attempt (warm0–3) suffered cache eviction, as shown by process read_bytes. Those records remain in the log and are excluded from the table. The resident trials (shared0–3) used a separate process with a read-only shared mapping to lock only the test trunk during launch. This excludes the cost of getting data into cache and is a diagnostic condition, not an installation requirement.

启动耗时按进程创建至 READY 计，单位秒。每种格式各两次，取均值。RAM 模式包括 PLE 加载。控制主干缓存的专项测试使用 PLE 直读。系统在部分测量时使用了交换空间，read_bytes 是整个进程的读盘量。不同模式之间不能直接相减来估算重排耗时。

| PLE / trunk | A Q4IQ | B GGUF | B − A |
|---|---:|---:|---:|
| RAM / ordinary | 26.12 | 30.28 | +4.16 |
| Direct / cold | 19.60 | 24.60 | +5.00 |
| Direct / trunk resident | 7.03 | 6.34 | −0.68 |

Cold GGUF launch cost about five extra seconds here. With the trunk already resident there was no observed penalty. Two launches per format and unequal ancillary disk reads are insufficient to infer a warm-start speedup. Differences are calculated before rounding. The offline reference pack took 59 seconds and required another 15,040,642,368 bytes. This one-off cost is excluded from the launch times.

在这块 SSD 上，GGUF 冷启动多约 5 秒。主干已驻留时没有观察到额外开销。两次启动的样本量小，其他文件的读盘量也有差异，不能认定热启动会更快。若已有 GGUF，直接加载可省去本次实测 59 秒的离线打包和 14.01 GiB 的额外主干文件。

## Integration / 集成

147 Python tests passed. The thinking-budget suite passed 33 tests and skipped one unavailable baseline, then the baseline test passed separately against cf9d2a8. With only tokenizer, PLE and DFlash2 in the models directory, the server loaded the external GGUF and returned HTTP 200 for the model list and chat completions (26 input, 16 output tokens). No Windows or Metal runtime validation.
