# CUDA IQ · Load GGUF directly / 直接加载 GGUF

The CUDA IQ engine accepts a compatible Qwen4-35B-A3B GGUF v3 trunk as `--model`. It detects the format by file magic. Existing Q4IQ commands keep working. Install the matching release binary or rebuild CUDA IQ.

CUDA IQ 引擎通过文件头识别主模型格式，原有 Q4IQ 命令继续有效。请安装对应版本的二进制或重新编译 IQ 引擎。下例使用 [ISTA-DASLab GSQ-RCO IQ3_XXS 第一分片](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf)。这个特定分片已包含完整的 40 层主干，PLE 查找表单独提供。

```bash
TRUNK=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
MODELS="$HOME/.qwen4_fast/models"
python3 tools/serve.py --models-dir "$MODELS" --iq-model "$TRUNK" \
  --track iq3_xxs --kv int8 --max-seq 131072 --mode hybrid --thinking-budget 16384
```

For this command, keep `tokenizer-compat/`, `iq3_xxs/dflash2_q4.q4iq` and `iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` under `$MODELS`. The trunk `qwen4_iq.q4iq` is optional. The Python flag selects CUDA IQ even on systems where automatic selection normally chooses another backend. Use an explicit track for its KV and expert-profile defaults.

上面的服务命令仍使用模型目录中的 tokenizer、DFlash2 和 IQ4_NL ngram。主干无需转换或生成磁盘缓存。若 PLE 存在别处，可直接给原生引擎指定路径。以下为独立命令，运行前先退出使用同一张卡的测试服务。

```bash
./qwen4_fast_iq --model "$TRUNK" \
  --ple-gguf "$MODELS/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
  --dflash "$MODELS/iq3_xxs/dflash2_q4.q4iq" \
  --expert-profile profiles/expert_profile_q4ep.bin \
  --kv int8 --max-seq 131072 --pf-chunk 4096 --ple-io ram --serve-stdin
```

## HTTP server with BF16 PLE on SSD / BF16 PLE 直读服务

Run from the tagged source root with its matching IQ binary. Choose **one** HTTP example. For the advanced command below, replace the two file paths and point `MODELS` at your tokenizer and draft assets. Use only trusted local paths without single quotes in this command.

请在对应标签的源码根目录使用同版本 IQ 二进制。两个 HTTP 示例任选其一。以下示例修改主模型和 PLE 路径即可，路径中请避免单引号。模型目录仍需包含 `tokenizer-compat/` 和 `iq3_xxs/dflash2_q4.q4iq`。

```bash
MODELS="$HOME/.qwen4_fast/models"
TRUNK="/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE="/path/to/Qwen4-35B-A3B-ngram-BF16.gguf"
python3 tools/serve.py --host 127.0.0.1 --port 8080 \
  --models-dir "$MODELS" --track iq3_xxs --mode hybrid --thinking-budget 16384 \
  --engine-cmd "./qwen4_fast_iq --serve-stdin --allow-sampling
    --model '$TRUNK' --ple-gguf '$PLE'
    --ple-io direct --ple-direct-cache 524288 --ple-prefetch
    --dflash '$MODELS/iq3_xxs/dflash2_q4.q4iq'
    --expert-profile './profiles/expert_profile_q4ep.bin'
    --max-seq 131072 --kv int8 --pf-chunk 8192
    --prefix-cache-slots 4 --vram-reserve-mb 192"
```

| Option / 参数 | Purpose / 用法 |
|---|---|
| `--iq-model` | Python shortcut for the trunk with default assets. Python 简易入口，自动搭配默认资源。 |
| `--engine-cmd` + `--model` | Supply the entire engine command for custom assets. Do not combine with `--iq-model`. 自定义模式请在引擎命令内指定主模型，两个入口互斥。 |
| `--track` | Match the quantization family, e.g. `iq3_xxs` or `ud_iq4_xs`. With a custom command this labels the service. 自定义命令下仅标识服务所用系列，实际文件由 `--model` 指定。 |
| `--ple-gguf` | Supply the matching PLE table. Reuse a second shard only after verifying its contents. 指向匹配的查找表，跨模型复用前请核实内容。 |
| `--ple-io direct` | Read PLE rows from a compatible SSD/filesystem on demand. Use `ram` with sufficient RAM if needed. 按需直读，文件系统不支持时可在内存充足的机器上改用 RAM。 |
| `--max-seq`, `--pf-chunk` | Context limit and prefill chunk in tokens. Reduce these on smaller cards. 上下文上限和预填充分块，可按显存下调。 |

Look for `Direct GGUF trunk`, `PLE BF16 table` and `Engine READY` in the log. Verify the track and context limit with `curl -fsS http://127.0.0.1:8080/health`. The track alone does not prove which file was loaded.

日志中的 `Direct GGUF trunk` 会列出实际文件。再检查 PLE 模式和服务就绪信息。仅看健康接口的 track 无法确认加载路径。已有 Q4IQ 用户可将主模型路径换回原文件，保留匹配的配套资源。

## Loader and validation / 加载与验证

The loader assembles gate, up and down slices into aligned expert records in the host layer buffer. It converts selected tensors and combines indexer projections on load, then uses the existing packing, GPU placement and inference paths. The extra work repeats on each process start. No persistent packed trunk is written.

加载器按层重排专家权重，在现有内存缓冲区中将同一专家的 gate、up、down 对齐组合。部分张量需要转换精度或拼接。后续沿用原来的显存分配、专家调度和计算内核。每次重启都要重新排布。

Only the linked model was verified end to end. Keep the other shards together if a model splits required trunk tensors. No change to Metal, the dedicated NVFP4 backend, the downloader, or the draft model format. This path does not use the optional MTP layer.

端到端仅验证上述权重。其他模型若把主干拆成多片，需保留同目录的相关分片。Metal、专用 NVFP4 引擎、下载器和草稿模型格式均未更改，不使用可选的 MTP 层。

[Validation and A/B results / 验收与性能对照](../benchmarks/gguf-live-sm86/README.md)
