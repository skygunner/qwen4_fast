# CUDA IQ · Load GGUF directly / 直接加载 GGUF

The CUDA IQ engine accepts a compatible Qwen4-35B-A3B GGUF v3 trunk as `--model`. It detects the format by file magic. Existing Q4IQ commands keep working. Rebuild the IQ binary before using this option.

CUDA IQ 引擎通过文件头识别主模型格式，原有 Q4IQ 命令继续有效。请先重新编译 IQ 引擎。下例使用 [ISTA-DASLab GSQ-RCO IQ3_XXS 第一分片](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf)。这个特定分片已包含完整的 40 层主干，PLE 查找表单独提供。

```bash
TRUNK=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
MODELS="$HOME/.qwen4_fast/models"
python3 tools/serve.py --models-dir "$MODELS" --iq-model "$TRUNK" \
  --track iq3_xxs --kv int8 --max-seq 131072 --mode hybrid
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

The loader assembles gate, up and down slices into aligned expert records in the host layer buffer. It converts selected tensors and combines indexer projections on load, then uses the existing packing, GPU placement and inference paths. The extra work repeats on each process start. No persistent packed trunk is written.

加载器按层重排专家权重，在现有内存缓冲区中将同一专家的 gate、up、down 对齐组合。部分张量需要转换精度或拼接。后续沿用原来的显存分配、专家调度和计算内核。每次重启都要重新排布。

Only the linked model was verified end to end. Keep the other shards together if a model splits required trunk tensors. No change to Metal, the dedicated NVFP4 backend, the downloader, or the draft model format. This path does not use the optional MTP layer.

端到端仅验证上述权重。其他模型若把主干拆成多片，需保留同目录的相关分片。Metal、专用 NVFP4 引擎、下载器和草稿模型格式均未更改，不使用可选的 MTP 层。

[Validation and A/B results / 验收与性能对照](../benchmarks/gguf-live-sm86/README.md)
