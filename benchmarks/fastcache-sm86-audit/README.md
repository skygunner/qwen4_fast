# Fastcache 审计修复与 PLE 实测

2026-12-13，基线 `28a8a50`，最终引擎源码 `36a7f7f`。Linux、RTX 3080 Ti（sm_86）、CUDA 13.5，IQ3_XXS Q4IQ、IQ4_NL PLE、DFlash2 Q4、仓库 Q4EP 专家配置。以下为单机结果。

## 实验设置

[GPU 逐次数据](gpu.csv)共 198 条。使用 `--kv int8 --vram-reserve-mb 384 --max-seq 32768 --pf-chunk 4096`。输入来自 `tools/bench_a2a_strata.py` 的 `build_16_prompts()`，关闭思考，编号从 0 开始。通过 stdin 发送 `GEN hybrid`，停止 ID 设为 -1，固定生成 96 tokens，P3 为 256。TTFT 从写入请求到收到首个 T 批次，吞吐取 DONE 字段。输出哈希为 Python token ID 列表字符串的 SHA-256。各组按相同输入核对，输出一致。

### 前缀复用与专家热度

RAM 模式，输入 12、13、14 各按冷启动、重复、追加 64 tokens 的顺序请求。追加片段来自输入 13 的 [10004,10068)。按 a1、b1、b2、a2、off 顺序运行。A 使用 4 个前缀槽，B 额外恢复专家热度，off 关闭前缀缓存。只统计重复和追加请求。

| 方案 | 平均 TTFT | 专家命中率（总命中/总查询） | 每轮换入次数 |
|---|---:|---:|---:|
| off | 2662.83 ms | 97.811% | 2822 |
| A | 598.16 ms | 97.783% | 2834 |
| B | 598.26 ms | 97.817% | 2825 |

复用前缀的收益明显。恢复热度没有进一步缩短首批等待时间，保留原有专家策略。前缀缓存仍需显式开启，如 `--prefix-cache-slots 4`。

### P1 单块预取

Direct、262144 行、前缀槽为 0。每轮用输入 5 预热、15 作长对照，中间从 12～14 分别取 512、1024、2048、4096 tokens。首轮和反向复测取末尾，iso 轮从开头依次取互不重叠的片段。按候选值除以基线值减一，取配对变化的中位数，排除预热和长对照。

| 基线 / 候选 | TTFT | Prefill | Decode |
|---|---:|---:|---:|
| p1base / p1ready | -1.24% | +1.25% | -2.31% |
| p1isoA / p1readyiso | -1.99% | +2.03% | -0.23% |
| recheck4 / recheck9（先跑候选） | -1.62% | +1.59% | +0.69% |
| 合计 36 对 | -1.62% | +1.59% | -0.27% |

采用 `69f1929`。Direct 默认预取时，完整单块输入达到 512 tokens 后，PLE 读取与嵌入及第 0 层计算重叠。可用 `--no-ple-prefetch` 关闭全部预取。解码未观察到稳定改善。

### P2 行缓存

[离线回放](row-replay.csv)使用 `69f1929` 的 engine_iq.cu 和 engine.cu 顺序拼接编码，取前 196608 tokens 连续播放两遍，按 4096 分块，真实 O_DIRECT 读取。393216 是累计回放量。按正反顺序各跑一次，12 次组装字节哈希均为 `f44463c6c6f8bb5c`。

| 行数 | FIFO 命中率 | FIFO 读取 MiB | CLOCK 命中率 |
|---:|---:|---:|---:|
| 262144 | 66.42% | 4702.4 | 69.16% |
| 524288 | 85.31% | 2147.7 | 78.21% |
| 1048576 | 85.88% | 2097.7 | 85.88% |

默认 FIFO 262144 行。重复长代码较多时可试 `--ple-direct-cache 524288`，IQ4_NL 行数据由 18 增至 36 MiB，回放进程峰值 RSS 增约 29.6 MiB。p2gpu 与 p1ready 的 14 条输出一致。离线命中率不能直接推算端到端加速。1048576 行和 CLOCK 仅用于实验。

### P3 解码同步

输入 0 预热后运行 1、2、4、6、7、8、9、10、11、12。关闭前缀缓存，比较 10 次等长解码的速度调和平均值。移除流同步后的冗余事件等待，首轮 p3base → p3trial 为 361.86 → 365.01 tok/s，反向复测 p3base2 → p3trial2 为 362.17 → 361.37 tok/s。p3ram 为 384.89 tok/s。两轮方向相反，未采用。

## 正确性与复测

- 修复图像或视频请求后纯文本预填充沿用旧 RoPE 偏移的问题。HTTP 端口仅监听本机，`/health` 返回 131072。跨 4096 边界的红、蓝、红图像均答对。4229 tokens 的文本重复请求复用 4096，只重算 133。
- 修复 Responses 流式工具与文本的索引和顺序、Chat 流式停止串跨批次泄漏。覆盖停止串拆分、非 ASCII 和解码器尾部。实际 HTTP 测试检查停止串截断和 Responses 完成事件。
- 修复 Top-64 两阶段共享计数竞争。`tests/check_topk.cu` 在 sm_86 的 racecheck 和 synccheck 均为零错误。另用 0.5 和 1.3 两个温度、三个草稿 ID 各抽样 100 万次，最大标准化偏差 2.59。抽样检验无法证明任意输入分布严格等价。
- 长上下文评估分别检查完整 token 序列与检索结果，长度不等也判失败。CI 增加 dev 分支和单测发现。停止服务时核对健康接口与进程记录，停止失败则中止更新。视频解码限制帧数，ffmpeg 超时 60 秒。50 项 Python 单测通过。
- 最终构建用 16 题、每题最多 32 个新 tokens、Direct、前缀关闭。NoSpec、DFlash2、Hybrid 在贪心和固定采样（温度 0.75、top_p 0.93、top_k 48、seed 23821）下分别逐 token 一致，且与 P1、P2 前的修复版一致。

### 验收范围

[验收日志](verification.txt)中，8192 分块的前缀复用计数全部符合预期。131072 上下文配置下，40960 和 122880 tokens 输入各生成 32 tokens，Hybrid 和 DFlash2 均与 NoSpec 完全一致，四次检索均通过。

实机限 Linux sm_86。Top-64 另对 sm_89 和 sm_120a 交叉编译检查。未运行 Windows、macOS、远端 CI、HumanEval、GSM8K 或 BF16 KLD。基线和最终构建的 `k_moe_gu_silu_q8_pf<12>` 都是 `STACK:8 LOCAL:0`，未满足全部内核 STACK 为 0 的发布要求。该内核本轮未改动。

### 本机复测命令

在仓库根目录执行，需对应模型及 Python 环境。以下指令针对本机 CPU 和 sm_86。

```bash
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_86 \
  -Xcompiler=-mavx2,-mfma,-mf16c csrc/engine_iq.cu -lcublas -o qwen4_fast_iq
python3 -m unittest discover -s tests -p 'test_*.py'
export M="$HOME/.qwen4_fast/models/iq3_xxs"
args=(--model "$M/qwen4_iq.q4iq" --ple-gguf "$M/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
  --dflash "$M/dflash2_q4.q4iq" --expert-profile ./profiles/expert_profile_q4ep.bin
  --kv int8 --vram-reserve-mb 384 --max-seq 131072 --ple-io direct)
python3 tests/check_prefix_cache.py ./qwen4_fast_iq "${args[@]}"
python3 tests/check_iq_vision_rope.py --log vision.log ./qwen4_fast_iq "${args[@]}" --pf-chunk 4096
for mode in hybrid-both both; do
  python3 tools/eval_longctx.py --lengths 40960,122880 --max-new 32 \
    --bin ./qwen4_fast_iq --model-dir "$M/../tokenizer-compat" \
    --mode "$mode" "${args[@]}" --pf-chunk 4096
done
```
