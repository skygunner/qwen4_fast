# CUDA IQ 性能借鉴与实验路线

范围是 `qwen4_fast` 的 `dev`，首轮基线 `237aeb1`，优先验证 RTX 3080 Ti（sm_86，12 GiB）。参考仓库的吞吐仅用于选题，GPU、权重、PLE、KV、温度、上下文及是否计入首 token 等待都有差异。RTX 4090／5090、超长上下文和多请求吞吐分开验收。

## 六个引擎的借鉴结论

| 引擎与源码快照 | 可借鉴的设计 | 对本项目的适用范围 |
|---|---|---|
| [NInfer / WaveCut `c09c7bc`](https://github.com/iamwavecut/ninfer-all/tree/c09c7bc) | [候选 token 触发 PLE 预读](https://github.com/iamwavecut/ninfer-all/blob/c09c7bc/src/models/qwen4_exp/ngram_draft_prefetch.cpp#L57)，独立 stream 搬候选 ID 到 host，用临时历史计算行号并提交后台请求。另有[权重 L2 预读](https://github.com/iamwavecut/ninfer-all/blob/c09c7bc/docs/qwen4-35b-a3b.md#weight-read-ahead)。 | IQ Direct 的 draft → verify 是首要迁移点。L2 方案跳过小于 16 MiB 的卡，而且上游报告同时更改了投影 kernel，只在 Ada／Blackwell 单独测。 |
| [Seppia `72b9942`](https://github.com/sfumato-ai/seppia/tree/72b9942) | [按专家分组的 GEMM](https://github.com/sfumato-ai/seppia/blob/72b9942/src/kernels/moe/wgemm.cu)、GDN 投影拼接和[独立 prefill 对照](https://github.com/sfumato-ai/seppia/blob/72b9942/README.md#single-gpu-engine-comparison)。[SealKV](https://github.com/sfumato-ai/seppia/blob/72b9942/docs/sealkv.md) 保持近期 BF16 尾部，旧 KV 分块封存，尾部覆盖投机回滚窗口。 | 以 GGUF 同权重、同卡对照定位 sm_86 的 MoE/GDN/QSA 差距。SealKV 是单独的容量和质量实验。Seppia 的源码为 BUSL-1.1，独立实现可借鉴的设计。 |
| [Strata `68d642d`](https://github.com/Niko1221/Strata/tree/68d642d) | [在计算当前层时上传下一注意力层的 host KV](https://github.com/Niko1221/Strata/blob/68d642d/docs/KV_PREFETCH.md)，复用 staging 池并用事件保护生命周期。另按模型及显卡[扫 draft 深度和置信度](https://github.com/Niko1221/Strata/blob/68d642d/docs/QWEN4_35B.md#13-dflash2-through-the-server-opt-in-nvidia-drafting-config-chosen-packs-and-the-qwen4-tap)。 | 历史双 sm_86 Flash-Next 原型的 32K／64K prefill 时间下降 5.3%／4.1%，8K 和 decode 无有效改善。同类 host KV 出现后再迁移上传重叠。当前 IQ 可用已有窄 verify graph 做扫参。 |
| [Basalt-Ada `cc07e22`](https://github.com/KurrynDev13/Basalt-Ada/tree/cc07e22) | [sm_89 HC 融合核 `cp.async` 流水](https://github.com/KurrynDev13/Basalt-Ada/blob/cc07e22/src/models/qwen4exp/kernels/hc_fused.cu)、针对量化格式的宽 decode kernel，以及 `k8v4` 分页 KV。 | 4090 上挑一个占时高的 HC 核，隔离加载流水，保持同精度与运算顺序。[已有 5090 同卡报告](../benchmarks/a2a_rtx5090_400w_w23_vs_basalt/SUMMARY.md) 对比的是上游 Basalt v0.7.2，可用来选任务，无法归因到 Ada fork 的 kernel。 |
| [Halocline `1f989e8`](https://github.com/T-Crypt/halocline/tree/1f989e8) | [QSA 选择驱动的 KV 页池](https://github.com/T-Crypt/halocline/blob/1f989e8/src/models/qwen4exp/kernels/kv_stream.cu)，host 保存完整 KV，VRAM 按 top-k 补页。发布质量结果和[否证记录](https://github.com/T-Crypt/halocline/blob/1f989e8/docs/internal/research/qwen4-a3b-plans-2026-12/kv-format.md)。 | 仅在长上下文确受 KV 限制时先采选页重叠率、缺页和 P95 延迟。缺页必须等当层 indexer，仍可能卡住 attention。FP8／Hadamard 要用真实张量和 KLD 重新验证。 |
| [Xolotl `904dc0e`](https://github.com/Indras-Mirror/Xolotl/tree/904dc0e) | [DFlash2 的 MLP／attention／FC 按组缩到 Q4，并裁剪 selector](https://github.com/Indras-Mirror/Xolotl/blob/904dc0e/tools/dflash2_pack.py)，把显存还给专家缓存。[上游记录](https://github.com/Indras-Mirror/Xolotl/blob/904dc0e/docs/QWEN4.md) 的吞吐对照同时卸载了闲置 MTP。 | 本地已有 Q4 draft head，优先验证 head 之外的矩阵。只有显存紧或专家 miss 明显才值得做。DeepSeek 2-bit expert sidecar 改变目标模型输出，单独走精度研究。 |

## 本地起点

- `engine_iq.cu` 已有 MoE 热专家调度、自适应缓存、异步 DMA、按置信度选择验证宽度、紧凑 Q4 draft head 和 sm_86 QSA INT8 prefill。不要重复实现这些机制。
- [PLE Direct 实测](../benchmarks/fastcache-sm86-audit/README.md) 已覆盖单块及跨块 prefill 预取、FIFO 容量和 decode 同步。P2 保留默认 262,144 行并允许 524,288。P3 删除等待的两轮收益方向相反，未采用。
- 固定宽度 Direct DFlash2 在 `engine_iq.cu` 的 decode 热路径同步取回候选，再 stage PLE 行并启动 verify。新实验只提前读精确字节，最终取用以实际候选和树历史为准，保留同步回退。

## 阶段与交付

| 阶段 | OpenCode 工作 | Codex 验收与出门条件 |
|---|---|---|
| S0 本机基线 | 固定构建、权重与输入，先跑 sm_86 IQ 的 4K／40K 冷 prefill 和 RAM／Direct decode 对照。记录已有 profiler 能给出的分段，缺失项可在隔离目录做临时 instrumentation；其开销与端到端基线分开。首轮只跑本项目。 | 查看可复跑命令、原始记录、实际输入/输出 token 数、模式、缓存条件和匹配配置。报告噪声与遗漏项，从 MoE、GDN、QSA 中选一个确实占时的热点，并判断 PLE 等待是否值得重叠。 |
| S1 一个 prefill 热点 | 按 S0 数据做一项改动。MoE 优先检查本地 `k_moe_gu_silu_q8_pf<12>` 的占时、tile 和中间访存；如果热点在 GDN 或 QSA，按实测改选。Seppia 同卡同权重复核单列，权重或运行条件不相同时不得做归因。 | 4K／16K／40K／128K（能容纳时）报告绝对时间、吞吐、TTFT、峰值内存和 decode。看热核资源使用，保持正确性并验证收益超过噪声。 |
| S2 Direct decode 候选行预取 | 固定缓存容量，先试已知 anchor 或最早可用的主候选。复用现有 reader，按实际树路径取精确行并保留回退。 | 冷／热、prose／code／math，记录 draft、候选 D2H、PLE 等待、verify、commit、实际多读块、接受 tokens 和 decode。若收益无法重复或随机读增加抵消收益，拒收候选。 |
| 后续候选 | 小 drafter、Ada 单核／大 L2 预读、超长上下文页池或压缩 KV。 | 只有对应瓶颈有直接证据时发任务。按 GPU、引擎和精度路径独立验收。 |

### 通用验收

- 同一 GPU、构建选项、权重、token ID、prefill chunk、上下文、cache 条件及固定输出预算。性能采用交替顺序、独立重复，单列冷／热、采样／贪心、spec／nospec；同时报告中位数与范围。仅引用保存原始记录的数字。
- 引擎改动跑板上提示和长上下文，`nospec`、`dflash2`、`hybrid` 的 greedy 输出须逐 token 一致。涉及采样须验证精确分布；涉及新量化、kernel 算法或注意力时补 KLD 或准确率检查。报告未跑的 gate。
- 对 CUDA 热核保存 `cuobjdump --dump-resource-usage`。现有 `k_moe_gu_silu_q8_pf<12>` 的 `STACK:8 LOCAL:0` 是已知基线，STACK 非零不得标记发布 gate 通过。
- OpenCode 在隔离工作目录写代码、跑测试和提交阶段交付物。每阶段给出可审查 diff、原始结果位置、复跑命令和未通过项。Codex 负责范围、实验设计、验收和下一阶段派发。阶段完成需先验收，暂不合入 `dev`。

## 验收记录

- S0 首稿的 sm_86 构建和 smoke 通过。原始日志显示两轮均先 RAM 后 Direct，退回补证。S0.1 的[真实 ABBA 端到端基线与同 profile 分段均已验收](../benchmarks/fastcache-next/s0-recheck/ACCEPTANCE.md)，冻结输入与原始输出已归档。
- S1 先做 MoE prefill。两次同配置诊断均指向约 46% 的 MoE 相关跨度。先拆出 resident gate/up/down、cold staging 和 CPU 专家贡献，再选一处保持计算语义的加载或调度改动。若无法定位可复现热点，交回诊断，保留现状。S2 仍独立验收 Direct decode 候选行预取。
- S1a 已派给 OpenCode。复用 S0 冻结的 40,960-token 输入、3080 Ti 和同一专家 profile，拆分 MoE 计算与等待，并核对诊断输出与 S0 逐 token 一致。S1b 等确认可复现热点后再发实现任务。
- S1a 首稿已回。两轮 profile 正确、32-token 输出与 S0 一致；细分退回，驻留 gate/up 和 down 计时重复同段，主机等待也未剔除已排队 GPU 工作。已发补测。下一 chunk 的路由偏移依赖该 chunk 自身计算，撤回提前读下一 chunk 偏移的提案。S1b 暂未开始。
- S1a 补测部分通过。RTX 3080 Ti 同 profile 的两轮 40K TTFT 为 7.8972／7.9105 s，32-token 输出数组均与 S0 RAM 完全一致。首尾各一个 4096-token chunk 中，驻留 gate/up 段约 136 ms、down 段约 84 ms，均为 stream 跨度。路由偏移拷贝每 chunk 约 0.28–0.29 ms（40 层）。主机同步计时包含在途 GPU 工作，不能作为可消除开销。冷专家 staged-down 事件未有效配对，同步后的 GPU 空档也未实测。维持 `PARTIAL`，未批准 S1b。证据见隔离工作树 `benchmarks/fastcache-next/s1-recheck/README.md` 和 `logs/s1r-fix-run{1,2}.*`。

### 后台交稿

需要跨 Codex 回合的实验，在工作站独立 `tmux` 会话执行 OpenCode。启动时保存目标 Codex 会话 UUID。OpenCode 退出后保存工件、日志与退出码，由同一后台任务执行 `codex queue --thread "$target_thread" --resume --message "$receipt"`，把阶段、状态和报告路径交回原会话。回投日志独立保存。`--resume` 有可能退出 0 并打印恢复失败警告，验收以原会话实际收到新回合为准。回投由任务退出触发，无定时轮询。

S1a 补测回投已验证：原会话自动收到新回合。回执显示消息入队，`--resume` 因原会话已有 active writer 未另行恢复。该验证覆盖原会话保持打开的情况，会话关闭后由 daemon 恢复尚未验证。
