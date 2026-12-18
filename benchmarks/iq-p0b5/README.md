# P0-B.5 — 逐步 Decode 与完整 Prefill 的主模型数值研究

2026-12-18，`dev` 基点 `7e6213f`。本轮同时推进早期定义的 P0-A.5 主模型独立高精度参考。结论为**首差原因已复核，局部高精度算子已实测，整模型质量门禁未通过**。本次候选全部保存在实验目录，生产计算路径仍使用基点实现。固定分块下 DFlash 草稿缓存无关性属于另一个已完成的 [P0-A.5 专项](../iq-prefill-parity/p0-a5.md)。两者应分别验收。

[结构化实测数据](results.json) 包含输出分叉、误差、形状测试、GPU 微基准、专项质量和 GSM8K-200 的逐题配对结果。[独立参考工具](reference_projection.py) 可从原始 Q4IQ 权重与已捕获的 BF16 输入生成 FP64 投影。完整原始探针、实验代码、输入、输出、日志及哈希清单保存在本机 `/mnt/ssassd/evaluations/qwen4-p0b5-20261218-8JfNuxyb/`。先前的只读对照位于 `/mnt/ssassd/evaluations/qwen4-p0b-20261218-EVzYTCxE/`。历史文本原文和完整激活转储留在本地证据包。

2026-12-18 第二阶段已完成并**收缩暂缓**：在第一阶段结论之上，依次完成了 L0 HC-up、L0 GDN QKVZ、GDN recurrence 三个下游算子的 operand 分离与候选验证，又测试了全层 HC 统一（mode 20）、仅 up（mode 22）与仅 mhc（mode 23）分解，并对最优窄候选 mode 8 补跑 HumanEval-164 独立门禁。全部候选均在至少一项独立质量门禁上失败，产品计算路径保持基点实现。数值机制解释见下文第 7 节，候选否决矩阵见第 8 节。可复用的独立参考仍只有单张量投影级；完整整模型统一方案尚未实施，P0-B 保持开放，用户已决定先投入引擎日常使用方面，P0-B 路线暂缓。

## 1. 复现与实验控制

使用 RTX 3080 Ti 12 GB、CUDA 12.8、g++ 13、`-O3 -std=c++17 --use_fast_math -arch=sm_86`；主模型 IQ3_XXS、IQ4_NL PLE、DFlash Q4、INT8 KV、64K resident、128K max、192 MiB 显存预留。模型、PLE、草稿与专家配置文件的 SHA-256 均与历史 P0-B 实验一致。保存基点源码 `src/engine_iq.cu`，SHA-256 为 `ab118f4d04a52e5112a8edd2c55431ece953c93d786054326e06a5a76adc18d0`。

STEP-6553 使用相同历史 token ID。先给模型完整 6552 项历史，贪心生成两项；再将确定的第一项 `430` 拼至历史末尾，完整 Prefill 6553 项，生成两项。ABBA 次序排除两次请求顺序的影响。禁用 Prefix Cache，`nospec`，PF4096/8192 Direct 及 PF4096 RAM 均重现：

- 6552 Prefill + 逐步 Decode 为 `[430,443]`。
- 同样 6553 项历史完整 Prefill 为 `[1503,1396]`。

TEXT-6542 的自由输出长度为 62，前 21 项和固定的 6563 历史一致，第 22 项为 `95085`。完整重算该 6563 历史时直接得到终止符 `248044`。该文本是未完成的用户手册片段，以上只构成同历史数值反例。语义质量使用另行构造的完整聊天、已知正确答案和实际工具调用语法评判。

两档 PF 的实际逐算子 dump 经 `compare.py`、`verify_ref.py` 和 `rowcheck.py` 重新分析。公共输入的 embedding、L0 norm 和后续 PLE 输入逐位一致。L0 attention HC 原始投影首先发生 260/260 元素分叉。两种 PF 的最终行和 Decode 探针均复现此前结果。相关原始文件为 `baseline.run.log`、`reference4096.log`、`reference8192.log`、`independent-fsum.log`、`rowcheck.csv`、`trace4096/` 和 `trace8192/`。

## 2. 首个投影算子的数学解释

生产代码在 `csrc/engine_iq.cu` 的 `forward_target_body` 内通过 `run_hc_down_inj` 调用两条计算路径。当前 `exact_path = (is_verify || B <= 64)` 的 packed Q8_0 例使用 `k_s8tc_packed_16r_sk8x4_part<GGML_TYPE_Q8_0,BT>` 的 INT8 Tensor Core split-K 和 `k_hc_down_silu_q8_inj_sk8`；`BT` 随 B（≤8、≤16、其余）取 1、2、4。大 Prefill 调用 `matmul_iq` 反量化权重至 BF16，由 BF16 Tensor Core 乘法累加到 FP32，`N=260` 输出按 264 填充。前 256 项经 `SiLU(x*0.25)` 和 BF16 舍入作为低秩 HC 输入，最后 4 项经 `2*sigmoid(x*0.25)` 形成四路注入权重。两路误差通过后续混合、注意力、MoE 及残差传播，可能改变路由和最终 argmax。

给定捕获的 BF16 输入向量 `x`，独立数学参考使用文件中存储的 260×8192 Q8_0 权重。每块 32 个 signed int8 乘同一个 FP16 scale；在 FP64 中形成权重数值 `W`，计算 `y = W*x`。同时单独计算 `BF16(W)*x`（大 Prefill 的 operand 模型）以及 `W*Q8(x)`（旧 Decode 的 operand 模型，使用实际 GPU Q8 scale/int 数据）。三个参考共用同一输入、同一量化权重，避免混入主干模型量化误差或不同历史导致的输入变化。

在 STEP-6553 上，FP64 NumPy 与独立 `math.fsum` 的最大绝对差为 0。实际 Prefill、Decode 对原始权重参考的相对 L2 误差分别为 `1.730012e-4`、`9.923687e-4`。与各自数学 operand 模型相比，误差分别为 `6.341084e-6`、`3.671429e-8`；Q8 激活向量相对 L2 误差为 `1.005817e-2`。由此分离 BF16 权重舍入、Q8 激活量化和实际累加误差。公共 Prefill 963 个采样位置（962 个不同 ID）均比旧 CPU Q8 激活模拟更接近 FP64 原始权重参考。这个比较限于本张量和所测输入。

原始权重张量来自 Q4IQ 绝对偏移 `1485381952`、长度 `2263040` 字节，SHA-256 `c3d30a71fa52eb5191852190bfd4b3ab91c983c4fbc565c5639ecf2e0e8584eb`。独立读取文件目录和 block 格式，避免以 GPU repack/dequant 输出作为唯一参考。

## 3. 真实 GPU 候选及单变量比较

`candidate.py` 从基点源码生成候选实验二进制。添加 `k_p0b5_q8_bf16_hc<ROUND_WEIGHT>`，每个 CTA 计算一个 token 的一个权重行。读取现有 packed 16 行 Q8_0 tile 的原始 scale/int8，乘以同一未二次量化的 BF16 `d_normed`，使用 FP32 FMA 及固定两级 warp reduction，不复制整份反量化权重。可选 `ROUND_WEIGHT` 只额外将权重舍入至 BF16，用于区分权重舍入影响。`P0B5_VARIANT` 是研究二进制的实验选择；限定 L0 attention HC、260×8192、packed Q8_0 本张量。

四项注入模式保持旧路径前 256 项、原先的 Q8 激活和 INT8 split-K，仅覆盖最后四路经过 sigmoid 后的值。全 260 项模式重算全部 raw 输出，复用现有 `k_hc_down_silu_q8_inj` 后处理。模式 5、6 进一步让大 Prefill 也用相同精算路径（`candidate_both.py`）。七个变体的结果如下，raw 误差均使用 STEP-6553 的 Decode 投影计算：

| 模式 | 实验范围 | 6552→两项 | 6553→两项 | TEXT-6542 自由输出 / 固定历史比较 |
|---:|---|---|---|---|
| 0 | 基点 | 430,443 | 1503,1396 | 62 项 / 下一项不同 |
| 1 | Decode 原始权重，4 注入 | 430,1503 | 1503,1396 | 22 项 / 同历史终止 |
| 2 | Decode 原始权重，全 260 | 430,1503 | 1503,1396 | 22 项 / 同历史终止 |
| 3 | Decode BF16 舍入权重，4 注入 | 430,279 | 1503,1396 | 45 项 / 前 21 项已分叉 |
| 4 | Decode BF16 舍入权重，全 260 | 430,443 | 1503,1396 | 22 项 / 同历史终止 |
| 5 | 两侧原始权重，全 260 | 430,1503 | 1503,1396 | 63 项 / 前 21 项已分叉 |
| 6 | 两侧原始权重，4 注入 | 430,1503 | 1503,1396 | 76 项 / 前 21 项已分叉 |

`candidate-probe` 和 `candidate-both-probe` 保存真实 GPU 输入、8 组旧 split-K partials、raw 精算结果、HC 下投影/注入及完整 248320 项 logits。请求重复的 norm、raw、logits 等逐位相同。`analyze_variants.py` 独立重建旧 8 组 partials 的固定归约，使用 FP64 参考评估新算子，并直接从实际 logits 验证两个路径输出的 argmax。未替换 logit 或硬编码选词。

| 模式 | 全260相对L2 | 注入4相对L2 | 同历史完整 logits 相对L2（Decode 对 Prefill） |
|---:|---:|---:|---:|
| 0 | 9.924e-4 | 6.475e-4 | 0.14440 |
| 1 | 9.701e-4 | 6.746e-8 | 0.11902 |
| 2 | 6.018e-8 | 6.746e-8 | 0.10800 |
| 3 | 9.702e-4 | 4.975e-5 | 0.13333 |
| 4 | 1.737e-4 | 4.975e-5 | 0.13484 |
| 5 | 6.018e-8 | 6.746e-8 | 0.08504 |
| 6 | 前256沿用旧计算 | 6.746e-8 | 0.11993 |

表中的全 260 raw 误差在模式 3、4 是相对 BF16 舍入权重参考计算；模式 0、1、2、5、6 是相对原始存储权重参考。模式 3、4 还需另看文中它们相对原始权重参考的注入误差。

模式 3 和 4 单独展示了将旧 Decode 激活改为 BF16、权重采用大 Prefill 的 BF16 舍入数学模型后产生的不同选词。局部参考精度提高无法指定全模型正确输出。模式 5 的 STEP 探针实测 Prefill 和 Decode 的公共 norm、全 260 项 raw projection 均逐位一致；模式 6 对四注入也是逐位一致，但其他 256 项仍沿用不同路径。即使如此，全词表 logits 仍有明显误差。不同变体 TEXT 自由生成中前 21 项已变化时，第 22 项不得和固定 6563 的输出配对作结论。

额外的 `analyze_residual.py` 独立重算各模式的 SiLU/BF16 和四注入 sigmoid。对实际 raw projection 的数学后处理参考，模式0至4 的256项 BF16 输出全一致，注入相对误差最大 `1.011e-7`。对原始权重数学参考的后处理结果，模式0 的256项相对误差 `5.074e-3`、四注入 `1.151e-3`；模式2 分别为 0 和 `7.358e-8`。这排除了后处理本身作为首个投影分叉的主要误差来源。

进一步以 `residual-probe` 追踪模式 5，实际公共历史的256项 BF16 SiLU 输出和四项 FP32 注入仍逐位一致。下一次 HC up/mix 输出发生分叉，2048 项 BF16 输出中有 672 项不同，相对 L2 为 `0.012393`。L0.ahc.up 为独立读取的 Q8_0 8192×256 张量（SHA-256 `d3dcf74086373fed1babfb2eb57f754fb9ead85a2886f424db666e77c1a5fa7a`）。Decode 的 `k_hc_up_mix_q8_fused` 量化相同256项激活（实际 Q8 相对误差 `0.010243`），INT8 点积后将 up 投影舍入为 BF16，再做四路 sigmoid 加权及平均。大 Prefill 中 `matmul_iq(..., out_f32=false)` 对此 K=256 的 packed 权重走 FP16 反量化、FP16 激活和 `CUBLAS_COMPUTE_16F` 路径，FP16 输出转 BF16，再 `k_hc_mix_finalize_q8` 执行混合。相对于理想 FP64 权重点积后舍入 BF16、独立 sigmoid 混合参考，Decode/PF 的混合输出相对误差分别为 `0.0127705`/`0.000955595`。使用 Decode 实际 Q8 operands 的 FP64 up 投影及 BF16 舍入、Prefill 实际 BF16 up 输出各自重建混合，两条路径均与真实 GPU mix 的2048项输出逐位一致。Prefill 实际 BF16 up 对“FP16 operands 完成 FP64 点积后直接舍入 BF16”的参考相对误差为 `0.00173333`；该差值包含实际 FP16 算术误差与生产路径的 FP16 输出舍入。此处尚未直接采集 Decode fused up 中间输出，不能进一步分离其局部累加误差。原始文件 `resid0/`、`resid5/`、`residual-analysis.json`，同历史请求重复采集逐位一致。

## 4. 批量形状、独立算子参考和量化控制

GPU 微实验使用 STEP 的实际 norm 加固定随机种子选中的 127 个不同 token 的真实 norm，共 128 行。使用原始 Q8_0 权重，通过 production repack 得到 packed tiles，执行旧 split-K 和 GPU 精算候选。四个组合（4/260 行、原始/BF16 舍入权重）分别比较 B=1 与 B=8/16/32/64/128，每组 640 对行全部逐位一致，合计 2560/2560 对。精算四项亦与全 260 的对应末四项一致。真实 reference 结果为：

- 直接计算原始权重的四注入，128 行中位相对 L2 由 `4.152374e-4` 降至 `5.174573e-8`，最大由 `3.237685e-3` 降至 `1.336138e-7`。128/128 行更接近参考。
- 直接计算原始权重的全 260 项，中位由 `1.069726e-3` 降至 `6.028421e-8`，最大由 `4.061115e-3` 降至 `9.492792e-8`。128/128 行更接近参考。
- 仅 BF16 舍入权重的四项范围内，124/128 行更接近原始权重参考。全 260 项为 128/128。该残余误差来自权重舍入；与舍入权重 operand model 对照，GPU 算术误差仍低于 `6e-8`。
- 使用实际 GPU 采集的 Q8 operands 独立计算旧路径，跨 33280 个输出的相对 L2 为 `4.244497e-8`，证明旧 split-K 的主要误差来自 operand 量化。

CPU 初次模拟的 32768 块 Q8 激活 `d` 字节全部相同，但 225 个整数相差 1，217 个 `s` 字段不同，全部整数差均为 1，且发生在半整数附近。用相同 `quant.cu` 调用生产 `k_quantize_bf16_to_q8_1`，仅改变编译的 `--use_fast_math` 与 `--prec-div=true`，得到下面的单变量结果：

- `--use_fast_math` 与微实验中的 Q8 GPU 输出逐字节一致，CPU 对比仍有 225/217 差异。
- `--prec-div=true` 构建的 `d`、`s`、整数与 CPU 模拟全相同。

所以扩大采样后必须使用实际 GPU Q8 bytes 才能构造原路径 operand reference；STEP 单行 CPU 量化恰好逐位一致不代表一般情形。此实验只改变诊断构建的编译选项，无产品编译参数变更。

CUDA event 微基准（3 次预热、20 次连续 launch，单次样本，非整模型性能实验）测 4 项原始权重的 B=1/8/16/32/64/128 分别为 25.088/25.242/25.190/25.395/28.006/49.510 μs；全 260 项为 27.648/118.835/219.750/423.885/834.099/1659.443 μs。该 kernel 直接重复读取权重，尤其大 B 的全 260 计算不能据此当作已经优化的 Prefill 路线。各 variant 的准确性筛选已失败，因此没有发布级 TTFT/长上下文性能、资源和跨架构验收。

## 5. 质量与门禁

原始权重模式 1、2 先进行 Gate A 快筛，使用 12 个共同输入分别运行 nospec、dflash2、hybrid，配置为 PF4096、RAM、no-prefix-cache，贪心。两模式均 24/24 配对、2638 个 token 与各自 nospec 逐位一致。快筛不能代替完整缓存、长上下文、多架构验收。本机仅以独立 kernel 验证了 B=128 的 shape；不能因此推断大显存设备真实 Verify 接受超过 64 行时的引擎行为。

第一轮完整语义专项复用原冻结 8 个聊天提示（中文/英文档案、重复代码、工具调用、CRT、长数学、完整手册题、生成代码），温度/种子 `(0,42),(.7,7),(.7,42),(.7,20261218)` 共 32 项，另加公开 GSM8K 第 147 项（0-based）贪心，一共 33 项。第二轮双侧精算先做 9 项贪心的筛选。用相同 n-gram、限制、stop IDs、模板和评分逻辑，检查正确答案、服务工具解析、思考闭合、截断和重复。冻结 CRT 判分沿用历史口径，识别最终最小解 436，不能证明附加算式均正确。结果如下：

| 模式 | 基点通过 | 候选通过 | 基点达到限长 | 候选达到限长 | 完全相同输出 |
|---:|---:|---:|---:|---:|---:|
| 1 | 21/33 | 20/33 | 8 | 8 | 19/33 |
| 2 | 21/33 | 18/33 | 8 | 10 | 20/33 |
| 5 | 6/9 | 5/9 | 2 | 3 | 3/9 |
| 6 | 6/9 | 5/9 | 2 | 2 | 3/9 |

模式 1 的退步集中在第 147 题。模式 2 额外使 CRT 的贪心和 `.7,42` 两个原通过样本到达 512 项上限。模式 5 改善完整手册题，但 CRT 截断和第 147 题退步；模式 6 改善手册题，但英文档案和第 147 题退步。在四个原始权重候选中，第 147 题均由正确的 `75` 变为 `15`。这是一道有独立标准答案的数学题，候选遗漏仍未返回的蜜蜂数量。所有完整生成及判分记录保存在 `quality-*` 和 `quality-summary.json` 中。

为考察单题现象是否被大样本掩盖，使用 `tools/eval_accuracy.py` 的 GSM8K 前 200 题再评五个构建，PF8192、4 cache slots、RAM、DFlash2 greedy，限512。基点与之前 P0-A.5 得到相同的 195/200 和 24107 token。每个构建均独立保存实际 200 个序列及答案。结果按同一题目与基点配对如下，题号从 0 开始：

| 模式 | 正确数 | 与基点完全同序列 | 原正确→错误 | 原错误→正确 |
|---:|---:|---:|---|---|
| 0 | 195/200 | 200/200 | 无 | 无 |
| 1 | 193/200 | 107/200 | 111,147 | 无 |
| 2 | 196/200 | 104/200 | 147 | 30,163 |
| 5 | 193/200 | 82/200 | 93,111,125,147 | 12,30 |
| 6 | 194/200 | 77/200 | 37,111,147 | 12,87 |

模式 2 取得了一个样本的净增益，但第 147 题真实退化与专项的两次新增截断都存在。按本轮质量准则，四个原始权重候选均未通过，两个 BF16 舍入候选在 STEP 首轮筛选中也未达到目标。完整 GSM 测试每构建仅一次，由于回答不同而产生不同的实际生成长度、接受批次和负载，日志中 avg_tps 不作为性能改善结论。工具针对单配置报告的 `exact_vs_ref=200/200` 是自身对照，表中跨构建完全同序列来自独立 token 数组比较。

## 6. 可复用独立参考与验收边界

`reference_projection.py` 只读取 Q4IQ v1 file directory 和原始张量字节。支持 F32、F16、Q4_0、Q8_0、BF16，其他格式明确报错，输入必须是完整 little-endian BF16 行。对输入和权重记录 SHA-256、形状和类型，计算原始存储权重及 BF16 舍入权重两个 FP64 结果。单输入行用 `math.fsum` 重算所有输出。多行默认使用 FP64 矩阵乘法；需要逐行独立重算时可传入一行文件。输出为新建 NPZ，包含 `reference`、`rounded_weight_reference`、`metadata`，旧输出路径存在时拒绝覆盖。若 BF16 舍入或输入包含非有限值会报错；当参考向量的 L2 范数为 0，`error()` 的 `relative_l2` 返回 `None`，但绝对 RMSE 和最大绝对误差仍可用。自测覆盖五种 block 解析、FP64 dot、BF16 ties-to-even 和截断块。Python 环境仅此离线工具需要 NumPy，生产服务及安装器的依赖无变化。

```bash
python3 benchmarks/iq-p0b5/reference_projection.py --self-test
python3 benchmarks/iq-p0b5/reference_projection.py \
  --model models/iq3_xxs/qwen4_iq.q4iq \
  --tensor L0.ahc.down_inj \
  --input /path/to/captured.norm.bf16 \
  --output /path/to/new-reference.npz
```

`--input` 是实际算子输入而非 token 文件。`project()` 和 `error()` 可供后续探针直接复用。这个参考刻画的是已存储权重与已捕获 BF16 输入的独立投影数值。完整高精度主模型仍需覆盖更广泛的张量格式、RMSNorm/HC、路由、attention/软最大值、GDN、KV 量化、MoE 和输出层。不能把单张量 FP64 参考当作完整未量化 BF16 模型的 logits 真值。

## 7. 第二阶段：HC-up、QKVZ 与 GDN recurrence 的残余分叉

第一阶段模式 5 已使 L0 HC-down 的 raw 投影在两路径逐位一致，但完整 logits 仍不一致。沿同一前缀继续追踪，依次定位三个残余分叉，且每一步都用独立 FP64 参考与实际 GPU operands 分离。

### 7.1 L0 HC-up/mix

用只读诊断复现 `k_hc_up_mix_q8_fused` 并保存其 BF16 up 输出（`up5.cu`）：Decode up 对实际 GPU Q8 operands 的 FP64 模型误差为 0，说明其全部误差来自 256 项激活的 Q8 量化（相对误差 0.010243）；Prefill up 对原始权重参考为 0.00192559。模式 7（仅 Decode 精确 up）使 step up/mix 对原始参考误差为 0、mix 差异由 672 降至 76/2048；模式 8（两侧精确 up，全 260 HC-down）使 step 与 full 的 norm、raw down(260)、BF16 down(256)、inj(4)、raw up(8192)、BF16 up(8192)、mixed(2048) 全部逐位一致，且 TEXT-6542 自由生成与固定历史下一项同为 95085。完整 logits 相对 L2 仍为 0.073894，argmax 同为 1503。原始文件 `up5-analysis.json`、`up-analysis.json`、`rup8-c/`。

### 7.2 L0 GDN QKVZ（Q4_K）

`L0.gdn.qkvz` 为 Q4_K 的 12288×2048 张量。新增独立 Q4_K 解码器（按 `ggml_iq_common.cuh` 的 `dequant256_warp32_to_half` 索引，元素值为 `d*(sc*q) - dmin*m`），并用 production dequantizer 对整张表逐元素验证一致（max diff 0）。在 mode 8 的共同 mixed 输入上：Q8_1 激活相对误差 0.008389；Decode（packed INT8）对原始参考 0.003275、对实际 Q8 operand 模型 0.001176；Prefill（FP16 TC）对原始参考 0.002055、对 FP16 operand 模型 0.001256。原始原始权重×BF16 微内核的 BF16 输出与 FP64 参考完全一致，B=1 计时 0.2783 ms/次（仅微内核）。模式 9（仅 Decode 精确 QKVZ）与模式 10（两侧精确 QKVZ）均使对应路径 QKVZ 与 FP64 参考 0 差异（mode 10 两路径逐位一致）。捕获注意：full 路径为 FP16 deferred 存储，必须在 matmul 后、conv 写入前捕获并按 FP16 读取；此前在 conv 后捕获的数据作废。原始文件 `qkvz2-analysis.json`、`qkvzmicro-analysis.json`、`qkvz-candidates-analysis.json`、`qq8/qq9/qq10/`。

### 7.3 GDN recurrence 与 WY 中间舍入

逐层探针显示 mode 10 的 layer1 入口 hyper 首次分叉（5801/8192 项）。L0 内部细化（修正行距捕获错误后）显示：post-conv QKVZ 两路径仍 0 差异，但 GDN core 在 WY 路径与顺序路径间分叉。顺序路径 `k_gdn_recurrence_iq` 在 FP32 中做 q/k L2 归一化与状态更新；WY Prefill 路径 `k_pf_gdn_wy_prep_iq` 先将归一化 q/k 舍入 BF16，再经 BF16 MMA 做块内三角求解与状态更新。独立回放证明顺序 recurrence kernel 本身与 launch 长度无关（2457 单 launch 与 2456+B=1 两 launch 的 core 4096/4096 逐位一致），且回放 step core 与引擎 step core 相对差 4.4e-7。模式 11（mode 10 + 仅 L0 Prefill 禁用 WY 改顺序 recurrence）使 core（1/4096 差异）与 coregated（1/4096 差异）两路径对齐。mode 12（全部 GDN 层顺序 recurrence）改变了完整 STEP 输出（[279,4087]），说明 WY 与顺序路径在全模型尺度上不等价。原始文件 `now11-f3/`、`seq11/`、`rec-core-*.bf16`。

## 8. 第二阶段候选与质量否决矩阵

所有候选均在实验目录生成，未进入产品源码。质量门禁包括：9 项冻结聊天贪心、33 项全套（8 题×4 采样组合+GSM147）、GSM8K-200 逐题配对、HumanEval-164 逐题配对、Gate A 快筛（12 输入×3 模式）。

| 模式 | 变更范围 | 9 项贪心 | 33 项全套 | GSM-200 | HumanEval-164 | 结论 |
|---:|---|---:|---:|---:|---:|---|
| 8 | L0 HC-down 全260 + HC-up，两侧 | 7/9 | 24/33 | 197，零错误退步 | 148（退步75,101,102,129；改善62,160） | 否决 |
| 9 | mode8 + 仅Decode精确QKVZ | 6/9 | 21/33 | 195（111退步） | 未跑 | 否决 |
| 10 | mode8 + 两侧精确QKVZ | 5/9 | 15/33 | 195（111,144退步） | 未跑 | 否决 |
| 11 | mode10 + L0顺序recurrence | 3/9 | 18/33 | GSM147错误 | 未跑 | 否决 |
| 20 | 全40层 HC-down+up 两侧精确 | 4/9 | 未跑 | 未跑 | 未跑 | 否决 |
| 22 | 仅L0 HC-up 两侧精确 | 4/9 | 未跑 | 未跑 | 未跑 | 否决 |
| 23 | 仅L0 mhc down+up 两侧精确 | 6/9 | 未跑 | 未跑 | 未跑 | 否决 |

加上第一阶段已否决的 mode 1/2（仅 Decode 精确 HC-down）、5/6（仅 HC-down 双侧）、7（仅 Decode 精确 HC-up），没有任何候选通过全部独立质量门禁。共同模式是：数值上更接近存储权重数学值的局部改动，在整模型生成中随机产生退步（archive_en 错误、CRT 截断、GSM147 错误、HumanEval 退步），而退步任务在不同候选之间不重合。这表明模型行为是对现有混合精度路径整体校准的，逐算子局部精确化不单调改善质量。

## 9. 收缩结论与后续边界

- 已确立：HC-down、HC-up、QKVZ 的 operand 分离与 FP64 参考；WY 的 BF16 中间舍入是 GDN core 分叉主因；顺序 recurrence 的 launch 无关性；Q4_K 独立解码与 GPU dequant 逐元素一致；全部候选的质量门禁结果。
- 未证明：全模型所有投影同时统一到同一 operand 模型后的生成质量。该方向需要整模型独立参考与全部投影路径重写（含 Prefill 侧 BF16-TC 级快内核），成本大且成功概率无法由现有证据推断。
- 用户决定：P0-B 路线先投入到第二阶段为止，暂缓继续深入，优先引擎日常使用方面。本轮不合入任何候选计算路径，`dev` 产品代码保持基点实现。
- 未来若重启，应先建立覆盖 HC/GDN/QSA/MoE 的整模型 FP64 参考并做小规模质量方向验证，再谈 kernel 实现；不得跳过独立质量门禁直接合入局部精确化。原始证据包见 `/mnt/ssassd/evaluations/qwen4-p0b5-20261218-8JfNuxyb/manifest.json`（2505 个文件），仓库内结构化数据见 [results.json](results.json) 的 `stage2` 字段。
