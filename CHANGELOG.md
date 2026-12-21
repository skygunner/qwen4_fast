# FastCache 更新记录 / Changelog

## 交叉核对整改 · 2026-12-21

两份独立审计交叉核对、剔除误判后批准的整改（`dabd71d`、`848a42a`、`2095628`、`e26da70`）。沿用现有权重与启动参数；IQ 引擎需重新构建。

- **验收可信度**。对拍验证要求每个 arm 的统计行与声明 token 数，裸 token 流不再单独通过；native HumanEval/GSM8K 与 LCB 统一按正常结束计分，截断单独记录；性能收据拒绝"只有 usage、无正文"的流；子进程退出码与输出结构纳入校验；KLD 拒绝自比；冻结语料 manifest 必须覆盖 build 与每个请求。
- **信任边界**。工具调用拒绝不平衡/嵌套参数标记与无法解析的容器型参数；视频拒绝 ffconcat/HLS 等引用外部文件的 playlist 并在私有目录解码；Content-Length 短读拒帧；图片在解码前按头尺寸拒绝炸弹输入；HF 下载跨域重定向剥离 Authorization；TOML inline 冲突拒绝合并；非回环监听的 daemon 停服/状态校验携带密钥；Q4B 打包原子发布。
- **内存安全**。mmproj 解析加边界/深度/extent 校验（损坏文件优雅失败而非崩溃）；Blackwell PLE safetensors 逐 shard 校验索引/唯一性/尺寸/文件范围；IQ PLE head 范围用溢出安全算术。
- **实机验收**。RTX 3080 Ti（sm_86，250 W）：Gate A nospec vs dflash2/hybrid 全 board prompt 0-DIFF，gpu 档六项 PASS，Gate B HumanEval 150/164、GSM8K 189/200（与严格基线一致）。证据见 [benchmarks/audit-crosscheck-20261221/](benchmarks/audit-crosscheck-20261221/SUMMARY.md)。Blackwell sm_120a 的 QSA/jmeans/PLE 运行时验证仍待相应硬件。

详见[交叉核对最终裁定](docs/audit-crosscheck-final-20261221.md)。

**English.** Post cross-check remediation: parity verification now requires per-arm statistics and declared token counts; formal scoring gates on normal completion; usage-only performance receipts, failed child exits, KLD self-comparison and uncovered corpus manifests are rejected. Tool calls reject unbalanced/nested markers and unparseable container args; video playlists referencing external files are rejected; short Content-Length reads and decompression-bomb images are refused; HF cross-origin redirects strip Authorization; TOML inline conflicts are refused; non-loopback daemon identity probes carry the key; Q4B packing publishes atomically. The mmproj parser and Blackwell PLE shard loader are bounds-checked, and the IQ PLE head range uses overflow-safe arithmetic. Verified on RTX 3080 Ti (sm_86): Gate A 0-DIFF, gpu tier PASS, Gate B 150/164 and 189/200. Blackwell sm_120a runtime validation remains pending.

## Gray M · 2026-12-20 · 预发布

请同时更新 IQ 二进制和同一标签的服务源码。沿用现有权重、tokenizer 和启动参数。保留旧二进制与 Gray L 源码即可回退。预发布包请从 Releases 手动下载，按平台和 cuBLAS 主版本选择，并校验 `SHA256SUMS.txt`。

### 用户可见的修复

- **上下文尾部**。当剩余空间放不下整块草稿时，IQ 和 Metal 切换到逐 token 解码。旧版 IQ 在只剩两个槽时能提早一个 token 结束。图片请求被拒后，下一轮不会继承先前的图片。
- **工具调用**。Chat、Messages 和 Responses 对不完整或未声明的调用保留原文和停止原因。Responses 修复历史调用、推理项顺序及异常后的请求计数。详见[工具调用契约](docs/tool-call-contract.md)。
- **思考与计时**。循环守卫在输出边界触发时保留已生成 token。回答预留可独立生效。阶段统计区分计时、未计时和注入 token。详见[计量说明](docs/api-usage-timings.md)。
- **诊断与配置**。启动日志不再记录完整命令行。此前使用命令行密钥的用户请检查旧日志的访问权限，必要时轮换密钥。配置更新保留旧备份，拒绝覆盖无法解析的配置。多文件升级失败时尝试回滚。
- **评测与数据**。拒绝空输出、缺失请求和仅前缀匹配。运行生成的 Python 需要 Linux Bubblewrap，详见[隔离要求](docs/SAFETY.md)。GGUF 打包会校验输入并在成功后原子替换。训练会先保存初始候选，训练输出目录需为空或尚未创建。Web 基准保留既有实测记录，区分采样与贪心结果。

CUDA 的惩罚和过滤仍在[原始 Top-64](docs/sampling.md)内进行。Metal 仅支持贪心。图片输入使用 Chat Completions。

[候选构建的验收记录](benchmarks/gray-m/checks.txt) · [复跑说明](tests/REGRESSION.md)

### English

Upgrade the IQ binary and server source together. Gray M finishes short speculative tails one token at a time, keeps malformed tool calls as ordered text, and reports missing phase timing explicitly. This release also protects configuration backups, validates GGUF extents before publishing packed weights and isolates generated Python during offline evaluation. The CUDA sampling candidate limit remains 64. See the tagged release for package checksums, platform coverage and rollback steps.

## Gray L · 2026-12-19 · 预发布

**请同时更新 IQ 二进制与同标签的服务代码。** 本版包含 Gray K 之后的引擎正确性修复、上游 12-18 同步与服务的可观测性改进。保留模型权重、tokenizer 与既有启动参数。

### 引擎（CUDA IQ）

- **预填充分块一致性（P0-A / P0-A.5）**：命中与未命中前缀缓存的预填充现在逐 token 一致。统一 4096 行 cuBLAS 投影形状、保留小块尾巴、跨界窗口整块分裂、草稿计算与检查点位置对齐；DFlash 草稿验证不再受草稿自身 K/V 布局影响。PF4096/PF8192 11 组逐流一致、Gate A 256/256 exact，见[回归矩阵](tests/REGRESSION.md)。
- **版本标识**：启动第一行打印 `version: skygunner-<日期>-<提交>-<分支>`；`csrc/` 有未提交改动时追加 `-dirty`，旧式构建打印 `unknown`。本版 Linux 与 Windows 预编译包均带标识。
- 大块预填覆盖全部路由 MoE tile；单 token MoE 数学对齐、草稿候选上界、原生输入校验（非法 token ID 以 400 拒绝）。
- `--iq-model` 直接加载 Qwen4 GGUF trunk（见 `docs/gguf-live.md`），无需先行 `.q4iq` 重排。
- Windows：`--ple-io direct` 经 Win32 mmap 支持（随上游同步）。

### 服务（tools/serve.py）

- **usage/timings 真值**：每请求回报真实缓存命中与引擎耗时，`cached_tokens ⊆ prompt_tokens`；引擎不报时字段缺席而不是 0。文档 [api-usage-timings](docs/api-usage-timings.md)。
- **两阶段计量修正**：思考预算强制闭合后的回复，计数取第一阶段，重预填时间单独以 `reprefill_ms` 报告；缺速率的阶段退出速率分母并打 `[warn] phase_stats_missing`。
- **工具调用契约**：仅当请求声明了同名函数才结构化为 tool call；未声明 tools、函数名不在声明集、解析失败一律按原文透传正文，`finish_reason` 保持 stop，并打计数器与 `[warn]` 行。文档 [tool-call-contract](docs/tool-call-contract.md)。
- **诊断日志镜像**：stdout/stderr 自动镜像到 `./logs/serve-<端口>-<时间戳>.log`，引擎子进程 stderr 以 `[engine-err]` 前缀一并入档；不经启动脚本直接运行也有日志。`--log-file` 改路径，`--no-log-file` 关闭，打开失败仅降级警告。
- `/v1/responses`：接受 `max_tokens` 别名；截断时 `status="incomplete"` 且 `incomplete_details.reason="max_output_tokens"`；reasoning 始终作为 `reasoning` 项输出。
- 采样惩罚精确化（presence/frequency/repetition/min_p）与思考循环守卫；默认 `--thinking-answer-reserve 512` 防止紧凑输出上限下的空回答。
- 请求校验与安全批：共享 JSON/采样/长度校验、限制请求体读取并拒绝非常规 HTTP 帧、本地鉴权豁免仅限回环 Host、`/health` 细节对未认证远程客户端脱敏、Chat UI artifact 预览 CSP 收紧、Anthropic `stop_sequences` 同步/流式立即生效且只计已消耗 token、被拒 POST 关闭连接。
- `qwen4 update` 仅接受平台匹配且 SHA-256 校验通过的下载。

### 包与验证

- Linux 预编译包要求 GLIBC 2.34 / GLIBCXX 3.4.30 及以上，按 cuBLAS 主版本选 cu12 或 cu13。cu13 包保留已知 `k_moe_gu_silu_q8_pf<12>` 8 字节栈例外（默认优化，与 Gray K 相同）。
- Linux 的 [CI](https://github.com/skygunner/qwen4_fast/actions/runs/50498377097) 收集 271 项测试，其中 9 项跳过。Gray K 与 Gray L 在 RTX 3080 Ti 上按 cu12、cu13 分别对照，均为 36/36 条输出逐 token 一致，261454 token 口令检索命中且后续两次复用前缀。Windows 参数冒烟与 cuobjdump 架构检查通过，GPU 推理未实测。

### English

Upgrade both the binary and the tagged server source. The engine now produces token-identical prefill across prefix-cache hits and misses (consistent projection shapes, tails, window splits, draft alignment; DFlash drafting is draft-K/V independent) and prints a `version:` identity line at startup — both Linux and Windows packages are stamped. The server reports per-request usage/timings truth, corrects two-phase accounting (`reprefill_ms`), enforces a tool-call contract (only declared functions are structured; everything else passes through as text with `[warn]` visibility), mirrors all diagnostics — including engine stderr — to `./logs/` by default, and adds `/v1/responses` truncation reporting, the `max_tokens` alias, penalties within the raw Top-64 candidates and a thinking-loop guard, and the 12-18 upstream sync. On Linux, both cu12 and cu13 matched Gray K on 36/36 output streams and retrieved the passkey at 261454 input tokens. Windows GPU inference remains untested.

## Gray K · 2026-12-16 · 预发布

**请同时升级 CUDA IQ 二进制和同标签的服务代码。** Gray I / J 的旧引擎不会自动启用 KV Streaming。保留原模型和配置，检查已有启动命令是否显式关闭了驻留池。

- CUDA IQ 最终使用 INT8 KV 且窗口至少 65536 token 时，默认每层驻留 **65536 token**。更短窗口和其他 KV 格式沿用原路径。显式值优先，使用 `--kv-resident 0` 关闭并重启。
- 256K 窗口需要约 2.66 GiB 额外锁页主存。64K 窗口的默认池覆盖整个窗口，暂存和元数据预计多用 71.75 MiB 显存。可比较 0、16384 和默认值。[升级与回退](docs/kv-gray-i.md) · [本版验证记录](benchmarks/kv-gray-k/checks.txt)

- 长前缀命中后追加 9–64 个 token 时，符合条件的 INT8 KV Streaming 请求按需读取稀疏页，减少首批等待。要求至少复用 32768 个 token、每层驻留至少 16384 个 token。启动日志会显示预计净显存节省量，池过大时告警。[测试数据与适用范围](benchmarks/iq-post-gray-j/README.md)
- 使用当前源码构建 IQ 引擎。自动启动 CUDA IQ 时可直接向 `tools/serve.py` 传 `--kv int8 --kv-resident 16384`。自定义引擎仍将这两个参数写在 `--engine-cmd` 引号内。旧的 `--kv-stream` 和 `--kv-stream-slots` 会明确报错。
- `qwen4 update` 默认只检查本 fork 的稳定版，要求平台匹配和 SHA-256 校验。灰度版从 [Releases](https://github.com/skygunner/qwen4_fast/releases) 手动安装。
- Chat Completions 的同步和流式请求在可见正文命中停止串时结束，保留此前的工具调用，丢弃后续调用。CPU 与 CUDA 视觉编码修正了放大网格时的顶部和左侧位置插值。
- 启动脚本继续使用 4 个前缀槽和 16384 思考预算。非整块思考续算仍在实验中。K8V4 尚未启用。

**English.** Upgrade both the IQ binary and server. INT8 CUDA IQ now defaults to a 65,536-token resident pool per layer for windows of at least 65,536 tokens. Pass `--kv-resident 0` to disable it. Check pinned host memory and expert residency before increasing context. The non-aligned thinking continuation experiment remains separate.

## Gray J · 2026-12-16 · 预发布

**已有 Gray I 的用户请更新启动脚本和服务代码。** 本版继续使用 Gray I 的 CUDA IQ 引擎，两个预编译包中的可执行文件分别与上版逐字节相同。保留已有模型、兼容的引擎和个人配置，使用本标签的源码启动。只替换二进制不会更新脚本和停止命令。

### 启动脚本

[64K 简版](run-iq3-xxs-gsq-rco-64k-pf4096.sh) 和 [128K 简版](run-iq3-xxs-gsq-rco-128k-pf4096.sh) 现在会复用已处理的前缀。此前这两个脚本在思考转正文时可能重读整个输入。其余八个脚本此前已使用四槽。

| 参数 | 根目录 10 个 IQ 脚本 | 直接启动服务或引擎 |
|---|---|---|
| 引擎 `--prefix-cache-slots` | 4，配合 DFlash2 约需 292 MiB 锁页主存 | 0，默认关闭 |
| 服务 `--thinking-budget` | 保持 16384 | 0，默认不单独限制思考 |
| 引擎 `--kv-resident` | 0，按需开启 INT8 KV Streaming | 0，默认关闭 |

在 RTX 3080 Ti 12 GB 上，两个简版配置的[四槽与零槽对照](benchmarks/kv-gray-j/launch.csv)如下。时间包含读入提示和生成，计至最后一批输出。

| 窗口与输入 | 首次请求，零槽 → 四槽 | 重复请求，零槽 → 四槽 |
|---|---:|---:|
| 64K，61268 token | 23.85 → 13.23 s | 23.87 → 2.49 s |
| 128K，65364 token | 25.46 → 14.10 s | 25.48 → 2.52 s |

使用 Gray I cu12 引擎、IQ3_XXS、IQ4_NL RAM、INT8、4096 分块、hybrid 贪心、预算 16384、输出上限 256，KV Streaming 关闭。每种配置预热后各跑一对相同输入，调用 ServerContext，不计 HTTP。每个窗口下四次输出的 256 个 token 哈希相同。收益来自省去重复预填。已用四槽的用户无需再次添加参数。非整块输入仍可能在思考结束后停顿。

### Linux 服务管理

显式运行 `qwen4 stop --port 8080` 可停止从同一份源码手动启动的服务，包括使用 `python -u` 或通过管道记录日志的启动方式。端口可替换。需要 Linux pidfd 支持，服务须能从本机访问。程序核对用户、脚本和监听端口，只向已核验的服务进程发送信号。升级时若仍在使用旧版 qwen4 命令，请从当前源码目录运行 `python3 tools/scaffold.py stop --port 8080`。

### KV Streaming 与回退

- KV Streaming 延续自 [Gray I](https://github.com/skygunner/qwen4_fast/releases/tag/261215-b7dbdfc)。需要腾出显存给专家时，在 `--engine-cmd` 引号内使用 `--kv int8 --kv-resident 16384`。启动日志应出现 `--kv-resident ON`。不要用服务端的 `--kv-stream` 代替。
- 驻留池不改变上下文上限。256K 窗口额外需要约 2.66 GiB 锁页主存，长输入首字可能更慢。参考[灰度指南](docs/kv-gray-i.md)和[原始测量](benchmarks/kv-gray-i/README.md)。
- 恢复原简版行为时，把 `--prefix-cache-slots 4` 改成 `--prefix-cache-slots 0` 并重启。关闭 KV Streaming 时移除 `--kv-resident` 或设为 0。需要完整回退时恢复原标签的源码和脚本。
- 本版不含实验性思考续算或 K8V4。预编译包面向 Linux x86_64、sm_86，按 cuBLAS 主版本选择 cu12 或 cu13。动态依赖最低符号版本为 GLIBC 2.34、GLIBCXX 3.4.30、CXXABI 1.3.13。Deepin 25 尚未实机验证。

### English

Gray J updates the two basic 64K and 128K IQ launchers to use four prefix slots. All ten launchers retain a 16,384-token thinking budget. Direct engine and server defaults are unchanged. Linux users can explicitly stop a verified manual server with `qwen4 stop --port 8080`, including servers launched with `python -u`.

Update the tagged **source and launch scripts**. Gray I users can keep their binaries. INT8 KV streaming remains opt-in via `--kv-resident 16384` inside the engine command. Check for `--kv-resident ON` at startup. See the [testing guide](docs/kv-gray-i.md) for memory costs and rollback.
