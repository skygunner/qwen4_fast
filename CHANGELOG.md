# FastCache 更新记录 / Changelog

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
- Linux：服务单测 271 项通过（`tests/` 237 + thinking-budget 34）；与 Gray K 的逐 token 对照与长上下文口令检索将随 GPU 空闲补录并更新本页。Windows：参数冒烟与 cuobjdump 架构/资源审计通过，GPU 推理未实测（构建机为 AMD 显卡）。

### English

Upgrade both the binary and the tagged server source. The engine now produces token-identical prefill across prefix-cache hits and misses (consistent projection shapes, tails, window splits, draft alignment; DFlash drafting is draft-K/V independent) and prints a `version:` identity line at startup — both Linux and Windows packages are stamped. The server reports per-request usage/timings truth, corrects two-phase accounting (`reprefill_ms`), enforces a tool-call contract (only declared functions are structured; everything else passes through as text with `[warn]` visibility), mirrors all diagnostics — including engine stderr — to `./logs/` by default, and adds `/v1/responses` truncation reporting, the `max_tokens` alias, exact sampling penalties with a thinking-loop guard, and the 12-18 upstream sync. Linux GPU parity against Gray K and long-context checks will be recorded once the GPU is free; Windows GPU inference remains untested (AMD build host).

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
