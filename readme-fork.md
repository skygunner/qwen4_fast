# qwen4_fast FastCache

这是 [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) 的社区分支，面向在本地运行 Qwen4-35B-A3B 的用户。本文以 Linux、NVIDIA 显卡和 IQ3_XXS 为例。CUDA IQ 引擎负责推理，Python 服务提供网页聊天、OpenAI 兼容接口和 Anthropic Messages 接口，可供编程助手调用。服务启动后看到 `=== qwen4_fast fastcache ready ===`，就能确认用的是本分支的服务程序。

已有原版 GGUF 的用户可参考 [CUDA IQ 直接加载指南](docs/gguf-live.md)，省去主干 Q4IQ 转换。

## Gray M 灰度测试

[Gray M](CHANGELOG.md) 修复投机解码在上下文尾端提前结束、截断工具调用、守卫中断后的计量和日志记录完整启动命令等问题。请同时更新 IQ 引擎与同一标签的服务代码，保留现有模型及 tokenizer。根目录的 IQ 示例沿用 4 个前缀槽和 16384 思考预算。

升级前保留旧二进制和服务源码。根据本机 cuBLAS 主版本选择 cu12 或 cu13，校验发布页的 `SHA256SUMS.txt` 和包内 `binary.sha256`。更新后核对首行版本、`/health` 和 `/v1/telemetry`。若需回退，恢复两者并按旧参数重新启动。详见[本轮验收](benchmarks/gray-m/checks.txt)。

CUDA IQ 的 INT8 窗口达到 65536 token 时，KV Streaming 默认每层在显存中驻留 65536 token，主存保存完整历史。长窗口可为专家腾出显存，恰好 64K 时反而增加开销。用 `--kv-resident 0` 关闭并重启。见[验证和回退步骤](docs/kv-gray-i.md)与[本版验证](benchmarks/kv-gray-k/checks.txt)。

## 交叉核对整改（2026-12-21）

在 Gray M 之后，两份独立审计交叉核对、剔除误判后又做了一轮整改（见 [CHANGELOG](CHANGELOG.md) 与[最终裁定](docs/audit-crosscheck-final-20261221.md)）：验收与评分要求完整结束状态、性能收据拒绝无正文流；工具调用拒绝不平衡/嵌套标记与坏容器参数；视频拒绝引用外部文件的 playlist；HF 下载跨域重定向剥离凭据；mmproj 与 Blackwell PLE 加载加边界校验；IQ PLE 范围用溢出安全算术。RTX 3080 Ti（sm_86）实机 Gate A 0-DIFF、gpu 档 PASS、Gate B 150/164 与 189/200 与基线一致。Blackwell sm_120a 的数值项仍待相应硬件。IQ 引擎需重新构建。

## 本分支改进了什么

编程助手每轮常会重发系统提示、代码和工具调用记录。FastCache 在已有预填充分块边界保存状态，下次从最长匹配点继续。例如分块为 4096，重复提交 8950 个 token 时，可复用 8192 个，只需重新处理 758 个。纯文本输入恰好占满一块或多块时，至少两个槽位还会保存末尾，供后续追加复用。原样重复仍要重算最后一块以获得下一个 token。多个槽位共用当前会话的 KV，切换话题可能使旧记录失效。

PLE 是模型用到的 n-gram 查找表。本分支支持 IQ4_NL、Q8_0 和 BF16 表，可常驻内存，也可在 Linux 上按需直读。直读模式会缓存常用行，并在计算当前块时预取下一块。短提示也能命中行缓存。另有专家调度和 sm_86 的 INT8 QSA 预填充优化，满足条件时自动生效。

此前版本修复了图像或视频后纯文本的位置偏移、Top-64 并列分数的同步问题，以及流式停止词和 Responses 工具调用顺序。详见[灰度验收报告](benchmarks/fastcache-sm86-audit/README.md)。从旧版升级时，若引擎源码有变化，请更新 IQ 引擎并重启 Python 服务。

## 与上游的关系

本仓库是上游 [chenwainuo/qwen4_fast](https://github.com/chenwainuo/qwen4_fast) 的 fork。`main` 分支与上游保持一致（同步镜像，不放本地改动）；`dev` 是本分支的开发主线，在其上做审计修复、正确性验证和性能工作。2026-12-18 已把上游截至 `d0e0fcf` 的 28 个提交合并进 `dev`，合并亲测了 Python 单测、双引擎编译、Gate A 投机一致性与 GSM8K/HumanEval 质量门禁。在 `dev` 验证过的通用修复会按分组提交上游 PR，减少两边差异。思考预算续写（B4）相关分支位于私有仓库，不在本文档范围。

## 构建版本标识

引擎二进制启动时第一行会打印自己的构建标识：

```text
version: skygunner-261219-754cbb6-dev
```

格式为 `fork 所有者-构建日期(YYMMDD)-HEAD 短提交-分支`，工作区有未提交改动时再追加 `-dirty`。通过 serve 启动时这一行会显示为 `[engine] version: …`，用来确认正在跑的到底是哪个构建。

只有用 `tools/build_iq.sh` 构建才会打上标识；直接跑 nvcc 而不带 `-DQWEN4_BUILD_VERSION` 的构建会打印 `unknown`，不会谎报成一个提交。

```bash
tools/build_iq.sh              # IQ 引擎 -> ./qwen4_fast_iq
tools/build_iq.sh --blackwell  # Blackwell 引擎 -> ./qwen4_fast
tools/build_iq.sh /tmp/eng     # 自定义输出路径
```

可用 `QWEN4_FORK_OWNER`、`NVCC`、`CCBIN`、`ARCH` 覆盖默认值。版本里的提交号来自构建时的 HEAD，所以应先提交源码再构建，否则需要 `-dirty` 后缀来表达差异。

## 交给你的 Agent 安装配置

把 [install.md](install.md) 交给 Agent，告诉它「请按这份说明安装 FastCache，先确认模型位置、端口和监听地址，再启动并验证」。已有模型可以直接复用。请检出本仓库的 `dev` 分支，并按 [部署机硬件重新构建](install.md#3-按部署机的-cpu-和-gpu-重新构建)。

通用 `main/install.sh` 和 `main/deploy.ps1` 面向上游兼容的稳定安装流程。灰度预发布的 Linux/Windows CUDA 12.8、13.x IQ 包使用各自的资产命名。灰度测试请检出相应发布 tag，核对该发布的 `SHA256SUMS.txt`，按所用 CUDA 运行时和平台选包，再使用同一 tag 的 `tools/serve.py`。启动日志应同时核对引擎版本与服务源码版本。

## 示例与推荐配置

### IQ3 等低比特模型的思考预算

**推荐从 `--thinking-budget 16384` 开始。** 仓库根目录的 `run-*.sh` 已显式设置。直接启动 `tools/serve.py` 时默认值仍是 `0`，表示思考没有单独上限，模型仍可思考。自定义启动命令时，把这个参数放在 `--engine-cmd` 前面。

IQ3 等低比特模型在部分任务中可能反复推敲，耗尽整次生成额度，导致正式回答为空。到达预算时，若模型仍在思考，服务端会尝试关闭一次思考块，用剩余空间继续回答或调用工具。服务还会独立检测思考末尾的精确重复片段，默认启用，可用 `--no-thinking-loop-guard` 关闭。它不能识别所有形式的重复，也不保证回答完整。长思考本身也可能是正常的。

选择 16384 是为了给复杂任务留出推理空间。Swift IQ3_XXS 的一次长代码重构任务在总输出 8192 tokens 时尚未开始回答，最终用 14194 tokens 自然结束。另一道排错题把思考预算压到 2048 后未完成任务。可根据实际任务调整。

- `--max-tokens` 控制思考与回答共用的默认总额度，服务端默认 32768。上下文充足时建议总额度大于思考预算。客户端指定的输出上限及剩余上下文也会限制生成。
- 请求中的 `"thinking_budget": 0` 可单次取消显式思考预算。没有正数预算时，`--thinking-answer-reserve` 仍可预留回答空间，循环守卫仍可触发。两者分别由 `--thinking-answer-reserve 0` 和 `--no-thinking-loop-guard` 关闭。启动日志中的 `Thinking : budget 16,384` 表示默认预算启用，`think_budget_hit=1` 表示本次强制关闭了思考块。
- 根目录的 BF16 脚本从 `QWEN4_GGUF_DIR` 查找 GGUF 模型目录，未设置时使用 `QWEN4_MODELS_DIR` 或 `./models`。可在个人的 `~/.qwen4_fast/bf16.env` 中设置目录和 `export QWEN4_API_KEY`。该文件由 Bash 加载，仅使用自己维护的文件，权限建议为 `600`。不要把密钥写进仓库。

### 启动示例

以 RTX 3080 Ti 12 GB 为例，内存充足时先用 RAM、4096 分块、4 个槽位。内存紧张且模型位于支持 O_DIRECT 的本地 NVMe 时可试 Direct。显存不足先试 64K。以下命令在克隆目录运行，服务默认仅供本机访问。

```bash
QWEN4_PORT=8080 ./run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram.sh
```

脚本默认从 `./.venv` 和 `./models` 加载环境及模型。若已安装在用户主目录，可以直接复用。下面的命令与上例二选一。

```bash
QWEN4_PYTHON="$HOME/.qwen4_fast/venv/bin/python" \
QWEN4_MODELS_DIR="$HOME/.qwen4_fast/models" \
./run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram.sh
```

打开 <http://127.0.0.1:8080/>，客户端 API 地址为 `http://127.0.0.1:8080/v1`。根目录的 10 个 `run-*.sh` 示例均以脚本所在目录为工作目录。下表列出其中 6 个。

| 上下文与分块 | RAM | Direct |
|---|---|---|
| 128K，4096，4 槽 | [运行脚本](run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram.sh) | [运行脚本](run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-direct.sh) |
| 128K，8192，4 槽 | [运行脚本](run-iq3-xxs-gsq-rco-128k-pf8192-ngram-iq4nl-ram.sh) | [运行脚本](run-iq3-xxs-gsq-rco-128k-pf8192-ngram-iq4nl-direct.sh) |
| 简版，4096，4 槽 | [64K](run-iq3-xxs-gsq-rco-64k-pf4096.sh) · [128K](run-iq3-xxs-gsq-rco-128k-pf4096.sh) | — |

### Direct 灰度对比

先用 Direct 示例的默认值。重复读取大型代码库时，可在脚本副本中紧跟 `--ple-io direct` 添加 `--ple-direct-cache 524288`。该设置会增加主机内存占用。行缓存减少磁盘读取，前缀槽减少重复计算，两者可同时使用。比较同一提示的首次和重复请求时，先核对 `reused`，再比较首 token 等待时间。诊断时可临时加 `--debug=true`，采集后关闭。

## API 计量字段（usage / timings）

三个 OpenAI/Anthropic 兼容接口都按各自规范回报本请求的真实缓存命中与引擎耗时：
`usage.prompt_tokens_details.cached_tokens`（`/v1/responses` 用
`input_tokens_details.cached_tokens`，`/v1/messages` 用
`cache_read_input_tokens`），以及 llama.cpp 风格的
`timings.cache_n` / `prompt_n` / `prompt_ms` / `predicted_ms`。
数值是引擎对该请求自己的记账，不含排队时间；引擎不报时报字段缺席（不是填 0）。
详见 [docs/api-usage-timings.md](docs/api-usage-timings.md)。

## 工具调用契约

只有请求声明过的函数名才会被结构化成 tool call；未声明 tools、函数名不在声明集、
解析失败或截断的块按原位置透传进 content，保留实际停止原因，并打计数器与
`[warn]` 行。详见 [docs/tool-call-contract.md](docs/tool-call-contract.md)。

## 常用参数

下表列出程序默认值。脚本会覆盖部分默认值。服务参数写在 `tools/serve.py` 后，IQ 引擎参数放在 `--engine-cmd` 的引号内。

| 参数 | 直接调用服务或引擎的默认值 | 用途与建议 |
|---|---|---|
| 服务 `--host`、`--port` | `127.0.0.1`、`8080` | 脚本用 `QWEN4_HOST`、`QWEN4_PORT` 覆盖。监听 `0.0.0.0` 必须设置 `QWEN4_API_KEY` |
| 服务 `--track`、`--mode` | `auto`、`hybrid` | 示例指定 `iq3_xxs`。可用 `nospec` 对照关闭投机解码的表现 |
| `--kv-resident` | INT8 且 `--max-seq >= 65536` 时为 `65536`，其余为 `0` | 每层 GPU 驻留 token 数，须为 4 的倍数且不超过 `--max-seq`。`0` 关闭，显存紧张可对照 `16384` |
| `--prefix-cache-slots` | 服务端 `-1` 自动选择 | 后端支持时默认 4 槽，显式 `0` 关闭。带 DFlash2 时每槽约占 73 MiB 锁页内存。 |
| `--pf-chunk` | 自动，12 GB 档通常为 4096 | 可指定 4096 或 8192。多轮对话优先试 4096，长输入可对比 8192 |
| `--ple-io` | `ram` | `direct` 减少内存占用，速度受存储影响 |
| `--ple-direct-cache` | Direct 下 262144 行，可选上限 524288 行 | 设为 0 关闭行缓存，与前缀缓存独立。重复长输入工作集较大时可显式设 524288（FIFO 不变）。IQ4_NL 行数据约 36 MiB，不含索引 |
| `--ple-prefetch` | Direct 下开启 | `--no-ple-prefetch` 关闭。单块输入从 512 个 token 起，读取与第 0 层计算重叠。多块输入在下一块超过 64 个 token 时预取 |
| `--debug=true` | `false` | 仅 Direct 输出分阶段命中率、读取量和等待时间，日常关闭 |
| `--max-seq`、`--kv` | `65536`、自动 | 128K 示例使用 `131072` 和 `int8` |
| `--vram-reserve-mb` | `384` | 示例用 `192`，显存余量较少。桌面同时占用显存时可调回 384 |

看日志时，`[prefix-cache] reused` 表示复用的 token 数，`prefilled` 表示本轮实际处理量。Direct 示例还会把日志保存到 `./logs/`。

**日志镜像**　服务将诊断写入 `./logs/serve-<port>-<时间戳>.log`，只记录必要的启动选项，不记录完整命令行。引擎 stderr 带 `[engine-err]` 前缀。`--log-file <路径>` 改路径，`--no-log-file` 或 `--log-file ""` 关闭镜像。外部 `tee` 仍可独立写入。引擎或第三方程序的自有输出可能含敏感信息，请限制日志访问。

**采样与计时**　CUDA 的采样和惩罚只作用于原始分数最高的 64 个 token。`top_k=0` 或大于 64 时仍受此限制。Metal 仅支持贪心。多阶段回复的计时覆盖、守卫触发与 token 计数见 [API 说明](docs/api-usage-timings.md)。

**多模态复用**　建议开启至少两个槽位。首次图片之前有完整的预填充分块时，引擎可以保留一份图前检查点。重复发送同一图片可复用跨图检查点。换图、更改视频帧或视觉位置时，只有变化前的匹配前缀可复用。检查点依赖当前会话仍有效的 KV，无法同时保留任意分叉。

- `[visten] cache_hit` 只表示复用视觉编码结果。视觉缓存最多 12 项，满时淘汰最近最少使用的一项。为逐字节核验像素，缓存会在内存中保留 RGB 输入，直至淘汰或进程退出。
- `[prefix-cache] reused=73728 prefilled=772 reason=hit vis_matched=1` 表示复用部分覆盖了一个图像组。命中且 `vis_matched=0` 表示仅复用了文本。未命中的 `miss-text` 和 `miss-vis` 区分请求类型，`malformed` 表示视觉布局异常，跳过检查点读写。
- `--pf-chunk` 仍决定检查点粒度。较小分块可以缩短未复用尾部，也会改变预填充性能。不要把 `--prefix-cache-slots` 当作分块大小。
- 开关 Prefix Cache 不应改变同一输入的计算结果。`142fe50` 之前，固定分块时切换缓存会间接改变 DFlash 草稿的提交行数、GEMM 累加精度和 Q8 路径选择，导致生成 token 相同但草稿 K/V 不同；现已修复，根因与验证见 [P0-A.5 研发记录](benchmarks/iq-prefill-parity/p0-a5.md)。PF8192 关闭缓存时因此多出最多约 5% 的首 token 延迟，开启缓存无此开销。
- 完整 Prefill 与逐步 Decode 使用的主模型计算精度仍有差异。[P0-B.5 研究](benchmarks/iq-p0b5/README.md) 已复现首个 HC 投影分叉，独立 FP64 参考和实机高精度候选均已验证。候选的专项语义回归阻止了合入，当前逐步与完整重算的全状态等价仍待解决。

[实测与复测方法](benchmarks/iq-vision-prefix-sm86/README.md)

## 可选视觉输入

CUDA IQ 版支持通过聊天网页或 `/v1/chat/completions` 读取图片。先在服务环境安装 Pillow，准备与 Qwen4-35B-A3B 匹配的 `mmproj-F16.gguf`。将以下两行放进启动脚本的 `--engine-cmd` 引号内，确认文件位于模型目录。显存紧张时建议保留第二行，用 CPU 编码图像。省略第二行走 GPU 视觉路径，需要更多可用显存。

```bash
        --mmproj '$iq/mmproj-F16.gguf'
        --vision-cpu
```

不提供 `--mmproj` 时默认只处理文本。用 `GET /health` 检查 `vision` 字段。图片用 `image_url` 的 Base64 data URL，视频还需本机安装 ffmpeg 和 ffprobe。服务只保留最后一条用户消息中的媒体，追问时需要重新附图。相同图像可以复用视觉特征，见 `[visten] cache_hit`。启用前缀缓存后，还可以复用图前文本或包含相同图片的检查点，见 `[prefix-cache] reused` 和 `vis_matched`。

### CPU 视觉的编译和线程数

[测试数据与复现步骤](benchmarks/iq-vision-cpu/README.md)覆盖了自动选择和强制通用两条路径。

`--vision-cpu` 在加载视觉权重时自动选择矩阵乘法路径。x86 上使用支持函数级指令集的 GCC 或 Clang 构建时，支持 AVX2 的机器会显示 `packed avx2`。没有 AVX2 或使用 MSVC 等未启用此内核的工具链时，会显示 `portable`，仍可使用视觉编码。两条路径都按注意力头连续访问 K/V，并行处理激活函数。无需转换 mmproj 或添加启动参数。

制作通用包时，请使用面向基础 x86-64 的工具链和运行库，避免全局添加 `-mavx2`、`-march=native`。部分发行版的启动对象本身要求 x86-64-v3，旧 CPU 可能在进入程序前就无法加载。Linux 下可用 `readelf -n ./qwen4_fast_iq` 检查声明的 ISA 要求。GPU 架构参数 `-arch` 仍需匹配目标显卡。

默认使用运行库报告的硬件并发数。测试机报告 20 个线程，其他机器会有不同结果。若要限制 CPU 占用，可在启动前设置 `export Q4_CPU_THREADS=8`，取消限制用 `unset Q4_CPU_THREADS`。重启后用新图片查看 `[vision] cpu encode` 日志确认线程数。此设置不改变 MoE 专家线程数。
