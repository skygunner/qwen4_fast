# 给安装 Agent 的提示词

请帮我安装并验证 [qwen4_fast FastCache 的 dev 分支](https://github.com/skygunner/qwen4_fast/tree/dev)。以下步骤适用于 Linux、NVIDIA CUDA 和 IQ3_XXS。先了解我的环境，再实际执行安装和测试。

复现 [Gray K](CHANGELOG.md) 时，使用预发布页同一标签的源码和新引擎，保留已有模型和自定义脚本。CUDA IQ 的 INT8 窗口达到 65536 token 时默认启用 [KV Streaming](docs/kv-gray-i.md)。如需原生全显存 KV，显式设置 `--kv-resident 0`。

## 1. 先问我

请一次问清以下问题。我已经提供的信息直接复用，等我回答后再下载模型或启动服务。

1. 模型已经下载好了吗？如果有，请提供模型根目录，或分别告诉我主模型、PLE 表、DFlash2 和 tokenizer 的路径。如果没有，是否同意下载 IQ3_XXS 到克隆目录下的 `models/`？
2. 服务用哪个端口？默认 8080。
3. 只允许本机访问（`127.0.0.1`，推荐），还是监听全部 IPv4 网卡（`0.0.0.0`）？后者必须配置密钥。请让我在运行环境中设置 `QWEN4_API_KEY`，不要要求我在聊天中发送密钥。

## 2. 确认工作目录与环境

检查操作系统、`nvidia-smi`、可用显存、内存、磁盘空间、CUDA Toolkit、兼容的 C++17 编译器、Python 3 和端口占用。遇到不兼容平台或端口冲突时说明原因，不要结束其他服务。

如果已经在本 fork 的 `dev` 工作树，直接进入 `git rev-parse --show-toplevel` 输出的目录，保留本地修改。否则在我选择的父目录执行以下命令，遇到同名目录先检查内容。

```bash
git clone --branch dev --single-branch https://github.com/skygunner/qwen4_fast.git
cd qwen4_fast
```

后续命令均从克隆目录执行。优先复用可用环境。示例默认使用 `./.venv/bin/python`，已有环境可用 `QWEN4_PYTHON` 指定 Python 可执行文件的绝对路径。需要新建时执行以下命令。

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install tokenizers jinja2 huggingface_hub hf-xet
```

## 3. 按部署机的 CPU 和 GPU 重新构建

首次部署、更新引擎源码或头文件、迁移到另一台主机或无法确认现有二进制的目标架构时，从当前 `dev` 源码重新编译 `qwen4_fast_iq`。在实际运行服务的机器和环境里检测硬件。虚拟机以客体可见的指令集为准。先备份已有的自定义二进制，保留回退路径。

```bash
LC_ALL=C lscpu
nproc
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
nvcc --version
nvcc --list-gpu-code
```

- **GPU**：确认服务实际使用哪张卡。计算能力 8.6 对应 `sm_86`，8.9 对应 `sm_89`。必须在 nvcc 列出的目标中找到对应架构。多卡时按目标卡选择，不能直接取第一行。
- **CPU**：在 x86-64 上检查 `Flags` 是否同时含有 `avx2`、`fma`、`f16c`。如果要用 CPU 视觉且三项齐全，启用下面的优化编译行。缺少任一项、检测结果不确定或需要分发给未知硬件时，保留空数组，使用通用编译。强行启用可能导致 `Illegal instruction`。
- **编译器**：若默认 C++ 编译器与 CUDA 不兼容，给 nvcc 添加 `-ccbin` 指定本机已安装的兼容版本。

以下 Bash 命令在仓库根目录执行。先按检测结果设置 `GPU_ARCH`，例如 `export GPU_ARCH=sm_86`。满足上述 CPU 条件时，取消第二个 `cpu_flags` 赋值前的注释。

```bash
set -e
: "${GPU_ARCH:?请先设置部署机 GPU 架构}"
nvcc --list-gpu-code | grep -Fx -- "$GPU_ARCH"
cpu_flags=()
# cpu_flags=(-Xcompiler=-mavx2,-mfma,-mf16c)
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch="$GPU_ARCH" \
  "${cpu_flags[@]}" csrc/engine_iq.cu -lcublas -o qwen4_fast_iq
```

交付时记录 CPU 型号、检测到的指令集、GPU 型号、目标架构、CUDA 版本和实际编译命令。确认启动脚本调用本次构建的 `./qwen4_fast_iq`。更新后重启已获准管理的服务。用 `qwen4 stop --port 8080` 停止托管服务或同一源码目录下手动启动的 Linux 服务，端口按实际配置替换。若 PID 与健康接口不符或无法确认身份，先核对端口和进程，勿强制终止。

## 4. 复用或下载模型

默认模型根目录是 `./models`。已有模型时将 `QWEN4_MODELS_DIR` 设为实际根目录的绝对路径，检查以下文件。若给的是 `iq3_xxs` 目录，先检查它的父目录。文件分散时，可在空的本地模型目录按下列结构建立软链接，避免复制或覆盖原文件。

```text
models/
├── iq3_xxs/
│   ├── qwen4_iq.q4iq
│   ├── Qwen4-35B-A3B-ngram-IQ4_NL.gguf
│   └── dflash2_q4.q4iq
└── tokenizer-compat/
    ├── tokenizer.json
    └── chat_template.jinja
```

确认文件格式与示例匹配。脚本文件名中的 GSQ RCO 不能证明权重来源。仅在缺少模型且我同意下载后，使用仓库下载工具。不要覆盖已有的自定义权重。

```bash
"${QWEN4_PYTHON:-./.venv/bin/python}" tools/download_weights.py \
  --track iq3_xxs --models-dir "${QWEN4_MODELS_DIR:-./models}"
```

## 5. 启动并验收

IQ3 等低比特模型建议设置 `--thinking-budget 16384`，降低反复思考耗尽总输出的风险。根目录 `run-*.sh` 已设置该值。自定义命令时放在 `tools/serve.py` 的 `--engine-cmd` 之前。服务端默认 `0` 表示不单独限制思考。启动后检查日志中的 `Thinking : budget 16,384`。详见[推荐配置](readme-fork.md)。

根据我的回答设置环境变量。下列是本机默认示例。脚本自动切换到自身目录，相对路径均以克隆目录为准。可在 [readme-fork.md](readme-fork.md) 查看其他配置。

```bash
export QWEN4_HOST=127.0.0.1
export QWEN4_PORT=8080
# export QWEN4_API_KEY=sk_example
./run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram.sh
```

`sk_example` 只是占位符。外部监听时使用真实的随机密钥，限制访问来源，不要把密钥写入仓库、命令行参数、日志或交付报告。普通 HTTP 不加密，不要直接暴露到公网。

优先使用 RAM 示例。内存不足且文件系统支持 O_DIRECT 时改用同名 Direct 示例。显存不足时试 64K 示例。根目录 10 个 IQ 脚本均设置 `--prefix-cache-slots 4`，配合 DFlash2 约需 292 MiB 锁页主存。直接调用 IQ 引擎时仍默认关闭前缀缓存。保留选定的启动命令和非敏感配置，确保我能再次启动。

Direct 默认开启预取和 262144 行 FIFO 缓存。完整单块输入从 512 tokens 起可重叠读取。重复长代码较多时，可在脚本副本的 `--engine-cmd` 内试 `--ple-direct-cache 524288`。每个参数只写一次。不要默认启用 `--debug=true`，诊断时只分享脱敏的统计行。

- 等待 `=== qwen4_fast fastcache ready ===`，核对实际端口、上下文、分块大小和缓存槽位。确认 `GET /health` 的 `max_seq` 与启动日志相符。Direct 模式核对启动日志中的行数和预取状态。
- 用本机地址访问 `GET /v1/models`，用返回的模型 ID 向 `POST /v1/chat/completions` 发送一条短消息，确认得到有效响应。启用密钥时，通过请求头传入 Bearer 密钥，并验证无密钥请求被拒绝。
- 启用前缀缓存时，在同一进程中重复发送一个超过一块的相同提示，检查第二次日志的 `[prefix-cache] reused` 是否大于 0。固定温度为 0，确认两次回复一致。
- 报告仓库路径、提交号、模型位置、启动脚本、网页和 API 地址、测试结果及停止方法。前台服务用 Ctrl+C 停止。不要把 `0.0.0.0` 当作客户端访问地址。

## 6. 可选视觉模式与线程验收

如果我要求识别图片，在第 3 步选择 CPU 或 GPU 视觉方案。确认 `mmproj-F16.gguf` 位置，在服务的 Python 环境中安装 Pillow，按 [视觉输入说明](readme-fork.md#可选视觉输入) 设置引擎参数。

CPU 视觉先不设置 `Q4_CPU_THREADS`。默认线程数由 C++ 运行库报告的硬件并发数决定，至少为 1。若有 CPU 配额、绑核限制或需要给其他程序留资源，按实际可用资源设置正整数，例如在启动前执行 `export Q4_CPU_THREADS=8`。调整线程数只需重启服务。该变量仅控制视觉编码，独立于 MoE 专家线程池。

用 `GET /health` 确认 `vision=true`，再发送两张不同图片。图片前后各发送一次相同的纯文本问题，温度设为 0，确认回答一致。视频另需 ffmpeg 和 ffprobe，ffmpeg 解码有 60 秒超时。CPU 模式查看首张新图的 `[vision] cpu encode` 日志，记录线程数和编码耗时。重复图可能命中视觉缓存，比较不同线程配置时请使用相同图片并在每次重启后测首次请求。服务使用 4096 分块时可在仓库执行 `python3 tests/check_vision_cache.py`，脚本读取 `QWEN4_PORT` 和 `QWEN4_API_KEY`。
