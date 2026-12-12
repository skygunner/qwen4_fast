# 给安装 Agent 的提示词

请帮我安装并验证 [qwen4_fast FastCache 的 dev 分支](https://github.com/skygunner/qwen4_fast/tree/dev)。以下步骤适用于 Linux、NVIDIA CUDA 和 IQ3_XXS。先了解我的环境，再实际执行安装和测试。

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

从当前分支编译 IQ 引擎。以下以 RTX 3080 Ti 为例，其他显卡先查计算能力，把 `sm_86` 换成对应架构。若本机默认编译器与 CUDA 不兼容，用 `-ccbin` 指定兼容版本。保留用户已有的自定义二进制。

```bash
nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_86 \
  csrc/engine_iq.cu -lcublas -o qwen4_fast_iq
```

## 3. 复用或下载模型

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

## 4. 启动并验收

根据我的回答设置环境变量。下列是本机默认示例。脚本自动切换到自身目录，相对路径均以克隆目录为准。可在 [readme-fork.md](readme-fork.md) 查看其他配置。

```bash
export QWEN4_HOST=127.0.0.1
export QWEN4_PORT=8080
# export QWEN4_API_KEY=sk_example
./run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram.sh
```

`sk_example` 只是占位符。外部监听时使用真实的随机密钥，限制访问来源，不要把密钥写入仓库、命令行参数、日志或交付报告。普通 HTTP 不加密，不要直接暴露到公网。

优先使用 RAM 示例。内存不足且文件系统支持 O_DIRECT 时改用同名 Direct 示例。显存不足时试 64K 示例，并告知我该示例默认关闭前缀缓存。保留选定的启动命令和非敏感配置，确保我能再次启动。

- 等待 `=== qwen4_fast fastcache ready ===`，核对实际端口、上下文、分块大小和缓存槽位。
- 用本机地址访问 `GET /v1/models`，用返回的模型 ID 向 `POST /v1/chat/completions` 发送一条短消息，确认得到有效响应。启用密钥时，通过请求头传入 Bearer 密钥，并验证无密钥请求被拒绝。
- 启用前缀缓存时，在同一进程中重复发送一个超过一块的相同提示，检查第二次日志的 `[prefix-cache] reused` 是否大于 0。
- 报告仓库路径、提交号、模型位置、启动脚本、网页和 API 地址、测试结果及停止方法。前台服务用 Ctrl+C 停止。不要把 `0.0.0.0` 当作客户端访问地址。

## 可选视觉模式

如果我要求识别图片，先确认 `mmproj-F16.gguf` 位置，在运行服务的 Python 环境中安装 Pillow。按 [视觉输入说明](readme-fork.md#可选视觉输入) 设置 IQ 引擎参数。使用 CPU 视觉时，在确认 x86 CPU 支持 AVX2、FMA 和 F16C 后可给上面的 nvcc 命令加入 `-Xcompiler=-mavx2,-mfma,-mf16c`。只在目标机器支持这些指令时使用该二进制。用 `GET /health` 确认视觉已启用，再实际发送两张不同图片验证。服务使用 4096 分块时可以在仓库执行 `python3 tests/check_vision_cache.py`，脚本读取 `QWEN4_PORT` 和 `QWEN4_API_KEY`。
