# Gray K · CUDA IQ 灰度指南

[Gray K](../CHANGELOG.md) 将 INT8 KV Streaming 改为默认开启。CUDA IQ 最终使用 INT8 且 `--max-seq` 至少为 65536 时，省略 `--kv-resident` 等效于 `--kv-resident 65536`。其他情况下省略参数仍然关闭。Gray I / J 的旧引擎默认关闭，请同时更新引擎和服务代码。

## 开始测试

1. 从 [Gray K 预发布页](https://github.com/skygunner/qwen4_fast/releases/tag/261216-52e7b4e) 下载一个 IQ 引擎包和同页的 `SHA256SUMS.txt`，按发布说明校验后解压到空目录。保留原引擎和启动脚本。权重与服务源码需单独准备。
   - **Windows x64** 的 ZIP 支持编译目标 `sm_80/86/89/90/120`。按 NVIDIA 驱动支持的 CUDA 版本选择 cu12（12.8.1）或 cu13（13.0.2）。请将包内 DLL 与 `qwen4_fast_iq.exe` 放在同一目录。两包均已在 Windows 验证程序加载和命令行参数检查，尚未实测 GPU 推理。
   - **Linux x86_64** 的 `.tar.gz` 面向 `sm_86`，按本机 cuBLAS 主版本选择 cu12 或 cu13，运行库另装。其他架构可参考[源码构建](../install.md)。
2. 从该标签检出服务代码，使用已有的 IQ 启动命令或 [Live GGUF 示例](gguf-live.md)。把脚本副本中的引擎路径指向新二进制。在 `--engine-cmd` 引号内设置以下原生参数，替换同名旧参数。服务参数 `--thinking-budget 16384` 保留在引号外。先沿用能稳定运行的窗口大小。自动启动 CUDA IQ 时可把 `--kv int8 --kv-resident 0` 直接传给 `tools/serve.py`。旧的 `--kv-stream` 和 `--kv-stream-slots` 会报错。

   ```bash
   --kv int8 --kv-resident 0 --pf-chunk 4096 --prefix-cache-slots 4
   ```

3. 先测试关闭状态。重启，将 `--kv-resident` 改为 `16384` 后重复。窗口达到 65536 时，再省略该参数验证新默认值。数值是每层驻留 token 数，须为 4 的倍数，介于 0 和 `--max-seq` 之间。选择 `--kv auto` 时只有最终解析为 INT8 才能开启。保持总窗口、提示、输出限制、温度和 PLE 模式相同。
4. 查看启动日志中的 `--kv-resident ON`、`Experts resident` 和实际窗口。诊断时启动前设置 `export QWEN4_KV_RESIDENT_STATS=1`，查看 `copied_pages` 和 `overflow_calls`，测试后 `unset QWEN4_KV_RESIDENT_STATS`。它会在生成结束时同步读取计数。计数随会话累计，重置状态时清零。
5. 回退时显式指定 `--kv-resident 0` 并重启。删除该参数会恢复本版默认值。完整回退请切回保存的旧二进制和对应标签的服务代码及脚本。

## 如何解读

完整 INT8 K/V 和缩放系数保存在锁页主存。显存驻留池缓存 QSA 选中的页，每页 4 token，未驻留时可读主存。大块预填使用单层显存暂存区。256K 窗口额外需要约 2.66 GiB 锁页主存，单层暂存约 272 MiB，64K 池约 680 MiB，另有元数据、模型、PLE 和前缀槽开销。驻留池不会扩大模型上下文上限。主存紧张或首字等待变长时优先回退。恰好 64K 的窗口预计多用 71.75 MiB 显存。128K 和 256K 窗口分别预计节省 539.62 和 1762.37 MiB。以启动日志和实际专家驻留数为准。[本版记录](../benchmarks/kv-gray-k/checks.txt) · [不同池大小对照](../benchmarks/iq-post-gray-j/README.md)

纯文本请求恰好占满分块且至少有两个槽位时，额外保存输入末尾。以分块 4096 为例，先发 8192 token，再原样追加 140 token，应看到 `reused=8192 prefilled=140`。重复同一输入仍从更早的位置计算最后一块。图片和视频保留原检查点规则。非整块提示在思考转回答时仍可能出现停顿。无需为此关闭日常思考预算。

反馈时附 GPU、驱动、cuBLAS、可用内存、窗口、PLE 模式、驻留参数、首字时间、生成速度、前缀复用量及是否发生输出变化。请移除密钥、私有提示和路径。见[实测数据与限制](../benchmarks/kv-gray-i/README.md)。

## English quick start

Use the Gray K binary matching your cuBLAS major version and the server from the same tag. Keep your model, thinking budget and context limit. For INT8 CUDA IQ windows of at least 65,536 tokens the default is 65,536 resident tokens per layer. Compare with `--kv-resident 0` and `--kv-resident 16384` inside `--engine-cmd`. Restart each time. A 256K window needs about 2.66 GiB of extra pinned memory. At exactly 64K the default costs extra VRAM. Unaligned prompts may still pause when switching from thinking to answering.
