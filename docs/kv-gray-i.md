# Gray I / J · CUDA IQ 灰度指南

[Gray J](../CHANGELOG.md) 沿用 Gray I 的 IQ 引擎。两个版本均适合希望在小显存上运行长对话、同时有充足主存的用户。默认关闭 KV Streaming。另一个独立改动会在启用多槽前缀缓存时自动生效，减少完整分块后追加文本的重算。

## 开始测试

1. 在 [预发布列表](https://github.com/skygunner/qwen4_fast/releases) 选择目标标签。预编译包仅适用于 Linux x86_64、NVIDIA sm_86。按本机 cuBLAS 主版本选择 cu12 或 cu13，下载同页 SHA256SUMS.txt，在空目录按发布说明校验和解压。保留原引擎和启动脚本。包内不含权重、CUDA 运行库或服务代码。其他架构可参考 [源码构建](../install.md)，尚未实机验证。
2. 从该标签检出服务代码，使用已有的 IQ 启动命令或 [Live GGUF 示例](gguf-live.md)。把脚本副本中的引擎路径指向新二进制。在 `--engine-cmd` 引号内设置以下原生参数，替换同名旧参数。服务参数 `--thinking-budget 16384` 保留在引号外。先沿用能稳定运行的窗口大小。Gray J 的 IQ 启动脚本已设四槽和 16384 思考预算。请使用引擎的 `--kv-resident`，服务端的 `--kv-stream` 不会启用本版 IQ 驻留池。

   ```bash
   --kv int8 --kv-resident 0 --pf-chunk 4096 --prefix-cache-slots 4
   ```

3. 先测试关闭状态。重启，将 `--kv-resident` 改为 `16384` 后重复。长输入可再试 `65536`。数值是每层驻留 token 数，须为 4 的倍数，介于 0 和 `--max-seq` 之间。选择 `--kv auto` 时只有最终解析为 INT8 才能开启。保持总窗口、提示、输出限制、温度和 PLE 模式相同。
4. 查看启动日志中的 `--kv-resident ON`、`Experts resident` 和实际窗口。诊断时启动前设置 `export QWEN4_KV_RESIDENT_STATS=1`，查看 `copied_pages` 和 `overflow_calls`，测试后 `unset QWEN4_KV_RESIDENT_STATS`。它会在生成结束时同步读取计数。计数随会话累计，重置状态时清零。
5. 回退时删除新增参数或设为 0 并重启。要一并回退整块检查点行为，切回原二进制和脚本。旧版无法识别新参数。

## 如何解读

完整 INT8 K/V 和缩放系数保存在锁页主存。显存驻留池缓存 QSA 选中的页，每页 4 token，未驻留时可读主存。大块预填使用单层显存暂存区。256K 窗口额外需要约 2.66 GiB 锁页主存，单层暂存约 272 MiB，16K 池约 170 MiB，另有元数据、模型、PLE 和前缀槽开销。驻留池不会扩大模型上下文上限。主存紧张或首字等待变长时优先回退。

纯文本请求恰好占满分块且至少有两个槽位时，额外保存输入末尾。以分块 4096 为例，先发 8192 token，再原样追加 140 token，应看到 `reused=8192 prefilled=140`。重复同一输入仍从更早的位置计算最后一块。图片和视频保留原检查点规则。非整块提示在思考转回答时仍可能出现停顿。无需为此关闭日常思考预算。

反馈时附 GPU、驱动、cuBLAS、可用内存、窗口、PLE 模式、驻留参数、首字时间、生成速度、前缀复用量及是否发生输出变化。请移除密钥、私有提示和路径。见[实测数据与限制](../benchmarks/kv-gray-i/README.md)。

## English quick start

Gray J uses the same IQ engine as Gray I. Use a separate copy of the Linux x86_64 sm_86 IQ binary matching your cuBLAS major version. Keep your existing model, server thinking budget and context limit. Inside `--engine-cmd`, compare `--kv int8 --kv-resident 0` with `--kv int8 --kv-resident 16384` after restarting. Check for `--kv-resident ON`. A 256K window requires about 2.66 GiB of additional pinned system memory. The pool does not extend the context limit. Remove the new flag to revert to the old binary. Unaligned prompts may still pause at the thinking-to-answer transition.
