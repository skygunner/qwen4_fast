# PLE Direct 可选优化

以下方向待验证，暂不改变默认行为。

| 优先级 | 优化尝试 | 验证目标 |
|---|---|---|
| P1 | 在单个 Chunk 内重叠 PLE 读取与计算 | 改善 512～4096 tokens 的短 Prefill 性能 |
| P2 | 测试更大的 PLE Row Cache 和不同淘汰策略 | 提升常用 N-gram 的驻留率 |
| P3 | 减少 Direct Decode 的 CPU/GPU 同步 | 缩小此前测试中 Direct 与 RAM 约 6%～7% 的 Decode 速度差距 |
