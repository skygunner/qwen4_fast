# PLE Direct 可选优化

本轮已完成三项实验。详见[测试条件、逐次数据和验收结果](benchmarks/fastcache-sm86-audit/README.md)。

| 优先级 | 优化尝试 | 结论 |
|---|---|---|
| P1 | 在单个 Chunk 内重叠 PLE 读取与计算 | 已采用。Direct 预取开启时，完整单块从 512 tokens 起生效 |
| P2 | 测试更大的 PLE Row Cache 和不同淘汰策略 | 保留 FIFO 和默认 262144 行，允许手动指定 524288 行 |
| P3 | 减少 Direct Decode 的 CPU/GPU 同步 | 两轮效果方向相反，未采用。Direct 与 RAM 的解码差距仍在 |
