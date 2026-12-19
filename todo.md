# PLE Direct 可选优化

本轮已完成三项实验。详见[测试条件、逐次数据和验收结果](benchmarks/fastcache-sm86-audit/README.md)。

后续跨引擎借鉴、实验顺序和验收条件见 [CUDA IQ 性能路线](docs/performance-roadmap.md)。

| 优先级 | 优化尝试 | 结论 |
|---|---|---|
| P1 | 在单个 Chunk 内重叠 PLE 读取与计算 | 已采用。Direct 预取开启时，完整单块从 512 tokens 起生效 |
| P2 | 测试更大的 PLE Row Cache 和不同淘汰策略 | 保留 FIFO 和默认 262144 行，允许手动指定 524288 行 |
| P3 | 减少 Direct Decode 的 CPU/GPU 同步 | 两轮效果方向相反，未采用。Direct 与 RAM 的解码差距仍在 |

## IQ3_XXS 单会话灰度跟踪

- [ ] BUG-01 · 下次 Linux x86_64 发版（含灰度）核对 Deepin 25 兼容性。参考 [C2](https://github.com/skygunner/qwen4_fast/releases/tag/261214-cf9d2a8-c2)，用 `readelf -V` 检查成品的 GLIBC、GLIBCXX 版本需求，注明所需的 cuBLAS 主版本。在 Deepin 25 上用未修改的发布包验证依赖、启动和一次推理。已有成功复测使用了本地修改的 Gray C，原版 C2 待实测。
- [ ] BUG-03 · 观察严格输出指令后的额外文本。2026-12-14，cf9d2a8，IQ3_XXS，Alma 长上下文约 20K，nospec，temperature=0，seed=42。Q03 要求“请逐字输出 Q4TEST7391，不要解释”，返回目标串后又附加自我介绍与追问，仅测 1 次。若再出现，记录脱敏请求、版本、正文、finish_reason 和复现次数。保持生成参数一致，对照原上下文与最小纯文本请求，比较原始 API 正文和客户端展示。若可稳定复现，再对照不同版本判断是否回归。
