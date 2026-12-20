# Standard-A 联合验收记录

2026-12-20 开始。线上基线为 Gray M b0ddd41 及 Trident 0.5.1 / v4.2。保留 870 条原始答案、自动均分 81.78 与复核票。先在隔离副本验证 0.5.2 的旧票校验与断点恢复，再决定线上切换。引擎候选 ef920d3 先做 GPU 回归，达标后合回 dev，再做日志专项。Trident 后续修改以 66d03f7 为基线，分开验证评分、裁判、执行诊断与提示协议。不得将协议变更实验计入历史成绩。

## 正式结算与维护约定

Trident 0.5.3 已部署。Gray M 的 172 张复核票中，26 项确认改判，5 项存疑沿用自动分，其他维持原判。自动均分 81.78，排行榜复核均分 84.58。存疑只影响对应题目，原票及自动分保留。下方为历史阶段记录。

优先保证整卷稳定完成和基本公正。按投入产出比安排改进，低收益事项先记入待办。个人 `run-iq*.sh` 启动脚本只保留在 fork，不纳入上游 PR。两份局域网启动脚本优先读取 `QWEN4_API_KEY`，其次从本机 `~/.qwen4_fast/launcher-key` 读取。可用 `QWEN4_HOST=127.0.0.1` 限制为本机访问。

## 2026-12-20 阶段证据

- Trident 0.5.2 已在 65 票的退避事务边界切换，线上 `66d03f7`。切换前后的前缀票、原始答卷 SHA-256 与自动成绩一致。离线 0.5.3 恢复试验在第 65 票处退避、暂存 106 张后续票，补齐后 172 票，仍为 `uncertain`，待独立复核票 25/29，保留 Mailman 存疑。
- 引擎 `ef920d3` 的 CPU 回归为 404/406 通过，2 跳过；Thinking Budget 33 通过、1 跳过；CUDA 12.8 IQ sm_86、Blackwell sm_120a 离线编译及资源表一致。RTX 3080 Ti 实跑 prefill、prefix-cache、PLE 默认配置、21 个 KV 驻留请求与视觉 prefix/RoPE 均通过。11 个 board（含边界）及 261454 token 长文输入三模式逐 token 一致，与上一轮的两份保存序列一致，passkey 正确。
- GSM8K 新严格评分器判 189/200；旧版本保存的是 195/200。在旧式诊断提取下，200 条答案与历史逐条相同且 token 数全部相同。已使用旧 Gray M `fix-sm_86` 和新评分器重测，基线同为 189/200，逐题预测、诊断预测、得分和 token 数一致；HumanEval 同为 150/164，逐题结果亦一致。`quality-baseline.status` 保存完整同口径对照通过的记录，旧 195 阈值首轮失败保留。
- HumanEval 150/164，通过原门槛；164 条 token 长度与每题通过状态均与旧记录一致。四个 board 的算术平均 decode 速率同机旧/新为 nospec 139.6/139.3、dflash2 454.1/455.7、hybrid 448.5/455.4 tok/s（`board-hybrid-both` 的 nospec 为 138.6/139.8）；这些短样本不代表所有上下文或 HTTP 取消路径。
- RNG 与取消实机 14/14：两档 PF 首块取消 8/8，原生 ACK、未输出 token、同一 PID 恢复与冷态固定种子 24 token 完全一致。PF4096 断连回调至 ACK 为 0.638–0.766s，PF8192 为 1.389–1.532s。六组阶段续写的实际 draw mask（16 token 消耗两次抽样）及注入关闭标记后的 offset 重放均一致；重置 offset 的负对照产生差异。连续 48 token 与分段 16+32 首差在索引 43，各五处不同，故仅支持相同阶段输入和 RNG offset 的确定性重放，不宣称连续生成等价。首块探测通过合成 peer_closed 回调，未覆盖完成 256K prefill 后关闭真实 TCP 连接。
- Top-K/race、贪心与采样 native context tail、PF4096/8192 的 draft K/V 环和 hybrid token 对照均通过。PLE RAM/direct T=1、T=8 的首轮、计时轮及末轮表项哈希完全一致。HTTP 探测第一轮因旧脚本要求过期错误字符串中止，实测 Responses 返回预期 HTTP 400；第二轮误以为提前返回时必写 finish 日志。最终按实际错误契约及 telemetry 验证，Chat/Messages/Responses 的 sync、SSE、视觉拒绝、图像别名、视觉缓存全部通过。真 TCP decode 断连后 telemetry 为 `cancelled / client_disconnect`，后续短请求 0.199s，服务正常退出。
- 第二轮引擎修改验收通过（本机 RTX 3080 Ti；Blackwell 和 Windows、Metal 无实机结论）。最终 CPU 406 项中通过 404、跳过 2。公开可审阅的测量摘要及私有原始数据摘要见 [verification.log](../benchmarks/gray_m_audit2/verification.log)。原件保留在隔离工作树 `logs/joint/`（不提交题面、答卷或原始运行日志）。

## 后续日志专项（独立诊断分支）

- 已验收 `fix/gray-m-audit2` 快进本地 `dev@931f023`；用户原有三份脚本 SHA-256 相同、B4 draft-cache 期望经无冲突三方合并保留。无推送、无引擎部署。
- HumanEval/118 使用相同 16K 思考预算、32768 输出上限、greedy、128K INT8 KV、PF4096/RAM PLE，各跑 Gray M 与验收候选的 hybrid、dflash2、nospec 一次，6/6 均 length、32768 token、正文摘要与两轮原始 partial 完全一致，最长连续单字符增长行转换 298 次。此行为跨三种解码模式及版本稳定复现，不能归因于投机验证路径。新诊断在有界尾部识别 43 次连续增长，真实 hybrid 请求日志输出 `growing_answer_tail`，正文与原记录完全一致（没有截断或改写）。
- native `CANCEL_STATS` 可选记录紧邻原 `CANCELLED`，仅在 decode 已返回 token 时报告真实引擎字段。合成 guard 8 token 实机控制：nospec native/visible 8/8，phase1 计时 19.8/54.3ms，完整；dflash2 12/8、18.4/51.7ms，hybrid 12/8、18.8/47.0ms。后两项保留原生工作数和耗时，仍标 `timing_complete=false`，不纳入可见 token 的阶段速率；三模式后续 24 token 与冷态一致。CPU 408 项、2 跳过；IQ/Blackwell CUDA 12.8 资源表与验收候选一致。诊断分支独占 GPU Gate A 与质量全档通过，12 组输入三模式逐 token 与 `931f023` 验收证据一致；GSM8K 189/200、HumanEval 150/164，364 条逐题结果和 token 数一致。见 [诊断验证日志](../benchmarks/gray_m_audit2/diagnostics.log)。
- Qwen4 35B 的评测和生产启动统一采用 16K（16384 token）思考预算。17 题对照中 16K、24K、无正预算分别通过 5、6、3 题，最后一组 12 题达到输出上限。测试中途调整了显卡功耗上限，墙钟时间不作同条件比较。
- BFCL Multi 相同 40 题的原提示、严格 JSON 和原生工具实验分别通过 14、25、17 题，实验成绩单独记录。
