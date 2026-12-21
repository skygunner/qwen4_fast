# Tool-call contract（工具调用契约）

日期：2026-12-19。来源：Trident 运行 `runs/quick-jobs/tmpliu9v66d` 崩溃调查 + 用户原则 v3 定稿。
实现：`tools/serve.py` 的 `ToolCallGate`（六条路径：chat sync/stream、responses sync/stream、anthropic sync/stream）。

## 契约

**只有请求在 `tools` 里声明过的函数名，才会被结构化成 `tool_calls` / `function_call` / `tool_use`。**
严格相等匹配（不做前缀、不做模糊）。其余一切被捕获的 tool-call 块都是**模型的文本**，原文透传进 content：

| 情形 | 行为 | 计数器（[gen] 行） | 独立 [warn] 行 |
|---|---|---|---|
| 请求未声明任何 tools | 不捕获；特殊标签按字面解码进 content | `tc_text_no_tools=` | `[warn] tool_call_text_without_tools` |
| 函数名不在声明集 | 原文（含标签）回填 content | `tc_undeclared_fn=` | `[warn] tool_call_undeclared_fn` |
| 声明了但块解析失败 | 原文（含标签）回填 content | `tool_parse_failed=` | `[warn] tool_call_parse_failed` |
| 已声明且解析成功 | 结构化成调用 | `tool_calls=` | 无 |

- 只有声明过且完整可解析的调用才生成结构化项目。空块、未闭合外层标记、残缺参数与未声明函数按原位置回填正文，继续遵守停止词。正常结束和截断分别保留对应的结束原因。
- 回填的原文以 `TAG_TC_START` / `TAG_TC_END`（`tools/serve.py`，Qwen4 特殊 token 的真实字面）拼回，未闭合块（截断在 tool 块中间）不加闭合标签。
- 每条 `[gen]` 行新增：`tools= text_chars= tool_calls= tool_parse_failed= tc_text_no_tools= tc_undeclared_fn=`（responses 路径为既有 `stop=… engine_done=… unclosed_tool=` 之后接续）。
- 计数只在服务端日志；**不改动任何响应 JSON 的既有字段语义**。

## 为什么是透传而不是报错或照旧解析

旧版行为：没声明 tools 也照样解析并返回 `finish_reason="tool_calls"`、`content=None`——
客户端（Trident `paper_terminal.py`）只认 stop，拿到空 content 崩在 `Expected a JSON command`，
而模型的原始输出既不在响应里也不在落盘里，事后无法诊断（tmpliu9v66d 第 430 题即此）。

用户原则 v3（2026-12-19 定稿）：

1. **测试结果**（模型答错/没做完）记录、继续；**问题**（引擎违约、模型格式偏差、平台故障、协议异常）永远崩。
2. 引擎侧的防护没有"放行"语义：义务是**不丢**（回填原文）、**可见**（计数器 + warn 行）、**不伪造**（门控）；"停下来"全部在调用方（Trident）。
3. 引擎 raise 会把模型输出藏在 5xx 后面——丢得更多。透传让调用方（它知道自己的任务语义）来定性。

## 顺序与变更记录

- **上线顺序硬约束**：调用方对"声明了 tools 但 content 出现标签原文"的显式检测（Trident `paper_terminal.py`）必须**先于或同时于**本契约上线，否则该类问题从"崩"退化为静默通过。
- 契约若将来变更（例如增加 `tool_choice:"none"` 处理、未声明函数改定性），在此记录决定与日期。

### Gray M 后续修复

同一调用中重复的参数名、重复的 JSON 键和非有限数值按解析失败处理。已声明函数也必须通过这些检查。调用方应保留回填的原文和终止原因，不应从回填文本中重新执行工具。

### 2026-12-21 交叉核对整改

参数标记不平衡或嵌套（如一个 `<parameter=` 开标记缺少对应闭合）按解析失败处理；声明为 object/array/boolean 的参数值无法解析成对应类型时同样回填原文，不再把残缺 JSON 当字符串塞给容器型参数。视频输入拒绝 ffconcat/HLS 等引用外部文件的 playlist（详见 serve 多模态边界）。这些只收紧"解析失败"的判定，不改变上表的透传与计数语义。

### 2026-12-19

- 初版：六路径门控 + 回填 + 计数 + warn；`tests/test_serve_tool_call_contract.py`（现 29 项）。
- 两阶段统计修正（同批）：loop-guard 提前 break 的 phase 收不到 `done` 事件、没有 stats，其 token 计入 `completion_tokens` 但**退出速率分母**（此前 5792 个未计时 token 摊到 548 token 的 phase 2 时间上，读出 decode 4517 tok/s、accept 1.30x——ram.sh 异常 B）；缺 stats 打 `[warn] phase_stats_missing`。
- `think_budget_hit` 标签澄清：含义是"是否插入了强制闭合"（budget 上限或 loop guard），不代表模型超支；新增 `phase1_hit_max_new` 标记 phase 1 是否生成到上限。

## 维护注意

- 特殊 token 的字面字符串**不要手敲**：显示层与真实字节不一致，且无法从渲染区分。需要引用时导入 `TAG_TC_START` / `TAG_TC_END`，或用脚本从 `tok_id()` 调用按字节提取。
- 响应/Anthropic 流式路径中，透传文本必然落在独立的 text 块（tool 捕获点关块）；sync 路径合并为一个块。两者都是协议合法形态。
