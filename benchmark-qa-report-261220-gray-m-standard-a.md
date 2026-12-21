# Gray M × Trident Standard-A 双轮能力评测交叉复核（2026-12-20）

## 1. 结论及范围

- 本次自动能力测试完整完成。870 条正式作答、698 条通过、172 条失败，五类均分 81.78。没有待补测项。AI 复核尚未完成，自动分及原始判定照旧保留。
- 这次的引擎实现是已部署 Gray M `skygunner-261220-b0ddd41-dev`，不是待 GPU 验收的 `fix/gray-m-audit2@ef920d3`。
- 1554 次真实评测模型请求全部得到了同步 HTTP 200 及终止记录；1552 次 stop，2 次 length。两次 length 均为 HumanEval/118，两轮重复发生，已明确判失败并保存完整可用的截断正文。
- 4 次思考循环守卫导致首阶段计时缺失（14062 token），7 次 Terminal 以工具调用原文代替题目要求的 JSON 命令。这两类现象均有明确诊断字段；不能据此推断所有结果无效。
- BFCL Multi 低分包含可实验改善的协议格式适配问题，以及实质性的多轮任务执行问题。本次没有调用 API `tools`，因此不能用该成绩衡量原生工具调用协议的正确性。
- 新发现：HumanEval/118 的截断正文出现逐行递增长度的重复结构，原有固定周期重复检测没有捕捉到。另有 Trident 数值答案单位规范化、复核裁判长输出及等待超时等问题，详见后文。

本报告只读复核原始数据，未启动模型、使用 GPU、执行模型生成的程序、改动 Trident、修改成绩或复核队列。未对功能分支进行 GPU 验收。

## 2. 运行身份与证据

- Trident 条目 `2002d40203834516829c00a00446ccd5`，任务 `tmp5rtjikrx`，平台 0.5.1，评分规则 v4.2，试卷 `trident-v4 / standard-A`，两轮各 435 题，轮间冷却 120 秒。指纹 `6898d66074888b0c5bb00dd56ba0c7bb8e8da59cb169126bc6874e59232da2f6`。
- 2026-12-20 13:35 AEST 启动，接口探测发生在 13:36；答卷于 18:06:19 完成落盘。两轮分别 8100.22、7951.44 秒，合计 16051.66 秒（4:27:31.66，不含轮间冷却）。
- 引擎启动日志第 2、5–21、31–33 行确认 RTX 3080 Ti / sm_86、IQ3_XXS、Hybrid、最大上下文 131072、INT8 KV、65536 resident tokens、4 槽 PrefixCache、RAM PLE IQ4_NL。Trident 配置记录 PF4096、每题最大输出 32768；引擎思考预算 16384、Thinking-loop guard 开启。Trident 0.5.1 `trident/paper_trial.py:270–297` 的请求路径为 `temperature=0, stream=False`，无 API tools，无显式 seed。记录中没有独立逐请求有效采样参数收据，对其它未记录参数不作推断。
- 引擎日志 `logs/serve-8080-20261220_133523.log`，4932 行，551349 字节；同一次运行的 `logs/run-iq3-xxs-gsq-rco-128k-pf4096-ngram-iq4nl-ram_20261220_133523.log` 与其逐字节相同。两文件只算一份证据。
- Trident 原始数据目录 `/mnt/ssassd/Projects/trident/runs/quick-jobs/tmp5rtjikrx/`，含 `answers.jsonl`、`trial.json`、`run.log` 及 20 份 `terminal-*.json`。答卷中的 20 个 evidence_sha256 与证据文件全部一致，题目和轮次相符。

原件 SHA-256（便于以后核对，不复制题面及原始命令）：

| 原件 | 字节 | SHA-256 |
|---|---:|---|
| engine serve log | 551349 | `029d08558f91fa6df76f7fceff19383392fc425aa7ea4c9cf63bc8b958129bf6` |
| answers.jsonl | 3692588 | `58477519cac9804e918bc41a6977e2ae5906f723a32160427aca5e3183ff8bbd` |
| trial.json | 2417 | `399b70887adbf84c60106fc3ef8e81a65af933a4d04ed40200bdeebf86d6f1d9` |
| run.log | 2597 | `ec7fe258e2d71ee4492ea91aa500f6f43b424e8bebff3c465e1c21ee5ea2e702` |

AI 复核文件位于 `/mnt/ssassd/Projects/trident/runs/arena/reviews/2002d40203834516829c00a00446ccd5.json`，后台持续更新，因此只报告带时点的快照。

## 3. 成绩复核和两轮一致性

使用原始作答记录中 `passed` 布尔值重算（没有重新评分）。两个轮次题目集合均为同样 435 个 `(suite,id)`，870 个 `(round,suite,id)` 唯一。Arena 与最终 `sections.json` 的对应记录也匹配。过程 `trial.json.sections` 未汇总由子进程写入的 BFCL 三类，不能直接用它计算整卷分数；最终记录为准。

| 项目 | 第一轮 | 第二轮 | 合计 | 自动分 |
|---|---:|---:|---:|---:|
| MMLU-Pro | 48/50 | 48/50 | 96/100 | 96.00% |
| C-Eval | 19/20 | 19/20 | 38/40 | 95.00% |
| GPQA Diamond | 11/15 | 11/15 | 22/30 | 73.33% |
| IFEval | 24/30 | 24/30 | 48/60 | 80.00% |
| IFBench | 6/10 | 6/10 | 12/20 | 60.00% |
| GSM8K | 24/30 | 24/30 | 48/60 | 80.00% |
| MATH-500 | 45/45 | 45/45 | 90/90 | 100.00% |
| AIME 2026 | 5/5 | 5/5 | 10/10 | 100.00% |
| HumanEval | 22/25 | 22/25 | 44/50 | 88.00% |
| MBPP | 28/35 | 28/35 | 56/70 | 80.00% |
| LiveCodeBench | 25/40 | 25/40 | 50/80 | 62.50% |
| BFCL V4 | 34/40 | 34/40 | 68/80 | 85.00% |
| BFCL Parallel | 17/20 | 17/20 | 34/40 | 85.00% |
| BFCL Multi | 14/40 | 14/40 | 28/80 | 35.00% |
| Go Agent | 18/20 | 19/20 | 37/40 | 92.50% |
| Terminal | 8/10 | 9/10 | 17/20 | 85.00% |
| **总题数** | **348/435** | **350/435** | **698/870** | **80.23%** |

按 Trident `trident/papers.py:56–67` 计算类别内部按题数汇总，再对五类等权平均：综合推理 216/250=86.40，数学 148/160=92.50，编程 150/200=75.00，工具调用 130/200=65.00，Agent 执行 54/60=90.00，均分恰为 **81.78**。逐题通过率 80.23% 与五类均分是不同指标。

两轮除 Go `task-05` 和 Terminal `sparql-university` 从失败变通过外，其余 433 道题的自动判定完全相同。全部 405 道非 Go/Terminal 题的原文作答（包括多轮 BFCL 的嵌套答卷）逐字相同；Go 有 4/20 的完整作答记录相同，Terminal 有 0/10。合计 409/435 完整答卷字符串相同。采用 greedy 的两轮主要验证重复运行稳定性，不能把它们视为两个独立随机样本。Agent 环境和命令输出变化可改变后续模型输入，不能仅凭轨迹不同认定引擎非确定性。

与此前 Standard-A 条目 `7edece10fc7b43b79f4e33ad929d155d` (`261219-923d5ea-dev`，同试卷指纹和公开硬件配置) 比较，旧自动分为 646/870，五类均分 73.8867；本次净增 52 个通过项、7.8933 分。主要变化为 Terminal +11、LiveCodeBench +14、MATH-500 +10、MBPP +6、HumanEval +4、GSM8K +4、MMLU +2、AIME +2、Go -1，其余相同。旧卷有 4 条人工补记零分且未留版本字段，环境和评分版本已变化，所以这不是隔离变量的引擎质量 A/B 实验。

> 🧠 **From Hindsight memory (Trident 版本追溯与评测可靠性)** — 此前已经规划了 Terminal 证据完整性、数学/代码评分校准、复核错误分类和单题重试的改进，并要求旧成绩与人工记录保留。现有本地记录证明本轮 v0.5.1 已保存原始自动分和新证据；仍需按实际记录判断新问题。

## 4. 引擎与 Trident 请求交叉配对

按日志类型过滤而不是直接按 `[gen]` 数量计数：1658 条 `[gen]` 中 100 条是附加的 thinking-budget 阶段诊断；1558 条为 HTTP 生成终止记录。其中 4 次为接口能力探测（Chat sync、Chat SSE、Responses sync、Messages sync，每次 1 token），其余 1554 条均为 Chat 同步能力评测。所有生成 POST 都得到 HTTP 200。8 个 404 均是启动阶段非必需信息端点 GET 探测。正式模型请求没有 HTTP 错误、引擎崩溃、CUDA OOM 等对应诊断。

从答卷展开 BFCL Multi 每轮每步原文、Go Agent 每步 `answer`、Terminal 证据中的 `responses`，共 1554 个模型请求。顺序逐一配对 `sync` 日志，1552 次正常输出的 `text_chars` 与 Trident 正文长度完全相等；两次截断的 `partial` 长度 56366 与对应引擎日志相等，`answer` 为截断哨兵。不存在剩余未配对正式请求。这个匹配以顺序和字符长度为依据，Trident 当前答卷缺少跨系统统一 request ID、逐请求时戳及完整 usage，因此不能证明逐 token ID 或每个字节跨进程完全一致。

- 1552 个 stop，2 个 length，0 个结构化工具调用，0 个工具解析失败。正式同步请求 API 声明 tools 数全部为 0。
- 共输出 3593766 token，API prompt token 合计 5688276（含各次历史重送）。最大单次输入 72253 token，最大 prompt+completion 为 72287。本轮没有实际覆盖 128K 上限，不能代替 128K/256K 长上下文专项验收。
- 原生 prefix-cache 记录按生成阶段共 1658 条，393 次 hit、1265 次 miss-text（包含探测，不能直接当整题命中率）。命中复用 4096/8192/12288/16384/32768/36864 token 分别 339/30/6/2/6/10 次，符合块粒度；所有 vis_matched 为 0，本轮没有验证视觉前缀。引擎启动时报告 11.48/11.65 GiB VRAM，余量约 0.17 GiB；这些是启动日志值，不能当长测中峰值或动态空闲显存。正式请求的日志 decode 极值 124.5–687.2 tok/s，受短请求、投机接受率、长输出及不完整计时影响，不作速度排名指标。

## 5. qwen4_fast 侧主要发现

### E1. 高优先级：HumanEval/118 的递增长输出退化

两轮均为该题消费全部 32768 token（引擎日志 1579–1581、4005–4007；Trident run.log 第 2、15 行）。输入 187 token，第一阶段 16384，第二阶段 16384，无注入关闭标记；`think_budget_hit=0`、`phase1_hit_max_new=1`。它已经离开思考阶段，然后耗尽正文预算。引擎精确记录 length，Trident 记录为失败，未发现误判为正常完成。

本轮新增的 `partial` 证据为 56366 字符、364 行。两轮 partial SHA-256 同为 `087bdb6fa5c9fad3fef85fca9246dfebc66c2c415cf37cf47f04fb63edcdbd60`。检查发现 313 处相邻行长度增加 1，其中 307 处为在上一行基础上单字符插入；末尾大量同形代码行不断增长，最终字符串字面量未闭合。正文仅有开头代码围栏，静态 AST 解析报告 unterminated string literal。未执行这段代码。最长完全相同行连续数只有 2，说明单纯的固定周期检测很可能识别不到此类退化。

引擎报告两轮 decode=687.2 tok/s、接受率 6.47x，均覆盖完整 32768 token。重复/可预测生成可能提高投机接受率；该速率不能当作有用代码产出的速度，也不能仅因数值高就判为计时 bug。

建议先离线建立匿名化派生 fixture（递增长模式、合法重复样例、普通长代码），为候选服务增加低误报的诊断；在 GPU 验收时对这道题单独对比 Gray M 和候选，再对照 nospec / dflash2 / hybrid、相同 seed 和预算。不要简单提高上限或看到相似文本就硬截断合法代码。模型本身的异常生成已复现；原因究竟来自模型分布还是引擎路径差异，须经真实模型对照确认。候选 `ef920d3` 仍保留原来的正文尾部固定周期诊断，故该样本是新的明确测试缺口。

### E2. 中高优先级：思考预算与实际得分关联

100 次两阶段回复中 86 次达到预算后强制结束思考，4 次守卫提前关闭，10 次已经自然进入正文而在第一阶段达到生成上限后继续。注入关闭标记及提示共 1104 token。按对应正式题目或多步请求计：GPQA 8 次触发预算强制闭合（通过 2/8，其余 20/22）；LiveCodeBench 28 次分段，其中 26 次因预算强制闭合（通过 8/26，其余 42/54）；AIME 4 次分段均通过。Mailman 三个阶段闭合后第二阶段分别仅生成 20、107、59 token，值得关注它们是否形成有效动作；短输出本身不能证明被错误截断。不能由相关性判定预算导致失败，题目难度是混杂因素。

GPQA 的四个强制闭合 ID 为 `5168ed73200e…`（通过）、`eab04e59137a…`、`c4a55486de81…`、`5de32c3761cf…`（未通过），第一轮引擎行 276、297、305、322。另一个错误答案 `c89dfa3749cc…`（行 314，9135 token，未强制闭合）正是异步复核裁判卡住的第六项。这四个失败题都有明确但错误的 FINAL 字母，未见选项抽取格式假失败。建议固定 4 道 GPQA 和 13 道 LiveCodeBench 强制闭合样本做 16K/24K/无正预算的对照实验，保持其它参数和最大输出不变，并保留末尾正式答复空间。当前评测显式 temperature=0，RNG 续接修复主要用于有采样的请求，本轮成绩不能归因于待测的 RNG 修复。

### E3. 中优先级：四次首阶段计时缺失

| 引擎行 | 轮次/题号 | 首阶段未计时 token | 注入 | 第二阶段实际计时 token | 完成 token | 自动结果 |
|---:|---|---:|---:|---:|---:|---|
| 1716–1719 | 1 Mbpp/239 | 5792 | 18 | 548 | 6358 | 通过 |
| 4142–4145 | 2 Mbpp/239 | 5792 | 18 | 548 | 6358 | 通过 |
| 4521–4524 | 2 Terminal mailman 第28步 | 1149 | 18 | 204 | 1371 | Task 失败 |
| 4800–4804 | 2 Terminal reshard-c4-data 第6步 | 1329 | 18 | 466 | 1813 | Task 通过 |

四次均标记 `timing_complete=0`、prefill=n/a，decode 只覆盖第二阶段；首阶段未计时 14062 token。数量守恒，未发现此前阶段时间被当作全量速率的明示错误。仍要确保客户端聚合排除未完整计时样本，且不要为补齐时间而伪造数值。功能分支增加带 ID 的取消，内部 loop guard 触发 `gen.close()` 后可能采取更保守的缓存失效，需特别检查阶段切换首字耗时及性能。该优化待 GPU 验收，不是本轮实际结果。

### E4. 中优先级：Terminal 的自然工具标记与所要求的 JSON 发生冲突

日志第 2236、2255、2262、2266、2273、2291、4770 行一共七次 `tool_call_text_without_tools`。精确对齐到 Terminal `sparql-university` 第一轮第12、18、20、21、23、29步及第二轮第30步；均为 HTTP 200、finish=stop、工具调用原文作为普通内容保留，Trident 相应记录 `Expected a JSON command`。两轮共八次无效命令（另有第二轮 bn-fit-modify 一次普通格式错误）。`trial.json.tool_call_markup=2` 按题计数，`sections.json.terminal_markup_steps=7` 按请求步骤计数，口径不同，原始证据能闭合。没有出现未声明工具被引擎擅自转成结构化 tool_calls。原生工具调用保真门控按协议工作。

第一轮 sparql-university 最终未通过，第二轮通过。模型未遵守该任务的文本 JSON 格式，这与引擎擅自吞掉文本或调用未声明工具是不同问题。建议后续受控对照更明确的 JSON 指令、实际声明单个终端工具的实验路径及原协议，记录无效命令率和最终任务通过率。不得自动执行不符合契约的正文工具文本，也不修改既有判分。

## 6. Trident 侧主要发现

### T1. 高优先级：异步裁判复核卡在 GPQA，整卷自动测试已经完成

UI 的 `5/172` 属于自动未通过项的二次 AI 复核，不是 870 题的完成进度。`review_policy=[quick-review-v3, group/general]`，裁判使用 Magpie `group/general`，由 `trident/judge.py:27–49,92–104` 发起请求。被测引擎的 32K 上限与裁判的输出限制彼此独立；该阶段不需要继续运行本次 RTX 3080 Ti 的 qwen4_fast 实例。

18:17:55 AEST 的队列快照为 5/172、retry 3/6、最新 error_kind 为 timeout（排定 18:20:17 再试）。**18:22:41 AEST 已恢复至 running、10/172、retries=0、error_kind 缺席；18:25:03 进一步推进至 21/172，18:29:18 已至 37/172（running、retries=0、无 error_kind）。** 自动重试已经越过第六项，UI 的 retry 1/6 truncated 是较早的快照。失败收据为：

- 第 5 个未通过项，第一轮 GPQA `c4a55486de81…`，4096 token 裁判截断；已重试并写入第五票。
- 第 6 个未通过项，第一轮 GPQA `c89dfa3749cc…`，4096、8192 token 两次截断，扩大到 16384 后第三次为 timeout，18:22:41 快照中已完成该项并继续处理后续项目。

`trident/review_queue.py:272–303` 的预算增长逻辑确实生效（最高 16384）；`judge.py:37` 固定 HTTP 等待 150 秒。仅增加 token 预算可能将问题转化为超时，顺序处理导致后续题等待。候选 Trident 0.5.2 / quick-review-v4 已有证据与复核完整性改进，但 `66d03f7:trident/review_queue.py:417–451` 仍保留相同扩预算逻辑。不能把该候选称为本次截断和超时的专门修复。

建议让当前任务继续按既有规则处理，先保存最后错误身份和各次收据；Trident 团队对这两题做独立裁判最小复现，区分推理输出过长、结构化答案输出限制、响应传输时间及裁判端能力。使用有长度约束的简要裁决、合理的裁判超时、对单题退避期间是否可继续待审题的评估，并记录逐项状态。策略更改需版本化和证据摘要隔离；不要重置整卷、人工补票、改变已保存自动分或把局部过期的 UI 状态当最终结论。

### T2. 高优先级：BFCL Multi 35% 的组成与改进方向

本轮单步/并行/多轮分别 68/80、34/40、28/80，两轮每题回答字符串与判定相同；BFCL 共 574 次 HTTP 请求（80+40+454），无 length、无声明工具、无结构化 tool_calls、无思考预算分段。Multi 的 52 个失败按原始 `reference.check` 统计：不可用工具 16、格式错误 10、澄清轮提前行动 10、状态或响应不符 16。按每轮 26 败，协议类 13、实际多轮行为类 13。不可用工具类型主要是把 `function_name` 写成外层 JSON 键，实际工具名没有作为规定的单键。这与此前同卷故障类型一致。

`trident/paper_tools.py:42–50,94–154` 使用裸 JSON 列表及单键参数对象、按参考的等待轮检查是否提前行动，调用模拟器后检查状态和期望输出。单步题 `check=AST` 也会包含 JSON 解析失败。建议单独版本化实验比较：原格式、带正确/错误 JSON 例子的严格文本格式、实际声明 API tools 的多轮路径。保留 reference 不变，公布格式通过率、状态通过率及整题通过率。不得为了提升分数静默解包非法输出。具体样本如下（每个 ID 两轮均失败）：

- 不可用工具：`multi_turn_miss_param_174`、`multi_turn_long_context_112`、`multi_turn_base_99`、`multi_turn_miss_param_82`、`multi_turn_miss_param_120`、`multi_turn_miss_func_7`、`multi_turn_long_context_137`、`multi_turn_long_context_149`。
- JSON 格式：`multi_turn_miss_func_125`、`multi_turn_miss_func_137`、`multi_turn_miss_func_163`、`multi_turn_miss_param_81`、`multi_turn_miss_param_132`。
- 澄清轮提前行动：`multi_turn_miss_func_83`、`multi_turn_miss_func_24`、`multi_turn_miss_func_150`、`multi_turn_miss_func_91`、`multi_turn_miss_param_35`。
- 状态或响应不符：`multi_turn_base_181`、`multi_turn_miss_param_66`、`multi_turn_base_58`、`multi_turn_miss_param_37`、`multi_turn_long_context_172`、`multi_turn_base_151`、`multi_turn_base_9`、`multi_turn_miss_func_78`。
- 单步与并行：`simple_python_275`、`parallel_188` 含协议外文本，`irrelevance_26/188/228`、`multiple_7/8`、`parallel_31` 涉及调用集合、相关性或参数，`parallel_multiple_97` 存在百分数与小数表示约定的待核查点。两轮 70 个三类工具失败中，按这些只读分类有 30 个协议类，40 个与语义/参数/reference 不符（后一类包含上述 2 次表示约定待复核）。原始 check 计数已复算，未调用 BFCL simulator 重新评分。

### T3. 终端环境和结果留存显著改善，需复核未通过题

20 份 Terminal 证据完整保存且摘要匹配，所有任务进入 pytest 验收，`issue=None`，无待补测。两轮以前发生环境异常的 build-cython-ext 和 reshard-c4-data 本次均通过。Terminal 三项失败：第一轮 mailman、sparql-university，第二轮 mailman。保存的 pytest case 结果显示第一轮 mailman 两通过一失败（加入/公告/退订流程），第二轮三项皆失败；第一轮 sparql-university 文件存在和查询执行均通过、查询结果失败。两轮 mailman 都用完 32 步；第一轮 sparql-university 32 步，含 6 次非法命令。第二轮同题 32 步含 1 次非法命令，pytest 通过。第一轮 mailman 第 17、24 步的历史输出包含 postmap `Operation not permitted` / `PermissionError`，第二轮 verifier 出现 SMTP `Connection refused`。这是具体的环境/任务执行嫌疑，不能只依赖 `issue=None` 断言环境完全无关。建议 Trident 团队用已知正确实现独立验证同一容器的权限、离线邮件传递流程，并按同一验收器运行已知错误实现作阴性对照。正常 pytest 业务断言失败本身不能证明基础设施故障。

### T4. 数值判分格式存在复核价值

GSM8K 两轮 48/60，6 个相同失败 ID。第一轮记录中 51、191、989、684 的 `FINAL:` 行包含与参考一致的数值及单位文字（5 hours、5 pounds of insects per day、45 minutes、11 minutes），649、962 最终数值与参考不同。其中 649 的题意值得单独核查：初始 2000、之后总数为初始的 70 倍，再新增 20000，按该读法计算 160000（模型答案），参考 162000 可能把最初 2000 重复计入。962 的 600 与参考 1000 仍应按题意独立复核。当前 `trident/paper_trial.py:120–165` 只在有限显式提问格式和末尾单位类型上做规范化，这四题的末句模式未命中。有待独立语义核对单位是否正确后再进行评分器测试。保持历史正式自动分与复核独立，不能仅匹配最后数字就普遍放宽评分。本次 sections.json 已明确记录 `answer_revision=humaneval-99-exact-v1`，HumanEval/99 仍是两轮 AssertionError，不能继续把该题失败都归咎于旧参考精度问题。应按修订版实际用例复核。HumanEval 两轮共 6 败，其中 2 次真实截断、4 次 AssertionError；MBPP 14 败，其中 6 次 AssertionError、6 次 TypeError、2 次 ValueError；LiveCodeBench 30 败，其中 22 次输出不符、8 次执行失败。这些是已保存验收器分类，并非本次重新运行程序的结果。候选 Trident 0.5.2 (`66d03f7`) 有 LiveCodeBench 累计超时、执行失败细分类和沙箱异常收据修复，也补充了部分纯数学语法规范化；未发现其扩展了上述四种单位识别，因此两类工作应分别验证。Go Agent 的 3 次失败分别为第一轮 task-05、两轮 go-palindrome-products，均用完 3 次尝试；后者每轮第一步违反现有 Go 文件替换 JSON 约定，后两步测试未通过。第二轮 task-05 修订后通过，不足以认定引擎不确定。

### T5. 参考答案与指令遵循边界

- MMLU-Pro/3801 两轮模型选择 F、参考 A。按题面 5 L 燃料、0.67 g/cc、C7H16 完全燃烧每摩尔生成 8 摩尔水，约 3350 g 燃料 / 100.2 g/mol × 8 × 18 g/mol ≈ 4814 g 水，即约 4.8 L，对应 F 的 5.0 L；参考 A 为 603.0 g，漏乘生成水的化学计量系数且单位不符。属于强参考答案错误候选（答卷第 38、473 行），建议 Trident 按既有版本化修订参考流程独立验收，保持原始参考和成绩。
- MBPP/415 两轮验收器均记录输出 `(4000000,4000000)`、期望 `(3000000,4000000)`，需核对隐藏测试输入是否允许两个相同值的不同数组元素；不能仅凭此消息断定候选正确或参考错误。HumanEval/145 的题面示例涉及带符号的数字和与并列顺序，保存的程序用了 abs，不能只凭 AssertionError 指认评分器故障。
- IFEval/2216 输出大写 P.P.S 与全小写约束不符。直接核对安装的 `evalscope/benchmarks/ifeval/instructions.py:659–678`，postscript 检查先转小写，因此可以使用小写形式满足检查，并非不可满足的评分器冲突。IFEval/3035 的输出采用 `additionalProperties`、`exclusiveMinimum` 两个驼峰 JSON Schema 字段违反全小写要求；需判断可否用其它合法 schema 满足题意，当前不定性为评分 bug。IFBench/197 可作为词数边界和分词规则的诊断样本，不直接重算得分。

证据读取限制：原始参考题库和已保存验证收据足以确认本报告列出的格式、化学计量、任务及传输边界，无法替代完整语义审查、真实容器验收或逐个重跑评分器。Trident 在运行记录中保存平台、评分、参考版本和镜像，未固定实际执行源码 commit；本报告核对本机 v0.5.1 源码及候选 0.5.2 commit，不宣称部署源码已逐字校验。

## 7. 后续推进原则

先处理 Trident 复核阻塞及离线评分器样本，保存本轮结果。qwen4_fast 侧重点是 HumanEval/118 的正文退化诊断、思考预算对照、阶段计时和新取消状态的性能/正确性。BFCL 应区分文本协议能力与声明工具能力。其它固定 greedy 题可作为候选 GPU 回归的稳定样本池。

本轮没有运行新引擎。下一阶段由用户安排 GPU 验收，届时才运行独立候选 `fix/gray-m-audit2` 的既定 Gate A/B、RNG 续接、取消状态、长上下文、质量、性能和三套 API 联调。

## 8. 2026-12-20 联合整改与后续验收（阶段更新）

- 本机 GPU 的第二轮审计修复已通过门槛，`fix/gray-m-audit2` 的十个本地提交快进至 `dev@931f023`。原工作树三份启动脚本与 B4 draft-cache 专用期望通过摘要校验及三方恢复保留，未推送、未发布新版引擎。GSM8K 严格评分口径重新实测基线及候选均 189/200，旧宽松口径 195/200 保留；HumanEval 均 150/164，364 条逐题结果与 token 数一致。12 组 board/boundary/261454-token 输入和三模式均 0-diff。详细证据见 `benchmarks/gray_m_audit2/verification.log`。
- Trident 已在旧队列 65 票后的可恢复事务边界切换至 `main@66d03f7`、0.5.2。旧票前缀、870 条原始答卷摘要、自动均分 81.78 与 Arena 文件均没有变化；真实后台后续复核在继续。候选 0.5.3/v4.4 在独立工作树 `fix/standard-a-review`，330 条选择/数学样本只出现预期 10 条纠正，235 项 CPU/隔离测试通过，并通过 172 票模拟断点恢复；21:10 真实复核已完成 172 张票，状态为 `uncertain / legacy_tool_audit`，第 25、29 票仍待独立复核，Mailman 存疑保留；答卷摘要、旧票前缀及 Arena 自动分再次核对一致。0.5.3 未部署。
- HumanEval/118 在旧版和已验收候选各跑 `nospec`、`dflash2`、`hybrid`，6 次均与历史 partial 逐字相同、32768 token length、298 处连续单字符增长。诊断分支 `fix/standard-a-diagnostics` 新增仅告警的有界增长尾部检测及原生取消阶段的实际计时，真实 GPU 测得告警而输出不变；nospec 8/8 原生/可见 token 恢复完整计时，投机模式 12/8 保留独立原生耗时且仍标为不完整。诊断分支 Gate A/B 以及 408 项 CPU 回归（2 跳过）通过，未合入或部署。
- 已在 docker1 复现既有 MBPP/HumanEval 解释器内部 verdict 通道可被恶意程序内省伪造的合成问题。本轮 200 条历史代码正文的已知特征静态扫描无命中，不做历史改分；可信测试进程/候选进程隔离设计待独立评估和验证。Mailman/SPARQL 参考解与空白对照、四道 LCB 错题两次回放均已归档。
- 已完成数据和候选补丁存于私有 `logs/standard-a-joint-261220/`，原有 `logs/archive-261220/` 未改写。17 题思考预算对照已完成：16K 为 GPQA 1/4、LCB 4/13；24K 为 2/4、4/13；无正预算为 1/4、2/13（其中 12/17 达到输出上限）。无正预算仍启用服务的答复空间保留和循环守卫，并非禁止强制结束思考。16K 的 17 条正文均逐字复现历史结果；24K 出现改善和退化。样本量小，不宜推广为整体准确率。BFCL Multi 三组各 40 题均已完成：原提示 14/40，严格 JSON 25/40，原生工具 17/40；相对原提示分别改善/退化 14/3 和 9/6 题。原提示逐题判定与历史一致；三组均无 length 截断。这是独立诊断结果，不写正式成绩。用户在实验过程中将 GPU 功耗上限设为 250 W；20:30 本机只读查询为上限 250 W、功耗 249.21 W、GPU 温度 63.66°C。调整的精确时刻未记录，因此跨组墙钟和吞吐量不作受控性能比较；此前与此刻的温度或功耗不可推断。21:09 GPU 实验结束，21:10 查询为功耗 27.53 W、温度 42.62°C，功耗上限仍为 250 W。