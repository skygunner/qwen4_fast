# qwen4_fast 独立审计与复核 · 2026-12-20

审计基线为 `dev` 的 `798b15c2c680b25e3b8bd45f42f79deb632c5b43`。本文冻结修复前的结论，行号按该版定位。后续补丁和实机结果应另行验收，不应用修复后的代码反推原始表现。长测见 [Standard-A 日志复核](benchmark-qa-report-261220.md)。

## 范围与结论

主审与九个分区审查覆盖 CUDA IQ、Blackwell、Metal、权重及 PLE、服务与 UI、安装发布、训练、评测与原生测试。基线有 1,128 个跟踪文件，工作树另有三份启动脚本和 `tests/check_iq_draft_cache.py` 的本地修改。后者含 B4 相关差异。代码图对服务端有版本漂移，CUDA 调用解析有缺口，结论以源文件和复现实验为准。未逐行证明全部 kernel 正确。

风险最高的组合是验收入口可假通过，服务层可把截断调用当成完整操作，评测机可能直接执行不可信代码。优先修正这些条件，再验收采样和数值行为。以下用 **复现** 表示隔离实验触发过，**静态** 表示代码路径或数学反例成立，**待实机** 表示仍需量化实际影响。

## 验收与评测

1. **P0 · 复现** `tests/run_dev_regression.sh:30,43,56,71`。将 BIN 指向不可执行文件，gpu、quality、b4 均能打印 FAIL 后退出 0 并报告 PASS。前置条件和零用例应失败。固定的 `/tmp/devreg-out` 与 `tests/check_kv_resident.py:242` 的独占建目录冲突，重复运行需独立输出目录。
2. **P0 · 复现** `tools/eval_engine.py:97–110` 只比较共有前缀，`[1,2]` 对 `[1]` 报 100%。`tools/bench_iq_3090_4070.py:106–113,186–225` 可打印 DIFF 或检索失败后成功退出。缺失、长度与内容均须严格检查。IQ 的 `both` 不含 hybrid，三模式需显式覆盖。
3. **P0 · 复现** `tools/eval_accuracy.py:270–310,354–396,475–484`。两配置均无输出时准确率为零，exact_vs_ref 仍为 1/1。首配置与自身比较不能标成独立对照。检查题数、非空输出、错误退出和质量基线。没有比较基准时清楚区分测量与验收。
4. **P0 · 静态** `tools/eval_accuracy.py:173–219` 的子进程超时不隔离文件、网络和用户权限。`tools/eval_quality_suite.py:310–370` 还会反序列化下载的 pickle。应限制输入格式，拒绝可执行载荷，使用独立受限的执行环境。不得将超时包装描述为安全沙箱。
5. **P1 · 复现** `tools/eval_quality_suite.py:617` 按首个可匹配候选贪心分配，同一组调用交换顺序可得相反结论。应找完整一对一匹配。`tools/eval_accuracy_a2a.py:178` 和数字归一化路径的六位有效数字会合并不同结果，如 1.234567 与 1.234568。保留十进制精度。此评分器与 Trident 独立。
6. **P1 · 复现或静态** `tests/test_serve_log_tee.py:113–117` 的空集合断言在排空线程被禁用时仍通过。`tests/check_iq_vision_rope.py:27–36` 只验证非空与 DONE 自洽。CLI 正例须检查退出、预期输出，不能仅排除 ERROR。`tests/check_topk.cu` 没有完整拒绝采样分布对照。

## API 与引擎通信

1. **P0 · 复现** `tools/serve.py:4586,4620–4633` 将原始 argv 写入文件。分离和等号两种命令行密钥都会进入镜像，空日志路径也未按帮助关闭。用合成值验证，未证明现有实例泄漏。另有本地启动脚本携带敏感配置，不应提交。
2. **P0 · 复现** `tools/serve.py:2740–2750` 后定义的 `_has_valid_key` 覆盖常量时间比较。保留单份有效实现，覆盖非 ASCII 和两种鉴权头。没有远程密钥恢复证据。
3. **P0 · 复现** `tools/serve.py:794–811,887–894,3408–3420,3835–3844,4496–4503`。声明过的函数在参数被截断时可结构化成空参数调用。Responses 总体 incomplete 但调用项 completed。必须区分合法无参函数和不完整参数，保留原文、终止原因及合法调用的原始顺序。
4. **P1 · 复现** `tools/serve.py:3408–3414,4212–4220,4496–4503`。未声明工具块夹在 A、B 间，Chat 与 Messages 非流式将块移到 AB 后。空块或单起始标记可丢失，原文回填会绕过停止词。六条返回路径应在原位置门控并一致过滤可见文本。
5. **P1 · 复现** `tools/serve.py:3661–3686,3785–3878`。Responses worker 抛 ValueError 或 RuntimeError 时已返回 400/500，finally 再抛未初始化变量错误，active_requests 留在 1。流与非流的 reasoning 和 function_call 顺序不同。传回 reasoning 历史项会新增空 user 消息，真实 tokenizer 对照 38→43 token。应正确保留历史函数的名称、参数和调用 ID。
6. **P0 · 复现** `tools/serve.py:2185–2211,3742–3751,4505–4515`。模拟循环正好在第 96 个 token 触发，上限 96 或 97 时已经返回 96 个思考 token，三接口报 0，Responses 报 completed。95、98 作对照。生成器缺 DONE 时须保留已发送数量与未完成原因，不能伪造耗时。
7. **P1 · 复现** `tools/serve.py:2083–2099,2640–2651`。关闭 loop guard 会连带绕过回答预留。上限 128、预留 512 的模拟请求从 64+63 两阶段退化为 128 个思考 token 无正文。分别传入思考状态和策略。
8. **P1 · 复现** `tools/serve.py:2217–2237` 与 `csrc/engine_iq.cu:5187–5196` 的速率口径不同。两阶段各 2、5 token，10、20 ms，排除每阶段首 token 后应为 166.67 tok/s，旧合并为 155.56。区分阶段覆盖和缺失计时。
9. **P1 · 复现** `tools/serve.py:3274,3439,3631`。窗口 64、输入 40、安全余量 16、请求 32，实际只能输出 8 时，Anthropic 将容量耗尽报为 end_turn。应使用与引擎一致的有效上限。
10. **P1 · IPC 复现，视觉实机待验** `tools/serve.py:1440–1516` 与 `csrc/engine_iq.cu:5103–5128`。IMG 后增量前缀校验失败，完整重试重复发送 IMG，native 待处理组可能残留。需按请求消耗或清除。另用真实 tokenizer 和同一合成 PNG，image_url 成功，input_image 在媒体收集和模板之间丢失占位，返回 400。
11. **P1 · 复现** 引擎 stderr 输出目标写入失败会中断排空线程，模拟三行只消费一行。保留持续排空、隔离失败目标并绑定本次子进程。尚无实际引擎死锁证据。

## 原生推理、数据和训练

- **P0 · 数学反例，影响待实机** `csrc/sampling.cuh:14–33,366–421`、`csrc/engine_iq.cu:4558–4572`、`csrc/engine.cu:3371–3402`。原始前 64 名均已出现，分数 10.0–10.9，第 65 名新词 9.9。前者减去 1.5 后应由第 65 名胜出，但后施加惩罚已排除了它。负惩罚同样能提升候选集外的词。top_k=0 和大于 64 的请求也受 64 限制。显式定义候选范围，独立验证全词表惩罚与分布，不能仅依赖三模式共同使用同一算法的 0-diff。
- **P1 · 静态，待实机** `csrc/engine_iq.cu:4063,4221`、`csrc/metal/engine_metal.mm:1790,1833`。直接 CLI 剩余 8 行时投机循环可能早于 nospec 结束，stdin 通常留 16。需要安全单步尾部或统一容量契约。
- **P1 · 静态** `csrc/metal/engine_metal.mm:746–819,2265`。最低 256 槽可能突破预算，空间不足应拒绝。Metal 只识别 GEN，服务不应丢弃显式采样或向它发送 GEN_S。`Makefile.metal` 缺 `sam_lookup.hpp` 重建依赖。
- **P1 · 读取复现** `tools/pack_gguf_iq.py:294–359,500–524`。声明 16 字节的 tensor 从 8 字节缓冲区返回短读，形状与数据可能不一致。校验范围、异常处理和同目录原子替换。直接 PLE I/O 跨块读取的统计需按实际请求字节检查。
- **P1 · 静态** `tools/train_dflash2_pro.py:782–865`。初始最佳分未配套保存权重，空输出目录可能导出更差终态。保留初始候选，避免陈旧目录混入。采样轨迹发生分叉后复用记录的教师状态只能作条件估计，须重新校准接受率。

## 安装、配置和 UI

- **P1 · 复现** `tools/scaffold.py:133–141,284–294,323–420,451–479`。非法 JSON 被当成空配置，固定备份可被覆盖。Hermes 标量 model 出现重复键，块状 model 丢兄弟字段。解析失败应保留原文件，写入采用可恢复、非破坏性合并。
- **P1 · 静态** fork 的 `main` 跟随上游。README 默认安装链进入上游。Gray L 专用预发布包与通用稳定版命名、平台和工具链不能直接互换。Windows 脚本与二进制可能来自不同 ref。`tools/scaffold.py:2081–2108` 多文件升级失败缺整体回滚。应绑定版本、先验证后替换，保留恢复路径。
- **P1 · 复现** `tools/chat_ui.html:3592–3606,3664–3670,3723–3747` 全局附件备份被下一条排队消息覆盖，上一条失败会把已排队图片又恢复到编辑器。使用逐消息备份。
- **P1 · 复现** `tools/generate_bench_artifacts.py:315–519` 内存重建仅 19/22 项，缺 rtx3070、rtx4070、rtx3090_ud_iq4xs，5090 两档和 M2 Pro 的部分测量或口径变化。避免覆盖已有可信记录。`web/src/App.tsx:270` 与 `Benchmarks.tsx:270,794` 把 sampled GPQA 一并称作 greedy，缺 HE 分数的卡上也会出现固定质量比较。
- **文档** README、readme-fork、CHANGELOG 的灰度版本和补测状态过时。缓存自动槽位、Anthropic timings、Responses 事件顺序、主动联网搜索与回归项数需要同步。中英文 README 的 AGENTS 链接及 `benchmarks/fastcache-next/s0-recheck/ACCEPTANCE.md` 两处忽略日志链接均无法从公开提交树访问。

## 撤销的结论与验收边界

`BaseHTTPRequestHandler.send_header` 在发送 Connection close 时设置关闭标志，旧报告所述请求走私没有成立。IndexedDB 模拟加载能读回各一条会话与项目。未证实远程计时提取密钥、默认安装必然混用版本、GNU tar 必然越界写入、重启后排空线程已串读。不可根据这些推断修改正常行为。

基线检查包括 70 个 Python 源、19 份 Shell、213 个 JSON/JSONL、5 个 C++ 测试语法、2 段内联 JS、7 个 TS/TSX，以及 52 份 Markdown 的 331 个链接。隔离服务测试 153 项、启动鉴权 4 项通过，Thinking Budget 33 通过、1 跳过。历史 [CI 50498377097](https://github.com/skygunner/qwen4_fast/actions/runs/50498377097) 四作业成功，两个 Python 套件共 271 项含 9 个跳过，图像 5、视频 3、历史对照 1。Linux 无 Apple dispatch 头文件。审计时未占用测试中的 GPU。

源文件复查与 CPU 调度模型覆盖 589,824 个文本批次组合。复算保存的跨 PF 摘要得到 72/72 序列、900/900 状态相等，固定缓存性能表 84 行均同 ID，GSM8K 基线与候选各 195/200，24,107 个输出 ID 对应的逐题摘要一致。四组 Gray K/L 历史样本各 36 流、每流 128 ID，重读数组相等。历史证据不证明全分布正确，也不能关闭逐步 Decode 与完整 Prefill 数值差异研究。原生改动应保留同工具链基线，检查三模式、跨 PF、长上下文、质量、采样分布、栈与 spill。

## 修复验收记录（2026-12-20）

候选工作树 `fix/audit-261220` 从上述审计基线构建。原有启动脚本、模型和引擎二进制均保留。私有证据根目录 `logs/qa-261220/`（目录权限 0700）保存编译资源、逐 token 比对、质量 JSON、IPC 和单元测试日志。该记录描述修复后的行为，前文保留原始审计基线。

- 三接口同步和 SSE 的工具调用、停止词、Responses 历史与错误清理、思考预算和循环、计时覆盖、鉴权及日志已补回归。截断及未声明的调用以原文保留，输出状态反映真实结束原因；图像请求与原生拒绝后清理兼容。
- 评测入口检查非空、完整、等长 token 和真实质量阈值。生成 Python 的离线执行需 Bubblewrap，隔离缺失时失败；生成项目的绝对路径、盘符及目录穿越输入在写入前拒绝。LCB 仅接收 JSON 或受限的 pickle 字符串内容。BFCL 一对一匹配及精确十进制比较仅涉及本仓库评分器。
- IQ 和 Metal 的 speculative 上下文尾端改用安全单步，Metal 采样参数及内存边界有显式校验。Top-64 的生产计算保持相同，候选范围与 rank 65 反例写入 [采样契约](docs/sampling.md)。RTX 3080 Ti 上两种投机模式各通过九个上下文边界，温度 0 与 0.7 均验收。旧同工具链二进制复现剩两槽时 nospec `[370,256]`、spec `[370]`（`tail-base-counterexample.log`）。Top-64、并发并列分数及固定随机分布检查通过（`tail*.log`、`topk*.log`）。
- CUDA 12.8 IQ 的 sm_86、sm_89、sm_120a 分别编译成功。各 711 个函数的 register/stack 和 ptxas spill 记录与同工具链基线逐项相同。sm_86/89 无栈与 spill；sm_120a 基线与候选均有 19 个非零栈、16 个 spill 函数。这仍是既有架构限制（`base-*.res/.build`、`fix-*.res/.build`）。
- GPU 同一模型与 11 个 board、一个长输入样本，新旧三模式 36 条流共 4608 个 ID 完全一致。261454-token 口令命中，前缀缓存计数分别为 0/261454、258048/3406、258048/3406（`baseline.ids.json`、`candidate.ids.json`、`compare.log`）。两组 board 和 4608/13000-token 门禁均通过。
- Gate B：GSM8K 195/200，错误题号 12、30、87、119、163 与历史基线一致；HumanEval 150/164。原始 JSON 和日志保存在 `quality/`，两项达到指定历史最低线。没有以评分相同宣称 364 题逐 ID 一致。长测预算 A/B 及重放见 [Standard-A 复核](benchmark-qa-report-261220.md)。
- 最终固定脚本 `gpu-final.status` 返回 RESULT: PASS。PF4096/PF8192 11 对、前缀缓存关闭/开启/整块、PLE RAM/Direct 八配置各九流、KV 驻留 0/16384 的 21 条请求和视觉 prefix/RoPE 全部通过。首次 GPU 档 KV 测试误拒带扩展字段的合法 DONE；原保存数据重解析通过，修正后两档完整复跑通过。首次运行期间编辑脚本还造成末尾语法读取错误，二次保持校验和不变。完整原始日志见 `gpu-full/` 和 `gpu-final/`。
- PLE 行测试覆盖 IQ4_NL/Q8_0/BF16 的跨块、重复行、EOF、缓存转移及 statx 检查，复查未发现原有统计少计（`ple.log`）。GGUF 转换 11 项合成用例在普通和优化 Python 下通过，读取真实 PLE 和 mmproj 文件头通过（`pack-test.log`、`pack-real-headers.log`），未重打完整模型。
- 训练初始化权重在训练前保存，只以一致的分数和损失排序替换，拒绝含旧结果的输出目录。教师轨迹的模拟接受率为条件估计；本轮未执行真实训练。网页排队附件测试覆盖失败、切换聊天、编辑器草稿和附件 ID。
- Scaffold 的配置合并拒绝无效或歧义 JSON，备份采用不覆盖已有备份的名称；Hermes 模型设置保留其他配置和注释，超出支持结构时退出。多文件升级有预检与逆序回滚，回滚失败保留恢复目录。合成配置与更新故障注入测试通过。Windows PowerShell 一键安装的源码、资产和版本绑定仍需在 Windows 环境专门验证；灰度文档明确要求手工选择同 tag 的校验包与服务源码。
- Benchmark 生成以现有发布记录为基线，已有 ID 的冲突报告差异，新 ID 才追加。22/22 条记录逐字节保留，连续生成结果一致。网页按实测 HumanEval 展示，缺测明确，GPQA 标为 sampled；TypeScript 类型检查和 22 配置的 React 服务端渲染验证通过。
- 最终 CPU 入口 329 项中 328 通过、1 跳过（当前环境无 NumPy）；独立含 NumPy 权重打包 11/11。隔离环境真实验证宿主监听端口不可达且 fork 被拒。思考预算套件另有 33 通过、1 跳过。独立服务审查发现 Anthropic 流式在 stop 前缀与工具之间多开文本块，已合并为与同步一致，并新增回归；`cpu-final-check/unittest.log`、`budget-final.log`、`sandbox-boundaries.log`。

候选真实 localhost HTTP 冒烟也通过（`http-final.status`、`http-final-engine.log`、`http-final-vision-cache.log`）。三种接口同步与 SSE 各生成 20 token 并正常终止；非本地域名 Host 未鉴权时 401，Bearer 和 x-api-key 均 200，遥测报告 Top-64。第一次图片探测误将 Responses 视为支持视觉；该接口仍明确返回 400。Chat 的 `input_image` 别名实测成功，其后文本请求正常。独立视觉缓存脚本红、蓝、红及两次纯文本 OK 均命中，服务 SIGINT 正常退出 0，合成密钥未出现在日志，GPU 恢复空闲。

默认 GPU 档还列出需探针二进制的 draft-cache 和需单独 RAM/direct 画像日志的 ple-profile 跳过。未执行 B4 专项、Metal/macOS、Windows GPU、Blackwell 原生硬件、完整模型重打包或训练。Windows 一键安装的版本绑定需要单独整改，灰度安装文档已提供同 tag 的路径。现有 `main`、`dev`、`b4` 引用未改变，候选二进制独立保存，无部署或提交。

Trident 端的评分、请求队列、原始数据和人工补记没有更改。
