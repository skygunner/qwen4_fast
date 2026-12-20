# Gray M 第二轮独立审计（2026-12-20）

审计对象为 `dev` 的 `b0ddd4171d903fe6201dd4cac3bab6ff82d36d20`（标签 `261220-b0ddd41`）。本记录描述该基线及当时发现的问题，不表示问题已修复。当前本地 `tests/check_iq_draft_cache.py` 有单独的 B4 改动，不属于该提交。

本轮以七个并行分区检查 IQ、Blackwell、Metal、服务协议、评测训练、安装发布和用户界面；主审复核重要路径。图谱早于该基线，结论以当前源码为准。未使用 GPU，未连接运行中的推理服务，未进行硬件推理、真实训练或正在进行的能力测试复算。本文中的 CPU 复现使用模拟输入，不代表真实模型输出一定触发。

## 审计结论与处置顺序

优先修复在线评测的异常结束判定、采样参数及生成历史一致性，随后处理 API、多模态、启动和用户配置问题。模型复用与实际 KV 精度应在跨配置对比时特别留意。这里的优先级是审计时的风险排序，不代表确认已影响某次实测。

### P0：可能造成错误验收或执行语义

1. **在线评测对流中断和错误事件放行。** `tools/eval_quality_suite.py:93-152` 默认结束原因是 `stop`，没有验证结束事件；`tools/eval_accuracy_a2a.py:102-124` 同样接受提前 EOF。CPU 模拟中，答案后 EOF 或 error 可被 GPQA 判正确；仅 error 的空工具调用可被 BFCL irrelevance 判正确。建议要求明确完成事件并将传输/引擎错误作为评测失败；新增异常 EOF、error、缺少结束事件的回归。
2. **GPQA 可以用思考内容计分。** `tools/eval_quality_suite.py:236-243` 在正文无答案时提取 reasoning，`finish_reason=length` 仍可计正确。CPU 模拟中 reasoning 为 `Answer: A`、正文为空、截断时判为正确。已有两份收据分别含 4/198、7/198 个“截断且正确”样本：若统一将截断计错，32K sampled 为 163/198（82.32%），8K greedy 为 142/198（71.72%）。原收据未记录答案来源，不能断言这些样本均被误判，也不能直接替换原成绩。应记录答案来源、结束状态，分别报告正式答案与诊断结果。
3. **优化模式可使回归假通过。** `tests/check_prefill_parity.py:26-33` 等检查依赖 `assert`，`PYTHONOPTIMIZE=1` 或 `python -O` 会移除判断。CPU 模拟空输出时普通模式失败，而 `-O` 打印 11 组 PASS。应在验收入口禁止优化模式，并对关键检查使用显式失败。没有证据表明历史 GPU 验收使用了优化模式。
4. **常驻服务复用未核对模型配置。** `tools/scaffold.py:1012-1015,2405-2441` 只检查健康状态，复用前已保存请求配置。CPU mock 中请求 IQ3_XXS 复用了 NVFP4 服务。比较模型、精度、权重和配置时应核验实际运行实例；不一致应报错，不能自动结束已有服务。
5. **多阶段生成重置输出惩罚历史。** `tools/serve.py:2246-2249` 将第一阶段输出拼进第二阶段 prompt；`csrc/sampling.cuh:45-67` 每次初始化清空生成计数。CPU mock 确认三种 API 均执行阶段切换；源码表明 presence/frequency 对前一阶段输出的计数丢失，repetition 仍可从 prompt 看到这些 token。固定 seed 也重新初始化随机流，但相同请求仍可能可复现；不可把它等同于连续随机流。应保存请求级历史并验证两个阶段及采样边界；实际模型影响待 GPU 验证。

### P1：正确性与运行可靠性

6. **明确温度被改写。** `tools/serve.py:2212-2219` 用值 `1.0` 推断默认温度。CPU mock 中显式 `temperature=1.0`、无正数 thinking budget 且触发回答预留时，阶段一为 1.0、阶段二为 0.7；三个 API 均受影响。应保留请求是否显式指定温度。
7. **KV 类型可能静默回退。** `tools/serve.py:4584,639-685` 接受多后端统一枚举；IQ `csrc/engine_iq.cu:4833-4837` 和 Metal `csrc/metal/engine_metal.mm:2205-2210` 将不认识的 `fp8` 回退为 auto，服务说明仍可能显示请求值；Blackwell 的 `int8` 则会拒绝。命令构造已 CPU 模拟，原生结果为源码级判断。应按后端校验并报告实际配置。
8. **工具参数可包含非有限数或重复键。** `tools/serve.py:739-843` 对 `NaN`、`1e400` 可生成非标准 JSON 数值，对重复参数保留最后一个。真实 tokenizer 与模拟 worker 在三种 API 的同步和流式路径复现。应拒绝非有限数及重复参数，依现有契约回填无法解析的原文。
9. **BFCL 类型匹配不严格。** `tools/eval_quality_suite.py:548-568` 先做 Python 相等比较，`true==1`、`false==0`；数值容差也可能让相邻的大整数相等。CPU 已复现含嵌套列表/对象的例子。应区分布尔、整数、浮点类型，并仅对适用场景设置容差。
10. **GSM8K 解析截取部分数字或过程数字。** `tools/eval_accuracy.py:179-195` 和 `tools/eval_accuracy_a2a.py:127-140` 将 `#### 12/13`、`#### 12e3` 提取为 12，也可能把未完成答案中的最后数字计分。CPU 已复现。正式门禁应匹配完整答案，宽松提取另作诊断；本轮未复算历史 195/200。
11. **负 seed 在 API 和原生 IPC 间不兼容。** `tools/serve.py:1632-1660` 接受负数并原样发送；`csrc/engine_iq.cu:4993-4998` 与 `csrc/engine.cu:5932-5937` 使用无符号 `from_chars`。Python IPC mock 和宿主编译期断言验证了拒绝负值。应统一范围或按约定转换，并覆盖各 IPC 格式。
12. **非流式断连仍可能占用引擎。** `tools/serve.py:3472-3484,4015-4026,4442-4447` 中 Chat 非流式检查断开，Messages 和 Responses 的对应路径未同样检查；CPU mock 已复现。长 Prefill 的取消响应也需另行设计。应统一断连检查并在安全边界释放 worker。
13. **停止词提前结束时，缺失计时被填成零。** `tools/serve.py:4165,4316-4337,4394,4510-4549` 初始化计时值，在未收到 DONE 时仍报告零速度和默认接受率；Chat 同步/流式 CPU mock 已复现。应保留消费 token 数，省略缺失指标并标明覆盖不完整。
14. **不支持的媒体可能被静默丢弃。** `tools/serve.py:207-236,3367-3383,3764-3780` 对某些远程图片输入返回 200，但 Messages 丢弃图片、Responses 将描述转换为文本；count_tokens 只统计文字。CPU mock 已复现。应先识别媒体类型，再明确拒绝不支持的输入。
15. **工具历史的错误状态和部分工具格式丢失。** `tools/serve.py:1071-1106,3830-3846` 未传递 Anthropic `tool_result.is_error`，部分跨协议工具格式被接受后未进入模板。真实 tokenizer 和 CPU mock 已复现。应保留错误状态；无法转换的格式应明确拒绝。
16. **聊天压缩接受截断摘要或异常 EOF。** `tools/chat_ui.html:3348-3410,4194-4227,1994-2008` 在 length 或 EOF 后仍可保存非空摘要并用其替代后续上下文。Node 内存模拟已复现；原聊天记录及撤销能力仍保留。应仅在确认正常完成后应用压缩。
17. **启动超时可能遗留后台进程。** `tools/scaffold.py:1033-1089` 在 240 秒超时后退出，未停止或登记本次创建但仍存活的进程。CPU mock 已复现清理路径缺失。应安全管理已确认属于本次启动的进程或登记其状态。
18. **dry-run 改写用户状态及启动器。** `tools/scaffold.py:2253-2279,2409-2428` 在 dry-run 分支前保存状态并写 CLI shim；模拟确认有写入调用。Windows 桌面启动器同样覆盖已有目标（`deploy.ps1:446-453`），未在 Windows 实机验证。应将全局写入移出 dry-run，并保护已有自定义文件。

### P2：平台一致性与训练

19. **Metal Q4IQ 读取校验落后于 CUDA IQ。** `csrc/metal/engine_metal.mm:66-106` 与 `csrc/engine_iq.cu:191-225` 相比缺少版本、文件大小、目录、重复名、tensor extent 和 seek 检查。源码确认；未在 Apple Silicon 实机运行。建议共享格式校验并加入 CPU fixture。
20. **训练模拟参数和尾批梯度需核对。** `tools/train_dflash2_pro.py:546-564,794-800` 模拟 tree temperature 为 1.5，而 CUDA IQ greedy/sampling 默认分别为 1.25/1.60，Blackwell greedy 为 1.25；checkpoint 按模拟指标选择，未证明真实排序反转。`tools/train_dflash2_pro.py:829-869` 最后不足 `grad_accum` 的批次仍除以完整累积数。应统一目标配置、正确处理尾批并在真实训练后测量接受率。

## 其他观察

- `install.sh:22` 忽略 `git pull` 失败；非 Git Windows 安装的 launcher 来自 main，二进制来自 release（`deploy.ps1:193,249-265,319`），需留意版本漂移。
- `deploy.sh:592` 有 ShellCheck SC2337 警告；`tools/serve.py:4647-4668` 重复验证 `--iq-model`。
- `tools/eval_quality_suite.py:742-814` 对未知 benchmark 可零任务完成；`tools/check_disconnect_cancel.py:56-110` 可能将首个 HTTP 400 当成已建立的阻塞流；均经 CPU mock 确认。
- IQ/Metal 直接 CLI 的非法模式及 Metal DIFF 退出状态需要与外层验收器一起核对；`tools/serve.py:3760-3762` 的 Anthropic SSE close 异常可使 active_requests 留为 1（CPU mock）。
- `tools/chat_ui.html:3842-3857` 删除图片/视频后未立即更新上下文估算；`docs/BENCHMARKS.md:203-211` 的 8K greedy 引言和 32K sampled 主结果容易混淆；`readme-fork.md:59` 的循环识别表述需要更新。
- 工作区的 B4 测试改动期望重复 4608 token 时复用 4608；当前 dev 基线使用 4096 的检查点（`csrc/engine_iq.cu:3855-3860`）。原有本地修改未被覆盖。

## 排除和证据边界

IndexedDB 会话丢失的子审计判断经 Node mock 读回会话和项目后排除。IQ 取消后必然进入尾部解码的判断因循环与尾部容量条件互斥而排除。Raw Top-64 的全词表差异已在 `docs/sampling.md` 披露，不作为本轮新问题。历史 GPQA 收据没有完整答案来源，不能把所有截断正确项定性为误判。

本轮执行 147 项服务端纯内存测试及 18 项补充 CPU 单元测试，均通过；76 个 Python 文件及六个 Bash 脚本语法检查通过。CPU CLI、GGUF harness 和带内存 dispatch 声明替身的 Metal PLE harness 完成语法检查；ShellCheck 报告上述一项警告。使用真实 Qwen4 tokenizer 做了 CPU 模板和历史检查；Node 内存模拟检查了 IndexedDB 和 SSE 压缩。未运行 Web 类型检查或构建，未验证 CUDA 数值、Windows NVIDIA、Apple Silicon、Blackwell 硬件或真实训练。所有 GPU 回归和修复验收须待设备空闲后单独安排。
