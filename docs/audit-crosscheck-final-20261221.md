# qwen4_fast 两份审计交叉核对 · 最终裁定（2026-12-21）

核对基线：`dev` @ `ecd99e7`（与两份报告一致；`git diff` 仅个人 192k 启动脚本有未提交改动，产品源码未变）。

- **报告 A**：`docs/audit-review-20261221.md`（本机第一轮，CLI 索引 + 文档通读 + CPU 回归 + 高风险路径审计）。
- **报告 B**：`/tmp/q4-audit-ecd99e7.ZunwZWW6/audit-output/qwen4-fast-audit-20261221.md`（另一 agent，主审 + 九分区，20 主题）。

本最终报告对 B 的 20 个主题与文档指控逐项复核（能 CPU 复现的实测，其余源码静态确认），并与 A 合并、剔除误判。证据级别：**复现**＝本机 CPU 实验触发；**静态**＝源码可确定的危险路径；**待实机**＝需 GPU/Apple/Windows/Blackwell。本次未改任何产品源码，复现脚本仅在 `.temp/`。

> 注：下文用全角＜＞表示 XML 闭合标签，避免与渲染冲突。

## 一、逐项裁定

### P0

| 编号 | 指控 | 裁定 | 证据 |
|---|---|---|---|
| 01 | Gate A 接受缺完整性证据的输出 | **成立（复现）+ 一处夸大** | `verify_engine_output("ALL_NOSPEC_IDS:1\nALL_DFLASH2_IDS:1\n","both",1)` 实测**接受**（无统计行/声明 token 数/结束记录也过）。**夸大点**：`eval_longctx` 整体 RESULT 还需 needle 命中，截断 1-token 流会因 needle FAIL 而整体失败——“短流通过长上下文对拍”仅对 parity 子项成立，非整体门禁。`run_dev_regression` quality 档只信 `QUALITY GATE: PASS` sentinel 属实 |
| 02 | 评测给未完成生成计分 | **部分成立 + 一处误判** | LCB：`run_lcb` 对 `finish_reason=length` 仍调 `grade_lcb_problem` 计分（只统计 truncated 不排除）→**成立**；BFCL 已排除 length（不一致）。native HumanEval 无 finish_reason 概念→**成立但属设计缺口**。**误判**：native GSM8K “max_new=1 耗尽可计正确”＝**假**——严格抽取器要求 `####`/`\boxed` 完整结尾，实测 `extract_gsm8k_number('12')=None`、`' 12'=None`，单 token 无法通过 |
| 03 | Blackwell PLE Safetensors 宿主内存越界写入 | **成立（静态，强）** | `engine.cu:287–366`：仅 `locs.size()==NUM_SHARDS` 计数校验；`sidx=atoi(...)` 无范围/唯一性校验，`dst=h_ptr+sidx*SHARD_ROWS*PLE_HEAD_DIM`，sidx=128/负数/重复→越界写；`nbytes=end_b-start_b` 无下溢/上限校验；`hdr.resize(hlen)` 无上限。Linux/Windows 同路径 |

### P1 · 推理引擎/数值

| 编号 | 指控 | 裁定 | 证据 |
|---|---|---|---|
| 04 | 模型格式/架构校验缺口；vision 解析崩溃 | **成立（静态 + B 已复现）** | `kernels_vision.cuh:93–127` `Reader::u32/u64/gs` 直接 `buf[off]` 无边界、`gs()` 长度无校验、递归数组无深度限制；4 字节 `GGUF` 触发越界（B 复现 exit 134）。Q4B loader 信任 offset；moe.meta 七值未全校验。需本地恶意权重，非 HTTP 图片直接触发 |
| 05 | QSA warp 同步 / jmeans 竞争 / 并列截断 | **成立（静态）/待实机** | `kernels_w22_qsa.cuh:615–621`：`t4=lane&3`，仅 `t4==0` 的 8 个 lane 执行 `__shfl_xor_sync(0xFFFFFFFFu,…)`，掩码声称全 warp→违反参与约束（应 0x11111111 或移出分支）。jmeans `s_red[0]` 读（:78）与重写（:101）间无 `__syncthreads`→形式竞态。fine-cutoff 4097 并列原子截断→待实机 |
| 06 | IQ PLE 溢出 / lm_head scratch | **成立（静态）/待实机** | `offset+vocab_size` signed int64 加法可 UB 绕过上界；lm_head 允许类型宽于 packed dispatch，unpacked batch>8 可超 scratch。需最小 fixture + 实机 |
| 07 | 采样/停止/上下文边界不一致 | **成立（静态）** | 未启用采样时 GEN_S/GEN_SP 仍 greedy 成功；stop 集不含 EOS 时 spec 用 PLE_EOS anchor 可续生成而 nospec 停；`atoi`/仅正数校验不防 prompt+new 溢出；Metal profile-step 位置 64 超 max-seq 32 |
| 08 | Metal 预算晚于分配 | **成立（静态）** | `engine_metal.mm`：step4 `allocate_states_and_scratch()` 先于 step5 VM 统计预算；`alloc_shared` 失败即 exit 但不预核预算；`--force-vram-mb` 越过物理上限 |

### P1 · 服务/客户端/安全

| 编号 | 指控 | 裁定 | 证据 |
|---|---|---|---|
| 09 | 损坏参数仍转结构化工具调用 | **成立（复现）** | `parse_qwen4_tool_call`：嵌套 marker `＜parameter=x＞one＜parameter=y＞two＜/parameter＞` → `{"x":"one＜parameter=y＞two"}`；object 型参数收 `{"z":` → `{"z":"{\"z\":"}` 字符串。嵌套/不平衡 marker 与不可解析非字符串值未拒绝 |
| 10 | 视频读本地文件 / 附件串话 / Content-Length 短读 | **成立（复现）+ 限定** | ffconcat：上传 playlist 引用同目录另一 MP4，ffmpeg 解出红帧（首像素 253,0,0，49152 B）→**确实读取另一本地文件**。**限定**：绝对路径被 concat safe-mode 拒（"Unsafe file name"），仅相对同目录路径可行；serve 把上传写到 TMPDIR 临时文件，攻击需共置文件。Content-Length 短读：`rfile.read(clen)` 在 EOF 返回不足字节不报错，`/api/show` 仍 200→静态成立。附件串话属前端竞态（B 已复现） |
| 11 | is_error 不进 prompt / 断连队列仍启动推理 | **成立** | 本地 `chat_template.jinja` 中 `is_error` 出现 **0 次**→字段保留但模板不消费。`stream_tokens` 先拿 `worker.lock` 再写 GEN，peer_closed 检查在读循环内→等锁期间断连仍触发 prefill（静态） |
| 12 | HF token 跟随跨域重定向 | **成立（复现）** | 本地双 HTTP server 实测：urllib 把 `Authorization: Bearer SECRET_TOKEN` 原样转发到不同端口的重定向目标。stdlib `HTTPRedirectHandler` 仅剥离 content-length/type，保留 Authorization |

### P1 · 评测/安装/发布

| 编号 | 指控 | 裁定 | 证据 |
|---|---|---|---|
| 13 | 生成代码干预评分 / 失败子进程有分 / BFCL inf 相等 | **部分成立 + 误判** | bench_long_tasks `run_test_file` 只解析 `RESULT_JSON` 不查 child exit→**成立**（mock exit=1 仍收 5/5）。**BFCL `1e400==9e400` inf 相等＝误判**：`_val_matches` 有 `math.isfinite(pred)` 守卫拒 inf；类型严格（1.0≠1、true≠1）已修复；1e-4 容差收 1000001≈1000000 是有意容差。sandbox 自评分：当前加固版对普通函数体强制缩进、`-ISB`+runpy，简单 marker 伪造（print+os._exit）已被中和，def 重定义路径对缩进结尾 prompt 有语法 bug；**未能干净复现通过**，marker 信任属理论设计弱点 |
| 14 | 语料/性能收据/KLD 缺身份约束 | **成立** | strata `gen_s=max(t_end-t_first,1e-6)`，usage-only SSE（无正文 chunk）→t_first=t_end→gen_s=1e-6，completion=100 时 decode_tps=99,000,000→静态成立。空 MANIFEST、KLD 自比、零任务 dataset 成功输出→静态成立 |
| 15 | 打包损坏原模型 / corpus 空置仍成功 | **成立（静态）** | `pack_weights.py` `open(out_path,"wb")` 直接截断目标，无 temp+原子 rename；`assert` 在 -O 下失效。`gen_dflash2_corpus.py` 全 ERR/短样本时 seqs=[] 仍写空文件并打印 "DONE! Saved 0 sequences"，无最小样本/非零退出 |
| 16 | Codex TOML 合并 / 升级部分写入 | **成立（复现+静态）** | inline table `model_providers={qwen4_fast={…}}` 再追加 `[model_providers.qwen4_fast]` → tomllib "Cannot declare twice"（实测）。`_upsert_toml_section` 只匹配方括号 header 不识别 inline table。deploy.sh `install_prebuilt_archive` 在 if 条件内，set -e 不中断函数内 cp/mv 失败→静态成立 |
| 17 | daemon 身份/归属误判 | **成立（静态）** | `_check_daemon_identity` 不核对实际 `--iq-model`/model-id（health 不上报模型路径）；SERVER_FILE 单记录，8081 覆盖 8080 归属；`find_free_port` 20 端口全忙时 `return start_port`（返回忙端口）→代码确认 |
| 18 | CI/发布无完整硬件门禁 | **成立（事实，属设计取舍）** | ci.yml 有 CPU/Metal build/CUDA compile/部分 stack，无 GPU Gate A/B、KLD、Metal wired 实测；build-release 仅依赖三构建 job。AGENTS.md 要求发布前硬件验收，CI green ≠ 硬件验收 |

### P2 · 其余与文档（B 第 19/20 项）

| 指控 | 裁定 | 证据 |
|---|---|---|
| Anthropic sync/stream 顺序不一致（`A＜think＞B＜/think＞C`） | **成立（源码推演）** | sync：think_start 时 `emit_text("A")` 只入 txt_parts 未 close_text，think_end 先 append thinking 块，结尾 close_text 把 A、C 合并→`[thinking B, text "AC"]`；stream 逐块 close→`[text A, thinking B, text C]` |
| count_tokens 模板错误回退字符估计 | **成立** | `serve.py:3527–3536` except 后 `len//4` 伪装 input_tokens |
| 非 ASCII API key 失配 | **成立** | http.server 头 Latin-1 解码 vs UTF-8 key，`'Bearer 密钥abc'` 不等（实测） |
| search `max_results=1e400` 未处理 OverflowError | **成立** | `int(float('inf'))` 抛 OverflowError，不被 `(TypeError,ValueError)` 捕获（实测） |
| Benchmark 375.1→761.0 标 3.73× | **成立** | 实算 2.03×；原始日志 `avg_accept=3.735`，3.73 是平均接受长度被误标为加速比（多行同此问题） |
| Wave23 STACK:0 与 QSA STACK:216 冲突 | **成立** | `cuobjdump_sm120a_w23.log:34` `STACK:216`；docs/BENCHMARKS.md:233 泛称 STACK:0（:118 表述更准确） |
| release archive 缺 Apache LICENSE | **成立** | build-release.yml tar/zip 仅含二进制 + THIRD_PARTY_NOTICES.md，无 LICENSE |
| MAC_METAL_SPEC 用 CUDA 配置 | **成立** | `:165` 对 `./qwen4_fast_metal` 用 `--configs IQ3_3090_W4`（/root/models CUDA 配置） |
| README 过时（loop guard/budget/prefix-cache） | **成立** | `:182` "without…loop guard"、`:285` "default 0=off"、`:296` "none in this tree yet…PR #8" 均与现实现（默认 loop guard on、answer reserve 512、prefix-cache 已实现）不符 |
| sam_lookup 平方复杂度 / nvme EINTR / Metal stoi / CANCEL_STATS 多算 / w4 scale 舍入等 | **成立（静态）/待实机** | 与 B 一致，未逐一实机；属后续项 |

## 二、误判与夸大汇总（需从整改清单剔除或降级）

1. **GSM8K max_new=1 计正确（B-02 子项）＝误判**：严格抽取器要求 `####`/`\boxed` 完整结尾，单 token 无法通过。实测 `extract_gsm8k_number('12')=None`。
2. **BFCL `1e400==9e400` inf 相等（B-13 子项）＝误判**：`_val_matches` 的 `math.isfinite` 守卫已拒 inf；类型严格已修复。1e-4 容差是有意设计，非缺陷。
3. **eval_longctx 短流通过整体对拍（B-01 子项）＝夸大**：parity 子项可过，但 needle 门禁仍使截断流整体 FAIL。`eval_engine.verify_engine_output` 本身接受裸 token 流是真实弱点。
4. **sandbox 生成代码自评分（B-13 子项）＝当前已缓解，未干净复现**：加固版缩进+`-ISB`+runpy 中和了简单 marker 伪造；marker 信任属理论设计弱点，不应按“已复现满分伪造”定级。
5. **ffconcat 绝对路径读任意文件（B-10 表述）＝需限定**：concat safe-mode 拒绝对路径；实际可行的是相对同目录路径，且需共置文件。漏洞真实但攻击面窄于“任意本地文件”。

## 三、报告 A 独有发现（B 未覆盖，仍然成立）

- **A-P2-1 指定非回环监听地址时 `qwen4 stop/status/connect --check/update` 身份校验失效**：stop 探测不带 key，`/health` 对非回环无 key 只回裸 payload（无 pid）→PID 校验拒绝；status 硬编码 127.0.0.1。mock 复现。与 B-17 互补（B-17 讲 iq-model/归属，A 讲 LAN 绑定）。
- **A-P2-2 多模态预处理内存放大**：视频 512 帧 ≈402 MiB 原始帧 + ≈536 MiB Base64 行常驻；图片仅捕获 DecompressionBombError 未拒警告区像素；无并发媒体上限。B 未覆盖。
- **A-P3 日志镜像默认权限/双句柄、`.gitignore` 未覆盖 `*.bak`/`*.audit`/`qwen4_fast_iq_b4`、192k 启动脚本 `196680` 疑似笔误**：维护项，B 未覆盖。

## 四、合并后的最终整改优先级

**第一优先（验收可信度，先于一切硬件整改）**
1. `eval_engine.verify_engine_output`：强制每 arm 统计行 + 声明 token 数 + 结束记录；`run_dev_regression` quality 档解析真实 JSON 覆盖与阈值，不只信 sentinel。（B-01）
2. 统一正式评分的完成状态：LCB 与 BFCL 一致排除 length；native HumanEval/GSM8K 显式区分截断与正常结束。（B-02 成立部分）
3. 性能收据拒绝无正文 token 的 usage-only SSE；KLD 拒自比；空 MANIFEST/零任务 dataset 非零退出。（B-14）
4. bench_long_tasks 校验 child exit + 输出结构 + 预期测试数。（B-13 成立部分）

**第二优先（内存安全与信任边界）**
5. Blackwell PLE Safetensors：逐 shard 索引/唯一性/尺寸/偏移/文件范围/溢出校验。（B-03）
6. vision mmproj 解析边界 + 深度限制 + 固定 shape 校验；Q4B/Q4IQ/moe.meta 架构校验。（B-04）
7. 工具参数拒绝嵌套/不平衡 marker 与不可解析的非字符串值。（B-09）
8. 视频解码拒绝引用外部文件的 playlist（或 sandbox 只可见上传文件）；Content-Length 短读拒帧。（B-10）
9. HF 下载跨 origin 重定向剥离 Authorization。（B-12）
10. 媒体预处理内存/并发上限（A-P2-2）；daemon 非回环身份校验（A-P2-1）。

**第三优先（数值正确性，需硬件验收）**
11. QSA full-warp 掩码移出分支；jmeans 加 barrier/独立 scale；并列确定性 tie-break。（B-05）
12. IQ PLE 溢出安全算术；lm_head 类型前置拒绝/有界 scratch。（B-06）
13. 采样/停止/上下文边界统一；Metal 预算前置。（B-07/08）
14. 空闲 GPU 重跑 Gate A/B、KLD、cuobjdump resource baseline，Blackwell/Metal/Windows 实机。

**第四优先（安装/发布/文档）**
15. TOML inline table 安全合并/拒绝；deploy.sh/ps1 事务化发布与回滚；pack_weights 原子写；corpus 最小样本。（B-15/16）
16. daemon 按端口分记录归属、find_free_port 耗尽报错、health 上报实际模型。（B-17）
17. release archive 补 LICENSE + SamLookup MIT notices；修正 benchmark 加速比/STACK 口径、README/MAC_METAL_SPEC 过时陈述。（B-20）
18. 日志 0600 单写入器；脱敏 docs/ple 个人路径；扩展 .gitignore；确认 192k 脚本 196680。（A-P3）

## 五、核对边界

- 本次 CPU 复现：Gate A 裸流接受、工具嵌套/坏对象、BFCL 类型/inf、ffconcat 共置读文件、HF 跨域转发、TOML 重复声明、非 ASCII key、search OverflowError、GSM8K 单 token 拒绝、find_free_port 忙端口。
- 静态确认：PLE 越界、vision 解析、QSA/jmeans、Metal 预算、is_error 模板缺失、断连等锁、pack_weights/corpus、daemon 身份、文档口径。
- **未执行**：GPU 推理/训练/重打包、Blackwell/Metal/Windows 实机、racecheck、真实长上下文取消。B 中所有“待实机”项维持待实机，不以 CPU 通过替代硬件验收。
- 审计阶段未修改产品源码；复现脚本仅在 `.temp/`。

## 六、执行状态（2026-12-21 整改，用户批准后）

按“先验收可信度 → 再内存安全与信任边界 → 数值类 GPU 实机”的顺序执行，4 个本地提交（未推送）：

| 提交 | 范围 | 验证 |
|---|---|---|
| `dabd71d` | Phase 1 验收可信度：eval_engine 完整性、native/LCB 完成状态门禁、性能收据拒 usage-only、bench_long_tasks child exit、KLD 拒自比、manifest 覆盖、regression quality 独立校验收据 | CPU 421 通过 |
| `848a42a` | Phase 2 Python 信任边界：工具嵌套/坏容器拒绝、视频 ffconcat 拒绝+私有目录、Content-Length 短读拒帧、图片炸弹前置拒绝、HF 跨域剥离 Authorization、TOML inline 冲突拒绝、daemon 非回环身份带 key、pack_weights 原子写 | CPU 435 通过 |
| `2095628` | Phase 2 C++ 内存安全：mmproj 解析边界+深度+extent 校验、Blackwell PLE safetensors 逐 shard 索引/唯一性/尺寸/extent 校验 | sm_86 与 sm_120a 编译 exit 0；ASan/UBSan CPU fixture 6 项通过 |
| `e26da70` | Phase 3 IQ PLE 溢出安全算术 + sm_86 实机验收 | 见下 |

**GPU 实机（RTX 3080 Ti sm_86，250 W）**，证据 `benchmarks/audit-crosscheck-20261221/`：
- Gate A：nospec vs dflash2、nospec vs hybrid 全部 board prompt **0-DIFF PASS**。
- gpu 档 **RESULT: PASS**（prefill-parity / prefix-cache / ple-defaults / kv-resident / vision-prefix / vision-rope）。
- Gate B：HumanEval **150/164**、GSM8K **189/200**，与严格基线一致，无质量回归。

**仍未修（超出本次优先级或需其它硬件）**：
- Blackwell sm_120a QSA 全 warp 掩码、jmeans barrier、并列 tie-break、PLE 运行时验证——本机为 sm_86，不能盲改盲验，待 Blackwell 实机。
- Metal 预算前置、sam_lookup 平方复杂度、nvme EINTR（需 Apple Silicon）。
- deploy.sh/ps1 事务化发布与回滚、daemon 多实例归属记录、find_free_port 耗尽报错（安装可靠性，次优先）。
- Anthropic sync/stream 块顺序、count_tokens 字符估计回退、非 ASCII key、search OverflowError、README/benchmark 文档口径（次优先）。