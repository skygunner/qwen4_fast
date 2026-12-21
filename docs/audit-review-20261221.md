# qwen4_fast 全面审计 · 2026-12-21

审计基线：`dev` 分支 `ecd99e7`（`docs(fork-only): record final Standard-A score and launcher policy`）。审计过程只读，未修改产品代码、未提交、未启动推理服务或占用 GPU。结果分三类标注：**复现**（本机 CPU 模拟/脚本执行触发）、**静态**（代码路径或数量计算成立，未实测该设备）、**待实机**（需要 GPU/Apple/Windows/Blackwell 硬件）。

## 0. 工具与范围

- 按用户要求用 `codebase-memory-mcp cli index_repository --repo-path . --mode full --doc-candidates true`（**CLI，不是 MCP 会话**）重新索引当前工作树：项目 `mnt-ssassd-Projects-qwen4_fast`，517 文件、14,039 节点、31,086 边；7 个文件存在部分解析告警（`csrc/cli_modes.hpp`、`csrc/metal/ggml_iq_tables_metal.h`、`csrc/metal/nvme_store.hpp`、`csrc/prefix_cache.cuh`、`deploy.ps1` 等），104 处调用未解析。图结论均回查源文件。`get_architecture` 显示热点为 `serve.py`、`engine_iq.cu`、`engine.cu`、`kernels_iq_w4.cuh`；入口 20 个；HTTP 路由 20 条。
- 通读仓库全部主要文档：`README.md`、`readme-fork.md`、`AGENTS.md`、`CHANGELOG.md`、`install.md`、`todo.md`、`MAC_METAL_SPEC.md`、`BENCHMARK_REPORT.md`，`docs/` 下 SAFETY、sampling、tool-call-contract、native-stdin、api-usage-timings、kv-gray-i、gguf-live、gguf-trunk、TROUBLESHOOTING、THIRD_PARTY_UIS、performance-roadmap、standard-a-joint-validation、trident-audit-handoff、audit-*（20261214/20261218/20261220）、`docs/ple/*`，以及 `tests/REGRESSION.md` 与两份根目录 QA 报告（20261220）。
- CPU 验证：`bash tests/run_dev_regression.sh cpu` → **RESULT: PASS**（bash 语法、`py_compile tools/*.py`、`unittest discover` 408 项通过/2 跳过、kv-resident 解析自检、冲突标记 0）。`shellcheck -S warning install.sh deploy.sh` 无输出；`grep`/扫描未在已跟踪文件与文档中发现真实密钥（`sk-qwen4-` 仅为 `scaffold.py` 的令牌前缀常量）。
- 本地 Markdown 相对链接检查：0 缺失。未运行 GPU 档、质量档、B4 档、Metal/macOS、Windows、Blackwell 实机或真实训练。

## 1. 审计发现

### P2-1 · 指定非回环监听地址时，`qwen4 stop/status/connect --check/update` 的身份校验会误判（复现 + 静态）

**路径**：`tools/serve.py:3171-3193` 的 `/health` 仅对回环来源或携带有效密钥的请求返回含 `pid` 的完整字段；非回环且无密钥只返回 `{"status":"ok","service":"qwen4_fast"}`。`tools/scaffold.py:835` 的 `stop_daemon()` 调 `probe_qwen4_health(info["host"], port)` 时**不传 api_key**；`845-847` 要求 `health_pid == 记录的 pid`，否则拒绝。`show_daemon_status()`（`961`）与 `_run_connect_check()`（`1505`）、`cmd_connect()`（`1733`）硬编码探测 `127.0.0.1`；`cmd_update()` 的 `was_running`（`2277`）也固定探 `127.0.0.1`。

**触发**：以 `qwen4 --host 192.168.x.x`（或 `deploy.sh --host <LAN IP>`）启动后，服务只监听该地址，且 `serve.py` 强制要求 `QWEN4_API_KEY`。之后：
- `stop_daemon` 从本机连 LAN IP 时源地址同属 LAN IP，非回环 → 收到只有 `status/service` 的裸 `/health` → `health_pid=0` → 报 “recorded PID … does not match live qwen4_fast PID none …” 并**拒绝停止**；`show_daemon_status` 连 127.0.0.1 直接失败，显示 NOT running；`qwen4 connect --check` 同样失败；`qwen4 update` 检测不到运行中的 daemon，不会在换二进制前停服。
- 回环 `127.0.0.1` 与 `--phone`（绑定 `0.0.0.0`，探测映射到 `127.0.0.1`）不受影响，因此现有测试未覆盖该组合。

**复现**：CPU mock 中令 `probe_qwen4_health` 返回裸 payload、记录 pid 存活，`stop_daemon()` 打印

```text
Refusing to stop: recorded PID 453736 does not match live qwen4_fast PID none on port 18080 (possible PID reuse); state unchanged.
stop_daemon -> False
```

**建议**：`probe_qwen4_health` 在需要核对身份时传入 state 中的 `phone_api_key`（或统一在 loopback 可用时优先走 `127.0.0.1`，不可用时按记录 host + key 探测）；`/health` 的完整字段仅由 Bearer 校验解锁后，健康探测失败不应与“PID 被复用”共用同一拒绝提示。为 `--host <非回环单地址>` 补 stop/status/update 的 mock 回归。

### P2-2 · 多模态预处理的内存放大没有统一上限（静态，待实机量化）

- 视频：`tools/serve.py:113-114` 允许 `VISION_VIDEO_MAX_FRAMES=512`、每帧 `512*512` 像素；`_decode_video_frames()`（`120-178`）把全部帧读入 Python 列表（`frames`），最坏 `512 × 512×512×3 ≈ 402 MiB` 原始 RGB；`do_POST`（`3385-3435`）随后为每 2 帧生成两段 Base64 `IMG2` 行，约再增 `≈536 MiB` 字符串，且 `queue`/`groups` 在整个生成 HTTP 请求期间仍被局部变量引用。一次 `≤64 MiB` JSON 的请求即可在零推理前常驻约 1 GiB 内存；`ThreadingHTTPServer`（`4916-4933`）无并发限制，多个慢请求各自在进入引擎锁前完成解码，可叠加放大。
- 图片：`_decode_image_to_768_rgb()`（`181-204`）先 `Image.open().convert("RGB")` 再 `resize`，只捕获 `DecompressionBombError`（Pillow 默认在 `>2×MAX_IMAGE_PIXELS ≈ 178 M` 像素时才抛）；`89–178 M` 像素区间仅产生 `DecompressionBombWarning`，可在压缩后远小于 64 MiB 的输入上先分配数百 MiB RGB 再缩小。Pillow 的警告阈值目前未被转换为拒绝。
- 文本/线程：`GEN_MAX_BODY_BYTES=64 MiB`（`63/3266`）限制读入，但 `json.loads`、`apply_chat_template`/tokenizer 编码在检查上下文长度之前执行，并发请求数也未设限（生成端由单引擎锁串行，预处理不串行）。

**建议**：图片路径在 `convert` 前检查 `im.width*im.height` 并设置 `Image.MAX_IMAGE_PIXELS` 拒绝；视频改为逐帧解码/生成、限制单请求总像素或帧数（如 ≤128 帧）、并限制并发媒体解码数（信号量或工作线程池）；把这些上限写进文档与测试。默认本机回环与已鉴权 LAN 模式可用，但 `--phone` 场景下可被获授权客户端做资源耗尽。

### P3-1 · 日志镜像权限与双句柄（静态）

`TeeStream`（`tools/serve.py:1258`）以默认 `open(log_path, "a")` 打开，日志文件权限由 umask 决定（通常 `0644`，同机其他用户可读）；`main()`（`4774-4781`）对 stdout/stderr 各创建一个 `TeeStream`，**同一日志路径被打开两次**，各有独立锁与缓冲，顺序和交错只能依赖 `O_APPEND` 行级写入。日志含模型路径、端口、引擎 stderr（可能有本地路径/诊断），`readme-fork.md:131` 要求限制访问。建议使用单一写入器/单文件句柄，创建时 `chmod 0600`（POSIX），并补权限测试。

### P3-2 · 文档与注释小不一致、个人化内容（静态）

- `deploy.sh:304` 注释称校验 “soft-warns only on HTTP 404”，但 `verify_release_sha256()`（`229-232`）对任何非 200 都 `exit 1`。
- `tests/REGRESSION.md:241` 的 B4 表仍写 `GSM 195/200`、`HumanEval 150/164`；`:62` 已记录 2026-12-20 严格最终答案评分重校准为 `189/200`（历史 195 仅作记录）。两处口径并存但没有在同一处标明“195 为旧宽松口径”。
- `docs/ple/WORKLOG.md`（1-40 行等）保留宿主绝对路径（`/home/vincenty/...`、`/mnt/ssassd/...`）、生产服务 PID/启动命令与硬件信息；`docs/ple/ACCEPTANCE.md` 亦含内部目录名。若 fork 仓库公开，这属于运维信息暴露（没有密钥值）。建议脱敏为占位符。
- `readme-fork.md` 与根目录个人 `run-*.sh` 含个人路径（用户既定策略：个人脚本只留在 fork 不进入上游 PR），但建议至少把主机路径改成 `$HOME`/`$QWEN4_MODELS_DIR` 变量。

### P3-3 · 工作树杂物与 `gitignore` 缺口（实况）

- 未跟踪：`qwen4_fast_iq.audit`（5.9 MB ELF）、`qwen4_fast_iq.dev936142f.bak`、`qwen4_fast_iq.pre-936142f.bak`、`qwen4_fast_iq.pre-version.bak`（各 ~12 MB ELF）、`qwen4_fast_iq_b4`（12 MB），以及四份审计/基准报告、`audit_scratch/`、`benchmark.sh`。`.gitignore` 只忽略精确名 `qwen4_fast_iq`/`qwen4_fast`/`qwen4_fast_metal`，**未覆盖 `*.bak`、`*.audit`、`qwen4_fast_iq_b4`**，一次 `git add -A` 会把 50+ MB 私有构建放进版本库（也含本地构建标识）。
- 跟踪文件 `run-iq3-xxs-gsq-rco-192k-pf4096-ngram-iq4nl-ram.sh` 有未提交修改：新增私有 key 读取与 `--kv-resident 65536 --mmproj … --vision-cpu`，并把 `--max-seq` 从 `196608`(192K) 改成 `196680`（差 72，疑似笔误/实验值）。若 72 是有意为之请注释，否则恢复 196608 并提交。

### P3-4 · 其他静态小项

- `web_search_ddg`/`_ddg_unwrap_url`（`tools/serve.py:2765,2774`）用 `hostname.endswith("duckduckgo.com")` 判断域名，`evil-duckduckgo.com` 也会命中；只影响从 DuckDuckGo 页面解析出的链接归类，不构成服务端请求目标。改为 `hostname == "duckduckgo.com" or hostname.endswith(".duckduckgo.com")`。
- `tools/scaffold.py:132-141` 的 `_atomic_write(..., backup=True)` 依赖 `os.link(tmp, backup)`；FAT/exFAT 或部分网络共享不支持硬链接时 `OSError` 会让 `--write` 整体失败，没有 copy 回退（`cmd_update` 的 recovery 快照路径已同时有 `os.link`/`shutil.copy2` 回退，配置写入没有）。
- `deploy.ps1:203-236` 的 `Sync-ReleaseLaunchers` 按 tag 从 `raw.githubusercontent.com` 覆盖 `serve.py/scaffold.py/download_weights.py/chat_ui.html/expert_profile`，**没有对脚本做 SHA-256 校验**（二进制与 SHA256SUMS 已校验，脚本仅靠 TLS+tag）。若供应链要求 zip 同级的完整性，建议把脚本纳入 `release-manifest.json`/`SHA256SUMS.txt` 并在同步后校验；同时把现有 `*.bak.<guid>` 备份轮转上限说明清楚。
- `tools/serve.py` `_validate_body` 对请求 JSON 中非数值字段内的 `NaN/Infinity`（例如工具 JSON Schema 默认值）不做统一清理（`json.loads` 接受非标准字面量）；仅采样/长度参数被 `_req_number/_req_int` 拦截。影响限于回显给模型/模板，建议统一 `parse_constant` 拒绝或规范化。

## 2. 前轮审计问题复核（HEAD `ecd99e7`）

| 前轮条目（2026-12-20 两轮审计） | 复核结果 | 证据 |
|---|---|---|
| 评测流异常 EOF/错误事件被放行、GPQA 用思考计分、终止原因未校验 | **已修复（CPU 单测通过）** | `tools/eval_stream.py:16-95` 要求 `[DONE]`/`finish_reason`/无错误事件；`eval_quality_suite.py:173-178` 正式判定仅 `finish_reason=="stop"` 且只取正文，reasoning 仅记为 diagnostic；`:236-243` 汇总区分正式/诊断 |
| `python -O` 导致断言假通过 | **已修复（CPU 验证）** | `tests/run_dev_regression.sh:11-16` 拒绝无断言解释器；`cpu` 档本机 PASS |
| 常驻服务复用未核对模型/精度/配置 | **已修复（CPU 单测）**，剩 P2-1 的非回环 stop/status 场景 | `scaffold.py:1013-1038` 核对 track/models_dir/precision/host/pid/API key；`tests/test_scaffold_lifecycle.py` 通过 |
| 多阶段惩罚历史丢失、显式温度被改写、固定 seed 重启 | **已修复（CPU 单测），GPU 未复测** | `sampling_host.hpp:93-131`、`generation_request.hpp:90-136`、`serve.py:2380-2390`、`1532`(seed 转无符号)；`test_sample_history.py`（含真实管道 fixture）通过 |
| KV 类型静默回退 | **已修复（静态）** | 原生 `cli_modes.hpp:16-27` 仅接受各后端枚举；`serve.py:574-577,653` `_validate_kv` |
| 工具参数 NaN/重复键、未声明函数解析、截断调用 | **已修复（CPU 单测）** | `serve.py:779-795` `_tool_json`；`ToolCallGate` 924-988；`tests/test_serve_tool_call_contract.py` 通过 |
| BFCL 类型匹配、GSM8K 提取、eval 结果严格性 | **已修复（CPU 单测）** | `eval_quality_suite.py:490-568` 区分类型 + 二分图匹配；`eval_sandbox.py:73-104` 完整答案/Decimal；`eval_engine.py:19-79` 严格长度与完整输出；对应 `test_eval_scoring.py` 等通过 |
| 负 seed 在 API/原生间不兼容 | **已修复（CPU）** | `serve.py:1532` 取模 2^64；`generation_request.hpp:110-117` 用 `uint64_t` |
| 非流式断连占用引擎、取消/停止词计时缺失 | **已修复（CPU 单测），GPU 未复测** | 非流式路径 `serve.py:3648-3651`（Anthropic）、`4181-4184/4219-4221`（Responses）、`4602-4605`（Chat）检查 `_peer_closed`；`_untimed_stats` 1967-1970；`test_serve_phase_accounting.py` 通过 |
| 不支持媒体静默丢弃、`input_image` 丢失占位 | **已修复（CPU 单测）** | `_MEDIA_ERROR`、`_block_err`、`_has_media`（`serve.py:207-252,1797-1935`）拒绝；`tests/test_serve_image.py` 通过（仍需真实 mmproj 实机） |
| Anthropic `tool_result.is_error` 丢失 | **部分修复**：已写入转出的 OpenAI 消息字段（`serve.py:1150-1155`）；Qwen4 模板是否消费 `is_error` 未验证 | 静态 |
| Chat UI 压缩接受截断摘要、排队附件互相覆盖 | **已修复（Node 单测）** | 提交 `df3c374`、`aef0005`；`test_chat_ui_media_queue.py` 通过 |
| 启动超时遗留进程、dry-run 写状态/启动器 | **已修复（CPU 单测）** | `scaffold.py:1041-1070, 1159-1161` `_cleanup_failed_launch`；dry-run 仅 `scaffold_project_files(..., project_only=True)`（`2468-2473`） |
| Metal Q4IQ 校验落后 CUDA IQ | **已修复（静态，共享实现）** | `csrc/q4iq_file.hpp:16-143` 被 CUDA 与 Metal 共用；`Makefile.metal` 依赖已含 `sam_lookup.hpp` |
| 训练模拟参数与尾批梯度 | **已修复（静态/CPU，未训练）** | `train_dflash2_pro.py:546-564` 对齐温度；`:896-904` 尾批按 `grad_accum/accum_cnt` 缩放；`:782-865` 基线先保存、空目录约束 |
| B4 回归期望（`check_iq_draft_cache.py` 4608/4096） | **代码已更新，未跑 GPU** | `tests/REGRESSION.md:205-246`；本次未运行 B4/GPU |
| 采样 Top-64 契约、文档披露 | **保持原设计并文档化** | `docs/sampling.md`、`tests/check_topk.cu`（本次未编译运行） |

说明：本次 CPU 仅重新执行了仓库 `unittest`/CLI/语法类检查（408 通过、2 跳过），以上“已修复”在硬件相关项只代表代码/CPU 证据成立，不替代 Gate A/B 与 KLD 的实机复跑。

## 3. 仍未关闭的高风险项（承接前轮与文档，需硬件/专项）

- **P0-B.5 数值差异**：完整 Prefill 与逐步 Decode 的主模型精度仍不一致（`readme-fork.md:141`、`benchmarks/iq-p0b5/README.md`），全状态等价待解决；任何依赖“缓存/预填充与逐步逐 token 完全一致”的假设仍需谨慎。
- **Blackwell dense QSA**：`--no-qsa-sparse` 分块在 2719/5439 附近的舍入风险仍无硬件对拍结论（`docs/audit-fixes-20261214.md`）。
- **CPU MoE 等待无超时**：`cpu_moe_iq.hpp`/`engine_iq.cu` PoolGuard 路径的死锁潜在风险未确认、未改（同上）。
- **Top-64 候选范围**：惩罚/过滤只作用于原始分数前 64，`docs/sampling.md` 已明确披露；全词表惩罚等价不在承诺内。
- **未在本机复测**：CUDA Gate A/B、KLD、Blackwell sm_120a 栈/spill、Metal arm64、Windows GPU、真实训练、真实长上下文取消与阶段续写。

## 4. 结论与建议顺序

1. **先修 P2-1**（`qwen4 stop/status/connect/update` 对指定 LAN 绑定地址的身份校验；改探测带 key 或回环回退，并补 mock 回归），这是唯一在本机可稳定复现的新增功能缺陷。
2. **收口 P2-2** 的多模态资源上限（图片尺寸预检、视频帧数/像素/并发与内存预算），并在文档写明；否则 `--phone` 授权客户端可以单请求占用近 1 GiB 预处理内存。
3. 清理 P3：日志 `0600` + 单写入器；脱敏 `docs/ple/WORKLOG.md` 与个人路径；恢复/确认 192k 启动脚本 `196680` 是否为笔误；扩展 `.gitignore`（`*.bak`、`*.audit`、`qwen4_fast_iq_b4`、`audit_scratch/`）并归档未跟踪构建物。
4. 补一条针对非回环 `--host` 的 daemon 生命周期回归测试，和一条媒体内存上限测试；再把 `docs/ple` 与 `tests/REGRESSION.md` 的旧口径标注为历史。
5. 若要发版：按 AGENTS.md 在空闲 GPU 上重跑 Gate A（三模式 0-diff）、Gate B（HumanEval/GSM8K 严格阈值）、KLD 与 `cuobjdump --dump-resource-usage`，并独立复测 Blackwell/Metal/Windows；本次未执行，不能以本轮 CPU 通过替代。