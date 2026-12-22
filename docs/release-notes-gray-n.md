# Gray N · 2026-12-22 · 预发布 / Pre-release

**基线 / Base:** Gray M `261220-b0ddd41` → `261222-7c4adf7`（27 个提交 / 27 commits）
**仓库 / Repo:** `skygunner/qwen4_fast` · 分支 / branch `dev`

本版是 Gray M 之后，对两份独立审计做交叉核对、剔除误判后批准的一轮整改与加固。主题：**验收可信度、信任边界、引擎内存安全、API/协议一致性**。沿用现有权重、tokenizer 与启动参数；IQ 引擎需重新构建。

This release is the remediation approved after cross-checking two independent audits (and discarding false positives) on top of Gray M. Themes: **acceptance integrity, trust boundaries, engine memory safety, and API/protocol consistency**. Keep your existing weights, tokenizer and launch flags; rebuild the IQ engine.

---

## 1. 安全与信任边界 / Security & Trust Boundaries

- **工具调用解析收紧**：拒绝不平衡/嵌套的 `<parameter=…>` 标记；声明为 object/array/boolean 的参数若无法解析成对应类型，按解析失败回填原文，不再把残缺 JSON 当字符串塞给容器型参数。重复参数名、重复 JSON 键、非有限数值仍按失败处理。
  Tool-call parsing now rejects unbalanced/nested parameter markers and unparseable container-typed args (object/array/boolean); malformed blocks pass through as text instead of becoming garbage structured calls.
- **视频多模态边界**：拒绝 ffconcat/HLS 等引用外部文件的 playlist，上传内容在私有空目录中解码，避免读取服务器上的其他本地媒体。
  Video decoding rejects ffconcat/HLS playlists that reference external files and decodes uploads in a private empty directory.
- **图片炸弹守卫**：在解码为 RGB 之前按文件头尺寸拒绝超大输入。
  Image inputs are rejected by header dimensions before full-resolution RGB decode (decompression-bomb guard).
- **HTTP 帧完整性**：Content-Length 短读（对端中途 EOF）按不完整请求拒绝，覆盖 `/api/show`、chat/messages/responses 与 `/v1/search`。
  Short Content-Length reads are rejected as incomplete frames across all POST endpoints.
- **HF 下载凭据**：跨 origin 重定向剥离 `Authorization`，同 origin 保留；避免 HF token 泄漏到 CDN/第三方。
  HF downloads strip `Authorization` on cross-origin redirects (kept on same-origin).
- **配置合并安全**：TOML inline table 冲突拒绝合并（不再写坏 `~/.codex/config.toml`）。
  TOML merges that would duplicate a key (inline-table conflict) are refused instead of corrupting the config.
- **打包原子性**：Q4B 权重打包改为同目录临时文件 + 成功后原子替换，失败不破坏原模型；格式检查用显式校验而非 `assert`（`-O` 下不失效）。
  Q4B packing writes to a sibling temp file and publishes atomically; explicit format checks survive `python -O`.

提交 / commits: `848a42a`, `2095628`

## 2. 引擎正确性与内存安全 / Engine Correctness & Memory Safety

- **mmproj 解析边界**：视觉塔 GGUF 头解析加入边界检查、递归深度限制与逐 tensor extent 校验；损坏/恶意 mmproj（如仅 4 字节 `GGUF`）优雅失败而非越界崩溃。
  The vision mmproj parser is bounds-checked with a recursion depth limit and per-tensor extent validation; malformed files fail gracefully instead of an out-of-bounds abort.
- **Blackwell PLE 校验**：safetensors 128 个 PLE shard 逐一校验索引范围、唯一性、精确 payload 尺寸与文件范围，杜绝越界宿主写入。
  The Blackwell PLE safetensors loader validates every shard's index range, uniqueness, exact payload size and in-file extent before the parallel host write.
- **IQ PLE 溢出安全**：n-gram head 的 offset/size 范围检查改用减法形式，避免 `offset+size` int64 回绕绕过上界。
  IQ PLE head range checks use overflow-safe subtraction instead of `offset+size` addition.
- **采样历史与续接**：保留每回复 MT 随机抽取，跨思考/回答阶段按已发出 token 的 draw 数续接；原生输入格式严格校验。
  Per-reply MT draws resume across thinking/answer phases by the emitted-token draw count; native input formats are strictly validated.
- **请求级取消**：Linux 带标签请求在 prefill/decode 边界取消；取消阶段的计时保留，增长型回答尾巴告警。
  Tagged Linux requests cancel at prefill/decode boundaries; cancelled-phase timings are preserved and growing answer tails are flagged.

提交 / commits: `15eefca`, `5668a32`, `ef920d3`, `f1f9c66`, `2095628`, `e26da70`

## 3. API 与协议 / API & Protocol

- 三接口（chat/messages/responses）一致保留请求语义与断连处理；非流式断连不再占用引擎。
  Consistent request semantics and disconnect handling across chat/messages/responses; non-stream disconnects no longer hold the engine.
- 阶段统计区分计时/未计时/注入 token；停止词与截断保留真实结束原因。
  Phase accounting separates timed/untimed/injected tokens; stop strings and truncation keep the true finish reason.
- Web 聊天拒绝不完整流与截断摘要。
  The web chat rejects incomplete streams and truncated summaries.

提交 / commits: `1d82a13`, `df3c374`, `f1f9c66`

## 4. 评测与验收可信度 / Evaluation & Acceptance Integrity

- **对拍完整性**：`eval_engine` 要求每个 arm 的统计行与声明 token 数，裸 token 流不再单独通过 parity。
  Parity verification requires per-arm statistics and declared token counts; bare token streams no longer pass alone.
- **完成状态门禁**：native HumanEval/GSM8K 与 LCB 统一按正常结束计分，截断单独记录（与 API 路径一致）。
  Formal scoring gates on normal completion across native HumanEval/GSM8K and LCB; truncation is recorded separately.
- **性能收据**：拒绝"只有 usage、无正文"的流（不再产生 1e-6 分母的虚高 tok/s）。
  Usage-only performance receipts with no observable content are rejected.
- **失败传播**：子进程退出码与输出结构纳入校验；KLD 拒绝自比；冻结语料 manifest 必须覆盖 build 与每个请求且 ID 一致。
  Child exit codes and output structure are validated; KLD self-comparison is rejected; frozen-corpus manifests must cover the build and every request with matching ids.

提交 / commits: `0d8d15b`, `dabd71d`

## 5. CLI 与安装 / CLI & Install

- daemon 身份校验：停服/状态/遥测探测携带存储的密钥并使用记录的 host，非回环监听的 daemon 也能被核验与停止。
  Daemon identity probes carry the stored key and use the recorded host, so non-loopback daemons can be verified and stopped.
- 启动器配置保护、更新校验加固。
  Launcher configuration protection and update validation hardening.

提交 / commits: `d1201e5`, `848a42a`

## 6. 训练 / Training

- 树模拟与 CUDA 对齐；尾批梯度按 `grad_accum/accum_cnt` 归一化；先保存初始候选，输出目录需为空或未创建。
  Tree simulation aligned with CUDA; partial gradient accumulation normalized; baseline checkpoint saved first; output dir must be empty/new.

提交 / commits: `65c4af2`

## 7. 测试与回归 / Tests & Regression

- 防止回归与断连检查假通过；新增交叉核对回归（验收完整性、信任边界、打包原子性、mmproj 解析 ASan/UBSan）。
- 当前 CPU 全集 **435 项（2 跳过）**；`test_serve_*` 22 文件；工具契约 29 项。
- Prevents false passes; adds cross-check regressions (acceptance integrity, trust boundaries, atomic packing, mmproj parser under ASan/UBSan). Current CPU suite: **435 tests (2 skipped)**.

提交 / commits: `1e06340`, `931f023`, `10c9834`, `dabd71d`, `848a42a`, `2095628`

## 8. 文档 / Docs

- 交叉核对最终裁定与历次审计报告入库；CHANGELOG/readme-fork 补本轮整改。
- 更正过时陈述：README loop guard/answer reserve 默认开启、prefix cache 已实现（非 PR #8）；BENCHMARKS 把误标为加速比的 `avg_accept` 改正（2K 真实加速 ≈2.03×）、w23 `STACK:0` 收窄到 MoE/GDN 热核；MAC_METAL_SPEC 改用 METAL_IQ3 配置；REGRESSION 计数与基线刷新。
- Cross-check verdict and audit reports tracked; changelog/readme updated; stale README/BENCHMARKS/MAC_METAL_SPEC/REGRESSION claims corrected.

提交 / commits: `eb6d2c2`, `ecd99e7`, `f76f5bb`, `b274b4e`, `cde3840`, `68c1f4a`, `7c4adf7`

## 9. Fork 个人启动器 / Fork-only Launchers

- 个人 IQ 启动器从 `~/.qwen4_fast/launcher-key` 私有加载密钥、有 key 时默认 `0.0.0.0`；192k RAM 脚本加 `--kv-resident`/`--vision-cpu` 并修正 `--max-seq 196608`；移除过时凭据注释；`.gitignore` 排除本地二进制/scratch。
- Personal launchers load the key privately, default to `0.0.0.0` when a key is present; 192k RAM script corrected to `--max-seq 196608`; obsolete credential comments removed; local artifacts ignored.

提交 / commits: `e6edeea`, `1ca934d`, `99e364c`, `ca37caa`

## 10. 平台与构建 / Platform & Build

- **版本标识 / Version stamp**：`version: skygunner-261222-7c4adf7-dev`（构建时 HEAD；`csrc` 有改动追加 `-dirty`）。
- **Windows**（win-laptop，VS BuildTools MSVC 14.44 + 便携 CUDA）：CUDA **12.8.1**（cu12）与 **13.0.2**（cu13）两套自包含包，各含 IQ 多架构 fatbin（sm_80/86/89/90/120）+ Blackwell sm_120a + 对应运行时 DLL（cudart/cublas/cublasLt）+ LICENSE + THIRD_PARTY_NOTICES + `binary.sha256`。无需另装 CUDA Toolkit。
  Windows self-contained cu12 (CUDA 12.8.1) and cu13 (CUDA 13.0.2) packages, each with the IQ multi-arch fatbin + Blackwell sm_120a + matching runtime DLLs + LICENSE + notices + `binary.sha256`. No separate CUDA Toolkit required.
- **Linux**：CUDA 12.8 多架构 fatbin（sm_80/86/89/90/120）+ Blackwell sm_120a，含 LICENSE 与 notices。
- **macOS**：本轮未构建（需 Apple Silicon / CI macos-15）；可按需经 `build-release.yml` 的 workflow_dispatch 补 arm64 Metal 包。
  macOS not built this round (needs Apple Silicon / CI); can be added via workflow_dispatch.

### 下载与校验 / Downloads & Checksums

| 资产 / Asset | 平台 / Platform | SHA-256 |
|---|---|---|
| `qwen4_fast-windows-x86_64-cu12.zip` | Windows · CUDA 12.8 | `c337c7518db991069f1d5da6c167b742e53e3446aa2806ac547fce29728ff945` |
| `qwen4_fast-windows-x86_64-cu13.zip` | Windows · CUDA 13.x | `63ffe9113446f4f652e74c7c543d4b326f8b0748dbaed6fa4e25ae64f5ae8910` |
| `qwen4_fast-linux-x86_64.tar.gz` | Linux · CUDA 12.8 | `989521d29b42df4e51abaedc150018cd03357fadfe8f1799901e5ad63375c347` |

完整清单见 `SHA256SUMS.txt` 与 `release-manifest.json`（含 install.sh / deploy.ps1）。Windows 包内 `binary.sha256`：cu12 IQ `51d1973107f21777b7c2343269fc3eceb9ea9fd7e13d10f2265b8b9de9cb1b2b`，cu13 IQ `edb432faf7990e7d6fb8d1cda46e9cf21ce157a059e57e4c3501272c02bc67e0`。

按 cuBLAS 主版本选包：显卡驱动配套 CUDA 12.x 选 cu12，13.x 选 cu13。校验 `SHA256SUMS.txt` 后再解压。

## 11. 实机验收 / Hardware Acceptance

RTX 3080 Ti（sm_86，250 W）：
- **Gate A**：nospec vs dflash2、nospec vs hybrid 全 board prompt **0-DIFF PASS**。
- **gpu 档**：prefill-parity / prefix-cache / ple-defaults / kv-resident / vision-prefix / vision-rope 六项 **PASS**。
- **Gate B**：HumanEval **150/164**、GSM8K **189/200**，与严格基线一致，无质量回归。
- 证据 / evidence: `benchmarks/audit-crosscheck-20261221/`。

## 12. 升级与回退 / Upgrade & Rollback

1. 同时更新 IQ 二进制与同标签服务源码；保留权重、tokenizer 与启动参数。
2. 按 cuBLAS 主版本选 cu12/cu13，校验 `SHA256SUMS.txt` 与包内 `binary.sha256`。
3. 启动核对首行 `version:`、`/health`、`/v1/telemetry`。
4. 回退：恢复 Gray M（`261220-b0ddd41`）二进制与源码并按旧参数重启。

Upgrade the IQ binary and tagged server source together; verify checksums and the startup `version:` line. Roll back by restoring Gray M `261220-b0ddd41`.

## 13. 已知限制 / Known Limitations

- **Blackwell sm_120a 数值项待实机**：QSA 全 warp 掩码、jmeans barrier、并列 tie-break、PLE 运行时验证需在 Blackwell 上验收（本轮 sm_86 仅编译验证 `engine.cu`）。
- **P0-B.5**：完整 Prefill 与逐步 Decode 的主模型精度全状态等价仍待解决。
- **Top-64**：CUDA 采样惩罚/过滤仍作用于原始分数前 64 个候选。
- Metal 仅贪心；图片输入走 Chat Completions。

Blackwell sm_120a numerical items (QSA warp mask, jmeans barrier, tie-break, PLE runtime) remain pending suitable hardware; P0-B.5 full-state prefill/decode equivalence is still open; CUDA sampling penalties stay within the raw Top-64.