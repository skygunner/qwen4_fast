# dev 回归测试矩阵 (Regression Matrix)

本 fork `dev` 自上游分叉点（2026-12-13 `647a9a6` 系）以来的全部提交，按主题分组后
映射到可复跑的检查。本文件是跑回归的入口文档；一键脚本见 `tests/run_dev_regression.sh`。

## 第二轮整改的续写和取消验收

运行 `python3 -m unittest tests.test_sample_history tests.test_serve_cancel_id`。在有 g++ 的 Linux 上，测试使用真实管道和宿主 C++ 固定分布，覆盖不同分段、无抽样候选、投机超出、注入标记、增量重试、首 token 前取消、迟到 ID 和下一请求隔离。还应运行下文的原生 CLI 检查和 Python 全量测试。

待设备空闲后，分别验收两个 CUDA 后端。固定种子，在相同候选分布上比较分段和连续生成，另测非零温度分布及 greedy 零差异。强制插入标记会改变上下文，应单独核对随机数位置。对 8K、32K、128K、256K 和 PF4096/PF8192 适用组合，记录未取消请求吞吐、断连到终止确认的耗时、下一请求首字耗时和输出 ID。覆盖冷启动、前缀命中、KV resident、直接读取和内存 PLE、视觉及投机路径。下一请求与冷启动对照，检查丢失或重复 token、缓存污染及显存异常。最后复跑质量门禁。

## 口径

- “每项提交都回归” = 分组清单逐条登记（文末附录为 2026-12-18 的 92 条历史快照）+ 在最终集成树
  (`dev@10c9834`) 上跑完整矩阵验证叠加无副作用。不做逐提交各编译一轮
  （逐轮 GPU 长跑成本不可接受，也无逐轮独立基线）。Gray M 与 2026-12-21 交叉核对整改的后续提交见 CHANGELOG 与审计报告。
- 纯文档/研究记录类提交不产生运行行为，靠其引用的数字验收，不跑引擎。

## 分组与对应验证

| 组 | 主题 | 代表提交 | 行为变化 | 验证入口 | 关键期望 |
|---|---|---|---|---|---|
| A | KV Resident Streaming | `a160ce0` 原型，`f0a5c5d` 默认 65536 | INT8 KV 主机权威 + 有界显存页池；省略 `--kv-resident` 时 INT8 窗口 ≥65536 默认 65536，显式 0 关闭 | `tests/check_kv_resident.py`；`tests/test_serve_kv_resident.py` 单测 | 0/16384 两档 21 请求与原生 INT8 逐 token 一致 + 前缀计数精确 |
| B | Prefix Cache 与检查点 | `e9bfc28`，`63c61cf`，`6f6c38e`，`4e8b165` | 64 对齐检查点复用、长前缀短追加稀疏页直读、视觉前缀回退 | `tests/check_prefix_cache.py`，`tests/check_iq_vision_prefix.py` | cache-off/on 流一致；计数与脚本期望逐一相等 |
| C | 视觉/多模态 | `bf0c297` 视觉塔，`2fe87d4` 合入上游 #21，`c4edb14` CPU AVX2，`1565d31` 位置嵌入边界 | CLIP 编码 + IMROPE 4D 位置 + 视频帧；视觉前缀精确复用 | `tests/check_iq_vision_rope.py`，`tests/check_vision_cache.py`（起临时 serve），单测 `test_serve_image.py` / `test_video_decode.py` | post-image A/B 全 MATCH；跨帧/图像/位置变更计数正确 |
| D | PLE 直读与画像 | `69f1929` 单块重叠，`36a7f7f` 524288 行上限，`4b3096b` 缓存命中重叠 | Direct PLE 与 embed/L0 重叠；`--ple-io` 默认/诊断门控 | `tests/check_ple_defaults.py`，`tests/check_ple_profile.py`（自建双日志比对） | 8 case 参数规格（262144/on 等）+ RAM/direct 行 ID 哈希一致 |
| E | 跨分块一致性 (P0-A) | `bd5abcd` 4096 行投影，`b71f049` 小尾巴，`8b123c0` 窗口分裂，`210d9bb` 草稿边界解耦，`41e7aaf` 验收，`142fe50` P0-A.5 精确化，`cf9d2a8` MoE tile，`dea8f4e` 性能组 | 固定 PF 时的批次形状、草稿提交行数、投影累加与缓存设置解耦 | `tests/check_prefill_parity.py`，`tests/check_iq_draft_cache.py`（需 `--instrument` 诊断二进制），Gate A | PF4096/PF8192 11 对逐流一致；草稿 K/V 缓存无关；Gate A 256/256 exact |
| F | 服务安全与审计修复 | `aa23773` 请求边界，`e3ed583` 输入校验，`ac9aa3b` 本地 API/下载校验，`ef1935e` CI 编译加固 | loopback+Host 双鉴权、`hmac.compare_digest`、原子配置写、停服身份校验 | `tests/test_serve_auth.py` 等 435 单测全集（2 跳过）；`bash -n`；栈检查 | 435 单测 OK（2 跳过）；IQ 非零栈 0、Blackwell 27=基线 |
| G | 服务协议与生成 | `f13ad47` 连接关闭，`8f53956` 可见停，`6a0fd8d` Responses 诊断，`077defa` KV 透传，`936142f` 模式修复 | HTTP 分帧、停字符串、Responses 顺序、采样惩罚（GEN_SP/GEN_D） | 单测 `test_serve_*` 系列（22 文件）；`tools/eval_longctx.py` | 单测 OK；Gate A Needle PASS |
| H | CI/安装/发布 | `fa0a467` 更新校验，`ef1935e` CI 加固，`55d7e67` 发布文档 | fork 更新只吃已校验的稳定二进制；Actions 钉 SHA | `bash -n install.sh deploy.sh`；`tests/test_scaffold_update.py` | 脚本语法通过、更新校验单测通过 |
| I | Live GGUF 直载 | `6714820` `--model auto`，`25b0950` `--iq-model`，`0f2f8fc` f16 次正规数 | 直接读取 GGUF trunk、q4iq 表校验加固 | `tests/test_gguf_trunk.cpp`（需编译运行）+ Gate A（用 q4iq 路径） | 校验逻辑被单测覆盖；非法表拒绝 |
| J | 文档与研究记录 | `1293ae1`/`39a37ba` P0-B.5，`7e6213f` P0-A.5 文档，`237aeb1` 部署文档 | 无运行行为 | `benchmarks/iq-p0b5/reference_projection.py --self-test`（需 numpy 的 venv） | 自测 PASS 行 |
| K/L | 合并与上游同步 | `97c0fa0`+`92275c1` 上游合并，`a812c24`，`04b56fb` 等合并提交 | 把上游 28 提交并入 dev 并保留 fork 语义（零拷贝解析、严格 CSV），fork `main` 与上游镜像对齐 | 全矩阵（叠加后无副作用的证明）+ `gate-report` 证据 | GSM 195/200、HumanEval 150/164 与合并前逐题一致 |

## Gray M 第二轮审计后的回归要求

- 运行验收时请关闭 Python 优化模式。`python -O` 和 `PYTHONOPTIMIZE=1` 会移除部分断言，不能用于回归验收。
- 评测前核对服务实际加载的模型、精度和上下文。流式协议异常要单独记录，不能把断流或错误事件算作模型完成。
- 评分规则变化后，先用相同评分器复测基线，再选择质量阈值。历史成绩仅作历史记录。
- 分阶段惩罚计数的 CPU 协议测试见 [test_sample_history.py](test_sample_history.py)。配套 CUDA 引擎需另做整模型验证，包括自然跨预算回答、强制闭合、前缀增量重试、固定 seed、非零输出惩罚和无惩罚对照。先完成贪心对拍及质量门禁，再发布。

## 2026-12-21 交叉核对整改

两份独立审计交叉核对后批准的整改（提交 `dabd71d` 验收可信度、`848a42a` 信任边界、`2095628` C++ 内存安全、`e26da70` IQ PLE 溢出安全算术）。新增回归：`tests/test_audit_acceptance.py`、`tests/test_audit_trust_boundaries.py`、`tests/test_pack_weights_atomic.py`、`tests/test_vision_mmproj_parse.py`（后者用 g++ + ASan/UBSan 编译抽取的 mmproj 解析器）。当前 CPU 全集 435 项（2 跳过）。

RTX 3080 Ti（sm_86，250 W）实机验收，证据见 `benchmarks/audit-crosscheck-20261221/`：Gate A nospec vs dflash2/hybrid 全 board prompt 0-DIFF；gpu 档六项 PASS；Gate B HumanEval 150/164、GSM8K 189/200（与严格基线一致）。Blackwell sm_120a 的 QSA/jmeans/PLE 运行时验证仍待相应硬件。

## 一键运行

```bash
bash tests/run_dev_regression.sh cpu       # 语法检查及当前 tests/ 单测
bash tests/run_dev_regression.sh gpu       # 需要独占 GPU
# 下方阈值来自本页的 RTX 3080 Ti IQ3_XXS 基线。其他模型、题集或评分版本需单独校准。
export GSM_MIN_CORRECT=189 HE_MIN_PASSED=150
bash tests/run_dev_regression.sh quality   # 两组模式对照与两项质量门禁
bash tests/run_dev_regression.sh all       # cpu + gpu + quality
```

`BIN` 可指定独立候选引擎，`M` 和 `TOK` 分别指定模型与 tokenizer，`PY` 可覆盖本地 `.venv/bin/python`。默认日志目录由 `mktemp` 为每次执行创建。`OUT` 可指定空目录，避免复用含 `kvres` 的旧目录。GPU 测试默认使用 `./qwen4_fast_iq` 和 `models/iq3_xxs/`。

`quality` 对 board 和长上下文均执行 `both` 与 `hybrid-both`，比较 nospec、dflash2、hybrid 的完整 token 序列。还要求完整 GSM8K-200 和 HumanEval-164 结果达到指定最低通过数。缺少阈值时请用 `tools/eval_accuracy.py` 单独测量，不应当作门禁通过。HumanEval 运行依赖 Linux Bubblewrap 和系统 Python，见[隔离要求](../docs/SAFETY.md)。

另用 `tests/check_native_context_tail.py "$BIN"` 加上模型、PLE、草稿及专家参数验证上下文尾部，IQ 可再加 `--temp 0.7 --seed 42`。采样分布与 GPU Top-64 检查见[采样契约](../docs/sampling.md)。

本机 RTX 3080 Ti、IQ3_XXS 历史基线如下。

- Gate A 4608/13000：Parity 256/256 exact，Needle PASS
- GSM8K-200：2026-12-20 严格最终答案评分重新校准为 189/200（旧 Gray M 二进制与 `ef920d3` 候选在同一新版评分器上均为 189/200，逐题得分、预测、诊断答案和 token 数一致）。此前宽松评分 195/200（错题 [12,30,87,119,163]）作为历史记录保留。
- HumanEval-164：150/164
- IQ 非零 STACK：0；Blackwell 非零 STACK：27（历史基线）

## 已知坑（跑之前看一眼）

- `check_ple_defaults.py` 的 GEN 行 stops 哨兵必须是 `-`（协议：`-`=默认 stops）；
  `-1` 会被 `parse_token_ids` 按词表范围拒绝（`e3ed583` 后引擎行为，单测有保护）。
- `check_iq_draft_cache.py` 需要带 `QWEN4_TEST_DRAFT_RING` 探针的诊断二进制：
  先用脚本 `--instrument` 生成源码编译，或直接用该模式跑（脚本内含说明）。
- `reference_projection.py --self-test` 需要装有 numpy 的 Python
  （如 `/mnt/ssassd/Projects/llm-evaluation/.venv/bin/python`）；仓库 `.venv` 没有 numpy。
- `check_vision_cache.py` 需要先起一个 vision-enabled 的临时 serve（脚本头部有用法），
  跑完记得停服务。
- `check_ple_profile.py` 是日志对比器，没有现成日志时先用 `--profile-step`
  分别跑 RAM/direct 生成两份日志再比对。
- `check_iq_resume_cancel.py <候选 IQ 二进制> <含模型与 tokenizer 的仓库路径>` 在独占 GPU 下验证 PF4096/8192 的 8K、32K、128K、256K 首块取消与同进程恢复，以及三模式固定种子 RNG 续接（含重置 offset 负对照）。它独占创建 `logs/acceptance.jsonl`，重复执行请为旧证据保留独立名称。逐阶段相同 prompt 和 RNG offset 的重放应一致，连续与分段生成可能存在数值路径差异，另行记录。

## 失败定位顺序

1. 先看是脚本断言（期望过期）还是引擎行为：对着期望计数/规格行读引擎 stderr。
2. 单变量：只改一个参数/一处哨兵复跑，确认相关性再考虑改代码。
3. 行为有意改变（如 `e3ed583` 收紧校验）→ 改测试期望并单独提交；行为无意回归 → 停下来报告，不要顺手改逻辑。

## 附录：92 个提交逐条清单（origin/main..dev，2026-12-12 ~ 2026-12-18）

| SHA 日期 | 组 | 主题 |
|---|---|---|
| `04b56fb` 2026-12-12 | F 服务安全与审计修复 | Merge branch 'fix/require-api-key-off-loopback' into dev |
| `f60e06d` 2026-12-12 | J 文档与研究记录 | Record eight additional paired 40K hybrid runs |
| `e9bfc28` 2026-12-12 | B Prefix Cache 与检查点 | Add opt-in CUDA IQ prefix checkpoints for repeated agent turns |
| `bf0c297` 2026-12-12 | C 视觉/多模态 | feat(vision): multimodal input - CLIP tower (GPU/CPU), IMROPE 4D positions, video frames, smart_resize |
| `38a0358` 2026-12-12 | G 服务协议与生成 | fix(serve): normalize serve.py to LF line endings |
| `d34ce0f` 2026-12-12 | D PLE 直读与画像 | Gate per-request IQ Direct PLE diagnostics behind --debug=true |
| `a61cb76` 2026-12-12 | B Prefix Cache 与检查点 | Merge IQ prefix checkpoints and opt-in Direct PLE diagnostics into dev |
| `9f4179c` 2026-12-12 | G 服务协议与生成 | Identify the fastcache fork in the server startup banner |
| `0f49f43` 2026-12-12 | D PLE 直读与画像 | Document FastCache setup and add six portable IQ3_XXS launch examples |
| `2fe87d4` 2026-12-12 | C 视觉/多模态 | Merge upstream PR #21 vision support into FastCache dev |
| `031c0bc` 2026-12-12 | C 视觉/多模态 | Guide agents through target-specific CPU and GPU builds and CPU vision thread validation |
| `28a8a50` 2026-12-13 | D PLE 直读与画像 | Record optional PLE Direct optimization experiments P1–P3 |
| `2b003f3` 2026-12-13 | C 视觉/多模态 | Reset IQ RoPE offset before text prefill after visual inputs |
| `8d77927` 2026-12-13 | G 服务协议与生成 | Preserve Responses output indexes and order across tool calls and text |
| `4149f57` 2026-12-13 | E 跨分块一致性(P0-A系) | Withhold only partial stop strings across SSE batches and check decoder flush |
| `d2914b0` 2026-12-13 | Z 其他 | Synchronize CUDA Top-64 counts before tie collection in both stages |
| `cba67bf` 2026-12-13 | D PLE 直读与画像 | Enforce complete long-context parity and run regression tests on dev |
| `5a53c4d` 2026-12-13 | Z 其他 | Check daemon identity and abort updates on failed shutdown |
| `bc7bd72` 2026-12-13 | F 服务安全与审计修复 | Bound ffmpeg output and enforce timeout during video decoding |
| `69f1929` 2026-12-13 | D PLE 直读与画像 | Overlap Direct PLE staging with layer zero for single-chunk prefill |
| `36a7f7f` 2026-12-13 | D PLE 直读与画像 | Allow up to 524288 Direct PLE rows without raising the default |
| `dd95ef2` 2026-12-13 | D PLE 直读与画像 | Record sm_86 audit verification and Direct PLE benchmark decisions |
| `237aeb1` 2026-12-13 | J 文档与研究记录 | Document FastCache rollout, Direct tuning and post-upgrade checks |
| `dea8f4e` 2026-12-13 | E 跨分块一致性(P0-A系) | Optimize CUDA IQ prefill with MoE staging overlap, IQ3_S sign expansion and deferred GDN rounding |
| `f13ad47` 2026-12-13 | G 服务协议与生成 | fix(serve): close HTTP/1.1 connections on rejected POST requests |
| `1763d78` 2026-12-13 | G 服务协议与生成 | feat(serve): expose runtime model discovery and native reasoning levels |
| `cf9d2a8` 2026-12-14 | E 跨分块一致性(P0-A系) | fix(iq): cover every routed MoE tile in large prefill chunks |
| `a812c24` 2026-12-14 | E 跨分块一致性(P0-A系) | Merge upstream 647a9a6 into dev and retain IQ MoE prefill hotfix |
| `aa23773` 2026-12-14 | F 服务安全与审计修复 | fix(serve): bound and validate requests, honor protocol stops and ordering, restrict health and previews |
| `bd34ebc` 2026-12-14 | G 服务协议与生成 | docs: scope stack claims to measured builds and record sm_86 assembler A/B results |
| `7104c60` 2026-12-14 | D PLE 直读与画像 | fix(iq,metal): validate CLI prompts, draft vocabulary and PLE metadata before use |
| `f35ab9b` 2026-12-14 | E 跨分块一致性(P0-A系) | docs: track audit dispositions, upstream PRs, platform gaps and parity checks |
| `6714820` 2026-12-14 | Z 其他 | feat(iq): load Qwen4-35B-A3B GGUF trunk directly (--model auto) |
| `0f2f8fc` 2026-12-14 | H CI/安装/发布 | fix(iq): f16 subnormals, Windows-portable seeks, sequential MoE expert reads |
| `fab63cd` 2026-12-14 | Z 其他 | simplify sequential expert read to direct fread per expert |
| `25b0950` 2026-12-14 | G 服务协议与生成 | feat(serve): --iq-model override for CUDA IQ trunk .gguf/.q4iq |
| `d58a763` 2026-12-14 | G 服务协议与生成 | fix(serve): preserve explicit --track with --iq-model |
| `b105cdf` 2026-12-14 | J 文档与研究记录 | docs(iq): document GGUF usage and measured sm_86 A/B results |
| `80541e3` 2026-12-14 | K 合并提交 | Merge direct GGUF loading for CUDA IQ while retaining Q4IQ compatibility |
| `d5270f2` 2026-12-14 | Z 其他 | test(gguf): isolate synthetic fixtures in unique temp dir |
| `faca69e` 2026-12-14 | G 服务协议与生成 | docs: propose shared launch configuration for upstream discussion |
| `f8b329a` 2026-12-14 | J 文档与研究记录 | docs: detail launch RFC with 15 review sections, flows and migration tests |
| `cd84b04` 2026-12-14 | D PLE 直读与画像 | docs(iq): show Live GGUF server options and BF16 direct PLE startup in English and Chinese |
| `4b3096b` 2026-12-14 | D PLE 直读与画像 | iq: overlap direct PLE reads on single-chunk cache hits |
| `6f6c38e` 2026-12-14 | B Prefix Cache 与检查点 | iq: resume exact visual prefixes and retain a fallback before the first image |
| `fcf9929` 2026-12-14 | C 视觉/多模态 | vision: reuse CPU weight rows across four patches in the portable GEMM path |
| `47e4413` 2026-12-14 | B Prefix Cache 与检查点 | test(iq): compare visual prefix counts and token IDs across frame, image and position changes |
| `b6778d0` 2026-12-14 | C 视觉/多模态 | test(iq): check visual spans across chunk boundaries and precise suffix lengths |
| `c6dcf82` 2026-12-14 | C 视觉/多模态 | docs(iq): record multimodal cache behavior, Swift replays and CPU vision validation |
| `41243da` 2026-12-14 | J 文档与研究记录 | docs: propose runtime model discovery and safe client configuration sync |
| `767682d` 2026-12-14 | K 合并提交 | Merge client discovery RFC from skygunner/dev |
| `761970b` 2026-12-14 | B Prefix Cache 与检查点 | docs(iq): record sanitized OpenCode visual prefix and image cache counters |
| `8cb8641` 2026-12-14 | G 服务协议与生成 | bench: distinguish server output defaults from thinking budgets and isolate warmup logs |
| `000a5ea` 2026-12-14 | G 服务协议与生成 | launch: set a 16,384-token thinking budget in IQ launchers and document server defaults |
| `c4edb14` 2026-12-14 | C 视觉/多模态 | vision: accelerate CPU image encoding with runtime AVX2 dispatch and portable fallback |
| `0f2655e` 2026-12-15 | J 文档与研究记录 | docs: separate the Phase 1 review from the wider launch proposal |
| `a160ce0` 2026-12-15 | A KV Resident Streaming | iq: prototype opt-in INT8 KV streaming with a bounded GPU page pool |
| `63c61cf` 2026-12-15 | E 跨分块一致性(P0-A系) | iq: reuse the last full text chunk when a prompt is extended |
| `b7dbdfc` 2026-12-15 | A KV Resident Streaming | docs: ship Gray I opt-in IQ KV streaming guide and measured controls |
| `cda8e65` 2026-12-16 | G 服务协议与生成 | fix(cli): safely stop manually launched Linux serve.py pipelines |
| `6fddc9e` 2026-12-16 | B Prefix Cache 与检查点 | fix(launchers): reuse IQ prefixes for budgeted 64K and 128K requests |
| `9ee491d` 2026-12-16 | Z 其他 | fix(cli): recognize python -u when stopping manual IQ launchers |
| `21f7d7d` 2026-12-16 | J 文档与研究记录 | docs: publish Gray J launcher defaults, upgrade notes and cache measurements |
| `077defa` 2026-12-16 | G 服务协议与生成 | fix(iq): forward native KV residency and reject ineffective streaming flags |
| `1565d31` 2026-12-16 | C 视觉/多模态 | fix(vision): replicate patch-grid edges when upsampling position embeddings |
| `fa0a467` 2026-12-16 | H CI/安装/发布 | fix(update): keep fork installs on verified stable fork binaries |
| `8f53956` 2026-12-16 | G 服务协议与生成 | fix(chat): stop consuming output and later tool calls at the first visible stop string |
| `4e8b165` 2026-12-16 | B Prefix Cache 与检查点 | perf(iq): resolve sparse pages for 9–64 token appends on long prefix hits |
| `db6c9ee` 2026-12-16 | Z 其他 | fix(iq): report net INT8 KV memory savings and warn on oversized pools |
| `c269f8a` 2026-12-16 | G 服务协议与生成 | test(serve): isolate CUDA launch cases from host platform selection |
| `05c55e6` 2026-12-16 | G 服务协议与生成 | docs(iq): record short-append measurements, KV sizing and thinking replay limits |
| `f0a5c5d` 2026-12-16 | A KV Resident Streaming | feat(iq): default INT8 KV streaming to 65536 tokens for eligible windows |
| `52e7b4e` 2026-12-16 | J 文档与研究记录 | docs: publish Gray K upgrade, rollback and dual-cuBLAS validation |
| `6a0fd8d` 2026-12-16 | D PLE 直读与画像 | fix(serve): distinguish Responses disconnects from completion and log stop diagnostics |
| `55d7e67` 2026-12-16 | H CI/安装/发布 | docs(release): cover Windows IQ CUDA 12.8 and 13.x packages in fork releases |
| `1fbdb36` 2026-12-18 | E 跨分块一致性(P0-A系) | Keep the prefill report scoped to standard engine measurements |
| `e3ed583` 2026-12-18 | F 服务安全与审计修复 | Align single-token MoE math, bound draft candidates and validate native inputs |
| `ac9aa3b` 2026-12-18 | F 服务安全与审计修复 | Protect local API access, client settings and verified model and binary downloads |
| `ef1935e` 2026-12-18 | F 服务安全与审计修复 | Compile CUDA in CI, harden release packaging and document general audit results |
| `bd5abcd` 2026-12-18 | E 跨分块一致性(P0-A系) | Use consistent 4096-row cuBLAS projection shapes across IQ prefill batches |
| `b71f049` 2026-12-18 | D PLE 直读与画像 | Preserve small prefill tails and use identical batch sizes for PLE lookahead |
| `8b123c0` 2026-12-18 | E 跨分块一致性(P0-A系) | Split crossing DFlash windows at the projection boundary using full-batch tap offsets |
| `210d9bb` 2026-12-18 | B Prefix Cache 与检查点 | Align cached draft computation without changing prefix checkpoint positions |
| `41e7aaf` 2026-12-18 | E 跨分块一致性(P0-A系) | Check IQ prefill parity across cache hits and record paired GPU validation |
| `142fe50` 2026-12-18 | E 跨分块一致性(P0-A系) | Make IQ DFlash prefill cache-independent with precise projections |
| `7e6213f` 2026-12-18 | E 跨分块一致性(P0-A系) | Document the P0-A.5 DFlash prefill fix in code and research notes |
| `1293ae1` 2026-12-18 | J 文档与研究记录 | Document P0-B.5 HC numerical research and independent reference |
| `39a37ba` 2026-12-18 | J 文档与研究记录 | Close P0-B.5 stage 2: record HC-up/QKVZ/recurrence evidence and candidate rejections |
| `97c0fa0` 2026-12-18 | L 上游同步与收尾 | Merge remote-tracking branch 'origin/main' into merge/upstream-sync-20261218 |
| `92275c1` 2026-12-18 | L 上游同步与收尾 | Merge follow-up: adapt IQ IMG parsing to upstream next_tok protocol |
| `6b1b4c2` 2026-12-18 | L 上游同步与收尾 | Document fork/upstream branch discipline after upstream sync |
| `936142f` 2026-12-18 | L 上游同步与收尾 | Restore executable bit on tools/serve.py (matches upstream) |


## b4 增量附录（dev 之上的 8 个提交）

`b4 = dev + 下面 8 个提交`（`dev ⊆ b4`，`origin/main..b4` 共 100）。二进制部署名
`qwen4_fast_iq_b4`（由 `d425052` 树编译，含下方记录的本地回归修复）。

| SHA | 主题 | 验证 |
|---|---|---|
| `e9ed6ac` | B4 原型：THINK_SAVE/RESUME/REPLAY 协议 + cancelled-save 测试 | `check_think_resume.py`、`test_serve_think_resume.py`（7 单测） |
| `eda1146` | 对齐检查点复用守卫 + 长会话验收记录 | `check_think_resume.py` 对齐段；`benchmarks/think-resume/long-agent/` |
| `197deba` | serve 侧 B4 开关（默认开启雏形） | `test_serve_think_resume.py` CLI/覆盖用例 |
| `53dc3c6` | 改为 opt-in 默认（`QWEN4_THINK_RESUME` 默认 0） | 同上（None→0 期望）；本文默认以 opt-in 为准 |
| `c669c03` | 精确文本检查点复用（prompt-end slot + end_norm 行） | `check_prefill_parity.py` 重复提示精确命中段 |
| `9cbdc64` | DFlash scratch 界定在滑窗内 + PLE key 存储复用 | `check_iq_workspace.py`（dev/b4 双二进制 48 流） |
| `e076947` | segment 批形状按 `first_end` 计算（HIT/REPLAY 一致） | `check_think_resume.py`（34 请求逐 token 一致） |
| `d425052` | parity 期望更新（精确复用） | `check_prefill_parity.py` PASS 11 |

B4 文件面：`csrc/engine_iq.cu`、`csrc/prefix_cache.cuh`、`csrc/engine.cu`（仅签名适配）、
`tools/serve.py`、`tests/check_think_resume.py`、`tests/check_iq_workspace.py`、
`tests/test_serve_think_resume.py`。`find_best_slot` 并存 `max_pos`（B4）+
`allow_exact`（B4）+`need_df`（上游/d​ev）；Blackwell 调用传 `allow_exact=false`。

### 回归中发现的真实问题与修复（2026-12-19）

**症状**：b4 二进制在 `check_iq_draft_cache.py` 的 P0-A.5 草稿缓存无关性检查上失败。
`PF4096` 下 6099-token 请求的草稿环（`k0..k4` / `v0..v4` 共 10 个字段）在
cache-off 与 cache-on 之间不一致；PF8192 无此差异。

**根因**：B4 把 DFlash 提交起点写成 `skip = max(df_win_start - p, tap_start)`。
当 `df_target`（由缓存设置决定：cache off 时退化为 `segment_end`/`N`；cache on
时是 `ckpt_target`/`df_ckpt_target` 等）落在本批**之外**时，`df_win_start - p`
会变成大的正数，于是 cache-off 的首块只提交 45 行（走 Q8 decode 路径），而
cache-on 提交整窗 2048 行（走 GEMM 路径）——同一批 token 两条投影路径，直接把
dev 上 `142fe50` 修好的 P0-A.5 cache-independent 语义又打破了。

**修复**（`csrc/engine_iq.cu`）：`df_win_start` 只能在本批**内部**裁剪提交起点，
目标在本批之前或恰在本批末尾时必须提交整窗：

```c
const int tap_start = B - std::min(B, DF_SLIDING_WIN);
const int skip = df_target > p && df_target < p + B
    ? std::max(df_win_start - p, tap_start) : tap_start;
```

**同时修的脚本期望**：`tests/check_iq_draft_cache.py` 在 B4 精确复用下有两处过期
——PF4096 的重复 4608 请求改为命中 prompt-end 槽（`reused=4608`），PF8192 下
4608 < 8192 不保存 prompt-end 槽（重复请求 `reused=0`）；这两个期望已与实测
一致。`tests/check_ple_defaults.py` 的 stops 哨兵 `-1` 在 `e3ed583` 收紧词表校验
后被拒绝，改为协议默认 `-`。

**验证**（RTX 3080 Ti，IQ3_XXS，`qwen4_fast_iq_b4`）：

| 检查 | 结果 |
|---|---|
| `check_iq_draft_cache.py` | PASS，两段各 `7 paired requests, 70 ring fields`，cache-independent |
| `check_think_resume.py` | PASS 34 requests（resume 省 8173 token，replay 逐 token 一致） |
| `check_prefill_parity.py` | PASS 11（PF4096/PF8192 全对一致，含重复与追加） |
| `check_ple_defaults.py` | 8 case 全 PASS + `PASS invalid options` |
| 其余矩阵 | 198 单测、prefix cache、kv resident、vision 三件套、Gate A、GSM 195/200、HumanEval 150/164 全过 |

证据：`/tmp/b4reg-logs/`（本轮临时日志）、`evaluations/qwen4-p0b5-20261218-8JfNuxyb/b4reg-*`。

一键入口的 b4 档位：`bash tests/run_dev_regression.sh b4`（BIN 默认
`./qwen4_fast_iq_b4`，额外跑 think_resume + workspace + draft-cache 说明）。
