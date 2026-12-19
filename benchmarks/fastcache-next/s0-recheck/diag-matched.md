# S0 Profile 对齐补证（诊断驱动路径修复后复跑）

状态：`READY_FOR_REVIEW`（只修驱动路径并复跑，不重编诊断二进制、不跑 ABBA、不优化引擎）

## 1. 原首版布局不匹配（保留原件）

首版诊断原始日志已完整另存于 [diag/work/first-version/](diag/work/first-version/)（stdout/stderr/diag_run.log，SHA-256 见 §6），工作区 live 文件随后被复跑覆盖——原件以该目录为准。
首版 stdout 明确记录：`Experts resident: 5943/10240 ..., profile=round-robin`，与基线 ABBA/smoke 的 `5975/10240 ..., profile=yes` 不匹配，
故首版分段（MoE 3632.7 / QSA 1640.4 / GDN 1429.3 ms）为探索数据，不能与 baseline 对齐，本文件不引用其数值作结论（仅在 §4 并列展示以显示量级稳定）。

根因：[diag/work/diag_run.py](diag/work/diag_run.py) 的 `REPO = W.parents[3]` 指向 `.../worker/benchmarks/`，
其下不存在 `profiles/expert_profile_q4ep.bin`，于是引擎在缺文件时回退 round-robin（5943）。
修复（仅此一处 + 启动前校验）：

```python
REPO = W.parents[4]  # diag/work is 4 levels below repo root
PROFILE = REPO / "profiles/expert_profile_q4ep.bin"
if not PROFILE.is_file():
    raise SystemExit(...)
```

诊断二进制**未重编**（SHA-256 前后均为 `1cf82319…f8`），运行时旗标与基线一致
（`--ple-io ram --kv int8 --pf-chunk 4096 --no-prefix-cache --vram-reserve-mb 384 --max-seq 131072`），
输入仍为原冻结 `../s0/inputs/{warmup,prefill_40k}.ids.json`。

## 2. 对齐复跑（同配置两次，40K RAM nospec +32）

| 运行 | stdout 专家行 | TTFT_wall | DONE prefill tok/s | 独立日志 |
|---|---|---:|---:|---|
| matched-1 | `5975/10240, profile=yes` | 7.8820 s | 5201.4 | [diag/work/diag-matched-1.log](diag/work/diag-matched-1.log)；stdout/stderr 为当次 live 文件（被 matched-2 覆盖） |
| matched-2 | `5975/10240, profile=yes` | 7.9102 s | 5182.6 | [diag/work/diag-matched-2.log](diag/work/diag-matched-2.log)；live `diag-40k.stdout/stderr.log` 为本次 |
| 基线对照（ABBA RAM 中位） | `5975/10240, profile=yes` | 7.903 s | 5190.9 | [logs/s0-recheck-results.csv](s0-recheck-results.csv) |

matched-1 的逐行 `[diag-pf]` 累计见 `diag-matched-1.log` 附带输出与下方汇总（live stderr 已被 matched-2 覆盖，数值抄录如下并注来源）：
matched-1 累计（gdn/qsa/moe ms）：B=128 时 11.034/2.748/79.816；末行 B=4096 累计 1429.505/1627.467/3689.999（calls 330/110/440）。
matched-2 末行累计：1433.627/1639.605/3702.653。

## 3. 输出一致性（与基线 output ID 比对）

程序核对（T 行拼接）三者 40K 输出均为 32 tokens、逐 token 完全一致、SHA-256 前缀同为 `f983bc100b1d81e7`：

- 诊断 matched-2 == ABBA 基线 `logs/abba-rep1-ram.outids.json["prefill_40k"]`：**True**
- 诊断首版（round-robin）== 基线：**True**（说明输出对专家驻留布局不敏感，但分段时长仍不能互比）
- 诊断 matched-2 == 首版：**True**

即：输出等价成立；不匹配只影响时长可比性，已由对齐复跑消除。

## 4. 实测分段（warmup chunk 已扣除，事件跨度，见原 README §4 口径）

| 运行 | 总 TTFT_wall ms | MoE-span ms (%) | QSA-span ms (%) | GDN-span ms (%) | 三段和 (%) | 残差 ms (%) |
|---|---:|---:|---:|---:|---:|---:|
| matched-1 | 7882.0 | 3610.2 (45.8) | 1624.7 (20.6) | 1418.5 (18.0) | 6653.4 (84.4) | 1228.6 (15.6) |
| matched-2 | 7910.2 | 3622.7 (45.8) | 1636.8 (20.7) | 1422.5 (18.0) | 6682.0 (84.5) | 1228.2 (15.5) |
| 首版 round-robin（参照） | 7935.9 | 3632.7 (45.8) | 1640.4 (20.7) | 1429.3 (18.0) | 6702.4 (84.5) | 1233.5 (15.5) |

两次 matched 分段互差 ≤0.7%（MoE 3610 vs 3623、QSA 1625 vs 1637、GDN 1419 vs 1423），
与首版量级接近但本文件以 matched 两次为准；TTFT 与 ABBA 基线中位差 <0.4%。

## 5. 证据与局限（读法，禁止外推的表述已剔除）

- 这些是 **compute stream 可见事件跨度**，不是纯 kernel 时间：边界处的 hc mix/combine、norm 含在相邻段的跨度启停点之间；
  逐层同步读事件（`cudaEventSynchronize`）会引入未单独测量的扰动。
- **不在 span 的搬运**：MoE 冷专家 DMA 在 `stream_copy`、CPU 专家在主机线程，二者只通过 stream 等待间接影响跨度走钟，
  不被归属到任何一段；残差 15.5% 是「未归属」而非「其他计算」，不能把残差或任一段当作专家时间的下界证明，
  也不能用段占比反推某类 kernel 的纯占用。
- 因此对 S1 大类的证据降格为：**在同布局、同输入下，三类 stream 可见跨度中 MoE 段最宽、其次 QSA、再次 GDN，方向在两次 matched 运行中稳定；
  选大类仍须 Codex 判定，并须结合 `stream_copy` DMA / CPU 专家等待的另行测量**——本补证不单独点名热点。
- n=2（同配置重复），无跨输入分布重复；结论范围仅 40K RAM prefill。

## 6. 产物与指纹

- 本文件；修复后驱动 [diag/work/diag_run.py](diag/work/diag_run.py)（`parents[4]` + profile 存在校验，diff 仅此一处）
- [diag/work/diag-matched-1.log](diag/work/diag-matched-1.log)、[diag/work/diag-matched-2.log](diag/work/diag-matched-2.log)（含 TTFT 与 DONE；matched-1 的 stderr live 文件已被 matched-2 覆盖，逐行累计抄录于 §2）
- [diag/work/first-version/](diag/work/first-version/) 首版原件（stdout SHA-256 `ff4c0cec…c29`，与覆盖前 live stdout 一致）
- 诊断二进制未重编：`qwen4_fast_iq_diag` `1cf82319…f8`；基线 `qwen4_fast_iq` `efe0f32e…6e1`；profile `0d511b8a…9ed`
- 复跑命令：`python3 benchmarks/fastcache-next/s0-recheck/diag/work/diag_run.py`（GPU 开测前仅 kwin 60 MiB/0%）
- 受控源码 `git diff` 仍为空；未动 dev、未 commit/push。
