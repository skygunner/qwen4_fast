# S0.1 端到端基线验收

通过基线对照验收。OpenCode 在 detached worktree `237aeb1` 运行，Codex 核对了 [实际执行顺序](execution-order.json)、当次本地原始控制台日志 `logs/run-abba.log`、[逐次数据](s0-recheck-results.csv)和四份 `.outids.json`，输出 ID 文件的 SHA-256 一致。这个结果覆盖该矩阵的 RAM／Direct 一致性。全板投机 parity 和发布 gate 另行验证。

| RTX 3080 Ti，INT8 KV，pf4096 | RAM 两次中位数 | Direct 两次中位数 |
|---|---:|---:|
| 4,096 tokens，nospec TTFT | 0.763 s | 0.989 s |
| 40,960 tokens，nospec TTFT | 7.903 s | 8.311 s |
| 55-token 输入 + 96-token 输出，hybrid decode | 257.3 tok/s | 247.9 tok/s |

同一二进制、权重、输入 ID 和输出预算。进程顺序为 RAM → Direct → Direct → RAM，关闭 prefix cache 和 debug。每进程先跑 128-token 预热，再依次测 40K、4K、短 decode。Direct 行缓存按进程重新创建，后面的请求继承同进程行缓存。未清空 OS 缓存。[独立诊断摘要](direct-debug-snapshot.csv)（本地原始日志 `logs/direct-debug-snapshot.stderr.log`）显示 40K 同步 staging 约 374 ms、4K `prefetch_wait` 约 230 ms、短 decode PLE reader 约 30 ms。该诊断未计入上表，也无法单独为端到端差距归因。

复跑时在独立工作树用 `nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_86 -Xcompiler=-mavx2,-mfma,-mf16c csrc/engine_iq.cu -lcublas -o qwen4_fast_iq` 构建，然后运行 `python3 benchmarks/fastcache-next/s0-recheck/run_abba.py --reps 2 --debug-snapshot`。将本目录和同级 `s0/inputs` 一并放进该工作树，脚本会写回该副本的日志和 CSV。模型、PLE 和 drafter 取 `~/.qwen4_fast/models/iq3_xxs`，专家 profile 取仓库 `profiles/expert_profile_q4ep.bin`。

## 40K RAM 分段验收

首版诊断实际回退到 round-robin 布局，退回。修复驱动路径后，两次均为 `5975/10240, profile=yes`，与 ABBA 一致。以冷 prefill TTFT 为分母，MoE 相关跨度约 46%，QSA 约 21%，GDN 约 18%。四份 ABBA 的 40K 输出一致，第二次有效诊断的 32-token 输出也已与其逐 token 核对。该诊断记录的是 compute stream 可见跨度，可能包含等待或计时扰动。首个有效复测的逐层 stderr 被下一次复测覆盖，第二次有完整原始记录。详见[交付记录](diag-matched.md)、[可审查诊断 patch](diag/diag-events.patch)和[复测日志](diag/work/diag-40k.stderr.log)。
