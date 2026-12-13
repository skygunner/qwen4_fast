# CUDA 13.5 sm_86 assembler comparison

Gray D (a812c24), RTX 3080 Ti, CUDA 13.5.79, g++-11, Debian 12 sysroot. Both binaries used -O3 --use_fast_math -arch=sm_86. The only build flag under test was -Xptxas=-O1. SHA-256 and cuobjdump resource counts follow.

| variant | SHA-256 | kernels with nonzero stack |
|---|---|---|
| default | 34c0b1080ee14a6abf77f0d652a4eba2110ee2822f92812b0b6301730b982070 | 1/709, k_moe_gu_silu_q8_pf<12>, STACK 8 LOCAL 0 |
| O1 | a55ebb9b82ff780a9571f85b468ca3b2dfa63835b9483c841f3797c9b92c8f28 | 0/709 |

IQ3_XXS, IQ4_NL PLE in RAM, INT8 KV, max sequence 131072, prefill chunk 4096, prefix cache off, VRAM budget 11600 MiB with 192 MiB reserve. Each launch reported 5842 resident experts. Greedy, seed 42, 128 token limit. Used the first board prompt and a 20167-token regression prompt. Private prompts and completions omitted.

[Raw throughput and token hashes](ptxas.txt) come from DONE and T records. Launch order was default, O1, O1, default. Each launch started with a 4096-token warmup excluded from the medians. Three repeats per cell per launch, six samples per variant. Token lists matched exactly for each prompt across all modes and builds.

| tokens | mode | default decode tok/s | O1 decode tok/s | relative change |
|---|---|---:|---:|---:|
|36|nospec|151.60|139.00|−8.31%|
|36|hybrid|230.15|218.45|−5.08%|
|36|dflash2|228.15|216.90|−4.93%|
|20167|nospec|141.60|134.15|−5.26%|
|20167|hybrid|176.65|162.55|−7.98%|
|20167|dflash2|183.70|173.85|−5.36%|

All six median prefill rates also fell (0.91–2.45%). Reject a global O1 change. This measures the whole IQ3_XXS workload on one card. It cannot isolate the Q4_K kernel or establish spills from a stack count.
