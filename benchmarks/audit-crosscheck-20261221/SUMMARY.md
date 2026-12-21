# Cross-check audit GPU acceptance — RTX 3080 Ti (sm_86), 250 W cap

Date: 2026-12-21. Binary: `.temp/qwen4_fast_iq_sm86` built from `dev` with the
Phase 2/3 native fixes (bounds-checked mmproj parser, overflow-safe IQ PLE head
range check). Model: `models/iq3_xxs` (IQ3_XXS + IQ4_NL PLE + DFlash2), KV int8,
`--max-seq 8192` (board) / `131072` (gpu tier). Power limited to 250 W; observed
~248 W under load.

## Gate A — speculative 0-diff parity (temp=0)

`tools/bench_iq_3090_4070.py --mode both` and `--mode hybrid-both`:

```
[PARITY]  256/256 exact match (0-DIFF PASS)   (code / math / reason / json)
[PARITY]  212/212 exact match (0-DIFF PASS)   (edit)
```

Both nospec-vs-dflash2 (`gate-a-both.log`) and nospec-vs-hybrid
(`gate-a-hybrid-both.log`) are bit-exact on every board prompt.

## GPU regression tier — RESULT: PASS

`bash tests/run_dev_regression.sh gpu` (logs in `gpu/`):

- prefill-parity: PASS (11 PF4096/PF8192 pairs incl. repeat/append)
- prefix-cache: PASS (cache-off reference + exact reuse counts)
- ple-defaults: PASS (RAM/direct, prefetch on/off, cache 0/262144/524288; 9 matching streams each)
- kv-resident: PASS (21 requests exact INT8 KV parity + prefix counts)
- vision-prefix: PASS (hardened mmproj parser handles the real mmproj-F16.gguf)
- vision-rope: PASS

## Gate B — accuracy (greedy, strict final-answer scoring)

`tools/eval_accuracy.py --suite all --configs IQ` (measurement):

- HumanEval-164: **150/164 (91.46 %)** — matches the strict baseline in `tests/REGRESSION.md`.
- GSM8K-200: **189/200 (94.50 %)** — matches the strict baseline.

No quality regression from the safety/validation changes (valid-model outputs
unchanged; Gate A 0-diff confirms).

## Not verified here (requires other hardware)

- Blackwell sm_120a QSA/jmeans numerical fixes and PLE safetensors runtime
  validation: this host is sm_86; `engine.cu` compiles for sm_120a (exit 0) but
  the Blackwell kernels cannot run here. Those items remain 待实机.