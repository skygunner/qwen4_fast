#!/usr/bin/env bash
# dev regression entrypoint. See tests/REGRESSION.md for the matrix and baselines.
# Usage: bash tests/run_dev_regression.sh cpu|gpu|quality|all
set -u
cd "$(dirname "$0")/.." || exit 2
TIER="${1:-cpu}"
PY="${PY:-/mnt/ssassd/Projects/qwen4_fast/.venv/bin/python}"
BIN="${BIN:-./qwen4_fast_iq}"
M="${M:-./models/iq3_xxs}"
TOK="${TOK:-./models/tokenizer-compat}"
OUT="${OUT:-/tmp/devreg-out}"
mkdir -p "$OUT"
ARGS="--model $M/qwen4_iq.q4iq --ple-gguf $M/Qwen4-35B-A3B-ngram-IQ4_NL.gguf --dflash $M/dflash2_q4.q4iq --expert-profile ./profiles/expert_profile_q4ep.bin --ple-io ram --mmproj $M/mmproj-F16.gguf"
fail=0
run() { # run <name> <log> <cmd...>
  local name="$1" log="$2"; shift 2
  echo "=== $name"
  if "$@" >"$OUT/$log" 2>&1; then echo "PASS $name"; else echo "FAIL $name (see $OUT/$log)"; fail=1; fi
}

cpu_tier() {
  run bash-syntax bash.log bash -n install.sh
  bash -n deploy.sh >>"$OUT/bash.log" 2>&1 || { echo "FAIL deploy.sh syntax"; fail=1; }
  run py-compile pycompile.log "$PY" -m py_compile tools/*.py
  run unit-tests unittest.log "$PY" -m unittest discover -s tests
  if grep -rnqE '^<<<<<<<|^>>>>>>>' csrc tools tests; then echo 'FAIL conflict markers'; fail=1; else echo 'PASS conflict-markers (0)'; fi
}

gpu_tier() {
  [ -x "$BIN" ] || { echo "FAIL missing binary $BIN"; return; }
  run prefill-parity parity.log "$PY" tests/check_prefill_parity.py "$BIN" $ARGS
  run prefix-cache prefix.log "$PY" tests/check_prefix_cache.py "$BIN" $ARGS
  run ple-defaults ple.log "$PY" tests/check_ple_defaults.py "$BIN" $ARGS
  run kv-resident kv.log "$PY" tests/check_kv_resident.py --log-dir "$OUT/kvres" "$BIN" --max-seq 131072 $ARGS
  run vision-prefix vision-prefix.log env M="$PWD/$M" "$PY" tests/check_iq_vision_prefix.py --log "$OUT/vision-prefix.log" "$BIN" $ARGS
  run vision-rope vision-rope.log env M="$PWD/$M" "$PY" tests/check_iq_vision_rope.py --log "$OUT/rope.log" "$BIN" $ARGS
  echo "SKIP draft-cache (needs --instrument probe binary; see REGRESSION.md)"
  echo "SKIP vision-cache (needs a temp vision server; see REGRESSION.md)"
  echo "SKIP ple-profile (needs generated ram/direct logs; see REGRESSION.md)"
}

quality_tier() {
  [ -x "$BIN" ] || { echo "FAIL missing binary $BIN"; return; }
  run gate-a gate.log "$PY" tools/eval_longctx.py --bin "$BIN" --model-dir "$TOK" \
    --lengths 4608,13000 --max-seq 131072 --kv int8 --mode both $ARGS --pf-chunk 8192 --prefix-cache-slots 4
  run gsm8k gsm.log "$PY" tools/eval_accuracy.py --suite gsm8k --configs REF --bin "$BIN" \
    --tokenizer "$TOK" --extra-flags "$ARGS --kv int8 --max-seq 131072 --pf-chunk 8192 --prefix-cache-slots 4" \
    --out-prefix "$OUT/gsm" --gsm-limit 200
  run humaneval he.log "$PY" tools/eval_accuracy.py --suite humaneval --configs REF --bin "$BIN" \
    --tokenizer "$TOK" --extra-flags "$ARGS --kv int8 --max-seq 131072 --pf-chunk 8192 --prefix-cache-slots 4" \
    --out-prefix "$OUT/he" --he-limit 164
}

b4_tier() {
  local bb="${BIN_B4:-./qwen4_fast_iq_b4}"
  [ -x "$bb" ] || { echo "FAIL missing b4 binary $bb (set BIN_B4)"; return; }
  run b4-think-resume b4-think.log "$PY" tests/check_think_resume.py "$bb" $ARGS
  run b4-workspace b4-ws.log "$PY" tests/check_iq_workspace.py ./qwen4_fast_iq "$bb"
  run b4-parity b4-parity.log "$PY" tests/check_prefill_parity.py "$bb" $ARGS
  echo "NOTE b4 draft-cache needs the --instrument probe binary; see REGRESSION.md"
}

case "$TIER" in
  cpu) cpu_tier ;;
  gpu) gpu_tier ;;
  quality) quality_tier ;;
  b4) b4_tier ;;
  all) cpu_tier; gpu_tier; quality_tier ;;
  *) echo "usage: $0 cpu|gpu|quality|all" >&2; exit 2 ;;
esac
echo "=== tier=$TIER done (logs in $OUT)"
[ "$fail" = 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL"
exit "$fail"
