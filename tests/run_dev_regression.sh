#!/usr/bin/env bash
# dev regression entrypoint. See tests/REGRESSION.md for the matrix and baselines.
# Usage: bash tests/run_dev_regression.sh cpu|gpu|quality|all|b4
# quality/all require GSM_MIN_CORRECT (out of 200) and HE_MIN_PASSED (out of 164).
# For measurement alone run tools/eval_accuracy.py without thresholds.
set -u
cd "$(dirname "$0")/.." || exit 2
TIER="${1:-cpu}"
PY="${PY:-.venv/bin/python}"
if [[ $PY == .venv/bin/python && ! -x $PY ]]; then PY=python3; fi
# Check the selected interpreter, including wrappers that inject -O or -OO.
if ! debug=$("$PY" -c 'print(int(__debug__))') || [[ $debug != 1 ]]; then
  echo 'FAIL regression requires Python with assertions enabled. Check PY, -O/-OO and PYTHONOPTIMIZE.' >&2
  echo 'RESULT: FAIL'
  exit 1
fi
BIN="${BIN:-./qwen4_fast_iq}"
M="${M:-./models/iq3_xxs}"
TOK="${TOK:-./models/tokenizer-compat}"
if [[ -z ${OUT:-} ]]; then
  OUT=$(mktemp -d "${TMPDIR:-/tmp}/devreg-out.XXXXXXXX") || exit 2
else
  mkdir -p "$OUT" || exit 2
fi
MODEL_ARGS=(--model "$M/qwen4_iq.q4iq" --ple-gguf "$M/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
            --dflash "$M/dflash2_q4.q4iq" --expert-profile ./profiles/expert_profile_q4ep.bin)
ARGS=("${MODEL_ARGS[@]}" --ple-io ram --mmproj "$M/mmproj-F16.gguf")
fail=0
ran=0
require_bin() {
  if [[ ! -f $1 || ! -x $1 ]]; then
    echo "FAIL missing or non-executable binary $1" >&2
    fail=1
    return 1
  fi
}

run() { # run <name> <log> <cmd...>
  local name="$1" log="$OUT/$2"; shift 2
  echo "=== $name"
  ran=$((ran + 1))
  if ! "$@" >"$log" 2>&1; then
    echo "FAIL $name (see $log)"
    fail=1
  elif [[ $name != bash-syntax && $name != py-compile && ! -s $log ]]; then
    echo "FAIL $name produced no test output (see $log)"
    fail=1
  elif [[ $name == unit-tests ]] && ! grep -Eq '^Ran [1-9][0-9]* tests? in ' "$log"; then
    echo "FAIL no unit tests ran (see $log)"
    fail=1
  elif [[ $name == gsm8k || $name == humaneval ]] && ! grep -Fxq 'QUALITY GATE: PASS' "$log"; then
    echo "FAIL $name missing quality comparison (see $log)"
    fail=1
  else
    echo "PASS $name"
  fi
}

cpu_tier() {
  run bash-syntax bash.log bash -n install.sh
  bash -n deploy.sh >>"$OUT/bash.log" 2>&1 || { echo "FAIL deploy.sh syntax"; fail=1; }
  run py-compile pycompile.log "$PY" -m py_compile tools/*.py
  run unit-tests unittest.log "$PY" -m unittest discover -s tests
  run kv-resident-parser kv-parser.log "$PY" tests/check_kv_resident.py --self-check
  grep -rnE '^<<<<<<<|^>>>>>>>' csrc tools tests >"$OUT/conflicts.log" 2>&1
  if [[ $? == 1 ]]; then echo 'PASS conflict-markers (0)'; else echo 'FAIL conflict marker check'; fail=1; fi
}

gpu_tier() {
  require_bin "$BIN" || return 1
  run prefill-parity parity.log "$PY" tests/check_prefill_parity.py "$BIN" "${ARGS[@]}"
  run prefix-cache prefix.log "$PY" tests/check_prefix_cache.py "$BIN" "${ARGS[@]}"
  run ple-defaults ple.log "$PY" tests/check_ple_defaults.py "$BIN" "${ARGS[@]}"
  run kv-resident kv.log "$PY" tests/check_kv_resident.py --log-dir "$OUT/kvres" "$BIN" --max-seq 131072 "${ARGS[@]}"
  run vision-prefix vision-prefix.log env M="$M" "$PY" tests/check_iq_vision_prefix.py --log "$OUT/prefix-engine.log" "$BIN" "${ARGS[@]}"
  run vision-rope vision-rope.log env M="$M" "$PY" tests/check_iq_vision_rope.py --log "$OUT/rope.log" "$BIN" "${ARGS[@]}"
  echo "SKIP draft-cache (needs --instrument probe binary; see REGRESSION.md)"
  echo "SKIP vision-cache (needs a temp vision server; see REGRESSION.md)"
  echo "SKIP ple-profile (needs generated ram/direct logs; see REGRESSION.md)"
}

quality_tier() {
  require_bin "$BIN" || return 1
  if [[ ! ${GSM_MIN_CORRECT:-} =~ ^[1-9][0-9]{0,2}$ || ! ${HE_MIN_PASSED:-} =~ ^[1-9][0-9]{0,2}$ ]] ||
     (( GSM_MIN_CORRECT > 200 || HE_MIN_PASSED > 164 )); then
    echo 'FAIL quality requires GSM_MIN_CORRECT (1..200) and HE_MIN_PASSED (1..164)' >&2
    fail=1
    return 1
  fi
  local mode
  for mode in both hybrid-both; do
    run "board-$mode" "board-$mode.log" "$PY" tools/bench_iq_3090_4070.py --bin "$BIN" --tokenizer "$TOK" \
      --max-seq 131072 --kv int8 --mode "$mode" "${MODEL_ARGS[@]}"
    run "gate-a-$mode" "gate-$mode.log" "$PY" tools/eval_longctx.py --bin "$BIN" --model-dir "$TOK" \
      --lengths 4608,13000 --max-seq 131072 --kv int8 --mode "$mode" "${ARGS[@]}" --pf-chunk 8192 --prefix-cache-slots 4
  done
  local flags
  printf -v flags '%q ' "${ARGS[@]}" --kv int8 --max-seq 131072 --pf-chunk 8192 --prefix-cache-slots 4
  run gsm8k gsm.log "$PY" tools/eval_accuracy.py --suite gsm8k --configs IQ --bin "$BIN" \
    --tokenizer "$TOK" --extra-flags "$flags" --out-prefix "$OUT/gsm" --gsm-limit 200 \
    --require-gate --min-gsm-correct "$GSM_MIN_CORRECT"
  run humaneval he.log "$PY" tools/eval_accuracy.py --suite humaneval --configs IQ --bin "$BIN" \
    --tokenizer "$TOK" --extra-flags "$flags" --out-prefix "$OUT/he" --he-limit 164 \
    --require-gate --min-he-passed "$HE_MIN_PASSED"
  # Independently verify the saved JSON receipts (coverage + threshold), so the
  # tier does not rely solely on the evaluator's QUALITY GATE sentinel/exit code.
  run quality-receipts receipts.log "$PY" -c '
import json, os, sys
out, gsm_min, he_min = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
checks = [("gsm_gsm8k200.json", "correct", 200, gsm_min),
          ("he_humaneval164.json", "passed", 164, he_min)]
ok = True
for fn, metric, total, minimum in checks:
    p = os.path.join(out, fn)
    if not os.path.isfile(p):
        print(f"FAIL missing receipt {fn}"); ok = False; continue
    cfg = json.load(open(p)).get("IQ")
    if not isinstance(cfg, dict) or cfg.get("total") != total:
        print(f"FAIL {fn}: expected IQ total={total}"); ok = False; continue
    score = cfg.get(metric)
    if not isinstance(score, int) or score < minimum:
        print(f"FAIL {fn}: IQ {metric}={score} < {minimum}"); ok = False; continue
    print(f"PASS {fn}: IQ {metric}={score}/{total} >= {minimum}")
sys.exit(0 if ok else 1)
' "$OUT" "$GSM_MIN_CORRECT" "$HE_MIN_PASSED"
}

b4_tier() {
  local bb="${BIN_B4:-./qwen4_fast_iq_b4}"
  require_bin "$bb" && require_bin "$BIN" || return 1
  run b4-think-resume b4-think.log "$PY" tests/check_think_resume.py "$bb" "${ARGS[@]}"
  run b4-workspace b4-ws.log "$PY" tests/check_iq_workspace.py "$BIN" "$bb"
  run b4-parity b4-parity.log "$PY" tests/check_prefill_parity.py "$bb" "${ARGS[@]}"
  echo "NOTE b4 draft-cache needs the --instrument probe binary; see REGRESSION.md"
}

case "$TIER" in
  cpu) cpu_tier ;;
  gpu) gpu_tier ;;
  quality) quality_tier ;;
  b4) b4_tier ;;
  all) cpu_tier; gpu_tier; quality_tier ;;
  *) echo "usage: $0 cpu|gpu|quality|all|b4" >&2; exit 2 ;;
esac
if (( ran == 0 )); then echo 'FAIL no tests ran'; fail=1; fi
echo "=== tier=$TIER done (logs in $OUT)"
[ "$fail" = 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL"
exit "$fail"
