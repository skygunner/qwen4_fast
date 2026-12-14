#!/usr/bin/env bash
# Run with Bash, jq and .venv against an idle Swift service on localhost:8080.
# A/B replay greedy/sample. C/D/E compare unlimited/default/2048 thinking
# on the same long prompts. Use fresh nonces when no previous receipts exist.
set -euo pipefail
cd "$(dirname "$0")/.."
groups=${1:-ABCDE}
[[ $groups =~ ^[ABCDE]+$ ]] || { echo "Usage: bash tools/bench_swift_budget.sh [ABCDE|CDE|DE|E]" >&2; exit 2; }
root=benchmarks/local_rtx3080ti
mkdir -p "$root"
out=$(mktemp -d "$root/budget-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Results: $out"
exec > >(tee "$out/report.txt") 2>&1
fallback="swift_$(date +%s)"
log=""
for file in logs/run-Swift-IQ3_XXS-*.log; do
    if [[ -f "$file" && "$file" -nt "$log" ]]; then log=$file; fi
done
for ((i=0; i<${#groups}; i++)); do
    group=${groups:i:1}
    receipt=thinking_high
    flags=(--temperature 1 --thinking --reasoning-effort high --categories long_16k --server-max-tokens)
    case $group in
        A) flags=(--temperature 0); receipt=qwen4_a2a_16p_greedy ;;
        B) flags=(--temperature 1); receipt=qwen4_a2a_16p_sample ;;
        C) flags+=(--thinking-budget 0) ;;
        D) ;; # inherit both server defaults
        E) flags+=(--thinking-budget 2048) ;;
    esac
    nonce=$fallback
    if [[ -f "$root/$receipt.json" ]]; then
        nonce=$(jq -er '.params.cold_nonce' "$root/$receipt.json")
    fi
    echo "=== $group ${flags[*]} ==="
    if [[ -f "$log" ]]; then start=$(stat -c %s "$log"); fi
    .venv/bin/python -u tools/bench_a2a_strata.py --url http://127.0.0.1:8080 \
        --label "swift_$group" --out "$out/$group.json" --cold-nonce "$nonce" \
        --seed 42 --top-p 0.95 --top-k 20 --warmup 1 "${flags[@]}"
    if [[ -f "$log" ]]; then
        # The first completed request is the 32-token warmup, including its
        # budget and prefix lines. Keep it out of the measured log.
        tail -c "+$((start+1))" "$log" | awk '
            measured && /^\[(prefix-cache|gen)\]/ { print }
            /^\[gen\] stream / { measured=1 }
        ' > "$out/$group.log"
        grep -E 'think_budget_hit|reused=[1-9]' "$out/$group.log" || true
    fi
    jq -r '"id\tgenerated_tokens\treasoning_chars\tanswer_chars\tfinish\tseconds",
        (.results[] | [.id,.completion_tokens,.reasoning_chars,.content_chars,.finish_reason,.total_s] | @tsv)' "$out/$group.json"
done
echo "Report: $out/report.txt"
