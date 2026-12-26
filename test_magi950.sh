#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
usage() { echo 'Usage: bash test_magi950.sh [device] [tokens] [all|split|full]' >&2; exit 2; }
device=${1:-0}
if (( $# )); then shift; fi
tokens=129600
if [[ ${1:-} =~ ^[1-9][0-9]{0,8}$ ]]; then
    tokens=$1
    shift
fi
case_name=${1:-all}
[[ "$device" =~ ^[0-9]+$ && $# -le 1 ]] || usage
case "$case_name" in
    all) cases=(split full) ;;
    split|full) cases=("$case_name") ;;
    *) usage ;;
esac
if [[ "$case_name" != full ]] && (( tokens % 4 != 0 )); then
    echo "HP4 split needs a token count divisible by 4. Use full for an unsplit shared branch." >&2
    exit 2
fi
if [[ "${SKIP_BUILD:-0}" != 1 ]]; then
    bash build_magi950.sh
fi
source ./build_magi950.sh env
if [[ "${MAGI_PROFILE:-0}" == 1 ]]; then
    command -v msprof >/dev/null || fail "Missing msprof. Check your CANN profiling tools and PATH."
    command -v python3 >/dev/null || fail "Profiling needs Python 3.8+"
fi
bench="$build/bench_mhmoe_ffn_npu"
[[ -x "$bench" ]] || fail "Run bash build_magi950.sh first"
out=$(mktemp -d "$build/results-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Results: $out"
{
    echo "device=$device CANN=$ASCEND_HOME_PATH"
    git rev-parse HEAD 2>/dev/null || true
    if command -v npu-smi >/dev/null; then npu-smi info || echo 'npu-smi unavailable'; fi
} > "$out/environment.txt" 2>&1
echo 'device,shared_tokens,routing,aic,min_ms,median_ms,mean_ms,p90_ms,tokens' > "$out/summary.csv"
for variant in "${cases[@]}"; do
    flag=--magi-sp4-hp4
    if [[ "$variant" == full ]]; then flag=--magi-shared-full; fi
    for routing in balanced random; do
        opts=("$device" "$flag" --magi-tokens "$tokens")
        if [[ "$routing" == random ]]; then opts+=(--random-routing); fi
        log="$out/$variant-$routing.log"
        echo "Running $variant $routing on device $device"
        "$bench" "${opts[@]}" 2>&1 | tee "$log"
        awk -v tokens="$tokens" -v dev="$device" -v route="$routing" -F '[=,] *' '
            /^MAGI-2 3 heads, sharedM=/ && $11+0 > 0 && $13+0 > 0 && $14 == "p90_ms" && $15+0 > 0 && $16 == "tokens" && $17 == tokens {
                print dev "," $3 "," route "," $7 "," $9 "," $11 "," $13 "," $15 "," tokens
                seen++
            }
            END {if (seen != 1) exit 1}
        ' "$log" >> "$out/summary.csv" || fail "Missing or invalid timing in $log. Rebuild with bash build_magi950.sh"
    done
done
printf '\nMAGI-2 FFN | Device %s | %s tokens x 3 heads | 5 warmups, 30 timed runs per case\n' "$device" "$tokens"
awk -F, '
    BEGIN {printf "%10s  %-10s  %10s  %10s  %10s\n", "Shared", "Routing", "Avg (ms)", "P50 (ms)", "P90 (ms)"}
    NR > 1 {printf "%10d  %-10s  %10.3f  %10.3f  %10.3f\n", $2, $3, $7, $6, $8}
' "$out/summary.csv"
echo "Saved $out/summary.csv"
if [[ "${MAGI_PROFILE:-0}" == 1 ]]; then
    python3 experiments/mhmoe_ffn/tests/profile_cores.py "$out" --bench "$bench" --timeline "${MAGI_TIMELINE:-pipe}"
fi
