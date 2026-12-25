#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
device=${1:-0}
case_name=${2:-all}
[[ "$device" =~ ^[0-9]+$ && $# -le 2 ]] || { echo 'Usage: bash test_magi950.sh [device] [all|split|full]' >&2; exit 2; }
case "$case_name" in
    all) cases=(split full) ;;
    split|full) cases=("$case_name") ;;
    *) echo "Expected all, split or full" >&2; exit 2 ;;
esac
if [[ "${SKIP_BUILD:-0}" != 1 ]]; then
    bash build_magi950.sh
fi
source ./build_magi950.sh env
bench="$build/bench_mhmoe_ffn_npu"
[[ -x "$bench" ]] || fail "Run bash build_magi950.sh first"
out=$(mktemp -d "$build/results-$(date +%Y%m%d-%H%M%S)-XXXXXX")
echo "Results: $out"
{
    echo "device=$device CANN=$ASCEND_HOME_PATH"
    git rev-parse HEAD 2>/dev/null || true
    if command -v npu-smi >/dev/null; then npu-smi info || echo 'npu-smi unavailable'; fi
} > "$out/environment.txt" 2>&1
echo 'device,shared_tokens,routing,aic,min_ms,median_ms,mean_ms' > "$out/summary.csv"
for variant in "${cases[@]}"; do
    flag=--magi-sp4-hp4
    if [[ "$variant" == full ]]; then flag=--magi-shared-full; fi
    for routing in balanced random; do
        opts=("$device" "$flag")
        if [[ "$routing" == random ]]; then opts+=(--random-routing); fi
        log="$out/$variant-$routing.log"
        echo "Running $variant $routing on device $device"
        "$bench" "${opts[@]}" 2>&1 | tee "$log"
        awk -v dev="$device" -v route="$routing" -F '[=,] *' '
            /^MAGI-2 3 heads, sharedM=/ && $11+0 > 0 {
                print dev "," $3 "," route "," $7 "," $9 "," $11 "," $13
                seen++
            }
            END {if (seen != 1) exit 1}
        ' "$log" >> "$out/summary.csv" || fail "Invalid timing in $log"
    done
done
cat "$out/summary.csv"
echo "Saved $out/summary.csv"
