#!/usr/bin/env bash
# Collect counters, a task DB and a separate Insight timeline per case.
set -eo pipefail
cd "$(dirname "$0")"
export MAGI_TIMELINE=${MAGI_TIMELINE:-pipe}
case "$MAGI_TIMELINE" in
    pipe|instr|both|off) ;;
    *) echo "MAGI_TIMELINE must be pipe, instr, both or off" >&2; exit 2 ;;
esac
export MAGI_PROFILE=1
exec bash test_magi950.sh "$@"
