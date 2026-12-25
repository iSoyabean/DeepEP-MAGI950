#!/usr/bin/env bash
# Same arguments as test_magi950.sh. Collect hardware counters in separate runs.
set -eo pipefail
cd "$(dirname "$0")"
export MAGI_PROFILE=1
exec bash test_magi950.sh "$@"
