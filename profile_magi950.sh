#!/usr/bin/env bash
# Same arguments as test_magi950.sh. Collect one msprof op launch and a separate task DB per case.
set -eo pipefail
cd "$(dirname "$0")"
export MAGI_PROFILE=1
exec bash test_magi950.sh "$@"
