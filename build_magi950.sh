#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
root=$PWD
build=$root/build/magi950
src=$root/experiments/mhmoe_ffn
fail() { echo "ERROR: $*" >&2; exit 1; }
mode=${1:-build}
case "$mode" in
    cpu) build=$root/build/magi950-cpu ;;
    build|check|env)
        cann=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann}}
        setup=${CANN_ENV:-$cann/set_env.sh}
        if [[ -f "$setup" ]]; then
            source "$setup"
        elif [[ -n "$CANN_ENV" ]]; then
            fail "Cannot read $setup"
        fi
        set -eo pipefail
        cd "$root"
        export ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-$cann}}
        export LD_LIBRARY_PATH="$build:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
        export PATH="$ASCEND_HOME_PATH/tools/bisheng_compiler/bin:$ASCEND_HOME_PATH/bin:$PATH"
        [[ -r "$ASCEND_HOME_PATH/include/acl/acl.h" ]] || fail "Set CANN_ENV=/path/to/set_env.sh or ASCEND_HOME_PATH (missing acl/acl.h)"
        [[ "$mode" != env ]] || return 0
        command -v bisheng || fail "Install CANN Toolkit with bisheng"
        for lib in runtime ascendcl platform; do
            [[ -f "$ASCEND_HOME_PATH/lib64/lib$lib.so" ]] || fail "Missing lib$lib.so in $ASCEND_HOME_PATH/lib64"
        done
        ;;
    *) fail 'Usage: bash build_magi950.sh [check|cpu]' ;;
esac
command -v cmake || fail "Install CMake >= 3.20"
command -v "${CXX:-c++}" || fail "Install a C++17 compiler"
args=(-DMHMOE_FFN_BUILD_TESTS=ON -DMHMOE_FFN_BUILD_TORCH=OFF)
if [[ "$mode" == cpu ]]; then
    args+=(-DMHMOE_FFN_BUILD_DEVICE=OFF)
else
    if [[ -z "$CATLASS_ROOT" ]]; then
        CATLASS_ROOT="$root/third-party/catlass"
        if [[ ! -f "$CATLASS_ROOT/include/catlass/catlass.hpp" ]]; then
            [[ "$mode" != check ]] || fail "CATLASS missing. Run bash build_magi950.sh to fetch it."
            git submodule update --init -- third-party/catlass || fail "Set CATLASS_ROOT to an offline CATLASS checkout"
        fi
    fi
    [[ -f "$CATLASS_ROOT/include/catlass/catlass.hpp" ]] || fail "Invalid CATLASS_ROOT=$CATLASS_ROOT"
    args+=(-DMHMOE_FFN_BUILD_DEVICE=ON "-DASCEND_HOME_PATH=$ASCEND_HOME_PATH" "-DCATLASS_ROOT=$CATLASS_ROOT")
fi
cmake -S "$src" -B "$build" "${args[@]}"
if [[ "$mode" != check ]]; then
    cmake --build "$build" --parallel "${JOBS:-4}"
    "$build/mhmoe_ffn_cpu_tests"
fi
