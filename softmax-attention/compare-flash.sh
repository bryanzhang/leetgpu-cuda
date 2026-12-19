#!/usr/bin/env bash
# Run the same warm, interleaved GPU benchmark for v7, v8 and FlashAttention.
set -eo pipefail
cd "$(dirname "$0")"
source harness/common.sh
src=solutions/v0-flashattention-lib.cu
solution_libs "$src"
mkdir -p build results
compile_log=build/compare-flash.ptxas.log
# shellcheck disable=SC2086
if ! nvcc $NVCC_FLAGS -Xptxas -v -o build/compare-flash harness/compare_flash.cu "$src" \
        $HARNESS_LIBS "${FLASH_FLAGS[@]}" 2>"$compile_log"; then
    tail -35 "$compile_log" >&2
    exit 1
fi
result=results/compare-flash-$(date +%Y%m%d-%H%M%S).txt
echo "Full log in $result"
if ! ./build/compare-flash >"$result" 2>&1; then
    tail -20 "$result" >&2
    exit 1
fi
grep -E '^(GPU:|CHECK|Columns:|RESULT)' "$result"
