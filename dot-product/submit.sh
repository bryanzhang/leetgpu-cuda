#!/usr/bin/env bash
# Like LeetGPU "Submit": all functional tests, then the performance test, then resource usage.
# Usage: ./submit.sh solutions/v1.cu
# The output is also saved to results/<name>-<timestamp>.txt.
set -uo pipefail
if [[ $# -lt 1 || ! -f $1 ]]; then
    echo "usage: $(basename "$0") <solution.cu>   (e.g. solutions/v1.cu)" >&2
    exit 64
fi
src=$(realpath "$1")
cd "$(dirname "$0")"
source harness/common.sh
build "$src"

name=$(basename "${src%.cu}")
mkdir -p results
out=results/$name-$(date +%Y%m%d-%H%M%S).txt
{
    echo "== $name  ($(nvcc --version | grep -o 'release [0-9.]*'), flags: $NVCC_FLAGS)"
    "$BIN" submit
    status=$?
    echo
    echo "Resource usage (ptxas -v):"
    python3 harness/resource_usage.py "$PTXAS_LOG"
    echo
    if [[ $status -eq 0 ]]; then echo "Result: Success"; else echo "Result: Failed"; fi
    echo "Note: LeetGPU runs on an A100 80GB (1,935-2,039 GB/s); memory-bound times here on an A100 40GB"
    echo "      (1,555 GB/s) should be roughly 20-25% slower when data comes from DRAM."
    exit $status
} 2>&1 | tee "$out"
exit "${PIPESTATUS[0]}"
