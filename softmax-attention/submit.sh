#!/usr/bin/env bash
# Like LeetGPU "Submit": all functional tests, then the performance test, then resource usage.
# Usage: ./submit.sh solutions/v1.cu [submit|functional|perf|extra|position]
#   position runs the perf shape once with coordinate-coded inputs and per-tile checks
#   submit (default) everything; functional or perf runs only that part;
#   extra runs larger and odd shapes that LeetGPU does not test (N up to 100,000, M up to 100,000, d from 1 to 128)
# The output is also saved to results/<name>-<timestamp>.txt.
set -uo pipefail
if [[ $# -lt 1 || ! -f $1 ]]; then
    echo "usage: $(basename "$0") <solution.cu> [submit|functional|perf|extra|position]   (e.g. solutions/v1.cu)" >&2
    exit 64
fi
src=$(realpath "$1")
mode=${2:-submit}
case $mode in submit | functional | perf | extra | position) ;; *) echo "unknown mode: $mode" >&2; exit 64 ;; esac
cd "$(dirname "$0")"
source harness/common.sh
build "$src"

name=$(basename "${src%.cu}")
[[ $mode == position ]] && name=${name}-position
[[ $name == cublas_ref && -n ${CUBLAS_TF32:-} && ${CUBLAS_TF32} != 0 ]] && name=cublas_ref_tf32
mkdir -p results
out=results/$name-$(date +%Y%m%d-%H%M%S).txt
{
    extra_note=""
    [[ $USES_CUBLAS -eq 1 ]] && extra_note=", uses cuBLAS: local comparison only"
    [[ $name == v0-flashattention-lib* ]] && extra_note=", FlashAttention 2.8.3.post2 FP16, local comparison only"
    echo "== $name  ($(nvcc --version | grep -o 'release [0-9.]*'), flags: $NVCC_FLAGS, mode: $mode$extra_note)"
    "$BIN" "$mode"
    status=$?
    echo
    echo "Resource usage (ptxas -v; separately compiled library kernels are not listed here, see the occupancy table):"
    python3 harness/resource_usage.py "$PTXAS_LOG"
    echo
    if [[ $status -eq 0 ]]; then echo "Result: Success"; else echo "Result: Failed"; fi
    echo "Note: LeetGPU runs on an A100 80GB. The performance test moves about 768 KB and does 67 MFLOP, so kernel"
    echo "      launches and latency weigh heavily; on earlier problems this small, LeetGPU's times were about"
    echo "      0.02 ms higher than local ones (fixed overhead on its side)."
    exit $status
} 2>&1 | tee "$out"
exit "${PIPESTATUS[0]}"
