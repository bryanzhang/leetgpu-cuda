# Shared by run.sh, submit.sh and debug.sh. Sourced from the challenge directory.
export PATH=/usr/local/cuda-12.8/bin:$PATH
NVCC_FLAGS=${NVCC_FLAGS:-"-O3 -arch=sm_80 -rdc=true"}
# CUPTI (kernel activity tracing for the occupancy report); only the harness uses it.
HARNESS_LIBS="-lcupti -lpthread -Xlinker -rpath -Xlinker /usr/local/cuda-12.8/targets/x86_64-linux/lib"

# solution_libs <solution.cu>: sets SOLUTION_LIBS. A solution that mentions cuBLAS gets -lcublas, for local
# comparisons only: LeetGPU does not allow external libraries.
solution_libs() {
    SOLUTION_LIBS=""
    USES_CUBLAS=0
    FLASH_FLAGS=()
    if [[ $(basename "$1") == v0-flashattention-lib.cu ]]; then
        source harness/flash_attention.sh
        flash_attention_flags || exit 1
        echo "FlashAttention 2.8.3.post2 FP16 is for local comparison only. Use perf for timing." >&2
    fi
    if grep -qi "cublas" "$1"; then
        SOLUTION_LIBS="-lcublas"
        USES_CUBLAS=1
    fi
}

# build <absolute path to solution.cu>: sets BIN and PTXAS_LOG, exits on compile error.
build() {
    local src=$1 name
    name=$(basename "${src%.cu}")
    solution_libs "$src"
    mkdir -p build
    BIN=build/$name
    PTXAS_LOG=build/$name.ptxas.log
    # shellcheck disable=SC2086
    if ! nvcc $NVCC_FLAGS -Xptxas -v -o "$BIN" harness/harness.cu "$src" $HARNESS_LIBS $SOLUTION_LIBS "${FLASH_FLAGS[@]}" 2> "$PTXAS_LOG"; then
        grep -v "^ptxas info" "$PTXAS_LOG" >&2
        echo "Compile error" >&2
        exit 1
    fi
    grep -i "warning" "$PTXAS_LOG" >&2 || true
    if [[ $USES_CUBLAS -eq 1 ]]; then
        echo "Note: this solution uses cuBLAS (linked with -lcublas). That is for local comparison only;" >&2
        echo "      LeetGPU does not allow external libraries." >&2
    fi
}
