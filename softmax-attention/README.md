# Softmax Attention

A local stand-in for the LeetGPU [Softmax Attention](https://leetgpu.com/challenges/softmax-attention)
judge, for iterating without using the daily submission limit.

```bash
./run.sh solutions/v0.cu                 # like "Run": compile + the example test
./submit.sh solutions/v0.cu              # like "Submit": 4 functional tests, the performance test, occupancy, resource usage
./submit.sh solutions/v0.cu functional   # only the functional tests (or perf: only the performance test)
./submit.sh solutions/v0.cu extra        # larger and odd shapes LeetGPU does not test (see below)
./debug.sh solutions/v0.cu functional memcheck   # compute-sanitizer: faulting source line
./submit.sh solutions/cublas_ref.cu      # cuBLAS baseline (local only, see below)
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## Debug the performance shape with position-coded values

```bash
./submit.sh solutions/v2.cu position
./debug.sh solutions/v2.cu position racecheck
./submit.sh solutions/v1.cu position   # baseline
```

`position` runs a single solve with M=512, N=256 and d=128, so it reaches
the fused branch without the warmup or timing loop. The normal `perf` input is unchanged.
The report shows got/expected at tile boundaries and counts wrong values and NaNs in
each 16-column group. A NaN can mean a missing store because output starts as NaN.

All indices are zero-based. Key row j carries `V[j,c] = 1024*j + c`. For column c,
let b = c / 16 (integer division), w = 1 + c % 16, and s(r) be +1 if bit b of r
is set and -1 otherwise. Use R = 3 for i < 256 and R = 7 otherwise.

```text
Q[i,c] = s(i) * sqrt(128) * log(R) / (32*w)
K[j,c] = s(j) * w
output[i,c] = 65280 + 512*i + c            for i < 256
              32640 + 768*(i-256) + c      otherwise
```

Each matching bit adds log(R) to the scaled score relative to a mismatch.
The most likely key is i % 256. All keys contribute, with each bit independently
flipped at probability p = 1/(1+R). The expected key index is
`255*p + (1-2*p)*(i%256)`, giving the integer outputs above in exact arithmetic.
The harness checks the FP64 CPU reference and requires the GPU result to round to
the same integer. This catches a shift of one column even at large magnitudes.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/6_softmax_attention/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* Q, const float* K, const float* V, float* output, int M, int N, int d)`.
  Q is M x d, K and V are N x d, output is M x d, all row-major.
- Reference `torch.softmax(torch.matmul(Q, K.t()) / d**0.5, dim=1)`, then `torch.matmul(attn, V)`.
- Tolerance `atol = rtol = 1e-4` (`torch.allclose`): every element must satisfy
  `|got - ref| <= 1e-4 + 1e-4 * |ref|`.
- The 4 functional tests: the example (M = 2, N = 3, d = 4); all zeros (M = N = 3, d = 5);
  `mixed_values` (M = N = 4, d = 3, fixed values from -12 to 12, with scores up to about 154, so
  `exp()` overflows in float unless the row max is subtracted first); M = 64, N = 128, d = 32 in
  U(-0.1, 0.1).
- Performance test: **M = 512, N = 256, d = 128**, Q, K, V in U(-0.1, 0.1). That is 768 KB of
  inputs and output and 67 MFLOP (QK^T and PV, 2·M·N·d each): 3.4 µs at the A100's FP32 CUDA-core
  peak, 0.5 µs at peak bandwidth.
- Constraints: 1 <= M, N <= 100,000, 1 <= d <= 128. The challenge says "use only GPU native
  features (external libraries are not permitted)".
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## FlashAttention 2 (local only)

```bash
./submit.sh solutions/v0-flashattention-lib.cu perf
./compare-flash.sh
```

This baseline uses the [official FlashAttention 2.8.3.post2 CUDA kernels](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2)
for SM80. The first build needs CUDA, PyTorch with CUDA, curl and tar. It verifies
the PyPI source archive with SHA-256, extracts it under `~/.cache/leetgpu` by
default, and caches the two FP16 forward objects in `build/`. It uses PyTorch's
headers and libraries without installing a Python extension.

- One batch, one head, no causal mask or dropout. M query rows share N key/value
  rows. At (512, 256, 128) on A100 the library heuristic selects two KV splits.
  Both the forward kernel and the combine kernel are timed.
- `fa_fp32_interface` times the challenge's `solve`, including conversion of
  Q/K/V to FP16 and output back to FP32 on every call. FlashAttention 2 on CUDA
  accepts FP16 or BF16 inputs. `fa_native_fp16` times the same attention kernels
  with FP16 inputs ready and leaves the output in FP16. For d < 128 the wrapper
  zero-pads rows to 128 while retaining the original scale.
- `compare-flash.sh` checks v7, `v8_1xtf32`, and both FlashAttention paths
  against the same CPU reference on the performance input. It reports the median
  of seven round medians in microseconds. Each round has 24 interleaved groups
  with 96 warm calls per CUDA event interval.
  The regular `submit.sh` harness times isolated calls and also tests cold L2.
- The FP16 conversions can exceed the FP32 tolerance. In particular, `position`
  uses V values up to 261247, beyond FP16's maximum finite value of 65504.
  LeetGPU disallows external libraries. Use this baseline for local measurements only.

## cuBLAS (local only)

LeetGPU does not allow cuBLAS, but it is a useful yardstick for early versions:

- **Linking**: a solution whose source mentions `cublas` is linked with `-lcublas` automatically
  (`harness/common.sh`), and the run prints a reminder that it is for local comparison only. So a
  version can use cuBLAS for the two matmuls and its own kernel for the softmax, to measure one
  part at a time. Create the handle once (a `static`), not on every call: `cublasCreate` takes
  milliseconds.
- **`solutions/cublas_ref.cu`**: `S = QK^T / sqrt(d)` with `cublasSgemm`, a row softmax kernel
  in place, then `O = PV` with `cublasSgemm`; rows are processed in chunks so that S stays under
  256 MB at the largest shapes. It passes the functional and extra tests.
  `CUBLAS_TF32=1` switches both GEMMs to TF32 Tensor Cores; that misses the tolerance on
  `basic_example` (inputs rounded to a 10-bit mantissa, error 1.5e-3 on values up to 12), so time
  it with `CUBLAS_TF32=1 ./submit.sh solutions/cublas_ref.cu perf`.
- **The occupancy table lists cuBLAS's kernels too** (it reads CUPTI kernel activity records,
  which cover driver-API launches). The ptxas resource table only covers kernels compiled from
  your source.

Baseline on the A100 PCIe 40GB (2026-12-14):

| Version | L2 warm | L2 cold | Kernel GPU time | Kernels per call |
|---|---|---|---|---|
| `cublas_ref` (FP32) | 0.0317 ms | 0.0307-0.0317 ms | 0.023 ms | SGEMM 64x32 sliced (8.7 µs), softmax (3.5 µs), SGEMM split-K (7.8 µs) + reduce (3.1 µs) |
| `cublas_ref`, `CUBLAS_TF32=1` | 0.0266 ms | 0.0236 ms | 0.017 ms | CUTLASS TF32 GEMM (5.4 µs), softmax (3.6 µs), CUTLASS split-K (4.9 µs) + reduce (3.0 µs) |

Even cuBLAS's GEMMs fill only 10-45% of the GPU's block slots at this size (32-96 blocks), and
`solve()` takes about 9 µs more than its four kernels (gaps between launches and cuBLAS's host-side
work): a single fused kernel has room to beat it.

## Where it differs

- **GPU**: whatever this machine has (the first line of the output); LeetGPU runs on an A100 80GB.
  On earlier problems this small, LeetGPU's times were about 0.02 ms higher than local ones.
- **Reference**: computed in double on the CPU (rows split across threads) and rounded to float
  once; LeetGPU uses torch in FP32 (`torch.matmul` on float32 does not use TF32 by default). The
  difference is far below the tolerance. Each PASS line shows the element closest to its
  tolerance (`worst output[i][c]`, `|diff|` against `allowed`).
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ but the
  sizes and distributions are the same.
- **Output**: LeetGPU allocates it with `torch.empty`. Here it is set to NaN before every call,
  so an element that is never written always fails.
- **Out-of-bounds guards**: Q, K and V each have 1 MB of `+inf` before and after them. A read past
  either end that reaches the result turns a score or an output into inf or NaN, so the test
  fails; a tile load that reads past the end but masks the value out (`j < N ? x : 0`) is not
  flagged. Reads into a neighbouring row stay inside the buffer and are caught only by wrong
  results. `output` has sentinel words before and after it that are checked after every call.
  `debug.sh` turns the guards off (`HARNESS_GUARDS=0`) so that compute-sanitizer sees the real
  buffer bounds.
- **Extra tests** (`./submit.sh <solution> extra`, not run by LeetGPU and not part of `submit`):
  d = 1; N = 1; M = 513, N = 257, d = 127; d = 96 with N = 3,000; N = 100,000 (long KV);
  M = 100,000 (many queries); Q and K in U(2, 4) so that scores are around 100 and `exp()`
  overflows without the row max; the performance shape with another seed. LeetGPU only tests
  small shapes, so a kernel specialized for d = 128 or N <= 256 can pass there and still be wrong
  for other inputs within the constraints.
- **Timing**: per the LeetGPU README, the score is the median of 15 timed runs, each with fresh
  inputs and an L2 flush, timing `solve()` plus a device sync; that is closest to *L2 cold* here.
  Here each call is timed with CUDA events on the default stream, twice: *L2 warm* (repeated calls)
  and *L2 cold* (L2 flushed before every call), median of 20 each. Before timing, `solve()` runs at
  least 5 times and for at least 300 ms, so the GPU clocks have ramped up from idle. The perf line
  also shows GFLOP/s against the FP32 CUDA-core peak.
- **Shared Mem** in the resource table is static shared memory from ptxas; dynamic shared memory
  requested at launch is not included. The occupancy table's Smem column includes both.
- **Occupancy** (not shown by LeetGPU): after the timing runs, `solve()` is called 5 more times
  with CUPTI kernel activity tracing (what nsys uses). For each kernel, the report shows the grid,
  block, shared memory and registers, the theoretical occupancy computed from them and which
  resource limits it, the number of waves, and the kernel's GPU time (L2 warm). Achieved
  occupancy needs Nsight Compute performance counters, which rented containers usually do not
  allow (`ERR_NVGPUCTRPERM`). The report is skipped under compute-sanitizer.

## Self-check

```bash
./submit.sh solutions/starter.cu         # official empty starter: must fail
./submit.sh solutions/sanity_host.cu     # attention on the CPU in double: must pass (timing meaningless)
./submit.sh solutions/sanity_host.cu extra
./submit.sh solutions/cublas_ref.cu extra
```
