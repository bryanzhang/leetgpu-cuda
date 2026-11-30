# leetgpu-dot-product

A local stand-in for the LeetGPU [Dot Product](https://leetgpu.com/challenges/dot-product) judge,
for iterating without using the daily submission limit.

```bash
./run.sh solutions/v1.cu      # like "Run": compile + the example test
./submit.sh solutions/v1.cu   # like "Submit": 7 functional tests, the performance test, occupancy, resource usage
./debug.sh solutions/v1.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/17_dot_product/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* A, const float* B, float* result, int N)`.
- Reference `torch.dot(A, B)`, which is FP32 `cublasSdot` on the GPU; the harness calls
  `cublasSdot` too. Pass if `|got - ref| <= 1e-5 + 1e-5 * |ref|`.
- The 7 functional tests: `[1,2,3,4]·[5,6,7,8]`, 16 zeros, all negative, mixed signs,
  orthogonal (N = 3), 1,000 values in U(-1, 1), 10,000 values in U(-0.1, 0.1).
- Performance test: N = 4,194,304, A and B in U(-1, 1): 32 MB read.
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: A100 PCIe 40GB (1,555 GB/s) instead of LeetGPU's A100 80GB (1,935-2,039 GB/s).
  DRAM-bound times here are about 20-25% slower.
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ
  but the sizes and distributions are the same.
- **result**: the functional tests allocate it with `torch.empty(1)` (the performance test
  with `torch.zeros(1)`). Here it is set to NaN before every call, so forgetting to
  initialize it (for example before `atomicAdd`) always fails instead of passing by luck.
- **Out-of-bounds guards**: A and B are each followed by 1 MB of NaN, so reading past N
  makes the result NaN. On LeetGPU the memory after a tensor usually holds other tensors,
  so such reads give wrong answers there even if they read zeros on a fresh machine.
  `result` is followed by 255 sentinel floats that are checked after every call, so writing
  past `result[0]` fails too. `debug.sh` turns the guards off (`HARNESS_GUARDS=0`) so that
  compute-sanitizer sees the real buffer bounds.
- **Timing**: LeetGPU's exact method is not public. Each call to `solve()` is timed with CUDA
  events on the default stream (5 warmup calls, median of 20), twice:
  - *L2 warm*: repeated calls. The 32 MB of input fits in the 40 MB L2, so it can stay cached.
  - *L2 cold*: L2 is flushed before every call, so the input comes from DRAM.
- **Shared Mem** in the resource table is static shared memory from ptxas; dynamic shared
  memory requested at launch is not included.
- **Occupancy** (not shown by LeetGPU): after the timing runs, `solve()` is called 5 more times
  with CUPTI launch tracing (what nsys uses). For each kernel it launches, the report shows the
  grid, block and dynamic shared memory, the theoretical occupancy from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and which resource limits it, the number of
  waves, and the kernel's GPU time (L2 warm). Achieved occupancy needs Nsight Compute performance
  counters, which rented containers usually do not allow (`ERR_NVGPUCTRPERM`). The report is
  skipped under compute-sanitizer, which does not allow a second CUPTI subscriber.

## Self-check

```bash
./submit.sh solutions/starter.cu       # official empty starter: must fail
./submit.sh solutions/sanity_host.cu   # computes on the CPU: must pass (timing meaningless)
```
