# leetgpu-reduction

A local stand-in for the LeetGPU [Reduction](https://leetgpu.com/challenges/reduction) judge,
for iterating without using the daily submission limit.

```bash
./run.sh solutions/v1.cu      # like "Run": compile + the example test
./submit.sh solutions/v1.cu   # like "Submit": 8 functional tests, the performance test, occupancy, resource usage
./debug.sh solutions/v1.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/4_reduction/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* input, float* output, int N)`.
- Reference `float(sum(double(input)))`; pass if `|got - ref| <= 1e-5 + 1e-5 * |ref|`.
- The 8 functional tests: `[1..8]`, `[-2.5, 1.5, -1, 2]`, `[42]`, 1024 zeros, 1024 ones, `[1..5]`,
  10,000 values in U[-1000, 1000), 15,000,000 values in U[0, 1000).
- Performance test: N = 4,194,304 values in U[0, 1000).
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`. With `-rdc=true` the register counts match what
  LeetGPU shows (checked on the SwiGLU v1 kernel: 94 here and on LeetGPU, 93 without `-rdc=true`).
  Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: A100 PCIe 40GB (1,555 GB/s) instead of LeetGPU's A100 80GB (1,935-2,039 GB/s).
  DRAM-bound times here are about 20-25% slower.
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ
  but the sizes and distributions are the same.
- **Output buffer**: LeetGPU allocates it with `torch.empty(1)`, so it can hold anything.
  Here it is set to NaN before every call, so forgetting to initialize it (for example
  before `atomicAdd`) always fails instead of passing by luck.
- **Timing**: LeetGPU's exact method is not public. Each call to `solve()` is timed with CUDA
  events on the default stream (5 warmup calls, median of 20), twice:
  - *L2 warm*: repeated calls. The 16 MB input fits in the 40 MB L2, so it can stay cached.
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
./submit.sh solutions/sanity_host.cu   # sums on the CPU: must pass (timing meaningless)
```
