# leetgpu-matrix-transpose

A local stand-in for the LeetGPU [Matrix Transpose](https://leetgpu.com/challenges/matrix-transpose)
judge, for iterating without using the daily submission limit.

```bash
./run.sh solutions/v1.cu      # like "Run": compile + the example test
./submit.sh solutions/v1.cu   # like "Submit": 12 functional tests, the performance test, occupancy, resource usage
./debug.sh solutions/v1.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/easy/3_matrix_transpose/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* input, float* output, int rows, int cols)`.
  `input` is `rows x cols` and `output` is `cols x rows`, both row-major.
- Reference `output = input.transpose(0, 1)`. Every element must pass
  `|got - ref| <= 1e-5 + 1e-5 * |ref|` (`torch.allclose`); a correct kernel matches exactly.
- The 12 functional tests: 2x3, 3x1, 2x2, 1x4, 4x1 with fixed values; 4x6, 8x8, 16x12, 32x8, 8x32
  in U(-10, 10); 1x1 and 8192x8192 in U(-1, 1). The 8192x8192 case is 256 MB in and 256 MB out.
- Performance test: 7000 x 6000 in U(-10, 10): 168 MB read, 168 MB written. It has been
  7000 x 6000 in every version of the challenge definition.
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: A100 PCIe 40GB (1,555 GB/s) instead of LeetGPU's A100 80GB (1,935-2,039 GB/s).
  This test is bandwidth-bound (336 MB moved, about 0.22 ms here and 0.17 ms there at peak),
  so times here should be roughly 20-25% slower.
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ
  but the sizes and distributions are the same.
- **Output**: LeetGPU allocates it with `torch.empty` in the functional tests (`torch.zeros` in the
  performance test). Here it is set to NaN before every call, so an element that is never
  written always fails. A failing line names the worst element as `output[i][j]`, which should
  equal `input[j][i]`.
- **Out-of-bounds guards**: `input` is followed by 1 MB of NaN, so reading past its end puts NaN
  into the output. Reads that stay inside the buffer but use a wrong index show up as wrong
  values anyway. `output` is followed by 255 sentinel floats that are checked after every call,
  so writing past its end fails too. `debug.sh` turns the guards off (`HARNESS_GUARDS=0`) so
  that compute-sanitizer sees the real buffer bounds.
- **Timing**: LeetGPU's exact method is not public. Each call to `solve()` is timed with CUDA
  events on the default stream (5 warmup calls, median of 20), twice: *L2 warm* (repeated
  calls) and *L2 cold* (L2 flushed before every call). The data is 8x larger than the 40 MB L2,
  so the two should be close.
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
./submit.sh solutions/sanity_host.cu   # transposes on the CPU: must pass (timing meaningless)
```
