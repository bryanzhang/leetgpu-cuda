# leetgpu-histogramming

A local stand-in for the LeetGPU [Histogramming](https://leetgpu.com/challenges/histogramming) judge, for
iterating without using the daily submission limit.

```bash
./run.sh solutions/v1.cu                 # like "Run": compile + the example test
./submit.sh solutions/v1.cu              # like "Submit": 5 functional tests, the performance test, occupancy, resource usage
./submit.sh solutions/v1.cu functional   # only the functional tests (or perf: only the performance test)
./debug.sh solutions/v1.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/13_histogramming/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const int* input, int* histogram, int N, int num_bins)`:
  `histogram[b]` = how many `input[i]` equal `b`, for `b` in `[0, num_bins)`. The constraints are
  1 <= N <= 100,000,000, 1 <= num_bins <= 1024 and 0 <= input[i] < num_bins; the reference
  (`torch.bincount`) would skip values outside the range.
- Every bin must pass `|got - ref| <= 1e-5 + 1e-5 * |ref|` (`torch.allclose`). With about 195,000
  per bin in the performance test that allows a difference of 1, so each PASS line also says whether
  all bins are exact.
- The 5 functional tests: [0, 1, 2, 1, 0] with 3 bins; sixteen 2s with 5 bins; 32 values in [0, 4)
  with 4 bins (named `increasing_sequence` upstream, but random); 1,000 values in [0, 10) with 10
  bins; 10,000 values in [0, 128) with 128 bins.
- Performance test: N = 50,000,000 values in [0, 256), 256 bins. That is 200 MB read, about 129 us at
  the 1,555 GB/s of an A100 PCIe 40GB, so this one is about memory bandwidth and about how the counts
  are accumulated (atomics, contention on hot bins), not about launch overhead.
- The histogram: the functional and performance tests pass `torch.zeros`, the example (Run) passes
  `torch.empty`. Here it is zeroed before every functional and timed call and filled with 0xa5a5a5a5
  for the example. After the functional tests, one more run with a garbage-filled histogram prints a
  note saying whether `solve()` clears it itself (not a failure, since LeetGPU would pass it).
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: whatever this machine has (the first line of the output); LeetGPU runs on an A100 80GB,
  with more memory bandwidth. Compare effective GB/s rather than milliseconds. On Matrix Transpose,
  also bandwidth-bound, LeetGPU's time was about 10% below the local one.
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ but the sizes
  and distributions are the same.
- **Out-of-bounds guards**: `input` has 1 MB of valid bin indices before and after it, so counting a
  value read outside `input` changes the histogram and fails. `histogram` has sentinel ints before and
  after it that are checked after every call, so writing outside it fails. `debug.sh` turns the guards
  off (`HARNESS_GUARDS=0`) so that compute-sanitizer sees the real buffer bounds.
- **Timing**: per the LeetGPU README, the score is the median of 15 timed runs, each with fresh
  inputs and an L2 flush, timing `solve()` plus a device sync; that is closest to *L2 cold* here.
  Here each call is timed with CUDA events on the default stream, twice: *L2 warm* (repeated calls)
  and *L2 cold* (L2 flushed before every call), median of 20 each, with the histogram zeroed before
  every call (untimed). The input is 5x the L2, so the two should be close. Before timing, `solve()`
  runs at least 5 times and for at least 300 ms: a rented A100 idles at 210 MHz, and with only a few
  short warmup calls the first measurements run before the clocks have ramped up.
- **Shared Mem** in the resource table is static shared memory from ptxas; dynamic shared memory
  requested at launch is not included.
- **Occupancy** (not shown by LeetGPU): after the timing runs, `solve()` is called 5 more times with
  CUPTI launch tracing (what nsys uses). For each kernel it launches, the report shows the grid, block
  and dynamic shared memory, the theoretical occupancy from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and which resource limits it, the number of waves,
  and the kernel's GPU time (L2 warm). Achieved occupancy needs Nsight Compute performance counters,
  which rented containers usually do not allow (`ERR_NVGPUCTRPERM`). The report is skipped under
  compute-sanitizer, which does not allow a second CUPTI subscriber.

## Self-check

```bash
./submit.sh solutions/starter.cu       # official empty starter: must fail
./submit.sh solutions/sanity_host.cu   # counts on the CPU: must pass (timing meaningless)
```
