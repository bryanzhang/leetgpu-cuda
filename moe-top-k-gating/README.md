# MoE Top-K Gating

A local stand-in for the LeetGPU [MoE Top-K Gating](https://leetgpu.com/challenges/moe-top-k-gating)
judge, for iterating without using the daily submission limit.

```bash
./run.sh solutions/v0.cu                 # like "Run": compile + the example test
./submit.sh solutions/v0.cu              # like "Submit": 7 functional tests, the performance test, occupancy, resource usage
./submit.sh solutions/v0.cu functional   # only the functional tests (or perf: only the performance test)
./submit.sh solutions/v0.cu extra        # larger and odd shapes LeetGPU does not test (see below)
./debug.sh solutions/v0.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/67_moe_topk_gating/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* logits, float* topk_weights, int* topk_indices, int M, int E, int k)`.
  `logits` is M x E, row-major (M tokens, E experts). For each row: the k largest logits in
  descending order (`torch.topk`), their expert indices in `topk_indices` (M x k, int32), and the
  softmax of those k values in `topk_weights` (M x k), in the same order.
- Tolerance `atol = rtol = 1e-5` (`torch.allclose`): every weight must satisfy
  `|got - ref| <= 1e-5 + 1e-5 * |ref|`, and every index must be the expected one.
- The 7 functional tests: M = 2, E = 4, k = 2 (`[[1, 2, 3, 4], [4, 3, 2, 1]]`); k = 1 (3 x 3);
  k = E (2 x 3); M = 4, E = 8, k = 2; M = 8, E = 64, k = 2; negative logits (2 x 4); M = 100,
  E = 16, k = 4. The random ones are N(0, 1).
- Performance test: M = 1,024, E = 64, k = 2, N(0, 1). That is 256 KB read and 16 KB written,
  under 0.2 us at peak bandwidth, so the time goes to the kernel launch and latency.
- Constraints: 1 <= M <= 10,000, 1 <= E <= 256, 1 <= k <= E.
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: whatever this machine has (the first line of the output); LeetGPU runs on an A100 80GB.
  On earlier problems this small, LeetGPU's times were about 0.02 ms higher than local ones.
- **Reference**: the softmax is computed in double and rounded to float once; LeetGPU uses
  `torch.softmax` in FP32. The difference is around 1e-7, well inside the tolerance. Each PASS line
  shows the weight closest to its tolerance (`worst weight[m][j]`, `|diff|` against `allowed`).
- **Equal logits**: `torch.topk` does not specify the order of equal values. Here an index is also
  accepted when its logit equals the expected one, as long as no expert appears twice in a row; the
  PASS line counts such cases. LeetGPU's random tests are N(0, 1), where ties are very unlikely, and
  its fixed tests have none.
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ but the sizes
  and distributions are the same.
- **Outputs**: LeetGPU allocates them with `torch.zeros`. Here `topk_weights` is set to NaN and
  `topk_indices` to -1 before every call, so an output that is never written always fails.
- **Out-of-bounds guards**: `logits` has 1 MB of `+inf` before and after it, so a kernel that reads
  past either end and compares the value picks `+inf` and fails. Reads into a neighbouring row stay
  inside the buffer and are caught only by wrong results. Both outputs have sentinel words before
  and after them that are checked after every call, so writing outside them fails. `debug.sh` turns
  the guards off (`HARNESS_GUARDS=0`) so that compute-sanitizer sees the real buffer bounds.
- **Extra tests** (`./submit.sh <solution> extra`, not run by LeetGPU and not part of `submit`):
  M = 10,000 with E = 256; E = 8, k = 2; E = 128, k = 8; E = 256, k = 8; E = 37 (not a multiple of
  32), k = 3; k = E = 256; E = 1; integer logits with many ties; the performance shape with another
  seed. LeetGPU only tests small shapes, so a kernel specialized for E = 64 and k = 2 can pass there
  and still be wrong for other inputs within the constraints.
- **Timing**: per the LeetGPU README, the score is the median of 15 timed runs, each with fresh
  inputs and an L2 flush, timing `solve()` plus a device sync; that is closest to *L2 cold* here.
  Here each call is timed with CUDA events on the default stream, twice: *L2 warm* (repeated calls)
  and *L2 cold* (L2 flushed before every call), median of 20 each. Before timing, `solve()` runs at
  least 5 times and for at least 300 ms: a rented A100 idles at a low clock, and with only a few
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
./submit.sh solutions/sanity_host.cu   # top-k gating on the CPU: must pass (timing meaningless)
./submit.sh solutions/sanity_host.cu extra
```
