# leetgpu-cuda

My CUDA solutions to [LeetGPU](https://leetgpu.com) challenges, one version at a time, each with a
local judge that mirrors the challenge's tests so versions can be compared on a rented A100 without
using the daily submission limit.

| # | Challenge | Directory | What it covers | Best on LeetGPU (A100 80GB) | Write-up (Chinese) |
|---|---|---|---|---|---|
| 1 | [Reduction](https://leetgpu.com/challenges/reduction) | [reduction/](reduction/) | Shared-memory tree reduction, `float4` loads, warp shuffle (`__shfl_xor_sync`), fewer and larger blocks with strided access | 0.03 ms, 95.7th percentile (`v4_multi_float4`) | [Douban](https://www.douban.com/topic/506988765/) |
| 2 | [Dot Product](https://leetgpu.com/challenges/dot-product) | [dot-product/](dot-product/) | Multiply fused into `float4` loads, registers vs occupancy, "last block finishes" instead of a memset | 0.05 ms (the percentile is skewed by older results at N = 5) | [Douban](https://www.douban.com/topic/507229644/) |
| 3 | [Softmax](https://leetgpu.com/challenges/softmax) | [softmax/](softmax/) | Three kernels down to one: online softmax (max and sum in one pass), cross-block combine by the last block | 0.04 ms, 93.1 (`v2_online_softmax`) | [Douban](https://www.douban.com/topic/507297238/) |
| 4 | [RMS Normalization](https://leetgpu.com/challenges/rms-normalization) | [rms-normalization/](rms-normalization/) | `float4` loads, warp-shuffle sum of squares, last-block finish with acquire/release atomics | 0.04 ms, 91.2 (`v0`) | [Douban](https://www.douban.com/topic/507355309/) |
| 5 | [Matrix Transpose](https://leetgpu.com/challenges/matrix-transpose) | [matrix-transpose/](matrix-transpose/) | Shared-memory tiles with padding against bank conflicts, coalesced reads and writes (35% to 78% of peak bandwidth) | 0.25 ms, 95.4 (`v1`) | [Douban](https://www.douban.com/topic/507426054/) |
| 6 | [INT4 Weight-Only Quantized MatMul](https://leetgpu.com/challenges/int4-weight-only-quantized-matmul) | [int4-weight-only-quantized-matmul/](int4-weight-only-quantized-matmul/) | The GEMM path: shared-memory and register tiling, XOR swizzle, Tensor Cores (`mma.sync` + `ldmatrix`), `cp.async` double buffering and a multi-stage pipeline, cheaper INT4 decode (`lop3` / `prmt` / `HFMA2`) | 1.07 ms, #3 on the leaderboard, 72.2 (`v9`) | [Douban](https://www.douban.com/topic/507584611/) |
| 7 | [Prefix Sum](https://leetgpu.com/challenges/prefix-sum) | [prefix-sum/](prefix-sum/) | Warp-shuffle scan, Blelloch down-sweep, single-pass decoupled look-back (95% of memcpy at N = 10^8) | 0.03 ms, 94.3 (`v6`) | [Douban](https://www.douban.com/topic/507655871/) |
| 8 | [Histogramming](https://leetgpu.com/challenges/histogramming) | [histogramming/](histogramming/) | Shared-memory privatization, single-kernel cross-block merge, strided `int4` loads (kernel at about 90% of peak bandwidth); `__match_any_sync` warp aggregation measured and rejected | 0.18 ms, 90.5 (an earlier draft of `v2`) | [Douban](https://www.douban.com/topic/507878180/) |

Times are as LeetGPU reports them (0.01 ms resolution). Each directory's README lists what its judge
matches and how it times the code; the write-ups have the numbers for every version.

## Layout

Every directory is self-contained:

```
<challenge>/
  README.md     what matches LeetGPU: signature, tolerances, test cases, timing
  harness/      the judge: tests, timing, occupancy and resource-usage reports
  run.sh        like "Run": compile + the example test
  submit.sh     like "Submit": functional tests, performance test, occupancy, resource usage
  debug.sh      compute-sanitizer (memcheck, racecheck, synccheck, initcheck)
  solutions/    starter.cu and each version of my solution
```

```bash
cd prefix-sum
./submit.sh solutions/v6.cu                # everything; output also saved to results/
./submit.sh solutions/v6.cu functional     # only the functional tests (perf: only the performance test)
./debug.sh solutions/v6.cu functional memcheck
```

Built with CUDA 12.8 and `-O3 -arch=sm_80 -rdc=true` (as on LeetGPU's A100), so register counts
match what LeetGPU shows; override with `NVCC_FLAGS="..."`.

## History

Each challenge started as its own repository (`bryanzhang/leetgpu-<challenge>`, now archived). Their
full commit history is kept here, under the matching directory.
