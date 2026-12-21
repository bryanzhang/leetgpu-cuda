# leetgpu-cuda

My CUDA solutions to [LeetGPU](https://leetgpu.com) challenges, one version at a time, most with a
local judge that mirrors the challenge's tests so versions can be compared on a rented A100 without
using the daily submission limit.

| # | Challenge | Directory | What it covers | Best on LeetGPU (A100 80GB) | Write-up (Chinese) |
|---|---|---|---|---|---|
| 1 | [Swish-Gated Linear Unit](https://leetgpu.com/challenges/swish-gated-linear-unit) | [swish-gated-linear-unit/](swish-gated-linear-unit/) | `float4` with interleaved access, `__fdividef`; at 600 KB the time is launch and sync overhead, so cutting registers from 94 to 64 changed nothing | 0.03 ms, 86.9th percentile (`v3`) | [Part 2](https://bryanzhang.github.io/posts/leetgpu-02-swiglu/) |
| 2 | [Reduction](https://leetgpu.com/challenges/reduction) | [reduction/](reduction/) | Shared-memory tree reduction, `float4` loads, warp shuffle (`__shfl_xor_sync`), fewer and larger blocks with strided access | 0.03 ms, 95.7 (`v4_multi_float4`) | [Part 3](https://bryanzhang.github.io/posts/leetgpu-03-reduction/) |
| 3 | [Dot Product](https://leetgpu.com/challenges/dot-product) | [dot-product/](dot-product/) | Multiply fused into `float4` loads, registers vs occupancy, "last block finishes" instead of a memset | 0.05 ms (the percentile is skewed by older results at N = 5) | [Part 4](https://bryanzhang.github.io/posts/leetgpu-04-dot-product/) |
| 4 | [Softmax](https://leetgpu.com/challenges/softmax) | [softmax/](softmax/) | Three kernels down to one: online softmax (max and sum in one pass), cross-block combine by the last block | 0.04 ms, 95.3 (`v2_online_softmax`) | [Part 5](https://bryanzhang.github.io/posts/leetgpu-05-softmax/) |
| 5 | [RMS Normalization](https://leetgpu.com/challenges/rms-normalization) | [rms-normalization/](rms-normalization/) | `float4` loads, warp-shuffle sum of squares, last-block finish with acquire/release atomics | 0.04 ms, 91.2 (`v0`) | [Part 6](https://bryanzhang.github.io/posts/leetgpu-06-rms-normalization/) |
| 6 | [Matrix Transpose](https://leetgpu.com/challenges/matrix-transpose) | [matrix-transpose/](matrix-transpose/) | Shared-memory tiles with padding against bank conflicts, coalesced reads and writes (35% to 78% of peak bandwidth) | 0.24 ms, 96.4 (`v1`) | [Part 7](https://bryanzhang.github.io/posts/leetgpu-07-matrix-transpose/) |
| 7 | [INT4 Weight-Only Quantized MatMul](https://leetgpu.com/challenges/int4-weight-only-quantized-matmul) | [int4-weight-only-quantized-matmul/](int4-weight-only-quantized-matmul/) | The GEMM path: shared-memory and register tiling, XOR swizzle, Tensor Cores (`mma.sync` + `ldmatrix`), `cp.async` double buffering and a multi-stage pipeline, cheaper INT4 decode (`lop3` / `prmt` / `HFMA2`) | 1.07 ms, #3 on the leaderboard, 72.2 (`v9`) | [Part 8](https://bryanzhang.github.io/posts/leetgpu-08-int4-matmul/) |
| 8 | [Prefix Sum](https://leetgpu.com/challenges/prefix-sum) | [prefix-sum/](prefix-sum/) | Warp-shuffle scan, Blelloch down-sweep, single-pass decoupled look-back (95% of memcpy at N = 10^8) | 0.03 ms, 94.3 (`v6`) | [Part 9](https://bryanzhang.github.io/posts/leetgpu-09-prefix-sum/) |
| 9 | [Histogramming](https://leetgpu.com/challenges/histogramming) | [histogramming/](histogramming/) | Shared-memory privatization, single-kernel cross-block merge, strided `int4` loads (kernel at about 90% of peak bandwidth); `__match_any_sync` warp aggregation measured and rejected | 0.18 ms, 90.5 (an earlier draft of `v2`) | [Part 10](https://bryanzhang.github.io/posts/leetgpu-10-histogramming/) |
| 10 | [MoE Top-K Gating](https://leetgpu.com/challenges/moe-top-k-gating) | [moe-top-k-gating/](moe-top-k-gating/) | Per-warp top-k with `__reduce_max_sync` on order-preserving ints plus `__ballot_sync`; k fixed at compile time for the performance shape; one warp per row with no block-level sync (kernel 8.4 to 5.2 us) | 0.02 ms, 92.1, top 3 on the leaderboard (`v2`) | [Part 11](https://bryanzhang.github.io/posts/leetgpu-11-moe-top-k-gating/) |
| 11 | [Softmax Attention](https://leetgpu.com/challenges/softmax-attention) | [softmax-attention/](softmax-attention/) | Fused attention for 512 queries and 256 keys, XOR swizzling, 4×4 register tiling, double-buffered K/V loads and TF32 Tensor Cores. Includes a local FlashAttention 2 comparison. | 0.0413 ms, #1 at submission (`v8_1xtf32`) | [Part 12](https://bryanzhang.github.io/posts/leetgpu-12-softmax-attention/) |

Times are as LeetGPU reports them (0.01 ms resolution). Each directory's README lists what its judge
matches and how it times the code. The write-ups, one post per challenge, are the blog series
[LeetGPU CUDA 练习](https://bryanzhang.github.io/series/leetgpu-cuda-%E7%BB%83%E4%B9%A0/), which starts with
Vector Addition (done before this repo, so its code is only in the post); each row links its post once it is out.

## Layout

Every directory except `swish-gated-linear-unit/` (solved directly on LeetGPU, no local judge) is
self-contained:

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
