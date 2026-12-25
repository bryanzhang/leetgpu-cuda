#!/usr/bin/env python3
"""Tune solutions/v5_handwritten.cu for (M,N,D)=(512,256,128). Never edit the source.

./tune_v5.py                         # <=2 QK and PV outputs/thread per tile
./tune_v5.py --max-work 1            # quick sweep
./tune_v5.py --threads 64,128,256 --tile-m 4,8,16 --tile-n 16,32 --tile-d 16,32
./tune_v5.py --full --dry-run        # all feasible shapes, without compiling
./tune_v5.py --full                  # expensive with the unrolled dot products
"""
import argparse
import csv
import ctypes as ct
import hashlib
import itertools
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "solutions/v5_handwritten.cu"
KEYS = ("THREADS_PER_BLOCK", "TILE_M", "TILE_N", "TILE_D")
FIELDS = ("threads", "tile_m", "tile_n", "tile_d", "smem_bytes", "status",
          "median_us", "min_us", "max_us", "regs", "local_bytes", "static_bytes", "blocks_per_sm")
HOOK = r'''
extern "C" const void* tuning_kernel(int* threads, int* bytes) {
    *threads = THREADS_PER_BLOCK;
    *bytes = SMEM_BYTES;
    return reinterpret_cast<const void*>(fused_softmax_attention);
}
'''


def gpu():
    # Use the driver API without requiring PyTorch or a CUDA Python package.
    driver = ct.CDLL("libcuda.so.1")
    def check(code):
        if code:
            raise SystemExit(f"CUDA driver error {code}. Check CUDA_VISIBLE_DEVICES and nvidia-smi.")
    check(driver.cuInit(0))
    dev, name = ct.c_int(), ct.create_string_buffer(256)
    check(driver.cuDeviceGet(ct.byref(dev), 0))
    check(driver.cuDeviceGetName(name, len(name), dev))
    def attr(key):
        value = ct.c_int()
        check(driver.cuDeviceGetAttribute(ct.byref(value), key, dev))
        return value.value
    # cuda.h: compute capability major/minor, max threads/block, max opt-in SMEM/block.
    return name.value.decode(), f"sm_{attr(75)}{attr(76)}", attr(1), attr(97)


def sizes(value):
    values = tuple(dict.fromkeys(map(int, value.split(","))))
    if min(values) < 1:
        raise argparse.ArgumentTypeError("expected positive, comma-separated integers")
    return values


def smem(b, m, n, d):
    return 4 * (m * (128 + 256) + max(2 * n * 128, d * 256))


def legal(b, m, n, d):
    # Q/K/V loads are float4; QK, softmax and PV loops have no tail checks.
    # vsub reads use l ^ c ^ (c >> 2) within 64 float4 groups.
    return (32 <= b <= 1024 and b % 32 == 0 and 512 % m == 256 % n == 128 % d == 0
            and d % 4 == 0 and d <= 64 and m % (b // 32) == 0
            and all(x % b == 0 for x in (m * 32, n * 32, m * n, d * 64, m * d)))


def param(text, key):
    pat = rf"^(\s*(?:const|constexpr)\s+int\s+{key}\s*=\s*)(\d+)(\s*;)"
    hits = list(re.finditer(pat, text, re.M))
    if len(hits) != 1:
        raise SystemExit(f"Expected one integer definition of {key} in {SOURCE}")
    return hits[0]


def configure(text, cfg):
    for key, value in zip(KEYS, cfg):
        hit = param(text, key)
        text = text[:hit.start(2)] + str(value) + text[hit.end(2):]
    return text


def standalone(text):
    # The runner opts in once, outside timing. Export an independent solve() as well.
    if "cudaFuncAttributeMaxDynamicSharedMemorySize" not in text:
        pos = text.rfind("        dim3 block(THREADS_PER_BLOCK);")
        if pos < 0:
            raise SystemExit("Cannot locate the fused kernel launch in solve()")
        text = text[:pos] + """        if (SMEM_BYTES > 48 * 1024 &&
            cudaFuncSetAttribute(fused_softmax_attention, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 SMEM_BYTES) != cudaSuccess) {
            naive_solve(Q, K, V, output, M, N, d);
            return;
        }
""" + text[pos:]
    return text


def run(cmd, log, timeout):
    with log.open("a") as f:
        p = sp.Popen(cmd, stdout=f, stderr=sp.STDOUT, start_new_session=True)
        try:
            return p.wait(timeout=timeout)
        except (sp.TimeoutExpired, KeyboardInterrupt) as e:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            if isinstance(e, KeyboardInterrupt):
                raise
            print(f"Timeout after {timeout}s", file=f)
            return 124


@contextmanager
def builders(count):
    # A cancelled full sweep should wait only for the builds already running.
    with ThreadPoolExecutor(count) as pool:
        try:
            yield pool
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arg in ("threads", "tile-m", "tile-n", "tile-d"):
        parser.add_argument("--" + arg, type=sizes, help="comma-separated values")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--max-work", type=int, help="max outputs/thread for each matmul per tile")
    group.add_argument("--full", action="store_true", help="no work cap")
    parser.add_argument("--jobs", type=int, default=8, help="parallel CPU builds; GPU runs are serialized")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true", help="list candidates only")
    args = parser.parse_args()
    if min(args.jobs, args.top) < 1 or (args.max_work is not None and args.max_work < 1):
        parser.error("jobs, top and max-work must be positive")
    original = src = SOURCE.read_text()
    if [int(param(src, k + "_FOR_PERF")[2]) for k in "MND"] != [512, 256, 128]:
        parser.error("expected (512,256,128)")
    baseline = tuple(int(param(src, key)[2]) for key in KEYS)
    digest = hashlib.sha256(src.encode()).hexdigest()
    # Use one fixed snapshot. Only the temporary copies receive the SMEM changes.
    src = re.sub(r"(?m)^[ \t]*(?://[ \t]*)?static_assert\(\s*SMEM_BYTES\s*<=\s*48\s*\*\s*1024\s*\);",
                 "static_assert(SMEM_BYTES > 0 && SMEM_BYTES % 16 == 0);\n"
                 "static_assert(TILE_D <= N_FOR_PERF / 4);  // vsub XOR index", src)
    src = src.replace("//TODO: dynamic shared memory supporting!\n// 静态共享内存容量",
                      "// 动态共享内存容量 (Q + softmax + max(K 双缓冲, V))")
    name, arch, max_threads, limit = gpu()
    axes = (args.threads, args.tile_m, args.tile_n, args.tile_d)
    cap = args.max_work
    if cap is None and not args.full and not any(axes):
        cap = 2
    defaults = ([32, 64, 128, 256, 512, 1024], [2**i for i in range(10)],
                [2**i for i in range(9)], [4, 8, 16, 32, 64])
    grid = itertools.product(*(values or default for values, default in zip(axes, defaults)))
    feasible = [c for c in grid if legal(*c) and c[0] <= max_threads and smem(*c) <= limit]
    configs = [c for c in feasible if not cap or c[1] * max(c[2:]) <= cap * c[0]]
    configs.sort(key=lambda c: (c != baseline, c[1] * max(c[2:]) // c[0], c))
    print(f"{name}, {arch}, opt-in SMEM {limit/1024:g} KiB, source sha256={digest[:12]}")
    print(f"Source {baseline}; {len(configs)}/{len(feasible)} feasible configs selected; max-work={cap or 'all'}")
    if not configs:
        parser.error("no feasible configurations after block, tile, swizzle, shared memory and work checks")
    if args.dry_run:
        for c in configs:
            print(*c, f"{smem(*c)/1024:g} KiB")
        return

    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).is_file():
        parser.error("nvcc not found")
    cuda = Path(nvcc).resolve().parents[1]
    flags = [nvcc, "-O3", f"-arch={arch}", "-rdc=true"]
    libs = ["-lcupti", "-lpthread", "-Xlinker", "-rpath", "-Xlinker", str(cuda / "lib64")]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = ROOT / "results" / ("tune_v5-" + stamp)
    out.mkdir(parents=True)
    (out / "source.cu").write_text(original)
    (out / "smem_only.cu").write_text(standalone(src))
    (out / "info.txt").write_text(f"{name}\n{digest}\n{flags}\n{args}\n" +
                                 sp.check_output([nvcc, "--version"], text=True))
    print(f"Results: {out}", flush=True)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    passed = []
    with tempfile.TemporaryDirectory(prefix="tune_v5-", dir=build) as tmp:
        obj = Path(tmp) / "runner.o"
        sp.run(flags + ["-c", str(ROOT / "harness/tune_v5.cu"), "-o", str(obj)], check=True)

        def compile_one(c):
            label = "-".join(map(str, c))
            log, binary = out / (label + ".log"), Path(tmp) / label
            cu = binary.with_suffix(".cu")
            cu.write_text(configure(src, c) + HOOK)
            cmd = flags + ["-I", str(SOURCE.parent), str(obj), str(cu), *libs, "-o", str(binary)]
            return log, binary, run(cmd, log, 120)

        with (out / "results.csv").open("w", newline="") as f, builders(args.jobs) as pool:
            writer = csv.writer(f)
            writer.writerow(FIELDS)
            jobs = {c: pool.submit(compile_one, c) for c in configs}
            for i, (c, job) in enumerate(jobs.items(), 1):
                log, binary, code = job.result()
                status, metrics = "compile_error", []
                if not code:
                    code = run([str(binary)], log, 30)
                    status = {1: "wrong_answer", 3: "resource_limit"}.get(code, "runtime_error")
                    binary.unlink(missing_ok=True)
                    if not code:
                        data = re.search(r"^TUNE (.+)$", log.read_text(), re.M)
                        if not data or int(data[1].split()[-1]) != smem(*c):
                            raise SystemExit(f"SMEM formula or runner changed: {log}")
                        metrics = data[1].split()[:-1]
                        status = "ok"
                if code == 124:
                    status = "timeout"
                writer.writerow([*c, smem(*c), status, *(metrics or [""] * 7)])
                f.flush()
                message = f"{status} (see {log.name})"
                if metrics:
                    elapsed = float(metrics[0])
                    if not passed or elapsed < min(p[0] for p in passed):
                        (out / "best.cu").write_text(standalone(configure(src, c)))
                    passed.append((elapsed, c, metrics))
                    message = f"{float(metrics[0]):.3f} us, {metrics[3]} regs, {metrics[6]} blocks/SM"
                print(f"[{i:3d}/{len(jobs)}] {str(c):22s} {smem(*c)/1024:5g} KiB  {message}", flush=True)
    if not passed:
        raise SystemExit(f"No valid timing. Inspect logs in {out}")
    passed.sort(key=lambda item: item[0])
    print(f"\n{len(passed)}/{len(configs)} passed. Warm L2, CUDA events, median of 20 launches.")
    print(" threads   M   N   D    KiB   regs   blocks/SM    us")
    for us, (b, m, n, d), values in passed[:args.top]:
        print(f"{b:8} {m:3} {n:3} {d:3} {smem(b,m,n,d)/1024:6g} {values[3]:>6} {values[6]:>11} {us:8.3f}")
    best_us, best_cfg, _ = passed[0]
    for us, c, _ in passed:
        if c == baseline:
            print(f"Source {us:.3f} us -> best {best_us:.3f} us ({us / best_us:.3f}x)")
    print(f"Best tested: {best_cfg} -> {out / 'best.cu'}")
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != digest:
        print("Warning: source was edited during the sweep. Results refer to the starting snapshot.")


if __name__ == "__main__":
    main()

