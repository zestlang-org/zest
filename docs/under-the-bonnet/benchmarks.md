# Benchmarks & Reproducible Methodology

Every number on this page is measured on real hardware with exact parity checks and zero cherry-picking. Honest caveats and shapes where baselines remain faster are kept beside every table.

Primary host unless noted otherwise:
- **CPU:** AMD Ryzen 7 5700G (8 cores / 16 threads, 59.4 GiB dual-channel DDR4 RAM), Linux `x86_64`, `-mcpu=native`
- **Baselines:** Upstream Zig `0.17.1` (LLVM, shipping `Threaded` backend because upstream Zig `0.17.1`'s `std.Io.Uring` does not compile), Rust `1.99.1` (`tokio`, warm crate cache, ThinLTO), Go `1.25.4`, Pure C (`gcc -O3 -pthread`)

---

## 1. Binary Size, Compiler Backend (`ZestSSA`) & Verified HTTP/1.1

### Binary Size Reductions (`v0.3.0`)

`v0.3.0` shrinks `ZestSSA`-emitted binaries by **`9×–164×`**:

| Binary | Before (`v0.2.0`) | `v0.3.0` | Reduction |
|---|---:|---:|---|
| Minimal executable | 4 MiB | **25 KiB** | **`~164×` smaller** |
| Benchmark kernel suite | 6.7 MiB | **728 KiB** | **`~9.4×` smaller** |

### Formally Verified HTTP/1.1 Parser (`zest2lean` → Lean 4)

- Core `.zest` HTTP/1.1 parser auto-exported to Lean 4 via `zest2lean`: **65 new Lean 4 theorems** (**115 total** across `proofs/lean4/`, **0 `sorry`**) executing at **`1.34 GB/s`** (**`92.5%` of `gcc -O3`**).

### Compiler Backend (`ZestSSA`) vs LLVM

| Workload | `ZestSSA` | Upstream Zig `0.17.1` (LLVM) | Result |
|---|---:|---:|---|
| 10 compute kernels (`x86_64`, `ReleaseFast`) | **129.3 ms** | 163.3 ms | **1.26× faster**, 10/10 bit-exact |
| `aarch64` NEON kernels (Cortex-A76 Linux) | **338.6 ms** | 354.3 ms | **1.05× faster**, bit-exact |
| Self-host compiler build | **~35 s** | 13m 21s | **~22× faster** |
| Clean HTTP server build (`-fzest`) | **901.4 ms** | 12.61 s | **14.0× faster** |
| Clean async suite build (`-fzest`) | **987.0 ms** | 13.41 s | **13.6× faster** |
| 1-function edit release rebuild | **1.46 s** (`22 ms` `--watch`) | 12.24 s | **8.4× faster** (`22 ms` incremental) |

Enabling `-fzest` adds **zero runtime overhead** and accelerates `matmul_f64` and `dot_f64` because the safety checker proves slice parameters do not alias, allowing `ZestSSA` to hoist loads and vectorize without runtime overlap checks.

---

## 2. Compile-Time Safety Suite (`benchmarks/safety_showcase/`)

Running `./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --only safety` checks 8 memory, aliasing, initialization, data-race, and async-leak bug classes:

- **Zest (`-fzest` / `.zest`):** **8 / 8** bugs rejected at compile time (`alias_conflict`, `double_free`, `leak`, `return_borrow`, `zest.uninit.read`, `global_mut`, unawaited future), plus valid counterpart `09_safe_zest_counterpart.zest` passing.
- **Upstream Zig `0.17.1` (`ReleaseSafe`):** **0 / 7** applicable bugs caught at compile time.

---

## 3. Async HTTP/1.1 Server (`std.zest.Uring`) & `SimIo`

Keep-alive HTTP/1.1 server at concurrency `C = 2048`. The server process is restricted to cores `0–3` and the shared load generator to cores `4–7` via `taskset` (simulating a 4-vCPU host without per-thread pinning). All runs use 4 workers (`GOMAXPROCS=4`), verify response hashes bit-for-bit, and report 0 errors.

Zest's `std.zest.Uring` uses `IORING_RECV_MULTISHOT`, `IORING_SETUP_DEFER_TASKRUN`, `PBUF_RING`, and 8 KiB stack classes.

### Uniform Keep-Alive HTTP/1.1 (`C = 2048`)

| Runtime | req/s | p99 (µs) | Peak RSS (MiB) |
|---|---:|---:|---:|
| **Zest (`std.zest.Uring`, 4W)** | **255,800** | **13,820** | **12.30** |
| Zig (`Threaded`, LLVM) | 210,620 | 14,976 | 536.87 |
| Rust (`tokio` 4W `epoll`) | 253,518 | 15,104 | 13.07 |
| Go (4P `epoll`) | 221,841 | 14,976 | 20.25 |
| Pure C (4W `epoll`) | 247,506 | 16,640 | 17.68 |

### Mixed-Load HTTP/1.1 (`C = 2048`, 90% fast / 9% medium / 1% heavy)

Deterministic per-connection mix (`--mix 90:64,9:2000,1:200000`): 90% trivial requests, 9% medium work, 1% heavy CPU spikes (~300 µs). At `C = 64` and `C = 512`, Zest leads in both throughput (`270.1k` / `267.0k req/s`) and tail latency. At `C = 2048`, the numbers reflect a classic scheduler trade-off: `tokio`'s LIFO slot keeps hot connections in cache for 5.5% higher throughput at the cost of longer tail waits (`32.5 ms` p99, `46.6 ms` p99.9), while Zest's FIFO `io_uring` ring delivers the lowest p99 (`14.6 ms`) and p99.9 (`17.9 ms`) of all five runtimes:

| Runtime | req/s | p99 (µs) | p99.9 (µs) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|
| **Zest (`std.zest.Uring`, 4W)** | 236,728 | **14,592** | **17,920** | 20.55 |
| Zig (`Threaded`, LLVM) | 204,199 | 16,896 | 80,896 | 536.90 |
| Rust (`tokio` 4W `epoll`) | **249,817** | 32,512 | 46,592 | **12.81** |
| Go (4P `epoll`) | 216,153 | 15,488 | 18,688 | 20.29 |
| Pure C (4W `epoll`) | 241,744 | 17,152 | 21,248 | 17.56 |

### Deterministic Simulation (`SimIo`, `benchmarks/async_simio_demo.zest`)

50 randomized failure seeds × 24 virtual hours (1,200 virtual hours total) across 300 fibers and 15,684 context switches complete in **13.12 ms** with exact `traceHash()` replay and **4,000 B (3.91 KiB)** peak fiber stack watermark (`PROT_NONE` guard pages).

---

## 4. Honest Gaps & Caveats

- **Code size (`.text`):** `ZestSSA` binaries include aggressive inlining and self-hosted linker section padding; `0.4` adds shrink-wrapping, `.text.unlikely` cold-block splitting, and omit-FP.
- **Zig lexer (`std.zig.Tokenizer.next`):** `795 ms` vs `741 ms` under LLVM (`+7.4%` slower).
- **`aarch64` large struct returns (`sret`):** NEON auto-vectorization has shipped and beats LLVM on Cortex-A76; large by-value struct returns (`sret`) remain in progress.

---

## Reproducing Locally

```bash
# Full 3-pillar suite (compile time, 10 kernels, safety checks, SimIo)
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig

# Fast smoke pass or single pillar
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --quick
./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig -- --only safety

# 5-way async HTTP & micro-suite (Zest, Zig, Rust, Go, C)
python3 benchmarks/async_bench/run_async_bench.py --cache-dir .async_bench_cache

# 5-way mixed-load HTTP benchmark (90% fast / 9% medium / 1% heavy)
python3 benchmarks/async_bench/run_async_bench.py --http-only --langs zest_native,zig,rust,go,c --mix 90:64,9:2000,1:200000 --cache-dir .async_bench_cache
```
