# Zest Documentation

*Fast, safe code, fast.*

Zest is a fork of **Zig 0.17.1** (`v0.3.0+zig.0.17.1`) that brings together four capabilities without an LLVM dependency:

1. **Core Zest static safety (`.zest` / `-fzest`)** — compile-time memory, aliasing, initialization, ownership, and data-race safety without lifetime annotations.
2. **`ZestSSA` native optimizing backend** — a zero-LLVM SSA backend targeting Linux `x86_64`/`aarch64` (including freestanding Linux kernel GP-only + retpoline codegen), Windows `x86_64`, and macOS `aarch64`, backed by 115 Lean 4 formal proofs (0 `sorry`).
3. **Structured async, deterministic simulation & profiling (`std.zest`)** — native async I/O (`Uring`, `Kqueue`, `Iocp`), seed-reproducible `SimIo`, and zero-privilege `pprof` CPU/heap profiling.
4. **External Accelerator Plugin Seam (`zest-accel` / `ZACC` v1)** — a versioned binary wire protocol allowing external GPU/accelerator compiler plugins to plug into `ZestSSA` cleanly without bundling proprietary backends into the open-core compiler.

Existing `.zig` files continue to compile identically to stock Zig `0.17.1`.

---

## Navigation (Diátaxis)

### Start Here (Tutorials)

- [Install & Build](start/install.md) — Download prebuilt archives (Linux, macOS, Windows), verify `SHA256SUMS-*.txt`, or build from source without LLVM.
- [Your First Zest Project](start/first-project.md) — Write a Core `.zest` program, catch a real use-after-free at compile time, fix it, and build with `ZestSSA`.

### How-To Guides

- [Trees & Cyclic Graphs with `SlotMap(T)`](guides/graphs-with-slotmap.md) — Replace pointer graphs with 4-byte generational `Handle(T)` values and cache-friendly SoA arenas.
- [High-Concurrency Networking with `std.zest.Uring` (+ `Kqueue` / `Iocp`)](guides/async-uring.md) — M:N `io_uring` fibers, multishot receives, `PBUF_RING`, and cross-platform `kqueue`/`IOCP` reactors.
- [Deterministic Simulation with `SimIo`](guides/deterministic-sim.md) — Simulate 24+ virtual hours of async chaos in milliseconds with `traceHash()` replay.
- [Profiling CPU & Heap Memory with `std.zest.pprof`](guides/profile-with-pprof.md) — Zero-privilege Linux `SIGPROF` CPU profiling and allocator/heap profiling for `go tool pprof`.
- [The `.zest` / `.zig` Safety Boundary](guides/zest-zig-boundary.md) — Structure safe Core `.zest` logic around small, audited `.zig` FFI/syscall substrates.
- [Migrating from Zig 0.17](guides/migrating-from-zig.md) — Adopt `-fzest` module-by-module in an existing Zig 0.17 codebase.

### Reference

- [Safety Rules & Diagnostic Catalog](reference/safety-rules.md) — The seven Core Zest rules and every `zest.core.*`, `zest.raw.*`, and `zest.uninit.*` diagnostic code.
- [Interfaces & Polymorphism](interfaces.md) — Go-style structural `interface` types, `I.Const`, `Box(I)`, `Rc(I)`/`Weak(I)`, `Identity`, `Cell`/`RefCell`, and `*View` cursors.
- [`std.zest` Standard Library Reference](reference/std-zest.md) — `Arena`, `Box`, `OwnedSlice`, `SlotMap`, `Handle`, `Pool`, `OutSlice`, `BoundedArray`, `pod`, `splitAt`, `Mutex`, `Scope`, `Future`, `TaskGroup`, `Channel`, `AsyncMutex`, `selectFirst`, `SimIo`, `Uring`, `Kqueue`, `Iocp`, `pprof`, and the `std.zest.gpu` plugin seam stub.
- [External Accelerator Plugin Seam (`zest-accel` / `ZACC` v1)](reference/zest-accel-seam.md) — Exact `ZACC` v1 / `ZACR` v1 binary protocol, plugin discovery (`ZEST_ACCEL_BIN`, sibling, `PATH`), and default Open-Core stub contract.
- [CLI & Environment Variable Reference](reference/cli.md) — `zest init --zest`, `build`, `test`, `check`, `cache`, `doctor`, `fmt`, `lsp`, kernel freestanding flags, `translate-c -fidiomatic`, `translate-cpp`, and every `ZEST_*` environment variable.

### Under the Bonnet (Explanations)

- [Data-Oriented Design & Core Zest](under-the-bonnet/data-oriented-design.md) — Why Core Zest's restrictions steer you straight into cache-friendly DoD, with curated references.
- [Safety Without Lifetimes](under-the-bonnet/safety-without-lifetimes.md) — How the `Value` / `Owner` / `View` type wall and second-class borrows prove safety without `'a` syntax.
- [ZestSSA Native Backend](under-the-bonnet/zest-ssa.md) — Zero-LLVM SSA IR across `x86_64` and `aarch64`, BLAKE3 incremental cache, Lean 4 formal proofs, and how `-fzest` proofs feed codegen.
- [`std.zest.Uring` Runtime Architecture](under-the-bonnet/uring-runtime.md) — Out-of-band `FiberSlab` (0 Page-0 RSS), 8 KiB stack classes, and linear `PBUF_RING`.
- [Benchmarks & Methodology](under-the-bonnet/benchmarks.md) — Reproducible CPU, AArch64 NEON, async HTTP, `SimIo`, HTTP/1.1 parser, and binary-size benchmarks with honest gaps.

### Quick Lookups

- [FAQ](faq.md) — Plain answers on Rust vs Zest, why fork Zig, escape hatches, C compilation without LLVM, licensing, and platform roadmap.
- [Glossary](glossary.md) — Plain-English definitions for every Zest, async, profiling, and compiler term.
