# Zest

*Fast, safe code, fast.*

**Fast like C, safe like Rust.** Zest is a systems programming language built on **Zig 0.17.1** (`v0.4.0+zig.0.17.1`) with compile-time memory safety, Go-style structural interfaces, structured async I/O, and a self-hosted native optimising backend (`ZestSSA`). You write safe code in `.zest` files (or opt in with `-fzest`), while existing `.zig` files and C interop keep compiling alongside them untouched.

Restricting stored raw pointers and proving mutable `View`s non-aliasing at compile time gives `ZestSSA` hard guarantees about memory. That lets a small zero-LLVM backend beat `gcc -O3`, Rust, and Zig at runtime while compiling **7.6×–10.2× faster** than Zig and **1.9× faster** than Rust.

Zest is designed for both human developers and AI coding agents, shipping as a single binary with fast edit-check-test loops, structured diagnostics with concrete fixes (`zest check`, `zest explain`, `zest vet`), deterministic in-memory fault injection (`SimIo`), `zest fmt`, `zest lsp`, native debugging (`zest dap`), and cross-platform CPU profiling (`zest tool pprof`, `nm`, `objdump`).

**Website & full docs:** [zestlang.org](https://zestlang.org) · [docs/README.md](docs/README.md)

---

## Highlights

- **Compile-time memory & concurrency safety (`.zest` / `-fzest`):** Catches use-after-free, double-free, leaks, dangling returns, aliasing conflicts, uninitialised reads, forgotten task awaits, and data races at compile time — without a garbage collector or lifetime syntax. Includes Go-style structural `interface`s ([docs/interfaces.md](docs/interfaces.md)), `Rc`/`Weak`, `Cell`/`RefCell`, `Identity`, and test-time `AllocBudget`.
- **Self-hosted native backend (`ZestSSA`):** Compiles Zig AIR directly to machine code across Linux `x86_64` (AVX2 + AVX-512 EVEX, freestanding Linux kernel GP-only + retpoline + IBT codegen with 0 `objtool` warnings), Linux & macOS `aarch64` (NEON `v128`, `sdot`/`udot`), Windows `x86_64`, and Wasm `.a`, with a BLAKE3 incremental cache and **362/362** backend & randomized accuracy tests.
- **Batteries-included `std.zest`:** `Arena`, `Box`, `OwnedSlice`, `Rc`/`Weak`, `Cell`/`RefCell`, `Identity`, `AllocBudget`, `SlotMap`/`Handle`, `OutSlice`, `BoundedArray`, `pod`, `splitAt`, structured concurrency (`Scope`, `TaskGroup`, `Future`, `Channel`, `AsyncMutex`, `selectFirst`), native async I/O (`Uring`, `Kqueue`, `Iocp`), deterministic simulation (`SimIo`), and cross-platform `pprof`.
- **Single-binary developer tooling:** `zest fmt`, `zest vet` (11 static analysers), `zest check`, `zest explain`, `zest lsp`, `zest dap` (native Debug Adapter Protocol server), `zest doctor`, `zest cache`, `zest update`, and `zest tool pprof`/`nm`/`objdump`.
- **Formal proofs (`proofs/lean4/`):** **115 machine-checked Lean 4 theorems** (0 `sorry`) formalising the `Value`/`Owner`/`View` safety model, key `ZestSSA` rewrites, and Zest's `.zest` HTTP/1.1 parser, verified with BLAKE3 build receipts (`zest_verify`).
- **Idiomatic C translator:** `zest translate-c -fidiomatic` for converting C headers and sources into readable Zig.

---

## Benchmarks (v0.4.0)

Wall-clock times vary with hardware and compiler versions, so the summary below leads with relative ratios from a single interleaved run (1 warmup + 5 timed medians, `-mcpu=native`, bit-exact checksum parity across every language) on an AMD Ryzen 7 1700X running Linux `x86_64`:

| Workload | vs Pure C (`gcc -O3`) | vs Rust (`-O3`) | vs Zig (LLVM) | vs Blood (`v0.1.0`) |
|---|---:|---:|---:|---:|
| 10 CPU kernels (`ReleaseFast`, total) | **1.07× faster** | **1.22× faster** | **1.41× faster** | — |
| 10 CPU kernels (geometric mean) | **1.08× faster** | **1.26× faster** | **1.55× faster** | — |
| 8 CPU kernels (Blood suite) | **1.06× faster** | **1.01× faster** | — | **132×** safe / **24×** raw |
| 4 Benchmarks Game programs (total) | 1.17× slower | **1.37× faster** | — | **6.4× faster** |
| Clean project builds | 4.3×–8.0× slower | **1.9× faster** | **7.6×–10.2× faster** | **2.1×–2.3× faster** |
| Async channel ring (200k ops) | **11.4× faster** | **2.50× faster** | **10.3× faster** | — |
| HTTP/1.1 throughput (`C=64`) | **1.02× higher** | **1.13× higher** | **1.44× higher** | — |
| HTTP/1.1 mixed p99 latency (`C=2048`) | 1.08× higher | **2.07× lower** | **1.88× lower** | — |

- **Cross-architecture checks:** On Zen 3 (AMD Ryzen 7 5700G), Zest finishes the 10-kernel suite faster than `gcc 15.2 -O3` (**1.04×** geomean, `matmul_f64` **1.23×**) and Rust (**1.16×** total / **1.24×** geomean). On ARM64 silicon, Zest runs **1.18×** geomean faster than `gcc 13 -O3` (9/10 win/tie) and **2.16×** faster than Rust on Google Axion (Neoverse V2), and **~1.35×** faster than Apple Clang 17 on Apple M1.
- **Methodology & where baselines still win:** Upstream Zig `0.17.1` currently ships with LLVM `LoopVectorization = false` (`llvm/llvm-project#186922`), which widens LLVM's gap on `saxpy_f32` and `matmul_f64`. Tiny single-file builds remain 4×–8× faster in `gcc`, `rustc` (without `tokio`), and `go`; `gcc -O3` still beats Zest on `nbody` (1.43×) and `binarytrees` (1.57×) ([benchmarks/blood_comparison](benchmarks/blood_comparison)); Go leads on in-process task fanout (1.20×) and contended mutexes (1.40×) ([benchmarks/async_bench](benchmarks/async_bench)); and 3/4-element float/vector struct returns on ARM64 still fall back to Zig's unoptimised codegen.

Reproduce locally: `./zest-out/bin/zest run -OReleaseFast benchmarks/run_all.zig` (or `--quick` / `--only safety`). All benchmark sources live in [benchmarks/](benchmarks/).

---

## Why a Fork

Upstream Zig maintains a strict policy against AI-generated or AI-assisted contributions. Zest is built heavily with AI assistance — gated by unit tests, differential fuzzers, formal proofs, and assembly inspection — and staying a separate fork respects upstream's boundaries while leaving room to push compile-time safety, a fast self-hosted backend, and Go-inspired developer tooling.

Zest stays close to Zig `0.17.1` at the language and standard-library level (`builtin.zig_version` remains `0.17.1`), so existing `.zig` files, `build.zig.zon` manifests, and ZLS continue to work.

---

## Static Safety (`.zest` / `-fzest`)

Zest checks `.zest` files unconditionally, and checks plain `.zig` modules when enabled via **`-fzest`** (or `.zest = true` on a `std.Build.Module` in `build.zig`). Regular `.zig` files stay unchecked and keep compiling alongside `.zest` files for audited FFI, OS syscalls, and hardware layers.

### Three Type Categories & Seven Rules

Every type in a `.zest` file falls into one of three categories: plain data (`Value`), owned heap memory (`Owner`), or temporary references (`View`) that cannot outlive a call. Because raw pointers cannot live in structs or heap containers, state naturally lives in contiguous arrays, `Arena`s, and 32-bit `SlotMap` handles — giving cache-friendly data-oriented layouts alongside safety.

1. **Three-universe type wall (`Value`, `Owner`, `View`):** Disallows `[*]T`, `[*c]T`, `*anyopaque`, `allowzero`, untagged unions, runtime function pointers, `**T`, recursive pointer cycles, and structs mixing `Owner` and `View` fields.
2. **Temporary borrows:** `View`s cannot be stored in globals, heap containers, or `Owner` structs, or reassigned through `var` bindings.
3. **Single-source return borrow:** A returned view may only borrow from parameter 0 (or static literals/`null`/errors).
4. **Affine ownership & definite initialisation:** Heap owners (`OwnedSlice`, `Box`, `SlotMap`, `Arena`, `ArrayList`, `HashMap`, `Scope`) must be moved or freed along every path; `UninitChecker` rejects reads of uninitialised memory across branches, loops, and padding.
5. **Local borrow exclusivity:** Overlapping mutable borrows are rejected (`zest.core.alias_conflict`), while disjoint fields, constant slices, `splitAt`, and read-only views are allowed — and proven non-aliasing to `ZestSSA`.
6. **Structured concurrency & synchronised globals:** Raw `std.Thread` is disallowed; tasks live in `Scope`, `TaskGroup`, or `Future`, and shared mutable globals require `std.zest.Mutex(T)` or `std.atomic.Value`.
7. **Fail-closed unsafe boundary:** Checked `.zest` files cannot call `extern`, OS/C bindings, inline assembly, or unchecked `.zig` code directly.

Runtime checks (slice bounds, integer overflow, null/union unwraps) remain active in `Debug` and `ReleaseSafe` builds (elided where statically proven safe) and are disabled in `ReleaseFast`. Deadlocks, OOM aborts, logic bugs, and unchecked `.zig` FFI code sit outside the compile-time proof.

---

## Standard Library (`std.zest`)

Defined in [lib/std/zest.zig](lib/std/zest.zig) and [lib/std/zest/](lib/std/zest/) — full API reference in [docs/reference/api/](docs/reference/api/README.md):

- **Owners, sharing & arenas:** `Arena`, `Box(T)`, `OwnedSlice(T)`, `Rc(T)`/`Weak(T)`, `Cell(T)`/`RefCell(T)`, `Identity`, `AllocBudget`, `SlotMap(T)`/`Handle(T)`, `Pool(T, capacity)`
- **Buffers & safe byte views:** `OutSlice(T)`, `BoundedArray(T, capacity)`, `pod`, `splitAt` / `splitAtConst`
- **Structured concurrency & async:** `Mutex(T)`, `Scope`, `Future(T)`, `TaskGroup`, `Channel(T)`, `AsyncMutex(T)`, `selectFirst`, `SimIo` (deterministic virtual-time fault injection)
- **Native async I/O:** `std.zest.Uring` (Linux `io_uring`), `std.zest.Kqueue` (macOS `kqueue`), `std.zest.Iocp` (Windows `IOCP`)
- **Profiling:** `std.zest.pprof` (cross-platform CPU sampling emitting `.pb.gz` for `zest tool pprof` and `go tool pprof`)

```zig
// Owned heap slice (missing or duplicate deinit is a compile error)
var buf = try std.zest.OwnedSlice(u8).init(alloc, 5);
defer buf.deinit(alloc);
@memcpy(buf.slice(), "hello");

// Write-only uninitialised scratch buffer (cannot read undefined bytes)
var raw: [64]u8 = undefined;
var out = std.zest.OutSlice(u8).init(&raw);
try out.appendSlice("ZEST");
const ready: []const u8 = out.written();

// Alignment-safe, bounds-checked byte reads
const Header = extern struct { magic: u32, flags: u32 };
const hdr = try std.zest.pod.readStruct(Header, bytes, 0);

// Proven non-overlapping mutable sub-slices
const parts = try std.zest.splitAt(u8, buf.slice(), buf.len() / 2);
parts.left[0] = parts.right[0];
```

---

## Installing `v0.4.0`

Prebuilt self-contained archives (`bin/zest`, `lib/zig/`, `docs/`, `LICENSE`, `README.md`) plus per-target checksums (`SHA256SUMS-*.txt`) ship for three platforms:

- **Linux (`x86_64`):** `zest-0.4.0-x86_64-linux.tar.xz`
  ```bash
  sha256sum -c SHA256SUMS-x86_64-linux.txt
  tar -xf zest-0.4.0-x86_64-linux.tar.xz
  export PATH="$PWD/zest-0.4.0-x86_64-linux/bin:$PATH"
  zest version
  ```
- **macOS (`aarch64` / Apple Silicon):** `zest-0.4.0-aarch64-macos.tar.xz`
  ```bash
  shasum -a 256 -c SHA256SUMS-aarch64-macos.txt
  tar -xf zest-0.4.0-aarch64-macos.tar.xz
  export PATH="$PWD/zest-0.4.0-aarch64-macos/bin:$PATH"
  zest version
  ```
- **Windows (`x86_64`):** `zest-0.4.0-x86_64-windows.zip`
  ```powershell
  Get-FileHash .\zest-0.4.0-x86_64-windows.zip -Algorithm SHA256
  Get-Content .\SHA256SUMS-x86_64-windows.txt
  Expand-Archive .\zest-0.4.0-x86_64-windows.zip -DestinationPath .\zest
  $env:PATH = "$PWD\zest\zest-0.4.0-x86_64-windows\bin;$env:PATH"
  zest.exe version
  ```

### Quick Start

```bash
# Scaffold and run a new .zest project
mkdir hello-zest && cd hello-zest
zest init --zest
zest build test && zest build run

# Check a .zest file without emitting a binary (or with JSON diagnostics)
zest check path/to/file.zest
zest check --error-format=json path/to/file.zest

# Check a plain .zig module with -fzest
zest test -fno-emit-bin -fzest src/core.zig
```

### Building from Source

Requires upstream `zig 0.17.1` (or an existing `zest` binary) in `PATH`:

```bash
# Optimised ReleaseFast compiler (native ZestSSA backend)
zig build -p zest-out -Doptimize=ReleaseFast -Duse-llvm=false -Dno-langref

# Runtime-checked ReleaseSafe compiler (recommended for bug reports)
zig build -p zest-out -Doptimize=ReleaseSafe -Duse-llvm=false -Dno-langref

./zest-out/bin/zest version
```

> **C compilation note:** Non-LLVM Zest builds compile `.zest`, `.zig`, and C headers (`@cImport`). Compiling standalone `.c` object files (`addCSourceFile`) requires an LLVM-enabled build or an external C compiler.

To package a local release archive (pure Zig, zero Python):

```bash
./zest-out/bin/zest run -OReleaseFast scripts/package_release.zig -- --out-dir dist
```

---

## Versioning & Compatibility

Zest separates its own release version from its upstream Zig baseline ([src/zest_version.zig](src/zest_version.zig)):

- `zest version`, `builtin.zest_version`, and `builtin.zest_version_string` report Zest's version (`0.4.0+zig.0.17.1` on tagged releases, or `0.4.0-dev.<N>+zig.0.17.1.<sha>` on dev commits).
- `builtin.zig_version` stays `0.17.1` (and `builtin.zig_version_string` / `zest env`'s `.version` stay `"0.17.1"`) for compatibility with `lib/std`, `build.zig.zon`, and ZLS (`zest env` also prints `.zest_version`).

---

## Running the Tests

See [zest-tests/README.md](zest-tests/README.md) for test directives and layout:

```bash
# Compile-pass / compile-fail safety corpus
./zest-out/bin/zest run zest-tests/runner.zig -- --compiler ./zest-out/bin/zest

# CLI, cycle-safety, std.Io, structured async, and diagnostics
./zest-out/bin/zest run zest-tests/runner.zig -- --infra --compiler ./zest-out/bin/zest

# std.zest, SimIo, AllocBudget, and pprof unit/chaos tests
./zest-out/bin/zest test --zig-lib-dir lib lib/std/std.zig --test-filter "zest"

# Backend, LSP, DAP, translator, and versioning suites
./zest-out/bin/zest test src/zest_ssa/test.zig
./zest-out/bin/zest test --zig-lib-dir lib src/zest_lsp.zig
./zest-out/bin/zest test --dep aro -Mroot=lib/compiler/translate-c/idiomatic_test.zig -Maro=lib/compiler/aro/aro.zig
./zest-out/bin/zest test src/zest_version.zig

# Optional: verify Lean 4 formal proofs (115 theorems, 0 sorry)
cd proofs/lean4 && lake build
```

---

## Codebase Layout

- [src/zest_core.zig](src/zest_core.zig) — Static safety checker (type wall, affine ownership, borrow exclusivity, concurrency, AIR allowlist)
- [src/zest_check.zig](src/zest_check.zig) — Sema raw-unsafe checks, `UninitChecker`, and pass orchestration
- [src/zest_common.zig](src/zest_common.zig) — Multi-note diagnostics, cycle-safe type walkers, and shared classifiers
- [src/zest_ssa/](src/zest_ssa/) & [src/zest_opt/](src/zest_opt/) — Native SSA backend (`ZestSSA`: `x86_64`, `aarch64`), BLAKE3 cache, and call-graph fiber stack budgets
- [src/zest_lsp.zig](src/zest_lsp.zig) & [src/zest_dap.zig](src/zest_dap.zig) — Built-in Language Server (`zest lsp`) and Debug Adapter (`zest dap`)
- [src/zest_vet.zig](src/zest_vet.zig) & [src/zest_pprof_tool.zig](src/zest_pprof_tool.zig) — Static analyser (`zest vet`) and profiling tools (`zest tool pprof`/`nm`/`objdump`)
- [src/zest_version.zig](src/zest_version.zig) — Dual-version SemVer resolution
- [lib/compiler/translate-c/](lib/compiler/translate-c/) — Idiomatic C translator (`zest translate-c -fidiomatic`)
- [lib/std/zest.zig](lib/std/zest.zig) & [lib/std/zest/](lib/std/zest/) — `std.zest` safe containers, `Arena`, `SlotMap`, `Uring`/`Kqueue`/`Iocp`, `SimIo`, and `pprof`
- [proofs/lean4/](proofs/lean4/) — 115 Lean 4 formal proofs (`0 sorry`) and `zest_verify` receipts
- [docs/](docs/README.md) — Full documentation

---

## Roadmap (0.5)

- **`libc` written in Zest:** Standalone static `libc` (`libm`, `string`, `stdlib`, `stdio`) written in `.zest` and verified against `libc-test`.
- **Linker rewrite:** Faster cold linking, incremental relinking, and unbounded Mach-O segment layout.
- **Go-grade built-in dev tooling:** Offline terminal `zest doc`, zero-LLVM code coverage (`zest test --cover` + `zest tool cover`), first-class microbenchmarking with `benchstat`, zero-boilerplate `--cpuprofile`/`--memprofile`/`--fiberprofile`, and an async execution tracer.
- **Codegen polish:** Remaining ARM64 `sret` edge cases and constant-trip loop unrolling (`nbody`).

---

## Acknowledgements

Zest stands on the work of many people and projects:

- **Andrew Kelley, the Zig Software Foundation, and the Zig contributors** — for Zig itself, its standard library, its self-hosted compiler architecture, and the Aro C compiler frontend.
- **Rust, Cranelift (`regalloc2`), Go, and MoonBit** — whose work on affine ownership, second-class borrows, structured concurrency, and fast SSA register allocation heavily informed `-fzest` and `ZestSSA`.
- **Ghostty, PDFium, LittleCMS, zlib, libwebp, and libtiff** — real-world codebases used to test and harden Zest's static checker and C translator.
- **Google DeepMind (Gemini)** — AI coding partner throughout the build.

---

## License

Forked from **Zig 0.17.1** (`https://codeberg.org/ziglang/zig.git`). Licensed under the **MIT License** — see [LICENSE](LICENSE).
