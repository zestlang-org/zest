# Zest vs Blood vs GCC vs Rust Benchmark Suite

Reproducible, bit-exact runtime and clean build-speed comparison across:

- **Zest 0.4** (zero-LLVM self-hosted SSA compiler):
  - **Safe**: Core `.zest` (`-fzest` borrow-checked, bounds-checked, overflow-checked, `-OReleaseSafe`), using `std.zest.Box(TreeNode)` for `binarytrees`
  - **Fast / Raw**: `-OReleaseFast` (and 16-byte raw `?*Node` via `std.heap.c_allocator` for `binarytrees`, matching C & Blood 1-to-1)
- **Blood 0.1.0** (`first_gen` self-hosted compiler from [`github.com/jkindrix/blood`](https://github.com/jkindrix/blood), `main @ 3ceccbd2`):
  - **Safe**: idiomatic `Vec<T>` generational references (`blood/bench_suite.blood`)
  - **Raw**: `@unsafe` raw pointer indexing (`blood/bench_suite_raw.blood`), matching the style of Blood's own CLBG benchmarks
- **GCC 15.2** (`-O3 -march=native`, raw C)
- **Rust 1.99** (`rustc -C opt-level=3 -C target-cpu=native`):
  - **Safe**: idiomatic bounds-checked slices and `Box<Tree>`
  - **Raw**: `unsafe` unchecked indexing / raw pointers and 16-byte `Node` via `std::alloc`

## Suites

1. **Zest 8-Kernel CPU Suite** (single rolled-up executable per language/mode; 1 warmup + 5 timed runs, median ms; all 8 64-bit checksums verified bit-exact):
   - `dot_f64`, `saxpy_f32`, `matmul_f64`, `mandelbrot` (zero-array control), `crc32_stream`, `fnv1a_json_scan`, `quicksort_u64`, `sha256_bench`
2. **Blood's 4 CLBG Benchmarks** (upstream sources from [`github.com/jkindrix/blood/tree/main/benchmarks/clbg`](https://github.com/jkindrix/blood/tree/main/benchmarks/clbg)):
   - `nbody` (`50,000,000` iterations)
   - `spectralnorm` (`N = 5500`)
   - `fannkuchredux` (`N = 12`)
   - `binarytrees` (`N = 21`, per-node heap allocation/free — no arena cheat)

## Unified Zest Multi-Bench

`zest/multi_bench.zig` rolls all 12 benchmarks (both suites) into a single executable:

```bash
zest build-exe -lc -OReleaseSafe zest/multi_bench.zig -femit-bin=zest_multi_safe
./zest_multi_safe --suite=all --bt=safe   # Core .zest -fzest safe (incl. std.zest.Box binarytrees)

zest build-exe -lc -OReleaseFast zest/multi_bench.zig -femit-bin=zest_multi_fast
./zest_multi_fast --suite=all --bt=raw    # Fast/raw (16B c_allocator nodes matching C & Blood)
```

## Reproducing All Measurements (Pure Zest — Zero Python)

```bash
zest build-exe -OReleaseFast benchmarks/blood_comparison/run_benchmarks.zig -femit-bin=run_benchmarks
./run_benchmarks \
  --zest /path/to/zest \
  --blood-bin /path/to/blood/src/selfhost/build/first_gen \
  --blood-repo /path/to/blood
```

## Transparency & Fairness Notes

- **Zero algorithmic shortcuts**: every language runs the exact same algorithm, iteration count, and data layout, with verified matching checksums/outputs.
- **No arena cheat on `binarytrees`**: C uses `malloc(16)/free`, Blood uses `alloc(16)/free`, Rust Raw uses `std::alloc::alloc(16)/dealloc`, Zest Raw uses `c_allocator.create(Node)/destroy` (16B/node), Zest Safe uses `std.zest.Box(TreeNode)` with `c_allocator` (32B/node), and Rust Safe uses Blood's unmodified `rust/binarytrees.rs` (`Box<Tree>`).
- **Minimal 5-line `usize` fix on `blood/fannkuchredux.blood`**: Blood's upstream `fannkuchredux.blood` fails typechecking on `first_gen` (`Blood 0.1.0`) because `i`/`k`/`r` are inferred as `i32` instead of `usize` for array indexing. `blood/fannkuchredux.blood` adds explicit `usize` annotations without changing the algorithm.
- **Source repositories**:
  - Zest benchmark sources: [`github.com/zestlang-org/zest/tree/main/benchmarks/blood_comparison`](https://github.com/zestlang-org/zest/tree/main/benchmarks/blood_comparison)
  - Blood compiler & upstream CLBG sources: [`github.com/jkindrix/blood`](https://github.com/jkindrix/blood) (`main @ 3ceccbd2`)
