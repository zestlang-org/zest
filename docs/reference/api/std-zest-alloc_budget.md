# `std.zest.alloc_budget`

> Source: `lib/std/zest/alloc_budget.zig` &middot; [All API packages](README.md)

## Overview

`std.zest.AllocBudget` — Zero-overhead allocation budget and leak assertions for tests.

Why:
- Hot-path and zero-allocation invariants (`expectZeroAllocs`, `expectMaxPeakBytes`)
  are fragile unless enforced by automated tests. `AllocBudget` wraps any backing
  `std.mem.Allocator` (typically `std.testing.allocator`) with zero heap allocations
  of its own, deterministic OOM cap enforcement, and exact byte/count accounting.

How:
- Stores flat counters and optional caps directly in the struct (no extra indirection).
- Checks `max_allocs`, `max_peak_bytes`, and `max_total_bytes` *before* forwarding
  `alloc`, `resize` (growth), or `remap` (growth) to the backing allocator so denied
  requests never mutate live/total counters and always increment `denied_count`.

Thread-safety:
- `AllocBudget` is **single-threaded / not thread-safe**: counters are plain non-atomic
  `usize` fields for zero hot-path overhead. Use external synchronization if sharing
  an `AllocBudget` across threads.

## Index

- [type AllocBudget](#type-allocbudget)
  - [type AllocBudget.Options](#type-allocbudgetoptions)
  - [func AllocBudget.init](#func-allocbudgetinit)
  - [func AllocBudget.allocator](#func-allocbudgetallocator)
  - [func AllocBudget.reset](#func-allocbudgetreset)
  - [func AllocBudget.expectZeroAllocs](#func-allocbudgetexpectzeroallocs)
  - [func AllocBudget.expectMaxAllocs](#func-allocbudgetexpectmaxallocs)
  - [func AllocBudget.expectMaxPeakBytes](#func-allocbudgetexpectmaxpeakbytes)
  - [func AllocBudget.expectZeroLeaks](#func-allocbudgetexpectzeroleaks)

## Types

### type `AllocBudget`

```zest
pub const AllocBudget = struct
```

Single-threaded allocation budget tracker and deterministic OOM enforcer.

Counter semantics:
- `total_allocated_bytes`: cumulative bytes from `alloc` plus positive `resize`/`remap`
  growth deltas since `init()` or the last `reset()`.
- `denied_count`: requests rejected by `AllocBudget` caps (`max_allocs`,
  `max_peak_bytes`, `max_total_bytes`) only; backing-allocator OOMs are not counted.

`src: lib/std/zest/alloc_budget.zig:31`

#### type `AllocBudget.Options`

```zest
pub const Options = struct
```

Optional hard caps enforced before forwarding to `backing`.

`src: lib/std/zest/alloc_budget.zig:48`

#### func `AllocBudget.init`

```zest
pub fn init(backing: Allocator, opts: Options) AllocBudget
```

Initializes an `AllocBudget` wrapping `backing` with optional hard caps.

`src: lib/std/zest/alloc_budget.zig:62`

#### func `AllocBudget.allocator`

```zest
pub fn allocator(self: *AllocBudget) Allocator
```

Returns a `std.mem.Allocator` interface backed by this budget tracker.
The returned `Allocator` borrows `self` and remains valid while `self` is pinned.

`src: lib/std/zest/alloc_budget.zig:73`

#### func `AllocBudget.reset`

```zest
pub fn reset(self: *AllocBudget) void
```

Resets per-phase counters to zero while preserving `backing`, configured caps,
and currently live allocations (`live_allocs`, `live_bytes`), setting
`peak_bytes = live_bytes` so pre-reset fixtures cannot bypass `max_peak_bytes`
or mask post-reset leaks.

`src: lib/std/zest/alloc_budget.zig:84`

#### func `AllocBudget.expectZeroAllocs`

```zest
pub fn expectZeroAllocs(self: *const AllocBudget) !void
```

Fails with `error.AllocationBudgetExceeded` if any allocations or positive
`resize`/`remap` growth occurred (`alloc_count != 0 or total_allocated_bytes != 0`).

`src: lib/std/zest/alloc_budget.zig:96`

#### func `AllocBudget.expectMaxAllocs`

```zest
pub fn expectMaxAllocs(self: *const AllocBudget, max: usize) !void
```

Fails with `error.AllocationBudgetExceeded` if `alloc_count > max`.

`src: lib/std/zest/alloc_budget.zig:103`

#### func `AllocBudget.expectMaxPeakBytes`

```zest
pub fn expectMaxPeakBytes(self: *const AllocBudget, max: usize) !void
```

Fails with `error.AllocationBudgetExceeded` if `peak_bytes > max`.

`src: lib/std/zest/alloc_budget.zig:108`

#### func `AllocBudget.expectZeroLeaks`

```zest
pub fn expectZeroLeaks(self: *const AllocBudget) !void
```

Fails with `error.MemoryLeakDetected` if any live allocations or bytes remain.

`src: lib/std/zest/alloc_budget.zig:113`

