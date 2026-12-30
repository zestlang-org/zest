# `std.zest.sim_io`

> Source: `lib/std/zest/sim_io.zig` &middot; [All API packages](README.md)

## Overview

Single-threaded deterministic cooperative-fiber `std.Io` simulation runtime.

Why: Because every concurrency primitive in Zig 0.17 and Zest (`Future`, `TaskGroup`,
`Channel`, `AsyncMutex`, `selectFirst`, `Io.Mutex`, `Io.Condition`, `Io.Event`,
`Io.Queue`, `Io.Select`, `sleep`, `now`, `random`) flows through the `std.Io` capability,
replacing the runtime with a deterministic single-threaded fiber scheduler unlocks
bit-for-bit reproducible concurrency testing, instant virtual time travel, and seeded
interleaving exploration with zero OS threads and zero real sleeps.

How:
- Embeds the root fiber directly in `SimIo` (infallible `init`, zero allocations until
  the first task or timer is used) and spawns child fibers onto 16-byte-aligned stacks
  allocated from `gpa` and recycled via an O(1) free list.
- Uses Zig 0.17's `std.Io.fiber.contextSwitch` (supporting x86_64, aarch64, and riscv64)
  with exact ABI stack alignment at fiber entry and deferred reaping of finished group
  fibers on the next resumed fiber's stack.
- Maintains flat, cache-friendly scheduler structures (contiguous ready queue, indexed
  binary min-heap for O(log n) timer insert/pop/cancel, and intrusive doubly-linked
  futex wait queues keyed by address) with capacity pre-reserved at spawn time so hot-path
  yields, wakes, and cancellations never allocate or fail with OOM.
- Advances virtual time instantaneously to the earliest pending timer whenever no fiber
  is runnable, and detects deadlocks immediately when all fibers are blocked with no
  pending timers.

## Index

- [type SimIo](#type-simio)
  - [type SimIo.ScheduleStrategy](#type-simioschedulestrategy)
  - [type SimIo.Options](#type-simiooptions)
  - [type SimIo.Stats](#type-simiostats)
  - [func SimIo.init](#func-simioinit)
  - [func SimIo.deinit](#func-simiodeinit)
  - [func SimIo.io](#func-simioio)
  - [func SimIo.nowNs](#func-simionowns)
  - [func SimIo.traceHash](#func-simiotracehash)
  - [func SimIo.stats](#func-simiostats)

## Types

### type `SimIo`

```zest
pub const SimIo = struct
```

Single-threaded deterministic cooperative-fiber `std.Io` runtime.

Ownership & Pinning:
- `SimIo` is an affine heap owner: always pair `SimIo.init(gpa, opts)` with `defer sim.deinit();`.
- `SimIo.init` does not store self-referential pointers, so the returned struct may be moved
  freely until `sim.io()` is called. Once `sim.io()` is handed out, `sim` must stay at a
  stable address until `sim.deinit()` (after all tasks using `io` have finished).

`src: lib/std/zest/sim_io.zig:42`

#### type `SimIo.ScheduleStrategy`

```zest
pub const ScheduleStrategy = enum
```

Scheduling policy used to pick the next runnable fiber from the ready queue.

`src: lib/std/zest/sim_io.zig:44`

#### type `SimIo.Options`

```zest
pub const Options = struct
```

Configuration options for a `SimIo` simulation instance.

`src: lib/std/zest/sim_io.zig:54`

#### type `SimIo.Stats`

```zest
pub const Stats = struct
```

Runtime observability counters collected during a simulation run.

`src: lib/std/zest/sim_io.zig:82`

#### func `SimIo.init`

```zest
pub fn init(gpa: Allocator, options: Options) SimIo
```

Initializes a deterministic simulation runtime with zero upfront heap allocations.

Why: Returning `SimIo` infallibly by value matches `std.Io.Threaded.init` and lets
callers write `var sim = SimIo.init(gpa, .{ .seed = 42 }); defer sim.deinit();`
without error-handling boilerplate before handing out `sim.io()`.

`src: lib/std/zest/sim_io.zig:400`

#### func `SimIo.deinit`

```zest
pub fn deinit(self: *SimIo) void
```

Releases all recycled fiber stacks and scheduler tables.

Asserts that all spawned tasks have completed/been joined (`live_fibers == 0`) and
that `deinit` is invoked on the root fiber.

`src: lib/std/zest/sim_io.zig:433`

#### func `SimIo.io`

```zest
pub fn io(self: *SimIo) Io
```

Returns the `std.Io` capability backed by this simulation runtime.

`src: lib/std/zest/sim_io.zig:452`

#### func `SimIo.nowNs`

```zest
pub fn nowNs(self: *const SimIo) i96
```

Returns the current virtual clock timestamp in nanoseconds.

`src: lib/std/zest/sim_io.zig:461`

#### func `SimIo.traceHash`

```zest
pub fn traceHash(self: *const SimIo) u64
```

Returns the rolling 64-bit deterministic execution digest accumulated so far.

Why: Enables O(1), zero-allocation determinism verification and replay auditing
across chaos seeds. Two runs with identical `seed` and workload produce bit-for-bit
identical digests; distinct interleavings or timer jitters produce distinct digests.

`src: lib/std/zest/sim_io.zig:470`

#### func `SimIo.stats`

```zest
pub fn stats(self: *const SimIo) Stats
```

Returns a snapshot of simulation statistics including the current virtual clock
and rolling execution `trace_hash`.

`src: lib/std/zest/sim_io.zig:476`

