# `std.zest.uring_kernel`

> Source: `lib/std/zest/uring_kernel.zig` &middot; [All API packages](README.md)

## Overview

Audited Linux `io_uring` M:N micro-kernel for `std.zest.Uring`.

Why: Isolates ONLY the irreducible unsafe primitives required for an M:N
fiber runtime on Linux — `contextSwitch` trampolines, page-backed `mmap`
fiber stack slabs, raw `io_uring` SQ/CQ ring operations, per-worker
`IORING_REGISTER_PBUF_RING` buffers, and lock-free work-stealing atomics —
while delegating all pure scheduler state machines, generational `FiberId`
handles, `IoReadyFifo` policy, `FutexBucketState`, `StackClass` selection,
and `ProvidedPacketHandle` accounting to the `-fzest`-verified Core `.zest`
module `uring_sched.zest`.

Key safety & performance invariants:
- Out-of-band `FiberSlot` chunks: all fiber headers and freelist links live
  in stable 1024-slot chunks, NEVER inside fiber stack memory. Page 0 of
  every fiber stack stays untouched (0 RSS) unless real stack depth reaches it.
- Value-copied `SwitchAction`: stored directly on `Worker` and copied by
  value after `contextSwitch`, eliminating outgoing-stack UAFs by construction.
- Generational `FiberId` (`index: u20`, `gen: u12`) in work-stealing deques
  (4B vs 8B `*Fiber`) and `io_uring` `user_data` (rejecting stale cross-thread
  cancellations via generation check).
- Full `.seq_cst` Dekker parking protocol, `scheduleBatch(caller_busy)`,
  `threadEntry` `active_workers` happens-before gate, and `ring_enabled`
  shutdown synchronization.

## Index

- [Submodules](#submodules)
- [type OsMutex](#type-osmutex)
  - [const OsMutex.init](#const-osmutexinit)
  - [func OsMutex.lock](#func-osmutexlock)
  - [func OsMutex.unlock](#func-osmutexunlock)
- [type FiberSlot](#type-fiberslot)
  - [func FiberSlot.stackTop](#func-fiberslotstacktop)
  - [func FiberSlot.resultPtr](#func-fiberslotresultptr)
- [type FiberSlab](#type-fiberslab)
  - [func FiberSlab.init](#func-fiberslabinit)
  - [func FiberSlab.deinit](#func-fiberslabdeinit)
  - [func FiberSlab.slotPtr](#func-fiberslabslotptr)
- [type PbufRing](#type-pbufring)
  - [func PbufRing.init](#func-pbufringinit)
  - [func PbufRing.deinit](#func-pbufringdeinit)
  - [func PbufRing.sliceFor](#func-pbufringslicefor)
  - [func PbufRing.replenishLocal](#func-pbufringreplenishlocal)
  - [func PbufRing.drainReturns](#func-pbufringdrainreturns)
- [type TaskHeader](#type-taskheader)
  - [type TaskHeader.Kind](#type-taskheaderkind)
- [type Worker](#type-worker)
  - [var Worker.tls_self](#var-workertls_self)
  - [func Worker.current](#func-workercurrent)
  - [func Worker.pushLocal](#func-workerpushlocal)
  - [func Worker.popLocal](#func-workerpoplocal)
  - [func Worker.enqueue](#func-workerenqueue)
  - [func Worker.enqueuePair](#func-workerenqueuepair)
  - [func Worker.hasPendingKernelWork](#func-workerhaspendingkernelwork)
  - [func Worker.submitCold](#func-workersubmitcold)
  - [func Worker.enterFlushEvents](#func-workerenterflushevents)
- [type KernelOptions](#type-kerneloptions)
- [type KernelStats](#type-kernelstats)
- [type Kernel](#type-kernel)
  - [const Kernel.uninit](#const-kerneluninit)
  - [func Kernel.allocator](#func-kernelallocator)
  - [func Kernel.init](#func-kernelinit)
  - [func Kernel.deinit](#func-kerneldeinit)
  - [func Kernel.stats](#func-kernelstats)
  - [func Kernel.destroyFiber](#func-kerneldestroyfiber)
  - [func Kernel.spawnFuture](#func-kernelspawnfuture)
  - [func Kernel.spawnVoidTask](#func-kernelspawnvoidtask)
  - [func Kernel.awaitFuture](#func-kernelawaitfuture)
  - [func Kernel.cancelFuture](#func-kernelcancelfuture)
  - [func Kernel.yieldSwitch](#func-kernelyieldswitch)
  - [func Kernel.yieldSwitchFrom](#func-kernelyieldswitchfrom)
  - [func Kernel.schedule](#func-kernelschedule)
  - [func Kernel.releasePbufLease](#func-kernelreleasepbuflease)
  - [func Kernel.changeCancelAwaiting](#func-kernelchangecancelawaiting)
  - [func Kernel.checkCancel](#func-kernelcheckcancel)
  - [func Kernel.recancel](#func-kernelrecancel)
  - [func Kernel.swapCancelProtection](#func-kernelswapcancelprotection)
  - [func Kernel.requestCancel](#func-kernelrequestcancel)
  - [type Kernel.CancelRegion](#type-kernelcancelregion)
    - [func CancelRegion.init](#func-cancelregioninit)
    - [func CancelRegion.initWithWorker](#func-cancelregioninitwithworker)
    - [func CancelRegion.deinit](#func-cancelregiondeinit)
    - [func CancelRegion.awaitTarget](#func-cancelregionawaittarget)
    - [func CancelRegion.awaitIoUring](#func-cancelregionawaitiouring)
    - [func CancelRegion.errno](#func-cancelregionerrno)
  - [func Kernel.futexWait](#func-kernelfutexwait)
  - [func Kernel.futexWaitUncancelable](#func-kernelfutexwaituncancelable)
  - [func Kernel.futexWake](#func-kernelfutexwake)
  - [func Kernel.closeAsync](#func-kernelcloseasync)
  - [func Kernel.closeSync](#func-kernelclosesync)
  - [type Kernel.RawProvidedRecv](#type-kernelrawprovidedrecv)
  - [type Kernel.RecvStreamEntry](#type-kernelrecvstreamentry)
  - [type Kernel.RecvStream](#type-kernelrecvstream)
    - [func RecvStream.init](#func-recvstreaminit)
    - [func RecvStream.nextRaw](#func-recvstreamnextraw)
    - [func RecvStream.deinit](#func-recvstreamdeinit)
  - [func Kernel.recvProvidedRaw](#func-kernelrecvprovidedraw)
  - [func Kernel.sendSingle](#func-kernelsendsingle)
  - [func Kernel.recvSingle](#func-kernelrecvsingle)
  - [func Kernel.sleep](#func-kernelsleep)
  - [func Kernel.nowClock](#func-kernelnowclock)

## Submodules

| Name | Package | Summary |
| --- | --- | --- |
| `sched` | [`std.zest.uring_sched`](std-zest-uring_sched.md) | — |

## Types

### type `OsMutex`

```zest
pub const OsMutex = struct
```

Compact adaptive-spin + Linux futex mutex safe to acquire from both fiber
contexts and `worker.idle_context`.

`src: lib/std/zest/uring_kernel.zig:69`

#### const `OsMutex.init`

```zest
pub const init: OsMutex = .{ .state = .init(0) }
```

`src: lib/std/zest/uring_kernel.zig:72`

#### func `OsMutex.lock`

```zest
pub fn lock(m: *OsMutex) void
```

`src: lib/std/zest/uring_kernel.zig:74`

#### func `OsMutex.unlock`

```zest
pub fn unlock(m: *OsMutex) void
```

`src: lib/std/zest/uring_kernel.zig:92`

### type `FiberSlot`

```zest
pub const FiberSlot = struct
```

Out-of-band fiber slot stored in stable 1024-entry chunks (NEVER inside
fiber stack pages, keeping Page 0 of every stack completely untouched).

`src: lib/std/zest/uring_kernel.zig:114`

#### func `FiberSlot.stackTop`

```zest
pub inline fn stackTop(self: *const FiberSlot) usize
```

Returns the exclusive upper byte address (`base + size`) of this fiber's
usable stack.

`src: lib/std/zest/uring_kernel.zig:133`

#### func `FiberSlot.resultPtr`

```zest
pub inline fn resultPtr(self: *const FiberSlot, result_len: usize, result_align: Alignment) [*]u8
```

Computes the aligned result buffer pointer near `stackTop()` for future
tasks so `await()` locates the result without extra per-slot pointers.

`src: lib/std/zest/uring_kernel.zig:139`

### type `FiberSlab`

```zest
pub const FiberSlab = struct
```

Two-level lock-free-readable `FiberSlot` table and page-backed `mmap` stack
slab pool partitioned by `sched.StackClass`.

Why: `chunks` pointers are written once with `.release` and never moved, so
any worker can resolve `slotPtr(idx)` in 2 loads with zero locks and zero
pointer invalidation while concurrent workers grow the slab.

`src: lib/std/zest/uring_kernel.zig:151`

#### func `FiberSlab.init`

```zest
pub fn init(self: *FiberSlab, alloc: Allocator, guard_pages: bool) !void
```

`src: lib/std/zest/uring_kernel.zig:166`

#### func `FiberSlab.deinit`

```zest
pub fn deinit(self: *FiberSlab, alloc: Allocator) void
```

`src: lib/std/zest/uring_kernel.zig:178`

#### func `FiberSlab.slotPtr`

```zest
pub inline fn slotPtr(self: *const FiberSlab, idx: u32) *FiberSlot
```

`src: lib/std/zest/uring_kernel.zig:193`

### type `PbufRing`

```zest
pub const PbufRing = struct
```

Per-worker `IORING_REGISTER_PBUF_RING` (`64 x 4096 B = 256 KiB`) supporting
Linux 6.12+ incremental consumption (`{ .inc = true }`), 5.19–6.11 whole-buffer
mode (`{ .inc = false }`), and pre-5.19 / disabled fallback (`fallback_recv`).

Cross-worker safety: `lease_state[bid]` atomically packs `{ leases: u16, sealed: u1 }`,
and cross-worker `release()` sets bit `bid` in `return_mask` (`u64`) locklessly so
only the owning worker ever touches `br.tail`.

`src: lib/std/zest/uring_kernel.zig:357`

#### func `PbufRing.init`

```zest
pub fn init(self: *PbufRing, ring_fd: fd_t, enable: bool, force_non_inc: bool) void
```

`src: lib/std/zest/uring_kernel.zig:372`

#### func `PbufRing.deinit`

```zest
pub fn deinit(self: *PbufRing, ring_fd: fd_t) void
```

`src: lib/std/zest/uring_kernel.zig:452`

#### func `PbufRing.sliceFor`

```zest
pub inline fn sliceFor(self: *const PbufRing, bid: u16, offset: u16, len: u16) []const u8
```

`src: lib/std/zest/uring_kernel.zig:466`

#### func `PbufRing.replenishLocal`

```zest
pub inline fn replenishLocal(self: *PbufRing, bid: u16) void
```

Replenishes a single buffer `bid` back into this worker's `io_uring_buf_ring`.
MUST ONLY be called on the worker thread that owns `self`.

`src: lib/std/zest/uring_kernel.zig:474`

#### func `PbufRing.drainReturns`

```zest
pub inline fn drainReturns(self: *PbufRing) u16
```

Drains any cross-worker returned buffers from `return_mask` back into `br`
in a single batched `buf_ring_advance`. Zero atomics when `return_mask == 0`.

`src: lib/std/zest/uring_kernel.zig:485`

### type `TaskHeader`

```zest
pub const TaskHeader = struct
```

Task entry header placed directly below the arguments/context at the top of
a fiber's usable stack (leaving Page 0 completely untouched).

`src: lib/std/zest/uring_kernel.zig:514`

#### type `TaskHeader.Kind`

```zest
pub const Kind = enum(u8)
```

`src: lib/std/zest/uring_kernel.zig:515`

### type `Worker`

```zest
pub const Worker = struct
```

Per-OS-thread worker structure (cache-line-aligned to eliminate false sharing).

`src: lib/std/zest/uring_kernel.zig:532`

#### var `Worker.tls_self`

```zest
pub threadlocal var tls_self: ?*Worker = null
```

`src: lib/std/zest/uring_kernel.zig:572`

#### func `Worker.current`

```zest
pub noinline fn current() *Worker
```

`noinline` prevents the compiler from caching TLS across `contextSwitch`
when a fiber migrates between OS worker threads!

`src: lib/std/zest/uring_kernel.zig:576`

#### func `Worker.pushLocal`

```zest
pub fn pushLocal(self: *Worker, kernel: *Kernel, id: sched.FiberId) void
```

`src: lib/std/zest/uring_kernel.zig:580`

#### func `Worker.popLocal`

```zest
pub fn popLocal(self: *Worker) ?sched.FiberId
```

`src: lib/std/zest/uring_kernel.zig:623`

#### func `Worker.enqueue`

```zest
pub fn enqueue(self: *Worker) *linux.io_uring_sqe
```

`src: lib/std/zest/uring_kernel.zig:681`

#### func `Worker.enqueuePair`

```zest
pub fn enqueuePair(self: *Worker) [2]*linux.io_uring_sqe
```

`src: lib/std/zest/uring_kernel.zig:688`

#### func `Worker.hasPendingKernelWork`

```zest
pub inline fn hasPendingKernelWork(self: *Worker) bool
```

`src: lib/std/zest/uring_kernel.zig:704`

#### func `Worker.submitCold`

```zest
pub noinline fn submitCold(self: *Worker) void
```

Kept `noinline` so `io_uring.submit()`'s error/syscall frame never bloats
hot fiber frames (`yieldSwitch`, `netRecvProvided`, `netSend`) across the
4 KiB page boundary!

`src: lib/std/zest/uring_kernel.zig:712`

#### func `Worker.enterFlushEvents`

```zest
pub noinline fn enterFlushEvents(self: *Worker, to_submit: u32) void
```

Single-syscall non-blocking flush for `COOP_TASKRUN` / `CQ_OVERFLOW`
combining pending SQ submission with `IORING_ENTER_GETEVENTS`.

`src: lib/std/zest/uring_kernel.zig:721`

### type `KernelOptions`

```zest
pub const KernelOptions = struct
```

Configuration passed into `Kernel.init`.

`src: lib/std/zest/uring_kernel.zig:731`

### type `KernelStats`

```zest
pub const KernelStats = struct
```

Runtime observability snapshot.

`src: lib/std/zest/uring_kernel.zig:743`

### type `Kernel`

```zest
pub const Kernel = struct
```

Core M:N `io_uring` micro-kernel state.

`src: lib/std/zest/uring_kernel.zig:755`

#### const `Kernel.uninit`

```zest
pub const uninit: Kernel = .{
        .backing_allocator_needs_mutex = true,
        .backing_allocator_mutex = .init,
        .backing_allocator = std.heap.page_allocator,
        .default_stack_class = .xl_64k,
        .log2_ring_entries = 8,
        .enable_pbuf_ring = true,
        .force_non_incremental_pbuf = false,
        .slab = .{},
        .workers = &.{},
        .idle_stack_alloc = &.{},
        .reserved_workers = .init(0),
        .active_workers = .init(0),
        .parked_threads = .init(0),
        .global_ready_mutex = .init,
        .global_ready_head = sched.none_index,
        .global_ready_tail = sched.none_index,
        .global_ready_count = .init(0),
        .group_futexes = @splat(.{}),
        .futex_buckets = @splat(.{}),
        .active_fibers = .init(0),
        .total_spawns = .init(0),
        .next_multishot_worker = .init(0),
        .prev_tls_self = null,
    }
```

Fully defined, zero-initialized placeholder for Core `.zest` `Uring.uninit`.

`src: lib/std/zest/uring_kernel.zig:787`

#### func `Kernel.allocator`

```zest
pub fn allocator(self: *Kernel) Allocator
```

`src: lib/std/zest/uring_kernel.zig:813`

#### func `Kernel.init`

```zest
pub fn init(self: *Kernel, backing_allocator: Allocator, options: KernelOptions) !void
```

`src: lib/std/zest/uring_kernel.zig:896`

#### func `Kernel.deinit`

```zest
pub fn deinit(self: *Kernel) void
```

`src: lib/std/zest/uring_kernel.zig:1012`

#### func `Kernel.stats`

```zest
pub fn stats(self: *const Kernel) KernelStats
```

`src: lib/std/zest/uring_kernel.zig:1054`

#### func `Kernel.destroyFiber`

```zest
pub fn destroyFiber(self: *Kernel, worker: *Worker, id: sched.FiberId) void
```

`src: lib/std/zest/uring_kernel.zig:1102`

#### func `Kernel.spawnFuture`

```zest
pub fn spawnFuture(
        self: *Kernel,
        requested_class: sched.StackClass,
        result_len: usize,
        result_align: Alignment,
        ctx_bytes: []const u8,
        ctx_align: Alignment,
        start: *const fn (context: *const anyopaque, result: *anyopaque) void,
    ) error{OutOfMemory}!sched.FiberId
```

Spawns a future task onto a fiber stack of `class` (automatically
promoting `class` if `result_len + ctx_bytes.len` requires a larger class).

`src: lib/std/zest/uring_kernel.zig:1140`

#### func `Kernel.spawnVoidTask`

```zest
pub fn spawnVoidTask(
        self: *Kernel,
        requested_class: sched.StackClass,
        kind: TaskHeader.Kind,
        group_ptr: ?*Io.Group,
        ctx_bytes: []const u8,
        ctx_align: Alignment,
        start: *const fn (context: *const anyopaque) void,
    ) error{OutOfMemory}!sched.FiberId
```

Spawns a group or detached task onto a fiber stack of `class` (zero
result-buffer reservation, maximizing free bytes on top Page 1!).

`src: lib/std/zest/uring_kernel.zig:1193`

#### func `Kernel.awaitFuture`

```zest
pub fn awaitFuture(self: *Kernel, id: sched.FiberId, result_buf: []u8, result_align: Alignment) void
```

`src: lib/std/zest/uring_kernel.zig:1246`

#### func `Kernel.cancelFuture`

```zest
pub fn cancelFuture(self: *Kernel, id: sched.FiberId, result_buf: []u8, result_align: Alignment) void
```

`src: lib/std/zest/uring_kernel.zig:1259`

#### func `Kernel.yieldSwitch`

```zest
pub inline fn yieldSwitch(self: *Kernel, maybe_direct: ?sched.FiberId, kind: sched.SwitchAction.Kind) void
```

`src: lib/std/zest/uring_kernel.zig:1348`

#### func `Kernel.yieldSwitchFrom`

```zest
pub fn yieldSwitchFrom(self: *Kernel, worker: *Worker, maybe_direct: ?sched.FiberId, kind: sched.SwitchAction.Kind) void
```

`src: lib/std/zest/uring_kernel.zig:1352`

#### func `Kernel.schedule`

```zest
pub fn schedule(self: *Kernel, worker: *Worker, head: sched.FiberId, tail: sched.FiberId) bool
```

`src: lib/std/zest/uring_kernel.zig:1731`

#### func `Kernel.releasePbufLease`

```zest
pub fn releasePbufLease(self: *Kernel, owner_worker_idx: u16, bid: u16) void
```

Releases a `PBUF_RING` buffer lease; fast-paths local return with a single
atomic RMW on `lease_state[bid]` and uses `return_mask` bitmask for
cross-worker frees.

`src: lib/std/zest/uring_kernel.zig:2021`

#### func `Kernel.changeCancelAwaiting`

```zest
pub fn changeCancelAwaiting(slot: *FiberSlot, old_aw: u31, new_aw: u31) bool
```

`src: lib/std/zest/uring_kernel.zig:2175`

#### func `Kernel.checkCancel`

```zest
pub fn checkCancel(self: *Kernel) Io.Cancelable!void
```

`src: lib/std/zest/uring_kernel.zig:2182`

#### func `Kernel.recancel`

```zest
pub fn recancel(self: *Kernel) void
```

`src: lib/std/zest/uring_kernel.zig:2197`

#### func `Kernel.swapCancelProtection`

```zest
pub fn swapCancelProtection(self: *Kernel, new: Io.CancelProtection) Io.CancelProtection
```

`src: lib/std/zest/uring_kernel.zig:2202`

#### func `Kernel.requestCancel`

```zest
pub fn requestCancel(self: *Kernel, target_id: sched.FiberId) void
```

`src: lib/std/zest/uring_kernel.zig:2209`

#### type `Kernel.CancelRegion`

```zest
pub const CancelRegion = struct
```

`src: lib/std/zest/uring_kernel.zig:2319`

##### func `CancelRegion.init`

```zest
pub fn init(kernel: *Kernel) CancelRegion
```

`src: lib/std/zest/uring_kernel.zig:2326`

##### func `CancelRegion.initWithWorker`

```zest
pub inline fn initWithWorker(kernel: *Kernel, worker: *Worker) CancelRegion
```

`src: lib/std/zest/uring_kernel.zig:2330`

##### func `CancelRegion.deinit`

```zest
pub fn deinit(self: *CancelRegion) void
```

`src: lib/std/zest/uring_kernel.zig:2342`

##### func `CancelRegion.awaitTarget`

```zest
pub fn awaitTarget(self: *CancelRegion, target: u31) Io.Cancelable!void
```

`src: lib/std/zest/uring_kernel.zig:2350`

##### func `CancelRegion.awaitIoUring`

```zest
pub fn awaitIoUring(self: *CancelRegion) Io.Cancelable!*Worker
```

`src: lib/std/zest/uring_kernel.zig:2368`

##### func `CancelRegion.errno`

```zest
pub inline fn errno(self: *const CancelRegion) linux.E
```

`src: lib/std/zest/uring_kernel.zig:2374`

#### func `Kernel.futexWait`

```zest
pub fn futexWait(self: *Kernel, ptr: *const u32, expected: u32, timeout: Io.Timeout) Io.Cancelable!void
```

`src: lib/std/zest/uring_kernel.zig:2424`

#### func `Kernel.futexWaitUncancelable`

```zest
pub fn futexWaitUncancelable(self: *Kernel, ptr: *const u32, expected: u32) void
```

`src: lib/std/zest/uring_kernel.zig:2439`

#### func `Kernel.futexWake`

```zest
pub fn futexWake(self: *Kernel, ptr: *const u32, max_waiters: u32) void
```

`src: lib/std/zest/uring_kernel.zig:2530`

#### func `Kernel.closeAsync`

```zest
pub fn closeAsync(self: *Kernel, fd: fd_t) void
```

`src: lib/std/zest/uring_kernel.zig:2837`

#### func `Kernel.closeSync`

```zest
pub fn closeSync(self: *Kernel, fd: fd_t) void
```

`src: lib/std/zest/uring_kernel.zig:2858`

#### type `Kernel.RawProvidedRecv`

```zest
pub const RawProvidedRecv = struct
```

`src: lib/std/zest/uring_kernel.zig:2880`

#### type `Kernel.RecvStreamEntry`

```zest
pub const RecvStreamEntry = struct
```

Compact 12-byte completion entry buffered inside `RecvStream` when a
persistent `IORING_RECV_MULTISHOT` CQE arrives.

`src: lib/std/zest/uring_kernel.zig:2888`

#### type `Kernel.RecvStream`

```zest
pub const RecvStream = struct
```

Persistent `IORING_RECV_MULTISHOT` receive stream backed by a worker's
`IORING_REGISTER_PBUF_RING`.

Why: Eliminates per-request `IORING_OP_RECV` SQE submission, `CancelRegion`
atomic churn, and kernel poll re-arming by keeping a single multishot RECV
armed across the lifetime of a socket connection until `!IORING_CQE_F_MORE`.
Compact 64-byte layout fits in a single cache line and keeps 8 KiB
connection fiber stacks strictly within 1 OS page (4 KiB RSS).

Pinning invariant: Once `nextRaw()` arms the multishot SQE, `RecvStream`
MUST stay at a stable memory address until `deinit()` returns (which
cancels any armed SQE and waits for the terminal `!IORING_CQE_F_MORE` CQE).

`src: lib/std/zest/uring_kernel.zig:2956`

##### func `RecvStream.init`

```zest
pub fn init(kernel: *Kernel, fd: fd_t) RecvStream
```

`src: lib/std/zest/uring_kernel.zig:2984`

##### func `RecvStream.nextRaw`

```zest
pub fn nextRaw(self: *RecvStream) !?RawProvidedRecv
```

Receives the next packet from the persistent multishot stream (zero
SQE submission while armed!), returning `null` on clean peer EOF.
Gracefully falls back to one-shot `recvProvidedRaw` if `PBUF_RING`
or `IORING_RECV_MULTISHOT` is unavailable.

`src: lib/std/zest/uring_kernel.zig:3109`

##### func `RecvStream.deinit`

```zest
pub fn deinit(self: *RecvStream) void
```

Cancels any still-armed multishot SQE, waits for the terminal
`!IORING_CQE_F_MORE` CQE so `self` is never UAF'd, and releases any
unread `PBUF_RING` leases.

`src: lib/std/zest/uring_kernel.zig:3188`

#### func `Kernel.recvProvidedRaw`

```zest
pub fn recvProvidedRaw(self: *Kernel, fd: fd_t) !RawProvidedRecv
```

Performs a zero-copy `PBUF_RING` `RECV` on `fd`. Returns a live
`ProvidedPacketHandle` + slice (or `.empty` on EOF). Automatically falls
back cleanly to a regular `RECV` when `PBUF_RING` is unavailable or
momentarily exhausted (`ENOBUFS` after draining returns).

`src: lib/std/zest/uring_kernel.zig:3404`

#### func `Kernel.sendSingle`

```zest
pub fn sendSingle(self: *Kernel, fd: fd_t, bytes: []const u8) !usize
```

`src: lib/std/zest/uring_kernel.zig:3539`

#### func `Kernel.recvSingle`

```zest
pub fn recvSingle(self: *Kernel, fd: fd_t, buf: []u8) !usize
```

`src: lib/std/zest/uring_kernel.zig:3603`

#### func `Kernel.sleep`

```zest
pub fn sleep(self: *Kernel, timeout: Io.Timeout) Io.Cancelable!void
```

`src: lib/std/zest/uring_kernel.zig:3641`

#### func `Kernel.nowClock`

```zest
pub fn nowClock(clock: Io.Clock) Io.Timestamp
```

`src: lib/std/zest/uring_kernel.zig:3700`

