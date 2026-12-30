# `std.zest.uring`

> Source: `lib/std/zest/uring.zig` &middot; [All API packages](README.md)

## Overview

Native Zest M:N Linux `io_uring` async runtime (`std.zest.Uring`).

Why: Provides direct, zero-VTable monomorphized async APIs (`spawn`,
`spawnSized`, `spawnBudgeted`, `netRecvProvided`, `netSend`, `sleep`,
`futexWait`/`futexWake`) backed by the `-fzest`-verified Core `.zest`
scheduler (`uring_sched.zest`) and the audited `.zig` micro-kernel
(`uring_kernel.zig`), PLUS a thin `uring.io() std.Io` adapter for seamless
interoperability with `std.zest.{TaskGroup,Future,Channel,AsyncMutex,selectFirst}`
and `std.Io.net`.

How:
- Integrates with ZestSSA's compile-time transitive call-graph stack budget
  analyzer (`StackClass.forBudget`, `StackClass.forStackBudgetResult`,
  `spawnBudgeted`) so tasks run on tight page-backed slabs (8/16/32/64 KiB)
  with out-of-band `FiberSlot` metadata (zero Page-0 writes).
- Exposes zero-copy per-worker `IORING_REGISTER_PBUF_RING` receives via
  `netRecvProvided` -> `ProvidedPacket` (supporting Linux 6.12+ incremental
  consumption, 5.19–6.11 whole-buffer mode, and automatic fallback `RECV`).

## Index

- [Submodules](#submodules)
- [type Uring](#type-uring)
  - [alias Uring.StackClass](#alias-uringstackclass)
  - [alias Uring.FiberId](#alias-uringfiberid)
  - [alias Uring.PbufMode](#alias-uringpbufmode)
  - [alias Uring.InitOptions](#alias-uringinitoptions)
  - [alias Uring.Stats](#alias-uringstats)
  - [type Uring.ProvidedPacket](#type-uringprovidedpacket)
    - [func ProvidedPacket.bytes](#func-providedpacketbytes)
    - [func ProvidedPacket.len](#func-providedpacketlen)
    - [func ProvidedPacket.isEmpty](#func-providedpacketisempty)
    - [func ProvidedPacket.isIncremental](#func-providedpacketisincremental)
    - [func ProvidedPacket.hasMore](#func-providedpackethasmore)
    - [func ProvidedPacket.isReleased](#func-providedpacketisreleased)
    - [func ProvidedPacket.release](#func-providedpacketrelease)
    - [func ProvidedPacket.deinit](#func-providedpacketdeinit)
  - [type Uring.TaskHandle](#type-uringtaskhandle)
    - [const TaskHandle.Result](#const-taskhandleresult)
    - [func TaskHandle.await](#func-taskhandleawait)
    - [func TaskHandle.cancel](#func-taskhandlecancel)
  - [const Uring.uninit](#const-uringuninit)
  - [func Uring.init](#func-uringinit)
  - [func Uring.deinit](#func-uringdeinit)
  - [func Uring.stats](#func-uringstats)
  - [func Uring.io](#func-uringio)
  - [func Uring.spawn](#func-uringspawn)
  - [func Uring.spawnSized](#func-uringspawnsized)
  - [func Uring.spawnBudgeted](#func-uringspawnbudgeted)
  - [func Uring.spawnGroupSized](#func-uringspawngroupsized)
  - [func Uring.spawnDetached](#func-uringspawndetached)
  - [func Uring.yield](#func-uringyield)
  - [func Uring.sleep](#func-uringsleep)
  - [func Uring.now](#func-uringnow)
  - [func Uring.checkCancel](#func-uringcheckcancel)
  - [func Uring.futexWait](#func-uringfutexwait)
  - [func Uring.futexWaitUncancelable](#func-uringfutexwaituncancelable)
  - [func Uring.futexWake](#func-uringfutexwake)
  - [type Uring.RecvStream](#type-uringrecvstream)
    - [func RecvStream.next](#func-recvstreamnext)
    - [func RecvStream.deinit](#func-recvstreamdeinit)
  - [func Uring.netRecvStream](#func-uringnetrecvstream)
  - [func Uring.netRecvProvided](#func-uringnetrecvprovided)
  - [func Uring.netSend](#func-uringnetsend)
  - [func Uring.netSendAll](#func-uringnetsendall)
  - [func Uring.netRead](#func-uringnetread)
  - [func Uring.netWrite](#func-uringnetwrite)
  - [func Uring.netListenIp](#func-uringnetlistenip)
  - [func Uring.netAccept](#func-uringnetaccept)
  - [func Uring.netConnectIp](#func-uringnetconnectip)
  - [func Uring.netShutdown](#func-uringnetshutdown)
  - [func Uring.netClose](#func-uringnetclose)

## Submodules

| Name | Package | Summary |
| --- | --- | --- |
| `sched` | [`std.zest.uring_sched`](std-zest-uring_sched.md) | Core `.zest` scheduler primitives and state machine for `std.zest.Uring`. |
| `kernel_mod` | [`std.zest.uring_kernel`](std-zest-uring_kernel.md) | Audited Linux `io_uring` M:N micro-kernel backing `std.zest.Uring`. |

## Types

### type `Uring`

```zest
pub const Uring = struct
```

Native Zest M:N Linux `io_uring` async runtime.

Pinning invariant: Once `init()` succeeds, `Uring` must stay at a stable
address until `deinit()` returns (worker threads and fibers hold pointers
into `self.kernel`).

`src: lib/std/zest/uring.zig:52`

#### alias `Uring.StackClass`

```zest
pub const StackClass = sched.StackClass
```

Stack size class assigned when spawning a fiber (re-exported from `uring_sched`).

`src: lib/std/zest/uring.zig:54`

#### alias `Uring.FiberId`

```zest
pub const FiberId = sched.FiberId
```

Generational fiber identifier (re-exported from `uring_sched`).

`src: lib/std/zest/uring.zig:56`

#### alias `Uring.PbufMode`

```zest
pub const PbufMode = sched.PbufMode
```

`IORING_REGISTER_PBUF_RING` buffer consumption mode (re-exported from `uring_sched`).

`src: lib/std/zest/uring.zig:58`

#### alias `Uring.InitOptions`

```zest
pub const InitOptions = kernel_mod.KernelOptions
```

Runtime initialization options (re-exported from `uring_kernel`).

`src: lib/std/zest/uring.zig:60`

#### alias `Uring.Stats`

```zest
pub const Stats = kernel_mod.KernelStats
```

Cumulative worker and ring statistics snapshot (re-exported from `uring_kernel`).

`src: lib/std/zest/uring.zig:62`

#### type `Uring.ProvidedPacket`

```zest
pub const ProvidedPacket = struct
```

Zero-copy packet leased from a worker's `IORING_REGISTER_PBUF_RING` (or
owned fallback buffer when `PBUF_RING` is unavailable or momentarily full).

Lifecycle: Every `ProvidedPacket` returned by `netRecvProvided` MUST be
explicitly released via `defer pkt.release();` (or `pkt.deinit()`) before
returning or yielding across slow operations. Double-release and
use-after-release are caught via `sched.ProvidedPacketHandle` assertions.

`src: lib/std/zest/uring.zig:71`

##### func `ProvidedPacket.bytes`

```zest
pub inline fn bytes(self: *const ProvidedPacket) []const u8
```

Returns the received payload bytes (empty slice on EOF).

`src: lib/std/zest/uring.zig:78`

##### func `ProvidedPacket.len`

```zest
pub inline fn len(self: *const ProvidedPacket) usize
```

Returns the payload byte length (`0` indicates EOF).

`src: lib/std/zest/uring.zig:84`

##### func `ProvidedPacket.isEmpty`

```zest
pub inline fn isEmpty(self: *const ProvidedPacket) bool
```

Returns true iff this packet represents EOF (0 bytes received).

`src: lib/std/zest/uring.zig:90`

##### func `ProvidedPacket.isIncremental`

```zest
pub inline fn isIncremental(self: *const ProvidedPacket) bool
```

Returns true iff the underlying ring negotiated Linux 6.12+
incremental buffer consumption (`{ .inc = true }`).

`src: lib/std/zest/uring.zig:97`

##### func `ProvidedPacket.hasMore`

```zest
pub inline fn hasMore(self: *const ProvidedPacket) bool
```

Returns true iff the kernel retained this buffer for additional
incremental receives (`IORING_CQE_F_BUF_MORE`).

`src: lib/std/zest/uring.zig:103`

##### func `ProvidedPacket.isReleased`

```zest
pub inline fn isReleased(self: *const ProvidedPacket) bool
```

Returns true iff `release()` / `deinit()` has already been called.

`src: lib/std/zest/uring.zig:108`

##### func `ProvidedPacket.release`

```zest
pub fn release(self: *ProvidedPacket) void
```

Releases the borrowed slice back to its owning worker's `PBUF_RING`
(local fast path on the same worker, lock-free `u64` return bitmask
across workers) or frees the fallback buffer.

`src: lib/std/zest/uring.zig:115`

##### func `ProvidedPacket.deinit`

```zest
pub inline fn deinit(self: *ProvidedPacket) void
```

Alias for `release()` matching Zest/Zig RAII `defer pkt.deinit();`.

`src: lib/std/zest/uring.zig:129`

#### type `Uring.TaskHandle`

```zest
pub fn TaskHandle(comptime T: type) type
```

Typed zero-VTable future handle returned by `Uring.spawn`, `spawnSized`,
and `spawnBudgeted`.

Lifecycle: Mirrors `std.Io.Future(T)`: `await()` writes the task's output
into `self.result` and clears `fiber_id`, while `cancel()` is idempotent
after `await()` so structured `defer _ = fut.cancel(); ... return fut.await();`
works cleanly in all build modes without panicking or double-freeing a slot.

`src: lib/std/zest/uring.zig:141`

##### const `TaskHandle.Result`

```zest
pub const Result = T
```

`src: lib/std/zest/uring.zig:144`

##### func `TaskHandle.await`

```zest
pub fn await(self: *Self) T
```

Suspends until the spawned task finishes and returns its result.

`src: lib/std/zest/uring.zig:151`

##### func `TaskHandle.cancel`

```zest
pub fn cancel(self: *Self) T
```

Requests cooperative cancellation on the spawned task, awaits its
completion, and returns its final result. Safe to call in a `defer`
after `await()` has already completed (returns the cached `result`).

`src: lib/std/zest/uring.zig:162`

#### const `Uring.uninit`

```zest
pub const uninit: Uring = .{
        .initialized = false,
        .kernel = Kernel.uninit,
    }
```

Fully defined, uninitialized placeholder for Core `.zest` callers:
`var rt: std.zest.Uring = .uninit; try rt.init(alloc, .{}); defer rt.deinit();`

`src: lib/std/zest/uring.zig:177`

#### func `Uring.init`

```zest
pub fn init(self: *Uring, backing_allocator: Allocator, options: InitOptions) !void
```

Initializes the M:N `io_uring` runtime on the calling OS thread (worker 0).

`src: lib/std/zest/uring.zig:183`

#### func `Uring.deinit`

```zest
pub fn deinit(self: *Uring) void
```

Shuts down all worker threads, unregisters `PBUF_RING`s, unmaps all fiber
stack slabs, and frees all runtime metadata.

`src: lib/std/zest/uring.zig:191`

#### func `Uring.stats`

```zest
pub fn stats(self: *const Uring) Stats
```

Returns a snapshot of runtime counters and negotiated `PBUF_RING` mode.

`src: lib/std/zest/uring.zig:198`

#### func `Uring.io`

```zest
pub fn io(self: *Uring) Io
```

Returns the `std.Io` capability backed by this `Uring` runtime.

`src: lib/std/zest/uring.zig:203`

#### func `Uring.spawn`

```zest
pub fn spawn(
        self: *Uring,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!TaskHandle(@typeInfo(@TypeOf(func)).@"fn".return_type.?)
```

Spawns `func(args...)` onto a fiber with `default_stack_class`.

`src: lib/std/zest/uring.zig:215`

#### func `Uring.spawnSized`

```zest
pub fn spawnSized(
        self: *Uring,
        stack_class: StackClass,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!TaskHandle(@typeInfo(@TypeOf(func)).@"fn".return_type.?)
```

Spawns `func(args...)` onto a fiber with an explicit `StackClass`.

`src: lib/std/zest/uring.zig:224`

#### func `Uring.spawnBudgeted`

```zest
pub fn spawnBudgeted(
        self: *Uring,
        comptime budget_bytes: ?u64,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!TaskHandle(@typeInfo(@TypeOf(func)).@"fn".return_type.?)
```

Spawns `func(args...)` using a compile-time `stack_budget.zig` transitive
bound (`null` = unbounded -> `xl_64k`, bounded `b` -> tightest `StackClass`
covering `b + 4 KiB` safety margin).

`src: lib/std/zest/uring.zig:253`

#### func `Uring.spawnGroupSized`

```zest
pub fn spawnGroupSized(
        self: *Uring,
        group: *Io.Group,
        stack_class: StackClass,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!void
```

Spawns a member task into `group` (`std.Io.Group`) with an explicit
`StackClass` (zero result-buffer reservation, zero VTable overhead).

`src: lib/std/zest/uring.zig:265`

#### func `Uring.spawnDetached`

```zest
pub fn spawnDetached(
        self: *Uring,
        stack_class: StackClass,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) error{OutOfMemory}!void
```

Spawns a detached fire-and-forget fiber with an explicit `StackClass`.

`src: lib/std/zest/uring.zig:292`

#### func `Uring.yield`

```zest
pub fn yield(self: *Uring) void
```

Cooperatively yields the current fiber back onto the scheduler run queue.

`src: lib/std/zest/uring.zig:316`

#### func `Uring.sleep`

```zest
pub fn sleep(self: *Uring, timeout: Io.Timeout) Io.Cancelable!void
```

Suspends the current fiber for `timeout` via `IORING_OP_TIMEOUT`.

`src: lib/std/zest/uring.zig:321`

#### func `Uring.now`

```zest
pub fn now(_: *const Uring, clock: Io.Clock) Io.Timestamp
```

Reads the current timestamp for `clock`.

`src: lib/std/zest/uring.zig:326`

#### func `Uring.checkCancel`

```zest
pub fn checkCancel(self: *Uring) Io.Cancelable!void
```

Checks and acknowledges a pending unblocked cancellation on the current fiber.

`src: lib/std/zest/uring.zig:331`

#### func `Uring.futexWait`

```zest
pub fn futexWait(self: *Uring, ptr: *const u32, expected: u32, timeout: Io.Timeout) Io.Cancelable!void
```

Userspace 128-shard fiber futex wait (zero syscalls when `timeout == .none`).

`src: lib/std/zest/uring.zig:336`

#### func `Uring.futexWaitUncancelable`

```zest
pub fn futexWaitUncancelable(self: *Uring, ptr: *const u32, expected: u32) void
```

Uncancelable userspace fiber futex wait.

`src: lib/std/zest/uring.zig:341`

#### func `Uring.futexWake`

```zest
pub fn futexWake(self: *Uring, ptr: *const u32, max_waiters: u32) void
```

Wakes up to `max_waiters` fibers (and any timed kernel waiters) parked on `ptr`.

`src: lib/std/zest/uring.zig:346`

#### type `Uring.RecvStream`

```zest
pub const RecvStream = struct
```

Persistent `IORING_RECV_MULTISHOT` receive stream backed by a worker's
`IORING_REGISTER_PBUF_RING` (zero per-request SQE resubmission while armed).

Pinning invariant: Keep `RecvStream` at a stable address (e.g. local `var`
with `defer rx.deinit();`) from the first `next()` until `deinit()` returns.

`src: lib/std/zest/uring.zig:359`

##### func `RecvStream.next`

```zest
pub inline fn next(self: *RecvStream) !?ProvidedPacket
```

Receives the next zero-copy `ProvidedPacket`, or `null` on clean peer EOF.
Always pair a returned packet with `defer pkt.release();`.

`src: lib/std/zest/uring.zig:364`

##### func `RecvStream.deinit`

```zest
pub inline fn deinit(self: *RecvStream) void
```

Cancels any still-armed multishot SQE, awaits the terminal CQE, and
releases any unread `PBUF_RING` leases.

`src: lib/std/zest/uring.zig:376`

#### func `Uring.netRecvStream`

```zest
pub inline fn netRecvStream(self: *Uring, fd: net.Socket.Handle) RecvStream
```

Creates a persistent `IORING_RECV_MULTISHOT` receive stream for `fd`.
Pair with `defer rx.deinit();` and call `rx.next()` in a loop.

`src: lib/std/zest/uring.zig:383`

#### func `Uring.netRecvProvided`

```zest
pub fn netRecvProvided(self: *Uring, fd: net.Socket.Handle) !ProvidedPacket
```

Receives bytes from `fd` into a kernel-selected per-worker `PBUF_RING`
buffer (zero per-fiber idle read buffer on stack!). Always pair with
`defer pkt.release();`.

`src: lib/std/zest/uring.zig:390`

#### func `Uring.netSend`

```zest
pub fn netSend(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !usize
```

Sends `bytes` over `fd` via a single `IORING_OP_SEND` (`MSG_NOSIGNAL`).

`src: lib/std/zest/uring.zig:401`

#### func `Uring.netSendAll`

```zest
pub fn netSendAll(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !void
```

Sends all of `bytes` over `fd`, looping across short writes until done.

`src: lib/std/zest/uring.zig:406`

#### func `Uring.netRead`

```zest
pub fn netRead(self: *Uring, fd: net.Socket.Handle, buf: []u8) !usize
```

Reads bytes from `fd` into caller-provided `buf` via `IORING_OP_RECV`.

`src: lib/std/zest/uring.zig:416`

#### func `Uring.netWrite`

```zest
pub fn netWrite(self: *Uring, fd: net.Socket.Handle, bytes: []const u8) !usize
```

Writes `bytes` to `fd` via `IORING_OP_SEND` (`MSG_NOSIGNAL`).

`src: lib/std/zest/uring.zig:421`

#### func `Uring.netListenIp`

```zest
pub fn netListenIp(
        self: *Uring,
        address: *const net.IpAddress,
        options: net.IpAddress.ListenOptions,
    ) net.IpAddress.ListenError!net.Socket
```

Creates, binds, and listens on an IP socket asynchronously via `io_uring`.

`src: lib/std/zest/uring.zig:426`

#### func `Uring.netAccept`

```zest
pub fn netAccept(self: *Uring, listen_handle: net.Socket.Handle) net.Server.AcceptError!net.Socket
```

Accepts a new connection on `listen_handle` via `IORING_OP_ACCEPT`.

`src: lib/std/zest/uring.zig:452`

#### func `Uring.netConnectIp`

```zest
pub fn netConnectIp(
        self: *Uring,
        address: *const net.IpAddress,
        options: net.IpAddress.ConnectOptions,
    ) net.IpAddress.ConnectError!net.Socket
```

Connects asynchronously to `address` via `IORING_OP_CONNECT` (with
optional `LINK_TIMEOUT`).

`src: lib/std/zest/uring.zig:499`

#### func `Uring.netShutdown`

```zest
pub fn netShutdown(self: *Uring, fd: net.Socket.Handle, how: net.ShutdownHow) net.ShutdownError!void
```

Shuts down read/write halves of `fd` via `IORING_OP_SHUTDOWN`.

`src: lib/std/zest/uring.zig:519`

#### func `Uring.netClose`

```zest
pub fn netClose(self: *Uring, fd: net.Socket.Handle) void
```

Closes a socket handle via `IORING_OP_CLOSE`.

`src: lib/std/zest/uring.zig:557`

