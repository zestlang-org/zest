# `std.zest.kqueue`

> Source: `lib/std/zest/kqueue.zig` &middot; [All API packages](README.md)

## Overview

Native Darwin kqueue (`std.zest.Kqueue`) async reactor & timer wheel.

Why: Provides a zero-allocation-per-op, batched macOS / Darwin `kqueue`
reactor (`kqueue`, `kevent`, `EVFILT_READ`, `EVFILT_WRITE`, `EVFILT_USER` +
`NOTE_TRIGGER`) mirroring `std.zest.Iocp`'s API shape, telemetry, binary
min-heap timer wheel, and `-fzest`-verified Core `.zest` scheduling
primitives (`FiberId`, `StackClass`, stack budgeting) without leaking any
raw pointers or OS file descriptors into `.zest` modules.

How:
- Pre-allocates a flat, contiguous `OpSlot` pool (`[]OpSlot`) indexed by an
  O(1) freelist with per-slot 32-bit generation counters encoded into
  `kevent.udata`, giving ABA protection against stale or cancelled kernel
  readiness notifications with zero per-I/O heap allocations.
- Implements thread-safe cross-thread `post()` using a lightweight TTAS
  spinlock-protected MPSC completion queue paired with a single pre-registered
  `EVFILT_USER` (`EV_CLEAR`) wakeup identifier triggered via `NOTE_TRIGGER`.
  This prevents `EVFILT_USER` coalescing from ever dropping posted payloads
  while keeping the spinlock strictly out of kernel syscalls.
- Coalesces timer deadlines from an indexed binary min-heap into the
  `kevent` `timespec` timeout and retries transparently on `EINTR`.
- On non-Darwin targets (Linux/Windows), compiles a lightweight portable
  in-memory reactor with the exact same API (`init`/`deinit`/`post`/
  `scheduleTimer`/`cancelTimer`/`poll`/`stats`) so `std.zest` stays 100%
  cross-platform across Linux, macOS, and Windows.

## Index

- [Submodules](#submodules)
- [const CompletionKey](#const-completionkey)
- [const UserData](#const-userdata)
- [const OpId](#const-opid)
- [const TimerId](#const-timerid)
- [const Fd](#const-fd)
- [const timer_completion_key](#const-timer_completion_key)
- [type InitOptions](#type-initoptions)
- [type Completion](#type-completion)
  - [type Completion.Kind](#type-completionkind)
- [type Stats](#type-stats)
- [type Kqueue](#type-kqueue)
  - [alias Kqueue.StackClass](#alias-kqueuestackclass)
  - [alias Kqueue.FiberId](#alias-kqueuefiberid)
  - [const Kqueue.Options](#const-kqueueoptions)
  - [const Kqueue.Event](#const-kqueueevent)
  - [const Kqueue.InitError](#const-kqueueiniterror)
  - [const Kqueue.PostError](#const-kqueueposterror)
  - [const Kqueue.SubmitError](#const-kqueuesubmiterror)
  - [const Kqueue.PollError](#const-kqueuepollerror)
  - [func Kqueue.init](#func-kqueueinit)
  - [func Kqueue.deinit](#func-kqueuedeinit)
  - [func Kqueue.stats](#func-kqueuestats)
  - [func Kqueue.stackClassForBudget](#func-kqueuestackclassforbudget)
  - [func Kqueue.post](#func-kqueuepost)
  - [func Kqueue.submitRead](#func-kqueuesubmitread)
  - [func Kqueue.submitWrite](#func-kqueuesubmitwrite)
  - [func Kqueue.cancelOp](#func-kqueuecancelop)
  - [func Kqueue.scheduleTimer](#func-kqueuescheduletimer)
  - [func Kqueue.cancelTimer](#func-kqueuecanceltimer)
  - [func Kqueue.poll](#func-kqueuepoll)

## Submodules

| Name | Package | Summary |
| --- | --- | --- |
| `sched` | [`std.zest.uring_sched`](std-zest-uring_sched.md) | Shared `-fzest`-verified Core `.zest` scheduler types (`FiberId`, `StackClass`). |

## Constants

### const `CompletionKey`

```zest
pub const CompletionKey = usize
```

Reactor completion key associated with an I/O registration, `post()`, or timer.

`src: lib/std/zest/kqueue.zig:38`

### const `UserData`

```zest
pub const UserData = u64
```

Opaque 64-bit caller tag returned alongside each completed operation or timer.

`src: lib/std/zest/kqueue.zig:41`

### const `OpId`

```zest
pub const OpId = u32
```

Index of a pinned `OpSlot` in `Kqueue.slots` (used for `cancelOp`).

`src: lib/std/zest/kqueue.zig:44`

### const `TimerId`

```zest
pub const TimerId = u64
```

Unique monotonic timer identifier returned by `scheduleTimer` and passed to `cancelTimer`.

`src: lib/std/zest/kqueue.zig:47`

### const `Fd`

```zest
pub const Fd = if (is_darwin) std.posix.fd_t else i32
```

Platform file descriptor type (`std.posix.fd_t` on Darwin, `i32` on portable hosts).

`src: lib/std/zest/kqueue.zig:50`

### const `timer_completion_key`

```zest
pub const timer_completion_key: CompletionKey = std.math.maxInt(CompletionKey)
```

Sentinel completion key used when delivering expired timer wheel entries from `poll`.

`src: lib/std/zest/kqueue.zig:53`

## Types

### type `InitOptions`

```zest
pub const InitOptions = struct
```

Configuration options for `Kqueue.init`.

`src: lib/std/zest/kqueue.zig:60`

### type `Completion`

```zest
pub const Completion = struct
```

Single completion event drained by `Kqueue.poll`.

Matches `std.zest.iocp.Completion` field-for-field so cross-platform reactor
callers can share a single completion dispatch loop.

`src: lib/std/zest/kqueue.zig:73`

#### type `Completion.Kind`

```zest
pub const Kind = enum(u8)
```

`src: lib/std/zest/kqueue.zig:85`

### type `Stats`

```zest
pub const Stats = struct
```

Operational telemetry counters exposed by `Kqueue.stats()`.

Matches `std.zest.iocp.Stats` field-for-field for uniform observability.

`src: lib/std/zest/kqueue.zig:95`

### type `Kqueue`

```zest
pub const Kqueue = struct
```

Native Darwin kqueue async reactor (`std.zest.Kqueue`) with Core `.zest`
`FiberId`/`StackClass` integration and an O(log n) timer wheel.

Pinning & ownership invariant: `Kqueue` owns its `kq_fd` (on Darwin) and
heap-allocated `slots`, `timers`, and `posted_queue` buffers. Always pair
`Kqueue.init` with `defer kq.deinit();`.

`src: lib/std/zest/kqueue.zig:190`

#### alias `Kqueue.StackClass`

```zest
pub const StackClass = sched.StackClass
```

`src: lib/std/zest/kqueue.zig:191`

#### alias `Kqueue.FiberId`

```zest
pub const FiberId = sched.FiberId
```

`src: lib/std/zest/kqueue.zig:192`

#### const `Kqueue.Options`

```zest
pub const Options = InitOptions
```

`src: lib/std/zest/kqueue.zig:193`

#### const `Kqueue.Event`

```zest
pub const Event = Completion
```

`src: lib/std/zest/kqueue.zig:194`

#### const `Kqueue.InitError`

```zest
pub const InitError = error{
        InvalidOptions,
        KqueueCreateFailed,
    } || Allocator.Error
```

`src: lib/std/zest/kqueue.zig:214`

#### const `Kqueue.PostError`

```zest
pub const PostError = error{
        PostFailed,
    } || Allocator.Error
```

`src: lib/std/zest/kqueue.zig:219`

#### const `Kqueue.SubmitError`

```zest
pub const SubmitError = error{
        TooManyInFlightOps,
        AlreadyRegistered,
        SubmitFailed,
        UnsupportedPlatform,
    }
```

`src: lib/std/zest/kqueue.zig:223`

#### const `Kqueue.PollError`

```zest
pub const PollError = error{
        PollFailed,
    } || Allocator.Error
```

`src: lib/std/zest/kqueue.zig:230`

#### func `Kqueue.init`

```zest
pub fn init(gpa: Allocator, opts: InitOptions) InitError!Kqueue
```

Initializes a new kqueue reactor, creating the kernel `kqueue` fd and
registering the persistent `EVFILT_USER` wakeup event on Darwin, and
pre-allocating `opts.max_ops` pinned `OpSlot` entries.

Guarantees zero fd or memory leaks on any partial failure via `errdefer`.

`src: lib/std/zest/kqueue.zig:239`

#### func `Kqueue.deinit`

```zest
pub fn deinit(self: *Kqueue) void
```

Closes the Darwin `kqueue` file descriptor and frees all slot, timer,
and posted-queue memory.

`src: lib/std/zest/kqueue.zig:301`

#### func `Kqueue.stats`

```zest
pub fn stats(self: *const Kqueue) Stats
```

Returns a snapshot of reactor telemetry counters.

`src: lib/std/zest/kqueue.zig:312`

#### func `Kqueue.stackClassForBudget`

```zest
pub fn stackClassForBudget(budget_bytes: usize) StackClass
```

Selects the tightest Core `.zest` `StackClass` for a given static stack budget.

`src: lib/std/zest/kqueue.zig:319`

#### func `Kqueue.post`

```zest
pub fn post(self: *Kqueue, key: CompletionKey, user_data: UserData, bytes_transferred: u32) PostError!void
```

Posts a custom completion event `(key, user_data, bytes_transferred)` to the
reactor. Safe to call concurrently from any OS thread.

How: Enqueues the full payload into the spinlock-protected `posted_queue`,
releases the lock, and on Darwin triggers `EVFILT_USER` (`NOTE_TRIGGER`)
to wake any thread blocked in `kevent`.

`src: lib/std/zest/kqueue.zig:329`

#### func `Kqueue.submitRead`

```zest
pub fn submitRead(self: *Kqueue, fd: Fd, key: CompletionKey, user_data: UserData) SubmitError!OpId
```

Registers a one-shot `EVFILT_READ` readiness watch on `fd` with caller
`key` and `user_data`. Returns the `OpId` usable with `cancelOp`.
Returns `error.UnsupportedPlatform` on non-Darwin targets.

`src: lib/std/zest/kqueue.zig:365`

#### func `Kqueue.submitWrite`

```zest
pub fn submitWrite(self: *Kqueue, fd: Fd, key: CompletionKey, user_data: UserData) SubmitError!OpId
```

Registers a one-shot `EVFILT_WRITE` readiness watch on `fd` with caller
`key` and `user_data`. Returns the `OpId` usable with `cancelOp`.
Returns `error.UnsupportedPlatform` on non-Darwin targets.

`src: lib/std/zest/kqueue.zig:373`

#### func `Kqueue.cancelOp`

```zest
pub fn cancelOp(self: *Kqueue, op_id: OpId) bool
```

Cancels an in-flight kqueue registration by `OpId`, deleting the filter
from the kernel (`EV_DELETE`) and immediately releasing the slot with an
incremented generation counter so any stale event is safely discarded.

`src: lib/std/zest/kqueue.zig:381`

#### func `Kqueue.scheduleTimer`

```zest
pub fn scheduleTimer(self: *Kqueue, delay_ns: u64, user_data: UserData) Allocator.Error!TimerId
```

Schedules a one-shot timer firing `delay_ns` nanoseconds from now.
When expired, `poll` yields a `Completion` with `.kind = .timer`,
`.key = timer_completion_key`, and `.user_data = user_data`.

`src: lib/std/zest/kqueue.zig:411`

#### func `Kqueue.cancelTimer`

```zest
pub fn cancelTimer(self: *Kqueue, id: TimerId) bool
```

Lazily cancels a pending timer by `TimerId`. Returns `true` if found and cancelled.

`src: lib/std/zest/kqueue.zig:429`

#### func `Kqueue.poll`

```zest
pub fn poll(self: *Kqueue, out: []Completion, timeout_ms: ?u32) PollError!usize
```

Drains up to `out.len` completions (readiness I/O, posted events, and expired timers),
waiting at most `timeout_ms` milliseconds (`null` = wait indefinitely until an event or timer fires).

`src: lib/std/zest/kqueue.zig:442`

