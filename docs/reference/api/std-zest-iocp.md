# `std.zest.iocp`

> Source: `lib/std/zest/iocp.zig` &middot; [All API packages](README.md)

## Overview

Native Windows IOCP (`std.zest.Iocp`) async reactor & timer wheel.

Why: Provides a zero-allocation-per-op, batched Windows I/O Completion Port
reactor (`CreateIoCompletionPort`, `GetQueuedCompletionStatusEx`,
`PostQueuedCompletionStatus`, overlapped `ReadFile`/`WriteFile`, and
Winsock2 `WSARecv`/`WSASend`) that shares Zest's `-fzest`-verified Core
`.zest` scheduling primitives (`FiberId`, `StackClass`, stack budgeting)
without leaking any raw pointers or Win32 handles into `.zest` modules.

How:
- Pre-allocates a flat, contiguous `OverlappedSlot` pool (`[]OverlappedSlot`)
  indexed by an O(1) free list so overlapped I/O operations never allocate
  on the hot path and `OVERLAPPED` / `WSABUF` structures remain pinned at
  stable addresses while in flight.
- Uses `GetQueuedCompletionStatusEx` to drain batches of completions in a
  single kernel transition, coalescing timer deadlines from an indexed
  binary min-heap into the IOCP wait timeout.
- On non-Windows targets, compiles a lightweight in-memory portable reactor
  with the exact same API (`init`/`deinit`/`post`/`scheduleTimer`/
  `cancelTimer`/`poll`/`stats`) so `std.zest` stays 100% cross-platform
  across Linux, macOS, and Windows.

## Index

- [Submodules](#submodules)
- [const CompletionKey](#const-completionkey)
- [const UserData](#const-userdata)
- [const OpId](#const-opid)
- [const TimerId](#const-timerid)
- [const timer_completion_key](#const-timer_completion_key)
- [const win32](#const-win32)
- [type InitOptions](#type-initoptions)
- [type Completion](#type-completion)
  - [type Completion.Kind](#type-completionkind)
- [type Stats](#type-stats)
- [type Iocp](#type-iocp)
  - [alias Iocp.StackClass](#alias-iocpstackclass)
  - [alias Iocp.FiberId](#alias-iocpfiberid)
  - [const Iocp.Options](#const-iocpoptions)
  - [const Iocp.Event](#const-iocpevent)
  - [const Iocp.InitError](#const-iocpiniterror)
  - [const Iocp.SubmitError](#const-iocpsubmiterror)
  - [const Iocp.PollError](#const-iocppollerror)
  - [func Iocp.init](#func-iocpinit)
  - [func Iocp.deinit](#func-iocpdeinit)
  - [func Iocp.stats](#func-iocpstats)
  - [func Iocp.stackClassForBudget](#func-iocpstackclassforbudget)
  - [func Iocp.associateHandle](#func-iocpassociatehandle)
  - [func Iocp.post](#func-iocppost)
  - [func Iocp.submitReadFile](#func-iocpsubmitreadfile)
  - [func Iocp.submitWriteFile](#func-iocpsubmitwritefile)
  - [func Iocp.submitWsaRecv](#func-iocpsubmitwsarecv)
  - [func Iocp.submitWsaSend](#func-iocpsubmitwsasend)
  - [func Iocp.cancelOp](#func-iocpcancelop)
  - [func Iocp.scheduleTimer](#func-iocpscheduletimer)
  - [func Iocp.cancelTimer](#func-iocpcanceltimer)
  - [func Iocp.poll](#func-iocppoll)

## Submodules

| Name | Package | Summary |
| --- | --- | --- |
| `sched` | [`std.zest.uring_sched`](std-zest-uring_sched.md) | Shared `-fzest`-verified Core `.zest` scheduler types (`FiberId`, `StackClass`). |

## Constants

### const `CompletionKey`

```zest
pub const CompletionKey = usize
```

Windows IOCP completion key (`ULONG_PTR` on Windows, `usize` everywhere).

`src: lib/std/zest/iocp.zig:32`

### const `UserData`

```zest
pub const UserData = u64
```

Opaque 64-bit caller tag returned alongside each completed operation or timer.

`src: lib/std/zest/iocp.zig:35`

### const `OpId`

```zest
pub const OpId = u32
```

Index of a pinned `OverlappedSlot` in `Iocp.slots` (used for `cancelOp`).

`src: lib/std/zest/iocp.zig:38`

### const `TimerId`

```zest
pub const TimerId = u64
```

Unique monotonic timer identifier returned by `scheduleTimer` and passed to `cancelTimer`.

`src: lib/std/zest/iocp.zig:41`

### const `timer_completion_key`

```zest
pub const timer_completion_key: CompletionKey = std.math.maxInt(CompletionKey)
```

Sentinel completion key used when delivering expired timer wheel entries from `poll`.

`src: lib/std/zest/iocp.zig:44`

### const `win32`

```zest
pub const win32 = if (builtin.os.tag == .windows) struct {
    const windows = std.os.windows;

    pub const HANDLE = windows.HANDLE;
    pub const SOCKET = windows.ws2_32.SOCKET;
    pub const BOOL = windows.BOOL;
    pub const DWORD = windows.DWORD;
    pub const ULONG = u32;
    pub const ULONG_PTR = usize;
    pub const LPVOID = ?*anyopaque;

    pub const INVALID_HANDLE_VALUE: HANDLE = windows.INVALID_HANDLE_VALUE;
    pub const INFINITE: DWORD = 0xFFFF_FFFF;
    pub const ERROR_IO_PENDING: DWORD = 997;
    pub const WAIT_TIMEOUT: DWORD = 258;
    pub const SOCKET_ERROR: c_int = -1;
    pub const WSA_IO_PENDING: c_int = 997;

    /// Win32 `OVERLAPPED` structure (32 bytes on x86_64).
    pub const OVERLAPPED = extern struct {
        Internal: ULONG_PTR = 0,
        InternalHigh: ULONG_PTR = 0,
        DUMMYUNIONNAME: extern union {
            DUMMYSTRUCTNAME: extern struct {
                Offset: DWORD = 0,
                OffsetHigh: DWORD = 0,
            },
            Pointer: LPVOID,
        } = .{ .DUMMYSTRUCTNAME = .{} },
        hEvent: ?HANDLE = null,
    };

    /// Win32 `OVERLAPPED_ENTRY` returned in batches by `GetQueuedCompletionStatusEx`.
    ///
    /// Why `lpOverlapped: usize`: `PostQueuedCompletionStatus` passes arbitrary caller
    /// tags (including unaligned odd `user_data` values) verbatim in `lpOverlapped`.
    /// Storing the raw address as `usize` avoids Zig's pointer-alignment safety panics
    /// in `Debug`/`ReleaseSafe`; `trySlotFromOverlapped` validates bounds and stride
    /// alignment before indexing `Iocp.slots`.
    pub const OVERLAPPED_ENTRY = extern struct {
        lpCompletionKey: ULONG_PTR = 0,
        lpOverlapped: usize = 0,
        Internal: ULONG_PTR = 0,
        dwNumberOfBytesTransferred: DWORD = 0,
    };

    /// Winsock2 scatter/gather buffer descriptor (`WSABUF`).
    pub const WSABUF = extern struct {
        len: ULONG,
        buf: [*]u8,
    };

    pub extern "kernel32" fn CreateIoCompletionPort(
        FileHandle: HANDLE,
        ExistingCompletionPort: ?HANDLE,
        CompletionKey: ULONG_PTR,
        NumberOfConcurrentThreads: DWORD,
    ) callconv(.winapi) ?HANDLE;

    pub extern "kernel32" fn GetQueuedCompletionStatusEx(
        CompletionPort: HANDLE,
        lpCompletionPortEntries: [*]OVERLAPPED_ENTRY,
        ulCount: ULONG,
        ulNumEntriesRemoved: *ULONG,
        dwMilliseconds: DWORD,
        fAlertable: BOOL,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn PostQueuedCompletionStatus(
        CompletionPort: HANDLE,
        dwNumberOfBytesTransferred: DWORD,
        dwCompletionKey: ULONG_PTR,
        lpOverlapped: usize,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn ReadFile(
        hFile: HANDLE,
        lpBuffer: [*]u8,
        nNumberOfBytesToRead: DWORD,
        lpNumberOfBytesRead: ?*DWORD,
        lpOverlapped: ?*OVERLAPPED,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn WriteFile(
        hFile: HANDLE,
        lpBuffer: [*]const u8,
        nNumberOfBytesToWrite: DWORD,
        lpNumberOfBytesWritten: ?*DWORD,
        lpOverlapped: ?*OVERLAPPED,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn CancelIoEx(
        hFile: HANDLE,
        lpOverlapped: ?*OVERLAPPED,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn CloseHandle(
        hObject: HANDLE,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn GetLastError() callconv(.winapi) DWORD;

    pub extern "kernel32" fn QueryPerformanceCounter(
        lpPerformanceCount: *i64,
    ) callconv(.winapi) BOOL;

    pub extern "kernel32" fn QueryPerformanceFrequency(
        lpFrequency: *i64,
    ) callconv(.winapi) BOOL;

    pub extern "ws2_32" fn WSARecv(
        s: SOCKET,
        lpBuffers: [*]WSABUF,
        dwBufferCount: DWORD,
        lpNumberOfBytesRecvd: ?*DWORD,
        lpFlags: *DWORD,
        lpOverlapped: ?*OVERLAPPED,
        lpCompletionRoutine: ?*const anyopaque,
    ) callconv(.winapi) c_int;

    pub extern "ws2_32" fn WSASend(
        s: SOCKET,
        lpBuffers: [*]WSABUF,
        dwBufferCount: DWORD,
        lpNumberOfBytesSent: ?*DWORD,
        dwFlags: DWORD,
        lpOverlapped: ?*OVERLAPPED,
        lpCompletionRoutine: ?*const anyopaque,
    ) callconv(.winapi) c_int;

    pub extern "ws2_32" fn WSAGetLastError() callconv(.winapi) c_int;
} else struct {
    pub const HANDLE = usize;
    pub const SOCKET = usize;
}
```

Win32 IOCP, overlapped file, and Winsock2 FFI declarations (Windows-only).

Why: Zig 0.17 keeps `std.os.windows.kernel32` minimal; declaring the exact
Win64 `callconv(.winapi)` signatures here avoids libc and links directly
against `kernel32.dll` (and `ws2_32.dll` only when `submitWsa*` is called).

`src: lib/std/zest/iocp.zig:93`

## Types

### type `InitOptions`

```zest
pub const InitOptions = struct
```

Configuration options for `Iocp.init`.

`src: lib/std/zest/iocp.zig:47`

### type `Completion`

```zest
pub const Completion = struct
```

Single completion event drained by `Iocp.poll`.

`src: lib/std/zest/iocp.zig:57`

#### type `Completion.Kind`

```zest
pub const Kind = enum(u8)
```

`src: lib/std/zest/iocp.zig:69`

### type `Stats`

```zest
pub const Stats = struct
```

Operational telemetry counters exposed by `Iocp.stats()`.

`src: lib/std/zest/iocp.zig:77`

### type `Iocp`

```zest
pub const Iocp = struct
```

Native Windows IOCP async reactor (`std.zest.Iocp`) with Core `.zest`
`FiberId`/`StackClass` integration and an O(log n) timer wheel.

Pinning invariant: Once overlapped operations are in flight on Windows,
`Iocp` owns its heap-allocated `slots` slice (which stays pinned at its
heap address even if `Iocp` is moved before `deinit()`). Always pair
`Iocp.init` with `defer iocp.deinit();`.

`src: lib/std/zest/iocp.zig:285`

#### alias `Iocp.StackClass`

```zest
pub const StackClass = sched.StackClass
```

`src: lib/std/zest/iocp.zig:286`

#### alias `Iocp.FiberId`

```zest
pub const FiberId = sched.FiberId
```

`src: lib/std/zest/iocp.zig:287`

#### const `Iocp.Options`

```zest
pub const Options = InitOptions
```

`src: lib/std/zest/iocp.zig:288`

#### const `Iocp.Event`

```zest
pub const Event = Completion
```

`src: lib/std/zest/iocp.zig:289`

#### const `Iocp.InitError`

```zest
pub const InitError = error{
        InvalidOptions,
        CreateCompletionPortFailed,
    } || Allocator.Error
```

`src: lib/std/zest/iocp.zig:307`

#### const `Iocp.SubmitError`

```zest
pub const SubmitError = error{
        TooManyInFlightOps,
        SubmitFailed,
        UnsupportedPlatform,
    }
```

`src: lib/std/zest/iocp.zig:312`

#### const `Iocp.PollError`

```zest
pub const PollError = error{
        PollFailed,
    } || Allocator.Error
```

`src: lib/std/zest/iocp.zig:318`

#### func `Iocp.init`

```zest
pub fn init(gpa: Allocator, opts: InitOptions) InitError!Iocp
```

Initializes a new IOCP reactor, creating the OS completion port on Windows
and pre-allocating `opts.max_ops` pinned `OverlappedSlot` entries.

`src: lib/std/zest/iocp.zig:324`

#### func `Iocp.deinit`

```zest
pub fn deinit(self: *Iocp) void
```

Closes the IOCP handle (on Windows) and frees all slot and timer memory.

`src: lib/std/zest/iocp.zig:362`

#### func `Iocp.stats`

```zest
pub fn stats(self: *const Iocp) Stats
```

Returns a snapshot of reactor telemetry counters.

Uses `.acquire` on `posted_events_atomic` to pair with `.release` in `post()`,
ensuring any consumer observing a completion drained via `poll()` sees
`posted_events` already incremented.

`src: lib/std/zest/iocp.zig:377`

#### func `Iocp.stackClassForBudget`

```zest
pub fn stackClassForBudget(budget_bytes: usize) StackClass
```

Selects the tightest Core `.zest` `StackClass` for a given static stack budget.

`src: lib/std/zest/iocp.zig:384`

#### func `Iocp.associateHandle`

```zest
pub fn associateHandle(self: *Iocp, handle: win32.HANDLE, key: CompletionKey) error{ AssociateFailed, UnsupportedPlatform }!void
```

Associates a Windows file/pipe/socket `handle` with this IOCP under `key`.
Returns `error.UnsupportedPlatform` on non-Windows targets.

`src: lib/std/zest/iocp.zig:390`

#### func `Iocp.post`

```zest
pub fn post(self: *Iocp, key: CompletionKey, user_data: UserData, bytes_transferred: u32) !void
```

Posts a custom completion event `(key, user_data, bytes_transferred)` to the
reactor. Safe to call from any thread on Windows via `PostQueuedCompletionStatus`.

Happens-before invariant: on Windows, `posted_events_atomic` is incremented
with `.release` *before* calling `PostQueuedCompletionStatus` (and rolled back
on failure). Because enqueuing to and dequeuing from the IOCP kernel queue
synchronizes producer and consumer threads, any consumer that drains a posted
completion via `GetQueuedCompletionStatusEx` and then reads `stats()` (`.acquire`)
is guaranteed to observe `posted_events` already incremented for that packet.

`src: lib/std/zest/iocp.zig:405`

#### func `Iocp.submitReadFile`

```zest
pub fn submitReadFile(
        self: *Iocp,
        handle: win32.HANDLE,
        buf: []u8,
        offset: u64,
        user_data: UserData,
    ) SubmitError!OpId
```

Submits an asynchronous overlapped `ReadFile` on an IOCP-associated handle
opened with `FILE_FLAG_OVERLAPPED` at byte offset `offset`.

Returns the `OpId` handle (usable with `cancelOp`). The caller must keep
`buf` alive and pinned until the corresponding completion is drained by `poll`.

`src: lib/std/zest/iocp.zig:430`

#### func `Iocp.submitWriteFile`

```zest
pub fn submitWriteFile(
        self: *Iocp,
        handle: win32.HANDLE,
        data: []const u8,
        offset: u64,
        user_data: UserData,
    ) SubmitError!OpId
```

Submits an asynchronous overlapped `WriteFile` on an IOCP-associated handle
opened with `FILE_FLAG_OVERLAPPED` at byte offset `offset`.

`src: lib/std/zest/iocp.zig:461`

#### func `Iocp.submitWsaRecv`

```zest
pub fn submitWsaRecv(
        self: *Iocp,
        socket: win32.SOCKET,
        buf: []u8,
        user_data: UserData,
    ) SubmitError!OpId
```

Submits an asynchronous Winsock2 `WSARecv` on an IOCP-associated socket.

`src: lib/std/zest/iocp.zig:491`

#### func `Iocp.submitWsaSend`

```zest
pub fn submitWsaSend(
        self: *Iocp,
        socket: win32.SOCKET,
        data: []const u8,
        user_data: UserData,
    ) SubmitError!OpId
```

Submits an asynchronous Winsock2 `WSASend` on an IOCP-associated socket.

`src: lib/std/zest/iocp.zig:519`

#### func `Iocp.cancelOp`

```zest
pub fn cancelOp(self: *Iocp, handle: win32.HANDLE, op_id: OpId) bool
```

Requests cancellation of an in-flight overlapped operation via `CancelIoEx`.
Note: The slot is still reclaimed only when `poll` drains the resulting completion.

`src: lib/std/zest/iocp.zig:547`

#### func `Iocp.scheduleTimer`

```zest
pub fn scheduleTimer(self: *Iocp, delay_ns: u64, user_data: UserData) Allocator.Error!TimerId
```

Schedules a one-shot timer firing `delay_ns` nanoseconds from now.
When expired, `poll` yields a `Completion` with `.kind = .timer`,
`.key = timer_completion_key`, and `.user_data = user_data`.

`src: lib/std/zest/iocp.zig:558`

#### func `Iocp.cancelTimer`

```zest
pub fn cancelTimer(self: *Iocp, id: TimerId) bool
```

Lazily cancels a pending timer by `TimerId`. Returns `true` if found and cancelled.

`src: lib/std/zest/iocp.zig:576`

#### func `Iocp.poll`

```zest
pub fn poll(self: *Iocp, out: []Completion, timeout_ms: ?u32) PollError!usize
```

Drains up to `out.len` completions (overlapped I/O, posted events, and expired timers),
waiting at most `timeout_ms` milliseconds (`null` = wait indefinitely until an event or timer fires).

`src: lib/std/zest/iocp.zig:589`

