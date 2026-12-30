# Glossary

Plain-English definitions for every term used across the Zest documentation.

| Term | Plain-English Definition |
|---|---|
| **Affine type** | A resource that may be used **at most once** (move-only, never implicitly copied). In Core Zest, heap `Owner` types must also be explicitly consumed (`deinit`, `await`, `cancel`, `release`, or returned) on every control-flow path so they never leak. |
| **`Arena`** | First-class chunked bump allocator (`std.zest.Arena`) for plain `Value` types with O(1) `reset()` and compile-time scope-bound borrow checking in Core `.zest`. |
| **`FiberSlab`** | Out-of-band two-level table of `FiberSlot` chunks paired with page-backed `mmap` stack slabs in `std.zest.Uring`. Keeps all fiber headers outside stack memory so Page 0 of every fiber stack stays untouched (0 RSS). |
| **`Handle(T)`** | Typed 4-byte (`packed struct(u32)`) generational key (`index: u20`, `gen: u12`) minted by `SlotMap(T)`. `gen == 0` is `.invalid`; slots retire permanently at `gen == 4095` to prevent ABA reuse bugs. |
| **`IOCP`** | Windows I/O Completion Ports — native kernel async completion queue wrapped by `std.zest.Iocp` with zero libc dependency. |
| **`kqueue`** | macOS/BSD kernel event notification queue wrapped by `std.zest.Kqueue` for native Darwin async I/O, timers, and cross-thread wakeups. |
| **Linear type** | A resource that must be used **exactly once** (cannot be duplicated *and* cannot be silently dropped). `std.zest.Uring.ProvidedPacket` follows a strict linear release lifecycle (`release()` / `deinit()`). |
| **Owner** | Universe 2 of the Type Wall: an affine type owning heap memory, live async tasks, or a stack-allocated managed buffer (`Arena`, `Box(T)`, `OwnedSlice(T)`, `SlotMap(T)`, `BoundedArray(T, N)` [stack-allocated non-heap owner needing no `deinit`], `ArrayList`, `HashMap`, `Future(T)`, `TaskGroup`, `Scope`, `SimIo`, `Uring`). Heap owners must be cleaned up or moved on every path. |
| **`PBUF_RING`** | Linux `io_uring` kernel-managed provided buffer ring (`IORING_REGISTER_PBUF_RING`). Allows `std.zest.Uring.netRecvProvided` to receive network packets with zero per-connection idle stack/heap read buffers. |
| **`pprof`** | Standard profiling format (`perftools.profiles.Profile` `.pb.gz`) popularized by Go. `std.zest.pprof` produces `.pb.gz` CPU (`SIGPROF`) and heap (`AllocProfiler`) profiles without root privileges or `perf_event_open`. |
| **Second-class borrow** | A temporary reference (`View`) that exists only in lexical scopes and function parameters/returns — never stored in heap containers or owner structs. Eliminates lifetime annotations (`'a`). |
| **`SimIo`** | Single-threaded deterministic cooperative-fiber `std.Io` runtime (`std.zest.SimIo`) with seeded scheduling, instant virtual time travel, `PROT_NONE` guard pages, `0xA5` stack watermarks, and rolling `traceHash()`. |
| **`SlotMap(T)`** | Data-oriented growable generational arena (`std.zest.SlotMap(T)`) separating hot 2-byte `SlotMeta` arrays from `T` payloads, enabling O(1) insert/remove/lookup, borrow-free iteration (`nextHandle`), and safe cyclic graphs. |
| **Substrate (`.zig`)** | A plain Zig module compiled without `-fzest` that isolates irreducible unsafe operations (FFI, syscalls, inline assembly, raw `io_uring` rings) behind a small, audited API consumed by Core `.zest` modules. |
| **Type Wall** | Core Zest's rule partitioning every type into strictly separated `Value`, `Owner`, and `View` universes — forbidding structs that mix `Owner` and `View` fields, `**T`, raw pointers (`[*]T`, `[*c]T`, `*anyopaque`), and recursive pointer cycles. |
| **Value** | Universe 1 of the Type Wall: plain copyable data (`u32`, `f64`, POD structs, enums, `Handle(T)`) with no heap ownership and no borrowed pointers. |
| **View (Ref)** | Universe 3 of the Type Wall: a temporary borrowed reference (`*T`, `*const T`, `[]T`, `[]const T`, `OutSlice(T)`, `Channel(T)`). Cannot be stored inside `Owner` structs, reassigned via `var`, or returned unless borrowed from parameter 0. |
| **`ZACC` v1 (`zest-accel`)** | Versioned canonical little-endian binary wire protocol connecting public `ZestSSA` to an external accelerator compiler plugin (`zest-accel compile --abi=1`). |
| **`ZestSSA`** | Zest's zero-LLVM native SSA optimizing backend (`src/zest_ssa/`), targeting Linux `x86_64`/`aarch64`, Windows `x86_64`, and macOS `aarch64`, backed by 115 Lean 4 proofs (0 `sorry`). |
