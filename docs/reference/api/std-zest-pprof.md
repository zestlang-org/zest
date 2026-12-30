# `std.zest.pprof`

> Source: `lib/std/zest/pprof.zig` &middot; [All API packages](README.md)

## Overview

Zero-privilege Go-style CPU and heap/allocator profiler for Zest.

Produces standard Google `perftools.profiles.Profile` (`profile.proto`) output in
uncompressed protobuf (`.pb`), RFC 1952 gzip-compressed protobuf (`.pb.gz`, directly
consumable by `go tool pprof`), and a built-in `pprof -top` text summary table.

Supported operating systems:
- **Linux**: libc-free raw syscalls (`SIGPROF` + `ITIMER_PROF`, `/proc/self/maps`,
  `/proc/self/exe` ELF64 `.symtab`/`.dynsym`, `clock_gettime`).
- **macOS**: POSIX `SIGPROF` + `ITIMER_PROF` with PAC-safe ARM64/x86_64 frame unwinding,
  dyld image discovery (`_dyld_*`), `_NSGetExecutablePath` Mach-O 64 symbolization,
  and `clock_gettime`.
- **Windows**: libc-free Win32 dedicated high-resolution sampler thread with on-CPU
  `QueryThreadCycleTime` / `GetThreadTimes` filtering, TEB-bounded deadlock-free
  `SuspendThread` / `GetThreadContext` unwinding, `K32EnumProcessModules` mappings,
  PE/COFF + Export Directory symbolization, and `RtlQueryPerformanceCounter` /
  `RtlGetSystemTimePrecise` timestamps.
- **FreeBSD / NetBSD / OpenBSD / DragonFly**: POSIX `SIGPROF` + `ITIMER_PROF`
  (using NetBSD's versioned `__sigaction14` / `__setitimer50` / `__clock_gettime50` ABI),
  `dl_iterate_phdr` mappings, and ELF64 symbolization.

Components:
- `Profile` / `ProfileBuilder`: data-oriented protobuf + gzip encoder with cross-OS
  mapping discovery, lock-free native symbolization (ELF64, Mach-O 64, PE/COFF + Exports,
  graceful hex fallback when stripped), and `formatTop` text reporting.
- `CpuProfile`: zero-privilege CPU sampler with a lock-free static BSS ring buffer and
  safe monotonic frame-pointer unwinding on verified `[0]=prev_fp, [1]=ret_addr` ABIs
  (`x86`, `x86_64`, `aarch64`) when frame pointers are enabled. Works under
  `perf_event_paranoid=4` and inside unprivileged containers.
- `AllocProfiler`: thread-safe `std.mem.Allocator` wrapper tracking `alloc_objects`,
  `alloc_space`, `inuse_objects`, and `inuse_space` per call stack in exact (100%) or
  Go-style Poisson byte-interval sampled mode with zero float dependency.

## Index

- [const max_stack_depth](#const-max_stack_depth)
- [func checkedElfTableRange](#func-checkedelftablerange)
- [func computePieLoadBias](#func-computepieloadbias)
- [func lookupSymbol](#func-lookupsymbol)
- [func parseElf64Symbols](#func-parseelf64symbols)
- [func parseMachO64Symbols](#func-parsemacho64symbols)
- [func parsePeCoffSymbols](#func-parsepecoffsymbols)
- [func walkFramePointersBounded](#func-walkframepointersbounded)
- [func walkFramePointers](#func-walkframepointers)
- [type ValueType](#type-valuetype)
- [type Sample](#type-sample)
- [type Mapping](#type-mapping)
- [type Line](#type-line)
- [type Location](#type-location)
- [type Function](#type-function)
- [type Profile](#type-profile)
  - [func Profile.deinit](#func-profiledeinit)
  - [func Profile.string](#func-profilestring)
  - [func Profile.writePb](#func-profilewritepb)
  - [func Profile.writePbGz](#func-profilewritepbgz)
  - [func Profile.writeFile](#func-profilewritefile)
  - [func Profile.formatTop](#func-profileformattop)
- [type ProfileBuilder](#type-profilebuilder)
  - [func ProfileBuilder.init](#func-profilebuilderinit)
  - [func ProfileBuilder.deinit](#func-profilebuilderdeinit)
  - [func ProfileBuilder.internString](#func-profilebuilderinternstring)
  - [func ProfileBuilder.string](#func-profilebuilderstring)
  - [func ProfileBuilder.addSampleType](#func-profilebuilderaddsampletype)
  - [func ProfileBuilder.setPeriod](#func-profilebuildersetperiod)
  - [func ProfileBuilder.setTimeNanos](#func-profilebuildersettimenanos)
  - [func ProfileBuilder.setDurationNanos](#func-profilebuildersetdurationnanos)
  - [func ProfileBuilder.addMapping](#func-profilebuilderaddmapping)
  - [func ProfileBuilder.addFunction](#func-profilebuilderaddfunction)
  - [func ProfileBuilder.addLocation](#func-profilebuilderaddlocation)
  - [func ProfileBuilder.addSample](#func-profilebuilderaddsample)
  - [func ProfileBuilder.finish](#func-profilebuilderfinish)
- [type ElfRange](#type-elfrange)
- [type SymbolEntry](#type-symbolentry)
- [type WinThreadTracker](#type-winthreadtracker)
  - [const WinThreadTracker.capacity](#const-winthreadtrackercapacity)
  - [type WinThreadTracker.Entry](#type-winthreadtrackerentry)
  - [func WinThreadTracker.shouldSample](#func-winthreadtrackershouldsample)
- [type CpuProfile](#type-cpuprofile)
  - [type CpuProfile.Options](#type-cpuprofileoptions)
  - [const CpuProfile.StartError](#const-cpuprofilestarterror)
  - [const CpuProfile.StopError](#const-cpuprofilestoperror)
  - [func CpuProfile.isOsSupported](#func-cpuprofileisossupported)
  - [func CpuProfile.isSupported](#func-cpuprofileissupported)
  - [func CpuProfile.start](#func-cpuprofilestart)
  - [func CpuProfile.stop](#func-cpuprofilestop)
- [type AllocProfiler](#type-allocprofiler)
  - [type AllocProfiler.Options](#type-allocprofileroptions)
  - [type AllocProfiler.Totals](#type-allocprofilertotals)
  - [func AllocProfiler.init](#func-allocprofilerinit)
  - [func AllocProfiler.deinit](#func-allocprofilerdeinit)
  - [func AllocProfiler.allocator](#func-allocprofilerallocator)
  - [func AllocProfiler.stats](#func-allocprofilerstats)
  - [func AllocProfiler.snapshot](#func-allocprofilersnapshot)

## Constants

### const `max_stack_depth`

```zest
pub const max_stack_depth: usize = 64
```

Maximum stack frames captured per CPU or allocation sample.

`src: lib/std/zest/pprof.zig:50`

## Functions

### func `checkedElfTableRange`

```zest
pub fn checkedElfTableRange(offset: u64, count: u64, entsize: u64, data_len: usize) ?ElfRange
```

Overflow-checked byte range validation for a binary table (`offset + count * entsize <= data_len`).

Why: corrupt or adversarial binary headers can supply `u64` offsets, entry counts, or entry sizes
whose sum or product wraps around 64-bit arithmetic; using checked `std.math.mul`/`add`
guarantees every subsequent slice into `data` is in bounds without panic or wraparound.

`src: lib/std/zest/pprof.zig:1266`

### func `computePieLoadBias`

```zest
pub fn computePieLoadBias(
    builder: *const ProfileBuilder,
    exe_path: []const u8,
    ph_vaddr: u64,
    ph_offset: u64,
) ?u64
```

Computes the PIE relocation load bias for an executable `PT_LOAD` segment `(ph_vaddr, ph_offset)`
by finding the mapping in `builder` whose path matches `exe_path` and whose mapped file range
`[m.file_offset, m.file_offset + (m.memory_limit - m.memory_start))` covers `ph_offset`.

How: for any byte at file offset `ph_offset`, its runtime address is
`m.memory_start + (ph_offset - m.file_offset)`, while its link-time virtual address is
`ph_vaddr`; subtracting gives `load_bias = (m.memory_start -% m.file_offset) -% (ph_vaddr -% ph_offset)`.

`src: lib/std/zest/pprof.zig:1283`

### func `lookupSymbol`

```zest
pub fn lookupSymbol(syms: []const SymbolEntry, addr: u64) ?[]const u8
```

Binary-searches a `start`-sorted slice of `SymbolEntry` in O(log N) for the symbol
whose half-open runtime address range `[start, end)` contains `addr`, or returns `null`.

`src: lib/std/zest/pprof.zig:1312`

### func `parseElf64Symbols`

```zest
pub fn parseElf64Symbols(
    gpa: Allocator,
    elf_bytes: []const u8,
    load_bias: u64,
    out_syms: *std.ArrayList(SymbolEntry),
) Allocator.Error!void
```

Pure, OS-independent ELF64 symbol parser extracting sorted `STT_FUNC` entries from
`.symtab`/`.strtab` (falling back to `.dynsym`/`.dynstr` when stripped) with `load_bias`
applied to every symbol address.

All offsets, counts, and strides are overflow-checked via `checkedElfTableRange` so
truncated or adversarial ELF files return cleanly with zero panics.

`src: lib/std/zest/pprof.zig:1377`

### func `parseMachO64Symbols`

```zest
pub fn parseMachO64Symbols(
    gpa: Allocator,
    macho_bytes: []const u8,
    vmaddr_slide: i64,
    out_syms: *std.ArrayList(SymbolEntry),
) Allocator.Error!void
```

Pure, OS-independent Mach-O 64-bit symbol parser extracting sorted section symbols from
`LC_SYMTAB` (`nlist_64`), handling both thin `MH_MAGIC_64` and universal (fat) binaries.

How:
- Rejects `N_STAB` debug records and undefined symbols (`(n_type & N_TYPE) != N_SECT`).
- Strips a single leading `'_'` (Darwin C/Zig/Zest ABI symbol prefix) for clean display.
- Applies signed ASLR `vmaddr_slide` to every `n_value` and clamps neighbor-synthesized
  symbol ranges to the slid `__TEXT` segment limit.

`src: lib/std/zest/pprof.zig:1447`

### func `parsePeCoffSymbols`

```zest
pub fn parsePeCoffSymbols(
    gpa: Allocator,
    pe_bytes: []const u8,
    runtime_image_base: u64,
    out_syms: *std.ArrayList(SymbolEntry),
) Allocator.Error!void
```

Pure, OS-independent PE32 / PE32+ symbol parser supporting both the COFF symbol table
(MinGW/Zig/Zest unstripped binaries, inline 8-byte names + COFF string table) and the
PE Export Directory fallback (stripped / MSVC binaries and DLLs).

When `runtime_image_base != 0`, symbol addresses are relocated to `runtime_image_base + rva`
(accounting for Windows ASLR); otherwise the PE optional header's preferred `ImageBase` is used.

`src: lib/std/zest/pprof.zig:1587`

### func `walkFramePointersBounded`

```zest
pub fn walkFramePointersBounded(
    first_pc: usize,
    start_fp: usize,
    sp: usize,
    stack_lo: usize,
    stack_hi: usize,
    out_pcs: []usize,
) usize
```

Walks the native frame-pointer chain starting from `(first_pc, start_fp)` bounded by `sp`
and optional explicit `[stack_lo, stack_hi)` stack limits into `out_pcs`, returning the
number of PCs written.

Safety invariants (critical inside POSIX `SIGPROF` handlers and Windows suspended-thread
sampling windows):
- Zero allocations, zero locks, zero syscalls, zero DWARF/debug-info calls.
- Only dereferences frame pointers on verified `[0] = prev_fp, [1] = ret_addr` ABIs
  (`x86`, `x86_64`, `aarch64`) when `!builtin.omit_frame_pointer`; otherwise records
  `first_pc` alone.
- When `stack_lo != 0 or stack_hi != 0` (such as a Windows thread's TEB `StackLimit` and
  `StackBase`), refuses every frame read outside `[stack_lo, stack_hi - 2*sizeof(usize)]`,
  preventing access violations when unwinding another thread's stack.
- Enforces strict monotonic upward stack progression (`next_fp > fp and
  next_fp - fp < 1 MiB`) so omitted or corrupted frame pointers terminate immediately.

`src: lib/std/zest/pprof.zig:2164`

### func `walkFramePointers`

```zest
pub fn walkFramePointers(first_pc: usize, start_fp: usize, sp: usize, out_pcs: []usize) usize
```

Convenience wrapper around `walkFramePointersBounded` using heuristic `sp` bounds
(`stack_lo = 0, stack_hi = 0`).

`src: lib/std/zest/pprof.zig:2204`

## Types

### type `ValueType`

```zest
pub const ValueType = struct
```

A `(type, unit)` pair stored as indices into `Profile.string_table`, matching
`perftools.profiles.ValueType`.

`src: lib/std/zest/pprof.zig:54`

### type `Sample`

```zest
pub const Sample = struct
```

An aggregated stack sample referencing spans in `Profile.sample_loc_ids` (leaf-first)
and `Profile.sample_values`.

`src: lib/std/zest/pprof.zig:70`

### type `Mapping`

```zest
pub const Mapping = struct
```

An executable memory mapping (typically parsed from `/proc/self/maps` on Linux),
matching `perftools.profiles.Mapping`.

`src: lib/std/zest/pprof.zig:79`

### type `Line`

```zest
pub const Line = struct
```

Source line attribution within a `Location`, matching `perftools.profiles.Line`.

`src: lib/std/zest/pprof.zig:96`

### type `Location`

```zest
pub const Location = struct
```

A unique instruction address observed in samples, matching `perftools.profiles.Location`.

`src: lib/std/zest/pprof.zig:104`

### type `Function`

```zest
pub const Function = struct
```

Symbol metadata for a function, matching `perftools.profiles.Function`.

`src: lib/std/zest/pprof.zig:117`

### type `Profile`

```zest
pub const Profile = struct
```

Owned, self-contained `pprof` profile stored in flat contiguous arrays.

Created by `ProfileBuilder.finish()`, `CpuProfile.stop()`, or `AllocProfiler.snapshot()`.
Supports emitting uncompressed protobuf (`writePb`), gzipped `.pb.gz` (`writePbGz`),
writing directly to disk (`writeFile`), and formatting a Go-style `pprof -top` table
(`formatTop`). Call `deinit()` to release all backing storage with zero leaks.

`src: lib/std/zest/pprof.zig:229`

#### func `Profile.deinit`

```zest
pub fn deinit(self: *Profile) void
```

Releases all memory owned by this `Profile`.

`src: lib/std/zest/pprof.zig:253`

#### func `Profile.string`

```zest
pub fn string(self: *const Profile, idx: i64) []const u8
```

Returns the string stored at `idx` in `string_table`, or `""` if out of range.
Per the pprof specification, index `0` is always `""`.

`src: lib/std/zest/pprof.zig:269`

#### func `Profile.writePb`

```zest
pub fn writePb(self: *const Profile, w: *Writer) Writer.Error!void
```

Encodes the profile in uncompressed `perftools.profiles.Profile` protobuf wire format.

`src: lib/std/zest/pprof.zig:278`

#### func `Profile.writePbGz`

```zest
pub fn writePbGz(self: *const Profile, w: *Writer) (Writer.Error || Allocator.Error)!void
```

Encodes the profile as an RFC 1952 gzip-compressed `.pb.gz` stream compatible
with `go tool pprof`.

Allocates the ~224 KiB `flate.Compress` state and its 64 KiB sliding window on
`self.gpa` so callers with small stacks never risk stack overflow, and buffers
through an intermediate `Writer.Allocating` so `flate.Compress`'s minimum output
buffer invariant (`output.buffer.len > 8`) is always satisfied.

`src: lib/std/zest/pprof.zig:389`

#### func `Profile.writeFile`

```zest
pub fn writeFile(self: *const Profile, io: std.Io, path: []const u8) !void
```

Writes the gzip-compressed `.pb.gz` profile directly to `path` via `std.Io`.

`src: lib/std/zest/pprof.zig:412`

#### func `Profile.formatTop`

```zest
pub fn formatTop(self: *const Profile, w: *Writer, max_entries: usize) !void
```

Formats a Go-style `pprof -top` summary table sorted descending by flat value
(breaking ties by cumulative value), using sample value index `0` (e.g. `samples`
for CPU profiles or `alloc_objects` / primary metric for heap profiles).

`src: lib/std/zest/pprof.zig:432`

### type `ProfileBuilder`

```zest
pub const ProfileBuilder = struct
```

Incremental builder for constructing a `Profile` with string interning and flat pools.

Guarantees `string_table[0] == ""` on initialization as required by `profile.proto`.

`src: lib/std/zest/pprof.zig:516`

#### func `ProfileBuilder.init`

```zest
pub fn init(gpa: Allocator) Allocator.Error!ProfileBuilder
```

Creates a new `ProfileBuilder` and seeds `string_table[0] = ""`.

`src: lib/std/zest/pprof.zig:574`

#### func `ProfileBuilder.deinit`

```zest
pub fn deinit(self: *ProfileBuilder) void
```

Frees any builder-owned memory not transferred via `finish()`.

`src: lib/std/zest/pprof.zig:583`

#### func `ProfileBuilder.internString`

```zest
pub fn internString(self: *ProfileBuilder, s: []const u8) Allocator.Error!i64
```

Interns `s` into `string_table` and returns its stable index.

`src: lib/std/zest/pprof.zig:598`

#### func `ProfileBuilder.string`

```zest
pub fn string(self: *const ProfileBuilder, idx: i64) []const u8
```

Returns the interned string at `idx`, or `""` if out of bounds.

`src: lib/std/zest/pprof.zig:622`

#### func `ProfileBuilder.addSampleType`

```zest
pub fn addSampleType(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8) Allocator.Error!void
```

Appends a `(type_name, unit_name)` column definition to `sample_type`.

`src: lib/std/zest/pprof.zig:631`

#### func `ProfileBuilder.setPeriod`

```zest
pub fn setPeriod(self: *ProfileBuilder, type_name: []const u8, unit_name: []const u8, period: i64) Allocator.Error!void
```

Sets the profile's sampling period type and interval value.

`src: lib/std/zest/pprof.zig:638`

#### func `ProfileBuilder.setTimeNanos`

```zest
pub fn setTimeNanos(self: *ProfileBuilder, nanos: i64) void
```

Sets the profile's collection timestamp in Unix nanoseconds.

`src: lib/std/zest/pprof.zig:647`

#### func `ProfileBuilder.setDurationNanos`

```zest
pub fn setDurationNanos(self: *ProfileBuilder, nanos: i64) void
```

Sets the profile's collection duration in nanoseconds.

`src: lib/std/zest/pprof.zig:652`

#### func `ProfileBuilder.addMapping`

```zest
pub fn addMapping(
        self: *ProfileBuilder,
        memory_start: u64,
        memory_limit: u64,
        file_offset: u64,
        filename: []const u8,
    ) Allocator.Error!u64
```

Adds a memory mapping and returns its 1-based `Mapping.id`.

`src: lib/std/zest/pprof.zig:657`

#### func `ProfileBuilder.addFunction`

```zest
pub fn addFunction(
        self: *ProfileBuilder,
        name: []const u8,
        system_name: []const u8,
        filename: []const u8,
        start_line: i64,
    ) Allocator.Error!u64
```

Adds a function symbol entry and returns its 1-based `Function.id`.

`src: lib/std/zest/pprof.zig:680`

#### func `ProfileBuilder.addLocation`

```zest
pub fn addLocation(
        self: *ProfileBuilder,
        mapping_id: u64,
        address: u64,
        function_id: u64,
        line_no: i64,
    ) Allocator.Error!u64
```

Adds a location referencing `mapping_id`, `address`, and optional `(function_id, line_no)`,
returning its 1-based `Location.id`.

`src: lib/std/zest/pprof.zig:703`

#### func `ProfileBuilder.addSample`

```zest
pub fn addSample(
        self: *ProfileBuilder,
        location_ids: []const u64,
        values: []const i64,
    ) Allocator.Error!void
```

Appends a sample with leaf-first `location_ids` and `values` matching `sample_types`.

`src: lib/std/zest/pprof.zig:731`

#### func `ProfileBuilder.finish`

```zest
pub fn finish(self: *ProfileBuilder) Allocator.Error!Profile
```

Transfers ownership of all flat buffers into an immutable `Profile`.
The builder's `deinit()` remains safe to call afterwards.

`src: lib/std/zest/pprof.zig:750`

### type `ElfRange`

```zest
pub const ElfRange = struct
```

Half-open byte range `[start, end)` validated against a binary buffer's length.

`src: lib/std/zest/pprof.zig:1256`

### type `SymbolEntry`

```zest
pub const SymbolEntry = struct
```

A resolved function symbol covering runtime virtual address range `[start, end)`.
`name` borrows directly from the backing binary buffer passed to `parse*Symbols`.

`src: lib/std/zest/pprof.zig:1304`

### type `WinThreadTracker`

```zest
pub const WinThreadTracker = struct
```

Fixed-capacity, allocation-free per-thread CPU progress tracker used by the Windows
`CpuProfile` sampler to skip idle/blocked threads while avoiding dead-thread saturation,
`tid % 256` collision livelocks (Windows TIDs are multiples of 4), recycled-TID misreads,
and thrashing when more than 256 threads are simultaneously active.

How:
- Each slot records `(tid, last_work, last_seen_tick)` where `tick` increments once per
  `CreateToolhelp32Snapshot` sweep.
- On hit: refreshes `last_seen_tick`, updates `last_work`, and returns `true` only when
  `cur_work > prev_work` (a smaller `cur_work` indicates a recycled TID and re-seeds cleanly).
- On miss when full: reclaims the stalest slot with `last_seen_tick < tick` (an exited
  thread not present in the current sweep). If all 256 slots were already seen during the
  *current* tick (>256 live threads), falls back to `cur_work > 0` without evicting live slots.

`src: lib/std/zest/pprof.zig:2268`

#### const `WinThreadTracker.capacity`

```zest
pub const capacity: usize = 256
```

`src: lib/std/zest/pprof.zig:2269`

#### type `WinThreadTracker.Entry`

```zest
pub const Entry = struct
```

`src: lib/std/zest/pprof.zig:2271`

#### func `WinThreadTracker.shouldSample`

```zest
pub fn shouldSample(self: *WinThreadTracker, tid: u32, cur_work: u64, tick: u64) bool
```

Evaluates whether thread `tid` with cumulative CPU work `cur_work` on sweep `tick`
made forward CPU progress and should be sampled.

`src: lib/std/zest/pprof.zig:2282`

### type `CpuProfile`

```zest
pub const CpuProfile = struct
```

Zero-privilege cross-OS CPU profiler.

Platform backends:
- **Linux**: raw `SIGPROF` + `ITIMER_PROF` syscalls (zero libc, works under
  `perf_event_paranoid = 4` and unprivileged containers).
- **macOS & BSDs (`freebsd`, `netbsd`, `openbsd`, `dragonfly`)**: POSIX `std.c.sigaction` +
  `setitimer(ITIMER_PROF)` (versioned `__sigaction14`/`__setitimer50` on NetBSD). Why
  `SIGPROF`/`ITIMER_PROF` on macOS instead of Mach `thread_suspend`: matches Go's
  `runtime/pprof`, never suspends threads holding dyld/libmalloc locks (deadlock-impossible),
  and naturally samples only on-CPU time without polluting profiles with sleeping threads.
- **Windows**: dedicated high-resolution Win32 sampler thread (`CreateWaitableTimerExW`
  with `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` fallback to `CreateWaitableTimerW`, manual-reset
  stop event for instant `stop()` wakeup, `QueryThreadCycleTime` / `GetThreadTimes` delta
  filtering so sleeping threads are skipped, and deadlock-free TEB-bounded `SuspendThread` ->
  `GetThreadContext` -> `ResumeThread` sampling).

All backends publish into the same static BSS lock-free ring buffer (`g_slots`, per-slot
atomic state `0=free`, `1=writing`, `2=ready`) and share the exact same `ProfileBuilder`
aggregation, cross-OS mapping discovery, and native symbolization pipeline.

`src: lib/std/zest/pprof.zig:2358`

#### type `CpuProfile.Options`

```zest
pub const Options = struct
```

Configuration for `CpuProfile.start`.

`src: lib/std/zest/pprof.zig:2360`

#### const `CpuProfile.StartError`

```zest
pub const StartError = error{
        Unsupported,
        InvalidFrequency,
        AlreadyRunning,
        SigactionFailed,
        SetitimerFailed,
        SamplerThreadFailed,
    }
```

Errors returned when starting the sampling profiler fails.

`src: lib/std/zest/pprof.zig:2369`

#### const `CpuProfile.StopError`

```zest
pub const StopError = Allocator.Error || error{
        AlreadyStopped,
    }
```

Errors returned when stopping the profiler or finalizing the profile snapshot fails.

`src: lib/std/zest/pprof.zig:2379`

#### func `CpuProfile.isOsSupported`

```zest
pub fn isOsSupported(os_tag: std.Target.Os.Tag) bool
```

Returns `true` when `CpuProfile` has a native zero-privilege sampling backend for `os_tag`
(`linux`, `macos`, `windows`, `freebsd`, `netbsd`, `openbsd`, `dragonfly`).

`src: lib/std/zest/pprof.zig:2385`

#### func `CpuProfile.isSupported`

```zest
pub fn isSupported() bool
```

Returns `true` when `CpuProfile` has a native zero-privilege sampling backend on the
current target OS (`linux`, `macos`, `windows`, `freebsd`, `netbsd`, `openbsd`, `dragonfly`).

`src: lib/std/zest/pprof.zig:2394`

#### func `CpuProfile.start`

```zest
pub fn start(gpa: Allocator, options: Options) StartError!CpuProfile
```

Starts CPU sampling at `options.hz` using the current target OS's native backend.

Rejects invalid frequencies (`< 1` or `> 4000`), concurrent active profilers
(`error.AlreadyRunning`), and unsupported target OSes (`error.Unsupported`).

`src: lib/std/zest/pprof.zig:2501`

#### func `CpuProfile.stop`

```zest
pub fn stop(self: *CpuProfile) StopError!Profile
```

Stops CPU sampling cleanly, drains any in-flight signal handler or sampler thread,
aggregates all captured stacks, discovers executable mappings, symbolizes PCs, and
returns an owned `Profile`.

`src: lib/std/zest/pprof.zig:2638`

### type `AllocProfiler`

```zest
pub const AllocProfiler = struct
```

Thread-safe `std.mem.Allocator` wrapper that tracks Go-style heap profiles per call stack.

Tracks all 4 standard Go pprof heap metrics:
1. `alloc_objects` (`count`)
2. `alloc_space` (`bytes`)
3. `inuse_objects` (`count`)
4. `inuse_space` (`bytes`)

Modes:
- `sample_rate == 0`: exact 100% accounting of every `alloc`, `resize`, `remap`, and `free`.
- `sample_rate > 0`: Go-style Poisson/geometric byte-interval sampling (e.g. `512 * 1024`)
  using a deterministic integer xorshift64* PRNG with zero float dependency.

All internal tracking tables allocate directly from `backing`, never re-entering
`AllocProfiler`, guaranteeing freedom from infinite recursion.

`src: lib/std/zest/pprof.zig:3073`

#### type `AllocProfiler.Options`

```zest
pub const Options = struct
```

Configuration for `AllocProfiler.init`.

`src: lib/std/zest/pprof.zig:3075`

#### type `AllocProfiler.Totals`

```zest
pub const Totals = struct
```

Aggregate heap counters across all recorded call stacks.

`src: lib/std/zest/pprof.zig:3088`

#### func `AllocProfiler.init`

```zest
pub fn init(backing: Allocator, options: Options) AllocProfiler
```

Initializes an `AllocProfiler` wrapping `backing`.

`src: lib/std/zest/pprof.zig:3163`

#### func `AllocProfiler.deinit`

```zest
pub fn deinit(self: *AllocProfiler) void
```

Releases all internal tracking tables back to `self.backing`.

`src: lib/std/zest/pprof.zig:3181`

#### func `AllocProfiler.allocator`

```zest
pub fn allocator(self: *AllocProfiler) Allocator
```

Returns the instrumented `std.mem.Allocator` interface.

`src: lib/std/zest/pprof.zig:3191`

#### func `AllocProfiler.stats`

```zest
pub fn stats(self: *AllocProfiler) Totals
```

Returns aggregate `alloc_objects`, `alloc_space`, `inuse_objects`, and `inuse_space`.

`src: lib/std/zest/pprof.zig:3209`

#### func `AllocProfiler.snapshot`

```zest
pub fn snapshot(self: *AllocProfiler, gpa: Allocator) Allocator.Error!Profile
```

Builds a standard Go-compatible heap `Profile` snapshot containing all 4 sample types
(`alloc_objects`, `alloc_space`, `inuse_objects`, `inuse_space`).

Copies the stack records under the mutex and releases the lock before performing
symbolization so concurrent allocations on other threads are never stalled by ELF I/O.

`src: lib/std/zest/pprof.zig:3228`

