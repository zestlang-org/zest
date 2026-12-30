# `std.zest.arena`

> Source: `lib/std/zest/arena.zig` &middot; [All API packages](README.md)

## Overview

First-class, data-oriented, chunked bump allocator (`std.zest.Arena`) with
compile-time scope-bound borrows in Core `.zest` (`-fzest`).

Why: Request handlers, parsers, and ported C context pools need O(1)
bump allocation and O(1) bulk `reset()` / `deinit()` without paying per-object
free overhead or risking use-after-reset / use-after-deinit bugs.

How:
- All alignment rounding, cursor bump checks, checked size multiplication, and
  geometric chunk growth live in pure Core `.zest` (`arena_math.zest`).
- Each backing chunk is a single `backing.rawAlloc` slab with an inline
  `ChunkHeader` at offset 0 so metadata and payload share one allocation and
  OOM paths can never partially leak a header.
- Allocation methods (`create`, `alloc`, `dupe`, `dupeZ`, `allocBytes`) enforce
  `!std.zest.typeRequiresOwnedDeinit(T)` at comptime so affine heap Owners can
  never be silently leaked inside an arena.
- In Core `.zest`, the compiler models each allocation call as a disjoint
  `.arena_alloc(inst)` borrow tied to `self`, allowing multiple allocations to
  coexist and mutate independently while statically rejecting any use across
  `reset()`, `deinit()`, or scope escape (`dangling_return`).

## Index

- [const ArenaStats](#const-arenastats)
- [type Arena](#type-arena)
  - [func Arena.init](#func-arenainit)
  - [func Arena.initWithCapacity](#func-arenainitwithcapacity)
  - [func Arena.deinit](#func-arenadeinit)
  - [func Arena.reset](#func-arenareset)
  - [func Arena.create](#func-arenacreate)
  - [func Arena.alloc](#func-arenaalloc)
  - [func Arena.dupe](#func-arenadupe)
  - [func Arena.dupeZ](#func-arenadupez)
  - [func Arena.allocBytes](#func-arenaallocbytes)
  - [func Arena.bytesUsed](#func-arenabytesused)
  - [func Arena.capacity](#func-arenacapacity)
  - [func Arena.chunkCount](#func-arenachunkcount)
  - [func Arena.stats](#func-arenastats)
  - [func Arena.allocator](#func-arenaallocator)

## Constants

### const `ArenaStats`

```zest
pub const ArenaStats = math.ArenaStats
```

Snapshot of `Arena` memory utilization.

`src: lib/std/zest/arena.zig:27`

## Types

### type `Arena`

```zest
pub const Arena = struct
```

Chunked bump allocator backed by a parent `std.mem.Allocator`.

Why: Provides O(1) bump allocation for plain `Value` types with O(1) steady-state
`reset()` and compile-time scope-bound borrow enforcement in Core `.zest`.

How: Maintains an intrusive singly-linked list of inline-header slabs allocated
from `backing`. `reset()` rewinds the bump cursor to the start of the original
first chunk and releases any overflow chunks; `deinit()` frees every chunk.

`src: lib/std/zest/arena.zig:37`

**Example — Bump allocate values and reset** (`lib/std/zest/arena.zig:374`)

```zest
const gpa = std.testing.allocator;
var arena = Arena.init(gpa);
defer arena.deinit();

const greeting = try arena.dupe(u8, "hello, zest");
try std.testing.expectEqualStrings("hello, zest", greeting);
arena.reset();
try std.testing.expectEqual(@as(usize, 0), arena.stats().used_bytes);
```

#### func `Arena.init`

```zest
pub fn init(backing: std.mem.Allocator) Arena
```

Initializes an empty `Arena` backed by `backing`. Performs zero heap
allocations until the first non-empty allocation request.

`src: lib/std/zest/arena.zig:60`

#### func `Arena.initWithCapacity`

```zest
pub fn initWithCapacity(backing: std.mem.Allocator, initial_bytes: usize) std.mem.Allocator.Error!Arena
```

Initializes an `Arena` with a pre-allocated first chunk capable of holding
at least `initial_bytes` of payload. If `initial_bytes == 0`, behaves like `init`.

`src: lib/std/zest/arena.zig:68`

#### func `Arena.deinit`

```zest
pub fn deinit(self: *Arena) void
```

Releases every chunk held by this arena back to `backing`.

`src: lib/std/zest/arena.zig:93`

#### func `Arena.reset`

```zest
pub fn reset(self: *Arena) void
```

Resets the arena for reuse, invalidating all prior arena borrows at compile
time in Core `.zest`.

In the common single-chunk steady state this is O(1) with zero frees or
allocations. If overflow chunks were allocated, they are freed back to
`backing` while the original first chunk is retained for reuse.

`src: lib/std/zest/arena.zig:114`

#### func `Arena.create`

```zest
pub fn create(self: *Arena, comptime T: type, value: T) std.mem.Allocator.Error!*T
```

Allocates and initializes a single `T` inside the arena, returning a
scope-bound `*T` borrowing `self`.

Rejects affine heap `Owner` types at comptime so they cannot leak on
`reset()` / `deinit()`.

`src: lib/std/zest/arena.zig:147`

#### func `Arena.alloc`

```zest
pub fn alloc(self: *Arena, comptime T: type, n: usize) std.mem.Allocator.Error![]T
```

Allocates a zero-initialized slice of `n` elements of type `T` inside the
arena, returning a scope-bound `[]T` borrowing `self`. Never returns
uninitialized memory, and validates at comptime via `std.mem.zeroes(T)`
that `T` has a valid zero/sentinel representation.

`src: lib/std/zest/arena.zig:164`

#### func `Arena.dupe`

```zest
pub fn dupe(self: *Arena, comptime T: type, src: []const T) std.mem.Allocator.Error![]T
```

Copies `src` into the arena and returns a mutable scope-bound `[]T`
borrowing `self`.

`src: lib/std/zest/arena.zig:183`

#### func `Arena.dupeZ`

```zest
pub fn dupeZ(self: *Arena, comptime T: type, src: []const T) std.mem.Allocator.Error![:0]T
```

Copies `src` into the arena with a trailing `0` sentinel element and
returns a mutable scope-bound `[:0]T` borrowing `self`.

`src: lib/std/zest/arena.zig:201`

#### func `Arena.allocBytes`

```zest
pub fn allocBytes(self: *Arena, n: usize) std.mem.Allocator.Error![]u8
```

Allocates `n` zero-initialized bytes inside the arena, returning a
scope-bound `[]u8` borrowing `self`.

`src: lib/std/zest/arena.zig:222`

#### func `Arena.bytesUsed`

```zest
pub fn bytesUsed(self: *const Arena) usize
```

Returns the total live bytes handed out since initialization or last `reset()`.

`src: lib/std/zest/arena.zig:227`

#### func `Arena.capacity`

```zest
pub fn capacity(self: *const Arena) usize
```

Returns the total usable payload capacity across all currently held chunks.

`src: lib/std/zest/arena.zig:232`

#### func `Arena.chunkCount`

```zest
pub fn chunkCount(self: *const Arena) usize
```

Returns the number of currently held backing chunks.

`src: lib/std/zest/arena.zig:237`

#### func `Arena.stats`

```zest
pub fn stats(self: *const Arena) ArenaStats
```

Returns a snapshot of `(bytes_used, capacity, chunk_count)`.

`src: lib/std/zest/arena.zig:242`

#### func `Arena.allocator`

```zest
pub fn allocator(self: *Arena) std.mem.Allocator
```

Returns a `std.mem.Allocator` interface backed by this `Arena` for
`.zig` substrate code. Forbidden in Core `.zest` (`zest.core.raw_alloc`)
so raw heap pointers cannot escape compile-time scope-bound tracking.

`src: lib/std/zest/arena.zig:253`

