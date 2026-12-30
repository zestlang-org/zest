# `std.zest.slot_map_arena`

> Source: `lib/std/zest/slot_map_arena.zig` &middot; [All API packages](README.md)

## Overview

Audited growable SoA arena shell for `std.zest.SlotMap(T)`.

Why: All generational handle packing (`Handle(T)`), `SlotMeta` state
transitions, ABA-proof generation retirement, capacity bounds, disjointness
checks, and cursor scanning live in 100% Core `.zest` (`slot_map.zest`).
This thin `.zig` container facade provides the stdlib heap-owner container
plumbing (`deinitOwnedList`, OOM-atomic pre-reservation, `get`/`getMut`/
`getTwoMut`, and `swap` for arbitrary `Value` and `Owner` element types),
mirroring `Box(T)`, `OwnedSlice(T)`, and `Uring`.

How:
- Stores `meta: ArrayListUnmanaged(SlotMeta)` (2B/slot), `values: ArrayListUnmanaged(?T)`,
  and `free_slots: ArrayListUnmanaged(u32)` in separate SoA buffers.
- Maintains the invariant `free_slots.capacity >= values.items.len` via
  pre-reservation in `insert` so `remove` and `clearRetainingCapacity` never
  allocate when recycling slots.
- Rolls back initial allocations on OOM when `self` started `.empty` so
  failed first inserts leave zero heap allocations behind.

## Index

- [const Handle](#const-handle)
- [type SlotMap](#type-slotmap)
  - [const SlotMap.Child](#const-slotmapchild)
  - [type SlotMap.TwoMut](#type-slotmaptwomut)
  - [const SlotMap.empty](#const-slotmapempty)
  - [func SlotMap.init](#func-slotmapinit)
  - [func SlotMap.deinit](#func-slotmapdeinit)
  - [func SlotMap.insert](#func-slotmapinsert)
  - [func SlotMap.remove](#func-slotmapremove)
  - [func SlotMap.contains](#func-slotmapcontains)
  - [func SlotMap.count](#func-slotmapcount)
  - [func SlotMap.get](#func-slotmapget)
  - [func SlotMap.getMut](#func-slotmapgetmut)
  - [func SlotMap.getTwoMut](#func-slotmapgettwomut)
  - [func SlotMap.swap](#func-slotmapswap)
  - [func SlotMap.clearRetainingCapacity](#func-slotmapclearretainingcapacity)
  - [func SlotMap.nextHandle](#func-slotmapnexthandle)

## Constants

### const `Handle`

```zest
pub const Handle = core.Handle
```

Typed 32-bit generational handle (`index: u20`, `gen: u12`) from `slot_map.zest`.

`src: lib/std/zest/slot_map_arena.zig:25`

## Types

### type `SlotMap`

```zest
pub fn SlotMap(comptime T: type) type
```

Data-oriented generational handle arena (`Owner` universe) with ABA protection
and recursive `Owner` teardown.

Why: Enables O(1) insert/remove/lookup, borrow-free handle iteration (`nextHandle`),
and safe cyclic graphs (`parent: ?Handle(Node)`, `children: ArrayListUnmanaged(Handle(Node))`)
inside Core `.zest` without raw pointers or reference-cycle leaks.

How: Delegates all generational validation, retirement, capacity bounds,
disjointness proofs, and cursor scanning to the `-fzest`-verified `slot_map.zest`
engine while managing SoA `ArrayListUnmanaged` backing storage and recursive
`std.zest.deinitOwned` cleanup.

`src: lib/std/zest/slot_map_arena.zig:38`

#### const `SlotMap.Child`

```zest
pub const Child = T
```

Element type owned by this `SlotMap` (inspected by `std.zest.deinitOwned`).

`src: lib/std/zest/slot_map_arena.zig:43`

#### type `SlotMap.TwoMut`

```zest
pub const TwoMut = struct
```

Pair of simultaneous disjoint mutable pointers returned by `getTwoMut`.

`src: lib/std/zest/slot_map_arena.zig:46`

#### const `SlotMap.empty`

```zest
pub const empty: Self = .{}
```

Empty zero-allocation `SlotMap(T)` constant.

`src: lib/std/zest/slot_map_arena.zig:57`

#### func `SlotMap.init`

```zest
pub fn init() Self
```

Initializes an empty `SlotMap(T)` with zero heap allocations.

`src: lib/std/zest/slot_map_arena.zig:60`

#### func `SlotMap.deinit`

```zest
pub fn deinit(self: *Self, alloc: std.mem.Allocator) void
```

Recursively destroys every live `T` (via `std.zest.deinitOwnedList` when
`T` owns heap resources) and frees all backing SoA buffers.

`src: lib/std/zest/slot_map_arena.zig:66`

#### func `SlotMap.insert`

```zest
pub fn insert(self: *Self, alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Handle(T)
```

Inserts `value` into a recycled free slot (zero allocation) or appends a
fresh slot at the tail, returning its generational `Handle(T)`.

Why: Pre-reserves `meta`, `values`, and `free_slots` BEFORE moving `value`
so `error.OutOfMemory` leaves both `self` and `value` intact with zero leaks
(including when `self` started `.empty` or `T` is an affine `Owner`).

How: Rejects `index > max_slot_index` (`maxInt(u20)`) with `error.OutOfMemory`
so 20-bit indices never truncate. On an `.empty` map, `errdefer` rolls back
earlier buffer allocations if a subsequent reservation fails.

`src: lib/std/zest/slot_map_arena.zig:83`

**Example — Insert and look up a generational handle** (`lib/std/zest/slot_map_arena.zig:260`)

```zest
const gpa = std.testing.allocator;
var map = SlotMap(u32).init();
defer map.deinit(gpa);

const h = try map.insert(gpa, 42);
try std.testing.expectEqual(@as(?u32, 42), map.getCopy(h));
try std.testing.expect(map.remove(gpa, h));
// Stale handle is safely rejected after removal.
try std.testing.expectEqual(@as(?u32, null), map.getCopy(h));
```

#### func `SlotMap.remove`

```zest
pub fn remove(self: *Self, handle: Handle(T)) ?T
```

Removes and returns the value referenced by `handle`, or `null` if `handle`
is invalid (`gen == 0`), out of range, unoccupied, or stale.

How: Moves `T` out so affine `Owner` elements transfer cleanly to the caller.
Delegates generation bump/retirement to `core.releaseOccupiedSlot`; retired
slots (`maxInt(u12)`) are withheld from `free_slots` so ABA wraparound is
impossible.

`src: lib/std/zest/slot_map_arena.zig:135`

#### func `SlotMap.contains`

```zest
pub fn contains(self: *const Self, handle: Handle(T)) bool
```

Returns `true` iff `handle` currently refers to a live slot in `self`.

`src: lib/std/zest/slot_map_arena.zig:151`

#### func `SlotMap.count`

```zest
pub fn count(self: *const Self) usize
```

Returns the number of currently live entries stored in `self`.

`src: lib/std/zest/slot_map_arena.zig:156`

#### func `SlotMap.get`

```zest
pub fn get(self: *const Self, handle: Handle(T)) ?*const T
```

Returns a shared borrowed pointer to the value referenced by `handle`, or
`null` if `handle` is invalid, out of range, unoccupied, or stale.

`src: lib/std/zest/slot_map_arena.zig:162`

#### func `SlotMap.getMut`

```zest
pub fn getMut(self: *Self, handle: Handle(T)) ?*T
```

Returns an exclusive mutable borrowed pointer to the value referenced by
`handle`, or `null` if `handle` is invalid, out of range, unoccupied, or stale.

`src: lib/std/zest/slot_map_arena.zig:173`

#### func `SlotMap.getTwoMut`

```zest
pub fn getTwoMut(self: *Self, a: Handle(T), b: Handle(T)) ?TwoMut
```

Returns simultaneous disjoint mutable pointers to two distinct live slots
`a` and `b`, or `null` if `a.index == b.index` or either handle is invalid/stale.

Why: Enables simultaneous mutable access to two nodes in the same arena (e.g.,
parent + child or two graph peers) without violating exclusive aliasing.

How: Validates distinctness (`a.index != b.index`) and both generations via
`core.areDistinctValidSlots` before indexing the two non-overlapping slots.

`src: lib/std/zest/slot_map_arena.zig:190`

#### func `SlotMap.swap`

```zest
pub fn swap(self: *Self, a: Handle(T), b: Handle(T)) bool
```

Swaps the values stored at two live slots `a` and `b` in place.

Returns `true` iff both handles are valid and live (when `a.eql(b)` and live,
performs a no-op and returns `true`). Returns `false` without mutating either
slot if either handle is invalid or stale.

`src: lib/std/zest/slot_map_arena.zig:207`

#### func `SlotMap.clearRetainingCapacity`

```zest
pub fn clearRetainingCapacity(self: *Self, alloc: std.mem.Allocator) void
```

Destroys every live entry (recursively via `std.zest.deinitOwned` when `T` is
an `Owner`), invalidates all previously issued handles by incrementing each
cleared live slot's generation (retiring slots at `maxInt(u12)`), and retains
allocated backing capacity for reuse.

`src: lib/std/zest/slot_map_arena.zig:224`

#### func `SlotMap.nextHandle`

```zest
pub fn nextHandle(self: *const Self, cursor: *usize) ?Handle(T)
```

Borrow-free handle iteration: advances `cursor.*` past empty/retired slots
and returns the next live `Handle(T)`, or `null` when iteration is complete.

Why: Returning a copyable 4-byte `Handle(T)` releases the shared borrow on
`self` immediately, allowing callers to safely call `getMut(h)` or `remove(h)`
inside a `while (map.nextHandle(&cursor)) |h|` loop.

`src: lib/std/zest/slot_map_arena.zig:250`

