# `std.zest.slot_map`

> Source: `lib/std/zest/slot_map.zest` &middot; [All API packages](README.md)

## Overview

Pure Core Zest (`.zest`) generational handle and slot metadata engine for
`std.zest.SlotMap(T)`.

Why: Isolating `Handle(T)`, `SlotMeta`, generational validation, ABA-proof
generation retirement, capacity bounds, borrow-free cursor scanning, and
disjoint-index proofs inside a 100% Core `.zest` module ensures the `-fzest`
static safety checker verifies every generational invariant with zero raw
pointers and zero unsafe escape hatches.

How:
- `Handle(T)` packs `(index: u20, gen: u12)` into 4 bytes with `gen == 0`
  permanently reserved as the invalid sentinel.
- `SlotMeta` packs `(gen: u12, occupied: bool)` into 2 bytes so hot metadata
  scans fit 32 slots per 64-byte cache line separate from cold `T` payloads.
- When a live slot reaches `max_gen` (`4095`), removal retires the slot
  (`gen = 0`, withheld from the freelist) instead of wrapping, making ABA
  collisions impossible.

## Index

- [const max_slot_index](#const-max_slot_index)
- [const max_gen](#const-max_gen)
- [func isValidSlot](#func-isvalidslot)
- [func canAllocateIndex](#func-canallocateindex)
- [func occupyFreeSlot](#func-occupyfreeslot)
- [func releaseOccupiedSlot](#func-releaseoccupiedslot)
- [func areDistinctValidSlots](#func-aredistinctvalidslots)
- [func nextLiveSlot](#func-nextliveslot)
- [type Handle](#type-handle)
  - [const Handle.Tag](#const-handletag)
  - [const Handle.invalid](#const-handleinvalid)
  - [func Handle.eql](#func-handleeql)
- [type SlotMeta](#type-slotmeta)
- [type ReleaseOutcome](#type-releaseoutcome)

## Constants

### const `max_slot_index`

```zest
pub const max_slot_index: usize = (1 << 20) - 1
```

Maximum valid 20-bit slot index (`2^20 - 1 = 1_048_575`).

`src: lib/std/zest/slot_map.zest:24`

### const `max_gen`

```zest
pub const max_gen: u12 = 0xFFF
```

Maximum valid 12-bit generation (`2^12 - 1 = 4095`). Slots removed at this
generation are permanently retired (`gen = 0`) instead of wrapping.

`src: lib/std/zest/slot_map.zest:28`

## Functions

### func `isValidSlot`

```zest
pub fn isValidSlot(meta: []const SlotMeta, index: u20, gen: u12) bool
```

Validates `(index, gen)` against `meta` in O(1), rejecting `gen == 0`,
out-of-range indices, unoccupied slots, and generation mismatches.

`src: lib/std/zest/slot_map.zest:82`

### func `canAllocateIndex`

```zest
pub fn canAllocateIndex(next_idx: usize) bool
```

Returns `true` iff `next_idx` fits in a 20-bit `Handle.index` without truncation.

`src: lib/std/zest/slot_map.zest:91`

### func `occupyFreeSlot`

```zest
pub fn occupyFreeSlot(slot: *SlotMeta) u12
```

Transitions an unoccupied reusable slot to occupied and returns its active generation.

`src: lib/std/zest/slot_map.zest:96`

### func `releaseOccupiedSlot`

```zest
pub fn releaseOccupiedSlot(slot: *SlotMeta) ReleaseOutcome
```

Transitions an occupied slot to unoccupied, either incrementing its generation
(returning `.reusable`) or retiring it permanently at `max_gen` (setting `gen = 0`
and returning `.retired`).

`src: lib/std/zest/slot_map.zest:106`

### func `areDistinctValidSlots`

```zest
pub fn areDistinctValidSlots(
    meta: []const SlotMeta,
    index_a: u20,
    gen_a: u12,
    index_b: u20,
    gen_b: u12,
) bool
```

Returns `true` iff `a` and `b` are both valid live slots with strictly distinct
indices (guaranteeing disjoint mutable borrows for `getTwoMut`).

`src: lib/std/zest/slot_map.zest:120`

### func `nextLiveSlot`

```zest
pub fn nextLiveSlot(meta: []const SlotMeta, cursor: *usize) ?struct { index: u20, gen: u12 }
```

Advances `cursor.*` past empty and retired slots in `meta`, returning the next
live `(index, gen)` pair or `null` when all slots have been scanned.

`src: lib/std/zest/slot_map.zest:133`

## Types

### type `Handle`

```zest
pub fn Handle(comptime T: type) type
```

Typed 32-bit generational handle referencing a slot inside `SlotMap(T)`.

Why: Parameterizing by `T` prevents indexing a `SlotMap(A)` with a handle
minted by `SlotMap(B)`, while packing `(index: u20, gen: u12)` into 4 bytes
halves handle footprint vs 64-bit pointers and eliminates UAF/ABA bugs.

How: `gen == 0` is reserved as the invalid sentinel so zero-initialized
handles (`@bitCast(@as(u32, 0))`) are always rejected. Valid handles carry
`gen` in `1 ..= max_gen` and `index` in `0 ..= max_slot_index`.

`src: lib/std/zest/slot_map.zest:39`

**Example — Compare generational handles** (`lib/std/zest/slot_map.zest:191`)

```zest
const H = Handle(u32);
const invalid = H.invalid;
const valid: H = .{ .index = 3, .gen = 1 };
assert(!invalid.eql(valid));
assert(valid.eql(.{ .index = 3, .gen = 1 }));
```

#### const `Handle.Tag`

```zest
pub const Tag = T
```

Phantom element type tag isolating handles across distinct `SlotMap(T)` types.

`src: lib/std/zest/slot_map.zest:44`

#### const `Handle.invalid`

```zest
pub const invalid: Self = .{
            .index = 0,
            .gen = 0,
        }
```

Canonical invalid handle sentinel (`index = 0, gen = 0`).

`src: lib/std/zest/slot_map.zest:52`

#### func `Handle.eql`

```zest
pub fn eql(a: Self, b: Self) bool
```

Returns `true` iff `a` and `b` refer to the exact same slot index and generation.

`src: lib/std/zest/slot_map.zest:58`

### type `SlotMeta`

```zest
pub const SlotMeta = packed struct(u16)
```

Compact per-slot generational metadata stored in a hot SoA array separate from
potentially large `T` payloads (2 bytes per slot; 32 slots per 64B cache line).

`src: lib/std/zest/slot_map.zest:66`

### type `ReleaseOutcome`

```zest
pub const ReleaseOutcome = enum(u1)
```

Result of releasing an occupied slot's metadata on `remove` or `clearRetainingCapacity`.

`src: lib/std/zest/slot_map.zest:73`

