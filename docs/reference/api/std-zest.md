# `std.zest`

> Source: `lib/std/zest.zig` &middot; [All API packages](README.md)

## Overview

Safe, zero-overhead, libc-free primitives designed for Zest and low-allocation Zig.

Provides:
- `PoolHandle(T, capacity)` and `Pool(T, capacity)`: fixed-capacity generational arena with ABA protection.
- `Handle(T)` and `SlotMap(T)`: data-oriented growable generational handle arena with ABA protection.
- `OutSlice(T)`: bounded initialized-prefix writer over a caller-owned slice.
- `BoundedArray(T, capacity)`: fixed-capacity array-backed list tracking an initialized prefix.
- `Box(T)` and `OwnedSlice(T)`: affine single-item and slice heap owners with recursive cleanup.
- `replace`, `deinitOwned`, `deinitOwnedList`/`clearOwnedList`, `deinitOwnedMap`/`clearOwnedMap`:
  leak-proof ownership helpers for Owner-element containers and recursive structs.
- `pod`: alignment-safe, bounds-checked byte views for plain-old-data types.
- `splitAt` and `splitAtConst`: bounds-checked disjoint slice splitting.
- Structured async primitives on Zig 0.17 `std.Io`: `Future`, `TaskGroup`, `Channel`,
  `AsyncMutex`, `async`, `concurrent`, `selectFirst`, and `SimIo` deterministic simulator.

## Index

- [Submodules](#submodules)
- [Aliases](#aliases)
- [func interfaceEql](#func-interfaceeql)
- [func interfaceHash](#func-interfacehash)
- [func identityOf](#func-identityof)
- [func splitAt](#func-splitat)
- [func splitAtConst](#func-splitatconst)
- [func typeRequiresOwnedDeinit](#func-typerequiresowneddeinit)
- [func deinitOwned](#func-deinitowned)
- [func replace](#func-replace)
- [func deinitOwnedList](#func-deinitownedlist)
- [func clearOwnedList](#func-clearownedlist)
- [func deinitOwnedMap](#func-deinitownedmap)
- [func clearOwnedMap](#func-clearownedmap)
- [func scope](#func-scope)
- [func async](#func-async)
- [func concurrent](#func-concurrent)
- [func SelectFirstResult](#func-selectfirstresult)
- [func selectFirst](#func-selectfirst)
- [type Identity](#type-identity)
  - [func Identity.eql](#func-identityeql)
  - [func Identity.hash](#func-identityhash)
- [type PoolHandle](#type-poolhandle)
  - [const PoolHandle.Value](#const-poolhandlevalue)
  - [const PoolHandle.pool_capacity](#const-poolhandlepool_capacity)
  - [const PoolHandle.invalid](#const-poolhandleinvalid)
  - [func PoolHandle.isValid](#func-poolhandleisvalid)
- [type Pool](#type-pool)
  - [const Pool.Handle](#const-poolhandle)
  - [func Pool.init](#func-poolinit)
  - [func Pool.insert](#func-poolinsert)
  - [func Pool.get](#func-poolget)
  - [func Pool.getMut](#func-poolgetmut)
  - [func Pool.remove](#func-poolremove)
  - [func Pool.len](#func-poollen)
- [type OutSlice](#type-outslice)
  - [func OutSlice.init](#func-outsliceinit)
  - [func OutSlice.append](#func-outsliceappend)
  - [func OutSlice.appendSlice](#func-outsliceappendslice)
  - [func OutSlice.written](#func-outslicewritten)
  - [func OutSlice.writtenMut](#func-outslicewrittenmut)
  - [func OutSlice.remaining](#func-outsliceremaining)
  - [func OutSlice.reset](#func-outslicereset)
- [type BoundedArray](#type-boundedarray)
  - [const BoundedArray.Capacity](#const-boundedarraycapacity)
  - [func BoundedArray.init](#func-boundedarrayinit)
  - [func BoundedArray.slice](#func-boundedarrayslice)
  - [func BoundedArray.constSlice](#func-boundedarrayconstslice)
  - [func BoundedArray.get](#func-boundedarrayget)
  - [func BoundedArray.set](#func-boundedarrayset)
  - [func BoundedArray.append](#func-boundedarrayappend)
  - [func BoundedArray.appendAssumeCapacity](#func-boundedarrayappendassumecapacity)
  - [func BoundedArray.appendSlice](#func-boundedarrayappendslice)
  - [func BoundedArray.pop](#func-boundedarraypop)
  - [func BoundedArray.orderedRemove](#func-boundedarrayorderedremove)
  - [func BoundedArray.swapRemove](#func-boundedarrayswapremove)
  - [func BoundedArray.clear](#func-boundedarrayclear)
- [type pod](#type-pod)
  - [func pod.isPod](#func-podispod)
  - [func pod.readInt](#func-podreadint)
  - [func pod.writeInt](#func-podwriteint)
  - [func pod.readStruct](#func-podreadstruct)
  - [func pod.writeStruct](#func-podwritestruct)
- [type Box](#type-box)
  - [const Box.Child](#const-boxchild)
  - [func Box.init](#func-boxinit)
  - [func Box.deinit](#func-boxdeinit)
  - [func Box.get](#func-boxget)
  - [func Box.getMut](#func-boxgetmut)
  - [func Box.intoInner](#func-boxintoinner)
  - [func Box.replace](#func-boxreplace)
  - [func Box.clone](#func-boxclone)
- [type Cell](#type-cell)
  - [const Cell.Child](#const-cellchild)
  - [const Cell.__zest_is_cell](#const-cell__zest_is_cell)
  - [func Cell.init](#func-cellinit)
  - [func Cell.get](#func-cellget)
  - [func Cell.set](#func-cellset)
  - [func Cell.replace](#func-cellreplace)
- [type Rc](#type-rc)
  - [const Rc.Child](#const-rcchild)
  - [func Rc.init](#func-rcinit)
  - [func Rc.clone](#func-rcclone)
  - [func Rc.downgrade](#func-rcdowngrade)
  - [func Rc.deinit](#func-rcdeinit)
  - [func Rc.get](#func-rcget)
  - [func Rc.getMut](#func-rcgetmut)
  - [func Rc.strongCount](#func-rcstrongcount)
  - [func Rc.weakCount](#func-rcweakcount)
  - [func Rc.identity](#func-rcidentity)
- [type Weak](#type-weak)
  - [const Weak.Child](#const-weakchild)
  - [func Weak.clone](#func-weakclone)
  - [func Weak.deinit](#func-weakdeinit)
  - [func Weak.upgrade](#func-weakupgrade)
  - [func Weak.isAlive](#func-weakisalive)
  - [func Weak.strongCount](#func-weakstrongcount)
  - [func Weak.weakCount](#func-weakweakcount)
  - [func Weak.identity](#func-weakidentity)
- [type RefCell](#type-refcell)
  - [const RefCell.Child](#const-refcellchild)
  - [const RefCell.__zest_is_refcell](#const-refcell__zest_is_refcell)
  - [type RefCell.Ref](#type-refcellref)
    - [const Ref.Child](#const-refchild)
    - [const Ref.__zest_is_refcell_guard](#const-ref__zest_is_refcell_guard)
    - [const Ref.__zest_guard_is_mut](#const-ref__zest_guard_is_mut)
    - [func Ref.get](#func-refget)
    - [func Ref.deinit](#func-refdeinit)
  - [type RefCell.RefMut](#type-refcellrefmut)
    - [const RefMut.Child](#const-refmutchild)
    - [const RefMut.__zest_is_refcell_guard](#const-refmut__zest_is_refcell_guard)
    - [const RefMut.__zest_guard_is_mut](#const-refmut__zest_guard_is_mut)
    - [func RefMut.get](#func-refmutget)
    - [func RefMut.getConst](#func-refmutgetconst)
    - [func RefMut.deinit](#func-refmutdeinit)
  - [func RefCell.init](#func-refcellinit)
  - [func RefCell.deinit](#func-refcelldeinit)
  - [func RefCell.borrow](#func-refcellborrow)
  - [func RefCell.tryBorrow](#func-refcelltryborrow)
  - [func RefCell.borrowMut](#func-refcellborrowmut)
  - [func RefCell.tryBorrowMut](#func-refcelltryborrowmut)
- [type OwnedSlice](#type-ownedslice)
  - [const OwnedSlice.Child](#const-ownedslicechild)
  - [const OwnedSlice.empty](#const-ownedsliceempty)
  - [func OwnedSlice.init](#func-ownedsliceinit)
  - [func OwnedSlice.dupe](#func-ownedslicedupe)
  - [func OwnedSlice.fromArrayList](#func-ownedslicefromarraylist)
  - [func OwnedSlice.swap](#func-ownedsliceswap)
  - [func OwnedSlice.len](#func-ownedslicelen)
  - [func OwnedSlice.slice](#func-ownedsliceslice)
  - [func OwnedSlice.constSlice](#func-ownedsliceconstslice)
  - [func OwnedSlice.deinit](#func-ownedslicedeinit)
- [type Mutex](#type-mutex)
  - [func Mutex.init](#func-mutexinit)
  - [func Mutex.withLock](#func-mutexwithlock)
- [type Scope](#type-scope)
  - [const Scope.max_tasks](#const-scopemax_tasks)
  - [func Scope.init](#func-scopeinit)
  - [func Scope.spawn](#func-scopespawn)
  - [func Scope.waitAll](#func-scopewaitall)
  - [func Scope.deinit](#func-scopedeinit)
- [type Future](#type-future)
  - [const Future.Result](#const-futureresult)
  - [func Future.await](#func-futureawait)
  - [func Future.cancel](#func-futurecancel)
- [type TaskGroup](#type-taskgroup)
  - [func TaskGroup.init](#func-taskgroupinit)
  - [func TaskGroup.async](#func-taskgroupasync)
  - [func TaskGroup.concurrent](#func-taskgroupconcurrent)
  - [func TaskGroup.await](#func-taskgroupawait)
  - [func TaskGroup.cancel](#func-taskgroupcancel)
- [type Channel](#type-channel)
  - [const Channel.Elem](#const-channelelem)
  - [func Channel.init](#func-channelinit)
  - [func Channel.putOne](#func-channelputone)
  - [func Channel.getOne](#func-channelgetone)
  - [func Channel.close](#func-channelclose)
  - [func Channel.capacity](#func-channelcapacity)
- [type AsyncMutex](#type-asyncmutex)
  - [func AsyncMutex.init](#func-asyncmutexinit)
  - [func AsyncMutex.withLock](#func-asyncmutexwithlock)
  - [func AsyncMutex.withLockUncancelable](#func-asyncmutexwithlockuncancelable)

## Submodules

| Name | Package | Summary |
| --- | --- | --- |
| `uring` | [`std.zest.uring`](std-zest-uring.md) | Native M:N Linux `io_uring` async runtime with Core `.zest` scheduler and `PBUF_RING`. |
| `iocp` | [`std.zest.iocp`](std-zest-iocp.md) | Native Windows IOCP async reactor sharing Core `.zest` `FiberId` / `StackClass` primitives. |
| `kqueue` | [`std.zest.kqueue`](std-zest-kqueue.md) | Native Darwin kqueue async reactor sharing Core `.zest` `FiberId` / `StackClass` primitives. |
| `pprof` | [`std.zest.pprof`](std-zest-pprof.md) | Zero-privilege Go-style CPU (`SIGPROF`) and heap/allocator profiler emitting `.pb.gz` profiles. |
| `gpu` | `std.zest.gpu` | Open-Core stub for GPU/accelerator integration (`zest-accel` external plugin seam; `available = false`). |

## Aliases

| Name | Target | Summary |
| --- | --- | --- |
| `SimIo` | [`std.zest.sim_io.SimIo`](std-zest-sim_io.md) | Single-threaded deterministic cooperative-fiber `std.Io` runtime for simulation testing. |
| `Uring` | [`std.zest.uring.Uring`](std-zest-uring.md) | Convenience alias for `std.zest.uring.Uring`. |
| `Iocp` | [`std.zest.iocp.Iocp`](std-zest-iocp.md) | Convenience alias for `std.zest.iocp.Iocp`. |
| `Kqueue` | [`std.zest.kqueue.Kqueue`](std-zest-kqueue.md) | Convenience alias for `std.zest.kqueue.Kqueue`. |
| `AllocBudget` | [`std.zest.alloc_budget.AllocBudget`](std-zest-alloc_budget.md) | Zero-overhead allocation budget and leak assertions for unit tests. |
| `Handle` | [`std.zest.slot_map.Handle`](std-zest-slot_map.md) | Typed 32-bit generational handle (`index: u20`, `gen: u12`) referencing a slot in `SlotMap(T)`. |
| `SlotMap` | [`std.zest.slot_map_arena.SlotMap`](std-zest-slot_map_arena.md) | Data-oriented growable generational handle arena (`Owner` universe) with ABA protection. |
| `Arena` | [`std.zest.arena.Arena`](std-zest-arena.md) | First-class chunked bump allocator (`Owner` universe) with scope-bound borrows in Core `.zest`. |

## Functions

### func `interfaceEql`

```zest
pub fn interfaceEql(a: anytype, b: @TypeOf(a)) bool
```

Safe identity equality for Core `.zest` structural interfaces (and optionals
thereof): returns `true` iff both values share the same concrete pointer and
canonical static VTable (or both are `null`), with zero raw pointer casts.

`src: lib/std/zest.zig:66`

### func `interfaceHash`

```zest
pub fn interfaceHash(hasher: anytype, val: anytype) void
```

Safe identity hash for Core `.zest` structural interfaces (and optionals
thereof): hashes `(@intFromPtr(val.ptr), @intFromPtr(val.vtable))` inside
`std_mod` so `HashMap` / `AutoHashMap` and generic hashers work in Core `.zest`
with zero `zest.raw.ptr_cast` escape hatches.

`src: lib/std/zest.zig:75`

### func `identityOf`

```zest
pub inline fn identityOf(val: anytype) Identity
```

Returns a non-dereferenceable identity token for a single pointer (`*T` / `*const T`),
optional single pointer (`?*T` / `?*const T`, returning `0` for `null`), or Core `.zest`
interface (`I` / `?I`, returning its erased object pointer identity, or `0` for `null`).

Why: Cycle-detection visited sets (`std::set<const Node*>`) and pointer-keyed caches
(`KeyForCache`) cannot use raw `@intFromPtr` or `HashMap(*T, ...)` in Core `.zest`.
`identityOf` computes an opaque `Value`-universe `Identity` inside `std_mod` without
mutating or consuming its argument.

`src: lib/std/zest.zig:114`

### func `splitAt`

```zest
pub fn splitAt(
    comptime T: type,
    slice: []T,
    mid: usize,
) error{OutOfBounds}!struct { left: []T, right: []T }
```

Splits mutable `slice` into two disjoint slices `[0..mid]` and `[mid..]` at `mid`.

Returns `error.OutOfBounds` if `mid > slice.len`.

`src: lib/std/zest.zig:802`

### func `splitAtConst`

```zest
pub fn splitAtConst(
    comptime T: type,
    slice: []const T,
    mid: usize,
) error{OutOfBounds}!struct { left: []const T, right: []const T }
```

Splits constant `slice` into two disjoint slices `[0..mid]` and `[mid..]` at `mid`.

Returns `error.OutOfBounds` if `mid > slice.len`.

`src: lib/std/zest.zig:817`

### func `typeRequiresOwnedDeinit`

```zest
pub fn typeRequiresOwnedDeinit(comptime T: type) bool
```

Returns `true` at comptime if values of type `T` own heap resources that must be
destroyed via `deinitOwned(T, ptr, alloc)` rather than silently dropped.

Why: Enables zero-overhead comptime elision of element cleanup loops on plain `Value`
types (`Box(u64)`, `OwnedSlice(u8)`, `ArrayList(i32)`) while guaranteeing recursive
destruction of owned payloads (`Box`, `OwnedSlice`, `ArrayList`, `HashMap`, or structs/
unions/optionals/arrays containing them).

How: Terminates immediately with `true` on owning heap handles (`Box`, `OwnedSlice`,
`ArrayList`, `HashMap`) without recursing into their element types, so self-referential
recursive structs like `const Node = struct { val: i32, next: ?Box(Node) };` never
trigger a comptime dependency cycle.

`src: lib/std/zest.zig:1248`

### func `deinitOwned`

```zest
pub fn deinitOwned(comptime T: type, ptr: *T, alloc: std.mem.Allocator) void
```

Recursively destroys any heap-owned resources inside `ptr.*` using `alloc`.

Why: Provides a uniform, zero-leak teardown primitive used by `Box(T).deinit`,
`OwnedSlice(T).deinit`, `deinitOwnedList`, and `deinitOwnedMap` so arbitrarily nested
and self-referential `Owner` types (such as `Box(Node)`, `ArrayList(Box(OwnedSlice(u8)))`,
`ArrayList(anyerror!Box(u32))`, and `AutoHashMapUnmanaged(u64, Box(Node))`) never leak memory.

How: Specializes completely at comptime. Plain `Value` types compile to an empty no-op.
Trusted standard containers (`Box`, `OwnedSlice`, `ArrayList`, `HashMap`/`ArrayHashMap`)
recursively destroy their owned elements before freeing their own storage; user structs
and tagged unions always recurse into their owned fields / active payloads directly rather
than trusting arbitrary user `deinit` methods (which could be no-ops or have mismatched args).

`src: lib/std/zest.zig:1301`

### func `replace`

```zest
pub fn replace(
    dest: anytype,
    value: @typeInfo(@TypeOf(dest)).pointer.child,
) @typeInfo(@TypeOf(dest)).pointer.child
```

Replaces `dest.*` with `value` in place and returns the previous value.

Why: In Core Zest, directly assigning `slot.* = new_owner` through a borrowed pointer
(`Box.getMut()`, `&list.items[i]`, `map.getPtr(k).?`, or `node.next`) would silently
clobber and leak the previous `Owner`. `replace` atomically swaps in `value` and returns
the previous value as a tracked `Owner` so the caller must consume or destroy it.

`src: lib/std/zest.zig:1362`

### func `deinitOwnedList`

```zest
pub fn deinitOwnedList(list: anytype, alloc: std.mem.Allocator) void
```

Destroys every owned element stored in `list` using `alloc`, then frees `list`'s
backing storage.

Why: Zig's `std.ArrayList.deinit` only frees the outer slice buffer and leaks
heap-owning elements. Core Zest requires Owner-element `ArrayList`s to be torn down
via `deinitOwnedList` so every element is recursively destroyed without leaks.

`src: lib/std/zest.zig:1383`

### func `clearOwnedList`

```zest
pub fn clearOwnedList(list: anytype, alloc: std.mem.Allocator) void
```

Destroys every owned element stored in `list` using `alloc` and resets `list.items.len`
to `0` while retaining allocated capacity for reuse.

`src: lib/std/zest.zig:1411`

### func `deinitOwnedMap`

```zest
pub fn deinitOwnedMap(map: anytype, alloc: std.mem.Allocator) void
```

Destroys every owned value stored in `map` using `alloc`, then frees `map`'s backing
hash table storage.

Why: Zig's `HashMap.deinit` and `ArrayHashMap.deinit` only free the table arrays and
leak heap-owning values. Core Zest requires Owner-value maps to be torn down via
`deinitOwnedMap` so every value is recursively destroyed without leaks.

`src: lib/std/zest.zig:1439`

### func `clearOwnedMap`

```zest
pub fn clearOwnedMap(map: anytype, alloc: std.mem.Allocator) void
```

Destroys every owned value stored in `map` using `alloc` and clears all entries while
retaining backing capacity for reuse.

`src: lib/std/zest.zig:1474`

### func `scope`

```zest
pub fn scope(
    comptime body: anytype,
    ctx: anytype,
) @typeInfo(@TypeOf(body)).@"fn".return_type.?
```

Run `body(&scope, ctx)` (or `body(&scope)` when `ctx` is `{}`) and join all spawned tasks on exit.

`src: lib/std/zest.zig:3011`

### func `async`

```zest
pub fn async(
    io: std.Io,
    comptime func: anytype,
    args: std.meta.ArgsTuple(@TypeOf(func)),
) Future(@typeInfo(@TypeOf(func)).@"fn".return_type.?)
```

Spawns `func` with `args` asynchronously on `io` and returns an affine `Future`.

Why: Provides opportunistic concurrency (may execute inline on single-threaded `Io`
backends without failing with `ConcurrencyUnavailable`) while enforcing Core Zest's
affine join and Send-safety rules.

`src: lib/std/zest.zig:3063`

### func `concurrent`

```zest
pub fn concurrent(
    io: std.Io,
    comptime func: anytype,
    args: std.meta.ArgsTuple(@TypeOf(func)),
) std.Io.ConcurrentError!Future(@typeInfo(@TypeOf(func)).@"fn".return_type.?)
```

Spawns `func` with `args` with guaranteed concurrency on `io` and returns an affine `Future`.

Why: Required when caller and callee communicate concurrently (e.g. via `Channel` or
`AsyncMutex`) so single-threaded backends fail explicitly with `error.ConcurrencyUnavailable`
instead of deadlocking.

`src: lib/std/zest.zig:3076`

### func `SelectFirstResult`

```zest
pub fn SelectFirstResult(comptime Tasks: type) type
```

Computes the tagged union returned by `selectFirst(io, tasks)`, with one variant per
task spec field whose payload type matches that task function's return type.

`src: lib/std/zest.zig:3252`

### func `selectFirst`

```zest
pub fn selectFirst(
    io: std.Io,
    tasks: anytype,
) (std.Io.ConcurrentError || std.Io.Cancelable)!SelectFirstResult(@TypeOf(tasks))
```

Structured race helper: spawns every `.{ func, args }` branch concurrently via
`std.Io.Select`, awaits the first branch to complete, and **cancels and joins all
remaining losers** before returning so borrowed stack state is never accessed after return.

How: Allocates a stack-resident result buffer sized for all branches and uses
`defer sel.cancelDiscard()` (which closes the internal queue prior to canceling the
group) so losers cannot deadlock even if multiple tasks complete simultaneously.
Zero-sized result unions (such as a 1-branch `void` select) transparently route through
a non-zero-sized `SelectWireUnion` so `std.Io.Queue` never divides by zero.

`src: lib/std/zest.zig:3309`

## Types

### type `Identity`

```zest
pub const Identity = struct
```

Opaque, non-dereferenceable identity token for pointers and Core `.zest` interfaces.

Pure `Value` type (`raw: u64`, zero padding) safe for `HashMap`/`AutoHashMap` visited
sets and cache keys in Core `.zest`. Because `Identity` can never be converted back to
a pointer, storing or returning it cannot create dangling references or lifetime escapes.

`src: lib/std/zest.zig:85`

#### func `Identity.eql`

```zest
pub fn eql(a: Identity, b: Identity) bool
```

Returns `true` iff both tokens denote the same object identity.

`src: lib/std/zest.zig:89`

#### func `Identity.hash`

```zest
pub fn hash(self: Identity) u64
```

Returns a 64-bit hash of this identity token.

`src: lib/std/zest.zig:94`

### type `PoolHandle`

```zest
pub fn PoolHandle(comptime T: type, comptime capacity: usize) type
```

A generational handle referencing a slot inside `Pool(T, capacity)`.

Parameterizing by both `T` and `capacity` isolates handle types across pools
of different capacities at compile time. Generation `0` is reserved as the
invalid/empty sentinel; valid handles always have `generation >= 1`.

`src: lib/std/zest.zig:150`

#### const `PoolHandle.Value`

```zest
pub const Value = T
```

Type of the value referenced by this handle.

`src: lib/std/zest.zig:155`

#### const `PoolHandle.pool_capacity`

```zest
pub const pool_capacity: usize = capacity
```

Capacity of the `Pool` type this handle belongs to, isolating handles across capacities.

`src: lib/std/zest.zig:157`

#### const `PoolHandle.invalid`

```zest
pub const invalid: Self = .{
            .index = 0,
            .generation = 0,
        }
```

Canonical invalid handle sentinel.

`src: lib/std/zest.zig:165`

#### func `PoolHandle.isValid`

```zest
pub fn isValid(self: Self) bool
```

Returns `true` if this handle carries a non-zero generation sentinel.

`src: lib/std/zest.zig:171`

### type `Pool`

```zest
pub fn Pool(comptime T: type, comptime capacity: usize) type
```

Fixed-capacity, zero-allocation generational object pool indexed by `Pool(T, capacity).Handle`.

Each slot stores an explicit `generation` (`0` = invalid/retired, `>= 1` = active or
reusable) and an optional payload `?T` so no `undefined` slot memory is ever read.
On removal, a slot's generation is incremented; if `generation` reaches
`std.math.maxInt(u32)`, the slot is permanently retired (marked `generation = 0` and
withheld from the free list) rather than wrapped, making ABA collisions impossible
even after `2^32 - 1` removals on a single slot.

`src: lib/std/zest.zig:194`

#### const `Pool.Handle`

```zest
pub const Handle = PoolHandle(T, capacity)
```

Handle type bound to this pool's element type and capacity.

`src: lib/std/zest.zig:204`

#### func `Pool.init`

```zest
pub fn init() Self
```

Initializes an empty pool with all slots available and zero active entries.

`src: lib/std/zest.zig:219`

#### func `Pool.insert`

```zest
pub fn insert(self: *Self, val: T) error{PoolFull}!Self.Handle
```

Inserts `val` into a free or fresh slot and returns its generational handle.

Returns `error.PoolFull` if all non-retired slots are currently occupied.

`src: lib/std/zest.zig:226`

#### func `Pool.get`

```zest
pub fn get(self: *const Self, h: Self.Handle) ?*const T
```

Returns a shared pointer to the value referenced by `h`, or `null` if `h` is
invalid, out of range, or stale.

`src: lib/std/zest.zig:276`

#### func `Pool.getMut`

```zest
pub fn getMut(self: *Self, h: Self.Handle) ?*T
```

Returns a mutable pointer to the value referenced by `h`, or `null` if `h` is
invalid, out of range, or stale.

`src: lib/std/zest.zig:293`

#### func `Pool.remove`

```zest
pub fn remove(self: *Self, h: Self.Handle) bool
```

Removes the entry referenced by `h`.

Returns `true` if the entry was live and removed, or `false` if `h` was invalid
or stale. When a slot's generation reaches `std.math.maxInt(u32)`, the slot is
permanently retired (`generation = 0`) instead of wrapping so ABA is impossible.

`src: lib/std/zest.zig:313`

#### func `Pool.len`

```zest
pub fn len(self: *const Self) usize
```

Returns the number of live entries currently stored in the pool.

`src: lib/std/zest.zig:344`

### type `OutSlice`

```zest
pub fn OutSlice(comptime T: type) type
```

Bounded writer tracking an initialized prefix inside a caller-owned slice `buf`.

`src: lib/std/zest.zig:352`

#### func `OutSlice.init`

```zest
pub fn init(buf: []T) Self
```

Creates a new `OutSlice` writing into `buf` starting at offset `0`.

`src: lib/std/zest.zig:360`

#### func `OutSlice.append`

```zest
pub fn append(self: *Self, item: T) error{NoSpaceLeft}!void
```

Appends a single `item`, returning `error.NoSpaceLeft` if `buf` is full.

`src: lib/std/zest.zig:368`

#### func `OutSlice.appendSlice`

```zest
pub fn appendSlice(self: *Self, items: []const T) error{NoSpaceLeft}!void
```

Appends `items`, returning `error.NoSpaceLeft` without partial writes if there
is insufficient remaining capacity.

`src: lib/std/zest.zig:379`

#### func `OutSlice.written`

```zest
pub fn written(self: *const Self) []const T
```

Returns a read-only slice of the items written so far.

`src: lib/std/zest.zig:391`

#### func `OutSlice.writtenMut`

```zest
pub fn writtenMut(self: *Self) []T
```

Returns a mutable slice of the items written so far.

`src: lib/std/zest.zig:397`

#### func `OutSlice.remaining`

```zest
pub fn remaining(self: *const Self) usize
```

Returns the number of element slots still available before reaching `buf.len`.

`src: lib/std/zest.zig:403`

#### func `OutSlice.reset`

```zest
pub fn reset(self: *Self) void
```

Resets the write cursor to `0` without modifying the backing slice.

`src: lib/std/zest.zig:409`

### type `BoundedArray`

```zest
pub fn BoundedArray(comptime T: type, comptime capacity: usize) type
```

Fixed-capacity array-backed list tracking an initialized prefix `0..len` without
exposing uninitialized tail storage.

`src: lib/std/zest.zig:418`

#### const `BoundedArray.Capacity`

```zest
pub const Capacity: usize = capacity
```

Maximum number of elements this array can store.

`src: lib/std/zest.zig:423`

#### func `BoundedArray.init`

```zest
pub fn init() Self
```

Initializes an empty `BoundedArray` with `len == 0`.

`src: lib/std/zest.zig:429`

#### func `BoundedArray.slice`

```zest
pub fn slice(self: *Self) []T
```

Returns a mutable slice over the initialized elements `0..self.len`.

`src: lib/std/zest.zig:434`

#### func `BoundedArray.constSlice`

```zest
pub fn constSlice(self: *const Self) []const T
```

Returns a read-only slice over the initialized elements `0..self.len`.

`src: lib/std/zest.zig:440`

#### func `BoundedArray.get`

```zest
pub fn get(self: *const Self, index: usize) T
```

Returns the element at `index` within `0..self.len`.

`src: lib/std/zest.zig:446`

#### func `BoundedArray.set`

```zest
pub fn set(self: *Self, index: usize, item: T) void
```

Overwrites the element at `index` within `0..self.len`.

`src: lib/std/zest.zig:454`

#### func `BoundedArray.append`

```zest
pub fn append(self: *Self, item: T) error{Overflow}!void
```

Appends `item` to the end of the array, returning `error.Overflow` if full.

`src: lib/std/zest.zig:462`

#### func `BoundedArray.appendAssumeCapacity`

```zest
pub fn appendAssumeCapacity(self: *Self, item: T) void
```

Appends `item` assuming spare capacity exists (`self.len < capacity`).

`src: lib/std/zest.zig:473`

#### func `BoundedArray.appendSlice`

```zest
pub fn appendSlice(self: *Self, items: []const T) error{Overflow}!void
```

Appends all elements of `items`, returning `error.Overflow` without partial writes
if remaining capacity is insufficient.

`src: lib/std/zest.zig:483`

#### func `BoundedArray.pop`

```zest
pub fn pop(self: *Self) ?T
```

Removes and returns the last element, or `null` if the array is empty.

`src: lib/std/zest.zig:498`

#### func `BoundedArray.orderedRemove`

```zest
pub fn orderedRemove(self: *Self, index: usize) T
```

Removes and returns the element at `index`, shifting subsequent elements left.

`src: lib/std/zest.zig:510`

#### func `BoundedArray.swapRemove`

```zest
pub fn swapRemove(self: *Self, index: usize) T
```

Removes and returns the element at `index` by swapping in the last element in O(1).

`src: lib/std/zest.zig:526`

#### func `BoundedArray.clear`

```zest
pub fn clear(self: *Self) void
```

Resets `len` to `0`, discarding all elements.

`src: lib/std/zest.zig:541`

### type `pod`

```zest
pub const pod = struct
```

Alignment-safe, bounds-checked byte-view helpers for plain-old-data (POD) types.

Rejects pointers, slices, optionals, error unions, unions, booleans, enums,
auto-layout structs, and types containing padding bytes.

`src: lib/std/zest.zig:556`

#### func `pod.isPod`

```zest
pub fn isPod(comptime T: type) bool
```

Returns `true` if `T` is a plain-old-data type with no pointers, no padding bytes,
and no invalid bit patterns.

`src: lib/std/zest.zig:580`

#### func `pod.readInt`

```zest
pub fn readInt(
        comptime T: type,
        bytes: []const u8,
        offset: usize,
        endian: std.builtin.Endian,
    ) error{OutOfBounds}!T
```

Reads an integer of type `T` from `bytes` at byte `offset` using `endian` byte order.

`src: lib/std/zest.zig:621`

#### func `pod.writeInt`

```zest
pub fn writeInt(
        comptime T: type,
        bytes: []u8,
        offset: usize,
        value: T,
        endian: std.builtin.Endian,
    ) error{OutOfBounds}!void
```

Writes `value` of integer type `T` into `bytes` at byte `offset` using `endian` byte order.

`src: lib/std/zest.zig:644`

#### func `pod.readStruct`

```zest
pub fn readStruct(comptime T: type, bytes: []const u8, offset: usize) error{OutOfBounds}!T
```

Reads a POD value or struct `T` from `bytes` at `offset` in native memory layout
without alignment requirements or `@ptrCast`.

`src: lib/std/zest.zig:767`

#### func `pod.writeStruct`

```zest
pub fn writeStruct(
        comptime T: type,
        bytes: []u8,
        offset: usize,
        value: T,
    ) error{OutOfBounds}!void
```

Writes a POD value or struct `value` of type `T` into `bytes` at `offset` in native
memory layout without alignment requirements or `@ptrCast`.

`src: lib/std/zest.zig:781`

### type `Box`

```zest
pub fn Box(comptime T: type) type
```

Single-item affine owning heap pointer for Core Zest (`Owner` universe).

Why: Provides a safe, zero-overhead, leak-proof heap allocation primitive equivalent
to Rust's `Box<T>` / C++'s `std::unique_ptr<T>`. Supports both `Value` payloads and
nested/recursive `Owner` payloads (such as `const Node = struct { val: i32, next: ?Box(Node) };`).

How: Stores `ptr: ?*T` (same size and alignment as `*T` via null-pointer optimization).
Always initialized via `init` (never `undefined`), clears `self.ptr = null` on `deinit`
and `intoInner` so misuse from unsafe `.zig` panics deterministically instead of
double-freeing, and lazily inspects `T` inside methods so recursive structs never hit
comptime dependency loops.

`src: lib/std/zest.zig:1514`

#### const `Box.Child`

```zest
pub const Child = T
```

Element type owned on the heap by this `Box`.

`src: lib/std/zest.zig:1686`

#### func `Box.init`

```zest
pub fn init(alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Self
```

Allocates heap storage for `value` using `alloc` and moves `value` into it.
On `error.OutOfMemory`, `value` is NOT destroyed (caller retains ownership).

`src: lib/std/zest.zig:1692`

#### func `Box.deinit`

```zest
pub fn deinit(self: *Self, alloc: std.mem.Allocator) void
```

Recursively destroys the owned payload `T` (if `T` owns heap resources) and
frees the box allocation using `alloc`. Panics on double-free or use after `intoInner`.

`src: lib/std/zest.zig:1700`

#### func `Box.get`

```zest
pub fn get(self: *const Self) *const T
```

Returns a shared borrowed pointer to the boxed value.

`src: lib/std/zest.zig:1708`

#### func `Box.getMut`

```zest
pub fn getMut(self: *Self) *T
```

Returns an exclusive mutable borrowed pointer to the boxed value.

`src: lib/std/zest.zig:1713`

#### func `Box.intoInner`

```zest
pub fn intoInner(self: *Self, alloc: std.mem.Allocator) T
```

Moves the owned value `T` out of the box and frees only the box shell using `alloc`
without destroying `T`. Consumes `self`.

`src: lib/std/zest.zig:1719`

#### func `Box.replace`

```zest
pub fn replace(self: *Self, value: T) T
```

Replaces the boxed value in place with `value` without reallocating and returns
the previous `T` so an `Owner` payload is never silently leaked.

`src: lib/std/zest.zig:1729`

#### func `Box.clone`

```zest
pub fn clone(self: *const Self, alloc: std.mem.Allocator) std.mem.Allocator.Error!Self
```

Allocates a new `Box(T)` containing a bitwise copy of the payload.
Only allowed for copyable `Value` types; compile-errors on `Owner` types to
prevent shallow-copy double-frees.

`src: lib/std/zest.zig:1739`

### type `Cell`

```zest
pub fn Cell(comptime T: type) type
```

Zero-cost single-threaded interior mutability cell for copyable pure-`Value` types.

Why: Enables interior mutation of scalar/Value fields (e.g., lock counters, cached
flags, metrics, generation IDs) through shared `*const` references without `@constCast`,
heap allocation, or runtime borrow panics. Because `Cell(T)` always copies `T` by value
and never hands out interior references, aliasing pointers cannot be formed.

How: Strictly non-Send (rejected across `Scope`/`TaskGroup`/`Future`/`Channel`/`Mutex`
boundaries by Core `.zest`) and restricted to pure copyable `Value` payloads (pointers,
slices, interfaces, and `Owner`/`View` types are rejected at comptime and by Core
`.zest`'s Type Wall). Calling `.get()`, `.set()`, or `.replace()` on `*const Cell(T)`
is allowed inside `std_mod` without triggering `zest.core.const_interior_mut`.

`src: lib/std/zest.zig:1763`

#### const `Cell.Child`

```zest
pub const Child = T
```

Pure-`Value` payload type stored inside this cell.

`src: lib/std/zest.zig:1768`

#### const `Cell.__zest_is_cell`

```zest
pub const __zest_is_cell = true
```

Internal marker recognized by Core `.zest` (non-Send pure-`Value` interior cell).

`src: lib/std/zest.zig:1771`

#### func `Cell.init`

```zest
pub fn init(val: T) Self
```

Initializes a new `Cell(T)` holding `val`.

`src: lib/std/zest.zig:1776`

#### func `Cell.get`

```zest
pub fn get(self: *const Self) T
```

Returns a bitwise copy of the stored value.

`src: lib/std/zest.zig:1782`

#### func `Cell.set`

```zest
pub fn set(self: *const Self, val: T) void
```

Overwrites the stored value through a shared `*const Self` pointer.

`src: lib/std/zest.zig:1788`

#### func `Cell.replace`

```zest
pub fn replace(self: *const Self, val: T) T
```

Replaces the stored value with `val` through `*const Self` and returns the
previous value.

`src: lib/std/zest.zig:1795`

### type `Rc`

```zest
pub fn Rc(comptime T: type) type
```

Single-threaded, affine reference-counted heap owner (`Owner` universe) for both
concrete types `Rc(T)` and Core `.zest` structural interfaces `Rc(I)`.

Why: Enables safe shared heap ownership (equivalent to Rust's `std::rc::Rc<T>` /
`Rc<dyn Trait>` and C++'s `RetainPtr<T>` / `std::shared_ptr<Base>`) without leaks,
double-frees, or aliasing mutable references, with cycle-breaking `Weak(T)`/`Weak(I)`.

How:
- **Non-Send:** uses non-atomic `strong`/`weak` counters and is statically rejected
  across `Scope.spawn` / `TaskGroup` / `Channel` / `Mutex` boundaries by Core `.zest`.
- **Unified single allocation:** both `Rc(T)` and `Rc(I)` allocate the same inline
  `RcBlock(Concrete) = struct { header: RcHeader, value: Concrete }` (8-byte handle for
  `Rc(T)`/`Weak(T)`; 16-byte `{ ctrl, iface_vtable }` handle for `Rc(I)`/`Weak(I)`),
  enabling zero-copy `fromRc`/`fromWeak` and O(1) `upcast(Super)`.
- **Aliasing soundness:** shared reads (`get`, read-only `view`, `viewConst`, `as`) are
  always valid; exclusive mutation (`getMut`, `viewMut`, `asMut`) succeeds ONLY when
  `strong == 1` and zero live `Weak` handles exist (`weak == 1`), matching Rust
  `Rc::get_mut` so a `Weak.upgrade()` can never alias an active exclusive borrow.

`src: lib/std/zest.zig:1949`

#### const `Rc.Child`

```zest
pub const Child = T
```

Element type owned on the heap by this `Rc`.

`src: lib/std/zest.zig:2146`

#### func `Rc.init`

```zest
pub fn init(alloc: std.mem.Allocator, value: T) std.mem.Allocator.Error!Self
```

Allocates heap storage for `value` with `strong = 1`, `weak = 1` using the
unified `RcHeader`. On `error.OutOfMemory`, `value` is NOT destroyed.

`src: lib/std/zest.zig:2164`

#### func `Rc.clone`

```zest
pub fn clone(self: *const Self) Self
```

Increments the strong reference count (overflow-checked) and returns a new
affine `Rc(T)` handle sharing the same heap allocation.

`src: lib/std/zest.zig:2179`

#### func `Rc.downgrade`

```zest
pub fn downgrade(self: *const Self) Weak(T)
```

Creates a non-owning `Weak(T)` handle sharing the same control block without
keeping the payload alive.

`src: lib/std/zest.zig:2188`

#### func `Rc.deinit`

```zest
pub fn deinit(self: *Self, alloc: std.mem.Allocator) void
```

Decrements the strong reference count; when it reaches `0`, immediately
destroys `value` via `destroy_value`, then releases the collective weak hold
and frees the control block iff no `Weak` handles remain. Panics on double-free.

`src: lib/std/zest.zig:2198`

#### func `Rc.get`

```zest
pub fn get(self: *const Self) *const T
```

Returns a shared borrowed pointer to the reference-counted value.

`src: lib/std/zest.zig:2215`

#### func `Rc.getMut`

```zest
pub fn getMut(self: *Self) ?*T
```

Returns an exclusive mutable borrowed pointer ONLY when `strongCount() == 1`
and `weakCount() == 0`, else `null` (Rust `Rc::get_mut` soundness).

`src: lib/std/zest.zig:2222`

#### func `Rc.strongCount`

```zest
pub fn strongCount(self: *const Self) usize
```

Returns the current strong reference count (`0` if already deinited).

`src: lib/std/zest.zig:2229`

#### func `Rc.weakCount`

```zest
pub fn weakCount(self: *const Self) usize
```

Returns the current number of live user `Weak` handles (`0` if already deinited).

`src: lib/std/zest.zig:2235`

#### func `Rc.identity`

```zest
pub fn identity(self: *const Self) Identity
```

Returns the non-dereferenceable `Identity` of the underlying heap object
(matching `std.zest.identityOf(self.get())`).

`src: lib/std/zest.zig:2242`

### type `Weak`

```zest
pub fn Weak(comptime T: type) type
```

Non-owning, single-threaded weak reference handle (`Owner` universe) paired with
`std.zest.Rc(T)` / `std.zest.Rc(I)`.

Why: Breaks reference cycles (parent back-pointers, observer registries, caches like
PDFium's `WeakPtr` / `ObservedPtr`) without leaks or dangling pointers. When the last
strong `Rc` drops, the payload destructor runs deterministically right away while the
control block stays allocated until the last `Weak` handle is deinited.

How: Non-Send affine `Owner` (8 bytes for concrete `Weak(T)`, 16 bytes for polymorphic
`Weak(I)`). Supports `clone`, `deinit`, `upgrade` (`?Rc(T)`), `isAlive`, `strongCount`,
`weakCount`, `identity`, and on `Weak(I)` zero-copy `fromWeak` and O(1) `upcast`.

`src: lib/std/zest.zig:2260`

#### const `Weak.Child`

```zest
pub const Child = T
```

Concrete element type referenced weakly by this handle.

`src: lib/std/zest.zig:2375`

#### func `Weak.clone`

```zest
pub fn clone(self: *const Self) Self
```

Increments the weak reference count (overflow-checked) and returns a new
affine `Weak(T)` handle referencing the same control block.

`src: lib/std/zest.zig:2383`

#### func `Weak.deinit`

```zest
pub fn deinit(self: *Self, alloc: std.mem.Allocator) void
```

Decrements the weak reference count and frees the control block iff `weak`
reaches `0` (never touching an already-destroyed payload). Panics on double-free.

`src: lib/std/zest.zig:2392`

#### func `Weak.upgrade`

```zest
pub fn upgrade(self: *const Self) ?Rc(T)
```

Attempts to upgrade this `Weak(T)` to a strong `Rc(T)`. Returns `null` if the
underlying object has already been destroyed (`strong == 0`).

`src: lib/std/zest.zig:2405`

#### func `Weak.isAlive`

```zest
pub fn isAlive(self: *const Self) bool
```

Returns `true` iff at least one strong `Rc` still keeps the payload alive.

`src: lib/std/zest.zig:2414`

#### func `Weak.strongCount`

```zest
pub fn strongCount(self: *const Self) usize
```

Returns the current strong reference count (`0` if expired or deinited).

`src: lib/std/zest.zig:2420`

#### func `Weak.weakCount`

```zest
pub fn weakCount(self: *const Self) usize
```

Returns the exact number of live user `Weak` handles (`0` if deinited).

`src: lib/std/zest.zig:2426`

#### func `Weak.identity`

```zest
pub fn identity(self: *const Self) Identity
```

Returns the non-dereferenceable `Identity` matching `Rc.identity()`.

`src: lib/std/zest.zig:2432`

### type `RefCell`

```zest
pub fn RefCell(comptime T: type) type
```

Single-threaded dynamically borrow-checked interior mutability container.

Why: Enables shared mutable object graphs (`std.zest.Rc(std.zest.RefCell(T))`, such as
PDFium's `CPDF_Array`/`CPDF_Dictionary` graphs) where static exclusivity is too rigid
yet single-threaded aliasing and reference-invalidation safety must still hold.

How: Tracks active borrows in `borrow_state: isize` (`0` = unborrowed, `>0` = number of
active shared `Ref` guards, `-1` = active exclusive `RefMut` guard). Both `Ref` and
`RefMut` are affine RAII borrow guards statically enforced by Core `.zest`:
- Every guard must be `.deinit()`'d (no leaks) and cannot be double-deinited.
- Guards hold a shared borrow on the `RefCell` (and any enclosing `Rc`), statically
  preventing moving or deiniting the `RefCell`/`Rc` while a guard is live and blocking
  guards from escaping their owning scope.
- `Ref.get(self: *const Ref) *const T` returns a read-only pointer anchored to `Ref`
  (`readonly_view = true`, blocking interior mutation).
- `RefMut.get(self: *RefMut) *T` borrows `RefMut` mutably so two aliased `*T` pointers
  cannot be created simultaneously from the same guard.
- Strictly non-Send: rejected across `Scope`/`TaskGroup`/`Future`/`Channel`/`Mutex`.

`src: lib/std/zest.zig:2457`

#### const `RefCell.Child`

```zest
pub const Child = T
```

Payload type owned inline by this `RefCell`.

`src: lib/std/zest.zig:2462`

#### const `RefCell.__zest_is_refcell`

```zest
pub const __zest_is_refcell = true
```

Internal marker recognized by Core `.zest`.

`src: lib/std/zest.zig:2465`

#### type `RefCell.Ref`

```zest
pub const Ref = struct
```

Affine shared borrow guard returned by `RefCell(T).borrow` / `tryBorrow`.

`src: lib/std/zest.zig:2471`

##### const `Ref.Child`

```zest
pub const Child = T
```

Payload type referenced by this guard.

`src: lib/std/zest.zig:2475`

##### const `Ref.__zest_is_refcell_guard`

```zest
pub const __zest_is_refcell_guard = true
```

Internal markers recognized by Core `.zest`.

`src: lib/std/zest.zig:2478`

##### const `Ref.__zest_guard_is_mut`

```zest
pub const __zest_guard_is_mut = false
```

`src: lib/std/zest.zig:2479`

##### func `Ref.get`

```zest
pub fn get(self: *const @This()) *const T
```

Returns a read-only pointer to the borrowed payload.

`src: lib/std/zest.zig:2482`

##### func `Ref.deinit`

```zest
pub fn deinit(self: *@This()) void
```

Releases this shared borrow. Panics on double-deinit.

`src: lib/std/zest.zig:2489`

#### type `RefCell.RefMut`

```zest
pub const RefMut = struct
```

Affine exclusive mutable borrow guard returned by `RefCell(T).borrowMut` / `tryBorrowMut`.

`src: lib/std/zest.zig:2498`

##### const `RefMut.Child`

```zest
pub const Child = T
```

Payload type referenced by this guard.

`src: lib/std/zest.zig:2502`

##### const `RefMut.__zest_is_refcell_guard`

```zest
pub const __zest_is_refcell_guard = true
```

Internal markers recognized by Core `.zest`.

`src: lib/std/zest.zig:2505`

##### const `RefMut.__zest_guard_is_mut`

```zest
pub const __zest_guard_is_mut = true
```

`src: lib/std/zest.zig:2506`

##### func `RefMut.get`

```zest
pub fn get(self: *@This()) *T
```

Returns an exclusive mutable pointer to the borrowed payload.
Takes `self: *RefMut` so two simultaneous `*T` pointers from one guard
are statically rejected as `zest.core.alias_conflict`.

`src: lib/std/zest.zig:2511`

##### func `RefMut.getConst`

```zest
pub fn getConst(self: *const @This()) *const T
```

Returns a read-only pointer to the borrowed payload.

`src: lib/std/zest.zig:2518`

##### func `RefMut.deinit`

```zest
pub fn deinit(self: *@This()) void
```

Releases this exclusive borrow. Panics on double-deinit.

`src: lib/std/zest.zig:2525`

#### func `RefCell.init`

```zest
pub fn init(val: T) Self
```

Initializes an unborrowed `RefCell(T)` owning `val`.

`src: lib/std/zest.zig:2534`

#### func `RefCell.deinit`

```zest
pub fn deinit(self: *Self, alloc: std.mem.Allocator) void
```

Verifies no borrows remain active and recursively destroys owned resources in `T`.

`src: lib/std/zest.zig:2542`

#### func `RefCell.borrow`

```zest
pub fn borrow(self: *const Self) Ref
```

Acquires a shared borrow guard, panicking if an exclusive `RefMut` is active
or the shared reader count overflows.

`src: lib/std/zest.zig:2549`

#### func `RefCell.tryBorrow`

```zest
pub fn tryBorrow(self: *const Self) ?Ref
```

Attempts to acquire a shared borrow guard, returning `null` if an exclusive
`RefMut` is active or the shared reader count would overflow.

`src: lib/std/zest.zig:2558`

#### func `RefCell.borrowMut`

```zest
pub fn borrowMut(self: *const Self) RefMut
```

Acquires an exclusive mutable borrow guard, panicking if any borrow is active.

`src: lib/std/zest.zig:2565`

#### func `RefCell.tryBorrowMut`

```zest
pub fn tryBorrowMut(self: *const Self) ?RefMut
```

Attempts to acquire an exclusive mutable borrow guard, returning `null` if any
borrow is currently active.

`src: lib/std/zest.zig:2573`

### type `OwnedSlice`

```zest
pub fn OwnedSlice(comptime T: type) type
```

Affine owned heap slice for Core Zest (`Owner` universe).

Supports both `Value` and `Owner` elements. When `T` owns heap resources, `deinit`
recursively destroys every element before freeing the slice buffer, `init` only allows
optional `?Owner` (initializing every slot to `null`), `fromArrayList` transfers
initialized elements cleanly from a `std.ArrayList(T)`, and `swap` replaces an element
in place without leaking the previous `Owner`.

`src: lib/std/zest.zig:2588`

#### const `OwnedSlice.Child`

```zest
pub const Child = T
```

Element type stored in this owned slice.

`src: lib/std/zest.zig:2593`

#### const `OwnedSlice.empty`

```zest
pub const empty: Self = .{ .items = &.{} }
```

`src: lib/std/zest.zig:2597`

#### func `OwnedSlice.init`

```zest
pub fn init(alloc: std.mem.Allocator, n: usize) std.mem.Allocator.Error!Self
```

Allocates a slice of `n` elements. For optional `Owner` element types (`?Box(U)`),
initializes all slots to `null` so `deinit` never inspects uninitialized memory.
Compile-errors for non-optional `Owner` types (use `fromArrayList` instead).

`src: lib/std/zest.zig:2602`

#### func `OwnedSlice.dupe`

```zest
pub fn dupe(alloc: std.mem.Allocator, src: []const T) std.mem.Allocator.Error!Self
```

Duplicates `src` into a newly allocated `OwnedSlice(T)`.
Only allowed for copyable `Value` types; compile-errors on `Owner` types.

`src: lib/std/zest.zig:2618`

#### func `OwnedSlice.fromArrayList`

```zest
pub fn fromArrayList(alloc: std.mem.Allocator, list: *std.ArrayList(T)) std.mem.Allocator.Error!Self
```

Transfers ownership of all initialized elements from `list` into an `OwnedSlice(T)`
and resets `list` to `.empty`. On `error.OutOfMemory`, `list` remains intact.

`src: lib/std/zest.zig:2630`

#### func `OwnedSlice.swap`

```zest
pub fn swap(self: *Self, index: usize, value: T) T
```

Replaces `self.items[index]` with `value` and returns the previous element without
leaking owned resources. Panics if `index >= self.items.len`.

`src: lib/std/zest.zig:2637`

#### func `OwnedSlice.len`

```zest
pub fn len(self: *const Self) usize
```

`src: lib/std/zest.zig:2644`

#### func `OwnedSlice.slice`

```zest
pub fn slice(self: *Self) []T
```

`src: lib/std/zest.zig:2648`

#### func `OwnedSlice.constSlice`

```zest
pub fn constSlice(self: *const Self) []const T
```

`src: lib/std/zest.zig:2652`

#### func `OwnedSlice.deinit`

```zest
pub fn deinit(self: *Self, alloc: std.mem.Allocator) void
```

`src: lib/std/zest.zig:2656`

### type `Mutex`

```zest
pub fn Mutex(comptime T: type) type
```

Lock-bound mutex owner for Core Zest: data can only be accessed inside `withLock`.

`src: lib/std/zest.zig:2943`

#### func `Mutex.init`

```zest
pub fn init(value: T) Self
```

`src: lib/std/zest.zig:2950`

#### func `Mutex.withLock`

```zest
pub fn withLock(
            self: *Self,
            comptime func: anytype,
            ctx: anytype,
        ) @typeInfo(@TypeOf(func)).@"fn".return_type.?
```

`src: lib/std/zest.zig:2954`

### type `Scope`

```zest
pub const Scope = struct
```

Fixed-capacity structured concurrency scope that joins all spawned tasks before exit.

`src: lib/std/zest.zig:2971`

#### const `Scope.max_tasks`

```zest
pub const max_tasks = 16
```

Maximum number of concurrent threads tracked by a single `Scope`.

`src: lib/std/zest.zig:2973`

#### func `Scope.init`

```zest
pub fn init() Scope
```

Initializes an empty `Scope` with no active worker threads.

`src: lib/std/zest.zig:2979`

#### func `Scope.spawn`

```zest
pub fn spawn(self: *Scope, comptime func: anytype, args: anytype) !void
```

Spawns `func` with `args` onto a new OS thread owned by this scope.

Returns `error.ScopeFull` when `max_tasks` threads are already active.

`src: lib/std/zest.zig:2986`

#### func `Scope.waitAll`

```zest
pub fn waitAll(self: *Scope) void
```

Blocks until every thread spawned into this scope has completed and resets `len` to `0`.

`src: lib/std/zest.zig:2994`

#### func `Scope.deinit`

```zest
pub fn deinit(self: *Scope) void
```

Joins any still-running threads before releasing the scope.

`src: lib/std/zest.zig:3005`

### type `Future`

```zest
pub fn Future(comptime T: type) type
```

Affine structured-concurrency handle wrapping `std.Io.Future(T)`.

Why: Plain `std.Io.Future(T)` provides zero compile-time leak or borrow safety.
Core Zest tracks `std.zest.Future(T)` (and `std.Io.Future(T)`) as an affine `Owner`:
every future must be joined via `.await(io)` or `.cancel(io)` on every control-flow
path (including `try` early returns), and borrowed stack arguments passed into the
spawned task remain read-locked until completion.

How: Zero-overhead wrapper directly embedding `std.Io.Future(T)` with no extra
runtime state or heap allocation.

`src: lib/std/zest.zig:3034`

#### const `Future.Result`

```zest
pub const Result = T
```

Result type produced when this future completes.

`src: lib/std/zest.zig:3039`

#### func `Future.await`

```zest
pub fn await(self: *Self, io: std.Io) T
```

Waits (yielding the active `std.Io` task/fiber) until the task finishes and
returns its result. Safe to pair with `defer _ = fut.cancel(io);`.

`src: lib/std/zest.zig:3045`

#### func `Future.cancel`

```zest
pub fn cancel(self: *Self, io: std.Io) T
```

Requests cooperative cancellation (`error.Canceled` at the task's next `std.Io`
cancellation point) and waits until the task exits before returning its result.
Idempotent when called after `await` (e.g. from `defer _ = fut.cancel(io);`).

`src: lib/std/zest.zig:3052`

### type `TaskGroup`

```zest
pub const TaskGroup = struct
```

Affine structured-concurrency task group wrapping `std.Io.Group`.

Why: Lets a scope fan out arbitrary concurrent tasks that safely borrow caller stack
state without `Arc` or heap reference counting. Core Zest tracks `TaskGroup` as an
affine `Owner` that must be joined via `.await(io)` or `.cancel(io)` on every path
(canonically `var g = TaskGroup.init(); defer g.cancel(io); ... try g.await(io);`).

How: Zero-overhead wrapper directly embedding `std.Io.Group`.

`src: lib/std/zest.zig:3092`

#### func `TaskGroup.init`

```zest
pub fn init() TaskGroup
```

Initializes an empty `TaskGroup` with no pending tasks.

`src: lib/std/zest.zig:3096`

#### func `TaskGroup.async`

```zest
pub fn async(
        self: *TaskGroup,
        io: std.Io,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) void
```

Spawns `func` with `args` asynchronously into this group.
`func` must return `void` or `std.Io.Cancelable!void`.

`src: lib/std/zest.zig:3102`

#### func `TaskGroup.concurrent`

```zest
pub fn concurrent(
        self: *TaskGroup,
        io: std.Io,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
    ) std.Io.ConcurrentError!void
```

Spawns `func` with `args` with guaranteed concurrency into this group.
`func` must return `void` or `std.Io.Cancelable!void`.

`src: lib/std/zest.zig:3113`

#### func `TaskGroup.await`

```zest
pub fn await(self: *TaskGroup, io: std.Io) std.Io.Cancelable!void
```

Blocks until every task spawned in this group finishes, propagating cancellation
requests to member tasks. Safe to pair with `defer group.cancel(io);`.

`src: lib/std/zest.zig:3124`

#### func `TaskGroup.cancel`

```zest
pub fn cancel(self: *TaskGroup, io: std.Io) void
```

Requests cooperative cancellation on all pending tasks and waits until every
task exits so borrowed stack locals are never accessed after return.

`src: lib/std/zest.zig:3130`

### type `Channel`

```zest
pub fn Channel(comptime T: type) type
```

Send-safe bounded MPMC channel wrapping `std.Io.Queue(T)`.

Why: Enables safe producer/consumer communication between concurrent tasks without
raw shared mutable pointers or OS-thread-blocking locks; full/empty contention yields
the executing `std.Io` task/fiber.

How: Borrows a caller-owned ring buffer `[]T` (classified as a synchronized `View`
in Core Zest, which also enforces that `T` is a Send-safe `Value` type and prevents
unsynchronized direct access to the backing buffer while the channel is live).

`src: lib/std/zest.zig:3144`

#### const `Channel.Elem`

```zest
pub const Elem = T
```

Element type transmitted through this channel.

`src: lib/std/zest.zig:3154`

#### func `Channel.init`

```zest
pub fn init(buffer: []T) Self
```

Initializes a bounded channel backed by caller-owned `buffer`.

`src: lib/std/zest.zig:3159`

#### func `Channel.putOne`

```zest
pub fn putOne(self: *Self, io: std.Io, item: T) (std.Io.Cancelable || std.Io.QueueClosedError)!void
```

Appends `item` to the channel, yielding if full until space frees up, the
channel is closed (`error.Closed`), or the task is canceled (`error.Canceled`).

`src: lib/std/zest.zig:3165`

#### func `Channel.getOne`

```zest
pub fn getOne(self: *Self, io: std.Io) (std.Io.Cancelable || std.Io.QueueClosedError)!T
```

Receives one item from the channel, yielding if empty until an item arrives,
the channel is closed and drained (`error.Closed`), or the task is canceled (`error.Canceled`).

`src: lib/std/zest.zig:3171`

#### func `Channel.close`

```zest
pub fn close(self: *Self, io: std.Io) void
```

Marks the channel closed and wakes all blocked senders and receivers.
Any items already buffered remain readable via `getOne` before `error.Closed`.

`src: lib/std/zest.zig:3177`

#### func `Channel.capacity`

```zest
pub fn capacity(self: *const Self) usize
```

Returns the fixed buffer capacity in elements of `T`.

`src: lib/std/zest.zig:3182`

### type `AsyncMutex`

```zest
pub fn AsyncMutex(comptime T: type) type
```

Data-owning async mutex wrapping `std.Io.Mutex` and payload `T`.

Why: Unlike `std.zest.Mutex(T)` (which spins on an atomic flag), `AsyncMutex(T)` uses
`std.Io.Mutex` so lock contention yields the active `std.Io` task/fiber instead of
burning CPU or blocking carrier threads. Core Zest forbids direct `.raw`/`.value`
field access (`zest.core.mutex_bypass`), guaranteeing all accesses hold the lock.

`src: lib/std/zest.zig:3201`

#### func `AsyncMutex.init`

```zest
pub fn init(value: T) Self
```

Initializes an unlocked `AsyncMutex` owning `value`.

`src: lib/std/zest.zig:3209`

#### func `AsyncMutex.withLock`

```zest
pub fn withLock(
            self: *Self,
            io: std.Io,
            comptime func: anytype,
            ctx: anytype,
        ) AsyncMutexReturn(@typeInfo(@TypeOf(func)).@"fn".return_type.?)
```

Acquires the lock (yielding on contention, cancelable via `error.Canceled`),
invokes `func(&self.value)` (or `func(&self.value, ctx)` when `ctx` is non-`void`),
and unlocks on return.

`src: lib/std/zest.zig:3216`

#### func `AsyncMutex.withLockUncancelable`

```zest
pub fn withLockUncancelable(
            self: *Self,
            io: std.Io,
            comptime func: anytype,
            ctx: anytype,
        ) @typeInfo(@TypeOf(func)).@"fn".return_type.?
```

Same as `withLock`, except acquiring the lock does not introduce a cancellation
point (useful inside `defer` cleanup blocks).

`src: lib/std/zest.zig:3233`

