# `std.zest.uring_sched`

> Source: `lib/std/zest/uring_sched.zest` &middot; [All API packages](README.md)

## Overview

Core Zest (`.zest`) safe scheduler engine for `std.zest.Uring`.

Why: Isolating all scheduler state machines, generational `FiberId` handles,
out-of-band `FiberSlotMeta` freelists, core-preferred `io_ready` FIFO queues,
128-shard `FutexBucketState` waiter lists, `SwitchAction` value handoffs,
`StackClass` budget selection, and `ProvidedPacketHandle` accounting inside
a 100% Core `.zest` module ensures the `-fzest` static safety checker verifies
every scheduler invariant with zero raw pointers and zero unsafe escape hatches.

How:
- Uses 32-bit generational `FiberId` handles (`index: u20`, `gen: u12`) instead
  of 64-bit `*Fiber` pointers so queue links shrink 8B -> 4B and stale
  cross-thread cancelations are rejected by generation mismatch.
- Keeps all freelist links (`free_next: u32`) strictly out-of-band in
  `FiberSlotMeta` so Page 0 of every fiber stack is never dirtied.
- Uses value-copied `SwitchAction` records on the worker struct instead of
  pointers into the outgoing fiber's stack, eliminating outgoing-stack UAFs
  by construction.

## Index

- [const max_fiber_slots](#const-max_fiber_slots)
- [const none_index](#const-none_index)
- [const invalid_fiber_index](#const-invalid_fiber_index)
- [const futex_bucket_count](#const-futex_bucket_count)
- [const io_ready_capacity](#const-io_ready_capacity)
- [const max_local_free](#const-max_local_free)
- [const local_free_spill_batch](#const-local_free_spill_batch)
- [const pbuf_ring_entries](#const-pbuf_ring_entries)
- [const pbuf_buf_size](#const-pbuf_buf_size)
- [const stack_budget_safety_margin_bytes](#const-stack_budget_safety_margin_bytes)
- [const stack_budget_unbounded_bytes](#const-stack_budget_unbounded_bytes)
- [const stack_class_count](#const-stack_class_count)
- [func futexBucketIndex](#func-futexbucketindex)
- [type StackClass](#type-stackclass)
  - [const StackClass.small_8k](#const-stackclasssmall_8k)
  - [func StackClass.slabBytes](#func-stackclassslabbytes)
  - [func StackClass.maxBudgetBytes](#func-stackclassmaxbudgetbytes)
  - [func StackClass.batchCount](#func-stackclassbatchcount)
  - [func StackClass.forBudget](#func-stackclassforbudget)
  - [func StackClass.forRecommendedStack](#func-stackclassforrecommendedstack)
  - [func StackClass.forStackBudgetResult](#func-stackclassforstackbudgetresult)
  - [func StackClass.asIndex](#func-stackclassasindex)
- [type FiberId](#type-fiberid)
  - [const FiberId.invalid](#const-fiberidinvalid)
  - [const FiberId.finished_sentinel](#const-fiberidfinished_sentinel)
  - [const FiberId.main_id](#const-fiberidmain_id)
  - [func FiberId.fromParts](#func-fiberidfromparts)
  - [func FiberId.fromU32](#func-fiberidfromu32)
  - [func FiberId.toU32](#func-fiberidtou32)
  - [func FiberId.index](#func-fiberidindex)
  - [func FiberId.gen](#func-fiberidgen)
  - [func FiberId.isValid](#func-fiberidisvalid)
  - [func FiberId.isFinishedSentinel](#func-fiberidisfinishedsentinel)
  - [func FiberId.eql](#func-fiberideql)
  - [func FiberId.nextGen](#func-fiberidnextgen)
- [type FiberState](#type-fiberstate)
- [type CancelAwaiting](#type-cancelawaiting)
  - [const CancelAwaiting.nothing](#const-cancelawaitingnothing)
  - [const CancelAwaiting.group](#const-cancelawaitinggroup)
  - [const CancelAwaiting.futex_base](#const-cancelawaitingfutex_base)
  - [func CancelAwaiting.fromFutexBucket](#func-cancelawaitingfromfutexbucket)
  - [func CancelAwaiting.toFutexBucket](#func-cancelawaitingtofutexbucket)
  - [func CancelAwaiting.fromIoUringFd](#func-cancelawaitingfromiouringfd)
  - [func CancelAwaiting.toIoUringFd](#func-cancelawaitingtoiouringfd)
- [type CancelStatusWord](#type-cancelstatusword)
  - [const CancelStatusWord.unrequested](#const-cancelstatuswordunrequested)
  - [const CancelStatusWord.requested_bit](#const-cancelstatuswordrequested_bit)
  - [func CancelStatusWord.encode](#func-cancelstatuswordencode)
  - [func CancelStatusWord.isRequested](#func-cancelstatuswordisrequested)
  - [func CancelStatusWord.awaiting](#func-cancelstatuswordawaiting)
  - [func CancelStatusWord.changeDelta](#func-cancelstatuswordchangedelta)
- [type CancelProtection](#type-cancelprotection)
  - [const CancelProtection.unblocked](#const-cancelprotectionunblocked)
  - [func CancelProtection.isBlocked](#func-cancelprotectionisblocked)
  - [func CancelProtection.acknowledge](#func-cancelprotectionacknowledge)
  - [func CancelProtection.recancel](#func-cancelprotectionrecancel)
- [type PbufMode](#type-pbufmode)
- [type PacketState](#type-packetstate)
- [type PacketReleaseAction](#type-packetreleaseaction)
- [type ProvidedPacketHandle](#type-providedpackethandle)
  - [func ProvidedPacketHandle.initEmpty](#func-providedpackethandleinitempty)
  - [func ProvidedPacketHandle.initLive](#func-providedpackethandleinitlive)
  - [func ProvidedPacketHandle.assertReadable](#func-providedpackethandleassertreadable)
  - [func ProvidedPacketHandle.isLive](#func-providedpackethandleislive)
  - [func ProvidedPacketHandle.isReleased](#func-providedpackethandleisreleased)
  - [func ProvidedPacketHandle.consumeRelease](#func-providedpackethandleconsumerelease)
- [type PbufLeaseWord](#type-pbufleaseword)
  - [const PbufLeaseWord.sealed_bit](#const-pbufleasewordsealed_bit)
  - [const PbufLeaseWord.lease_mask](#const-pbufleasewordlease_mask)
  - [func PbufLeaseWord.cqeRecvDelta](#func-pbufleasewordcqerecvdelta)
  - [func PbufLeaseWord.releaseShouldReplenish](#func-pbufleasewordreleaseshouldreplenish)
  - [func PbufLeaseWord.sealOnlyShouldReplenish](#func-pbufleasewordsealonlyshouldreplenish)
- [type PbufHeadTracker](#type-pbufheadtracker)
  - [func PbufHeadTracker.consumeCqe](#func-pbufheadtrackerconsumecqe)
  - [func PbufHeadTracker.resetBid](#func-pbufheadtrackerresetbid)
- [type FiberSlotMeta](#type-fiberslotmeta)
  - [func FiberSlotMeta.markAllocated](#func-fiberslotmetamarkallocated)
  - [func FiberSlotMeta.markFreed](#func-fiberslotmetamarkfreed)
  - [func FiberSlotMeta.recordIoCompletion](#func-fiberslotmetarecordiocompletion)
  - [func FiberSlotMeta.recordPbufCompletion](#func-fiberslotmetarecordpbufcompletion)
- [type SwitchAction](#type-switchaction)
  - [type SwitchAction.FutexWaitArgs](#type-switchactionfutexwaitargs)
  - [const SwitchAction.Kind](#const-switchactionkind)
  - [const SwitchAction.empty](#const-switchactionempty)
- [type IoReadyFifo](#type-ioreadyfifo)
  - [type IoReadyFifo.EnqueueDecision](#type-ioreadyfifoenqueuedecision)
  - [func IoReadyFifo.tryPushLocal](#func-ioreadyfifotrypushlocal)
  - [func IoReadyFifo.popLocal](#func-ioreadyfifopoplocal)
  - [func IoReadyFifo.shouldSpillForFairness](#func-ioreadyfifoshouldspillforfairness)
  - [func IoReadyFifo.drainHalf](#func-ioreadyfifodrainhalf)
  - [func IoReadyFifo.isEmpty](#func-ioreadyfifoisempty)
- [type FutexBucketState](#type-futexbucketstate)
  - [func FutexBucketState.isEmpty](#func-futexbucketstateisempty)
  - [func FutexBucketState.pushBack](#func-futexbucketstatepushback)
  - [func FutexBucketState.unlink](#func-futexbucketstateunlink)
- [type LocalFreelist](#type-localfreelist)
  - [func LocalFreelist.push](#func-localfreelistpush)
  - [func LocalFreelist.pop](#func-localfreelistpop)
  - [func LocalFreelist.isEmpty](#func-localfreelistisempty)
- [type WorkerState](#type-workerstate)
- [type SchedulePolicy](#type-schedulepolicy)
  - [func SchedulePolicy.singlePeerWakeCount](#func-schedulepolicysinglepeerwakecount)
  - [func SchedulePolicy.batchPeerWakeCount](#func-schedulepolicybatchpeerwakecount)
- [type CqeUserdata](#type-cqeuserdata)
  - [const CqeUserdata.unused](#const-cqeuserdataunused)
  - [const CqeUserdata.wakeup](#const-cqeuserdatawakeup)
  - [const CqeUserdata.futex_wake](#const-cqeuserdatafutex_wake)
  - [const CqeUserdata.close](#const-cqeuserdataclose)
  - [const CqeUserdata.cleanup](#const-cqeuserdatacleanup)
  - [const CqeUserdata.exit](#const-cqeuserdataexit)
  - [const CqeUserdata.tag_fiber_io](#const-cqeuserdatatag_fiber_io)
  - [const CqeUserdata.tag_fiber_cancel](#const-cqeuserdatatag_fiber_cancel)
  - [const CqeUserdata.tag_fiber_pbuf](#const-cqeuserdatatag_fiber_pbuf)
  - [const CqeUserdata.tag_multishot](#const-cqeuserdatatag_multishot)
  - [const CqeUserdata.Decoded](#const-cqeuserdatadecoded)
  - [func CqeUserdata.encodeFiberIo](#func-cqeuserdataencodefiberio)
  - [func CqeUserdata.encodeFiberCancel](#func-cqeuserdataencodefibercancel)
  - [func CqeUserdata.encodeFiberPbuf](#func-cqeuserdataencodefiberpbuf)
  - [func CqeUserdata.encodeMultishotRecv](#func-cqeuserdataencodemultishotrecv)
  - [func CqeUserdata.decode](#func-cqeuserdatadecode)

## Constants

### const `max_fiber_slots`

```zest
pub const max_fiber_slots: u32 = (1 << 20) - 1
```

Maximum number of fiber slots addressable by a 20-bit `FiberId.index`
(`0xFFFFF` is reserved as the invalid sentinel).

`src: lib/std/zest/uring_sched.zest:26`

### const `none_index`

```zest
pub const none_index: u32 = 0xFFFF_FFFF
```

Sentinel index for empty intrusive `u32` links (`free_next`, `queue_next`,
`futex_prev`, `futex_next`, `group_prev`, `group_next`).

`src: lib/std/zest/uring_sched.zest:30`

### const `invalid_fiber_index`

```zest
pub const invalid_fiber_index: u20 = 0xF_FFFF
```

Sentinel `u20` index reserved inside `FiberId`.

`src: lib/std/zest/uring_sched.zest:33`

### const `futex_bucket_count`

```zest
pub const futex_bucket_count: u31 = 128
```

Number of cache-line-sharded userspace futex wait buckets.

`src: lib/std/zest/uring_sched.zest:36`

### const `io_ready_capacity`

```zest
pub const io_ready_capacity: u8 = 32
```

Maximum CQE-woken fibers kept in a worker's zero-atomic core-preferred
`io_ready` FIFO before spilling surplus work into the stealable `runq`.

`src: lib/std/zest/uring_sched.zest:40`

### const `max_local_free`

```zest
pub const max_local_free: u16 = 64
```

Maximum fibers cached per `StackClass` in a worker's thread-local freelist
before spilling a batch back to the shared slab freelist.

`src: lib/std/zest/uring_sched.zest:44`

### const `local_free_spill_batch`

```zest
pub const local_free_spill_batch: u16 = 32
```

Number of fibers detached in a single cold freelist spill batch.

`src: lib/std/zest/uring_sched.zest:47`

### const `pbuf_ring_entries`

```zest
pub const pbuf_ring_entries: u16 = 64
```

Per-worker `IORING_REGISTER_PBUF_RING` entry count (fits in a single `u64`
cross-worker atomic return bitmask).

`src: lib/std/zest/uring_sched.zest:51`

### const `pbuf_buf_size`

```zest
pub const pbuf_buf_size: u32 = 4096
```

Byte size of each provided buffer in a worker's `PBUF_RING` (64 x 4 KiB = 256 KiB).

`src: lib/std/zest/uring_sched.zest:54`

### const `stack_budget_safety_margin_bytes`

```zest
pub const stack_budget_safety_margin_bytes: usize = 4 * 1024
```

Safety margin matching `src/zest_ssa/stack_budget.zig` (`default_safety_margin_bytes`).

`src: lib/std/zest/uring_sched.zest:57`

### const `stack_budget_unbounded_bytes`

```zest
pub const stack_budget_unbounded_bytes: usize = 64 * 1024
```

Default fallback stack size matching `src/zest_ssa/stack_budget.zig`
(`default_unbounded_stack_bytes`).

`src: lib/std/zest/uring_sched.zest:61`

### const `stack_class_count`

```zest
pub const stack_class_count: usize = 4
```

Number of discrete stack size classes managed by the out-of-band fiber slab.

`src: lib/std/zest/uring_sched.zest:64`

## Functions

### func `futexBucketIndex`

```zest
pub fn futexBucketIndex(addr: usize) u31
```

Pure Core `.zest` Fibonacci hash mapping a futex word address to one of
`futex_bucket_count` (128 = 2^7) cache-line-aligned shards.

`src: lib/std/zest/uring_sched.zest:732`

## Types

### type `StackClass`

```zest
pub const StackClass = enum(u2)
```

Discrete page-backed fiber stack size classes integrated with ZestSSA's
compile-time transitive call-graph stack budget analyzer (`stack_budget.zig`).

Why: Anonymous `mmap` stacks grow downward from `base + slabBytes()`. Because
all fiber metadata and freelist links live out-of-band in `FiberSlotMeta`,
Page 0 of every fiber stack is never touched until real stack depth reaches it.
A `small_4k` (8 KiB slab) task with <4 KiB frame depth touches only 1 OS page
(4 KiB RSS) while keeping an untouched 4 KiB safety margin below it.

`src: lib/std/zest/uring_sched.zest:74`

#### const `StackClass.small_8k`

```zest
pub const small_8k: StackClass = .small_4k
```

Convenience alias emphasizing the 8 KiB page-backed slab size of `small_4k`.

`src: lib/std/zest/uring_sched.zest:85`

#### func `StackClass.slabBytes`

```zest
pub fn slabBytes(self: StackClass) usize
```

Returns the total usable virtual stack bytes mapped per slot in this class.

`src: lib/std/zest/uring_sched.zest:88`

#### func `StackClass.maxBudgetBytes`

```zest
pub fn maxBudgetBytes(self: StackClass) usize
```

Returns the conservative call-graph budget ceiling (before safety margin)
that maps into this class.

`src: lib/std/zest/uring_sched.zest:99`

#### func `StackClass.batchCount`

```zest
pub fn batchCount(self: StackClass) u16
```

Number of stacks allocated together in a single batch `mmap` region for
this class (amortizes `mmap` syscalls while demand paging keeps unused
slots at 0 RSS).

`src: lib/std/zest/uring_sched.zest:111`

#### func `StackClass.forBudget`

```zest
pub fn forBudget(budget_bytes: usize) StackClass
```

Selects the tightest `StackClass` for a raw transitive stack budget in
bytes (`BoundedBudget.max_bytes`), adding `stack_budget_safety_margin_bytes`
(4 KiB) exactly like `src/zest_ssa/stack_budget.zig`.

`src: lib/std/zest/uring_sched.zest:123`

#### func `StackClass.forRecommendedStack`

```zest
pub fn forRecommendedStack(rec_stack_bytes: usize) StackClass
```

Selects the tightest `StackClass` for a page-aligned recommended stack
size already computed by `stack_budget.recommendFiberStackSize`.

`src: lib/std/zest/uring_sched.zest:130`

#### func `StackClass.forStackBudgetResult`

```zest
pub fn forStackBudgetResult(bounded_bytes: ?u64) StackClass
```

Maps an optional compile-time static bound (`null` = unbounded recursion,
indirect call, or external call) directly to a `StackClass`.

`src: lib/std/zest/uring_sched.zest:139`

#### func `StackClass.asIndex`

```zest
pub fn asIndex(self: StackClass) usize
```

Converts the enum tag to a `0..3` array index.

`src: lib/std/zest/uring_sched.zest:149`

### type `FiberId`

```zest
pub const FiberId = struct
```

Compact 32-bit generational fiber handle (`index: u20`, `gen: u12`).

Why: Replaces 8-byte raw `*Fiber` pointers across `runnext`, `runq`,
`io_ready`, `FutexBucket`, `Group`, and `io_uring` `user_data`. Halves
work-stealing deque memory footprint and provides generational ABA immunity
against stale cross-thread cancellations and delayed completions.

`src: lib/std/zest/uring_sched.zest:160`

#### const `FiberId.invalid`

```zest
pub const invalid: FiberId = .{ .raw = 0 }
```

`src: lib/std/zest/uring_sched.zest:164`

#### const `FiberId.finished_sentinel`

```zest
pub const finished_sentinel: FiberId = .{ .raw = 0xFFFF_FFFF }
```

`src: lib/std/zest/uring_sched.zest:165`

#### const `FiberId.main_id`

```zest
pub const main_id: FiberId = fromParts(0, 1)
```

`src: lib/std/zest/uring_sched.zest:166`

#### func `FiberId.fromParts`

```zest
pub fn fromParts(idx: u20, generation: u12) FiberId
```

Constructs a `FiberId` from its 20-bit slot index and 12-bit generation.

`src: lib/std/zest/uring_sched.zest:169`

#### func `FiberId.fromU32`

```zest
pub fn fromU32(raw: u32) FiberId
```

Decodes a `FiberId` from its raw 32-bit integer representation.

`src: lib/std/zest/uring_sched.zest:175`

#### func `FiberId.toU32`

```zest
pub fn toU32(self: FiberId) u32
```

Encodes a `FiberId` into its raw 32-bit integer representation.

`src: lib/std/zest/uring_sched.zest:180`

#### func `FiberId.index`

```zest
pub fn index(self: FiberId) u20
```

Extracts the 20-bit slot index into the flat `FiberSlot` table.

`src: lib/std/zest/uring_sched.zest:185`

#### func `FiberId.gen`

```zest
pub fn gen(self: FiberId) u12
```

Extracts the 12-bit generation counter (`0` = invalid sentinel).

`src: lib/std/zest/uring_sched.zest:190`

#### func `FiberId.isValid`

```zest
pub fn isValid(self: FiberId) bool
```

Returns true iff this handle carries a valid slot index and non-zero
generation (and is not `finished_sentinel`).

`src: lib/std/zest/uring_sched.zest:196`

#### func `FiberId.isFinishedSentinel`

```zest
pub fn isFinishedSentinel(self: FiberId) bool
```

Returns true iff this handle is the `finished_sentinel` marker.

`src: lib/std/zest/uring_sched.zest:201`

#### func `FiberId.eql`

```zest
pub fn eql(a: FiberId, b: FiberId) bool
```

Returns true iff two `FiberId` handles refer to the exact same slot and
generation.

`src: lib/std/zest/uring_sched.zest:207`

#### func `FiberId.nextGen`

```zest
pub fn nextGen(current: u12) u12
```

Advances a 12-bit slot generation counter, skipping `0` (reserved for
`invalid`) so valid generations always cycle cleanly through `1..4095`.

`src: lib/std/zest/uring_sched.zest:213`

### type `FiberState`

```zest
pub const FiberState = enum(u8)
```

Lifecycle state of a `FiberSlot` in the flat fiber slab.

`src: lib/std/zest/uring_sched.zest:220`

### type `CancelAwaiting`

```zest
pub const CancelAwaiting = struct
```

Encodes what cancellation target a fiber is currently waiting on.
Matches the atomic bit layout used by the kernel's `CancelStatus` RMWs:
- `nothing` (`maxInt(u31)`)
- `group` (`maxInt(u31) - 1`)
- `[futex_base .. futex_base + 127]` = userspace `FutexBucket` index
- `[0 .. futex_base - 1]` = owning worker's `io_uring` fd

`src: lib/std/zest/uring_sched.zest:237`

#### const `CancelAwaiting.nothing`

```zest
pub const nothing: u31 = 0x7FFF_FFFF
```

`src: lib/std/zest/uring_sched.zest:238`

#### const `CancelAwaiting.group`

```zest
pub const group: u31 = 0x7FFF_FFFF - 1
```

`src: lib/std/zest/uring_sched.zest:239`

#### const `CancelAwaiting.futex_base`

```zest
pub const futex_base: u31 = 0x7FFF_FFFF - 1 - futex_bucket_count
```

`src: lib/std/zest/uring_sched.zest:240`

#### func `CancelAwaiting.fromFutexBucket`

```zest
pub fn fromFutexBucket(bucket_idx: u31) u31
```

Encodes a userspace `FutexBucket` shard index (`0..127`).

`src: lib/std/zest/uring_sched.zest:243`

#### func `CancelAwaiting.toFutexBucket`

```zest
pub fn toFutexBucket(raw: u31) ?u31
```

Decodes a userspace `FutexBucket` shard index, or `null` if not waiting
on a userspace futex bucket.

`src: lib/std/zest/uring_sched.zest:250`

#### func `CancelAwaiting.fromIoUringFd`

```zest
pub fn fromIoUringFd(fd: i32) u31
```

Encodes an `io_uring` file descriptor as a cancellation target.

`src: lib/std/zest/uring_sched.zest:258`

#### func `CancelAwaiting.toIoUringFd`

```zest
pub fn toIoUringFd(raw: u31) i32
```

Decodes an `io_uring` file descriptor target.

`src: lib/std/zest/uring_sched.zest:266`

### type `CancelStatusWord`

```zest
pub const CancelStatusWord = struct
```

Atomic 32-bit cancellation word stored per fiber (`bit 0 = requested`,
`bits 1..31 = awaiting`).

How: Represented as plain `u32` arithmetic helpers so Core `.zest` stays
free of raw pointer casts while supporting lock-free atomic `.Add` / `.Or`
transitions in `uring_kernel.zig`.

`src: lib/std/zest/uring_sched.zest:278`

#### const `CancelStatusWord.unrequested`

```zest
pub const unrequested: u32 = (@as(u32, CancelAwaiting.nothing) << 1)
```

`src: lib/std/zest/uring_sched.zest:279`

#### const `CancelStatusWord.requested_bit`

```zest
pub const requested_bit: u32 = 1
```

`src: lib/std/zest/uring_sched.zest:280`

#### func `CancelStatusWord.encode`

```zest
pub fn encode(requested: bool, awaiting_val: u31) u32
```

Constructs a `CancelStatusWord` from `requested` and `awaiting_val`.

`src: lib/std/zest/uring_sched.zest:283`

#### func `CancelStatusWord.isRequested`

```zest
pub fn isRequested(word: u32) bool
```

Returns true if cancellation has been requested on this fiber.

`src: lib/std/zest/uring_sched.zest:288`

#### func `CancelStatusWord.awaiting`

```zest
pub fn awaiting(word: u32) u31
```

Extracts the 31-bit `CancelAwaiting` field.

`src: lib/std/zest/uring_sched.zest:293`

#### func `CancelStatusWord.changeDelta`

```zest
pub fn changeDelta(old_awaiting: u31, new_awaiting: u31) u32
```

Computes the wrapping delta to pass to `@atomicRmw(.Add, ...)` to change
`awaiting` from `old_awaiting` to `new_awaiting` without disturbing the
`requested` bit in bit 0.

`src: lib/std/zest/uring_sched.zest:300`

### type `CancelProtection`

```zest
pub const CancelProtection = struct
```

Per-fiber cancellation protection state (user-blocked flag + one-shot
acknowledged flag).

`src: lib/std/zest/uring_sched.zest:308`

#### const `CancelProtection.unblocked`

```zest
pub const unblocked: CancelProtection = .{
        .user_blocked = false,
        .acknowledged = false,
    }
```

`src: lib/std/zest/uring_sched.zest:312`

#### func `CancelProtection.isBlocked`

```zest
pub fn isBlocked(self: CancelProtection) bool
```

Returns true iff cancellation is currently blocked (either explicitly by
the user or because a cancellation was already acknowledged).

`src: lib/std/zest/uring_sched.zest:319`

#### func `CancelProtection.acknowledge`

```zest
pub fn acknowledge(self: *CancelProtection) void
```

Acknowledges a pending cancellation (one-shot).

`src: lib/std/zest/uring_sched.zest:324`

#### func `CancelProtection.recancel`

```zest
pub fn recancel(self: *CancelProtection) void
```

Re-arms an acknowledged cancellation so the next cancellation point
observes `error.Canceled` again.

`src: lib/std/zest/uring_sched.zest:331`

### type `PbufMode`

```zest
pub const PbufMode = enum(u8)
```

Operating mode negotiated with the Linux kernel for per-worker `PBUF_RING`.

`src: lib/std/zest/uring_sched.zest:338`

### type `PacketState`

```zest
pub const PacketState = enum(u8)
```

Lifecycle state of a `ProvidedPacketHandle`.

`src: lib/std/zest/uring_sched.zest:351`

### type `PacketReleaseAction`

```zest
pub const PacketReleaseAction = enum(u8)
```

Action returned by `ProvidedPacketHandle.consumeRelease` telling the kernel
how to return the underlying buffer.

`src: lib/std/zest/uring_sched.zest:363`

### type `ProvidedPacketHandle`

```zest
pub const ProvidedPacketHandle = struct
```

Pure Core `.zest` verified resource handle describing a zero-copy buffer
leased from a worker's `IORING_REGISTER_PBUF_RING`.

Why: Enforces single-release discipline and prevents double-release or
use-after-release bugs by explicitly transitioning `.live -> .released`.

`src: lib/std/zest/uring_sched.zest:374`

#### func `ProvidedPacketHandle.initEmpty`

```zest
pub fn initEmpty(mode: PbufMode) ProvidedPacketHandle
```

Creates an empty (EOF) packet handle that holds no leased buffer.

`src: lib/std/zest/uring_sched.zest:384`

#### func `ProvidedPacketHandle.initLive`

```zest
pub fn initLive(
        owner_worker: u16,
        bid: u16,
        offset: u16,
        len: u16,
        mode: PbufMode,
        has_more: bool,
    ) ProvidedPacketHandle
```

Creates a live handle borrowing `[offset .. offset + len]` of buffer
`bid` owned by `owner_worker`.

`src: lib/std/zest/uring_sched.zest:393`

#### func `ProvidedPacketHandle.assertReadable`

```zest
pub fn assertReadable(self: ProvidedPacketHandle) void
```

Asserts that this packet has not been released (allowed for `.live` and
`.empty` EOF packets).

`src: lib/std/zest/uring_sched.zest:419`

#### func `ProvidedPacketHandle.isLive`

```zest
pub fn isLive(self: ProvidedPacketHandle) bool
```

Returns true if the packet currently owns a live buffer lease.

`src: lib/std/zest/uring_sched.zest:424`

#### func `ProvidedPacketHandle.isReleased`

```zest
pub fn isReleased(self: ProvidedPacketHandle) bool
```

Returns true if the packet has already been released.

`src: lib/std/zest/uring_sched.zest:429`

#### func `ProvidedPacketHandle.consumeRelease`

```zest
pub fn consumeRelease(self: *ProvidedPacketHandle) PacketReleaseAction
```

Consumes the packet handle, transitioning `.live`/`.empty` -> `.released`
and returning what release action the micro-kernel must perform.
Panics via `assert` on double-release.

`src: lib/std/zest/uring_sched.zest:436`

### type `PbufLeaseWord`

```zest
pub const PbufLeaseWord = struct
```

Pure Core `.zest` accounting helpers for `PBUF_RING` atomic lease words.

Encoding of each buffer's atomic `u32` `lease_state[bid]`:
- Bits `0..15`: `active_leases: u16` (live `ProvidedPacket`s referencing `bid`)
- Bit `16`: `sealed: u1` (`1` once the kernel delivered the final CQE for `bid`,
  i.e., `IORING_CQE_F_BUF_MORE == 0`)

Invariant: A buffer `bid` is replenished back to the kernel's `io_uring_buf_ring`
if and only if BOTH `sealed == 1` AND `active_leases == 0`. That guarantees
safe cross-worker `release()` even under Linux 6.12+ `{ .inc = true }` where
multiple fibers concurrently hold slices of the same 4 KiB buffer across cores.

`src: lib/std/zest/uring_sched.zest:459`

#### const `PbufLeaseWord.sealed_bit`

```zest
pub const sealed_bit: u32 = 1 << 16
```

`src: lib/std/zest/uring_sched.zest:460`

#### const `PbufLeaseWord.lease_mask`

```zest
pub const lease_mask: u32 = 0xFFFF
```

`src: lib/std/zest/uring_sched.zest:461`

#### func `PbufLeaseWord.cqeRecvDelta`

```zest
pub fn cqeRecvDelta(has_more: bool) u32
```

Returns the atomic `fetchAdd` delta applied by the owning worker when
reaping a non-empty `PBUF_RING` `RECV` CQE.

`src: lib/std/zest/uring_sched.zest:465`

#### func `PbufLeaseWord.releaseShouldReplenish`

```zest
pub fn releaseShouldReplenish(prev_word: u32) bool
```

Returns true if `new_word` (after a `fetchSub(1)` in `release()`) means
this caller released the final lease on an already-sealed buffer and must
now replenish `bid` back to the owning worker's ring.

`src: lib/std/zest/uring_sched.zest:472`

#### func `PbufLeaseWord.sealOnlyShouldReplenish`

```zest
pub fn sealOnlyShouldReplenish(prev_word: u32) bool
```

Returns true if `prev_word` (from a `fetchAdd(sealed_bit)` on a rare
zero-byte CQE that carried `IORING_CQE_F_BUFFER` without `BUF_MORE`)
had zero live leases, meaning the owning worker can replenish immediately.

`src: lib/std/zest/uring_sched.zest:482`

### type `PbufHeadTracker`

```zest
pub const PbufHeadTracker = struct
```

Owning-worker-local head offsets for incremental `PBUF_RING` consumption.
Accessed exclusively by the worker thread that owns the ring during CQE reap.

`src: lib/std/zest/uring_sched.zest:490`

#### func `PbufHeadTracker.consumeCqe`

```zest
pub fn consumeCqe(self: *PbufHeadTracker, bid: u16, bytes_len: u16, has_more: bool) u16
```

Records a reaped CQE of `bytes_len` bytes on `bid`, returning the starting
byte offset inside `bid` and updating `heads[bid]` for incremental mode.

`src: lib/std/zest/uring_sched.zest:495`

#### func `PbufHeadTracker.resetBid`

```zest
pub fn resetBid(self: *PbufHeadTracker, bid: u16) void
```

Resets `heads[bid]` to 0 on a zero-length sealed completion.

`src: lib/std/zest/uring_sched.zest:508`

### type `FiberSlotMeta`

```zest
pub const FiberSlotMeta = struct
```

Flat, out-of-band scheduler metadata for one fiber slot.

Why: Storing all scheduler state, freelist links (`free_next: u32`), ready
queue links (`queue_next: u32`), futex waiter links, group links, and CQE
results in a flat table completely separate from fiber stack pages ensures
Page 0 of every fiber stack is NEVER written by the runtime.

`src: lib/std/zest/uring_sched.zest:520`

#### func `FiberSlotMeta.markAllocated`

```zest
pub fn markAllocated(self: *FiberSlotMeta, slot_index: u20, class: StackClass) FiberId
```

Resets transient fields when a slot is allocated from a freelist for a
fresh task, returning the slot's active generational `FiberId`.

`src: lib/std/zest/uring_sched.zest:559`

#### func `FiberSlotMeta.markFreed`

```zest
pub fn markFreed(self: *FiberSlotMeta) void
```

Marks the slot free and bumps its 12-bit generation counter so any stale
`FiberId` referencing the previous occupant is rejected immediately.

`src: lib/std/zest/uring_sched.zest:583`

#### func `FiberSlotMeta.recordIoCompletion`

```zest
pub fn recordIoCompletion(self: *FiberSlotMeta, result: i32, flags: u32) void
```

Records a reaped `io_uring` CQE into this slot.

`src: lib/std/zest/uring_sched.zest:595`

#### func `FiberSlotMeta.recordPbufCompletion`

```zest
pub fn recordPbufCompletion(
        self: *FiberSlotMeta,
        result: i32,
        flags: u32,
        owner_worker: u16,
        bid: u16,
        offset: u16,
        len: u16,
        mode: PbufMode,
        has_more: bool,
    ) void
```

Records a reaped `PBUF_RING` `RECV` completion into this slot.

`src: lib/std/zest/uring_sched.zest:602`

### type `SwitchAction`

```zest
pub const SwitchAction = struct
```

Value-copied post-context-switch action stored directly on the executing
`Worker` (NEVER referenced through a pointer into the outgoing fiber's stack).

Why: Eliminates outgoing-stack `*SwitchMessage` UAFs by construction. The
incoming fiber copies `SwitchAction` by value off `Worker` before running it,
so even if the action immediately schedules or destroys the outgoing fiber on
another OS thread, zero bytes of the outgoing stack are ever touched after
`contextSwitch`.

`src: lib/std/zest/uring_sched.zest:633`

#### type `SwitchAction.FutexWaitArgs`

```zest
pub const FutexWaitArgs = struct
```

`src: lib/std/zest/uring_sched.zest:638`

#### const `SwitchAction.Kind`

```zest
pub const Kind = union(enum(u8)) {
        none: void,
        reschedule: void,
        await_fiber: FiberId,
        finish_future: void,
        group_await: usize,
        group_cancel: usize,
        futex_wait: FutexWaitArgs,
        /// Tagged `RecvStream` address (`align(8)`): bit 0 = `cancelable`.
        multishot_wait: usize,
        migrate_worker: u16,
        destroy: void,
        exit: void,
    }
```

`src: lib/std/zest/uring_sched.zest:644`

#### const `SwitchAction.empty`

```zest
pub const empty: SwitchAction = .{}
```

`src: lib/std/zest/uring_sched.zest:659`

### type `IoReadyFifo`

```zest
pub const IoReadyFifo = struct
```

Core-preferred zero-atomic bounded local FIFO queue for CQE-woken fibers.

Why: Empirical HTTP spike data showed that avoiding atomic RMWs when a worker
wakes its own I/O completions cuts userspace scheduler CPU by ~30% while
capping local depth at 32 and spilling whenever `parked_threads > 0` or on
periodic fairness ticks prevents starvation under CPU bursts and keeps all
workers balanced within +/-4%.

`src: lib/std/zest/uring_sched.zest:669`

#### type `IoReadyFifo.EnqueueDecision`

```zest
pub const EnqueueDecision = enum(u8)
```

`src: lib/std/zest/uring_sched.zest:675`

#### func `IoReadyFifo.tryPushLocal`

```zest
pub fn tryPushLocal(self: *IoReadyFifo, id: FiberId, parked_threads: u32) EnqueueDecision
```

Enqueues `id` locally with zero atomics if `parked_threads == 0` and
capacity remains (`len < 32`); otherwise instructs the caller to spill
into the stealable work-stealing `runq` / wake peers.

`src: lib/std/zest/uring_sched.zest:683`

#### func `IoReadyFifo.popLocal`

```zest
pub fn popLocal(self: *IoReadyFifo) ?FiberId
```

Pops the oldest locally queued I/O fiber in O(1) with zero atomics.

`src: lib/std/zest/uring_sched.zest:695`

#### func `IoReadyFifo.shouldSpillForFairness`

```zest
pub fn shouldSpillForFairness(self: *const IoReadyFifo, parked_threads: u32, local_ticks: u8) bool
```

Returns true if queued local I/O fibers should be spilled into the
stealable `runq` to prevent CPU-burst starvation when another worker is
parked or on periodic fairness ticks (1 in 64 local switches).

`src: lib/std/zest/uring_sched.zest:707`

#### func `IoReadyFifo.drainHalf`

```zest
pub fn drainHalf(self: *IoReadyFifo, out: *[io_ready_capacity]FiberId) u8
```

Drains up to half (at least 1) of queued fibers into `out` so the caller
can publish them into its stealable `runq` and wake parked peers.

`src: lib/std/zest/uring_sched.zest:714`

#### func `IoReadyFifo.isEmpty`

```zest
pub fn isEmpty(self: *const IoReadyFifo) bool
```

Returns true iff no fibers are queued.

`src: lib/std/zest/uring_sched.zest:725`

### type `FutexBucketState`

```zest
pub const FutexBucketState = struct
```

Pure Core `.zest` index-linked waiter list for one sharded `FutexBucket`.

How: Links waiters via `u32` slot indices (`futex_prev` / `futex_next`)
stored out-of-band in `FiberSlotMeta`. The caller holds the shard's `OsMutex`
around every call.

`src: lib/std/zest/uring_sched.zest:743`

#### func `FutexBucketState.isEmpty`

```zest
pub fn isEmpty(self: *const FutexBucketState) bool
```

Returns true iff the shard has neither userspace nor kernel waiters.

`src: lib/std/zest/uring_sched.zest:752`

#### func `FutexBucketState.pushBack`

```zest
pub fn pushBack(
        self: *FutexBucketState,
        waiter_idx: u32,
        waiter: *FiberSlotMeta,
        tail_meta: ?*FiberSlotMeta,
        addr: usize,
        cancelable: bool,
    ) void
```

Appends `waiter_idx` to the tail of this bucket's intrusive waiter list.

`src: lib/std/zest/uring_sched.zest:757`

#### func `FutexBucketState.unlink`

```zest
pub fn unlink(
        self: *FutexBucketState,
        waiter_idx: u32,
        waiter: *FiberSlotMeta,
        prev_meta: ?*FiberSlotMeta,
        next_meta: ?*FiberSlotMeta,
    ) void
```

Unlinks `waiter_idx` from this bucket given optional `prev_meta` and
`next_meta` resolved by the kernel from `waiter.futex_prev` / `futex_next`.

`src: lib/std/zest/uring_sched.zest:785`

### type `LocalFreelist`

```zest
pub const LocalFreelist = struct
```

Per-worker out-of-band freelist header for one `StackClass`.

Why: Stores only a `u32` slot index head and `u16` count — freelist chains
traverse `FiberSlotMeta.free_next`, NEVER touching Page 0 of any fiber stack.

`src: lib/std/zest/uring_sched.zest:818`

#### func `LocalFreelist.push`

```zest
pub fn push(self: *LocalFreelist, slot_idx: u32, slot_meta: *FiberSlotMeta) bool
```

Pushes `slot_idx` onto the head of this thread-local freelist.
Returns true if `count > max_local_free` and the caller should spill a
batch back to the shared slab freelist.

`src: lib/std/zest/uring_sched.zest:825`

#### func `LocalFreelist.pop`

```zest
pub fn pop(self: *LocalFreelist, next_idx: u32) u32
```

Pops the head slot index from this thread-local freelist, given its
`next_idx` (`slots[head].meta.free_next`), or returns `null` if empty.

`src: lib/std/zest/uring_sched.zest:836`

#### func `LocalFreelist.isEmpty`

```zest
pub fn isEmpty(self: *const LocalFreelist) bool
```

Returns true iff this local freelist has cached slots.

`src: lib/std/zest/uring_sched.zest:846`

### type `WorkerState`

```zest
pub const WorkerState = enum(u8)
```

Explicit lifecycle state of an OS worker thread in the pool.

`src: lib/std/zest/uring_sched.zest:852`

### type `SchedulePolicy`

```zest
pub const SchedulePolicy = struct
```

Pure scheduling policy decisions computed in Core `.zest`.

`src: lib/std/zest/uring_sched.zest:862`

#### func `SchedulePolicy.singlePeerWakeCount`

```zest
pub fn singlePeerWakeCount(caller_busy: bool, prev_displaced: bool) u32
```

Computes how many peer workers should be woken or lazily spawned when
scheduling a single fiber (`prev_displaced` is true if `runnext.swap`
evicted a previous fiber into `runq`).

`src: lib/std/zest/uring_sched.zest:866`

#### func `SchedulePolicy.batchPeerWakeCount`

```zest
pub fn batchPeerWakeCount(batch_count: u32, caller_busy: bool) u32
```

Computes how many peer workers should be woken or lazily spawned when
scheduling a batch of `batch_count` ready fibers.

Why: When `caller_busy` is true (either running a fiber or `idle()` has
already claimed `first_ready` into `maybe_ready_fiber`), this worker will
NOT immediately drain `runq`, so all `batch_count` fibers need peer
workers; when `caller_busy` is false, this worker will execute 1 itself.

`src: lib/std/zest/uring_sched.zest:877`

### type `CqeUserdata`

```zest
pub const CqeUserdata = struct
```

Pure Core `.zest` encoder/decoder for `io_uring` CQE `user_data` words.

Layout:
- `0..15`: reserved control/maintenance events (`unused`, `wakeup`,
  `futex_wake`, `close`, `cleanup`, `exit`).
- `>= 16`: `(@as(u64, fiber_id.toU32()) << 2) | tag`, where:
  - `tag = 0`: normal fiber I/O completion
  - `tag = 1`: cross-thread `MSG_RING` cancellation targeting `fiber_id`
               (generation-checked against `slot.meta.gen`!)
  - `tag = 2`: `PBUF_RING` `RECV` completion for `fiber_id`
Because valid `FiberId`s always have `gen >= 1` in bits `20..31`,
`(fiber_id.toU32() << 2)` is always `>= 0x0040_0000`, completely disjoint
from reserved tags `0..15`.

`src: lib/std/zest/uring_sched.zest:896`

#### const `CqeUserdata.unused`

```zest
pub const unused: u64 = 0
```

`src: lib/std/zest/uring_sched.zest:897`

#### const `CqeUserdata.wakeup`

```zest
pub const wakeup: u64 = 1
```

`src: lib/std/zest/uring_sched.zest:898`

#### const `CqeUserdata.futex_wake`

```zest
pub const futex_wake: u64 = 2
```

`src: lib/std/zest/uring_sched.zest:899`

#### const `CqeUserdata.close`

```zest
pub const close: u64 = 3
```

`src: lib/std/zest/uring_sched.zest:900`

#### const `CqeUserdata.cleanup`

```zest
pub const cleanup: u64 = 4
```

`src: lib/std/zest/uring_sched.zest:901`

#### const `CqeUserdata.exit`

```zest
pub const exit: u64 = 5
```

`src: lib/std/zest/uring_sched.zest:902`

#### const `CqeUserdata.tag_fiber_io`

```zest
pub const tag_fiber_io: u2 = 0
```

`src: lib/std/zest/uring_sched.zest:904`

#### const `CqeUserdata.tag_fiber_cancel`

```zest
pub const tag_fiber_cancel: u2 = 1
```

`src: lib/std/zest/uring_sched.zest:905`

#### const `CqeUserdata.tag_fiber_pbuf`

```zest
pub const tag_fiber_pbuf: u2 = 2
```

`src: lib/std/zest/uring_sched.zest:906`

#### const `CqeUserdata.tag_multishot`

```zest
pub const tag_multishot: u2 = 3
```

`src: lib/std/zest/uring_sched.zest:907`

#### const `CqeUserdata.Decoded`

```zest
pub const Decoded = union(enum) {
        unused,
        wakeup,
        futex_wake,
        close,
        cleanup,
        exit,
        fiber_io: FiberId,
        fiber_cancel: FiberId,
        fiber_pbuf: FiberId,
        multishot_recv: usize,
    }
```

`src: lib/std/zest/uring_sched.zest:909`

#### func `CqeUserdata.encodeFiberIo`

```zest
pub fn encodeFiberIo(id: FiberId) u64
```

Encodes a normal fiber I/O completion `user_data`.

`src: lib/std/zest/uring_sched.zest:923`

#### func `CqeUserdata.encodeFiberCancel`

```zest
pub fn encodeFiberCancel(id: FiberId) u64
```

Encodes a generation-tagged cross-thread cancellation `MSG_RING` payload.

`src: lib/std/zest/uring_sched.zest:929`

#### func `CqeUserdata.encodeFiberPbuf`

```zest
pub fn encodeFiberPbuf(id: FiberId) u64
```

Encodes a `PBUF_RING` `RECV` completion `user_data`.

`src: lib/std/zest/uring_sched.zest:935`

#### func `CqeUserdata.encodeMultishotRecv`

```zest
pub fn encodeMultishotRecv(rx_addr: usize) u64
```

Encodes a multishot `RECV` completion `user_data` targeting an 8-byte-aligned
`RecvStream` address (`addr >= 16` and `addr & 7 == 0`).

`src: lib/std/zest/uring_sched.zest:942`

#### func `CqeUserdata.decode`

```zest
pub fn decode(raw: u64) Decoded
```

Decodes a raw CQE `user_data` word into a strongly typed `Decoded` event.

`src: lib/std/zest/uring_sched.zest:949`

