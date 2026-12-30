const std = @import("std");
const testing = std.testing;

// 1. `AllocSetReset` constant-span zero-fill loop pattern:
//    Zeroes `[&s.freelist[0] .. &s.freelist[11])` (88 bytes) via pointer loop.
const FakeAllocSet = extern struct {
    header: [11]u64,
    freelist: [11]u64,
    sentinel: u64,
};

export fn resetFakeAllocSet(set: *FakeAllocSet) callconv(.c) void {
    var p: [*]u64 = &set.freelist;
    const end: [*]u64 = @ptrCast(&set.sentinel);
    while (@intFromPtr(p) < @intFromPtr(end)) : (p += 1) {
        p[0] = 0;
    }
}

// 2. `pq_getmessage` pattern: YMM zero-init on slow branch followed by C call,
//    joined with scalar fast path.
noinline fn dummyBarrier(p: *align(1) [160]u8) callconv(.c) i32 {
    return @intCast(p[0] +% p[159]);
}

noinline fn dummyFollowup(x: i32) callconv(.c) i32 {
    return x +% 7;
}

export fn pqStyleDispatch(flag: i32) callconv(.c) i32 {
    if (flag <= 0) return 0;
    var buf: [160]u8 = @splat(0);
    const r = dummyBarrier(&buf);
    if (r != 0) return dummyFollowup(r);
    return 1;
}

// 3. `palloc0` dual-path zero-fill pattern (hot aligned loop + fallback memset).
var backing_buf: [4096]u8 align(16) = undefined;

noinline fn fakeAlloc(sz: usize) callconv(.c) [*]u8 {
    @memset(backing_buf[0..sz], 0xAB);
    return &backing_buf;
}

export fn fakePalloc0(sz: usize) callconv(.c) [*]u8 {
    const ret = fakeAlloc(sz);
    if ((sz & 7) == 0 and sz <= 1024) {
        var p: [*]u64 = @ptrCast(@alignCast(ret));
        const end: [*]u64 = @ptrCast(@alignCast(ret + sz));
        while (@intFromPtr(p) < @intFromPtr(end)) : (p += 1) {
            p[0] = 0;
        }
    } else if (sz != 0) {
        @memset(ret[0..sz], 0);
    }
    return ret;
}

// 4. `lappend` diamond join with `list->elements` store-to-load forwarding.
const FakeList = extern struct {
    tag: u32,
    length: i32,
    max_length: i32,
    _pad: u32,
    elements: [*]u64,
    initial_elements: [5]u64,
};

var list_pool: [8]FakeList = undefined;
var list_pool_idx: usize = 0;
var ext_elems: [16]u64 = undefined;

noinline fn fakeNewList() callconv(.c) *FakeList {
    const l = &list_pool[list_pool_idx];
    list_pool_idx += 1;
    l.tag = 1;
    l.length = 1;
    l.max_length = 5;
    l.elements = &l.initial_elements;
    return l;
}

noinline fn fakeEnlargeList(l: *FakeList, min_len: i32) callconv(.c) void {
    const old_n: usize = @intCast(l.length);
    for (0..old_n) |i| ext_elems[i] = l.elements[i];
    l.elements = &ext_elems;
    l.max_length = @max(min_len, 16);
}

export fn fakeLappend(list_in: ?*FakeList, datum: u64) callconv(.c) *FakeList {
    var list: *FakeList = undefined;
    if (list_in == null) {
        list = fakeNewList();
    } else {
        list = list_in.?;
        if (list.length >= list.max_length) {
            fakeEnlargeList(list, list.length + 1);
        }
        list.length += 1;
    }
    const idx: usize = @intCast(list.length - 1);
    list.elements[idx] = datum;
    return list;
}

test "Wave I11 runtime: AllocSetReset, pq_getmessage, palloc0, lappend" {
    // 1. AllocSetReset constant-span 88-byte zero fill
    var set: FakeAllocSet = undefined;
    @memset(&set.header, 0x1111_2222_3333_4444);
    @memset(&set.freelist, 0xDEAD_BEEF_CAFE_BABE);
    set.sentinel = 0x9999_8888_7777_6666;
    resetFakeAllocSet(&set);
    for (set.header) |v| try testing.expectEqual(@as(u64, 0x1111_2222_3333_4444), v);
    for (set.freelist) |v| try testing.expectEqual(@as(u64, 0), v);
    try testing.expectEqual(@as(u64, 0x9999_8888_7777_6666), set.sentinel);

    // 2. pq_getmessage YMM + call + hot return
    try testing.expectEqual(@as(i32, 0), pqStyleDispatch(0));
    try testing.expectEqual(@as(i32, 1), pqStyleDispatch(1));

    // 3. palloc0 aligned, small, unaligned, and >1024B paths
    for ([_]usize{ 0, 8, 24, 64, 128, 1024, 13, 37, 1500, 2048 }) |sz| {
        const p = fakePalloc0(sz);
        for (0..sz) |i| try testing.expectEqual(@as(u8, 0), p[i]);
    }

    // 4. lappend(NIL), fast append, and enlarge_list
    list_pool_idx = 0;
    var l = fakeLappend(null, 100);
    try testing.expectEqual(@as(i32, 1), l.length);
    try testing.expectEqual(@as(u64, 100), l.elements[0]);
    for (1..8) |i| {
        l = fakeLappend(l, 100 + @as(u64, i));
    }
    try testing.expectEqual(@as(i32, 8), l.length);
    for (0..8) |i| {
        try testing.expectEqual(100 + @as(u64, i), l.elements[i]);
    }
}
