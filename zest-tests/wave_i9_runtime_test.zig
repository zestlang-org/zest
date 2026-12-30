const std = @import("std");
const testing = std.testing;

// 1. Exhaustive dynamic `.memcpy` (leaf, non-leaf, permuted args, live-reg preservation,
//    non-deref len==0, volatile guard): exercises every length 0..512 and alignments 0..15.
noinline fn dynMemcpyLeaf(dst: [*]u8, src: [*]const u8, len: usize) callconv(.c) void {
    @memcpy(dst[0..len], src[0..len]);
}

// Reordered C-ABI args to stress fixed-register moves (`rdi/rsi/rcx` permutation):
// len arrives in rdi, dst in rsi, src in rdx!
noinline fn dynMemcpyPermuted(len: usize, dst: [*]u8, src: [*]const u8) callconv(.c) usize {
    @memcpy(dst[0..len], src[0..len]);
    return len;
}

var g_flush_calls: u64 = 0;

noinline fn fakeFlush(buf: [*]const u8, n: usize) callconv(.c) u64 {
    g_flush_calls +%= 1;
    var acc: u64 = 0;
    for (0..n) |i| acc = acc *% 131 +% buf[i];
    return acc;
}

// Non-leaf hot loop (`internal_putbytes` shape) with live locals preserved across `rep_movsq_fast`!
noinline fn dynMemcpyNonLeafLoop(
    dst: [*]u8,
    src: [*]const u8,
    total: usize,
    chunk: usize,
    k1: u64,
    k2: u64,
) callconv(.c) u64 {
    var off: usize = 0;
    var acc: u64 = (k1 *% 17) ^ (k2 +% 31);
    while (off < total) {
        const rem = total - off;
        const n = @min(rem, chunk);
        if (n == 0) {
            acc +%= fakeFlush(dst, 1);
            break;
        }
        @memcpy(dst[off .. off + n], src[off .. off + n]);
        acc ^= (k1 +% off) *% 3 ^ k2;
        off += n;
    }
    return acc ^ k1 ^ k2;
}

// Tiny `.memcpy` helper inside a leaf-fast-path caller (`internal_putbytes` / `_zrun` / `_copy` shape)
noinline fn tinyMemcpyWrapperCaller(dst: [*]u8, src: ?[*]const u8, n: usize) callconv(.c) u64 {
    if (n == 0) return 0;
    (struct {
        fn _copy(_ds: anytype, _ss: anytype, _n: usize) void {
            const _md: []u8 = switch (@typeInfo(@TypeOf(_ds))) {
                .pointer => |_zpi| switch (_zpi.size) {
                    .slice => if (_zpi.child == u8) _ds[0.._n] else std.mem.sliceAsBytes(_ds)[0.._n],
                    .one => if (@typeInfo(_zpi.child) == .array) (if (@typeInfo(_zpi.child).array.child == u8) _ds[0.._n] else std.mem.sliceAsBytes(_ds[0..])[0.._n]) else if (@typeInfo(_zpi.child) != .@"opaque" and _n <= @sizeOf(_zpi.child)) std.mem.asBytes(_ds)[0.._n] else @as([*]u8, @ptrCast(_ds))[0.._n],
                    .many, .c => @as([*]u8, @ptrCast(_ds))[0.._n],
                },
                else => @as([*]u8, @ptrCast(_ds))[0.._n],
            };
            const _ms: []const u8 = switch (@typeInfo(@TypeOf(_ss))) {
                .pointer => |_zpi| switch (_zpi.size) {
                    .slice => if (_zpi.child == u8) _ss[0.._n] else std.mem.sliceAsBytes(_ss)[0.._n],
                    .one => if (@typeInfo(_zpi.child) == .array) (if (@typeInfo(_zpi.child).array.child == u8) _ss[0.._n] else std.mem.sliceAsBytes(_ss[0..])[0.._n]) else if (@typeInfo(_zpi.child) != .@"opaque" and _n <= @sizeOf(_zpi.child)) std.mem.asBytes(_ss)[0.._n] else @as([*]const u8, @ptrCast(_ss))[0.._n],
                    .many, .c => @as([*]const u8, @ptrCast(_ss))[0.._n],
                },
                .array => |_zai| if (_zai.child == u8) _ss[0.._n] else std.mem.sliceAsBytes(&_ss)[0.._n],
                else => @as([*]const u8, @ptrCast(_ss))[0.._n],
            };
            @memcpy(_md, _ms);
        }
        fn _zrun(_d_in: anytype, _s_in: anytype, _n: usize) void {
            if (_n == 0) return;
            _copy(_d_in, _s_in.?, _n);
        }
    })._zrun(dst, src, n);
    return n;
}

// 2. Combined bitmask zero-tests (`HeapTupleSatisfiesMVCC` shape), `test_imm_setcc`,
//    `test_imm_select_gp`, and signed-overflow guard for `LastCmp` `.zero_zf`.
noinline fn mvccMaskCheck(infomask: u16) callconv(.c) bool {
    const a = (infomask & 0x0800) != 0;
    const b = (infomask & 0x0080) != 0;
    if (!a and !b) {
        return (infomask & 0x1050) == 0x0040;
    }
    return true;
}

noinline fn maskDisjunctionBool(x: u32) callconv(.c) bool {
    return ((x & 0x0800) != 0) or ((x & 0x0080) != 0);
}

noinline fn maskTestSelect(x: u32, t_val: u64, f_val: u64) callconv(.c) u64 {
    return if ((x & 0x0880) == 0) t_val else f_val;
}

// Signed overflow guard: `a -% b < 0` MUST NOT reuse `sub`'s OF flag!
// Example: `a = minInt(i32)`, `b = 1` -> `a -% b = maxInt(i32) > 0` (`SF=0, OF=1`, so `jl` is TRUE
// even though the wrapping result is POSITIVE!).
noinline fn wrappingSubIsNeg(a: i32, b: i32) callconv(.c) bool {
    const d: i32 = a -% b;
    return d < 0;
}

noinline fn wrappingAddIsNeg(a: i32, b: i32) callconv(.c) bool {
    const s: i32 = a +% b;
    return s < 0;
}

// 3. `lappend` shrink-wrap runtime test: exercises fast path, `list == null` slow alloc path
//    (modifies deferred `list` reg inside `C1`), and `len >= max` slow enlarge path (`C2`).
const FakeList = extern struct {
    tag: i32,
    length: i32,
    max_length: i32,
    pad: i32,
    elements: [*]u64,
    inline_elems: [4]u64,
};

var g_list_pool: [8]FakeList = undefined;
var g_list_pool_used: usize = 0;
var g_grow_buf: [64]u64 = undefined;
var g_grow_calls: u64 = 0;

noinline fn fakeNewList() callconv(.c) *FakeList {
    const l = &g_list_pool[g_list_pool_used];
    g_list_pool_used += 1;
    l.tag = 1;
    l.length = 0;
    l.max_length = 4;
    l.pad = 0;
    l.elements = &l.inline_elems;
    return l;
}

noinline fn fakeEnlargeList(l: *FakeList) callconv(.c) void {
    g_grow_calls +%= 1;
    const old_n: usize = @intCast(l.length);
    for (0..old_n) |i| g_grow_buf[i] = l.elements[i];
    l.elements = &g_grow_buf;
    l.max_length = 64;
}

noinline fn lappendLike(list_in: ?*FakeList, datum: u64) callconv(.c) *FakeList {
    var list: *FakeList = undefined;
    if (list_in) |l| {
        list = l;
        if (list.length >= list.max_length) {
            fakeEnlargeList(list);
        }
        list.length += 1;
    } else {
        list = fakeNewList();
        list.length = 1;
    }
    const idx: usize = @intCast(list.length - 1);
    list.elements[idx] = datum;
    return list;
}

test "Wave I9 runtime: exhaustive dynamic memcpy (0..512, align 0..15, canaries), bitmask/overflow, and lappend shrink-wrap" {
    // 1. Exhaustive dynamic memcpy over lengths 0..512 and alignments 0..15 with pre/post canaries.
    const canary_pre: u8 = 0xAA;
    const canary_post: u8 = 0x55;
    var src_raw: [640]u8 align(16) = undefined;
    var dst_raw: [640]u8 align(16) = undefined;
    for (&src_raw, 0..) |*b, i| {
        b.* = @truncate((i *% 73 +% 19) ^ (i >> 3));
    }

    for (0..513) |len| {
        const dst_off: usize = 16 + (len & 15);
        const src_off: usize = 16 + ((len * 7 + 3) & 15);
        @memset(&dst_raw, 0xEE);
        @memset(dst_raw[0..dst_off], canary_pre);
        @memset(dst_raw[dst_off + len ..], canary_post);

        if ((len % 3) == 0) {
            dynMemcpyLeaf(dst_raw[dst_off..].ptr, src_raw[src_off..].ptr, len);
        } else if ((len % 3) == 1) {
            const ret = dynMemcpyPermuted(len, dst_raw[dst_off..].ptr, src_raw[src_off..].ptr);
            try testing.expectEqual(len, ret);
        } else {
            const ret = tinyMemcpyWrapperCaller(dst_raw[dst_off..].ptr, src_raw[src_off..].ptr, len);
            try testing.expectEqual(len, ret);
        }

        for (dst_raw[0..dst_off]) |b| try testing.expectEqual(canary_pre, b);
        try testing.expectEqualSlices(u8, src_raw[src_off .. src_off + len], dst_raw[dst_off .. dst_off + len]);
        for (dst_raw[dst_off + len ..]) |b| try testing.expectEqual(canary_post, b);
    }

    // 1b. Zero-length copy with non-dereferenceable sentinel pointers MUST perform ZERO accesses!
    const bad_dst: [*]u8 = @ptrFromInt(0x1000);
    const bad_src: [*]const u8 = @ptrFromInt(0x2000);
    dynMemcpyLeaf(bad_dst, bad_src, 0);
    try testing.expectEqual(@as(usize, 0), dynMemcpyPermuted(0, bad_dst, bad_src));
    try testing.expectEqual(@as(u64, 0), tinyMemcpyWrapperCaller(bad_dst, null, 0));

    // 1c. Non-leaf hot loop preserving live values across `rep_movsq_fast` for all size tiers.
    for ([_]usize{ 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129 }) |chunk| {
        const total = @min(@as(usize, 300), chunk * 3 + 5);
        @memset(&dst_raw, 0xCC);
        const k1: u64 = 0x1122_3344_5566_7788 +% chunk;
        const k2: u64 = 0x99AA_BBCC_DDEE_FF01 ^ @as(u64, total);
        const got = dynMemcpyNonLeafLoop(dst_raw[16..].ptr, src_raw[19..].ptr, total, chunk, k1, k2);
        var exp: u64 = (k1 *% 17) ^ (k2 +% 31);
        var off: usize = 0;
        while (off < total) {
            const n = @min(total - off, chunk);
            exp ^= (k1 +% off) *% 3 ^ k2;
            off += n;
        }
        exp = exp ^ k1 ^ k2;
        try testing.expectEqual(exp, got);
        try testing.expectEqualSlices(u8, src_raw[19 .. 19 + total], dst_raw[16 .. 16 + total]);
        try testing.expectEqual(@as(u8, 0xCC), dst_raw[15]);
        try testing.expectEqual(@as(u8, 0xCC), dst_raw[16 + total]);
    }

    // 2. Combined bitmask tests & signed overflow EFLAGS safety.
    for ([_]u16{ 0x0000, 0x0040, 0x0050, 0x0080, 0x0800, 0x0880, 0x1040, 0xFFFF }) |m| {
        const expected = if ((m & 0x0880) == 0) ((m & 0x1050) == 0x0040) else true;
        try testing.expectEqual(expected, mvccMaskCheck(m));
        try testing.expectEqual((m & 0x0880) != 0, maskDisjunctionBool(m));
        const exp_sel: u64 = if ((m & 0x0880) == 0) 0xAAA else 0xBBB;
        try testing.expectEqual(exp_sel, maskTestSelect(m, 0xAAA, 0xBBB));
    }
    // Signed overflow cases for `LastCmp` `.zero_zf`:
    try testing.expectEqual(false, wrappingSubIsNeg(std.math.minInt(i32), 1)); // wraps to +maxInt!
    try testing.expectEqual(true, wrappingSubIsNeg(std.math.maxInt(i32), -1)); // wraps to -minInt!
    try testing.expectEqual(true, wrappingSubIsNeg(5, 10));
    try testing.expectEqual(false, wrappingSubIsNeg(10, 5));
    try testing.expectEqual(true, wrappingAddIsNeg(std.math.maxInt(i32), 1)); // wraps to minInt!
    try testing.expectEqual(false, wrappingAddIsNeg(std.math.minInt(i32), -1)); // wraps to maxInt!

    // 3. `lappendLike` shrink-wrap: C1 (null alloc), fast path (3 appends), C2 (enlarge), fast path again.
    g_list_pool_used = 0;
    g_grow_calls = 0;
    var lst = lappendLike(null, 100);
    try testing.expectEqual(@as(usize, 1), g_list_pool_used);
    try testing.expectEqual(@as(i32, 1), lst.length);
    try testing.expectEqual(@as(u64, 100), lst.elements[0]);

    lst = lappendLike(lst, 200);
    lst = lappendLike(lst, 300);
    lst = lappendLike(lst, 400);
    try testing.expectEqual(@as(u64, 0), g_grow_calls);
    try testing.expectEqual(@as(i32, 4), lst.length);

    lst = lappendLike(lst, 500);
    try testing.expectEqual(@as(u64, 1), g_grow_calls);
    lst = lappendLike(lst, 600);
    try testing.expectEqual(@as(i32, 6), lst.length);
    for ([_]u64{ 100, 200, 300, 400, 500, 600 }, 0..) |v, i| {
        try testing.expectEqual(v, lst.elements[i]);
    }
}
