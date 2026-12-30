const std = @import("std");
const testing = std.testing;

const SubEntry = extern struct {
    a: u64,
    b: u64,
    c: u32,
    d: u32,
    e: ?*anyopaque,
    f: u64,
};

/// Mirrors PostgreSQL's `GinState` (struct containing `[32]SubStruct` arrays > 64 B).
const LargeGinLike = extern struct {
    hdr: ?*anyopaque,
    flag: bool,
    entries_a: [32]SubEntry,
    entries_b: [32]SubEntry,
    flags: [32]bool,
    oids: [32]u32,
};

const LargeUnion = extern union {
    raw: [128]u8,
    words: [16]u64,
};

noinline fn leafZeroArray1024(out: *[1024]u8) void {
    var tmp: [1024]u8 = @splat(0);
    // Keep `tmp` alive and inspectable without being dead-store eliminated.
    const vp: *volatile u8 = &tmp[511];
    _ = vp.*;
    out.* = tmp;
}

noinline fn leafZeroStruct2048(out_sum: *u64) void {
    const Big = extern struct {
        a: [256]u64,
    };
    var s: Big = std.mem.zeroes(Big);
    const vp: *volatile u64 = &s.a[0];
    _ = vp.*;
    var sum: u64 = 0;
    for (s.a) |x| sum +%= x;
    out_sum.* = sum;
}

noinline fn leafZeroGinLike(out_sum: *u64) void {
    var g: LargeGinLike = comptime blk: {
        var z: LargeGinLike = undefined;
        z.hdr = null;
        z.flag = false;
        z.entries_a = @splat(.{ .a = 0, .b = 0, .c = 0, .d = 0, .e = null, .f = 0 });
        z.entries_b = @splat(.{ .a = 0, .b = 0, .c = 0, .d = 0, .e = null, .f = 0 });
        z.flags = @splat(false);
        z.oids = @splat(0);
        break :blk z;
    };
    const vp: *volatile u32 = &g.oids[31];
    _ = vp.*;
    var acc: u64 = @intFromBool(g.flag) + @intFromPtr(g.hdr);
    for (g.entries_a) |e| acc +%= e.a +% e.b +% e.c +% e.d +% @intFromPtr(e.e) +% e.f;
    for (g.entries_b) |e| acc +%= e.a +% e.b +% e.c +% e.d +% @intFromPtr(e.e) +% e.f;
    for (g.flags) |fl| acc +%= @intFromBool(fl);
    for (g.oids) |o| acc +%= o;
    out_sum.* = acc;
}

noinline fn leafZeroUnion128(out_sum: *u64) void {
    var u: LargeUnion = comptime .{ .raw = @splat(0) };
    const vp: *volatile u8 = &u.raw[127];
    _ = vp.*;
    var sum: u64 = 0;
    for (u.words) |w| sum +%= w;
    out_sum.* = sum;
}

noinline fn threeWayCmpI32(a: i32, b: i32) callconv(.c) i32 {
    return @as(i32, @intFromBool(a > b)) - @as(i32, @intFromBool(a < b));
}

noinline fn denseSwitch(k: u32) callconv(.c) i64 {
    return switch (k) {
        0 => 101,
        1 => 202,
        2 => 303,
        3 => 404,
        4 => 505,
        5 => 606,
        6 => 707,
        7 => 808,
        8 => 909,
        9 => 1010,
        10 => 1111,
        11 => 1212,
        else => -1,
    };
}

var cold_sink_a: usize = 0;
var cold_sink_b: usize = 0;

noinline fn coldErrHelper(a: *u64, b: *u64) callconv(.c) void {
    cold_sink_a +%= a.*;
    cold_sink_b +%= b.*;
}

noinline fn allocSetFreeLike(arr: [*]u64) callconv(.c) void {
    const ptr: *u64 = &arr[1];
    const hdr_ptr: *u64 = &arr[0];
    const hdr = hdr_ptr.*;
    if ((hdr & 0x10) == 0) {
        ptr.* = @intFromPtr(hdr_ptr);
        return;
    }
    coldErrHelper(ptr, hdr_ptr);
    coldErrHelper(hdr_ptr, ptr);
    ptr.* = hdr +% 1;
}

noinline fn rbpDerefHelper(p0: *const u64, p1: *const u64) callconv(.c) u64 {
    coldErrHelper(@constCast(p0), @constCast(p1));
    return p0.* +% p1.* *% 3;
}

test "Wave I3 runtime: large stack zero-init produces exact zeros" {
    var buf: [1024]u8 = @splat(0x5a);
    leafZeroArray1024(&buf);
    for (buf) |b| try testing.expectEqual(@as(u8, 0), b);

    var s1: u64 = 999;
    leafZeroStruct2048(&s1);
    try testing.expectEqual(@as(u64, 0), s1);

    var s2: u64 = 999;
    leafZeroGinLike(&s2);
    try testing.expectEqual(@as(u64, 0), s2);

    var s3: u64 = 999;
    leafZeroUnion128(&s3);
    try testing.expectEqual(@as(u64, 0), s3);
}

test "Wave I3 runtime: three-way cmp, dense switch, AllocSetFree shrink-wrap & rbp deref" {
    try testing.expectEqual(@as(i32, -1), threeWayCmpI32(-5, 10));
    try testing.expectEqual(@as(i32, 0), threeWayCmpI32(42, 42));
    try testing.expectEqual(@as(i32, 1), threeWayCmpI32(100, -1));
    try testing.expectEqual(@as(i32, -1), threeWayCmpI32(std.math.minInt(i32), std.math.maxInt(i32)));
    try testing.expectEqual(@as(i32, 1), threeWayCmpI32(std.math.maxInt(i32), std.math.minInt(i32)));

    for (0..12) |i| {
        try testing.expectEqual(@as(i64, @intCast((i + 1) * 101)), denseSwitch(@intCast(i)));
    }
    try testing.expectEqual(@as(i64, -1), denseSwitch(99));

    var fast_pair = [2]u64{ 0x0, 0xdead };
    allocSetFreeLike(&fast_pair);
    try testing.expectEqual(@intFromPtr(&fast_pair[0]), fast_pair[1]);

    cold_sink_a = 0;
    cold_sink_b = 0;
    var cold_pair = [2]u64{ 0x10, 77 };
    allocSetFreeLike(&cold_pair);
    try testing.expectEqual(@as(u64, 0x11), cold_pair[1]);
    try testing.expectEqual(@as(usize, 77 + 0x10), cold_sink_a);
    try testing.expectEqual(@as(usize, 0x10 + 77), cold_sink_b);

    const x0: u64 = 12345;
    const x1: u64 = 67890;
    try testing.expectEqual(@as(u64, 12345 + 67890 * 3), rbpDerefHelper(&x0, &x1));
}
