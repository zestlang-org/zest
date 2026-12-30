const std = @import("std");
const testing = std.testing;

const DatumPair = extern struct {
    pad0: u64,
    pad1: u64,
    pad2: u64,
    pad3: u64,
    arg0: u64,
    pad4: u64,
    arg1: u64,
};

/// Mirrors PostgreSQL `int4eq`: `trunc(load.i64)` + `select(icmp eq, 1, 0)` + `sext.i64`.
noinline fn int4EqLike(fcinfo: *const DatumPair) callconv(.c) i64 {
    const a: i32 = @bitCast(@as(u32, @truncate(fcinfo.arg0)));
    const b: i32 = @bitCast(@as(u32, @truncate(fcinfo.arg1)));
    return @as(i64, @as(i32, if (a == b) 1 else 0));
}

noinline fn int4LtInvLike(a: i32, b: i32) callconv(.c) i32 {
    return if (a < b) 0 else 1;
}

/// IEEE-754 NaN guard for `select(fcmp, 0, 1)` and `select(fcmp, 1, 0)`.
noinline fn fcmpSelectZeroOne(a: f64, b: f64) callconv(.c) i32 {
    return if (a == b) 0 else 1;
}

noinline fn fcmpSelectOneZero(a: f64, b: f64) callconv(.c) i32 {
    return if (a == b) 1 else 0;
}

/// Negative guard: `sext` of negative i32 MUST sign-extend properly.
noinline fn sextArbitraryI32(x: i32) callconv(.c) i64 {
    return @as(i64, x);
}

const FakeList = extern struct {
    tag: i32,
    length: i32,
    max_length: i32,
    pad: i32,
    elements: [*]u64,
    inline_elems: [4]u64,
};

var g_alloc_list: FakeList = undefined;
var g_enlarge_calls: u32 = 0;

noinline fn fakeAllocList() callconv(.c) *FakeList {
    return &g_alloc_list;
}

noinline fn fakeEnlargeList(l: *FakeList, min_len: i32) callconv(.c) void {
    g_enlarge_calls += 1;
    l.max_length = min_len + 4;
}

/// Mirrors PostgreSQL `lappend`: join-block store-to-load forwarding across `phi_list`.
noinline fn lappendLike(list_in: ?*FakeList, val: u64) callconv(.c) *FakeList {
    var list: *FakeList = undefined;
    if (list_in == null) {
        list = fakeAllocList();
        list.tag = 1;
        list.length = 1;
        list.max_length = 4;
        list.elements = &list.inline_elems;
    } else {
        list = list_in.?;
        if (list.length >= list.max_length) {
            fakeEnlargeList(list, list.length + 1);
        }
        list.length += 1;
    }
    const idx: usize = @intCast(list.length - 1);
    list.elements[idx] = val;
    return list;
}

/// Mirrors PostgreSQL `socket_putmessage` 2-state `enum { s0, s1 }` goto loop.
var g_busy: bool = false;
var g_put_fail_at: i32 = -1;
var g_put_calls: i32 = 0;

noinline fn fakePutBytes(n: i32) callconv(.c) i32 {
    const idx = g_put_calls;
    g_put_calls += 1;
    return if (idx == g_put_fail_at) -1 else n * 0;
}

noinline fn socketPutMessageLike(a: i32, b: i32) callconv(.c) i32 {
    if (g_busy) return 0;
    g_busy = true;
    var pc: enum { s0, s1 } = .s0;
    loop: while (true) {
        switch (pc) {
            .s0 => {
                if (fakePutBytes(a) != 0) {
                    pc = .s1;
                    continue :loop;
                }
                if (fakePutBytes(b) != 0) {
                    pc = .s1;
                    continue :loop;
                }
                g_busy = false;
                return 0;
            },
            .s1 => {
                g_busy = false;
                return -1;
            },
        }
    }
}

/// Mirrors PostgreSQL `ResourceOwnerEnlarge` DAG cold-rejoin (`errstart` -> `bb1` -> fast `ret` or slow path).
const FakeOwner = extern struct {
    releasing: u8,
    narr: u8,
    nhash: u32,
    hash_cap: u32,
    arr: [32]u64,
};

var g_err_hits: u32 = 0;
var g_slow_hits: u32 = 0;

noinline fn fakeErrStart() callconv(.c) void {
    g_err_hits += 1;
}

noinline fn fakeSlowRehash(owner: *FakeOwner) callconv(.c) void {
    g_slow_hits += 1;
    owner.hash_cap = 64;
    owner.narr = 0;
}

noinline fn resOwnerEnlargeLike(owner: *FakeOwner) callconv(.c) void {
    if (owner.releasing != 0) {
        fakeErrStart();
    }
    if (owner.narr < 32) return;
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < owner.narr) : (i += 1) {
        var x = owner.arr[i];
        x ^= x >> 33;
        x *%= 0xff51afd7ed558ccd;
        x ^= x >> 33;
        x *%= 0xc4ceb9fe1a85ec53;
        x ^= x >> 33;
        acc +%= x +% 0x49a0f4dd15e5a8e3;
    }
    owner.nhash +%= @truncate(acc);
    fakeSlowRehash(owner);
}

/// Explicit `align(64)` MUST be respected even when default x86_64 function alignment is 16B!
noinline fn aligned64Fn(x: u64) align(64) callconv(.c) u64 {
    return x *% 3 +% 7;
}

test "Wave I4 runtime: int4eq, inverted select, fcmp NaN, sext negative, lappend, i1 state machine, ResourceOwnerEnlarge, align(64)" {
    // 1. int4EqLike with high-32 garbage in 64-bit Datum slots!
    const dp_eq: DatumPair = .{
        .pad0 = 0,
        .pad1 = 0,
        .pad2 = 0,
        .pad3 = 0,
        .arg0 = 0xdeadbeef_0000002a,
        .pad4 = 0,
        .arg1 = 0xcafebabe_0000002a,
    };
    const dp_ne: DatumPair = .{
        .pad0 = 0,
        .pad1 = 0,
        .pad2 = 0,
        .pad3 = 0,
        .arg0 = 0x00000000_0000002a,
        .pad4 = 0,
        .arg1 = 0x00000000_0000002b,
    };
    try testing.expectEqual(@as(i64, 1), int4EqLike(&dp_eq));
    try testing.expectEqual(@as(i64, 0), int4EqLike(&dp_ne));

    try testing.expectEqual(@as(i32, 0), int4LtInvLike(-5, 10));
    try testing.expectEqual(@as(i32, 1), int4LtInvLike(10, 10));
    try testing.expectEqual(@as(i32, 1), int4LtInvLike(10, -5));

    // 2. IEEE-754 NaN safety on fcmp selects!
    const nan = std.math.nan(f64);
    try testing.expectEqual(@as(i32, 1), fcmpSelectZeroOne(nan, nan));
    try testing.expectEqual(@as(i32, 1), fcmpSelectZeroOne(nan, 1.0));
    try testing.expectEqual(@as(i32, 0), fcmpSelectZeroOne(3.5, 3.5));
    try testing.expectEqual(@as(i32, 0), fcmpSelectOneZero(nan, nan));
    try testing.expectEqual(@as(i32, 1), fcmpSelectOneZero(3.5, 3.5));

    // 3. Negative sext guard!
    try testing.expectEqual(@as(i64, -1), sextArbitraryI32(-1));
    try testing.expectEqual(@as(i64, std.math.minInt(i32)), sextArbitraryI32(std.math.minInt(i32)));
    try testing.expectEqual(@as(i64, 42), sextArbitraryI32(42));

    // 4. lappend join-block store-to-load forwarding!
    g_enlarge_calls = 0;
    const l1 = lappendLike(null, 0x1111);
    try testing.expectEqual(@as(i32, 1), l1.length);
    try testing.expectEqual(@as(u64, 0x1111), l1.elements[0]);
    const l2 = lappendLike(l1, 0x2222);
    try testing.expectEqual(l1, l2);
    try testing.expectEqual(@as(i32, 2), l2.length);
    try testing.expectEqual(@as(u64, 0x2222), l2.elements[1]);

    // 5. 2-state i1 goto state machine (`socket_putmessage` pattern)!
    g_busy = false;
    g_put_calls = 0;
    g_put_fail_at = -1;
    try testing.expectEqual(@as(i32, 0), socketPutMessageLike(1, 2));
    try testing.expect(!g_busy);
    g_put_calls = 0;
    g_put_fail_at = 1;
    try testing.expectEqual(@as(i32, -1), socketPutMessageLike(1, 2));
    try testing.expect(!g_busy);

    // 6. ResourceOwnerEnlarge DAG cold-rejoin (fast path, err-then-fast, err-then-slow, direct slow)!
    g_err_hits = 0;
    g_slow_hits = 0;
    var ow: FakeOwner = .{ .releasing = 0, .narr = 5, .nhash = 0, .hash_cap = 0, .arr = @splat(123) };
    resOwnerEnlargeLike(&ow);
    try testing.expectEqual(@as(u32, 0), g_err_hits);
    try testing.expectEqual(@as(u32, 0), g_slow_hits);
    ow.releasing = 1;
    resOwnerEnlargeLike(&ow);
    try testing.expectEqual(@as(u32, 1), g_err_hits);
    try testing.expectEqual(@as(u32, 0), g_slow_hits);
    ow.narr = 32;
    resOwnerEnlargeLike(&ow);
    try testing.expectEqual(@as(u32, 2), g_err_hits);
    try testing.expectEqual(@as(u32, 1), g_slow_hits);
    try testing.expectEqual(@as(u8, 0), ow.narr);

    // 7. Explicit align(64) preserved!
    try testing.expectEqual(@as(usize, 0), @intFromPtr(&aligned64Fn) % 64);
    try testing.expectEqual(@as(u64, 37), aligned64Fn(10));
}
