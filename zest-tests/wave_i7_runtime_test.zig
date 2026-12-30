const std = @import("std");
const testing = std.testing;

// 1. Dead non-volatile load vs volatile / atomic load preservation.
var g_vol_counter: u64 = 0;

noinline fn deadAndLiveLoads(p: *const [4]u64, v: *volatile u64, a: *std.atomic.Value(u64)) u64 {
    const unused_nv = p[0]; // dead non-volatile load -> DCE'd
    _ = unused_nv;
    const unused_vol = v.*; // dead volatile load -> MUST be preserved
    _ = unused_vol;
    const unused_atom = a.load(.acquire); // dead atomic load -> MUST be preserved
    _ = unused_atom;
    return p[2] +% p[3];
}

// 2. Loop-IV mul strength reduction with cold call, wrapping 32/64-bit overflow, and `i * 13 + round`.
var g_cold_hits: u64 = 0;

noinline fn coldHook(x: u64) void {
    @branchHint(.cold);
    g_cold_hits +%= x ^ 0x1234;
}

noinline fn ivsrColdCallLoop64(n: u64, round: u64, trigger_at: u64) u64 {
    var acc: u64 = 0;
    var i: u64 = 0;
    while (i < n) : (i += 1) {
        const key = (i *% 0x9e3779b1) ^ (round *% 0x517cc1b727220a95);
        if (i == trigger_at) {
            coldHook(key);
        }
        const val = i *% 13 +% round;
        acc +%= key ^ val;
    }
    return acc;
}

noinline fn ivsrWrap32(start: u32, count: u32, bias: u32) u32 {
    var acc: u32 = 0;
    var i: u32 = start;
    var rem: u32 = count;
    while (rem > 0) : (rem -= 1) {
        acc +%= (i *% 0x9e3779b1) +% bias;
        i -%= 3;
    }
    return acc;
}

// 3. Wyhash-like 64-bit constant reuse across a short call-free diamond with a cold call elsewhere.
noinline fn wyhashLike(x: u64, flag: bool, do_cold: bool) u64 {
    if (do_cold) {
        coldHook(x);
    }
    const secret: u64 = 0xe7037ed1a0b428db;
    const a = std.math.rotl(u64, x, 32) ^ secret;
    const extra: u64 = if (flag) x +% 1 else 0;
    const prod = @as(u128, a) * @as(u128, x ^ 0x1ff5c2923a788d2c);
    const lo: u64 = @truncate(prod);
    const hi: u64 = @truncate(prod >> 64);
    return (lo ^ extra) ^ (hi ^ secret);
}

// 4. Switch with many arms collapsing to default (StartTransactionCommand pattern).
noinline fn switchRedundantArms(state: u32, x: u64) callconv(.c) u64 {
    return switch (state) {
        0 => x *% 3 +% 7,
        3, 4, 7, 12, 15 => x +% 1,
        else => x +% 1,
    };
}

// 5a. Stack-passed 7th/8th arguments (`arg_addr + load`) with 8/16/32/64-bit signed & unsigned loads.
noinline fn stackArgsLoad(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    s6_u64: u64,
    s7_i16: i16,
    s8_u8: u8,
) callconv(.c) i64 {
    const base: i64 = @bitCast(a0 +% a1 +% a2 +% a3 +% a4 +% a5 +% s6_u64);
    return base +% @as(i64, s7_i16) +% @as(i64, s8_u8);
}

// 5b. 1-insn RMW memory ops (1/2/4/8B, widened `heap_fill_tuple` pattern, and aliasing store barrier!).
const RmwBuf = extern struct {
    flags16: u16,
    tag8: u8,
    pad8: u8,
    count32: u32,
    mask64: u64,
    mask64_big: u64,
};

noinline fn rmwUpdateAll(b: *RmwBuf) callconv(.c) void {
    // Exact `heap_fill_tuple` pattern: `u16` widened to `u32` and truncated back!
    b.flags16 = @truncate(@as(u32, b.flags16) & 0xfff8);
    b.tag8 |= 0x80;
    b.pad8 ^= 0x55;
    b.count32 +%= 7;
    b.mask64 &= 0xffff_ffff_ffff_fff8; // fits in signed imm32 (-8)
    b.mask64_big &= 0x0000_0000_ffff_fff8; // MUST NOT sign-extend to 0xffff_ffff_ffff_fff8!
}

noinline fn rmwWithAliasingStore(p: *u16, q: *u16) callconv(.c) void {
    const old = p.*;
    q.* = 0x1234; // if p == q, old MUST NOT see 0x1234!
    p.* = @truncate(@as(u32, old) & 0xfff8);
}

test "Wave I7 runtime: dead load DCE, IVSR cold-call/wrap, movabs CSE, switch pruning, load_arg & 1/2/4/8B RMW" {
    // 1. Dead/volatile/atomic loads
    const arr = [4]u64{ 11, 22, 33, 44 };
    g_vol_counter = 0xdead_beef;
    var atom = std.atomic.Value(u64).init(0xcafe_babe);
    try testing.expectEqual(@as(u64, 77), deadAndLiveLoads(&arr, &g_vol_counter, &atom));

    // 2. IVSR 64-bit cold-call + 32-bit wrapping negative step
    g_cold_hits = 0;
    const got64 = ivsrColdCallLoop64(64, 999, 100);
    var exp64: u64 = 0;
    for (0..64) |i| {
        const key = (@as(u64, i) *% 0x9e3779b1) ^ (@as(u64, 999) *% 0x517cc1b727220a95);
        exp64 +%= key ^ (@as(u64, i) *% 13 +% 999);
    }
    try testing.expectEqual(exp64, got64);
    try testing.expectEqual(@as(u64, 0), g_cold_hits);

    const got64_cold = ivsrColdCallLoop64(64, 999, 7);
    try testing.expectEqual(exp64, got64_cold);
    try testing.expect(g_cold_hits != 0);

    const got32 = ivsrWrap32(0xffff_fffe, 25, 0x1234_5678);
    var exp32: u32 = 0;
    var cur32: u32 = 0xffff_fffe;
    for (0..25) |_| {
        exp32 +%= (cur32 *% 0x9e3779b1) +% 0x1234_5678;
        cur32 -%= 3;
    }
    try testing.expectEqual(exp32, got32);

    // 3. Wyhash-like movabs reuse
    const w1 = wyhashLike(0x0123_4567_89ab_cdef, true, false);
    const w2 = wyhashLike(0x0123_4567_89ab_cdef, false, false);
    try testing.expect(w1 != w2);

    // 4. Switch redundant arms
    try testing.expectEqual(@as(u64, 37), switchRedundantArms(0, 10));
    for ([_]u32{ 1, 3, 4, 7, 12, 15, 99 }) |st| {
        try testing.expectEqual(@as(u64, 11), switchRedundantArms(st, 10));
    }

    // 5a. Stack args load (signed negative i16 + unsigned u8 + u64)
    try testing.expectEqual(
        @as(i64, 1 + 2 + 3 + 4 + 5 + 6 + 1000 - 123 + 250),
        stackArgsLoad(1, 2, 3, 4, 5, 6, 1000, -123, 250),
    );

    // 5b. 1/2/4/8B RMW + sign-extension boundary + aliasing store
    var buf: RmwBuf = .{
        .flags16 = 0xabcd,
        .tag8 = 0x05,
        .pad8 = 0xff,
        .count32 = 100,
        .mask64 = 0x1234_5678_9abc_deff,
        .mask64_big = 0x1234_5678_9abc_deff,
    };
    rmwUpdateAll(&buf);
    try testing.expectEqual(@as(u16, 0xabc8), buf.flags16);
    try testing.expectEqual(@as(u8, 0x85), buf.tag8);
    try testing.expectEqual(@as(u8, 0xaa), buf.pad8);
    try testing.expectEqual(@as(u32, 107), buf.count32);
    try testing.expectEqual(@as(u64, 0x1234_5678_9abc_def8), buf.mask64);
    try testing.expectEqual(@as(u64, 0x0000_0000_9abc_def8), buf.mask64_big);

    var aliased: u16 = 0x567f;
    rmwWithAliasingStore(&aliased, &aliased);
    try testing.expectEqual(@as(u16, 0x5678), aliased);
}
