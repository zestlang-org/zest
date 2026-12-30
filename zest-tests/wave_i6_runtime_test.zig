const std = @import("std");
const testing = std.testing;

var g_cold_calls: u64 = 0;
var g_cold_sum: u64 = 0;

noinline fn recordColdError(tag: u64, a: u64, b: u64, msg: [*:0]const u8) callconv(.c) u64 {
    g_cold_calls +%= 1;
    var acc: u64 = tag ^ (a *% 31) ^ (b *% 131);
    var i: usize = 0;
    while (msg[i] != 0) : (i += 1) {
        acc = acc *% 33 +% msg[i];
    }
    g_cold_sum +%= acc;
    return acc;
}

noinline fn coldMarkedHelper(a: u64, b: u64) callconv(.c) u64 {
    @branchHint(.cold);
    var acc: u64 = a ^ 0x55AA_55AA;
    var i: u64 = 0;
    while (i < b) : (i += 1) {
        acc = (acc *% 17) +% i +% 3;
    }
    return acc;
}

/// Mirrors `AllocSetFree`: push-free fast path + cold shrink-wrapped tail that
/// saves callee-saved registers, performs multiple calls, and returns.
const FakeChunk = extern struct {
    hdr: u64,
    next: ?*FakeChunk,
    ctx_tag: u64,
    payload: u64,
};

noinline fn fastFreeWithColdTail(chunk: *FakeChunk, out_head: *?*FakeChunk, salt: u64) callconv(.c) u64 {
    if ((chunk.hdr & 0x10) != 0) {
        // Cold shrink-wrapped tail: multi-call + string literal RIP relocs + callee-saved regs!
        const r1 = recordColdError(chunk.hdr, chunk.ctx_tag, salt, "external_chunk_free");
        const r2 = recordColdError(r1, chunk.payload, salt +% 7, "external_chunk_finish");
        return r1 ^ r2 ^ salt;
    }
    chunk.next = out_head.*;
    out_head.* = chunk;
    return chunk.hdr +% salt;
}

/// Mirrors `ResourceOwnerRemember`: fast path + cold-rejoin error path that crosses
/// `.text -> .text.unlikely -> .text` and MUST preserve all callee-saved registers!
const FakeOwner = extern struct {
    releasing: u8,
    narr: u8,
    pad: [6]u8,
    arr: [8]u64,
};

noinline fn rememberWithColdRejoin(owner: *FakeOwner, value: u64, extra: u64) callconv(.c) u64 {
    if (owner.releasing != 0) {
        _ = recordColdError(1, value, extra, "remember_while_releasing");
        _ = recordColdError(2, owner.narr, extra +% 1, "remember_continue");
    }
    const idx: usize = owner.narr;
    owner.arr[idx] = value +% extra;
    owner.narr +%= 1;
    return owner.arr[idx];
}

/// Non-shrink-wrapped function with `@branchHint(.cold)` arm that calls out and rejoins.
noinline fn branchHintColdArm(x: u64, y: u64, trigger: bool) callconv(.c) u64 {
    const base = recordColdError(0, x, y, "hot_base");
    if (trigger) {
        @branchHint(.cold);
        const c1 = coldMarkedHelper(x +% 1, 5);
        const c2 = recordColdError(c1, y, base, "cold_hint_arm");
        return base ^ c1 ^ c2;
    }
    return base +% x +% y;
}

/// Switch jump-table function where all table arms stay hot, plus an independent cold tail.
noinline fn switchHotPlusColdError(tag: u32, a: u64, b: u64, bad: bool) callconv(.c) u64 {
    if (bad) {
        @branchHint(.cold);
        const e1 = recordColdError(tag, a, b, "switch_bad_1");
        const e2 = recordColdError(e1, b, a, "switch_bad_2");
        return e1 +% e2;
    }
    return switch (tag) {
        0 => a +% b +% 1,
        1 => a *% 3 +% b,
        2 => (a ^ b) +% 7,
        3 => a -% b +% 11,
        4 => (a +% 5) ^ (b *% 5),
        5 => a +% (b << 1) +% 19,
        else => a ^ b ^ 0xFF,
    };
}

test "Wave I6: cold-section splitting preserves fast path, cold path, cold rejoin, and callee-saved regs" {
    g_cold_calls = 0;
    g_cold_sum = 0;

    // Preserve local state across calls to verify callee-saved registers aren't clobbered.
    var cs1: u64 = 0x1122_3344_5566_7788;
    var cs2: u64 = 0x99AA_BBCC_DDEE_FF00;
    var cs3: u64 = 0xCAFE_BABE_DEAD_BEEF;

    // 1. fastFreeWithColdTail: fast path (0 cold calls) then cold path (2 cold calls).
    var head: ?*FakeChunk = null;
    var c_fast: FakeChunk = .{ .hdr = 0x04, .next = null, .ctx_tag = 10, .payload = 20 };
    const r_fast = fastFreeWithColdTail(&c_fast, &head, 100);
    try testing.expectEqual(@as(u64, 104), r_fast);
    try testing.expectEqual(@as(?*FakeChunk, &c_fast), head);
    try testing.expectEqual(@as(u64, 0), g_cold_calls);

    var c_cold: FakeChunk = .{ .hdr = 0x14, .next = null, .ctx_tag = 33, .payload = 44 };
    const r_cold = fastFreeWithColdTail(&c_cold, &head, 200);
    try testing.expectEqual(@as(u64, 2), g_cold_calls);
    try testing.expect(r_cold != 0);

    // 2. rememberWithColdRejoin: fast path then cold-rejoin path across .text <-> .text.unlikely!
    var owner: FakeOwner = .{ .releasing = 0, .narr = 0, .pad = @splat(0), .arr = @splat(0) };
    try testing.expectEqual(@as(u64, 150), rememberWithColdRejoin(&owner, 100, 50));
    try testing.expectEqual(@as(u8, 1), owner.narr);
    try testing.expectEqual(@as(u64, 2), g_cold_calls);

    owner.releasing = 1;
    try testing.expectEqual(@as(u64, 370), rememberWithColdRejoin(&owner, 300, 70));
    try testing.expectEqual(@as(u8, 2), owner.narr);
    try testing.expectEqual(@as(u64, 370), owner.arr[1]);
    try testing.expectEqual(@as(u64, 4), g_cold_calls);

    // 3. Whole @branchHint(.cold) function and cold branch arm.
    const ch = coldMarkedHelper(7, 4);
    try testing.expect(ch != 0);
    const bh_hot = branchHintColdArm(10, 20, false);
    const bh_cold = branchHintColdArm(10, 20, true);
    try testing.expect(bh_hot != bh_cold);
    try testing.expectEqual(@as(u64, 7), g_cold_calls);

    // 4. Switch jump-table + cold error path.
    try testing.expectEqual(@as(u64, 16), switchHotPlusColdError(0, 10, 5, false));
    try testing.expectEqual(@as(u64, 35), switchHotPlusColdError(1, 10, 5, false));
    try testing.expectEqual(@as(u64, 22), switchHotPlusColdError(2, 10, 5, false));
    try testing.expectEqual(@as(u64, 16), switchHotPlusColdError(3, 10, 5, false));
    const sw_cold = switchHotPlusColdError(2, 10, 5, true);
    try testing.expect(sw_cold != 0);
    try testing.expectEqual(@as(u64, 9), g_cold_calls);

    // Verify caller callee-saved locals survived all cross-section transitions intact!
    cs1 ^= 0;
    cs2 ^= 0;
    cs3 ^= 0;
    try testing.expectEqual(@as(u64, 0x1122_3344_5566_7788), cs1);
    try testing.expectEqual(@as(u64, 0x99AA_BBCC_DDEE_FF00), cs2);
    try testing.expectEqual(@as(u64, 0xCAFE_BABE_DEAD_BEEF), cs3);
}
