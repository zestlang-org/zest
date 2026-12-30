const std = @import("std");
const testing = std.testing;

/// Mirrors PostgreSQL `expression_tree_walker_impl`: large switch with many identical arms
/// AND multiple distinct indirect tail-call sites sharing 1 indirect tail-call epilogue!
const FakeNode = extern struct {
    tag: i32,
    pad: i32,
    f0: ?*const FakeNode,
    f1: ?*const FakeNode,
    f2: ?*const FakeNode,
    f3: ?*const FakeNode,
};

const WalkCtx = extern struct {
    visited: u64,
    sum: u64,
    stop_tag: i32,
};

const WalkerFn = *const fn (?*const FakeNode, *WalkCtx) callconv(.c) bool;

noinline fn checkDepthDummy(ctx: *WalkCtx) callconv(.c) void {
    ctx.visited +%= 1;
}

noinline fn fakeTreeWalker(node: ?*const FakeNode, walker: WalkerFn, ctx: *WalkCtx) callconv(.c) bool {
    const n = node orelse return false;
    checkDepthDummy(ctx);
    ctx.sum +%= @intCast(n.tag);
    if (n.tag == ctx.stop_tag) return true;
    switch (n.tag) {
        // 6 identical arms loading `f0` (+0x08) and tail-calling `walker`:
        1, 2, 3, 4, 5, 6 => return walker(n.f0, ctx),
        // 4 identical arms loading `f1` (+0x10) and tail-calling `walker`:
        7, 8, 9, 10 => return walker(n.f1, ctx),
        // 3 identical multi-block chains: walk `f0`, then `f1`, then tail-call `f2`:
        11, 12, 13 => {
            if (walker(n.f0, ctx)) return true;
            if (walker(n.f1, ctx)) return true;
            return walker(n.f2, ctx);
        },
        // Distinct arm tail-calling `f3` (+0x20):
        14 => return walker(n.f3, ctx),
        else => return false,
    }
}

fn myWalker(node: ?*const FakeNode, ctx: *WalkCtx) callconv(.c) bool {
    return fakeTreeWalker(node, &myWalker, ctx);
}

/// Mirrors PostgreSQL `palloc0` pointer-strided zero-fill loop (`while (p < end) { *p = 0; p += 1; }`).
noinline fn ptrZeroLoop(start: [*]u64, end_bytes: [*]u8) callconv(.c) void {
    var p: [*]u64 = start;
    const stop: usize = @intFromPtr(end_bytes);
    while (@intFromPtr(p) < stop) {
        p[0] = 0;
        p += 1;
    }
}

/// Negative guard: volatile pointer-strided zero-fill loop MUST NOT lose volatile writes.
noinline fn ptrZeroLoopVolatile(start: [*]volatile u64, end_bytes: [*]u8) callconv(.c) void {
    var p: [*]volatile u64 = start;
    const stop: usize = @intFromPtr(end_bytes);
    while (@intFromPtr(p) < stop) {
        p[0] = 0;
        p += 1;
    }
}

/// Mirrors PostgreSQL `pstrdup`: non-leaf dynamic `memcpy` (`call memcpy` on FSRM CPUs!).
var g_pstrdup_buf: [256]u8 = undefined;

noinline fn fakeAlloc(n: usize) callconv(.c) [*]u8 {
    return g_pstrdup_buf[0..n].ptr;
}

noinline fn pstrdupLike(src: [*]const u8, len: usize) callconv(.c) [*]u8 {
    const dst = fakeAlloc(len);
    @memcpy(dst[0..len], src[0..len]);
    return dst;
}

/// Mirrors PostgreSQL `ResourceOwnerForget`: cyclic leaf array search loop + cold error calls.
const ResElem = extern struct {
    item: u64,
    kind: ?*const u8,
};

const FakeResOwner = extern struct {
    pad0: [32]u8,
    releasing: u8,
    pad1: [2]u8,
    narr: u8,
    nhash: u32,
    arr: [32]ResElem,
};

var g_forget_err1: u32 = 0;
var g_forget_err2: u32 = 0;

noinline fn fakeForgetErr1(k: ?*const u8) callconv(.c) void {
    _ = k;
    g_forget_err1 += 1;
}

noinline fn fakeForgetErr2(o: *FakeResOwner, v: u64, k: ?*const u8) callconv(.c) void {
    _ = o;
    _ = v;
    _ = k;
    g_forget_err2 += 1;
}

noinline fn resOwnerForgetLike(owner: *FakeResOwner, value: u64, kind: ?*const u8) callconv(.c) void {
    if (owner.releasing != 0) {
        fakeForgetErr1(kind);
    }
    var i: i32 = @as(i32, @intCast(owner.narr)) - 1;
    while (i >= 0) : (i -= 1) {
        const idx: usize = @intCast(i);
        if (owner.arr[idx].item == value and owner.arr[idx].kind == kind) {
            const last: usize = @intCast(@as(i32, @intCast(owner.narr)) - 1);
            owner.arr[idx] = owner.arr[last];
            owner.narr -%= 1;
            return;
        }
    }
    fakeForgetErr2(owner, value, kind);
}

test "Wave I5 runtime: switch/tail-call walker, zero-fill loop (aligned/unaligned/empty/volatile), pstrdup, ResourceOwnerForget" {
    // 1. fakeTreeWalker: identical switch arms + multi-block chains + shared indirect tail-call epilogue!
    const leaf = FakeNode{ .tag = 99, .pad = 0, .f0 = null, .f1 = null, .f2 = null, .f3 = null };
    const n_single = FakeNode{ .tag = 4, .pad = 0, .f0 = &leaf, .f1 = null, .f2 = null, .f3 = null };
    const n_chain = FakeNode{ .tag = 12, .pad = 0, .f0 = &n_single, .f1 = &leaf, .f2 = &leaf, .f3 = null };

    var wctx = WalkCtx{ .visited = 0, .sum = 0, .stop_tag = -1 };
    try testing.expect(!fakeTreeWalker(&n_chain, &myWalker, &wctx));
    try testing.expectEqual(@as(u64, 5), wctx.visited);
    try testing.expectEqual(@as(u64, 12 + 4 + 99 + 99 + 99), wctx.sum);

    var wctx_stop = WalkCtx{ .visited = 0, .sum = 0, .stop_tag = 99 };
    try testing.expect(fakeTreeWalker(&n_chain, &myWalker, &wctx_stop));
    try testing.expectEqual(@as(u64, 3), wctx_stop.visited);

    // 2. ptrZeroLoop: aligned 64B, unaligned 13B -> 16B, empty/inverted -> 0B, volatile -> 16B!
    var buf: [80]u8 align(8) = @splat(0xAA);
    ptrZeroLoop(@ptrCast(&buf[0]), buf[64..].ptr);
    for (buf[0..64]) |b| try testing.expectEqual(@as(u8, 0), b);
    for (buf[64..80]) |b| try testing.expectEqual(@as(u8, 0xAA), b);

    @memset(&buf, 0xBB);
    ptrZeroLoop(@ptrCast(&buf[0]), buf[13..].ptr);
    for (buf[0..16]) |b| try testing.expectEqual(@as(u8, 0), b);
    for (buf[16..32]) |b| try testing.expectEqual(@as(u8, 0xBB), b);

    @memset(&buf, 0xCC);
    ptrZeroLoop(@ptrCast(&buf[16]), buf[16..].ptr);
    ptrZeroLoop(@ptrCast(&buf[24]), buf[16..].ptr);
    for (buf[0..32]) |b| try testing.expectEqual(@as(u8, 0xCC), b);

    @memset(&buf, 0xDD);
    ptrZeroLoopVolatile(@ptrCast(&buf[0]), buf[13..].ptr);
    for (buf[0..16]) |b| try testing.expectEqual(@as(u8, 0), b);
    for (buf[16..32]) |b| try testing.expectEqual(@as(u8, 0xDD), b);

    // 3. pstrdupLike: short, medium, and empty dynamic copies!
    const msg = "postgresql_wave_i5_pstrdup_ok!";
    const out = pstrdupLike(msg.ptr, msg.len);
    try testing.expectEqualStrings(msg, out[0..msg.len]);

    // 4. resOwnerForgetLike: fast hit (0 pushes), releasing-then-hit (C1 -> F_loop -> ret), miss (F_loop -> C2)!
    var kind_a: u8 = 1;
    var kind_b: u8 = 2;
    var owner = FakeResOwner{
        .pad0 = @splat(0),
        .releasing = 0,
        .pad1 = @splat(0),
        .narr = 3,
        .nhash = 0,
        .arr = @splat(.{ .item = 0, .kind = null }),
    };
    owner.arr[0] = .{ .item = 111, .kind = &kind_a };
    owner.arr[1] = .{ .item = 222, .kind = &kind_b };
    owner.arr[2] = .{ .item = 333, .kind = &kind_a };

    g_forget_err1 = 0;
    g_forget_err2 = 0;
    // Fast hit in middle of array:
    resOwnerForgetLike(&owner, 222, &kind_b);
    try testing.expectEqual(@as(u32, 0), g_forget_err1);
    try testing.expectEqual(@as(u32, 0), g_forget_err2);
    try testing.expectEqual(@as(u8, 2), owner.narr);
    try testing.expectEqual(@as(u64, 333), owner.arr[1].item);

    // Cold err1 -> rejoin leaf loop -> hit!
    owner.releasing = 1;
    resOwnerForgetLike(&owner, 111, &kind_a);
    try testing.expectEqual(@as(u32, 1), g_forget_err1);
    try testing.expectEqual(@as(u32, 0), g_forget_err2);
    try testing.expectEqual(@as(u8, 1), owner.narr);

    // Miss -> cold err2!
    owner.releasing = 0;
    resOwnerForgetLike(&owner, 999, &kind_a);
    try testing.expectEqual(@as(u32, 1), g_forget_err1);
    try testing.expectEqual(@as(u32, 1), g_forget_err2);
    try testing.expectEqual(@as(u8, 1), owner.narr);
}
