const std = @import("std");
const testing = std.testing;

// 1. Dynamic zero memset (palloc0-like leaf & non-leaf helpers):
//    exercises every size 0..512 (0, 1..7, 8..16, 17..32, 33..64, 65..512) and all
//    pointer alignments 0..15 with pre/post canary guards.
noinline fn dynZeroFillLeaf(ptr: [*]u8, len: usize) callconv(.c) void {
    @memset(ptr[0..len], 0);
}

noinline fn dynVarFillLeaf(ptr: [*]u8, val: u8, len: usize) callconv(.c) void {
    @memset(ptr[0..len], val);
}

// Reordered C-ABI argument positions to stress fixed-register aliasing (rdi/rax/rcx):
// len arrives in rdi, val in rsi, dst in rdx!
noinline fn dynVarFillPermuted(len: usize, val: u8, dst: [*]u8) callconv(.c) usize {
    @memset(dst[0..len], val);
    return len;
}

// Dirty-upper-bits test: pass a full u64 whose low byte is the fill value and upper 56 bits
// are garbage (0xDEAD_BEEF_CAFE_BB00 | byte) and truncate to u8 before dynamic @memset.
noinline fn dynVarFillDirtyUpper(dst: [*]u8, dirty_word: u64, len: usize) callconv(.c) void {
    const b: u8 = @truncate(dirty_word);
    @memset(dst[0..len], b);
}

// Preserves caller-live values across dynamic zero & non-zero memset (verifies exact clobber masks,
// especially that `rep_stosq_zero` does NOT clobber `r10` and `rep_stosq_var` preserves live locals).
noinline fn dynFillPreservesLiveValues(dst: [*]u8, len: usize, val: u8, k1: u64, k2: u64, k3: u64) callconv(.c) u64 {
    const pre = (k1 *% 17) ^ (k2 +% 31);
    @memset(dst[0..len], 0);
    const mid = pre +% (k3 ^ 0x55AA_55AA);
    @memset(dst[0..len], val);
    return mid ^ k1 ^ k2 ^ k3;
}

// Volatile dynamic memset MUST stay `rep stosb` (no overlapping writes).
noinline fn dynVolatileFill(ptr: [*]volatile u8, val: u8, len: usize) callconv(.c) void {
    var i: usize = 0;
    while (i < len) : (i += 1) {
        ptr[i] = val;
    }
}

// 2. Strict cold-only splitting runtime verification:
//    - Normal shrink-wrapped non-leaf returning slow path (AllocSetAlloc shape) stays inline in `.text`
//      while keeping 0-push fast path.
//    - Explicitly `@branchHint(.cold)` multi-block subgraph splits to `.text.unlikely` and returns cleanly.
var g_alloc_slow_calls: u64 = 0;

noinline fn fakeSlowAlloc(ctx: *FakeAllocCtx, size: usize) callconv(.c) u64 {
    g_alloc_slow_calls +%= 1;
    const base = ctx.bump;
    ctx.bump +%= size;
    return base +% 8;
}

const FakeAllocCtx = extern struct {
    freelist: u64,
    bump: u64,
};

noinline fn allocFastOrNormalSlow(ctx: *FakeAllocCtx, size: usize) callconv(.c) u64 {
    if (ctx.freelist != 0) {
        const ptr = ctx.freelist;
        ctx.freelist = 0;
        return ptr;
    }
    const a = fakeSlowAlloc(ctx, size);
    const b = fakeSlowAlloc(ctx, size);
    return a +% b;
}

var g_cold_err_calls: u64 = 0;

noinline fn coldErrorSubhelper(code: u64, salt: u64) callconv(.c) u64 {
    g_cold_err_calls +%= 1;
    return (code *% 131) ^ salt;
}

noinline fn fastOrColdSubgraph(x: u64, salt: u64) callconv(.c) u64 {
    if (x != 0) {
        @branchHint(.cold);
        const r = coldErrorSubhelper(x, salt);
        if ((r & 1) != 0) {
            return coldErrorSubhelper(r, salt +% 1);
        } else {
            return coldErrorSubhelper(r, salt +% 2);
        }
    }
    return salt +% 7;
}

// 3. Early null/zero guard return block layout (expression_tree_walker_impl shape):
//    `if (node == null) return false; check_depth(); switch (node.tag) ...`
var g_depth_checks: u64 = 0;

noinline fn fakeCheckStackDepth(ctx: *u64) callconv(.c) void {
    g_depth_checks +%= 1;
    ctx.* +%= 1;
}

const WalkNode = extern struct {
    tag: u32,
    pad: u32,
    left: ?*const WalkNode,
    right: ?*const WalkNode,
    val: u64,
};

noinline fn walkExprLike(node: ?*const WalkNode, ctx: *u64) callconv(.c) bool {
    if (node == null) {
        return false;
    }
    fakeCheckStackDepth(ctx);
    const n = node.?;
    switch (n.tag) {
        0 => return false,
        1 => {
            ctx.* +%= n.val;
            return n.val == 999;
        },
        2 => {
            if (walkExprLike(n.left, ctx)) return true;
            return walkExprLike(n.right, ctx);
        },
        3 => {
            ctx.* ^= n.val;
            return walkExprLike(n.left, ctx);
        },
        else => return false,
    }
}

test "Wave I8 runtime: exhaustive dynamic memset (0..512, canaries, unaligned, non-zero, dirty bits), cold split, and null guard" {
    // 1. Exhaustive dynamic zero & non-zero memset over lengths 0..512, alignments 0..15,
    //    with pre/post canary guard bytes (must NEVER write out of bounds or miss any byte!).
    const canary_pre: u8 = 0xCC;
    const canary_post: u8 = 0xDD;
    const fill_bytes = [_]u8{ 0x00, 0x01, 0x5A, 0xA5, 0xFF };
    var raw_buf: [640]u8 align(16) = undefined;

    for (0..513) |len| {
        const align_off: usize = len & 15;
        const start = 16 + align_off;

        // 1a. Zero fill (rep_stosq_zero)
        @memset(&raw_buf, 0xEE);
        @memset(raw_buf[0..start], canary_pre);
        @memset(raw_buf[start + len ..], canary_post);

        dynZeroFillLeaf(raw_buf[start..].ptr, len);

        for (raw_buf[0..start]) |b| try testing.expectEqual(canary_pre, b);
        for (raw_buf[start .. start + len]) |b| try testing.expectEqual(@as(u8, 0), b);
        for (raw_buf[start + len ..]) |b| try testing.expectEqual(canary_post, b);

        // 1b. Non-zero / runtime byte fill (rep_stosq_var), including permuted args & dirty upper bits!
        const val = fill_bytes[len % fill_bytes.len];
        @memset(&raw_buf, 0xEE);
        @memset(raw_buf[0..start], canary_pre);
        @memset(raw_buf[start + len ..], canary_post);

        if ((len % 3) == 0) {
            dynVarFillLeaf(raw_buf[start..].ptr, val, len);
        } else if ((len % 3) == 1) {
            const got_len = dynVarFillPermuted(len, val, raw_buf[start..].ptr);
            try testing.expectEqual(len, got_len);
        } else {
            const dirty: u64 = 0xDEAD_BEEF_CAFE_BB00 | @as(u64, val);
            dynVarFillDirtyUpper(raw_buf[start..].ptr, dirty, len);
        }

        for (raw_buf[0..start]) |b| try testing.expectEqual(canary_pre, b);
        for (raw_buf[start .. start + len]) |b| try testing.expectEqual(val, b);
        for (raw_buf[start + len ..]) |b| try testing.expectEqual(canary_post, b);
    }

    // 1c. Zero-length fill with a non-dereferenceable sentinel pointer MUST perform ZERO memory accesses!
    const bad_ptr: [*]u8 = @ptrFromInt(0x1000);
    dynZeroFillLeaf(bad_ptr, 0);
    dynVarFillLeaf(bad_ptr, 0xA5, 0);
    try testing.expectEqual(@as(usize, 0), dynVarFillPermuted(0, 0xFF, bad_ptr));

    // 1d. Live values survive both zero and non-zero dynamic fills across every size class!
    for ([_]usize{ 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 257 }) |len| {
        @memset(&raw_buf, 0xBB);
        const k1: u64 = 0x1122_3344_5566_7788 +% len;
        const k2: u64 = 0x99AA_BBCC_DDEE_FF00 ^ len;
        const k3: u64 = 0xCAFE_BABE_1234_5678;
        const got = dynFillPreservesLiveValues(raw_buf[16..].ptr, len, 0x73, k1, k2, k3);
        const expected = (((k1 *% 17) ^ (k2 +% 31)) +% (k3 ^ 0x55AA_55AA)) ^ k1 ^ k2 ^ k3;
        try testing.expectEqual(expected, got);
        for (raw_buf[16 .. 16 + len]) |b| try testing.expectEqual(@as(u8, 0x73), b);
        try testing.expectEqual(@as(u8, 0xBB), raw_buf[15]);
        try testing.expectEqual(@as(u8, 0xBB), raw_buf[16 + len]);
    }

    // 1e. Volatile fill sanity
    var vbuf: [19]u8 = @splat(0);
    dynVolatileFill(&vbuf, 0x42, vbuf.len);
    for (vbuf) |b| try testing.expectEqual(@as(u8, 0x42), b);

    // 2. Strict cold-only splitting runtime checks
    g_alloc_slow_calls = 0;
    var ctx_a: FakeAllocCtx = .{ .freelist = 0x1000, .bump = 0x2000 };
    try testing.expectEqual(@as(u64, 0x1000), allocFastOrNormalSlow(&ctx_a, 32));
    try testing.expectEqual(@as(u64, 0), g_alloc_slow_calls);
    const slow_r = allocFastOrNormalSlow(&ctx_a, 32);
    try testing.expectEqual(@as(u64, 0x2008 + 0x2028), slow_r);
    try testing.expectEqual(@as(u64, 2), g_alloc_slow_calls);

    g_cold_err_calls = 0;
    try testing.expectEqual(@as(u64, 107), fastOrColdSubgraph(0, 100));
    try testing.expectEqual(@as(u64, 0), g_cold_err_calls);
    const cold_r1 = fastOrColdSubgraph(5, 10);
    const cold_r2 = fastOrColdSubgraph(6, 11);
    try testing.expect(cold_r1 != 0 and cold_r2 != 0);
    try testing.expectEqual(@as(u64, 4), g_cold_err_calls);

    // 3. Early null guard walker runtime check
    g_depth_checks = 0;
    var walk_acc: u64 = 0;
    try testing.expect(!walkExprLike(null, &walk_acc));
    try testing.expectEqual(@as(u64, 0), g_depth_checks);

    const leaf1: WalkNode = .{ .tag = 1, .pad = 0, .left = null, .right = null, .val = 40 };
    const leaf2: WalkNode = .{ .tag = 1, .pad = 0, .left = null, .right = null, .val = 2 };
    const root: WalkNode = .{ .tag = 2, .pad = 0, .left = &leaf1, .right = &leaf2, .val = 0 };
    try testing.expect(!walkExprLike(&root, &walk_acc));
    try testing.expectEqual(@as(u64, 3), g_depth_checks);
    try testing.expectEqual(@as(u64, 45), walk_acc);
}
