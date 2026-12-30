//! Runtime correctness & regression tests for cross-function C-ABI,
//! indirect-call, static single-caller, and atomic AIR inlining.
//!
//! Run with:
//!   zest test -OReleaseFast -fno-llvm zest-tests/inliner_spike_test.zig
//!   zest test -OReleaseSafe -fno-llvm zest-tests/inliner_spike_test.zig

const std = @import("std");
const testing = std.testing;

const VTable = extern struct {
    transform: *const fn (ctx: *Context, x: i64) callconv(.c) i64,
};

const Context = extern struct {
    vtable: *const VTable,
    bias: i64,
    counter: u32,
};

fn addBiasC(x: i64, b: i64) callconv(.c) i64 {
    return x *% 3 +% b +% 7;
}

noinline fn noinlineHelperC(x: i64, b: i64) callconv(.c) i64 {
    return x *% 5 +% b;
}

fn neverInlineTargetC(x: i64, b: i64) callconv(.c) i64 {
    return x *% 7 +% b;
}

export fn exportedHelperC(x: i64, b: i64) callconv(.c) i64 {
    return x *% 11 +% b;
}

fn vtableTransformImpl(ctx: *Context, x: i64) callconv(.c) i64 {
    return x +% ctx.bias;
}

fn callThroughVtableC(ctx: *Context, x: i64) callconv(.c) i64 {
    const a = ctx.vtable.transform(ctx, x);
    const b = ctx.vtable.transform(ctx, a +% 1);
    return b *% 2 +% ctx.bias;
}

fn bigStaticCompute(x: u64, k: u64) callconv(.c) u64 {
    // Deliberately > 160 non-debug AIR insts (straight-line unrolled mixing)
    // so only single-caller promotion inlines it when called once.
    var s: u64 = x ^ k;
    inline for (0..22) |i| {
        const c: u64 = @as(u64, i) *% 0x9e3779b97f4a7c15 +% 0xbf58476d1ce4e5b9;
        s = (s ^ (s >> 13)) *% (0x2545f4914f6cdd1d +% c);
        s +%= (s << 7) ^ (k +% @as(u64, i));
        s ^= c;
    }
    return s;
}

fn bigStaticShared(x: u64, k: u64) callconv(.c) u64 {
    var s: u64 = x +% k;
    inline for (0..22) |i| {
        const c: u64 = @as(u64, i) *% 0x517cc1b727220a95 +% 0x94d049bb133111eb;
        s = (s ^ (s >> 11)) *% (0x9e3779b97f4a7c15 +% c);
        s +%= (s << 5) ^ (k *% @as(u64, i + 1));
        s ^= c;
    }
    return s;
}

const AtomicRes = extern struct {
    prev: u32,
    observed: u32,
    cas_failed: bool,
};

fn atomicAddAndCasC(ptr: *u32, delta: u32, expect: u32, desired: u32) callconv(.c) AtomicRes {
    const prev = @atomicRmw(u32, ptr, .Add, delta, .seq_cst);
    const cas = @cmpxchgStrong(u32, ptr, expect, desired, .seq_cst, .monotonic);
    return .{
        .prev = prev,
        .cas_failed = cas != null,
        .observed = cas orelse desired,
    };
}

test "callconv(.c) helpers: inlineable, noinline, call_never_inline, export" {
    var x: i64 = 10;
    var b: i64 = 3;
    std.mem.doNotOptimizeAway(&x);
    std.mem.doNotOptimizeAway(&b);

    try testing.expectEqual(@as(i64, 40), addBiasC(x, b));
    try testing.expectEqual(@as(i64, 53), noinlineHelperC(x, b));
    try testing.expectEqual(@as(i64, 73), @call(.never_inline, neverInlineTargetC, .{ x, b }));
    try testing.expectEqual(@as(i64, 113), exportedHelperC(x, b));
}

test "non-error-union indirect-call helper (ExecutePlan / MemoryContextResetOnly pattern)" {
    const vt: VTable = .{ .transform = &vtableTransformImpl };
    var ctx: Context = .{ .vtable = &vt, .bias = 5, .counter = 0 };
    var x: i64 = 12;
    std.mem.doNotOptimizeAway(&ctx);
    std.mem.doNotOptimizeAway(&x);

    // a = 12 + 5 = 17; b = (17 + 1) + 5 = 23; ret = 23 * 2 + 5 = 51
    try testing.expectEqual(@as(i64, 51), callThroughVtableC(&ctx, x));
}

test "static single-caller vs multi-caller helpers" {
    var x: u64 = 0x123456789abcdef0;
    var k: u64 = 0x0fedcba987654321;
    std.mem.doNotOptimizeAway(&x);
    std.mem.doNotOptimizeAway(&k);

    // Reference computed inline to avoid adding a second call site to bigStaticCompute.
    var expected_single: u64 = x ^ k;
    inline for (0..22) |i| {
        const c: u64 = @as(u64, i) *% 0x9e3779b97f4a7c15 +% 0xbf58476d1ce4e5b9;
        expected_single = (expected_single ^ (expected_single >> 13)) *% (0x2545f4914f6cdd1d +% c);
        expected_single +%= (expected_single << 7) ^ (k +% @as(u64, i));
        expected_single ^= c;
    }
    try testing.expectEqual(expected_single, bigStaticCompute(x, k));

    const r1 = bigStaticShared(x, k);
    const r2 = bigStaticShared(x ^ 1, k +% 3);
    var e1: u64 = x +% k;
    var e2: u64 = (x ^ 1) +% (k +% 3);
    inline for (0..22) |i| {
        const c: u64 = @as(u64, i) *% 0x517cc1b727220a95 +% 0x94d049bb133111eb;
        e1 = (e1 ^ (e1 >> 11)) *% (0x9e3779b97f4a7c15 +% c);
        e1 +%= (e1 << 5) ^ (k *% @as(u64, i + 1));
        e1 ^= c;
        e2 = (e2 ^ (e2 >> 11)) *% (0x9e3779b97f4a7c15 +% c);
        e2 +%= (e2 << 5) ^ ((k +% 3) *% @as(u64, i + 1));
        e2 ^= c;
    }
    try testing.expectEqual(e1, r1);
    try testing.expectEqual(e2, r2);
}

test "inline callconv(.c) helper with @atomicRmw and @cmpxchgStrong" {
    var val: u32 = 10;
    std.mem.doNotOptimizeAway(&val);

    const res_ok = atomicAddAndCasC(&val, 5, 15, 42);
    try testing.expectEqual(@as(u32, 10), res_ok.prev);
    try testing.expect(!res_ok.cas_failed);
    try testing.expectEqual(@as(u32, 42), res_ok.observed);
    try testing.expectEqual(@as(u32, 42), val);

    const res_fail = atomicAddAndCasC(&val, 3, 99, 100);
    try testing.expectEqual(@as(u32, 42), res_fail.prev);
    try testing.expect(res_fail.cas_failed);
    try testing.expectEqual(@as(u32, 45), res_fail.observed);
    try testing.expectEqual(@as(u32, 45), val);
}
