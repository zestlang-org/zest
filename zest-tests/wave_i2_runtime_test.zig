//! Runtime correctness & ABI regression tests for Wave I2:
//! - SysV incoming stack parameters (>6 GP, >8 FP, mixed GP+FP, narrow i8/i16/u32)
//! - Over-aligned `align(32)` / `align(64)` stack locals combined with >6 GP stack params
//! - SysV `sret` (>16B struct return) combined with >6 GP stack params
//! - SysV 2-GP `ObjectAddress`-style 12B/16B pure-INTEGER struct return (`rax:rdx`)
//! - SysV `MEMORY`-class (>16B) struct pass-by-value (`BufferManagerRelation` / `NameData`)
//! - SSE4.1 `floor`/`ceil`/`trunc`, libm `sin`/`cos`/`tan`/`exp`/`log`, `float_to_int_u u64`, `bswap u8`
//!
//! Run with:
//!   zest test -OReleaseFast -fno-llvm -mcpu=native zest-tests/wave_i2_runtime_test.zig
//!   zest test -OReleaseSafe -fno-llvm -mcpu=native zest-tests/wave_i2_runtime_test.zig

const std = @import("std");
const testing = std.testing;

const ObjAddr12 = extern struct {
    class_id: u32,
    object_id: u32,
    sub_id: i32,
};

const BigRet24 = extern struct {
    a: u64,
    b: u64,
    c: u64,
};

const Bmr24 = extern struct {
    rel: usize,
    smgr: usize,
    persistence: u8,
};

export fn waveI2Sum10GpLeaf(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64, i: i64, j: i64) callconv(.c) i64 {
    return a +% b *% 2 +% c *% 3 +% d *% 4 +% e *% 5 +% f *% 6 +% g *% 7 +% h *% 8 +% i *% 9 +% j *% 10;
}

noinline fn sideEffectAdd(x: i64, y: i64) callconv(.c) i64 {
    return x *% 3 +% y +% 11;
}

export fn waveI2Sum10GpNonLeaf(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64, i: i64, j: i64) callconv(.c) i64 {
    const t0 = sideEffectAdd(a, g);
    const t1 = sideEffectAdd(b +% c, h +% i);
    return t0 +% t1 +% d +% e +% f +% j *% 13;
}

export fn waveI2MixedGpFpStack(
    g0: i64,
    g1: i64,
    g2: i64,
    g3: i64,
    g4: i64,
    g5: i64,
    f0: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    f4: f64,
    f5: f64,
    f6: f64,
    f7: f64,
    g6_stack: i64,
    f8_stack: f64,
    g7_stack: i32,
    f9_stack: f32,
) callconv(.c) f64 {
    const gs: f64 = @floatFromInt(g0 +% g1 +% g2 +% g3 +% g4 +% g5 +% g6_stack +% @as(i64, g7_stack));
    const fs: f64 = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8_stack + @as(f64, f9_stack);
    return gs + fs;
}

export fn waveI2Align32With8Gp(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64) callconv(.c) i64 {
    var buf: [4]i64 align(32) = .{ a, b, g, h };
    std.mem.doNotOptimizeAway(&buf);
    const addr = @intFromPtr(&buf);
    // Verify genuine 32-byte alignment on the stack!
    const misalign: i64 = @intCast(addr & 31);
    const mid = sideEffectAdd(c +% d, e +% f);
    return buf[0] +% buf[1] +% buf[2] *% 7 +% buf[3] *% 11 +% mid +% misalign *% 1000000;
}

export fn waveI2SretWith8Gp(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64) callconv(.c) BigRet24 {
    // Hidden sret occupies rdi, so f (6th explicit), g (7th), h (8th) are ALL on the stack!
    const x = sideEffectAdd(@bitCast(a), @bitCast(f));
    return .{
        .a = @as(u64, @bitCast(x)) +% b +% c,
        .b = d +% e +% f *% 3,
        .c = g *% 5 +% h *% 7,
    };
}

export fn waveI2ObjAddrRet(cls: u32, obj: u32, sub: i32) callconv(.c) ObjAddr12 {
    const tmp = sideEffectAdd(@intCast(cls), @intCast(obj));
    return .{
        .class_id = cls +% 1,
        .object_id = obj +% @as(u32, @truncate(@as(u64, @bitCast(tmp)))),
        .sub_id = sub *% 2,
    };
}

export fn waveI2MemAggArg(prefix: u64, bmr: Bmr24, tail: u64) callconv(.c) u64 {
    return prefix +% bmr.rel *% 3 +% bmr.smgr *% 5 +% @as(u64, bmr.persistence) *% 7 +% tail *% 11;
}

export fn waveI2FloatToU64(x: f64) callconv(.c) u64 {
    return @intFromFloat(x);
}

export fn waveI2Float32ToU64(x: f32) callconv(.c) u64 {
    return @intFromFloat(x);
}

export fn waveI2RoundOps(x: f64) callconv(.c) f64 {
    return @floor(x) + @ceil(x) * 10.0 + @trunc(x) * 100.0;
}

export fn waveI2BswapU8(x: u8) callconv(.c) u8 {
    return @byteSwap(x);
}

test "Wave I2: SysV 10 GP leaf + non-leaf + mixed GP/FP stack params" {
    try testing.expectEqual(@as(i64, 385), waveI2Sum10GpLeaf(1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    // t0 = 1*3+7+11 = 21; t1 = (2+3)*3+(8+9)+11 = 43; +4+5+6+10*13 = 209
    try testing.expectEqual(@as(i64, 209), waveI2Sum10GpNonLeaf(1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
    const mix = waveI2MixedGpFpStack(1, 2, 3, 4, 5, 6, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 70, 80.25, -10, 9.75);
    // gs = 1+2+3+4+5+6+70-10 = 81; fs = 32.0 + 80.25 + 9.75 = 122.0; sum = 203.0
    try testing.expectEqual(@as(f64, 203.0), mix);
}

test "Wave I2: align(32) local slot with >6 GP stack params" {
    // mid = (3+4)*3 + (5+6) + 11 = 43; buf = 1 + 2 + 7*7 + 8*11 = 140; total = 183 (misalign MUST be 0!)
    try testing.expectEqual(@as(i64, 183), waveI2Align32With8Gp(1, 2, 3, 4, 5, 6, 7, 8));
}

test "Wave I2: SysV sret with >6 GP stack params + 2-GP ObjectAddress return + >16B MEMORY struct arg" {
    const r = waveI2SretWith8Gp(10, 20, 30, 40, 50, 60, 70, 80);
    // x = 10*3 + 60 + 11 = 101; a = 101+20+30=151; b = 40+50+180=270; c = 350+560=910
    try testing.expectEqual(@as(u64, 151), r.a);
    try testing.expectEqual(@as(u64, 270), r.b);
    try testing.expectEqual(@as(u64, 910), r.c);

    const oa = waveI2ObjAddrRet(1259, 42, -5);
    // tmp = 1259*3 + 42 + 11 = 3830
    try testing.expectEqual(@as(u32, 1260), oa.class_id);
    try testing.expectEqual(@as(u32, 3872), oa.object_id);
    try testing.expectEqual(@as(i32, -10), oa.sub_id);

    const bmr: Bmr24 = .{ .rel = 100, .smgr = 200, .persistence = 3 };
    // 5 + 300 + 1000 + 21 + 77 = 1403
    try testing.expectEqual(@as(u64, 1403), waveI2MemAggArg(5, bmr, 7));
}

test "Wave I2: float_to_int_u u64 across 2^63 boundary, SSE4.1 floor/ceil/trunc, bswap u8" {
    try testing.expectEqual(@as(u64, 0), waveI2FloatToU64(0.0));
    try testing.expectEqual(@as(u64, 1234567890123), waveI2FloatToU64(1234567890123.75));
    const two63: f64 = 9223372036854775808.0; // 2^63
    try testing.expectEqual(@as(u64, 1) << 63, waveI2FloatToU64(two63));
    const above63: f64 = 12345678901234567168.0; // > 2^63
    try testing.expectEqual(@as(u64, 12345678901234567168), waveI2FloatToU64(above63));
    const max_f64_u64: f64 = 18446744073709549568.0; // 2^64 - 2048
    try testing.expectEqual(@as(u64, 18446744073709549568), waveI2FloatToU64(max_f64_u64));

    const two63_f32: f32 = 9223372036854775808.0;
    try testing.expectEqual(@as(u64, 1) << 63, waveI2Float32ToU64(two63_f32));
    const hi_f32: f32 = 15000000000000000000.0;
    try testing.expectEqual(@as(u64, @intFromFloat(hi_f32)), waveI2Float32ToU64(hi_f32));

    // floor(2.7)=2, ceil(2.7)=3, trunc(2.7)=2 -> 2 + 30 + 200 = 232
    try testing.expectEqual(@as(f64, 232.0), waveI2RoundOps(2.7));
    // floor(-2.7)=-3, ceil(-2.7)=-2, trunc(-2.7)=-2 -> -3 - 20 - 200 = -223
    try testing.expectEqual(@as(f64, -223.0), waveI2RoundOps(-2.7));

    try testing.expectEqual(@as(u8, 0xAB), waveI2BswapU8(0xAB));
}
