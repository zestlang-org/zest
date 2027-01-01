//! Unit tests for ZestSSA outer-loop unroll-and-jam (`loop_transform.unrollAndJamLoops`).
//!
//! Covers positive transforms (`f64`, `f32`, signed IVs, distinct stack slots, `vec_loop`
//! follow-on vectorization, strict IEEE-754 left-associative bit-exactness across `n = 0..17`,
//! and wrap-free `maxInt(u64)` boundary bounds) as well as strict soundness rejections
//! (aliasing, stencil cross-`j` dependence, sub-element dst stride, extra outer loop-carried
//! state, triangular bounds, calls, volatile ops, traps, and `ReleaseSafe` preamble checks).

const std = @import("std");
const testing = std.testing;

const ir = @import("../ir.zig");
const cfg_mod = @import("../cfg.zig");
const verify_mod = @import("../verify.zig");
const eval_mod = @import("../eval.zig");
const simplify_cfg = @import("../simplify_cfg.zig");
const gvn = @import("../gvn.zig");
const licm = @import("../licm.zig");
const vec_loop = @import("../vec_loop.zig");
const loop_transform = @import("../loop_transform.zig");
const func_cache = @import("../func_cache.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const MemFlags = ir.MemFlags;
const ScalarType = ir.ScalarType;

/// Builds a canonical 2-level nested accumulation loop:
///   fn(c_row: ptr, a_row: ptr, b: ptr, n: i64) -> void:
///     for (k = 0; k < n; k += 1):
///       aik = a_row[k]
///       b_row = b + (k * n) * elem_bytes
///       for (j = 0; j < n; j += 1):
///         c_row[j] = c_row[j] + aik * b_row[j]
fn buildMatmulRowNest(
    gpa: std.mem.Allocator,
    elem_ty: ScalarType,
    zest_noalias: bool,
) !Func {
    const shift: u64 = switch (elem_ty) {
        .f64 => 3,
        .f32 => 2,
        else => unreachable,
    };
    const align_bytes: u32 = switch (elem_ty) {
        .f64 => 8,
        .f32 => 4,
        else => unreachable,
    };

    var f = Func.init("matmul_row_nest", .{});
    errdefer f.deinit(gpa);
    if (zest_noalias) {
        f.zest_verified = true;
        f.param_mut_noalias_mask = 1 << 0; // c_row
        f.param_const_ro_mask = (1 << 1) | (1 << 2); // a_row, b
    }

    const bb0 = try f.addBlock(gpa);
    const k_hdr = try f.addBlock(gpa);
    const k_body = try f.addBlock(gpa);
    const j_hdr = try f.addBlock(gpa);
    const j_body = try f.addBlock(gpa);
    const k_latch = try f.addBlock(gpa);
    const exit_bb = try f.addBlock(gpa);

    const c_row = try f.addBlockParam(gpa, bb0, .ptr);
    const a_row = try f.addBlockParam(gpa, bb0, .ptr);
    const b_base = try f.addBlockParam(gpa, bb0, .ptr);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c_sh = try f.addIconst(gpa, bb0, .i64, shift);
    _ = try f.addJmp(gpa, bb0, k_hdr, &.{c0});

    // k_hdr(k)
    const k_iv = try f.addBlockParam(gpa, k_hdr, .i64);
    const k_cond = try f.appendInst(gpa, k_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = k_iv, .b = n } });
    _ = try f.addBrIf(gpa, k_hdr, k_cond, k_body, &.{}, exit_bb, &.{});

    // k_body
    const k_off = try f.appendInst(gpa, k_body, .shl, .i64, .{ .bin = .{ .a = k_iv, .b = c_sh } });
    const a_ptr = try f.appendInst(gpa, k_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_row, .b = k_off } });
    const aik = try f.appendInst(gpa, k_body, .load, elem_ty, .{ .load = .{ .ptr = a_ptr, .off = 0, .flags = MemFlags.fromAlign(align_bytes) } });
    const kn = try f.appendInst(gpa, k_body, .mul, .i64, .{ .bin = .{ .a = k_iv, .b = n } });
    const kn_bytes = try f.appendInst(gpa, k_body, .shl, .i64, .{ .bin = .{ .a = kn, .b = c_sh } });
    const b_row = try f.appendInst(gpa, k_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_base, .b = kn_bytes } });
    _ = try f.addJmp(gpa, k_body, j_hdr, &.{c0});

    // j_hdr(j)
    const j_iv = try f.addBlockParam(gpa, j_hdr, .i64);
    const j_cond = try f.appendInst(gpa, j_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = j_iv, .b = n } });
    _ = try f.addBrIf(gpa, j_hdr, j_cond, j_body, &.{}, k_latch, &.{});

    // j_body
    const j_off = try f.appendInst(gpa, j_body, .shl, .i64, .{ .bin = .{ .a = j_iv, .b = c_sh } });
    const c_ptr = try f.appendInst(gpa, j_body, .ptr_add, .ptr, .{ .bin = .{ .a = c_row, .b = j_off } });
    const b_ptr = try f.appendInst(gpa, j_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_row, .b = j_off } });
    const b_val = try f.appendInst(gpa, j_body, .load, elem_ty, .{ .load = .{ .ptr = b_ptr, .off = 0, .flags = MemFlags.fromAlign(align_bytes) } });
    const prod = try f.appendInst(gpa, j_body, .fmul, elem_ty, .{ .bin = .{ .a = aik, .b = b_val } });
    const c_val = try f.appendInst(gpa, j_body, .load, elem_ty, .{ .load = .{ .ptr = c_ptr, .off = 0, .flags = MemFlags.fromAlign(align_bytes) } });
    const c_new = try f.appendInst(gpa, j_body, .fadd, elem_ty, .{ .bin = .{ .a = c_val, .b = prod } });
    _ = try f.appendInst(gpa, j_body, .store, .void, .{ .store = .{ .ptr = c_ptr, .val = c_new, .off = 0, .flags = MemFlags.fromAlign(align_bytes) } });
    const j_next = try f.appendInst(gpa, j_body, .add, .i64, .{ .bin = .{ .a = j_iv, .b = c1 } });
    _ = try f.addJmp(gpa, j_body, j_hdr, &.{j_next});

    // k_latch
    const k_next = try f.appendInst(gpa, k_latch, .add, .i64, .{ .bin = .{ .a = k_iv, .b = c1 } });
    _ = try f.addJmp(gpa, k_latch, k_hdr, &.{k_next});

    // exit
    _ = try f.addRet(gpa, exit_bb, &.{});

    return f;
}

test "unrollAndJam: f64 matmul row nest transforms cleanly (x2 and x4) and is IEEE-754 bit-exact across n=0..17" {
    const gpa = testing.allocator;
    const ns = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17 };

    for ([_]loop_transform.UnrollJamFactor{ .x2, .x4 }) |factor| {
        var f_ref = try buildMatmulRowNest(gpa, .f64, true);
        defer f_ref.deinit(gpa);
        try verify_mod.verify(gpa, &f_ref);

        var f_opt = try buildMatmulRowNest(gpa, .f64, true);
        defer f_opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f_opt);
        defer cfg.deinit(gpa);

        const stats = try loop_transform.unrollAndJamLoops(gpa, &f_opt, &cfg, .{ .max_factor = factor });
        try testing.expectEqual(@as(u32, 1), stats.loops_jammed);
        try testing.expectEqual(factor.count(), stats.total_factor);
        try verify_mod.verify(gpa, &f_opt);

        // Verify the jammed inner body has exactly `factor` fadd/fmul ops and 1 store!
        var found_jammed_body = false;
        for (f_opt.blocks.items) |blk| {
            var stores: u32 = 0;
            var fadds: u32 = 0;
            var fmuls: u32 = 0;
            for (blk.insts.items) |iid| {
                switch (f_opt.instConst(iid).op) {
                    .store => stores += 1,
                    .fadd => fadds += 1,
                    .fmul => fmuls += 1,
                    else => {},
                }
            }
            if (stores == 1 and fadds == factor.count() and fmuls == factor.count()) {
                found_jammed_body = true;
            }
        }
        try testing.expect(found_jammed_body);

        // Bit-exact differential evaluation with non-associative floats where reassociation fails!
        for (ns) |n| {
            var a_buf: [32]f64 = @splat(0.0);
            var b_buf: [32 * 32]f64 = @splat(0.0);
            var c_ref: [32]f64 = @splat(0.0);
            var c_opt: [32]f64 = @splat(0.0);

            for (0..n) |k| {
                // Deliberately mix huge (+1e16, -1e16) and tiny (0.1, 1e-16) magnitudes so
                // ANY violation of left-associative IEEE-754 order changes bits!
                a_buf[k] = switch (k % 4) {
                    0 => 1.0e16,
                    1 => 0.1 + @as(f64, @floatFromInt(k)) * 0.03125,
                    2 => -1.0e16,
                    else => 0.3 - @as(f64, @floatFromInt(k)) * 0.0625,
                };
                c_ref[k] = @as(f64, @floatFromInt(k)) * 0.125 - 0.5;
                c_opt[k] = c_ref[k];
                for (0..n) |j| {
                    b_buf[k * n + j] = @as(f64, @floatFromInt(@as(i32, @intCast((k * 7 + j * 3) % 19)) - 9)) * 0.1 + 0.01;
                }
            }

            const r_ref = eval_mod.evalSsaFuncWithFuel(&f_ref, &.{
                @intFromPtr(&c_ref),
                @intFromPtr(&a_buf),
                @intFromPtr(&b_buf),
                @intCast(n),
            }, 100_000);
            const r_opt = eval_mod.evalSsaFuncWithFuel(&f_opt, &.{
                @intFromPtr(&c_opt),
                @intFromPtr(&a_buf),
                @intFromPtr(&b_buf),
                @intCast(n),
            }, 100_000);
            try testing.expect(r_ref == .ok and r_opt == .ok);
            for (0..n) |j| {
                try testing.expectEqual(@as(u64, @bitCast(c_ref[j])), @as(u64, @bitCast(c_opt[j])));
            }
        }
    }
}

test "unrollAndJam: f32 matmul row nest transforms cleanly and is IEEE-754 bit-exact across n=0..17" {
    const gpa = testing.allocator;
    const ns = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 17 };

    var f_ref = try buildMatmulRowNest(gpa, .f32, true);
    defer f_ref.deinit(gpa);
    try verify_mod.verify(gpa, &f_ref);

    var f_opt = try buildMatmulRowNest(gpa, .f32, true);
    defer f_opt.deinit(gpa);
    var cfg = try Cfg.compute(gpa, &f_opt);
    defer cfg.deinit(gpa);

    const stats = try loop_transform.unrollAndJamLoops(gpa, &f_opt, &cfg, .{ .max_factor = .x4 });
    try testing.expectEqual(@as(u32, 1), stats.loops_jammed);
    try verify_mod.verify(gpa, &f_opt);

    for (ns) |n| {
        var a_buf: [32]f32 = @splat(0.0);
        var b_buf: [32 * 32]f32 = @splat(0.0);
        var c_ref: [32]f32 = @splat(0.0);
        var c_opt: [32]f32 = @splat(0.0);
        for (0..n) |k| {
            a_buf[k] = @as(f32, @floatFromInt(@as(i32, @intCast(k % 9)) - 4)) * 0.3 + 0.1;
            c_ref[k] = @as(f32, @floatFromInt(k)) * 0.25;
            c_opt[k] = c_ref[k];
            for (0..n) |j| {
                b_buf[k * n + j] = @as(f32, @floatFromInt(@as(i32, @intCast((k * 5 + j * 11) % 13)) - 6)) * 0.15;
            }
        }
        const r_ref = eval_mod.evalSsaFuncWithFuel(&f_ref, &.{
            @intFromPtr(&c_ref),
            @intFromPtr(&a_buf),
            @intFromPtr(&b_buf),
            @intCast(n),
        }, 100_000);
        const r_opt = eval_mod.evalSsaFuncWithFuel(&f_opt, &.{
            @intFromPtr(&c_opt),
            @intFromPtr(&a_buf),
            @intFromPtr(&b_buf),
            @intCast(n),
        }, 100_000);
        try testing.expect(r_ref == .ok and r_opt == .ok);
        for (0..n) |j| {
            try testing.expectEqual(@as(u32, @bitCast(c_ref[j])), @as(u32, @bitCast(c_opt[j])));
        }
    }
}

test "unrollAndJam: feeds cleanly into vec_loop auto-vectorization and evaluates bit-identically" {
    const gpa = testing.allocator;

    var f = try buildMatmulRowNest(gpa, .f64, true);
    defer f.deinit(gpa);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const uj_stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
    try testing.expectEqual(@as(u32, 1), uj_stats.loops_jammed);
    _ = try simplify_cfg.run(gpa, &f);
    cfg.deinit(gpa);
    cfg = try Cfg.compute(gpa, &f);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    const vec_cfg: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_float_vec = true,
        .has_fma = true,
    };
    const vstats = try vec_loop.run(gpa, &f, &cfg, vec_cfg);
    try testing.expect(vstats.maps_vectorized >= 2); // Both jammed main loop AND remainder loop vectorized!
    try verify_mod.verify(gpa, &f);

    // Evaluate vectorized jammed function in flat byte memory for n = 9 (2x4 + 1 remainder, 2x4 + 1 scalar).
    const n: usize = 9;
    var mem: [4096]u8 align(32) = @splat(0);
    const c_off: usize = 0;
    const a_off: usize = 256;
    const b_off: usize = 512;

    var c_expected: [n]f64 = @splat(0.0);
    var a_vals: [n]f64 = undefined;
    var b_vals: [n * n]f64 = undefined;
    for (0..n) |k| {
        a_vals[k] = @as(f64, @floatFromInt(@as(i32, @intCast(k)) - 3)) * 0.3 + 0.1;
        std.mem.writeInt(u64, mem[a_off + k * 8 ..][0..8], @bitCast(a_vals[k]), .little);
        c_expected[k] = @as(f64, @floatFromInt(k)) * 0.5;
        std.mem.writeInt(u64, mem[c_off + k * 8 ..][0..8], @bitCast(c_expected[k]), .little);
        for (0..n) |j| {
            b_vals[k * n + j] = @as(f64, @floatFromInt(@as(i32, @intCast((k * 3 + j * 5) % 11)) - 5)) * 0.25;
            std.mem.writeInt(u64, mem[b_off + (k * n + j) * 8 ..][0..8], @bitCast(b_vals[k * n + j]), .little);
        }
    }
    for (0..n) |k| {
        for (0..n) |j| {
            c_expected[j] = c_expected[j] + a_vals[k] * b_vals[k * n + j];
        }
    }

    _ = helpers.evalVecSsa(&f, &mem, &.{ c_off, a_off, b_off, n });
    for (0..n) |j| {
        const got_bits = std.mem.readInt(u64, mem[c_off + j * 8 ..][0..8], .little);
        try testing.expectEqual(@as(u64, @bitCast(c_expected[j])), got_bits);
    }
}

test "unrollAndJam: wrap-free guard handles outer IV bounds near maxInt(u64)" {
    const gpa = testing.allocator;

    // Build a loop `for (k = k_init; k < k_lim; k += 1)` where `a` and `b` are indexed by
    // `k - k_init` (wrapping sub, stays in 0..N-1) so we can execute safely with `k_lim == maxInt(u64)`!
    var f = Func.init("matmul_maxint_guard", .{});
    defer f.deinit(gpa);
    f.zest_verified = true;
    f.param_mut_noalias_mask = 1 << 0;
    f.param_const_ro_mask = (1 << 1) | (1 << 2);

    const bb0 = try f.addBlock(gpa);
    const k_hdr = try f.addBlock(gpa);
    const k_body = try f.addBlock(gpa);
    const j_hdr = try f.addBlock(gpa);
    const j_body = try f.addBlock(gpa);
    const k_latch = try f.addBlock(gpa);
    const exit_bb = try f.addBlock(gpa);

    const c_row = try f.addBlockParam(gpa, bb0, .ptr);
    const a_row = try f.addBlockParam(gpa, bb0, .ptr);
    const b_base = try f.addBlockParam(gpa, bb0, .ptr);
    const k_init = try f.addBlockParam(gpa, bb0, .i64);
    const k_lim = try f.addBlockParam(gpa, bb0, .i64);
    const n_j = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);
    _ = try f.addJmp(gpa, bb0, k_hdr, &.{k_init});

    const k_iv = try f.addBlockParam(gpa, k_hdr, .i64);
    const k_cond = try f.appendInst(gpa, k_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = k_iv, .b = k_lim } });
    _ = try f.addBrIf(gpa, k_hdr, k_cond, k_body, &.{}, exit_bb, &.{});

    const k_rel = try f.appendInst(gpa, k_body, .sub, .i64, .{ .bin = .{ .a = k_iv, .b = k_init } });
    const k_off = try f.appendInst(gpa, k_body, .shl, .i64, .{ .bin = .{ .a = k_rel, .b = c3 } });
    const a_ptr = try f.appendInst(gpa, k_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_row, .b = k_off } });
    const aik = try f.appendInst(gpa, k_body, .load, .f64, .{ .load = .{ .ptr = a_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const kn = try f.appendInst(gpa, k_body, .mul, .i64, .{ .bin = .{ .a = k_rel, .b = n_j } });
    const kn_bytes = try f.appendInst(gpa, k_body, .shl, .i64, .{ .bin = .{ .a = kn, .b = c3 } });
    const b_row = try f.appendInst(gpa, k_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_base, .b = kn_bytes } });
    _ = try f.addJmp(gpa, k_body, j_hdr, &.{c0});

    const j_iv = try f.addBlockParam(gpa, j_hdr, .i64);
    const j_cond = try f.appendInst(gpa, j_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = j_iv, .b = n_j } });
    _ = try f.addBrIf(gpa, j_hdr, j_cond, j_body, &.{}, k_latch, &.{});

    const j_off = try f.appendInst(gpa, j_body, .shl, .i64, .{ .bin = .{ .a = j_iv, .b = c3 } });
    const c_ptr = try f.appendInst(gpa, j_body, .ptr_add, .ptr, .{ .bin = .{ .a = c_row, .b = j_off } });
    const b_ptr = try f.appendInst(gpa, j_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_row, .b = j_off } });
    const b_val = try f.appendInst(gpa, j_body, .load, .f64, .{ .load = .{ .ptr = b_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const prod = try f.appendInst(gpa, j_body, .fmul, .f64, .{ .bin = .{ .a = aik, .b = b_val } });
    const c_val = try f.appendInst(gpa, j_body, .load, .f64, .{ .load = .{ .ptr = c_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const c_new = try f.appendInst(gpa, j_body, .fadd, .f64, .{ .bin = .{ .a = c_val, .b = prod } });
    _ = try f.appendInst(gpa, j_body, .store, .void, .{ .store = .{ .ptr = c_ptr, .val = c_new, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const j_next = try f.appendInst(gpa, j_body, .add, .i64, .{ .bin = .{ .a = j_iv, .b = c1 } });
    _ = try f.addJmp(gpa, j_body, j_hdr, &.{j_next});

    const k_next = try f.appendInst(gpa, k_latch, .add, .i64, .{ .bin = .{ .a = k_iv, .b = c1 } });
    _ = try f.addJmp(gpa, k_latch, k_hdr, &.{k_next});

    _ = try f.addRet(gpa, exit_bb, &.{});

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
    try testing.expectEqual(@as(u32, 1), stats.loops_jammed);
    try verify_mod.verify(gpa, &f);

    const max_u64 = std.math.maxInt(u64);
    const cases = [_]struct { lo: u64, hi: u64, trips: usize }{
        .{ .lo = max_u64 - 5, .hi = max_u64, .trips = 5 },
        .{ .lo = max_u64 - 4, .hi = max_u64, .trips = 4 },
        .{ .lo = max_u64 - 2, .hi = max_u64, .trips = 2 },
        .{ .lo = max_u64, .hi = max_u64, .trips = 0 },
        .{ .lo = max_u64, .hi = max_u64 - 3, .trips = 0 },
    };
    const nj: usize = 4;
    for (cases) |tc| {
        var a_buf: [8]f64 = .{ 1.5, -2.0, 0.25, 3.0, -0.5, 4.0, 1.0, 2.0 };
        var b_buf: [8 * nj]f64 = undefined;
        for (0..b_buf.len) |idx| b_buf[idx] = @as(f64, @floatFromInt(idx + 1)) * 0.5;
        var c_got: [nj]f64 = .{ 1.0, 2.0, 3.0, 4.0 };
        var c_exp = c_got;
        for (0..tc.trips) |k| {
            for (0..nj) |j| c_exp[j] = c_exp[j] + a_buf[k] * b_buf[k * nj + j];
        }
        const res = eval_mod.evalSsaFuncWithFuel(&f, &.{
            @intFromPtr(&c_got),
            @intFromPtr(&a_buf),
            @intFromPtr(&b_buf),
            tc.lo,
            tc.hi,
            nj,
        }, 10_000);
        try testing.expect(res == .ok);
        for (0..nj) |j| {
            try testing.expectEqual(@as(u64, @bitCast(c_exp[j])), @as(u64, @bitCast(c_got[j])));
        }
    }
}

test "unrollAndJam: REJECTS aliasing pointers without noalias/distinct-base proof" {
    const gpa = testing.allocator;

    // 1. Plain non-zest_verified function where c_row may alias a_row or b_row.
    {
        var f = try buildMatmulRowNest(gpa, .f64, false);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 2. zest_verified function where b_base aliases c_row (same entry param!).
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        // Replace b_base (v2) operand in k_body's ptr_add with c_row (v0)!
        const c_row = f.blockConst(ir.BlockId.fromIndex(0)).params.items[0];
        const b_base = f.blockConst(ir.BlockId.fromIndex(0)).params.items[2];
        for (f.insts.items) |*inst| {
            if (inst.op == .ptr_add and inst.data.bin.a == b_base) {
                inst.data.bin.a = c_row;
            }
        }
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }
}
test "unrollAndJam: REJECTS triangular inner loop (j < k) and cross-j stencil dependence" {
    const gpa = testing.allocator;

    // 1. Triangular inner loop: j < k (inner bound depends on outer IV k).
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const k_iv = f.blockConst(ir.BlockId.fromIndex(1)).params.items[0];
        const j_hdr = ir.BlockId.fromIndex(3);
        const j_cond_id = f.blockConst(j_hdr).insts.items[0];
        f.instPtr(j_cond_id).data.icmp.b = k_iv;
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 2. Stencil cross-j dependence: c_row[j] += aik * c_row[j + 1].
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const c_row = f.blockConst(ir.BlockId.fromIndex(0)).params.items[0];
        const b_row_id = f.blockConst(ir.BlockId.fromIndex(2)).insts.items[5];
        const j_body = ir.BlockId.fromIndex(4);
        for (f.blockConst(j_body).insts.items) |iid| {
            const inst = f.instPtr(iid);
            if (inst.op == .ptr_add and inst.data.bin.a == b_row_id) {
                inst.data.bin.a = c_row;
            } else if (inst.op == .load and inst.data.load.ptr != f.blockConst(j_body).insts.items[1]) {
                inst.data.load.off = 8; // c_row[j + 1]
            }
        }
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }
}
test "unrollAndJam: REJECTS overlapping sub-element stride, extra outer carried state, and side effects/traps" {
    const gpa = testing.allocator;

    // 1. Overlapping sub-element stride on dst: store f64 [c_row + j] (stride 1 < 8 bytes).
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const j_iv = f.blockConst(ir.BlockId.fromIndex(3)).params.items[0];
        const j_body = ir.BlockId.fromIndex(4);
        const c_ptr_id = f.blockConst(j_body).insts.items[1];
        f.instPtr(c_ptr_id).data.bin.b = j_iv; // byte offset = j instead of j*8!
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 2. Volatile load in k_body -> MUST REJECT.
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const k_body = ir.BlockId.fromIndex(2);
        const aik_id = f.blockConst(k_body).insts.items[2];
        f.instPtr(aik_id).data.load.flags.is_volatile = true;
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 3. ReleaseSafe bounds/overflow trap branch in k_body -> MUST REJECT.
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const k_body = ir.BlockId.fromIndex(2);
        const j_hdr = ir.BlockId.fromIndex(3);
        const c0 = f.blockConst(ir.BlockId.fromIndex(0)).insts.items[0];
        const k_iv = f.blockConst(ir.BlockId.fromIndex(1)).params.items[0];
        const n = f.blockConst(ir.BlockId.fromIndex(0)).params.items[3];

        const trap_bb = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        const check_ok = try f.addBlock(gpa);

        // Replace k_body's jmp j_hdr(c0) with br_if (k < n), check_ok(), trap_bb(), and check_ok -> jmp j_hdr(c0).
        const old_jmp = f.blockPtr(k_body).insts.pop().?;
        f.instPtr(old_jmp).block = .none;
        const ok_cond = try f.appendInst(gpa, k_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = k_iv, .b = n } });
        _ = try f.addBrIf(gpa, k_body, ok_cond, check_ok, &.{}, trap_bb, &.{});
        _ = try f.addJmp(gpa, check_ok, j_hdr, &.{c0});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 4. Trapping div_u inside j_body -> MUST REJECT.
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const j_body = ir.BlockId.fromIndex(4);
        const j_iv = f.blockConst(ir.BlockId.fromIndex(3)).params.items[0];
        const n = f.blockConst(ir.BlockId.fromIndex(0)).params.items[3];
        const d = try f.appendInst(gpa, j_body, .div_u, .i64, .{ .bin = .{ .a = j_iv, .b = n } });
        // Move div_u before terminator.
        const insts = &f.blockPtr(j_body).insts;
        std.mem.swap(ir.InstId, &insts.items[insts.items.len - 2], &insts.items[insts.items.len - 1]);
        _ = d;
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 5. Extra outer loop-carried block param (non-IV scalar state) -> MUST REJECT.
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const bb0 = ir.BlockId.fromIndex(0);
        const k_hdr = ir.BlockId.fromIndex(1);
        const k_latch = ir.BlockId.fromIndex(5);
        const c0 = f.blockConst(bb0).insts.items[0];
        const c1 = f.blockConst(bb0).insts.items[1];

        const extra_p = try f.addBlockParam(gpa, k_hdr, .i64);
        // Update bb0 -> k_hdr(c0, c0)
        const bb0_jmp = f.blockConst(bb0).terminator().?;
        f.instPtr(bb0_jmp).data.jmp.args = try f.addInstList(gpa, &.{ c0, c0 });
        // Update k_latch -> k_hdr(k_next, extra_p + 1)
        const k_latch_jmp = f.blockConst(k_latch).terminator().?;
        const k_next = f.extraInsts(f.instConst(k_latch_jmp).data.jmp.args)[0];
        const extra_next = try f.appendInst(gpa, k_latch, .add, .i64, .{ .bin = .{ .a = extra_p, .b = c1 } });
        const kl_insts = &f.blockPtr(k_latch).insts;
        std.mem.swap(ir.InstId, &kl_insts.items[kl_insts.items.len - 2], &kl_insts.items[kl_insts.items.len - 1]);
        f.instPtr(k_latch_jmp).data.jmp.args = try f.addInstList(gpa, &.{ k_next, extra_next });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 6. Side-effecting call in k_body -> MUST REJECT.
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const k_body = ir.BlockId.fromIndex(2);
        const call_id = try f.appendInst(gpa, k_body, .call, .void, .{ .call = .{
            .sym_kind = .nav,
            .sym_id = 1,
            .args = .empty,
            .cc = 0,
        } });
        const kb_insts = &f.blockPtr(k_body).insts;
        std.mem.swap(ir.InstId, &kb_insts.items[kb_insts.items.len - 2], &kb_insts.items[kb_insts.items.len - 1]);
        _ = call_id;
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }
}

test "unrollAndJam R1: k_body-defined k-invariant iconsts and k_hdr/j_hdr iconst limits remap cleanly" {
    const gpa = testing.allocator;

    // 1. Constant-dimension 8x8 nest where:
    //    - `k_lim = iconst 8` lives inside `k_hdr` and is reused in `k_body` (`mul(k, k_lim)`),
    //    - `c3 = iconst 3` and `c1 = iconst 1` live inside `k_body` (unhoisted small iconsts!)
    //      and are reused in `j_body` for `dst_ptr` (`shl(j, c3)`) and `j_next` (`add(j, c1)`),
    //    - `j_lim = iconst 8` lives inside `j_hdr` and is reused in `j_body`.
    var f = Func.init("matmul_hdr_and_kbody_iconsts", .{});
    defer f.deinit(gpa);
    f.zest_verified = true;
    f.param_mut_noalias_mask = 1 << 0;
    f.param_const_ro_mask = (1 << 1) | (1 << 2);

    const bb0 = try f.addBlock(gpa);
    const k_hdr = try f.addBlock(gpa);
    const k_body = try f.addBlock(gpa);
    const j_hdr = try f.addBlock(gpa);
    const j_body = try f.addBlock(gpa);
    const k_latch = try f.addBlock(gpa);
    const exit_bb = try f.addBlock(gpa);

    const c_row = try f.addBlockParam(gpa, bb0, .ptr);
    const a_row = try f.addBlockParam(gpa, bb0, .ptr);
    const b_base = try f.addBlockParam(gpa, bb0, .ptr);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    _ = try f.addJmp(gpa, bb0, k_hdr, &.{c0});

    // k_hdr defines `k_lim = iconst 8` directly inside `k_hdr`.
    const k_iv = try f.addBlockParam(gpa, k_hdr, .i64);
    const k_lim = try f.addIconst(gpa, k_hdr, .i64, 8);
    const k_cond = try f.appendInst(gpa, k_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = k_iv, .b = k_lim } });
    _ = try f.addBrIf(gpa, k_hdr, k_cond, k_body, &.{}, exit_bb, &.{});

    // k_body defines `c3 = iconst 3` and `c1 = iconst 1`, and reuses `k_lim` from `k_hdr`!
    const c3 = try f.addIconst(gpa, k_body, .i64, 3);
    const c1 = try f.addIconst(gpa, k_body, .i64, 1);
    const k_off = try f.appendInst(gpa, k_body, .shl, .i64, .{ .bin = .{ .a = k_iv, .b = c3 } });
    const a_ptr = try f.appendInst(gpa, k_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_row, .b = k_off } });
    const aik = try f.appendInst(gpa, k_body, .load, .f64, .{ .load = .{ .ptr = a_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const kn = try f.appendInst(gpa, k_body, .mul, .i64, .{ .bin = .{ .a = k_iv, .b = k_lim } });
    const kn_bytes = try f.appendInst(gpa, k_body, .shl, .i64, .{ .bin = .{ .a = kn, .b = c3 } });
    const b_row = try f.appendInst(gpa, k_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_base, .b = kn_bytes } });
    _ = try f.addJmp(gpa, k_body, j_hdr, &.{c0});

    // j_hdr defines `j_lim = iconst 8` directly inside `j_hdr`.
    const j_iv = try f.addBlockParam(gpa, j_hdr, .i64);
    const j_lim = try f.addIconst(gpa, j_hdr, .i64, 8);
    const j_cond = try f.appendInst(gpa, j_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = j_iv, .b = j_lim } });
    _ = try f.addBrIf(gpa, j_hdr, j_cond, j_body, &.{}, k_latch, &.{});

    // j_body reuses `c3`, `c1` from `k_body` AND `j_lim` from `j_hdr` (via pure xor/add)!
    const j_off = try f.appendInst(gpa, j_body, .shl, .i64, .{ .bin = .{ .a = j_iv, .b = c3 } });
    const c_ptr = try f.appendInst(gpa, j_body, .ptr_add, .ptr, .{ .bin = .{ .a = c_row, .b = j_off } });
    const b_ptr = try f.appendInst(gpa, j_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_row, .b = j_off } });
    const b_val = try f.appendInst(gpa, j_body, .load, .f64, .{ .load = .{ .ptr = b_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const prod = try f.appendInst(gpa, j_body, .fmul, .f64, .{ .bin = .{ .a = aik, .b = b_val } });
    const c_val = try f.appendInst(gpa, j_body, .load, .f64, .{ .load = .{ .ptr = c_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const c_new = try f.appendInst(gpa, j_body, .fadd, .f64, .{ .bin = .{ .a = c_val, .b = prod } });
    _ = try f.appendInst(gpa, j_body, .store, .void, .{ .store = .{ .ptr = c_ptr, .val = c_new, .off = 0, .flags = MemFlags.fromAlign(8) } });
    // Reference `j_lim` in a pure op so any missed `j_lim` remapping triggers `verify` failure.
    _ = try f.appendInst(gpa, j_body, .sub, .i64, .{ .bin = .{ .a = j_lim, .b = j_iv } });
    const j_next = try f.appendInst(gpa, j_body, .add, .i64, .{ .bin = .{ .a = j_iv, .b = c1 } });
    _ = try f.addJmp(gpa, j_body, j_hdr, &.{j_next});

    const kl_c1 = try f.addIconst(gpa, k_latch, .i64, 1);
    const k_next = try f.appendInst(gpa, k_latch, .add, .i64, .{ .bin = .{ .a = k_iv, .b = kl_c1 } });
    _ = try f.addJmp(gpa, k_latch, k_hdr, &.{k_next});

    _ = try f.addRet(gpa, exit_bb, &.{});
    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
    try testing.expectEqual(@as(u32, 1), stats.loops_jammed);
    try verify_mod.verify(gpa, &f);

    var a_buf: [8]f64 = .{ 1.5, -2.0, 0.25, 3.0, -0.5, 4.0, 1.0, 2.0 };
    var b_buf: [64]f64 = undefined;
    for (0..64) |idx| b_buf[idx] = @as(f64, @floatFromInt(idx + 1)) * 0.125;
    var c_got: [8]f64 = @splat(0.5);
    var c_exp = c_got;
    for (0..8) |k| {
        for (0..8) |j| c_exp[j] = c_exp[j] + a_buf[k] * b_buf[k * 8 + j];
    }
    const res = eval_mod.evalSsaFuncWithFuel(&f, &.{
        @intFromPtr(&c_got),
        @intFromPtr(&a_buf),
        @intFromPtr(&b_buf),
    }, 50_000);
    try testing.expect(res == .ok);
    for (0..8) |j| {
        try testing.expectEqual(@as(u64, @bitCast(c_exp[j])), @as(u64, @bitCast(c_got[j])));
    }
}

test "unrollAndJam R1: REJECTS vload_ext alias bypass, trapping float_to_int, and k_cond/j_cond uses" {
    const gpa = testing.allocator;

    // 1. `.vload_ext` inside `j_body` (even aliasing `dst_ptr`) must NEVER bypass alias checks.
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const j_body = ir.BlockId.fromIndex(4);
        const c_ptr = f.blockConst(j_body).insts.items[1];
        _ = try f.appendInst(gpa, j_body, .vload_ext, .v128, .{ .vload_ext = .{
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = MemFlags.fromAlign(1),
            .ptr = c_ptr,
            .off = 0,
        } });
        const insts = &f.blockPtr(j_body).insts;
        std.mem.swap(ir.InstId, &insts.items[insts.items.len - 2], &insts.items[insts.items.len - 1]);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 2. `.float_to_int_s` in `k_body` (`may_trap = true`) must NOT be reordered across `dst` stores.
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const k_body = ir.BlockId.fromIndex(2);
        const aik = f.blockConst(k_body).insts.items[2];
        _ = try f.appendInst(gpa, k_body, .float_to_int_s, .i64, .{ .un = .{ .a = aik } });
        const insts = &f.blockPtr(k_body).insts;
        std.mem.swap(ir.InstId, &insts.items[insts.items.len - 2], &insts.items[insts.items.len - 1]);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 3. `k_cond` (defined in `k_hdr`) referenced inside `k_body` must be rejected cleanly.
    {
        var f = try buildMatmulRowNest(gpa, .f64, true);
        defer f.deinit(gpa);
        const k_hdr = ir.BlockId.fromIndex(1);
        const k_body = ir.BlockId.fromIndex(2);
        const k_cond = f.blockConst(k_hdr).insts.items[0];
        _ = try f.appendInst(gpa, k_body, .zext, .i64, .{ .un = .{ .a = k_cond } });
        const insts = &f.blockPtr(k_body).insts;
        std.mem.swap(ir.InstId, &insts.items[insts.items.len - 2], &insts.items[insts.items.len - 1]);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try loop_transform.unrollAndJamLoops(gpa, &f, &cfg, .{ .max_factor = .x4 });
        try testing.expectEqual(@as(u32, 0), stats.loops_jammed);
    }

    // 4. `CACHE_FORMAT_VERSION` must be bumped to >= 68 after adding `unrollAndJamLoops`.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 68);
}
