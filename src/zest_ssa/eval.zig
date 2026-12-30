//! Pure executable reference interpreter for `ZestSSA` IR (`ir.Func`).
//!
//! Why: Provides a single, deterministic ground-truth evaluator shared by
//! unit tests (`src/zest_ssa/test.zig`), exhaustive equivalence checks, and the
//! Lean 4 differential verification harness (`tools/zest_verify.zig`).
//!
//! How: Evaluates a `Func` over a flat register file (`vals[inst_id] : u64`)
//! with explicit bit-width masking (`maskBits`), two's-complement sign
//! extension (`sextBits`), parallel block-parameter assignment on CFG edges,
//! and a fuel bound (`max_steps`) so non-terminating loops deterministically
//! yield `.out_of_fuel` rather than hanging.

const std = @import("std");
const ir = @import("ir.zig");
const Func = ir.Func;

/// Outcome of executing a `ZestSSA` function under `evalSsaFuncWithFuel`.
pub const EvalResult = union(enum) {
    /// Normal return with the first return value (or `0` for void returns).
    ok: u64,
    /// Execution reached `trap`, `unreach`, or a trapping division/remainder.
    trapped,
    /// Execution exhausted its block-step fuel budget without returning or trapping.
    out_of_fuel,

    /// Exact structural equality on `EvalResult` values.
    pub fn eql(a: EvalResult, b: EvalResult) bool {
        return switch (a) {
            .trapped => b == .trapped,
            .out_of_fuel => b == .out_of_fuel,
            .ok => |va| b == .ok and b.ok == va,
        };
    }
};

/// Masks `v` to its low `bits` bits (preserving all 64 bits when `bits >= 64`).
///
/// Why: All scalar SSA integer values (`i1`..`i64`) share a flat `u64` slot
/// in the interpreter; masking after every op enforces exact modulo-`2^bits`
/// representation invariants matching Lean 4 `SsaIr.maskBits`.
pub fn maskBits(v: u64, bits: u16) u64 {
    if (bits >= 64) return v;
    if (bits == 0) return 0;
    return v & ((@as(u64, 1) << @intCast(bits)) - 1);
}

/// Sign-extends the low `bits` bits of `v` into a signed 64-bit integer.
///
/// Why: Used by `sext`, signed `icmp`, `shr_s`, `div_s`, and `rem_s` so
/// narrow two's-complement values (`i1`..`i32`) share identical signed
/// semantics with Lean 4 `SsaIr.sextBits`.
pub fn sextBits(v: u64, bits: u16) i64 {
    if (bits >= 64) return @bitCast(v);
    if (bits == 0) return 0;
    const sh: u6 = @intCast(64 - bits);
    const s: i64 = @bitCast(maskBits(v, bits) << sh);
    return s >> sh;
}

/// Outcome of executing a 2-return `ZestSSA` function under `evalSsaFuncRet2`.
pub const EvalResult2 = union(enum) {
    ok: [2]u64,
    trapped,
    out_of_fuel,

    pub fn eql(a: EvalResult2, b: EvalResult2) bool {
        return switch (a) {
            .trapped => b == .trapped,
            .out_of_fuel => b == .out_of_fuel,
            .ok => |va| b == .ok and b.ok[0] == va[0] and b.ok[1] == va[1],
        };
    }
};

/// Exact IEEE-754 `roundToIntegralTiesToEven` preserving `-0.0`, `±Inf`, and NaN.
///
/// Why: Zig's `@round` implements ties-away-from-zero, whereas ZestSSA `.fround_even`
/// maps to x86_64 `(v)roundss/sd imm=0x8` (ties-to-even).
pub fn roundTiesToEven(comptime T: type, x: T) T {
    if (std.math.isNan(x) or std.math.isInf(x) or x == 0.0) return x;
    const ax = @abs(x);
    const t = @trunc(ax);
    const frac = ax - t;
    if (frac == 0.0) return x;
    const r: T = if (frac < 0.5)
        t
    else if (frac > 0.5)
        t + 1.0
    else if (@rem(t, 2.0) != 0.0)
        t + 1.0
    else
        t;
    return std.math.copysign(r, x);
}

/// Evaluates an IEEE-754 `FCmpCond` predicate on two scalar floats `fa` and `fb`.
pub fn evalFCmp(comptime T: type, cond: ir.FCmpCond, fa: T, fb: T) bool {
    const is_nan = std.math.isNan(fa) or std.math.isNan(fb);
    const eq = !is_nan and fa == fb;
    const lt = !is_nan and fa < fb;
    const gt = !is_nan and fa > fb;
    return switch (cond) {
        .oeq => eq,
        .one => !is_nan and !eq,
        .olt => lt,
        .ole => lt or eq,
        .ogt => gt,
        .oge => gt or eq,
        .ord => !is_nan,
        .ueq => is_nan or eq,
        .une => is_nan or !eq,
        .ult => is_nan or lt,
        .ule => is_nan or lt or eq,
        .ugt => is_nan or gt,
        .uge => is_nan or gt or eq,
        .uno => is_nan,
    };
}

/// Evaluates `func` on `entry_args` with the default 256-block step budget.
///
/// Why: Preserves the concise signature used across `src/zest_ssa/test.zig`
/// while delegating all execution mechanics to `evalSsaFuncWithFuel`.
pub fn evalSsaFunc(func: *const Func, entry_args: []const u64) EvalResult {
    return evalSsaFuncWithFuel(func, entry_args, 256);
}

/// Fuel-bounded executable interpreter for `ZestSSA` IR (single-return view).
pub fn evalSsaFuncWithFuel(func: *const Func, entry_args: []const u64, max_steps: usize) EvalResult {
    return switch (evalSsaFuncRet2(func, entry_args, max_steps)) {
        .ok => |pair| .{ .ok = pair[0] },
        .trapped => .trapped,
        .out_of_fuel => .out_of_fuel,
    };
}

/// Fuel-bounded executable interpreter for `ZestSSA` IR supporting 0, 1, or 2 return values.
///
/// How: Each iteration of the outer loop executes one basic block up to its
/// terminator (`jmp`, `br_if`, `br_table`, `ret`, `trap`, `unreach`). Stack slots
/// are laid out contiguously with their declared alignments inside a 4 KB stack
/// scratch buffer so multi-slot aliasing and bulk `memcpy`/`memmove`/`memset`
/// torture tests execute faithfully without slot overlap. Edge arguments are
/// snapshotted into a scratch buffer before updating target block parameters so
/// self-edges and cyclic swaps execute as true parallel assigns.
pub fn evalSsaFuncRet2(func: *const Func, entry_args: []const u64, max_steps: usize) EvalResult2 {
    var vals: [2048]u64 = @splat(0);
    // Align scratch buffer to 64 bytes so 32-byte AVX2 and 64-byte cache-line stack slots
    // receive genuinely aligned addresses matching hardware frame layout.
    var stack_buf: [4096]u8 align(64) = @splat(0);
    var slot_offs: [64]usize = @splat(0);
    std.debug.assert(func.insts.items.len <= vals.len);
    std.debug.assert(func.blocks.items.len > 0);
    std.debug.assert(func.slots.items.len <= slot_offs.len);

    var stack_cursor: usize = 0;
    for (func.slots.items, 0..) |slot, si| {
        const align_bytes: usize = @max(@as(usize, slot.alignment), 1);
        std.debug.assert(align_bytes <= 64);
        stack_cursor = std.mem.alignForward(usize, stack_cursor, align_bytes);
        slot_offs[si] = stack_cursor;
        stack_cursor += @max(@as(usize, slot.size), 1);
        std.debug.assert(stack_cursor <= stack_buf.len);
    }

    var cur_bb = ir.BlockId.fromIndex(0);
    const entry_params = func.blockConst(cur_bb).params.items;
    std.debug.assert(entry_params.len == entry_args.len);
    for (entry_params, entry_args) |pid, a| {
        const bits = func.instConst(pid).ty.bitSize(func.target);
        vals[pid.index()] = maskBits(a, bits);
    }

    var steps: usize = 0;
    while (steps < max_steps) : (steps += 1) {
        const blk = func.blockConst(cur_bb);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const bits = inst.ty.bitSize(func.target);
            switch (inst.op) {
                .iconst => vals[iid.index()] = maskBits(inst.data.imm64, bits),
                .fconst => vals[iid.index()] = maskBits(inst.data.imm64, bits),
                .fadd, .fsub, .fmul, .fdiv => {
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => blk_f32: {
                            const fa: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.bin.a.index()])));
                            const fb: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.bin.b.index()])));
                            const r: f32 = switch (inst.op) {
                                .fadd => fa + fb,
                                .fsub => fa - fb,
                                .fmul => fa * fb,
                                .fdiv => fa / fb,
                                else => unreachable,
                            };
                            break :blk_f32 @as(u32, @bitCast(r));
                        },
                        .f64 => blk_f64: {
                            const fa: f64 = @bitCast(vals[inst.data.bin.a.index()]);
                            const fb: f64 = @bitCast(vals[inst.data.bin.b.index()]);
                            const r: f64 = switch (inst.op) {
                                .fadd => fa + fb,
                                .fsub => fa - fb,
                                .fmul => fa * fb,
                                .fdiv => fa / fb,
                                else => unreachable,
                            };
                            break :blk_f64 @bitCast(r);
                        },
                        else => unreachable,
                    };
                },
                .fma => {
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => blk_f32: {
                            const fa: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.fma.a.index()])));
                            const fb: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.fma.b.index()])));
                            const fc: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.fma.c.index()])));
                            break :blk_f32 @as(u32, @bitCast(@mulAdd(f32, fa, fb, fc)));
                        },
                        .f64 => blk_f64: {
                            const fa: f64 = @bitCast(vals[inst.data.fma.a.index()]);
                            const fb: f64 = @bitCast(vals[inst.data.fma.b.index()]);
                            const fc: f64 = @bitCast(vals[inst.data.fma.c.index()]);
                            break :blk_f64 @bitCast(@mulAdd(f64, fa, fb, fc));
                        },
                        else => unreachable,
                    };
                },
                .fneg => {
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => (@as(u32, @truncate(vals[inst.data.un.a.index()])) ^ (@as(u32, 1) << 31)),
                        .f64 => vals[inst.data.un.a.index()] ^ (@as(u64, 1) << 63),
                        else => unreachable,
                    };
                },
                .fabs => {
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => (@as(u32, @truncate(vals[inst.data.un.a.index()])) & ~(@as(u32, 1) << 31)),
                        .f64 => vals[inst.data.un.a.index()] & ~(@as(u64, 1) << 63),
                        else => unreachable,
                    };
                },
                .fsqrt, .ffloor, .fceil, .ftrunc, .fround, .fround_even => {
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => blk_f32: {
                            const fa: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.un.a.index()])));
                            const r: f32 = switch (inst.op) {
                                .fsqrt => @sqrt(fa),
                                .ffloor => @floor(fa),
                                .fceil => @ceil(fa),
                                .ftrunc => @trunc(fa),
                                .fround => @round(fa),
                                .fround_even => roundTiesToEven(f32, fa),
                                else => unreachable,
                            };
                            break :blk_f32 @as(u32, @bitCast(r));
                        },
                        .f64 => blk_f64: {
                            const fa: f64 = @bitCast(vals[inst.data.un.a.index()]);
                            const r: f64 = switch (inst.op) {
                                .fsqrt => @sqrt(fa),
                                .ffloor => @floor(fa),
                                .fceil => @ceil(fa),
                                .ftrunc => @trunc(fa),
                                .fround => @round(fa),
                                .fround_even => roundTiesToEven(f64, fa),
                                else => unreachable,
                            };
                            break :blk_f64 @bitCast(r);
                        },
                        else => unreachable,
                    };
                },
                .fcmp => {
                    const src_ty = func.instConst(inst.data.fcmp.a).ty;
                    const r: bool = switch (src_ty) {
                        .f32 => evalFCmp(
                            f32,
                            inst.data.fcmp.cond,
                            @bitCast(@as(u32, @truncate(vals[inst.data.fcmp.a.index()]))),
                            @bitCast(@as(u32, @truncate(vals[inst.data.fcmp.b.index()]))),
                        ),
                        .f64 => evalFCmp(
                            f64,
                            inst.data.fcmp.cond,
                            @bitCast(vals[inst.data.fcmp.a.index()]),
                            @bitCast(vals[inst.data.fcmp.b.index()]),
                        ),
                        else => unreachable,
                    };
                    vals[iid.index()] = if (r) 1 else 0;
                },
                .bitcast => {
                    vals[iid.index()] = maskBits(vals[inst.data.un.a.index()], bits);
                },
                .float_cast => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => blk_f32: {
                            std.debug.assert(src_ty == .f64);
                            const fa: f64 = @bitCast(vals[inst.data.un.a.index()]);
                            break :blk_f32 @as(u32, @bitCast(@as(f32, @floatCast(fa))));
                        },
                        .f64 => blk_f64: {
                            std.debug.assert(src_ty == .f32);
                            const fa: f32 = @bitCast(@as(u32, @truncate(vals[inst.data.un.a.index()])));
                            break :blk_f64 @bitCast(@as(f64, @floatCast(fa)));
                        },
                        else => unreachable,
                    };
                },
                .float_to_int_s => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const f64_val: f64 = switch (src_ty) {
                        .f32 => @floatCast(@as(f32, @bitCast(@as(u32, @truncate(vals[inst.data.un.a.index()]))))),
                        .f64 => @bitCast(vals[inst.data.un.a.index()]),
                        else => unreachable,
                    };
                    if (std.math.isNan(f64_val) or std.math.isInf(f64_val)) return .trapped;
                    const tf = @trunc(f64_val);
                    const lim: f64 = @floatFromInt(@as(u64, 1) << @intCast(bits - 1));
                    if (tf < -lim or tf >= lim) return .trapped;
                    const s: i64 = @intFromFloat(tf);
                    vals[iid.index()] = maskBits(@bitCast(s), bits);
                },
                .float_to_int_u => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const f64_val: f64 = switch (src_ty) {
                        .f32 => @floatCast(@as(f32, @bitCast(@as(u32, @truncate(vals[inst.data.un.a.index()]))))),
                        .f64 => @bitCast(vals[inst.data.un.a.index()]),
                        else => unreachable,
                    };
                    if (std.math.isNan(f64_val) or std.math.isInf(f64_val)) return .trapped;
                    const tf = @trunc(f64_val);
                    const lim: f64 = if (bits >= 64) 18446744073709551616.0 else @floatFromInt(@as(u64, 1) << @intCast(bits));
                    if (tf < 0.0 or tf >= lim) return .trapped;
                    const u: u64 = @intFromFloat(tf);
                    vals[iid.index()] = maskBits(u, bits);
                },
                .fmin, .fmax => {
                    // IEEE-754-2019 minimumNumber/maximumNumber semantics (matching AArch64
                    // `fminnm`/`fmaxnm`, x86_64 `fmin_num`/`fmax_num`, and `lowerMinMaxSoftFloat`):
                    // NaN is suppressed when the other operand is a number, and `-0.0 < +0.0`
                    // so the operation is strictly commutative across GVN/CSE operand swaps.
                    const is_min = inst.op == .fmin;
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => blk_f32: {
                            const ba: u32 = @truncate(vals[inst.data.bin.a.index()]);
                            const bb: u32 = @truncate(vals[inst.data.bin.b.index()]);
                            const fa: f32 = @bitCast(ba);
                            const fb: f32 = @bitCast(bb);
                            if (std.math.isNan(fa)) break :blk_f32 bb;
                            if (std.math.isNan(fb)) break :blk_f32 ba;
                            if (fa == fb) break :blk_f32 if (is_min) (ba | bb) else (ba & bb);
                            break :blk_f32 if (if (is_min) fa < fb else fa > fb) ba else bb;
                        },
                        .f64 => blk_f64: {
                            const ba: u64 = vals[inst.data.bin.a.index()];
                            const bb: u64 = vals[inst.data.bin.b.index()];
                            const fa: f64 = @bitCast(ba);
                            const fb: f64 = @bitCast(bb);
                            if (std.math.isNan(fa)) break :blk_f64 bb;
                            if (std.math.isNan(fb)) break :blk_f64 ba;
                            if (fa == fb) break :blk_f64 if (is_min) (ba | bb) else (ba & bb);
                            break :blk_f64 if (if (is_min) fa < fb else fa > fb) ba else bb;
                        },
                        else => unreachable,
                    };
                },
                .add => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] +% vals[inst.data.bin.b.index()], bits),
                .sub => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] -% vals[inst.data.bin.b.index()], bits),
                .mul => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] *% vals[inst.data.bin.b.index()], bits),
                .mul_hi_u => {
                    const ua = maskBits(vals[inst.data.bin.a.index()], bits);
                    const ub = maskBits(vals[inst.data.bin.b.index()], bits);
                    const p: u128 = @as(u128, ua) * @as(u128, ub);
                    vals[iid.index()] = maskBits(@truncate(p >> @intCast(bits)), bits);
                },
                .mul_hi_s => {
                    const sa = sextBits(vals[inst.data.bin.a.index()], bits);
                    const sb = sextBits(vals[inst.data.bin.b.index()], bits);
                    const p: i128 = @as(i128, sa) * @as(i128, sb);
                    vals[iid.index()] = maskBits(@bitCast(@as(i64, @truncate(p >> @intCast(bits)))), bits);
                },
                .div_u => {
                    const ua = maskBits(vals[inst.data.bin.a.index()], bits);
                    const ub = maskBits(vals[inst.data.bin.b.index()], bits);
                    if (ub == 0) return .trapped;
                    vals[iid.index()] = maskBits(ua / ub, bits);
                },
                .rem_u => {
                    const ua = maskBits(vals[inst.data.bin.a.index()], bits);
                    const ub = maskBits(vals[inst.data.bin.b.index()], bits);
                    if (ub == 0) return .trapped;
                    vals[iid.index()] = maskBits(ua % ub, bits);
                },
                .div_s => {
                    const sa = sextBits(vals[inst.data.bin.a.index()], bits);
                    const sb = sextBits(vals[inst.data.bin.b.index()], bits);
                    const min_s: i64 = if (bits >= 64) std.math.minInt(i64) else -(@as(i64, 1) << @intCast(bits - 1));
                    if (sb == 0 or (sa == min_s and sb == -1)) return .trapped;
                    vals[iid.index()] = maskBits(@bitCast(@divTrunc(sa, sb)), bits);
                },
                .rem_s => {
                    const sa = sextBits(vals[inst.data.bin.a.index()], bits);
                    const sb = sextBits(vals[inst.data.bin.b.index()], bits);
                    const min_s: i64 = if (bits >= 64) std.math.minInt(i64) else -(@as(i64, 1) << @intCast(bits - 1));
                    if (sb == 0 or (sa == min_s and sb == -1)) return .trapped;
                    vals[iid.index()] = maskBits(@bitCast(@rem(sa, sb)), bits);
                },
                .bit_and => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] & vals[inst.data.bin.b.index()], bits),
                .bit_or => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] | vals[inst.data.bin.b.index()], bits),
                .bit_xor => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] ^ vals[inst.data.bin.b.index()], bits),
                .shl => {
                    if (inst.ty == .i1) return .trapped;
                    const sh_mask: u64 = if (bits == 64) 63 else 31;
                    const sh: u6 = @intCast(vals[inst.data.bin.b.index()] & sh_mask);
                    vals[iid.index()] = maskBits(maskBits(vals[inst.data.bin.a.index()], bits) << sh, bits);
                },
                .shr_u => {
                    if (inst.ty == .i1) return .trapped;
                    const sh_mask: u64 = if (bits == 64) 63 else 31;
                    const sh: u6 = @intCast(vals[inst.data.bin.b.index()] & sh_mask);
                    vals[iid.index()] = maskBits(maskBits(vals[inst.data.bin.a.index()], bits) >> sh, bits);
                },
                .shr_s => {
                    if (inst.ty == .i1) return .trapped;
                    const sh_mask: u64 = if (bits == 64) 63 else 31;
                    const sh: u6 = @intCast(vals[inst.data.bin.b.index()] & sh_mask);
                    vals[iid.index()] = maskBits(@bitCast(sextBits(vals[inst.data.bin.a.index()], bits) >> sh), bits);
                },
                .neg => vals[iid.index()] = maskBits(0 -% vals[inst.data.un.a.index()], bits),
                .bit_not => vals[iid.index()] = maskBits(~vals[inst.data.un.a.index()], bits),
                .clz => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => if ((v & 1) == 0) 1 else 0,
                        8 => @clz(@as(u8, @truncate(v))),
                        16 => @clz(@as(u16, @truncate(v))),
                        32 => @clz(@as(u32, @truncate(v))),
                        64 => @clz(v),
                        else => unreachable,
                    };
                },
                .ctz => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => if ((v & 1) == 0) 1 else 0,
                        8 => @ctz(@as(u8, @truncate(v))),
                        16 => @ctz(@as(u16, @truncate(v))),
                        32 => @ctz(@as(u32, @truncate(v))),
                        64 => @ctz(v),
                        else => unreachable,
                    };
                },
                .popcnt => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => v & 1,
                        8 => @popCount(@as(u8, @truncate(v))),
                        16 => @popCount(@as(u16, @truncate(v))),
                        32 => @popCount(@as(u32, @truncate(v))),
                        64 => @popCount(v),
                        else => unreachable,
                    };
                },
                .bswap => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => v & 1,
                        8 => v & 0xFF,
                        16 => @byteSwap(@as(u16, @truncate(v))),
                        32 => @byteSwap(@as(u32, @truncate(v))),
                        64 => @byteSwap(v),
                        else => unreachable,
                    };
                },
                .bit_reverse => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => v & 1,
                        8 => @bitReverse(@as(u8, @truncate(v))),
                        16 => @bitReverse(@as(u16, @truncate(v))),
                        32 => @bitReverse(@as(u32, @truncate(v))),
                        64 => @bitReverse(v),
                        else => unreachable,
                    };
                },
                .rotl => {
                    if (inst.ty == .i1) return .trapped;
                    const a = vals[inst.data.bin.a.index()];
                    const b = vals[inst.data.bin.b.index()];
                    vals[iid.index()] = switch (bits) {
                        8 => std.math.rotl(u8, @truncate(a), b),
                        16 => std.math.rotl(u16, @truncate(a), b),
                        32 => std.math.rotl(u32, @truncate(a), b),
                        64 => std.math.rotl(u64, a, b),
                        else => unreachable,
                    };
                },
                .rotr => {
                    if (inst.ty == .i1) return .trapped;
                    const a = vals[inst.data.bin.a.index()];
                    const b = vals[inst.data.bin.b.index()];
                    vals[iid.index()] = switch (bits) {
                        8 => std.math.rotr(u8, @truncate(a), b),
                        16 => std.math.rotr(u16, @truncate(a), b),
                        32 => std.math.rotr(u32, @truncate(a), b),
                        64 => std.math.rotr(u64, a, b),
                        else => unreachable,
                    };
                },
                .zext => {
                    const sb = func.instConst(inst.data.un.a).ty.bitSize(func.target);
                    vals[iid.index()] = maskBits(maskBits(vals[inst.data.un.a.index()], sb), bits);
                },
                .sext => {
                    const sb = func.instConst(inst.data.un.a).ty.bitSize(func.target);
                    vals[iid.index()] = maskBits(@bitCast(sextBits(vals[inst.data.un.a.index()], sb)), bits);
                },
                .trunc => vals[iid.index()] = maskBits(vals[inst.data.un.a.index()], bits),
                .icmp => {
                    const cb = func.instConst(inst.data.icmp.a).ty.bitSize(func.target);
                    const ua = maskBits(vals[inst.data.icmp.a.index()], cb);
                    const ub = maskBits(vals[inst.data.icmp.b.index()], cb);
                    const sa = sextBits(ua, cb);
                    const sb = sextBits(ub, cb);
                    const r: bool = switch (inst.data.icmp.cond) {
                        .eq => ua == ub,
                        .ne => ua != ub,
                        .ult => ua < ub,
                        .ule => ua <= ub,
                        .ugt => ua > ub,
                        .uge => ua >= ub,
                        .slt => sa < sb,
                        .sle => sa <= sb,
                        .sgt => sa > sb,
                        .sge => sa >= sb,
                    };
                    vals[iid.index()] = if (r) 1 else 0;
                },
                .select => {
                    const cond = (vals[inst.data.select.cond.index()] & 1) != 0;
                    const chosen = if (cond) vals[inst.data.select.t.index()] else vals[inst.data.select.f.index()];
                    vals[iid.index()] = maskBits(chosen, bits);
                },
                .jmp => {
                    const tgt = inst.data.jmp.target;
                    const args = func.extraInsts(inst.data.jmp.args);
                    const tparams = func.blockConst(tgt).params.items;
                    var tmp: [32]u64 = undefined;
                    std.debug.assert(args.len <= tmp.len and args.len == tparams.len);
                    for (args, 0..) |aid, k| tmp[k] = vals[aid.index()];
                    for (tparams, 0..) |pid, k| {
                        const pbits = func.instConst(pid).ty.bitSize(func.target);
                        vals[pid.index()] = maskBits(tmp[k], pbits);
                    }
                    cur_bb = tgt;
                    break;
                },
                .br_if => {
                    const br = func.getBrIf(inst.data.br_if.payload);
                    const take = (vals[inst.data.br_if.cond.index()] & 1) != 0;
                    const tgt = if (take) br.then_bb else br.else_bb;
                    const args = func.extraInsts(if (take) br.then_args else br.else_args);
                    const tparams = func.blockConst(tgt).params.items;
                    var tmp: [32]u64 = undefined;
                    std.debug.assert(args.len <= tmp.len and args.len == tparams.len);
                    for (args, 0..) |aid, k| tmp[k] = vals[aid.index()];
                    for (tparams, 0..) |pid, k| {
                        const pbits = func.instConst(pid).ty.bitSize(func.target);
                        vals[pid.index()] = maskBits(tmp[k], pbits);
                    }
                    cur_bb = tgt;
                    break;
                },
                .br_table => {
                    const view = func.getBrTable(inst.data.br_table.payload);
                    const v = vals[inst.data.br_table.val.index()];
                    var tgt = view.default_bb;
                    var arg_range = view.default_args;
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(func, @intCast(ci));
                        if (v >= c.lo and v <= c.hi) {
                            tgt = c.target;
                            arg_range = c.args;
                            break;
                        }
                    }
                    const args = func.extraInsts(arg_range);
                    const tparams = func.blockConst(tgt).params.items;
                    var tmp: [32]u64 = undefined;
                    std.debug.assert(args.len <= tmp.len and args.len == tparams.len);
                    for (args, 0..) |aid, k| tmp[k] = vals[aid.index()];
                    for (tparams, 0..) |pid, k| {
                        const pbits = func.instConst(pid).ty.bitSize(func.target);
                        vals[pid.index()] = maskBits(tmp[k], pbits);
                    }
                    cur_bb = tgt;
                    break;
                },
                .ret => {
                    const rv = func.extraInsts(inst.data.ret.vals);
                    const r0: u64 = if (rv.len > 0) vals[rv[0].index()] else 0;
                    const r1: u64 = if (rv.len > 1) vals[rv[1].index()] else 0;
                    return .{ .ok = .{ r0, r1 } };
                },
                .ptr_add => {
                    vals[iid.index()] = vals[inst.data.bin.a.index()] +% vals[inst.data.bin.b.index()];
                },
                .load => {
                    const addr: usize = @intCast(vals[inst.data.load.ptr.index()] +% @as(u64, @bitCast(@as(i64, inst.data.load.off))));
                    vals[iid.index()] = switch (inst.ty) {
                        .i1 => @as(*const u8, @ptrFromInt(addr)).* & 1,
                        .i8 => @as(*const u8, @ptrFromInt(addr)).*,
                        .i16 => @as(*align(1) const u16, @ptrFromInt(addr)).*,
                        .i32, .f32 => @as(*align(1) const u32, @ptrFromInt(addr)).*,
                        .i64, .f64, .ptr => @as(*align(1) const u64, @ptrFromInt(addr)).*,
                        else => unreachable,
                    };
                },
                .store => {
                    const addr: usize = @intCast(vals[inst.data.store.ptr.index()] +% @as(u64, @bitCast(@as(i64, inst.data.store.off))));
                    const v = vals[inst.data.store.val.index()];
                    switch (func.instConst(inst.data.store.val).ty) {
                        .i1 => @as(*u8, @ptrFromInt(addr)).* = @truncate(v & 1),
                        .i8 => @as(*u8, @ptrFromInt(addr)).* = @truncate(v),
                        .i16 => @as(*align(1) u16, @ptrFromInt(addr)).* = @truncate(v),
                        .i32, .f32 => @as(*align(1) u32, @ptrFromInt(addr)).* = @truncate(v),
                        .i64, .f64, .ptr => @as(*align(1) u64, @ptrFromInt(addr)).* = v,
                        else => unreachable,
                    }
                },
                .memcpy => {
                    const dst: usize = @intCast(vals[inst.data.mem_op.dst.index()]);
                    const src: usize = @intCast(vals[inst.data.mem_op.src_or_byte.index()]);
                    const len: usize = @intCast(vals[inst.data.mem_op.len.index()]);
                    if (len > 0) @memcpy(@as([*]u8, @ptrFromInt(dst))[0..len], @as([*]const u8, @ptrFromInt(src))[0..len]);
                },
                .memmove => {
                    const dst: usize = @intCast(vals[inst.data.mem_op.dst.index()]);
                    const src: usize = @intCast(vals[inst.data.mem_op.src_or_byte.index()]);
                    const len: usize = @intCast(vals[inst.data.mem_op.len.index()]);
                    if (len > 0) @memmove(@as([*]u8, @ptrFromInt(dst))[0..len], @as([*]const u8, @ptrFromInt(src))[0..len]);
                },
                .memset => {
                    const dst: usize = @intCast(vals[inst.data.mem_op.dst.index()]);
                    const byte: u8 = @truncate(vals[inst.data.mem_op.src_or_byte.index()]);
                    const len: usize = @intCast(vals[inst.data.mem_op.len.index()]);
                    if (len > 0) @memset(@as([*]u8, @ptrFromInt(dst))[0..len], byte);
                },
                .stack_addr => {
                    const base = @intFromPtr(&stack_buf) + slot_offs[inst.data.slot_off.slot.index()] + inst.data.slot_off.off;
                    vals[iid.index()] = base;
                },
                .ptr_to_int, .int_to_ptr => {
                    vals[iid.index()] = maskBits(vals[inst.data.un.a.index()], inst.ty.bitSize(func.target));
                },
                .int_to_float_s => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const src_bits = src_ty.bitSize(func.target);
                    const s: i64 = sextBits(vals[inst.data.un.a.index()], src_bits);
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => @as(u32, @bitCast(@as(f32, @floatFromInt(s)))),
                        .f64 => @bitCast(@as(f64, @floatFromInt(s))),
                        else => unreachable,
                    };
                },
                .int_to_float_u => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const src_bits = src_ty.bitSize(func.target);
                    const u: u64 = maskBits(vals[inst.data.un.a.index()], src_bits);
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => @as(u32, @bitCast(@as(f32, @floatFromInt(u)))),
                        .f64 => @bitCast(@as(f64, @floatFromInt(u))),
                        else => unreachable,
                    };
                },
                .f16_to_f32 => {
                    const h_bits: u16 = @truncate(vals[inst.data.un.a.index()]);
                    const h: f16 = @bitCast(h_bits);
                    vals[iid.index()] = @as(u32, @bitCast(@as(f32, @floatCast(h))));
                },
                .f32_to_f16 => {
                    const f_bits: u32 = @truncate(vals[inst.data.un.a.index()]);
                    const f: f32 = @bitCast(f_bits);
                    vals[iid.index()] = @as(u16, @bitCast(@as(f16, @floatCast(f))));
                },
                .float_to_f16 => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const h: f16 = switch (src_ty) {
                        .f32 => @floatCast(@as(f32, @bitCast(@as(u32, @truncate(vals[inst.data.un.a.index()]))))),
                        .f64 => @floatCast(@as(f64, @bitCast(vals[inst.data.un.a.index()]))),
                        else => unreachable,
                    };
                    vals[iid.index()] = @as(u16, @bitCast(h));
                },
                .prefetch, .compiler_barrier, .asm_barrier => {},
                .a64_crc32, .vdot, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_subgroup, .gpu_pack_f16x2, .gpu_pk_fma_f16, .gpu_mma, .gpu_mma_extract, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_ldmatrix_extract, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .trap, .unreach => return .trapped,
                else => unreachable,
            }
        }
    }
    return .out_of_fuel;
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "eval: narrow shifts mask count by & 31 (x86_64 semantics) and reject i1 shifts" {
    const gpa = testing.allocator;

    // i32 shl by 32 must wrap count to 0 (0x1234_5678 << (32 & 31) == 0x1234_5678).
    {
        var f = Func.init("shl32", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const r = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = 0x1234_5678 }, evalSsaFunc(&f, &.{ 0x1234_5678, 32 }));
        try testing.expectEqual(EvalResult{ .ok = 0x2468_ACF0 }, evalSsaFunc(&f, &.{ 0x1234_5678, 33 }));
    }

    // i8 shr_u by 33 must shift by (33 & 31) == 1 (0x80 >> 1 == 0x40), NOT 33 -> 0.
    {
        var f = Func.init("shru8", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i8);
        const b = try f.addBlockParam(gpa, bb0, .i8);
        const r = try f.appendInst(gpa, bb0, .shr_u, .i8, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = 0x40 }, evalSsaFunc(&f, &.{ 0x80, 33 }));
    }

    // i1 shift must trap (unsupported by x86_64 backend).
    {
        var f = Func.init("shl1", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i1);
        const b = try f.addBlockParam(gpa, bb0, .i1);
        const r = try f.appendInst(gpa, bb0, .shl, .i1, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&f, &.{ 1, 0 }));
    }
}

test "eval: mul_hi_u computes width-accurate high product for i8, i16, i32, i64" {
    const gpa = testing.allocator;

    // i8: 0xFF * 0xFF = 0xFE01 -> hi8 = 0xFE
    {
        var f = Func.init("mulhi8", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i8);
        const b = try f.addBlockParam(gpa, bb0, .i8);
        const r = try f.appendInst(gpa, bb0, .mul_hi_u, .i8, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = 0xFE }, evalSsaFunc(&f, &.{ 0xFF, 0xFF }));
    }

    // i32: 0x8000_0000 * 2 = 0x1_0000_0000 -> hi32 = 1
    {
        var f = Func.init("mulhi32", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const r = try f.appendInst(gpa, bb0, .mul_hi_u, .i32, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = 1 }, evalSsaFunc(&f, &.{ 0x8000_0000, 2 }));
    }
}

test "eval: roundTiesToEven, fneg/fabs NaN sign bits, float_to_int traps, and overlapping memmove" {
    const gpa = testing.allocator;

    // 1. roundTiesToEven ties-to-even + -0.0 preservation.
    try testing.expectEqual(@as(u64, 0x0000_0000_0000_0000), @as(u64, @bitCast(roundTiesToEven(f64, 0.5))));
    try testing.expectEqual(@as(u64, @bitCast(@as(f64, 2.0))), @as(u64, @bitCast(roundTiesToEven(f64, 1.5))));
    try testing.expectEqual(@as(u64, @bitCast(@as(f64, 2.0))), @as(u64, @bitCast(roundTiesToEven(f64, 2.5))));
    try testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), @as(u64, @bitCast(roundTiesToEven(f64, -0.5))));
    try testing.expectEqual(@as(u64, @bitCast(@as(f64, -2.0))), @as(u64, @bitCast(roundTiesToEven(f64, -1.5))));
    try testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(roundTiesToEven(f32, -0.25))));

    // 2. fneg and fabs preserve exact NaN payload while toggling/clearing only the sign bit.
    {
        var f = Func.init("fneg_fabs", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f32);
        const n = try f.appendInst(gpa, bb0, .fneg, .f32, .{ .un = .{ .a = x } });
        const bits = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = n } });
        _ = try f.addRet(gpa, bb0, &.{bits});
        try testing.expectEqual(EvalResult{ .ok = 0xffc0_1234 }, evalSsaFunc(&f, &.{0x7fc0_1234}));
        try testing.expectEqual(EvalResult{ .ok = 0x8000_0000 }, evalSsaFunc(&f, &.{0x0000_0000}));
    }

    // 3. Multi-slot stack layout keeps slots larger than 16B strictly disjoint + memmove overlap.
    {
        var f = Func.init("slot_memmove", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const s0 = try f.addSlot(gpa, .{ .size = 64, .alignment = 8 });
        const s1 = try f.addSlot(gpa, .{ .size = 64, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
        const p1 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s1, .off = 0 } });
        const v0 = try f.addIconst(gpa, bb0, .i64, 0x1122_3344_5566_7788);
        const v1 = try f.addIconst(gpa, bb0, .i64, 0x99AA_BBCC_DDEE_FF00);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p0, .val = v0, .off = 24, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p1, .val = v1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        // Overlapping backward memmove within s0: [24..32) -> [26..34)
        const c24 = try f.addIconst(gpa, bb0, .i64, 24);
        const c26 = try f.addIconst(gpa, bb0, .i64, 26);
        const c8 = try f.addIconst(gpa, bb0, .i64, 8);
        const src = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p0, .b = c24 } });
        const dst = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p0, .b = c26 } });
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = c8, .flags = ir.MemFlags.fromAlign(1) } });
        const ld0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p0, .off = 26, .flags = ir.MemFlags.fromAlign(1) } });
        const ld1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld0, .b = ld1 } });
        _ = try f.addRet(gpa, bb0, &.{out});
        try testing.expectEqual(EvalResult{ .ok = 0x1122_3344_5566_7788 ^ 0x99AA_BBCC_DDEE_FF00 }, evalSsaFunc(&f, &.{}));
    }

    // 4. 32-byte aligned stack slot after a 1-byte slot receives a true 32-byte aligned address.
    {
        var f = Func.init("slot_align32", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        _ = try f.addSlot(gpa, .{ .size = 1, .alignment = 1 });
        const s32 = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
        const bb0 = try f.addBlock(gpa);
        const p32 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s32, .off = 0 } });
        const addr = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p32 } });
        const c31 = try f.addIconst(gpa, bb0, .i64, 31);
        const rem = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = addr, .b = c31 } });
        _ = try f.addRet(gpa, bb0, &.{rem});
        try testing.expectEqual(EvalResult{ .ok = 0 }, evalSsaFunc(&f, &.{}));
    }

    // 5. float_to_int_s / float_to_int_u exact boundaries and out-of-range / NaN / ±Inf traps.
    {
        // f64 -> i64
        var fs64 = Func.init("f2i_s64", .{});
        defer fs64.deinit(gpa);
        try fs64.addRetType(gpa, .i64);
        const bb0 = try fs64.addBlock(gpa);
        const x = try fs64.addBlockParam(gpa, bb0, .f64);
        const r = try fs64.appendInst(gpa, bb0, .float_to_int_s, .i64, .{ .un = .{ .a = x } });
        _ = try fs64.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = @bitCast(@as(i64, std.math.minInt(i64))) }, evalSsaFunc(&fs64, &.{@bitCast(@as(f64, -9223372036854775808.0))}));
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fs64, &.{@bitCast(@as(f64, 9223372036854775808.0))})); // +2^63 overflows i64
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fs64, &.{@bitCast(@as(f64, -9223372036854777856.0))})); // -2^63 - 2048
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fs64, &.{0x7ff8_0000_0000_0000})); // qNaN
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fs64, &.{0x7ff0_0000_0000_0000})); // +Inf
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fs64, &.{0xfff0_0000_0000_0000})); // -Inf

        // f64 -> i8
        var fs8 = Func.init("f2i_s8", .{});
        defer fs8.deinit(gpa);
        try fs8.addRetType(gpa, .i8);
        const b8 = try fs8.addBlock(gpa);
        const x8 = try fs8.addBlockParam(gpa, b8, .f64);
        const r8 = try fs8.appendInst(gpa, b8, .float_to_int_s, .i8, .{ .un = .{ .a = x8 } });
        _ = try fs8.addRet(gpa, b8, &.{r8});
        try testing.expectEqual(EvalResult{ .ok = 127 }, evalSsaFunc(&fs8, &.{@bitCast(@as(f64, 127.9))}));
        try testing.expectEqual(EvalResult{ .ok = 0x80 }, evalSsaFunc(&fs8, &.{@bitCast(@as(f64, -128.9))}));
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fs8, &.{@bitCast(@as(f64, 128.0))}));
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fs8, &.{@bitCast(@as(f64, -129.0))}));
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fs8, &.{0x7ff8_0000_0000_0000}));

        // f64 -> u64
        var fu64 = Func.init("f2i_u64", .{});
        defer fu64.deinit(gpa);
        try fu64.addRetType(gpa, .i64);
        const bu = try fu64.addBlock(gpa);
        const xu = try fu64.addBlockParam(gpa, bu, .f64);
        const ru = try fu64.appendInst(gpa, bu, .float_to_int_u, .i64, .{ .un = .{ .a = xu } });
        _ = try fu64.addRet(gpa, bu, &.{ru});
        try testing.expectEqual(EvalResult{ .ok = 0 }, evalSsaFunc(&fu64, &.{0x8000_0000_0000_0000})); // -0.0
        try testing.expectEqual(EvalResult{ .ok = @as(u64, 1) << 63 }, evalSsaFunc(&fu64, &.{@bitCast(@as(f64, 9223372036854775808.0))}));
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fu64, &.{@bitCast(@as(f64, -1.0))}));
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fu64, &.{@bitCast(@as(f64, 18446744073709551616.0))})); // 2^64
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fu64, &.{0x7ff8_0000_0000_0000})); // qNaN
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&fu64, &.{0x7ff0_0000_0000_0000})); // +Inf
    }
}
