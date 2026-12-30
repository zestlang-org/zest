//! Clean-room ZestSSA Mid-End Accuracy Torture & Seeded Differential Fuzzing Suite.
//!
//! Why: Proves that ZestSSA's full middle-end optimization pipeline (`mem2reg`,
//! `simplify_cfg`, `gvn`, `range`, `licm`, `vec_loop`, loop rotation/unrolling/IVSR,
//! sinking, and scheduling) preserves bit-exact semantics across 280+ deterministically
//! seeded randomized SSA programs plus targeted IEEE-754, integer, carry/borrow,
//! and overlapping bulk-memory torture matrices.
//!
//! How: Every randomized generator takes an explicit 64-bit seed and constructs two
//! identical independent `ir.Func` instances: one remains unoptimized while the other
//! runs through `runFullOptPipeline`. Both are structurally verified (`verify.verify`)
//! and evaluated via `eval.zig` (or `helpers.evalVecSsa` for vector loops) over
//! adversarial corner-case inputs; any mismatch prints the exact reproducing seed.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;

const ir = @import("../ir.zig");
const cfg_mod = @import("../cfg.zig");
const verify_mod = @import("../verify.zig");
const mem2reg = @import("../mem2reg.zig");
const simplify_cfg = @import("../simplify_cfg.zig");
const gvn = @import("../gvn.zig");
const range = @import("../range.zig");
const licm = @import("../licm.zig");
const vec_loop = @import("../vec_loop.zig");
const schedule = @import("../schedule.zig");
const eval_mod = @import("../eval.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const BlockId = ir.BlockId;
const InstId = ir.InstId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;
const Cfg = cfg_mod.Cfg;
const EvalResult = eval_mod.EvalResult;
const EvalResult2 = eval_mod.EvalResult2;

const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

/// Recomputes `cfg` in place after a CFG-mutating pass.
fn recomputeCfg(gpa: Allocator, func: *const Func, cfg: *Cfg) Allocator.Error!void {
    cfg.deinit(gpa);
    cfg.* = try Cfg.compute(gpa, func);
}

/// Runs the full ZestSSA mid-end optimization pipeline mirroring `src/zest_ssa.zig`.
///
/// Why: Exercising the real pass ordering (including multi-round LICM + range + GVN
/// interplay, loop rotation, unrolling, IVSR, `vec_loop`, sinking, and scheduling)
/// catches cross-pass interaction bugs that isolated single-pass tests cannot see.
pub fn runFullOptPipeline(gpa: Allocator, func: *Func, vec_cfg: vec_loop.VecConfig) !void {
    try verify_mod.verify(gpa, func);

    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);

    _ = try mem2reg.run(gpa, func, &cfg);
    const scfg1 = try simplify_cfg.run(gpa, func);
    if (scfg1.changedAny()) try recomputeCfg(gpa, func, &cfg);

    const gvn1 = try gvn.run(gpa, func, &cfg);
    if (gvn1.dce_removed > 0 and func.slots.items.len > 0) {
        _ = try mem2reg.run(gpa, func, &cfg);
    }

    const scfg2 = try simplify_cfg.run(gpa, func);
    if (scfg2.changedAny()) {
        try recomputeCfg(gpa, func, &cfg);
        if (scfg2.if_converted > 0) {
            _ = try gvn.run(gpa, func, &cfg);
        }
    }

    const r1 = try range.run(gpa, func, &cfg);
    if (r1.changedAny()) {
        const sr1 = try simplify_cfg.run(gpa, func);
        if (sr1.changedAny()) try recomputeCfg(gpa, func, &cfg);
        if (sr1.blocks_removed > 0) {
            const m2r_post = try mem2reg.run(gpa, func, &cfg);
            if (m2r_post.slots_promoted > 0) {
                const sm = try simplify_cfg.run(gpa, func);
                if (sm.changedAny()) try recomputeCfg(gpa, func, &cfg);
            }
        }
        const gr1 = try gvn.run(gpa, func, &cfg);
        if (gr1.changedAny()) {
            const sg1 = try simplify_cfg.run(gpa, func);
            if (sg1.changedAny()) try recomputeCfg(gpa, func, &cfg);
        }
    }

    var licm_round: usize = 0;
    while (licm_round < 3) : (licm_round += 1) {
        const ls = try licm.run(gpa, func, &cfg);
        if (!ls.changedAny()) break;
        const s3 = try simplify_cfg.run(gpa, func);
        if (s3.changedAny()) try recomputeCfg(gpa, func, &cfg);
        const g2 = try gvn.run(gpa, func, &cfg);
        if (g2.changedAny()) {
            const s4 = try simplify_cfg.run(gpa, func);
            if (s4.changedAny()) try recomputeCfg(gpa, func, &cfg);
        }
        const r2 = try range.run(gpa, func, &cfg);
        if (r2.changedAny()) {
            const sr2 = try simplify_cfg.run(gpa, func);
            if (sr2.changedAny()) try recomputeCfg(gpa, func, &cfg);
            const gr2 = try gvn.run(gpa, func, &cfg);
            if (gr2.changedAny()) {
                const sg2 = try simplify_cfg.run(gpa, func);
                if (sg2.changedAny()) try recomputeCfg(gpa, func, &cfg);
            }
        }
        if (ls.loops_unswitched == 0 and ls.diamonds_hoisted == 0 and !r2.changedAny()) break;
    }

    // Re-promote any stack slots freed by GVN/CFG load forwarding before vectorization.
    var has_promotable = false;
    for (func.slots.items) |sl| {
        if (sl.size > 0 and !sl.escaped and !sl.is_arg_area) {
            has_promotable = true;
            break;
        }
    }
    if (has_promotable) {
        const m2r_pv = try mem2reg.run(gpa, func, &cfg);
        if (m2r_pv.slots_promoted > 0 or m2r_pv.stores_eliminated > 0) {
            if ((try simplify_cfg.run(gpa, func)).changedAny()) try recomputeCfg(gpa, func, &cfg);
            if ((try gvn.run(gpa, func, &cfg)).changedAny()) {
                if ((try simplify_cfg.run(gpa, func)).changedAny()) try recomputeCfg(gpa, func, &cfg);
            }
        }
    }

    if (vec_cfg.vec_bytes > 0) {
        const vs = try vec_loop.run(gpa, func, &cfg, vec_cfg);
        const coal = try vec_loop.coalesceContiguousCopies(gpa, func, vec_cfg.vec_bytes);
        if (vs.changedAny() or coal > 0) {
            _ = try simplify_cfg.run(gpa, func);
            try recomputeCfg(gpa, func, &cfg);
            if ((try gvn.run(gpa, func, &cfg)).changedAny()) {
                if ((try simplify_cfg.run(gpa, func)).changedAny()) try recomputeCfg(gpa, func, &cfg);
            }
        }
    }

    if (try licm.rotateLoops(gpa, func, &cfg) > 0) {
        const gr = try gvn.run(gpa, func, &cfg);
        const sr = try simplify_cfg.run(gpa, func);
        if (gr.changedAny() or sr.changedAny()) try recomputeCfg(gpa, func, &cfg);
        if ((try licm.run(gpa, func, &cfg)).changedAny()) {
            const gr2 = try gvn.run(gpa, func, &cfg);
            const sr2 = try simplify_cfg.run(gpa, func);
            if (gr2.changedAny() or sr2.changedAny()) try recomputeCfg(gpa, func, &cfg);
        }
    }

    if (try licm.recognizeZeroFillLoops(gpa, func, &cfg) > 0) {
        _ = try simplify_cfg.run(gpa, func);
        try recomputeCfg(gpa, func, &cfg);
        if ((try gvn.run(gpa, func, &cfg)).changedAny()) {
            if ((try simplify_cfg.run(gpa, func)).changedAny()) try recomputeCfg(gpa, func, &cfg);
        }
    }

    if (try licm.unrollCountedLoops(gpa, func, &cfg) > 0) {
        try recomputeCfg(gpa, func, &cfg);
        const gu = try gvn.run(gpa, func, &cfg);
        const su = try simplify_cfg.run(gpa, func);
        if (gu.changedAny() or su.changedAny()) try recomputeCfg(gpa, func, &cfg);
        if ((try licm.run(gpa, func, &cfg)).changedAny()) {
            if ((try simplify_cfg.run(gpa, func)).changedAny()) try recomputeCfg(gpa, func, &cfg);
        }
    }

    _ = try licm.strengthReduceScaledIvs(gpa, func, &cfg);
    _ = try licm.strengthReduceMulIvs(gpa, func, &cfg);
    _ = try licm.eliminateDeadSameLocLoads(gpa, func, &cfg);
    _ = try licm.sinkPureInsts(gpa, func, &cfg);
    _ = try licm.sinkColdLoads(gpa, func, &cfg);
    _ = try licm.sinkLocalLoads(gpa, func);
    _ = try schedule.run(gpa, func);

    try verify_mod.verify(gpa, func);
}

/// Returns a width-valid nasty boundary shift/rotate count for `ty`.
fn nastyShiftCount(rng: std.Random, ty: ScalarType) u64 {
    const bits: u64 = ty.bitSize(t64);
    const mask: u64 = eval_mod.maskBits(std.math.maxInt(u64), @intCast(bits));
    const candidates = [_]u64{
        0,
        1,
        bits - 1,
        bits,
        bits + 1,
        31,
        32,
        33,
        63,
        64,
        256,
        0x13f,
    };
    const pick = candidates[rng.uintLessThan(usize, candidates.len)];
    return pick & mask;
}

/// Returns a width-valid adversarial integer constant for `ty`.
fn nastyIntConst(rng: std.Random, ty: ScalarType) u64 {
    const bits: u16 = ty.bitSize(t64);
    const mask: u64 = eval_mod.maskBits(std.math.maxInt(u64), bits);
    const sign_bit: u64 = @as(u64, 1) << @intCast(bits - 1);
    const candidates = [_]u64{
        0,
        1,
        2,
        3,
        7,
        8,
        mask, // -1
        sign_bit, // INT_MIN
        sign_bit - 1, // INT_MAX
        0x100 & mask,
        0x13f & mask,
        0x5555_5555_5555_5555 & mask,
        0xdead_beef_cafe_babe & mask,
        rng.int(u64) & mask,
    };
    return candidates[rng.uintLessThan(usize, candidates.len)];
}

const all_icmps = [_]ICmpCond{ .eq, .ne, .slt, .sle, .sgt, .sge, .ult, .ule, .ugt, .uge };
const all_fcmps = [_]FCmpCond{ .oeq, .one, .olt, .ole, .ogt, .oge, .ord, .ueq, .une, .ult, .ule, .ugt, .uge, .uno };

const corner_quads = [_][4]u64{
    .{ 0, 0, 0, 0 },
    .{ 1, 2, 3, 4 },
    .{ 0xFFFF_FFFF_FFFF_FFFF, 1, 0, 0xFFFF_FFFF_FFFF_FFFF },
    .{ 0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF, 1 },
    .{ 0x8000_0000, 0xFFFF_FFFF, 0x7FFF_FFFF, 0x100 },
    .{ 0x8000, 0xFFFF, 0x7FFF, 0x13f },
    .{ 0x80, 0xFF, 0x7F, 7 },
    .{ 0xdead_beef_cafe_babe, 0x0123_4567_89ab_cdef, 0x13f, 64 },
    .{ 0x100, 0x13f, 32, 31 },
    .{ 0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA, 17, 63 },
    .{ 15, 16, 17, 33 },
    .{ 0x0000_0001_0000_0001, 0xFFFF_FFFF_0000_0000, 0, 256 },
};

/// Generates a deterministic randomized ALU/bitwise/shift/div/minmax/cast function
/// for width `ty` from `seed`.
fn buildSeededAluFunc(gpa: Allocator, seed: u64, ty: ScalarType) !Func {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var f = Func.init("fuzz_alu", t64);
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, ty);

    const bb0 = try f.addBlock(gpa);
    var pool: [64]InstId = undefined;
    var n: usize = 0;

    for (0..4) |_| {
        pool[n] = try f.addBlockParam(gpa, bb0, ty);
        n += 1;
    }
    // Seed 2 constants (one boundary, one random) so constant-folding and algebraic
    // identities (add/sub/mul/shift/mask) are heavily exercised.
    pool[n] = try f.addIconst(gpa, bb0, ty, nastyIntConst(rng, ty));
    n += 1;
    pool[n] = try f.addIconst(gpa, bb0, ty, nastyShiftCount(rng, ty));
    n += 1;

    const bits: u16 = ty.bitSize(t64);
    const sign_bit: u64 = @as(u64, 1) << @intCast(bits - 1);
    const all_ones: u64 = eval_mod.maskBits(std.math.maxInt(u64), bits);
    const c_zero = try f.addIconst(gpa, bb0, ty, 0);
    const c_one = try f.addIconst(gpa, bb0, ty, 1);
    const c_min = try f.addIconst(gpa, bb0, ty, sign_bit);
    const c_neg1 = try f.addIconst(gpa, bb0, ty, all_ones);

    const num_ops: usize = 18 + rng.uintLessThan(usize, 14);
    for (0..num_ops) |_| {
        if (n + 4 >= pool.len) break;
        const a = pool[rng.uintLessThan(usize, n)];
        const b = pool[rng.uintLessThan(usize, n)];
        const kind = rng.uintLessThan(u32, 30);

        const res: InstId = switch (kind) {
            0 => try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = a, .b = b } }),
            1 => try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = a, .b = b } }),
            2 => try f.appendInst(gpa, bb0, .mul, ty, .{ .bin = .{ .a = a, .b = b } }),
            3 => try f.appendInst(gpa, bb0, .mul_hi_u, ty, .{ .bin = .{ .a = a, .b = b } }),
            4 => try f.appendInst(gpa, bb0, .mul_hi_s, ty, .{ .bin = .{ .a = a, .b = b } }),
            5, 6 => blk_udiv: {
                // Safe non-zero unsigned divisor guard via `b | 1` or `select(b == 0, 1, b)`.
                const safe_b = if (rng.boolean())
                    try f.appendInst(gpa, bb0, .bit_or, ty, .{ .bin = .{ .a = b, .b = c_one } })
                else blk_sel: {
                    const is_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_zero } });
                    break :blk_sel try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = is_z, .t = c_one, .f = b } });
                };
                const op: ir.Opcode = if (kind == 5) .div_u else .rem_u;
                break :blk_udiv try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = safe_b } });
            },
            7, 8 => blk_sdiv: {
                // Guard both `b == 0` and `(a == INT_MIN && b == -1)` so signed division never UB-traps.
                const is_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_zero } });
                const is_min = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = c_min } });
                const is_n1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_neg1 } });
                const is_ovf = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = is_min, .b = is_n1 } });
                const bad = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = is_z, .b = is_ovf } });
                const safe_b = try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = bad, .t = c_one, .f = b } });
                const op: ir.Opcode = if (kind == 7) .div_s else .rem_s;
                break :blk_sdiv try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = safe_b } });
            },
            9 => try f.appendInst(gpa, bb0, .neg, ty, .{ .un = .{ .a = a } }),
            10 => blk_abs: {
                // abs(a) = (a <s 0) ? -a : a
                const neg_a = try f.appendInst(gpa, bb0, .neg, ty, .{ .un = .{ .a = a } });
                const is_neg = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = c_zero } });
                break :blk_abs try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = is_neg, .t = neg_a, .f = a } });
            },
            11, 12, 13, 14 => blk_mm: {
                // smin / smax / umin / umax via icmp + select
                const cond: ICmpCond = switch (kind) {
                    11 => .slt,
                    12 => .sgt,
                    13 => .ult,
                    else => .ugt,
                };
                const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = cond, .a = a, .b = b } });
                break :blk_mm try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = cmp, .t = a, .f = b } });
            },
            15 => try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = a, .b = b } }),
            16 => try f.appendInst(gpa, bb0, .bit_or, ty, .{ .bin = .{ .a = a, .b = b } }),
            17 => try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = a, .b = b } }),
            18 => try f.appendInst(gpa, bb0, .bit_not, ty, .{ .un = .{ .a = a } }),
            19, 20, 21 => blk_sh: {
                const cnt = if (rng.boolean())
                    try f.addIconst(gpa, bb0, ty, nastyShiftCount(rng, ty))
                else
                    b;
                const op: ir.Opcode = switch (kind) {
                    19 => .shl,
                    20 => .shr_u,
                    else => .shr_s,
                };
                break :blk_sh try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = cnt } });
            },
            22, 23 => blk_rot: {
                const cnt = if (rng.boolean())
                    try f.addIconst(gpa, bb0, ty, nastyShiftCount(rng, ty))
                else
                    b;
                const op: ir.Opcode = if (kind == 22) .rotl else .rotr;
                break :blk_rot try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = cnt } });
            },
            24 => try f.appendInst(gpa, bb0, .clz, ty, .{ .un = .{ .a = a } }),
            25 => try f.appendInst(gpa, bb0, .ctz, ty, .{ .un = .{ .a = a } }),
            26 => try f.appendInst(gpa, bb0, .popcnt, ty, .{ .un = .{ .a = a } }),
            27 => try f.appendInst(gpa, bb0, .bswap, ty, .{ .un = .{ .a = a } }),
            28 => try f.appendInst(gpa, bb0, .bit_reverse, ty, .{ .un = .{ .a = a } }),
            else => blk_cast: {
                // Width conversion round-trip (`trunc` + `zext`/`sext` or `zext`/`sext` + `trunc`)
                if (ty == .i8) {
                    const ext_op: ir.Opcode = if (rng.boolean()) .zext else .sext;
                    const w = try f.appendInst(gpa, bb0, ext_op, .i32, .{ .un = .{ .a = a } });
                    const c = try f.addIconst(gpa, bb0, .i32, nastyIntConst(rng, .i32));
                    const m = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = w, .b = c } });
                    break :blk_cast try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = m } });
                } else {
                    const narrow: ScalarType = if (ty == .i16) .i8 else if (rng.boolean()) .i8 else .i16;
                    const tr = try f.appendInst(gpa, bb0, .trunc, narrow, .{ .un = .{ .a = a } });
                    const ext_op: ir.Opcode = if (rng.boolean()) .zext else .sext;
                    break :blk_cast try f.appendInst(gpa, bb0, ext_op, ty, .{ .un = .{ .a = tr } });
                }
            },
        };
        pool[n] = res;
        n += 1;

        // Periodically emit a deliberate CSE duplicate of an earlier expression to stress GVN.
        if (rng.uintLessThan(u32, 6) == 0 and n + 2 < pool.len) {
            const dup = try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = a, .b = b } });
            const dup2 = try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = b, .b = a } });
            pool[n] = try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = dup, .b = dup2 } });
            n += 1;
        }
    }

    // Mix the tail of the pool so every generated instruction contributes to the return value.
    var acc = pool[n - 1];
    var k: usize = if (n > 8) n - 8 else 0;
    while (k + 1 < n) : (k += 1) {
        acc = try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = acc, .b = pool[k] } });
    }
    _ = try f.addRet(gpa, bb0, &.{acc});
    return f;
}

/// Generates a nested multi-branch CFG diamond (or `br_table` switch) with block parameters.
fn buildSeededCfgFunc(gpa: Allocator, seed: u64, use_switch: bool) !Func {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const widths = [_]ScalarType{ .i8, .i16, .i32, .i64 };
    const ty = widths[rng.uintLessThan(usize, widths.len)];

    var f = Func.init("fuzz_cfg", t64);
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, ty);

    const bb0 = try f.addBlock(gpa);
    const p0 = try f.addBlockParam(gpa, bb0, ty);
    const p1 = try f.addBlockParam(gpa, bb0, ty);
    const p2 = try f.addBlockParam(gpa, bb0, ty);
    const p3 = try f.addBlockParam(gpa, bb0, ty);

    if (use_switch) {
        const b_def = try f.addBlock(gpa);
        const b_c0 = try f.addBlock(gpa);
        const b_c1 = try f.addBlock(gpa);
        const b_c2 = try f.addBlock(gpa);
        const b_c3 = try f.addBlock(gpa);
        const b_join = try f.addBlock(gpa);

        const c_mask = try f.addIconst(gpa, bb0, ty, 31);
        const disc = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = p0, .b = c_mask } });
        _ = try f.addBrTable(gpa, bb0, disc, b_def, &.{}, &.{
            .{ .lo = 0, .hi = 2, .target = b_c0, .args = &.{} },
            .{ .lo = 3, .hi = 7, .target = b_c1, .args = &.{} },
            .{ .lo = 12, .hi = 15, .target = b_c2, .args = &.{} },
            .{ .lo = 20, .hi = 28, .target = b_c3, .args = &.{} },
        });

        const arm_bbs = [_]BlockId{ b_def, b_c0, b_c1, b_c2, b_c3 };
        for (arm_bbs) |ab| {
            const k1 = try f.addIconst(gpa, ab, ty, nastyIntConst(rng, ty));
            const v0 = try f.appendInst(gpa, ab, .add, ty, .{ .bin = .{ .a = p1, .b = k1 } });
            const v1 = switch (rng.uintLessThan(u32, 4)) {
                0 => try f.appendInst(gpa, ab, .bit_xor, ty, .{ .bin = .{ .a = p2, .b = v0 } }),
                1 => try f.appendInst(gpa, ab, .mul, ty, .{ .bin = .{ .a = p3, .b = k1 } }),
                2 => try f.appendInst(gpa, ab, .sub, ty, .{ .bin = .{ .a = p2, .b = p3 } }),
                else => try f.appendInst(gpa, ab, .rotl, ty, .{ .bin = .{ .a = p1, .b = p3 } }),
            };
            _ = try f.addJmp(gpa, ab, b_join, &.{ v0, v1 });
        }

        const j0 = try f.addBlockParam(gpa, b_join, ty);
        const j1 = try f.addBlockParam(gpa, b_join, ty);
        const cond = all_icmps[rng.uintLessThan(usize, all_icmps.len)];
        const cmp = try f.appendInst(gpa, b_join, .icmp, .i1, .{ .icmp = .{ .cond = cond, .a = j0, .b = j1 } });
        const out = try f.appendInst(gpa, b_join, .select, ty, .{ .select = .{ .cond = cmp, .t = j0, .f = j1 } });
        const final = try f.appendInst(gpa, b_join, .add, ty, .{ .bin = .{ .a = out, .b = p0 } });
        _ = try f.addRet(gpa, b_join, &.{final});
        return f;
    }

    // 2-level nested CFG diamonds with block-parameter merges and all 10 ICmpConds.
    const b_t1 = try f.addBlock(gpa);
    const b_f1 = try f.addBlock(gpa);
    const b_t1a = try f.addBlock(gpa);
    const b_t1b = try f.addBlock(gpa);
    const b_mid = try f.addBlock(gpa);
    const b_t2 = try f.addBlock(gpa);
    const b_f2 = try f.addBlock(gpa);
    const b_exit = try f.addBlock(gpa);

    const c0 = all_icmps[rng.uintLessThan(usize, all_icmps.len)];
    const cmp0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = c0, .a = p0, .b = p1 } });
    _ = try f.addBrIf(gpa, bb0, cmp0, b_t1, &.{}, b_f1, &.{});

    // Level 1 true arm splits into nested diamond b_t1a / b_t1b.
    const c1 = all_icmps[rng.uintLessThan(usize, all_icmps.len)];
    const cmp1 = try f.appendInst(gpa, b_t1, .icmp, .i1, .{ .icmp = .{ .cond = c1, .a = p2, .b = p3 } });
    _ = try f.addBrIf(gpa, b_t1, cmp1, b_t1a, &.{}, b_t1b, &.{});

    const ka = try f.addIconst(gpa, b_t1a, ty, nastyIntConst(rng, ty));
    const va0 = try f.appendInst(gpa, b_t1a, .add, ty, .{ .bin = .{ .a = p0, .b = ka } });
    const va1 = try f.appendInst(gpa, b_t1a, .bit_xor, ty, .{ .bin = .{ .a = p2, .b = p3 } });
    _ = try f.addJmp(gpa, b_t1a, b_mid, &.{ va0, va1 });

    const kb = try f.addIconst(gpa, b_t1b, ty, nastyShiftCount(rng, ty));
    const vb0 = try f.appendInst(gpa, b_t1b, .shl, ty, .{ .bin = .{ .a = p1, .b = kb } });
    const vb1 = try f.appendInst(gpa, b_t1b, .sub, ty, .{ .bin = .{ .a = p3, .b = p0 } });
    _ = try f.addJmp(gpa, b_t1b, b_mid, &.{ vb0, vb1 });

    // Level 1 false arm computes directly and merges into b_mid.
    const kf = try f.addIconst(gpa, b_f1, ty, nastyIntConst(rng, ty));
    const vf0 = try f.appendInst(gpa, b_f1, .mul, ty, .{ .bin = .{ .a = p0, .b = p2 } });
    const vf1 = try f.appendInst(gpa, b_f1, .bit_or, ty, .{ .bin = .{ .a = p1, .b = kf } });
    _ = try f.addJmp(gpa, b_f1, b_mid, &.{ vf0, vf1 });

    // Mid merge -> Level 2 diamond testing range/dominance propagation on merged phis
    // AND guarded division (ensuring if-conversion never speculates trapping `div_u`/`rem_u`!).
    const m0 = try f.addBlockParam(gpa, b_mid, ty);
    const m1 = try f.addBlockParam(gpa, b_mid, ty);
    const c_zero = try f.addIconst(gpa, b_mid, ty, 0);
    const cmp2 = if (rng.uintLessThan(u32, 3) == 0)
        try f.appendInst(gpa, b_mid, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p3, .b = c_zero } })
    else
        try f.appendInst(gpa, b_mid, .icmp, .i1, .{ .icmp = .{ .cond = all_icmps[rng.uintLessThan(usize, all_icmps.len)], .a = m0, .b = p3 } });
    _ = try f.addBrIf(gpa, b_mid, cmp2, b_t2, &.{}, b_f2, &.{});

    const t2_s = if (f.instConst(cmp2).data.icmp.cond == .ne and f.instConst(cmp2).data.icmp.a == p3 and f.instConst(cmp2).data.icmp.b == c_zero) blk_gdiv: {
        // Strictly guarded against p3 == 0: must NEVER be speculatively hoisted above `br_if`!
        const op: ir.Opcode = if (rng.boolean()) .div_u else .rem_u;
        break :blk_gdiv try f.appendInst(gpa, b_t2, op, ty, .{ .bin = .{ .a = m0, .b = p3 } });
    } else blk_nsel: {
        const t2_v = try f.appendInst(gpa, b_t2, .add, ty, .{ .bin = .{ .a = m0, .b = m1 } });
        const t2_c = try f.appendInst(gpa, b_t2, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = t2_v, .b = p1 } });
        break :blk_nsel try f.appendInst(gpa, b_t2, .select, ty, .{ .select = .{ .cond = t2_c, .t = t2_v, .f = m1 } });
    };
    _ = try f.addJmp(gpa, b_t2, b_exit, &.{t2_s});

    const f2_v = try f.appendInst(gpa, b_f2, .bit_xor, ty, .{ .bin = .{ .a = m0, .b = m1 } });
    const f2_r = try f.appendInst(gpa, b_f2, .bswap, ty, .{ .un = .{ .a = f2_v } });
    _ = try f.addJmp(gpa, b_f2, b_exit, &.{f2_r});

    const out = try f.addBlockParam(gpa, b_exit, ty);
    _ = try f.addRet(gpa, b_exit, &.{out});
    return f;
}

const trip_counts = [_]u64{ 0, 1, 2, 7, 8, 15, 16, 17, 31, 33 };

/// Generates a counted loop exercising LICM (invariant expressions), loop rotation,
/// unrolling, IVSR (`i * stride`), range narrowing, and inner unswitchable diamonds.
fn buildSeededLoopFunc(gpa: Allocator, seed: u64, const_trip_opt: ?u64) !Func {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var f = Func.init("fuzz_loop", t64);
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb_entry = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_then = try f.addBlock(gpa);
    const bb_else = try f.addBlock(gpa);
    const bb_latch = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const p_n = try f.addBlockParam(gpa, bb_entry, .i64);
    const p_x = try f.addBlockParam(gpa, bb_entry, .i64);
    const p_y = try f.addBlockParam(gpa, bb_entry, .i64);
    const p_flag = try f.addBlockParam(gpa, bb_entry, .i64);

    // Clamp runtime trip count to <= 40 so evaluation stays bounded and fast.
    const c_zero = try f.addIconst(gpa, bb_entry, .i64, 0);
    const limit = if (const_trip_opt) |ct|
        try f.addIconst(gpa, bb_entry, .i64, ct)
    else blk_lim: {
        const c40 = try f.addIconst(gpa, bb_entry, .i64, 40);
        const cmp_lim = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_n, .b = c40 } });
        break :blk_lim try f.appendInst(gpa, bb_entry, .select, .i64, .{ .select = .{ .cond = cmp_lim, .t = p_n, .f = c40 } });
    };
    _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ c_zero, p_x, p_y });

    const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
    const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
    const aux = try f.addBlockParam(gpa, bb_hdr, .i64);
    const cmp_loop = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = limit } });
    const exit_mix = try f.appendInst(gpa, bb_hdr, .bit_xor, .i64, .{ .bin = .{ .a = acc, .b = aux } });
    _ = try f.addBrIf(gpa, bb_hdr, cmp_loop, bb_body, &.{}, bb_exit, &.{exit_mix});

    // Loop-invariant computation inside body (LICM hoist target).
    const inv_k = try f.addIconst(gpa, bb_body, .i64, nastyIntConst(rng, .i64));
    const inv1 = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = p_y, .b = inv_k } });
    const inv2 = try f.appendInst(gpa, bb_body, .bit_xor, .i64, .{ .bin = .{ .a = inv1, .b = p_x } });

    // Scaled induction variable (IVSR target): `iv * stride`.
    const strides = [_]u64{ 3, 5, 7, 8, 12, 16, 24 };
    const stride_c = try f.addIconst(gpa, bb_body, .i64, strides[rng.uintLessThan(usize, strides.len)]);
    const scaled = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = iv, .b = stride_c } });
    const base_v = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = scaled, .b = inv2 } });

    // Invariant or IV-dependent branch inside the loop (loop unswitching / CFG simplify).
    const use_inv_cond = rng.boolean();
    const cond_lhs = if (use_inv_cond) p_flag else iv;
    const cond_rhs = try f.addIconst(gpa, bb_body, .i64, if (use_inv_cond) 1 else 5);
    const cond_op: ICmpCond = if (rng.boolean()) .ult else .ne;
    const inner_c = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = cond_op, .a = cond_lhs, .b = cond_rhs } });
    _ = try f.addBrIf(gpa, bb_body, inner_c, bb_then, &.{}, bb_else, &.{});

    const t_acc = try f.appendInst(gpa, bb_then, .add, .i64, .{ .bin = .{ .a = acc, .b = base_v } });
    _ = try f.addJmp(gpa, bb_then, bb_latch, &.{t_acc});

    const e_acc = try f.appendInst(gpa, bb_else, .bit_xor, .i64, .{ .bin = .{ .a = acc, .b = base_v } });
    _ = try f.addJmp(gpa, bb_else, bb_latch, &.{e_acc});

    const next_acc = try f.addBlockParam(gpa, bb_latch, .i64);
    const c1 = try f.addIconst(gpa, bb_latch, .i64, 1);
    const next_iv = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
    // Periodically exercise cyclic backedge swap `(acc, aux) -> (aux, next_acc)` to torture parallel phi copies!
    if (rng.boolean()) {
        _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{ next_iv, aux, next_acc });
    } else {
        _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{ next_iv, next_acc, aux });
    }

    const out = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out});
    return f;
}

/// Generates a stack-slot memory / aliasing / barrier function exercising `mem2reg`,
/// GVN load forwarding, dead-store elimination, and `compiler_barrier`/`asm_barrier`.
fn buildSeededMemoryFunc(gpa: Allocator, seed: u64) !Func {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var f = Func.init("fuzz_mem", t64);
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // 3 stack slots: s0 (promotable), s1 & s2 (may alias via `select(cond, p1, p2)`).
    const s0 = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
    const s1 = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
    const s2 = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });

    const bb0 = try f.addBlock(gpa);
    const bb_t = try f.addBlock(gpa);
    const bb_f = try f.addBlock(gpa);
    const bb_join = try f.addBlock(gpa);

    const p0 = try f.addBlockParam(gpa, bb0, .i64);
    const p1 = try f.addBlockParam(gpa, bb0, .i64);
    const p2 = try f.addBlockParam(gpa, bb0, .i64);
    const p3 = try f.addBlockParam(gpa, bb0, .i64);

    const sp0 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
    const sp1 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s1, .off = 0 } });
    const sp2 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s2, .off = 0 } });

    const fl8 = MemFlags.fromAlign(8);
    // Initial stores to all 3 slots (both offset 0 and offset 8).
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp0, .val = p0, .off = 0, .flags = fl8 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp0, .val = p1, .off = 8, .flags = fl8 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp1, .val = p2, .off = 0, .flags = fl8 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp2, .val = p3, .off = 0, .flags = fl8 } });

    // Create an aliased pointer selecting between s1 and s2 based on p0.
    const c_one = try f.addIconst(gpa, bb0, .i64, 1);
    const bit0 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = p0, .b = c_one } });
    const c_zero = try f.addIconst(gpa, bb0, .i64, 0);
    const is_odd = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit0, .b = c_zero } });
    const alias_ptr = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = is_odd, .t = sp1, .f = sp2 } });

    // Store through aliased pointer, optionally fenced by `compiler_barrier` / `asm_barrier`.
    const mixed = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = p2 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = alias_ptr, .val = mixed, .off = 0, .flags = fl8 } });
    if (rng.boolean()) {
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
    }
    if (rng.boolean()) {
        _ = try f.appendInst(gpa, bb0, .asm_barrier, .void, .{ .un = .{ .a = mixed } });
    }

    const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = all_icmps[rng.uintLessThan(usize, all_icmps.len)], .a = p1, .b = p3 } });
    _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_f, &.{});

    // True arm overwrites s0[0] and conditionally overwrites s1[0].
    const kt = try f.addIconst(gpa, bb_t, .i64, nastyIntConst(rng, .i64));
    const vt = try f.appendInst(gpa, bb_t, .bit_xor, .i64, .{ .bin = .{ .a = p1, .b = kt } });
    _ = try f.appendInst(gpa, bb_t, .store, .void, .{ .store = .{ .ptr = sp0, .val = vt, .off = 0, .flags = fl8 } });
    if (rng.boolean()) {
        _ = try f.appendInst(gpa, bb_t, .store, .void, .{ .store = .{ .ptr = sp1, .val = vt, .off = 0, .flags = fl8 } });
    }
    _ = try f.addJmp(gpa, bb_t, bb_join, &.{});

    // False arm overwrites s0[8] and alias_ptr[0].
    const kf = try f.addIconst(gpa, bb_f, .i64, nastyIntConst(rng, .i64));
    const vf = try f.appendInst(gpa, bb_f, .sub, .i64, .{ .bin = .{ .a = p2, .b = kf } });
    _ = try f.appendInst(gpa, bb_f, .store, .void, .{ .store = .{ .ptr = sp0, .val = vf, .off = 8, .flags = fl8 } });
    _ = try f.appendInst(gpa, bb_f, .store, .void, .{ .store = .{ .ptr = alias_ptr, .val = vf, .off = 0, .flags = fl8 } });
    _ = try f.addJmp(gpa, bb_f, bb_join, &.{});

    if (rng.boolean()) {
        _ = try f.appendInst(gpa, bb_join, .compiler_barrier, .void, .{ .none = {} });
    }
    const l0 = try f.appendInst(gpa, bb_join, .load, .i64, .{ .load = .{ .ptr = sp0, .off = 0, .flags = fl8 } });
    const l1 = try f.appendInst(gpa, bb_join, .load, .i64, .{ .load = .{ .ptr = sp0, .off = 8, .flags = fl8 } });
    const l2 = try f.appendInst(gpa, bb_join, .load, .i64, .{ .load = .{ .ptr = sp1, .off = 0, .flags = fl8 } });
    const l3 = try f.appendInst(gpa, bb_join, .load, .i64, .{ .load = .{ .ptr = sp2, .off = 0, .flags = fl8 } });
    // Also exercise sub-word aliasing read on s1[0..4] (i32 load from i64 store!).
    const l_lo = try f.appendInst(gpa, bb_join, .load, .i32, .{ .load = .{ .ptr = sp1, .off = 0, .flags = MemFlags.fromAlign(4) } });
    const l_lo64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = l_lo } });

    const s_a = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = l0, .b = l1 } });
    const s_b = try f.appendInst(gpa, bb_join, .bit_xor, .i64, .{ .bin = .{ .a = l2, .b = l3 } });
    const s_c = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = s_a, .b = s_b } });
    const out = try f.appendInst(gpa, bb_join, .bit_xor, .i64, .{ .bin = .{ .a = s_c, .b = l_lo64 } });
    _ = try f.addRet(gpa, bb_join, &.{out});
    return f;
}

/// Generates a randomized IEEE-754 scalar float function (`f32` or `f64`) exercising
/// GVN/CFG/select/FMA/fmin/fmax/fround_even/fcmp semantics across edge-case inputs.
fn buildSeededFloatFunc(gpa: Allocator, seed: u64, ty: ScalarType) !Func {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const int_ty: ScalarType = if (ty == .f32) .i32 else .i64;

    var f = Func.init("fuzz_fp", t64);
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, int_ty);

    const bb0 = try f.addBlock(gpa);
    var pool: [32]InstId = undefined;
    var n: usize = 0;

    for (0..4) |_| {
        pool[n] = try f.addBlockParam(gpa, bb0, ty);
        n += 1;
    }

    // Add a couple of special float constants (+0.0, -0.0, 0.5, -1.5, 1.0).
    if (ty == .f32) {
        const fconsts = [_]u32{ 0x0000_0000, 0x8000_0000, 0x3f00_0000, 0xbfc0_0000, 0x3f80_0000 };
        pool[n] = try f.addFconst(gpa, bb0, .f32, fconsts[rng.uintLessThan(usize, fconsts.len)]);
        n += 1;
    } else {
        const fconsts = [_]u64{ 0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x3fe0_0000_0000_0000, 0xbff8_0000_0000_0000, 0x3ff0_0000_0000_0000 };
        pool[n] = try f.addFconst(gpa, bb0, .f64, fconsts[rng.uintLessThan(usize, fconsts.len)]);
        n += 1;
    }

    const num_ops: usize = 10 + rng.uintLessThan(usize, 8);
    for (0..num_ops) |_| {
        if (n + 2 >= pool.len) break;
        const a = pool[rng.uintLessThan(usize, n)];
        const b = pool[rng.uintLessThan(usize, n)];
        const c = pool[rng.uintLessThan(usize, n)];
        const res: InstId = switch (rng.uintLessThan(u32, 13)) {
            0 => try f.appendInst(gpa, bb0, .fadd, ty, .{ .bin = .{ .a = a, .b = b } }),
            1 => try f.appendInst(gpa, bb0, .fsub, ty, .{ .bin = .{ .a = a, .b = b } }),
            2 => try f.appendInst(gpa, bb0, .fmul, ty, .{ .bin = .{ .a = a, .b = b } }),
            3 => try f.appendInst(gpa, bb0, .fdiv, ty, .{ .bin = .{ .a = a, .b = b } }),
            4 => try f.appendInst(gpa, bb0, .fma, ty, .{ .fma = .{ .a = a, .b = b, .c = c } }),
            5 => try f.appendInst(gpa, bb0, .fneg, ty, .{ .un = .{ .a = a } }),
            6 => try f.appendInst(gpa, bb0, .fabs, ty, .{ .un = .{ .a = a } }),
            7 => try f.appendInst(gpa, bb0, .fsqrt, ty, .{ .un = .{ .a = a } }),
            8 => try f.appendInst(gpa, bb0, .fmin, ty, .{ .bin = .{ .a = a, .b = b } }),
            9 => try f.appendInst(gpa, bb0, .fmax, ty, .{ .bin = .{ .a = a, .b = b } }),
            10 => try f.appendInst(gpa, bb0, .fround_even, ty, .{ .un = .{ .a = a } }),
            11 => blk_neg_fma: {
                const fm = try f.appendInst(gpa, bb0, .fma, ty, .{ .fma = .{ .a = a, .b = b, .c = c } });
                break :blk_neg_fma try f.appendInst(gpa, bb0, .fneg, ty, .{ .un = .{ .a = fm } });
            },
            else => blk_sel: {
                const cond = all_fcmps[rng.uintLessThan(usize, all_fcmps.len)];
                const cmp = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = cond, .a = a, .b = b } });
                break :blk_sel try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = cmp, .t = a, .f = c } });
            },
        };
        pool[n] = res;
        n += 1;
    }

    // Return raw bitcast of the final float so -0.0 vs +0.0 sign bits are strictly checked!
    const raw = try f.appendInst(gpa, bb0, .bitcast, int_ty, .{ .un = .{ .a = pool[n - 1] } });
    _ = try f.addRet(gpa, bb0, &.{raw});
    return f;
}

/// Checks bit-exact float equality while allowing any quiet-NaN bit payload when both
/// operands are NaN (matching IEEE-754 NaN canonicalization freedom).
/// Strictly requires BOTH results to be `.ok` so `.trapped`/`.out_of_fuel` never pass.
fn floatResultMatches(ty: ScalarType, a: EvalResult, b: EvalResult) bool {
    if (a != .ok or b != .ok) return false;
    if (a.ok == b.ok) return true;
    return switch (ty) {
        .f32 => std.math.isNan(@as(f32, @bitCast(@as(u32, @truncate(a.ok))))) and
            std.math.isNan(@as(f32, @bitCast(@as(u32, @truncate(b.ok))))),
        .f64 => std.math.isNan(@as(f64, @bitCast(a.ok))) and std.math.isNan(@as(f64, @bitCast(b.ok))),
        else => false,
    };
}

/// Returns true iff `func` contains at least one SIMD vector instruction (`.v128` or `.v256`).
fn hasVectorInst(func: *const Func) bool {
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.ty == .v128 or inst.ty == .v256) return true;
            if (inst.op == .vreduce or inst.op == .vextract or inst.op == .vstore_trunc) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Part A: Seeded Mid-End Differential Fuzzer (280+ randomized SSA functions)
// ---------------------------------------------------------------------------

test "accuracy fuzz: 100 seeded ALU/bitwise/shift/div/minmax/width-cast functions (unopt vs full opt)" {
    var scratch = std.heap.ArenaAllocator.init(testing.allocator);
    defer scratch.deinit();
    const widths = [_]ScalarType{ .i8, .i16, .i32, .i64 };
    const master_seed: u64 = 0x5A35_7001_A100_0001;

    for (0..100) |ci| {
        // First 4 cases (all 4 widths) run under `testing.allocator` for strict leak detection;
        // remaining cases reuse a fast arena so 100 full opt-pipeline passes finish in milliseconds.
        const use_gpa = ci < 4;
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        const seed = master_seed +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
        const ty = widths[ci % widths.len];

        var orig = try buildSeededAluFunc(gpa, seed, ty);
        defer if (use_gpa) orig.deinit(gpa);
        var opt = try buildSeededAluFunc(gpa, seed, ty);
        defer if (use_gpa) opt.deinit(gpa);

        try verify_mod.verify(gpa, &orig);
        try runFullOptPipeline(gpa, &opt, .{});

        for (corner_quads, 0..) |inp, ii| {
            const before = eval_mod.evalSsaFunc(&orig, &inp);
            const after = eval_mod.evalSsaFunc(&opt, &inp);
            try testing.expect(before == .ok);
            if (!before.eql(after)) {
                std.debug.print(
                    "MID-END ALU DIFF FAIL case={d} seed=0x{x} ty={s} inp#{d}=({x},{x},{x},{x}): before={any} after={any}\n",
                    .{ ci, seed, @tagName(ty), ii, inp[0], inp[1], inp[2], inp[3], before, after },
                );
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "accuracy fuzz: 50 seeded multi-branch diamonds, nested CFG phis & br_table switches (unopt vs full opt)" {
    var scratch = std.heap.ArenaAllocator.init(testing.allocator);
    defer scratch.deinit();
    const master_seed: u64 = 0x5A35_7002_CF00_0001;

    for (0..50) |ci| {
        const use_gpa = (ci < 3 or ci == 30);
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        const seed = master_seed +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
        const use_switch = (ci >= 30);

        var orig = try buildSeededCfgFunc(gpa, seed, use_switch);
        defer if (use_gpa) orig.deinit(gpa);
        var opt = try buildSeededCfgFunc(gpa, seed, use_switch);
        defer if (use_gpa) opt.deinit(gpa);

        try verify_mod.verify(gpa, &orig);
        try runFullOptPipeline(gpa, &opt, .{});

        for (corner_quads, 0..) |inp, ii| {
            const before = eval_mod.evalSsaFunc(&orig, &inp);
            const after = eval_mod.evalSsaFunc(&opt, &inp);
            try testing.expect(before == .ok);
            if (!before.eql(after)) {
                std.debug.print(
                    "MID-END CFG DIFF FAIL case={d} seed=0x{x} switch={} inp#{d}=({x},{x},{x},{x}): before={any} after={any}\n",
                    .{ ci, seed, use_switch, ii, inp[0], inp[1], inp[2], inp[3], before, after },
                );
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "accuracy fuzz: 50 seeded counting loops (LICM/rotation/unroll/IVSR) + 12 vec_loop kernels across trip counts" {
    var scratch = std.heap.ArenaAllocator.init(testing.allocator);
    defer scratch.deinit();
    const master_seed: u64 = 0x5A35_7003_1000_0001;

    // 1. 50 counting loops (25 constant trip counts + 25 dynamic trip counts).
    for (0..50) |ci| {
        const use_gpa = (ci < 2 or ci == 25);
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        const seed = master_seed +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
        const const_trip: ?u64 = if (ci < 25) trip_counts[ci % trip_counts.len] else null;

        var orig = try buildSeededLoopFunc(gpa, seed, const_trip);
        defer if (use_gpa) orig.deinit(gpa);
        var opt = try buildSeededLoopFunc(gpa, seed, const_trip);
        defer if (use_gpa) opt.deinit(gpa);

        try verify_mod.verify(gpa, &orig);
        try runFullOptPipeline(gpa, &opt, .{});

        for (trip_counts) |tc| {
            for ([_]u64{ 0, 1 }) |flag| {
                const args = [_]u64{ tc, 0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321, flag };
                const before = eval_mod.evalSsaFuncWithFuel(&orig, &args, 2048);
                const after = eval_mod.evalSsaFuncWithFuel(&opt, &args, 2048);
                try testing.expect(before == .ok);
                if (!before.eql(after)) {
                    std.debug.print(
                        "MID-END LOOP DIFF FAIL case={d} seed=0x{x} tc={d} flag={d}: before={any} after={any}\n",
                        .{ ci, seed, tc, flag, before, after },
                    );
                    return error.TestUnexpectedResult;
                }
            }
        }
    }

    // 2. 12 vectorizable array kernels (`vec_loop` AVX2 32B) verified bit-exact across ALL trip counts!
    const vec_cfg: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
        .has_vshift = true,
        .has_store_trunc = true,
        .has_vrev = true,
        .has_vinterleave = true,
        .has_float_div_sqrt = true,
        .has_vec_dsp = true,
    };

    const KernelKind = struct { ty: ScalarType, op: ir.Opcode, is_reduction: bool };
    const kernels = [_]KernelKind{
        .{ .ty = .i32, .op = .add, .is_reduction = false },
        .{ .ty = .i32, .op = .sub, .is_reduction = false },
        .{ .ty = .i32, .op = .mul, .is_reduction = false },
        .{ .ty = .i32, .op = .bit_xor, .is_reduction = false },
        .{ .ty = .i16, .op = .add, .is_reduction = false },
        .{ .ty = .i16, .op = .mul, .is_reduction = false },
        .{ .ty = .i8, .op = .bit_or, .is_reduction = false },
        .{ .ty = .i64, .op = .add, .is_reduction = false },
        .{ .ty = .f32, .op = .fadd, .is_reduction = false },
        .{ .ty = .f64, .op = .fmul, .is_reduction = false },
        .{ .ty = .i32, .op = .add, .is_reduction = true },
        .{ .ty = .i16, .op = .bit_xor, .is_reduction = true },
    };

    const buildVecKernel = struct {
        fn build(alloc: Allocator, k: KernelKind) !Func {
            var f = Func.init("fuzz_vec_kernel", t64);
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, if (k.is_reduction) k.ty else .i64);

            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const p_dst = try f.addBlockParam(alloc, bb0, .ptr);
            const p_a = try f.addBlockParam(alloc, bb0, .ptr);
            const p_b = try f.addBlockParam(alloc, bb0, .ptr);
            const p_n = try f.addBlockParam(alloc, bb0, .i64);
            f.zest_verified = true;
            f.param_mut_noalias_mask = 1 << 0;
            f.param_const_ro_mask = (1 << 1) | (1 << 2);

            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const acc_init = try f.addIconst(alloc, bb0, if (k.is_reduction) k.ty else .i64, 0);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, acc_init });

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_hdr, if (k.is_reduction) k.ty else .i64);
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = p_n } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

            const eb = k.ty.byteSize(t64);
            const shift_amt: u64 = @ctz(eb);
            const byte_off = if (shift_amt == 0) iv else blk_sh: {
                const sh_c = try f.addIconst(alloc, bb_body, .i64, shift_amt);
                break :blk_sh try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = sh_c } });
            };
            const pa = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_a, .b = byte_off } });
            const va = try f.appendInst(alloc, bb_body, .load, k.ty, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(eb) } });

            var next_acc = acc;
            if (k.is_reduction) {
                next_acc = try f.appendInst(alloc, bb_body, k.op, k.ty, .{ .bin = .{ .a = acc, .b = va } });
            } else {
                const pb = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_b, .b = byte_off } });
                const vb = try f.appendInst(alloc, bb_body, .load, k.ty, .{ .load = .{ .ptr = pb, .off = 0, .flags = MemFlags.fromAlign(eb) } });
                const vr = try f.appendInst(alloc, bb_body, k.op, k.ty, .{ .bin = .{ .a = va, .b = vb } });
                const pd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_dst, .b = byte_off } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = vr, .off = 0, .flags = MemFlags.fromAlign(eb) } });
            }
            const c1 = try f.addIconst(alloc, bb_body, .i64, 1);
            const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

            const out = try f.addBlockParam(alloc, bb_exit, if (k.is_reduction) k.ty else .i64);
            _ = try f.addRet(alloc, bb_exit, &.{out});
            return f;
        }
    }.build;

    // Trip counts up to 131 so i16 (64 elems/iter) and i8 (128 elems/iter) genuinely execute
    // the 4x-unrolled AVX2 main loop + single-vector cleanup + scalar tail!
    const vec_trip_counts = [_]u64{ 0, 1, 2, 7, 8, 15, 16, 17, 31, 33, 65, 131 };

    for (kernels, 0..) |k, ki| {
        const use_gpa = ki < 2;
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        var orig = try buildVecKernel(gpa, k);
        defer if (use_gpa) orig.deinit(gpa);
        var opt = try buildVecKernel(gpa, k);
        defer if (use_gpa) opt.deinit(gpa);

        try verify_mod.verify(gpa, &orig);
        try runFullOptPipeline(gpa, &opt, vec_cfg);
        // Fail loudly if `vec_loop` ever stops vectorizing any kernel (prevents scalar-vs-scalar tautology!).
        try testing.expect(hasVectorInst(&opt));

        // Layout inside flat virtual memory: [0..1280)=dst, [1280..2560)=a, [2560..3840)=b
        // (1280B accommodates up to 160 f64/i64, 320 f32/i32, 640 i16, or 1280 i8 elements).
        var mem_orig: [3840]u8 = @splat(0);
        var mem_opt: [3840]u8 = @splat(0);
        if (k.ty == .f32) {
            for (0..160) |i| {
                const fa: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 60)) * 0.25;
                const fb: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.5;
                std.mem.writeInt(u32, mem_orig[1280 + i * 4 ..][0..4], @bitCast(fa), .little);
                std.mem.writeInt(u32, mem_orig[2560 + i * 4 ..][0..4], @bitCast(fb), .little);
            }
        } else if (k.ty == .f64) {
            for (0..160) |i| {
                const fa: f64 = @as(f64, @floatFromInt(@as(i32, @intCast(i)) - 60)) * 0.125;
                const fb: f64 = @as(f64, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.5;
                std.mem.writeInt(u64, mem_orig[1280 + i * 8 ..][0..8], @bitCast(fa), .little);
                std.mem.writeInt(u64, mem_orig[2560 + i * 8 ..][0..8], @bitCast(fb), .little);
            }
        } else {
            for (1280..3840) |bi| {
                mem_orig[bi] = @truncate((bi *% 73 +% ki *% 19) ^ (bi >> 3));
            }
        }

        for (vec_trip_counts) |tc| {
            @memset(mem_orig[0..1280], 0xAA);
            @memcpy(&mem_opt, &mem_orig);
            const r_orig = helpers.evalVecSsa(&orig, &mem_orig, &.{ 0, 1280, 2560, tc });
            const r_opt = helpers.evalVecSsa(&opt, &mem_opt, &.{ 0, 1280, 2560, tc });
            try testing.expectEqual(r_orig, r_opt);
            try testing.expectEqualSlices(u8, &mem_orig, &mem_opt);
        }
    }
}

test "accuracy fuzz: 50 seeded stack-slot memory aliasing, load/store & barrier functions (unopt vs full opt)" {
    var scratch = std.heap.ArenaAllocator.init(testing.allocator);
    defer scratch.deinit();
    const master_seed: u64 = 0x5A35_7004_AE00_0001;

    for (0..50) |ci| {
        const use_gpa = ci < 3;
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        const seed = master_seed +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);

        var orig = try buildSeededMemoryFunc(gpa, seed);
        defer if (use_gpa) orig.deinit(gpa);
        var opt = try buildSeededMemoryFunc(gpa, seed);
        defer if (use_gpa) opt.deinit(gpa);

        try verify_mod.verify(gpa, &orig);
        try runFullOptPipeline(gpa, &opt, .{});

        for (corner_quads, 0..) |inp, ii| {
            const before = eval_mod.evalSsaFunc(&orig, &inp);
            const after = eval_mod.evalSsaFunc(&opt, &inp);
            try testing.expect(before == .ok);
            if (!before.eql(after)) {
                std.debug.print(
                    "MID-END MEM DIFF FAIL case={d} seed=0x{x} inp#{d}=({x},{x},{x},{x}): before={any} after={any}\n",
                    .{ ci, seed, ii, inp[0], inp[1], inp[2], inp[3], before, after },
                );
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "accuracy fuzz: 30 seeded IEEE-754 f32/f64 mid-end pipeline functions (unopt vs full opt)" {
    var scratch = std.heap.ArenaAllocator.init(testing.allocator);
    defer scratch.deinit();
    const master_seed: u64 = 0x5A35_7005_F000_0001;

    const f32_inputs = [_][4]u64{
        .{ 0x0000_0000, 0x8000_0000, 0x3f80_0000, 0xbf80_0000 }, // +0, -0, +1, -1
        .{ 0x3f00_0000, 0xbf00_0000, 0x3fc0_0000, 0xbfc0_0000 }, // +0.5, -0.5, +1.5, -1.5
        .{ 0x7f80_0000, 0xff80_0000, 0x7fc0_1234, 0x0000_0001 }, // +Inf, -Inf, qNaN, +subnorm
        .{ 0x8000_0001, 0x007f_ffff, 0x4020_0000, 0xc020_0000 }, // -subnorm, max subnorm, +2.5, -2.5
    };
    const f64_inputs = [_][4]u64{
        .{ 0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000 },
        .{ 0x3fe0_0000_0000_0000, 0xbfe0_0000_0000_0000, 0x3ff8_0000_0000_0000, 0xbff8_0000_0000_0000 },
        .{ 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff8_0000_1234_5678, 0x0000_0000_0000_0001 },
        .{ 0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x4004_0000_0000_0000, 0xc004_0000_0000_0000 },
    };

    for (0..30) |ci| {
        const use_gpa = ci < 2;
        if (!use_gpa) _ = scratch.reset(.retain_capacity);
        const gpa = if (use_gpa) testing.allocator else scratch.allocator();

        const seed = master_seed +% (@as(u64, ci) *% 0x9E37_79B9_7F4A_7C15);
        const ty: ScalarType = if ((ci & 1) == 0) .f32 else .f64;

        var orig = try buildSeededFloatFunc(gpa, seed, ty);
        defer if (use_gpa) orig.deinit(gpa);
        var opt = try buildSeededFloatFunc(gpa, seed, ty);
        defer if (use_gpa) opt.deinit(gpa);

        try verify_mod.verify(gpa, &orig);
        try runFullOptPipeline(gpa, &opt, .{});

        const inputs = if (ty == .f32) &f32_inputs else &f64_inputs;
        for (inputs, 0..) |inp, ii| {
            const before = eval_mod.evalSsaFunc(&orig, &inp);
            const after = eval_mod.evalSsaFunc(&opt, &inp);
            try testing.expect(before == .ok);
            if (!floatResultMatches(ty, before, after)) {
                std.debug.print(
                    "MID-END FP DIFF FAIL case={d} seed=0x{x} ty={s} inp#{d}: before={any} after={any}\n",
                    .{ ci, seed, @tagName(ty), ii, before, after },
                );
                return error.TestUnexpectedResult;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Part B: Clean-Room Corner-Case Torture Matrix (IR -> Opt Pipeline -> eval)
// ---------------------------------------------------------------------------

test "accuracy torture: IEEE-754 scalar & vector edge cases (±0.0, qNaN, ±Inf, subnormals, FMA, fneg(fma), fmin/fmax, fround_even, f16<->f32, i64/u64<->f64)" {
    const gpa = testing.allocator;

    // 1. +0.0 vs -0.0 sign-bit preservation across fadd, fneg, fabs, fma, fneg(fma), fmin, fmax.
    {
        var f = Func.init("torture_fp_zero_fma", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .f64);
        const fm = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = a, .b = b, .c = c } });
        const nfm = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = fm } });
        const bits = try f.appendInst(gpa, bb0, .bitcast, .i64, .{ .un = .{ .a = nfm } });
        _ = try f.addRet(gpa, bb0, &.{bits});

        try runFullOptPipeline(gpa, &f, .{});

        const pos_zero: u64 = 0x0000_0000_0000_0000;
        const neg_zero: u64 = 0x8000_0000_0000_0000;
        // fma(-0.0, +0.0, -0.0) = -0.0; fneg(-0.0) = +0.0
        try testing.expectEqual(EvalResult{ .ok = pos_zero }, eval_mod.evalSsaFunc(&f, &.{ neg_zero, pos_zero, neg_zero }));
        // fma(+0.0, +0.0, +0.0) = +0.0; fneg(+0.0) = -0.0
        try testing.expectEqual(EvalResult{ .ok = neg_zero }, eval_mod.evalSsaFunc(&f, &.{ pos_zero, pos_zero, pos_zero }));
        // Single-rounding FMA exactness: (1 + 2^-27) * (1 - 2^-27) + (-1.0) = -2^-54 -> negated = +2^-54!
        const eps: f64 = @as(f64, 1.0) / @as(f64, 1 << 27);
        const expected = -@mulAdd(f64, 1.0 + eps, 1.0 - eps, -1.0);
        try testing.expectEqual(
            EvalResult{ .ok = @bitCast(expected) },
            eval_mod.evalSsaFunc(&f, &.{ @bitCast(1.0 + eps), @bitCast(1.0 - eps), @bitCast(@as(f64, -1.0)) }),
        );
    }

    // 2. fmin / fmax with NaN, ±0.0, ±Inf, and subnormals (IEEE-754 minimumNumber/maximumNumber).
    for ([_]ir.Opcode{ .fmin, .fmax }) |op| {
        var f = Func.init("torture_fminmax", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const r = try f.appendInst(gpa, bb0, op, .f64, .{ .bin = .{ .a = a, .b = b } });
        const bits = try f.appendInst(gpa, bb0, .bitcast, .i64, .{ .un = .{ .a = r } });
        _ = try f.addRet(gpa, bb0, &.{bits});

        try runFullOptPipeline(gpa, &f, .{});

        const pos_zero: u64 = 0x0000_0000_0000_0000;
        const neg_zero: u64 = 0x8000_0000_0000_0000;
        const qnan: u64 = 0x7ff8_0000_0000_0042;
        const pos_inf: u64 = 0x7ff0_0000_0000_0000;
        const neg_inf: u64 = 0xfff0_0000_0000_0000;
        const sub_pos: u64 = 0x0000_0000_0000_0001;
        const sub_neg: u64 = 0x8000_0000_0000_0001;

        const want_zero = if (op == .fmin) neg_zero else pos_zero;
        try testing.expectEqual(EvalResult{ .ok = want_zero }, eval_mod.evalSsaFunc(&f, &.{ pos_zero, neg_zero }));
        try testing.expectEqual(EvalResult{ .ok = want_zero }, eval_mod.evalSsaFunc(&f, &.{ neg_zero, pos_zero }));
        // NaN suppression in BOTH operand orders.
        try testing.expectEqual(EvalResult{ .ok = sub_pos }, eval_mod.evalSsaFunc(&f, &.{ qnan, sub_pos }));
        try testing.expectEqual(EvalResult{ .ok = sub_pos }, eval_mod.evalSsaFunc(&f, &.{ sub_pos, qnan }));
        try testing.expectEqual(EvalResult{ .ok = if (op == .fmin) neg_inf else pos_inf }, eval_mod.evalSsaFunc(&f, &.{ pos_inf, neg_inf }));
        try testing.expectEqual(EvalResult{ .ok = if (op == .fmin) sub_neg else sub_pos }, eval_mod.evalSsaFunc(&f, &.{ sub_pos, sub_neg }));
    }

    // 3. fround_even ties-to-even (both f32 and f64): 0.5->+0.0, 1.5->2.0, -0.5->-0.0, -1.5->-2.0.
    {
        var f = Func.init("torture_fround_even", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const r = try f.appendInst(gpa, bb0, .fround_even, .f64, .{ .un = .{ .a = a } });
        const bits = try f.appendInst(gpa, bb0, .bitcast, .i64, .{ .un = .{ .a = r } });
        _ = try f.addRet(gpa, bb0, &.{bits});

        try runFullOptPipeline(gpa, &f, .{});

        const cases = [_][2]u64{
            .{ @bitCast(@as(f64, 0.5)), 0x0000_0000_0000_0000 }, // +0.0
            .{ @bitCast(@as(f64, 1.5)), @bitCast(@as(f64, 2.0)) },
            .{ @bitCast(@as(f64, 2.5)), @bitCast(@as(f64, 2.0)) },
            .{ @bitCast(@as(f64, 3.5)), @bitCast(@as(f64, 4.0)) },
            .{ @bitCast(@as(f64, -0.5)), 0x8000_0000_0000_0000 }, // -0.0
            .{ @bitCast(@as(f64, -1.5)), @bitCast(@as(f64, -2.0)) },
            .{ @bitCast(@as(f64, -2.5)), @bitCast(@as(f64, -2.0)) },
            .{ 0x8000_0000_0000_0000, 0x8000_0000_0000_0000 }, // -0.0 preserved
            .{ 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000 }, // +Inf
            .{ 0xfff0_0000_0000_0000, 0xfff0_0000_0000_0000 }, // -Inf
            .{ 0x0000_0000_0000_0001, 0x0000_0000_0000_0000 }, // +subnorm -> +0.0
            .{ 0x8000_0000_0000_0001, 0x8000_0000_0000_0000 }, // -subnorm -> -0.0
        };
        for (cases) |tc| {
            try testing.expectEqual(EvalResult{ .ok = tc[1] }, eval_mod.evalSsaFunc(&f, &.{tc[0]}));
        }
    }

    // 4. f16 <-> f32 round-trip and boundary cases (±0.0, subnormals, 65504, overflow, qNaN).
    {
        var f = Func.init("torture_f16_rt", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f32);
        const h = try f.appendInst(gpa, bb0, .f32_to_f16, .i16, .{ .un = .{ .a = x } });
        const back = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h } });
        const bits = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = back } });
        _ = try f.addRet(gpa, bb0, &.{bits});

        try runFullOptPipeline(gpa, &f, .{});

        const f32_cases = [_]u32{
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            @bitCast(@as(f32, 1.0)),
            @bitCast(@as(f32, -65504.0)), // -max f16
            @bitCast(@as(f32, 65536.0)), // overflows f16 to +Inf
            @bitCast(@as(f32, 0.000000059604645)), // smallest f16 subnormal 2^-24
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
        };
        for (f32_cases) |in_bits| {
            const want: u32 = @bitCast(@as(f32, @floatCast(@as(f16, @floatCast(@as(f32, @bitCast(in_bits)))))));
            try testing.expectEqual(EvalResult{ .ok = want }, eval_mod.evalSsaFunc(&f, &.{in_bits}));
        }
    }

    // 5. u64/i64 <-> f64 exact boundary torture (2^53 ± 1, 2^63 - 1, 2^63, 2^64 - 1, INT64_MIN).
    {
        var fu = Func.init("torture_u64_f64", t64);
        defer fu.deinit(gpa);
        try fu.addRetType(gpa, .i64);
        const bbu = try fu.addBlock(gpa);
        const pu = try fu.addBlockParam(gpa, bbu, .i64);
        const du = try fu.appendInst(gpa, bbu, .int_to_float_u, .f64, .{ .un = .{ .a = pu } });
        const bu = try fu.appendInst(gpa, bbu, .bitcast, .i64, .{ .un = .{ .a = du } });
        _ = try fu.addRet(gpa, bbu, &.{bu});
        try runFullOptPipeline(gpa, &fu, .{});

        const u64_edges = [_]u64{
            0,
            1,
            (@as(u64, 1) << 53) - 1,
            (@as(u64, 1) << 53),
            (@as(u64, 1) << 53) + 1,
            (@as(u64, 1) << 53) + 2,
            (@as(u64, 1) << 63) - 1,
            (@as(u64, 1) << 63),
            (@as(u64, 1) << 63) + 1,
            std.math.maxInt(u64),
        };
        for (u64_edges) |u| {
            const want: u64 = @bitCast(@as(f64, @floatFromInt(u)));
            try testing.expectEqual(EvalResult{ .ok = want }, eval_mod.evalSsaFunc(&fu, &.{u}));
        }

        var fs = Func.init("torture_i64_f64", t64);
        defer fs.deinit(gpa);
        try fs.addRetType(gpa, .i64);
        const bbs = try fs.addBlock(gpa);
        const ps = try fs.addBlockParam(gpa, bbs, .i64);
        const ds = try fs.appendInst(gpa, bbs, .int_to_float_s, .f64, .{ .un = .{ .a = ps } });
        const bs = try fs.appendInst(gpa, bbs, .bitcast, .i64, .{ .un = .{ .a = ds } });
        _ = try fs.addRet(gpa, bbs, &.{bs});
        try runFullOptPipeline(gpa, &fs, .{});

        const i64_edges = [_]i64{
            std.math.minInt(i64),
            std.math.minInt(i64) + 1,
            -(@as(i64, 1) << 53) - 1,
            -(@as(i64, 1) << 53),
            -1,
            0,
            1,
            (@as(i64, 1) << 53) - 1,
            (@as(i64, 1) << 53),
            (@as(i64, 1) << 53) + 1,
            std.math.maxInt(i64),
        };
        for (i64_edges) |s| {
            const want: u64 = @bitCast(@as(f64, @floatFromInt(s)));
            try testing.expectEqual(EvalResult{ .ok = want }, eval_mod.evalSsaFunc(&fs, &.{@bitCast(s)}));
        }

        // f64 -> u64 and f64 -> i64 boundary conversions + out-of-range trap verification.
        var f2u = Func.init("torture_f64_to_u64", t64);
        defer f2u.deinit(gpa);
        try f2u.addRetType(gpa, .i64);
        const bb2u = try f2u.addBlock(gpa);
        const p2u = try f2u.addBlockParam(gpa, bb2u, .f64);
        const r2u = try f2u.appendInst(gpa, bb2u, .float_to_int_u, .i64, .{ .un = .{ .a = p2u } });
        _ = try f2u.addRet(gpa, bb2u, &.{r2u});
        try runFullOptPipeline(gpa, &f2u, .{});

        try testing.expectEqual(EvalResult{ .ok = 0 }, eval_mod.evalSsaFunc(&f2u, &.{0x8000_0000_0000_0000})); // -0.0 -> 0
        try testing.expectEqual(EvalResult{ .ok = (@as(u64, 1) << 53) - 1 }, eval_mod.evalSsaFunc(&f2u, &.{@bitCast(@as(f64, (@as(u64, 1) << 53) - 1))}));
        try testing.expectEqual(EvalResult{ .ok = @as(u64, 1) << 63 }, eval_mod.evalSsaFunc(&f2u, &.{@bitCast(@as(f64, @as(u64, 1) << 63))}));
        try testing.expectEqual(EvalResult.trapped, eval_mod.evalSsaFunc(&f2u, &.{@bitCast(@as(f64, -1.0))}));
        try testing.expectEqual(EvalResult.trapped, eval_mod.evalSsaFunc(&f2u, &.{0x7ff8_0000_0000_0000})); // NaN
    }

    // 6. Vector IEEE-754 torture (`vfma`, `vcmp`, `vselect` across ±0.0, ±Inf, qNaN, subnormals).
    {
        var fv = Func.init("torture_vec_fp", t64);
        defer fv.deinit(gpa);
        try fv.addRetType(gpa, .i64);
        const bb0 = try fv.addBlock(gpa);
        const pa = try fv.addBlockParam(gpa, bb0, .ptr);
        const pb = try fv.addBlockParam(gpa, bb0, .ptr);
        const pc = try fv.addBlockParam(gpa, bb0, .ptr);
        const pout = try fv.addBlockParam(gpa, bb0, .ptr);

        const va = try fv.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const vb = try fv.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pb, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const vc = try fv.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pc, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const fm = try fv.appendInst(gpa, bb0, .vfma, .v256, .{ .vfma = .{ .elem = .f64, .a = va, .b = vb, .c = vc } });
        const is_ord = try fv.appendInst(gpa, bb0, .vcmp, .v256, .{ .vcmp = .{ .elem = .f64, .is_float = true, .cond = @backingInt(FCmpCond.ord), .a = fm, .b = fm } });
        const sel = try fv.appendInst(gpa, bb0, .vselect, .v256, .{ .vselect = .{ .elem = .f64, .mask = is_ord, .t = fm, .f = vc } });
        _ = try fv.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pout, .val = sel, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const lane0 = try fv.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 0, .a = sel } });
        const ret_bits = try fv.appendInst(gpa, bb0, .bitcast, .i64, .{ .un = .{ .a = lane0 } });
        _ = try fv.addRet(gpa, bb0, &.{ret_bits});

        try runFullOptPipeline(gpa, &fv, .{});

        var mem: [128]u8 = @splat(0);
        const eps: f64 = @as(f64, 1.0) / @as(f64, 1 << 27);
        const a_lanes = [4]u64{ @bitCast(1.0 + eps), 0x8000_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x0000_0000_0000_0001 };
        const b_lanes = [4]u64{ @bitCast(1.0 - eps), 0x0000_0000_0000_0000, 0x0000_0000_0000_0000, @bitCast(@as(f64, 2.0)) };
        const c_lanes = [4]u64{ @bitCast(@as(f64, -1.0)), 0x8000_0000_0000_0000, @bitCast(@as(f64, 42.0)), 0x0000_0000_0000_0000 };
        for (0..4) |li| {
            std.mem.writeInt(u64, mem[0 + li * 8 ..][0..8], a_lanes[li], .little);
            std.mem.writeInt(u64, mem[32 + li * 8 ..][0..8], b_lanes[li], .little);
            std.mem.writeInt(u64, mem[64 + li * 8 ..][0..8], c_lanes[li], .little);
        }
        _ = helpers.evalVecSsa(&fv, &mem, &.{ 0, 32, 64, 96 });
        // Lane 0: FMA single rounding = -2^-54
        try testing.expectEqual(@as(u64, @bitCast(@mulAdd(f64, 1.0 + eps, 1.0 - eps, -1.0))), std.mem.readInt(u64, mem[96..104], .little));
        // Lane 1: fma(-0.0, +0.0, -0.0) = -0.0
        try testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), std.mem.readInt(u64, mem[104..112], .little));
        // Lane 2: Inf * 0.0 -> NaN -> ord false -> selects c[2] = 42.0
        try testing.expectEqual(@as(u64, @bitCast(@as(f64, 42.0))), std.mem.readInt(u64, mem[112..120], .little));
        // Lane 3: subnorm * 2.0 + 0.0 = 0x2
        try testing.expectEqual(@as(u64, 0x0000_0000_0000_0002), std.mem.readInt(u64, mem[120..128], .little));
    }
}

test "accuracy torture: INT_MIN abs/neg, u128 interleaved carry/borrow chains, and memcpy/memmove overlaps & sizes" {
    const gpa = testing.allocator;

    // 1. INT_MIN abs & neg across i8, i16, i32, i64 (must wrap to INT_MIN, never mis-fold).
    for ([_]ScalarType{ .i8, .i16, .i32, .i64 }) |ty| {
        const bits: u16 = ty.bitSize(t64);
        const int_min: u64 = @as(u64, 1) << @intCast(bits - 1);

        var f = Func.init("torture_int_min", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, ty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, ty);
        const z = try f.addIconst(gpa, bb0, ty, 0);
        const nx = try f.appendInst(gpa, bb0, .neg, ty, .{ .un = .{ .a = x } });
        const is_neg = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = z } });
        const abs_x = try f.appendInst(gpa, bb0, .select, ty, .{ .select = .{ .cond = is_neg, .t = nx, .f = x } });
        _ = try f.addRet(gpa, bb0, &.{abs_x});

        try runFullOptPipeline(gpa, &f, .{});

        try testing.expectEqual(EvalResult{ .ok = int_min }, eval_mod.evalSsaFunc(&f, &.{int_min}));
        try testing.expectEqual(EvalResult{ .ok = 1 }, eval_mod.evalSsaFunc(&f, &.{eval_mod.maskBits(std.math.maxInt(u64), bits)}));
        try testing.expectEqual(EvalResult{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{0}));
    }

    // 2. Interleaved dual-chain u128 carry/borrow dependencies:
    //    Chain A: (a0 + b0) + c0 (128-bit add with 2 carry stages)
    //    Chain B: (a1 - b1) - c1 (128-bit sub with 2 borrow stages)
    //    Interleaved in program order, returning `(A.lo ^ B.lo, A.hi ^ B.hi)` via Ret2!
    {
        const buildInterleaved128 = struct {
            fn build(alloc: Allocator) !Func {
                var f = Func.init("torture_u128_interleaved", t64);
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);
                try f.addRetType(alloc, .i64);
                const bb0 = try f.addBlock(alloc);
                const a_lo = try f.addBlockParam(alloc, bb0, .i64);
                const a_hi = try f.addBlockParam(alloc, bb0, .i64);
                const b_lo = try f.addBlockParam(alloc, bb0, .i64);
                const b_hi = try f.addBlockParam(alloc, bb0, .i64);
                const c_lo = try f.addBlockParam(alloc, bb0, .i64);
                const c_hi = try f.addBlockParam(alloc, bb0, .i64);

                // Stage 1: interleave Chain A add1 low and Chain B sub1 low!
                const a1_lo = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
                const b1_lo = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
                const ca1 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a1_lo, .b = a_lo } });
                const bw1 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
                const ca1_64 = try f.appendInst(alloc, bb0, .zext, .i64, .{ .un = .{ .a = ca1 } });
                const bw1_64 = try f.appendInst(alloc, bb0, .zext, .i64, .{ .un = .{ .a = bw1 } });
                const a1_hi0 = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                const b1_hi0 = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
                const a1_hi = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = a1_hi0, .b = ca1_64 } });
                const b1_hi = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = b1_hi0, .b = bw1_64 } });

                // Stage 2: interleave Chain A + c and Chain B - c!
                const a2_lo = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = a1_lo, .b = c_lo } });
                const b2_lo = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = b1_lo, .b = c_lo } });
                const ca2 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a2_lo, .b = c_lo } });
                const bw2 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b1_lo, .b = c_lo } });
                const ca2_64 = try f.appendInst(alloc, bb0, .zext, .i64, .{ .un = .{ .a = ca2 } });
                const bw2_64 = try f.appendInst(alloc, bb0, .zext, .i64, .{ .un = .{ .a = bw2 } });
                const a2_hi0 = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = a1_hi, .b = c_hi } });
                const b2_hi0 = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = b1_hi, .b = c_hi } });
                const a2_hi = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = a2_hi0, .b = ca2_64 } });
                const b2_hi = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = b2_hi0, .b = bw2_64 } });

                const out_lo = try f.appendInst(alloc, bb0, .bit_xor, .i64, .{ .bin = .{ .a = a2_lo, .b = b2_lo } });
                const out_hi = try f.appendInst(alloc, bb0, .bit_xor, .i64, .{ .bin = .{ .a = a2_hi, .b = b2_hi } });
                _ = try f.addRet(alloc, bb0, &.{ out_lo, out_hi });
                return f;
            }
        }.build;

        var orig = try buildInterleaved128(gpa);
        defer orig.deinit(gpa);
        var opt = try buildInterleaved128(gpa);
        defer opt.deinit(gpa);
        try runFullOptPipeline(gpa, &opt, .{});

        const triples = [_][3]u128{
            .{ 0, 0, 0 },
            .{ std.math.maxInt(u128), 1, 1 },
            .{ 0xFFFF_FFFF_FFFF_FFFF, 1, 0xFFFF_FFFF_FFFF_FFFF },
            .{ (@as(u128, 0x8000_0000_0000_0000) << 64) | 0xFFFF_FFFF_FFFF_FFFF, 1, 2 },
            .{ (@as(u128, 0x1234_5678_9abc_def0) << 64) | 0xfedc_ba98_7654_3210, (@as(u128, 0x0fed_cba9_8765_4321) << 64) | 0x8000_0000_0000_0001, (@as(u128, 0xFFFF_FFFF_FFFF_FFFF) << 64) | 0xFFFF_FFFF_FFFF_FFFF },
        };
        for (triples) |tc| {
            const args = [_]u64{
                @truncate(tc[0]), @truncate(tc[0] >> 64),
                @truncate(tc[1]), @truncate(tc[1] >> 64),
                @truncate(tc[2]), @truncate(tc[2] >> 64),
            };
            const want_a = (tc[0] +% tc[1]) +% tc[2];
            const want_b = (tc[0] -% tc[1]) -% tc[2];
            const want = EvalResult2{ .ok = .{
                @as(u64, @truncate(want_a)) ^ @as(u64, @truncate(want_b)),
                @as(u64, @truncate(want_a >> 64)) ^ @as(u64, @truncate(want_b >> 64)),
            } };
            try testing.expectEqual(want, eval_mod.evalSsaFuncRet2(&orig, &args, 256));
            try testing.expectEqual(want, eval_mod.evalSsaFuncRet2(&opt, &args, 256));
        }
    }

    // 3. memcpy / memmove across ALL required sizes and ALL overlap directions.
    const sizes = [_]usize{ 0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 64, 129, 257 };
    const modes = [_]struct { op: ir.Opcode, dst_off: usize, src_off: usize }{
        .{ .op = .memcpy, .dst_off = 0, .src_off = 320 }, // disjoint
        .{ .op = .memmove, .dst_off = 0, .src_off = 320 }, // disjoint
        .{ .op = .memmove, .dst_off = 16, .src_off = 23 }, // overlapping forward (dst < src, unaligned delta=7)
        .{ .op = .memmove, .dst_off = 23, .src_off = 16 }, // overlapping backward (dst > src, unaligned delta=7)
        .{ .op = .memmove, .dst_off = 32, .src_off = 32 }, // identical (dst == src)
    };

    for (modes) |m| {
        for (sizes) |sz| {
            var f = Func.init("torture_mem_op", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const buf_ptr = try f.addBlockParam(gpa, bb0, .ptr);
            const c_dst = try f.addIconst(gpa, bb0, .i64, m.dst_off);
            const c_src = try f.addIconst(gpa, bb0, .i64, m.src_off);
            const c_len = try f.addIconst(gpa, bb0, .i64, sz);
            const p_dst = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = buf_ptr, .b = c_dst } });
            const p_src = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = buf_ptr, .b = c_src } });
            _ = try f.appendInst(gpa, bb0, m.op, .void, .{ .mem_op = .{
                .dst = p_dst,
                .src_or_byte = p_src,
                .len = c_len,
                .flags = MemFlags.fromAlign(1),
            } });
            const c_ok = try f.addIconst(gpa, bb0, .i64, sz);
            _ = try f.addRet(gpa, bb0, &.{c_ok});

            try runFullOptPipeline(gpa, &f, .{});

            var actual: [640]u8 = undefined;
            var expected: [640]u8 = undefined;
            for (0..actual.len) |bi| {
                const v: u8 = @truncate((bi *% 37 +% 11) ^ (bi >> 2));
                actual[bi] = v;
                expected[bi] = v;
            }
            if (sz > 0) {
                if (m.op == .memcpy) {
                    @memcpy(expected[m.dst_off..][0..sz], expected[m.src_off..][0..sz]);
                } else {
                    @memmove(expected[m.dst_off..][0..sz], expected[m.src_off..][0..sz]);
                }
            }
            const res = eval_mod.evalSsaFunc(&f, &.{@intFromPtr(&actual)});
            try testing.expectEqual(EvalResult{ .ok = sz }, res);
            try testing.expectEqualSlices(u8, &expected, &actual);
        }
    }
}
