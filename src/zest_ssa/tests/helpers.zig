//! Shared test helpers, mock regalloc targets/interpreters, vector SSA evaluator,
//! exhaustive 8-bit equivalence harnesses, and func_cache fixtures for `src/zest_ssa/tests/`.

const std = @import("std");
const testing = std.testing;

const ir = @import("../ir.zig");
const cfg_mod = @import("../cfg.zig");
const verify_mod = @import("../verify.zig");
const range = @import("../range.zig");
const mach = @import("../mach.zig");
const regalloc = @import("../regalloc.zig");
const func_cache = @import("../func_cache.zig");
const eval_mod = @import("../eval.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const TargetConfig = ir.TargetConfig;
const MemFlags = ir.MemFlags;

pub const MockOp = enum(u16) {
    entry_args, // defs: incoming ABI args
    mov_imm, // def0 = payload (u64)
    add2, // 2-address: def0 (tied(0)) = use0 + use1
    sub2, // 2-address: def0 (tied(0)) = use0 - use1
    mul2, // 2-address: def0 (tied(0)) = use0 * use1
    add3, // 3-address: def0 = use0 + use1
    madd3, // 3-address 3-input: def0 = use0 * use1 + use2
    early_mix, // early_def0 = use0 ^ (use1 * 7)
    divmod, // fixed x86-style: use0(r0), use1(r2) -> def0(r0)=quot, def1(r1)=rem
    call_fn, // fixed args(r0, r1) -> def0(r0) = use0 * 10 + use1, clobbers caller-saved!
    fmov_imm, // FP def0 = payload
    fadd3, // FP def0 = use0 + use1
    cmp_lt, // def0 = (use0 < use1) ? 1 : 0
    br_if, // terminator: use0 != 0 -> succ[0] else succ[1]
    jmp, // terminator: -> succ[0]
    ret_gp, // terminator: fixed use0(r0) -> return value
    ret_fp, // terminator: fixed use0(fp0) -> return value
};

/// Tiny 2-address x86-style mock target:
/// - 4 allocatable GPRs: r0, r1 (caller-saved), r2, r3 (callee-saved); r4 = scratch GP
/// - 4 allocatable FPRs: f0, f1 (caller-saved), f2, f3 (callee-saved); f4 = scratch FP
pub const mock_x86_target: mach.TargetDesc = .{
    .gp_allocatable = 0b0000_1111,
    .fp_allocatable = 0b0000_1111,
    .gp_caller_saved = 0b0000_0011,
    .gp_callee_saved = 0b0000_1100,
    .fp_caller_saved = 0b0000_0011,
    .fp_callee_saved = 0b0000_1100,
    .scratch_gp = mach.PhysReg.fromIndex(4),
    .scratch_fp = mach.PhysReg.fromIndex(4),
};

/// 3-address ARM64-style mock target:
/// - 6 allocatable GPRs: r0..r2 (caller-saved), r3..r5 (callee-saved); r6 = scratch GP
/// - 4 allocatable FPRs: f0..f1 (caller-saved), f2..f3 (callee-saved); f4 = scratch FP
pub const mock_arm64_target: mach.TargetDesc = .{
    .gp_allocatable = 0b0011_1111,
    .fp_allocatable = 0b0000_1111,
    .gp_caller_saved = 0b0000_0111,
    .gp_callee_saved = 0b0011_1000,
    .fp_caller_saved = 0b0000_0011,
    .fp_callee_saved = 0b0000_1100,
    .scratch_gp = mach.PhysReg.fromIndex(6),
    .scratch_fp = mach.PhysReg.fromIndex(4),
};

pub fn execEdits(vfunc: ?*const mach.VFunc, edits: []const regalloc.Edit, gp: *[64]u64, fp: *[64]u64, spills: []u64) void {
    for (edits) |ed| {
        switch (ed) {
            .move_reg => |m| switch (m.class) {
                .gp => gp[m.dst.index()] = gp[m.src.index()],
                .fp => fp[m.dst.index()] = fp[m.src.index()],
            },
            .load_spill => |l| switch (l.class) {
                .gp => gp[l.dst.index()] = spills[l.slot.index()],
                .fp => fp[l.dst.index()] = spills[l.slot.index()],
            },
            .store_spill => |s| switch (s.class) {
                .gp => spills[s.slot.index()] = gp[s.src.index()],
                .fp => spills[s.slot.index()] = fp[s.src.index()],
            },
            .remat => |r| {
                const inst = vfunc.?.insts.items[r.inst.index()];
                const op: MockOp = @fromBackingInt(@intCast(inst.arch_op));
                switch (op) {
                    .mov_imm => gp[r.dst.index()] = inst.payload,
                    .fmov_imm => fp[r.dst.index()] = inst.payload,
                    else => unreachable,
                }
            },
        }
    }
}

/// Verifies EVERY operand constraint on every reachable instruction AND executes
/// the allocated `VFunc + AllocResult` on a concrete register+spill machine with
/// clobber poisoning (`0xDEAD_BEEF_CAFE_BABE`)!
pub fn verifyAndRunAllocated(
    gpa: std.mem.Allocator,
    vfunc: *const mach.VFunc,
    alloc: *const regalloc.AllocResult,
    init_gp: []const u64,
    init_fp: []const u64,
) !u64 {
    const POISON: u64 = 0xDEAD_BEEF_CAFE_BABE;
    const target = vfunc.target;

    // 1. Static constraint verification on every reachable instruction.
    for (alloc.rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            if (alloc.isInstRematSkipped(vfunc, iid)) continue;
            const inst = vfunc.insts.items[iid.index()];
            const r = inst.operands;
            const ops = vfunc.operands.items[r.start .. r.start + r.len];
            const regs = alloc.operand_regs[r.start .. r.start + r.len];

            var def_gp: u64 = 0;
            var def_fp: u64 = 0;
            var use_gp: u64 = 0;
            var use_fp: u64 = 0;

            for (ops, regs) |op, pr| {
                try testing.expect(pr != .none and pr.isValid());
                const rc = vfunc.vregInfo(op.vreg).class;
                const ok_mask = target.allocatableMask(rc) | target.scratchReg(rc).mask();
                try testing.expect((ok_mask & pr.mask()) != 0);

                switch (op.constraint) {
                    .any => {},
                    .fixed => |want| try testing.expectEqual(want, pr),
                    .tied => |use_idx| try testing.expectEqual(regs[use_idx], pr),
                }

                if (op.kind == .use) {
                    if (rc == .gp) use_gp |= pr.mask() else use_fp |= pr.mask();
                } else {
                    const dm = if (rc == .gp) &def_gp else &def_fp;
                    try testing.expect((dm.* & pr.mask()) == 0); // distinct defs!
                    dm.* |= pr.mask();
                }
            }
            for (ops, regs) |op, pr| {
                if (op.kind == .early_def) {
                    const um = if (vfunc.vregInfo(op.vreg).class == .gp) use_gp else use_fp;
                    try testing.expect((um & pr.mask()) == 0); // early_def must not alias any use!
                }
            }
        }
    }

    // 2. Concrete execution on physical register files + spill memory.
    var gp: [64]u64 = @splat(POISON);
    var fp: [64]u64 = @splat(POISON);
    for (init_gp, 0..) |v, i| gp[i] = v;
    for (init_fp, 0..) |v, i| fp[i] = v;

    const spills = try gpa.alloc(u64, alloc.spill_slots.len);
    defer gpa.free(spills);
    @memset(spills, POISON);

    var cur_bb = mach.MBlockId.fromIndex(0);
    var pending_entry_edits: []const regalloc.Edit = &.{};
    var steps: usize = 0;

    while (steps < 10_000) : (steps += 1) {
        if (pending_entry_edits.len > 0) {
            execEdits(vfunc, pending_entry_edits, &gp, &fp, spills);
            pending_entry_edits = &.{};
        }

        const blk = vfunc.blockConst(cur_bb);
        var chosen_succ: ?usize = null;
        var ran_before_term_edge_edits = false;

        for (blk.insts.items) |iid| {
            if (alloc.isInstRematSkipped(vfunc, iid)) continue;
            const inst = vfunc.insts.items[iid.index()];
            const r = inst.operands;
            const regs = alloc.operand_regs[r.start .. r.start + r.len];

            // Match real codegen: for 1-succ blocks, emit `.before_terminator` edge edits
            // immediately BEFORE the terminator instruction.
            if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                regalloc.AllocResult.edgePlacement(vfunc, cur_bb) == .before_terminator)
            {
                execEdits(vfunc, alloc.edgeEdits(cur_bb, 0), &gp, &fp, spills);
                ran_before_term_edge_edits = true;
            }

            execEdits(vfunc, alloc.beforeInstEdits(iid), &gp, &fp, spills);

            // Execute instruction semantics (poison clobbers AFTER reading inputs, BEFORE writing defs).
            const op: MockOp = @fromBackingInt(@intCast(inst.arch_op));
            switch (op) {
                .entry_args => {
                    // Inputs are already in fixed ABI regs `gp[0..]`, `fp[0..]`.
                },
                .mov_imm => {
                    gp[regs[0].index()] = inst.payload;
                },
                .fmov_imm => {
                    fp[regs[0].index()] = inst.payload;
                },
                .add2 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = a +% b;
                },
                .sub2 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = a -% b;
                },
                .mul2 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = a *% b;
                },
                .add3 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = a +% b;
                },
                .madd3 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    const c = gp[regs[3].index()];
                    gp[regs[0].index()] = a *% b +% c;
                },
                .early_mix => {
                    // Intentionally writes early_def BEFORE reading use1 to catch aliasing bugs!
                    const a = gp[regs[1].index()];
                    gp[regs[0].index()] = a ^ 0x55;
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = gp[regs[0].index()] +% (b *% 7);
                },
                .divmod => {
                    const num = gp[regs[2].index()];
                    const den = gp[regs[3].index()];
                    poisonMask(&gp, inst.clobbers_gp, POISON);
                    gp[regs[0].index()] = num / den;
                    gp[regs[1].index()] = num % den;
                },
                .call_fn => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    poisonMask(&gp, inst.clobbers_gp, POISON);
                    poisonMask(&fp, inst.clobbers_fp, POISON);
                    gp[regs[0].index()] = a *% 10 +% b;
                },
                .fadd3 => {
                    const a = fp[regs[1].index()];
                    const b = fp[regs[2].index()];
                    fp[regs[0].index()] = a +% b;
                },
                .cmp_lt => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = if (a < b) 1 else 0;
                },
                .br_if => {
                    const c = gp[regs[0].index()];
                    chosen_succ = if (c != 0) 0 else 1;
                },
                .jmp => {
                    chosen_succ = 0;
                },
                .ret_gp => {
                    return gp[regs[0].index()];
                },
                .ret_fp => {
                    return fp[regs[0].index()];
                },
            }

            execEdits(vfunc, alloc.afterInstEdits(iid), &gp, &fp, spills);
        }

        // Trampoline or single-succ fallthrough block.
        const si = chosen_succ orelse blk: {
            try testing.expectEqual(@as(usize, 1), blk.succs.items.len);
            break :blk 0;
        };
        const edge_eds = alloc.edgeEdits(cur_bb, si);
        switch (regalloc.AllocResult.edgePlacement(vfunc, cur_bb)) {
            .before_terminator => if (!ran_before_term_edge_edits) execEdits(vfunc, edge_eds, &gp, &fp, spills),
            .at_target_entry => pending_entry_edits = edge_eds,
        }
        cur_bb = blk.succs.items[si].target;
    }
    return error.InfiniteLoop;
}

pub fn poisonMask(regs: *[64]u64, mask: u64, poison: u64) void {
    var m = mask;
    while (m != 0) {
        const idx: usize = @ctz(m);
        m &= m - 1;
        regs[idx] = poison;
    }
}

pub const EvalResult = eval_mod.EvalResult;

pub const maskBits = eval_mod.maskBits;

pub const sextBits = eval_mod.sextBits;

pub const evalSsaFunc = eval_mod.evalSsaFunc;

/// Runs `range.run` on `opt_f`, verifies SSA integrity, and asserts `orig_f` and `opt_f`
/// produce IDENTICAL `.ok(val)` or `.trapped` results across ALL 256×256 `u8` pairs!
pub fn expectExhaustiveU8PairEquiv(
    gpa: std.mem.Allocator,
    orig_f: *const Func,
    opt_f: *Func,
    expected_min_folds: u32,
    expected_max_folds: u32,
) !void {
    try verify_mod.verify(gpa, opt_f);
    var cfg = try Cfg.compute(gpa, opt_f);
    defer cfg.deinit(gpa);
    const st = try range.run(gpa, opt_f, &cfg);
    try verify_mod.verify(gpa, opt_f);
    const total_folds = st.icmps_folded + st.branches_folded;
    try testing.expect(total_folds >= expected_min_folds);
    try testing.expect(total_folds <= expected_max_folds);

    var a: u32 = 0;
    while (a < 256) : (a += 1) {
        var b: u32 = 0;
        while (b < 256) : (b += 1) {
            const before = evalSsaFunc(orig_f, &.{ a, b });
            const after = evalSsaFunc(opt_f, &.{ a, b });
            if (!before.eql(after)) {
                std.debug.print("SOUNDNESS MISMATCH on ({d}, {d}): before={any} after={any}\n", .{ a, b, before, after });
                return error.TestUnexpectedResult;
            }
        }
    }
}

pub fn expectExhaustiveU8SingleEquiv(
    gpa: std.mem.Allocator,
    orig_f: *const Func,
    opt_f: *Func,
    expected_min_folds: u32,
    expected_max_folds: u32,
) !void {
    try verify_mod.verify(gpa, opt_f);
    var cfg = try Cfg.compute(gpa, opt_f);
    defer cfg.deinit(gpa);
    const st = try range.run(gpa, opt_f, &cfg);
    try verify_mod.verify(gpa, opt_f);
    const total_folds = st.icmps_folded + st.branches_folded;
    try testing.expect(total_folds >= expected_min_folds);
    try testing.expect(total_folds <= expected_max_folds);

    var a: u32 = 0;
    while (a < 256) : (a += 1) {
        const before = evalSsaFunc(orig_f, &.{a});
        const after = evalSsaFunc(opt_f, &.{a});
        if (!before.eql(after)) {
            std.debug.print("SOUNDNESS MISMATCH on ({d}): before={any} after={any}\n", .{ a, before, after });
            return error.TestUnexpectedResult;
        }
    }
}

/// Compact vector+memory SSA interpreter for proving bit-exact scalar vs vectorized equivalence.
pub const VecEvalVal = union(enum) {
    scalar: u64,
    vec: [32]u8,
};

pub fn readScalarMem(mem: []const u8, addr: u64, ty: ir.ScalarType) u64 {
    const off: usize = @intCast(addr);
    return switch (ty) {
        .i1, .i8 => mem[off],
        .i16 => std.mem.readInt(u16, mem[off..][0..2], .little),
        .i32, .f32 => std.mem.readInt(u32, mem[off..][0..4], .little),
        .i64, .f64, .ptr => std.mem.readInt(u64, mem[off..][0..8], .little),
        else => unreachable,
    };
}

pub fn writeScalarMem(mem: []u8, addr: u64, ty: ir.ScalarType, v: u64) void {
    const off: usize = @intCast(addr);
    switch (ty) {
        .i1, .i8 => mem[off] = @truncate(v),
        .i16 => std.mem.writeInt(u16, mem[off..][0..2], @truncate(v), .little),
        .i32, .f32 => std.mem.writeInt(u32, mem[off..][0..4], @truncate(v), .little),
        .i64, .f64, .ptr => std.mem.writeInt(u64, mem[off..][0..8], v, .little),
        else => unreachable,
    }
}

pub fn signExtendBits(val: u64, bits: u7) i64 {
    return switch (bits) {
        1 => @as(i64, @as(i1, @bitCast(@as(u1, @truncate(val))))),
        8 => @as(i64, @as(i8, @bitCast(@as(u8, @truncate(val))))),
        16 => @as(i64, @as(i16, @bitCast(@as(u16, @truncate(val))))),
        32 => @as(i64, @as(i32, @bitCast(@as(u32, @truncate(val))))),
        64 => @bitCast(val),
        else => unreachable,
    };
}

pub fn evalFCmpLane(elem: ir.VecElem, cond: ir.FCmpCond, a_bits: u64, b_bits: u64) bool {
    const is_nan: bool, const eq: bool, const lt: bool, const gt: bool = if (elem == .f32) blk: {
        const fa: f32 = @bitCast(@as(u32, @truncate(a_bits)));
        const fb: f32 = @bitCast(@as(u32, @truncate(b_bits)));
        const nan = std.math.isNan(fa) or std.math.isNan(fb);
        break :blk .{ nan, !nan and fa == fb, !nan and fa < fb, !nan and fa > fb };
    } else blk: {
        const fa: f64 = @bitCast(a_bits);
        const fb: f64 = @bitCast(b_bits);
        const nan = std.math.isNan(fa) or std.math.isNan(fb);
        break :blk .{ nan, !nan and fa == fb, !nan and fa < fb, !nan and fa > fb };
    };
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

pub fn evalVecSsa(func: *const Func, mem: []u8, entry_args: []const u64) u64 {
    var vals: [512]VecEvalVal = undefined;
    @memset(&vals, .{ .scalar = 0 });
    var cur_bb = ir.BlockId.fromIndex(0);
    const entry_blk = func.blockConst(cur_bb);
    for (entry_blk.params.items, 0..) |pid, i| {
        vals[pid.index()] = .{ .scalar = entry_args[i] };
    }
    var steps: usize = 0;
    while (steps < 200_000) : (steps += 1) {
        const blk = func.blockConst(cur_bb);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .iconst, .fconst => vals[iid.index()] = .{ .scalar = inst.data.imm64 },
                .vzero => vals[iid.index()] = .{ .vec = @splat(0) },
                .vsplat => {
                    const elem = inst.data.vsplat.elem;
                    const s = vals[inst.data.vsplat.a.index()].scalar;
                    const eb = elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        writeScalarMem(&out, pos, elem.scalarType(), s);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vbin => {
                    const vb = inst.data.vbin;
                    const va = vals[vb.a.index()].vec;
                    const vbv = vals[vb.b.index()].vec;
                    const eb = vb.elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    if (vb.op == .maddwd) {
                        var out_mw: [32]u8 = @splat(0);
                        var k: usize = 0;
                        while (k < total) : (k += 4) {
                            const a0: i32 = @as(i16, @bitCast(@as(u16, @truncate(readScalarMem(&va, k, .i16)))));
                            const b0: i32 = @as(i16, @bitCast(@as(u16, @truncate(readScalarMem(&vbv, k, .i16)))));
                            const a1: i32 = @as(i16, @bitCast(@as(u16, @truncate(readScalarMem(&va, k + 2, .i16)))));
                            const b1: i32 = @as(i16, @bitCast(@as(u16, @truncate(readScalarMem(&vbv, k + 2, .i16)))));
                            const sum: u32 = @bitCast(a0 *% b0 +% a1 *% b1);
                            writeScalarMem(&out_mw, k, .i32, sum);
                        }
                        vals[iid.index()] = .{ .vec = out_mw };
                    } else {
                        var out: [32]u8 = @splat(0);
                        var pos: usize = 0;
                        while (pos < total) : (pos += eb) {
                            const la = readScalarMem(&va, pos, vb.elem.scalarType());
                            const lb = readScalarMem(&vbv, pos, vb.elem.scalarType());
                            const lr: u64 = switch (vb.elem) {
                                .f32 => blk_f32: {
                                    const fa: f32 = @bitCast(@as(u32, @truncate(la)));
                                    const fb: f32 = @bitCast(@as(u32, @truncate(lb)));
                                    const fr: f32 = switch (vb.op) {
                                        .add => fa + fb,
                                        .sub => fa - fb,
                                        .mul => fa * fb,
                                        .div => fa / fb,
                                        else => unreachable,
                                    };
                                    break :blk_f32 @as(u32, @bitCast(fr));
                                },
                                .f64 => blk_f64: {
                                    const fa: f64 = @bitCast(la);
                                    const fb: f64 = @bitCast(lb);
                                    const fr: f64 = switch (vb.op) {
                                        .add => fa + fb,
                                        .sub => fa - fb,
                                        .mul => fa * fb,
                                        .div => fa / fb,
                                        else => unreachable,
                                    };
                                    break :blk_f64 @bitCast(fr);
                                },
                                else => blk_int: {
                                    const elem_bits: u7 = @intCast(vb.elem.byteSize() * 8);
                                    const sa: i64 = signExtendBits(la, elem_bits);
                                    const sb: i64 = signExtendBits(lb, elem_bits);
                                    break :blk_int switch (vb.op) {
                                        .add => la +% lb,
                                        .sub => la -% lb,
                                        .mul => la *% lb,
                                        .bit_and => la & lb,
                                        .bit_or => la | lb,
                                        .bit_xor => la ^ lb,
                                        .smin => if (sa < sb) la else lb,
                                        .smax => if (sa > sb) la else lb,
                                        .umin => if (la < lb) la else lb,
                                        .umax => if (la > lb) la else lb,
                                        .uavg => (la + lb + 1) >> 1,
                                        .sadd_sat => blk_sat: {
                                            const lo_s: i128 = -(@as(i128, 1) << @intCast(elem_bits - 1));
                                            const hi_s: i128 = (@as(i128, 1) << @intCast(elem_bits - 1)) - 1;
                                            const sum: i128 = @as(i128, sa) + @as(i128, sb);
                                            const cl: i64 = @intCast(@min(@max(sum, lo_s), hi_s));
                                            break :blk_sat @as(u64, @bitCast(cl));
                                        },
                                        .ssub_sat => blk_sat: {
                                            const lo_s: i128 = -(@as(i128, 1) << @intCast(elem_bits - 1));
                                            const hi_s: i128 = (@as(i128, 1) << @intCast(elem_bits - 1)) - 1;
                                            const diff: i128 = @as(i128, sa) - @as(i128, sb);
                                            const cl: i64 = @intCast(@min(@max(diff, lo_s), hi_s));
                                            break :blk_sat @as(u64, @bitCast(cl));
                                        },
                                        .div, .maddwd => unreachable,
                                    };
                                },
                            };
                            writeScalarMem(&out, pos, vb.elem.scalarType(), lr);
                        }
                        vals[iid.index()] = .{ .vec = out };
                    }
                },
                .vreduce => {
                    const vr = inst.data.vred;
                    const va = vals[vr.a.index()].vec;
                    const src_ty = func.instConst(vr.a).ty;
                    const eb = vr.elem.byteSize();
                    const total: usize = if (src_ty == .v256) 32 else 16;
                    if (vr.elem == .f32) {
                        var acc_f: f32 = @bitCast(std.mem.readInt(u32, va[0..4], .little));
                        if (vr.op == .add) {
                            const f0: f32 = @bitCast(std.mem.readInt(u32, va[0..4], .little));
                            const f1: f32 = @bitCast(std.mem.readInt(u32, va[4..8], .little));
                            const f2: f32 = @bitCast(std.mem.readInt(u32, va[8..12], .little));
                            const f3: f32 = @bitCast(std.mem.readInt(u32, va[12..16], .little));
                            acc_f = (f0 + f1) + (f2 + f3);
                        } else {
                            var pos: usize = 4;
                            while (pos < total) : (pos += 4) {
                                const lv: f32 = @bitCast(std.mem.readInt(u32, va[pos..][0..4], .little));
                                acc_f = if (vr.op == .fmin) @min(acc_f, lv) else @max(acc_f, lv);
                            }
                        }
                        vals[iid.index()] = .{ .scalar = @as(u32, @bitCast(acc_f)) };
                    } else if (vr.elem == .f64) {
                        const f0: f64 = @bitCast(std.mem.readInt(u64, va[0..8], .little));
                        const f1: f64 = @bitCast(std.mem.readInt(u64, va[8..16], .little));
                        const acc_f: f64 = switch (vr.op) {
                            .add => f0 + f1,
                            .fmin => @min(f0, f1),
                            .fmax => @max(f0, f1),
                            else => unreachable,
                        };
                        vals[iid.index()] = .{ .scalar = @bitCast(acc_f) };
                    } else {
                        const elem_bits: u7 = @intCast(eb * 8);
                        var acc: u64 = readScalarMem(&va, 0, vr.elem.scalarType());
                        var pos: usize = eb;
                        while (pos < total) : (pos += eb) {
                            const lv = readScalarMem(&va, pos, vr.elem.scalarType());
                            const sa = signExtendBits(acc, elem_bits);
                            const sb = signExtendBits(lv, elem_bits);
                            acc = switch (vr.op) {
                                .add => acc +% lv,
                                .bit_and => acc & lv,
                                .bit_or => acc | lv,
                                .bit_xor => acc ^ lv,
                                .smin => if (sb < sa) lv else acc,
                                .smax => if (sb > sa) lv else acc,
                                .umin => if (lv < acc) lv else acc,
                                .umax => if (lv > acc) lv else acc,
                                .fmin, .fmax => unreachable,
                            };
                        }
                        const mask: u64 = switch (vr.elem) {
                            .i8 => 0xff,
                            .i16 => 0xffff,
                            .i32 => 0xffff_ffff,
                            .i64 => 0xffff_ffff_ffff_ffff,
                            else => unreachable,
                        };
                        vals[iid.index()] = .{ .scalar = acc & mask };
                    }
                },
                .vextract => {
                    const vx = inst.data.vextract;
                    const va = vals[vx.a.index()].vec;
                    const pos: usize = @as(usize, vx.lane) * vx.elem.byteSize();
                    vals[iid.index()] = .{ .scalar = readScalarMem(&va, pos, vx.elem.scalarType()) };
                },
                .vinsert => {
                    const vi = inst.data.vinsert;
                    var out = vals[vi.vec.index()].vec;
                    const pos: usize = @as(usize, vi.lane) * vi.elem.byteSize();
                    writeScalarMem(&out, pos, vi.elem.scalarType(), vals[vi.val.index()].scalar);
                    vals[iid.index()] = .{ .vec = out };
                },
                .vload_ext => {
                    const vl = inst.data.vload_ext;
                    const base = vals[vl.ptr.index()].scalar;
                    const addr = base +% @as(u64, @bitCast(@as(i64, vl.off)));
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    const src_eb = vl.src_elem.byteSize();
                    const dst_eb = vl.dst_elem.byteSize();
                    const lanes = total / dst_eb;
                    const src_bits: u7 = @intCast(src_eb * 8);
                    var out: [32]u8 = @splat(0);
                    for (0..lanes) |li| {
                        const raw = readScalarMem(mem, addr + li * src_eb, vl.src_elem.scalarType());
                        const ext: u64 = if (vl.signed) @bitCast(signExtendBits(raw, src_bits)) else raw;
                        writeScalarMem(&out, li * dst_eb, vl.dst_elem.scalarType(), ext);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vstore_trunc => {
                    const vt = inst.data.vstore_trunc;
                    const base = vals[vt.ptr.index()].scalar;
                    const addr = base +% @as(u64, @bitCast(@as(i64, vt.off)));
                    const val_ty = func.instConst(vt.val).ty;
                    const total: usize = if (val_ty == .v256) 32 else 16;
                    const src_eb = vt.src_elem.byteSize();
                    const dst_eb = vt.dst_elem.byteSize();
                    const lanes = total / src_eb;
                    const va = vals[vt.val.index()].vec;
                    for (0..lanes) |li| {
                        const raw = readScalarMem(&va, li * src_eb, vt.src_elem.scalarType());
                        writeScalarMem(mem, addr + li * dst_eb, vt.dst_elem.scalarType(), raw);
                    }
                },
                .vrev => {
                    const vr = inst.data.vrev;
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    const eb = vr.elem.byteSize();
                    const lanes = total / eb;
                    const va = vals[vr.a.index()].vec;
                    var out: [32]u8 = @splat(0);
                    for (0..lanes) |li| {
                        const lane_val = readScalarMem(&va, (lanes - 1 - li) * eb, vr.elem.scalarType());
                        writeScalarMem(&out, li * eb, vr.elem.scalarType(), lane_val);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vinterleave_lo, .vinterleave_hi => {
                    const vi = inst.data.vinterleave;
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    const eb = vi.elem.byteSize();
                    const half_lanes = (total / eb) / 2;
                    const base_lane: usize = if (inst.op == .vinterleave_lo) 0 else half_lanes;
                    const va = vals[vi.a.index()].vec;
                    const vb = vals[vi.b.index()].vec;
                    var out: [32]u8 = @splat(0);
                    for (0..half_lanes) |k| {
                        const a_val = readScalarMem(&va, (base_lane + k) * eb, vi.elem.scalarType());
                        const b_val = readScalarMem(&vb, (base_lane + k) * eb, vi.elem.scalarType());
                        writeScalarMem(&out, (2 * k) * eb, vi.elem.scalarType(), a_val);
                        writeScalarMem(&out, (2 * k + 1) * eb, vi.elem.scalarType(), b_val);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vfma => {
                    const vf = inst.data.vfma;
                    const va = vals[vf.a.index()].vec;
                    const vbv = vals[vf.b.index()].vec;
                    const vcv = vals[vf.c.index()].vec;
                    const eb = vf.elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        const la = readScalarMem(&va, pos, vf.elem.scalarType());
                        const lb = readScalarMem(&vbv, pos, vf.elem.scalarType());
                        const lc = readScalarMem(&vcv, pos, vf.elem.scalarType());
                        const lr: u64 = if (vf.elem == .f32) blk_f32: {
                            const fa: f32 = @bitCast(@as(u32, @truncate(la)));
                            const fb: f32 = @bitCast(@as(u32, @truncate(lb)));
                            const fc: f32 = @bitCast(@as(u32, @truncate(lc)));
                            break :blk_f32 @as(u32, @bitCast(@mulAdd(f32, fa, fb, fc)));
                        } else blk_f64: {
                            const fa: f64 = @bitCast(la);
                            const fb: f64 = @bitCast(lb);
                            const fc: f64 = @bitCast(lc);
                            break :blk_f64 @bitCast(@mulAdd(f64, fa, fb, fc));
                        };
                        writeScalarMem(&out, pos, vf.elem.scalarType(), lr);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vcmp => {
                    const vc = inst.data.vcmp;
                    const va = vals[vc.a.index()].vec;
                    const vbv = vals[vc.b.index()].vec;
                    const eb = vc.elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        const la = readScalarMem(&va, pos, vc.elem.scalarType());
                        const lb = readScalarMem(&vbv, pos, vc.elem.scalarType());
                        const hit: bool = if (!vc.is_float) blk_i: {
                            const elem_bits: u7 = @intCast(eb * 8);
                            const sa = signExtendBits(la, elem_bits);
                            const sb = signExtendBits(lb, elem_bits);
                            const ic: ir.ICmpCond = @fromBackingInt(vc.cond);
                            break :blk_i switch (ic) {
                                .eq => la == lb,
                                .ne => la != lb,
                                .slt => sa < sb,
                                .sle => sa <= sb,
                                .sgt => sa > sb,
                                .sge => sa >= sb,
                                .ult => la < lb,
                                .ule => la <= lb,
                                .ugt => la > lb,
                                .uge => la >= lb,
                            };
                        } else evalFCmpLane(vc.elem, @fromBackingInt(vc.cond), la, lb);
                        const mask_val: u64 = if (hit) std.math.maxInt(u64) else 0;
                        writeScalarMem(&out, pos, vc.elem.scalarType(), mask_val);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vselect => {
                    const vs = inst.data.vselect;
                    const vm = vals[vs.mask.index()].vec;
                    const vt = vals[vs.t.index()].vec;
                    const vf = vals[vs.f.index()].vec;
                    const eb = vs.elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        const msb = (vm[pos + eb - 1] & 0x80) != 0;
                        const src = if (msb) vt else vf;
                        @memcpy(out[pos..][0..eb], src[pos..][0..eb]);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vmovemask => {
                    const src_inst = func.instConst(inst.data.un.a);
                    const v = vals[inst.data.un.a.index()].vec;
                    const total: usize = if (src_inst.ty == .v256) 32 else 16;
                    var mask: u32 = 0;
                    for (0..total) |lane| {
                        if ((v[lane] & 0x80) != 0) mask |= (@as(u32, 1) << @intCast(lane));
                    }
                    vals[iid.index()] = .{ .scalar = mask };
                },
                .vshufb => {
                    const va = vals[inst.data.bin.a.index()].vec;
                    const vb = vals[inst.data.bin.b.index()].vec;
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var lane_base: usize = 0;
                    while (lane_base < total) : (lane_base += 16) {
                        for (0..16) |j| {
                            const ctrl = vb[lane_base + j];
                            out[lane_base + j] = if ((ctrl & 0x80) != 0) 0 else va[lane_base + (ctrl & 0x0f)];
                        }
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vshift_imm => {
                    const vs = inst.data.vshift_imm;
                    const va = vals[vs.a.index()].vec;
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    const eb: usize = vs.elem.byteSize();
                    const bw: u8 = @intCast(vs.elem.bitWidth());
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        switch (vs.elem) {
                            .i8 => {
                                const x = va[pos];
                                const y: u8 = if (vs.amt >= bw) switch (vs.op) {
                                    .shl, .shr_u => 0,
                                    .shr_s => @bitCast(@as(i8, @bitCast(x)) >> 7),
                                } else blk_s: {
                                    const amt: u3 = @intCast(vs.amt);
                                    break :blk_s switch (vs.op) {
                                        .shl => x << amt,
                                        .shr_u => x >> amt,
                                        .shr_s => @bitCast(@as(i8, @bitCast(x)) >> amt),
                                    };
                                };
                                out[pos] = y;
                            },
                            .i16 => {
                                const x = std.mem.readInt(u16, va[pos..][0..2], .little);
                                const y: u16 = if (vs.amt >= bw) switch (vs.op) {
                                    .shl, .shr_u => 0,
                                    .shr_s => @bitCast(@as(i16, @bitCast(x)) >> 15),
                                } else blk_s: {
                                    const amt: u4 = @intCast(vs.amt);
                                    break :blk_s switch (vs.op) {
                                        .shl => x << amt,
                                        .shr_u => x >> amt,
                                        .shr_s => @bitCast(@as(i16, @bitCast(x)) >> amt),
                                    };
                                };
                                std.mem.writeInt(u16, out[pos..][0..2], y, .little);
                            },
                            .i32 => {
                                const x = std.mem.readInt(u32, va[pos..][0..4], .little);
                                const y: u32 = if (vs.amt >= bw) switch (vs.op) {
                                    .shl, .shr_u => 0,
                                    .shr_s => @bitCast(@as(i32, @bitCast(x)) >> 31),
                                } else blk_s: {
                                    const amt: u5 = @intCast(vs.amt);
                                    break :blk_s switch (vs.op) {
                                        .shl => x << amt,
                                        .shr_u => x >> amt,
                                        .shr_s => @bitCast(@as(i32, @bitCast(x)) >> amt),
                                    };
                                };
                                std.mem.writeInt(u32, out[pos..][0..4], y, .little);
                            },
                            .i64 => {
                                const x = std.mem.readInt(u64, va[pos..][0..8], .little);
                                const y: u64 = if (vs.amt >= bw) switch (vs.op) {
                                    .shl, .shr_u => 0,
                                    .shr_s => @bitCast(@as(i64, @bitCast(x)) >> 63),
                                } else blk_s: {
                                    const amt: u6 = @intCast(vs.amt);
                                    break :blk_s switch (vs.op) {
                                        .shl => x << amt,
                                        .shr_u => x >> amt,
                                        .shr_s => @bitCast(@as(i64, @bitCast(x)) >> amt),
                                    };
                                };
                                std.mem.writeInt(u64, out[pos..][0..8], y, .little);
                            },
                            else => unreachable,
                        }
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vshift => {
                    const vs = inst.data.vshift;
                    const va = vals[vs.a.index()].vec;
                    const vcnt = vals[vs.cnt.index()].vec;
                    const cnt_u64 = std.mem.readInt(u64, vcnt[0..8], .little);
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    const eb: usize = vs.elem.byteSize();
                    const bw: u64 = vs.elem.bitWidth();
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        switch (vs.elem) {
                            .i8 => {
                                const x = va[pos];
                                const y: u8 = if (cnt_u64 >= bw) switch (vs.op) {
                                    .shl, .shr_u => 0,
                                    .shr_s => @bitCast(@as(i8, @bitCast(x)) >> 7),
                                } else blk_s: {
                                    const amt: u3 = @intCast(cnt_u64);
                                    break :blk_s switch (vs.op) {
                                        .shl => x << amt,
                                        .shr_u => x >> amt,
                                        .shr_s => @bitCast(@as(i8, @bitCast(x)) >> amt),
                                    };
                                };
                                out[pos] = y;
                            },
                            .i16 => {
                                const x = std.mem.readInt(u16, va[pos..][0..2], .little);
                                const y: u16 = if (cnt_u64 >= bw) switch (vs.op) {
                                    .shl, .shr_u => 0,
                                    .shr_s => @bitCast(@as(i16, @bitCast(x)) >> 15),
                                } else blk_s: {
                                    const amt: u4 = @intCast(cnt_u64);
                                    break :blk_s switch (vs.op) {
                                        .shl => x << amt,
                                        .shr_u => x >> amt,
                                        .shr_s => @bitCast(@as(i16, @bitCast(x)) >> amt),
                                    };
                                };
                                std.mem.writeInt(u16, out[pos..][0..2], y, .little);
                            },
                            .i32 => {
                                const x = std.mem.readInt(u32, va[pos..][0..4], .little);
                                const y: u32 = if (cnt_u64 >= bw) switch (vs.op) {
                                    .shl, .shr_u => 0,
                                    .shr_s => @bitCast(@as(i32, @bitCast(x)) >> 31),
                                } else blk_s: {
                                    const amt: u5 = @intCast(cnt_u64);
                                    break :blk_s switch (vs.op) {
                                        .shl => x << amt,
                                        .shr_u => x >> amt,
                                        .shr_s => @bitCast(@as(i32, @bitCast(x)) >> amt),
                                    };
                                };
                                std.mem.writeInt(u32, out[pos..][0..4], y, .little);
                            },
                            .i64 => {
                                const x = std.mem.readInt(u64, va[pos..][0..8], .little);
                                const y: u64 = if (cnt_u64 >= bw) switch (vs.op) {
                                    .shl, .shr_u => 0,
                                    .shr_s => @bitCast(@as(i64, @bitCast(x)) >> 63),
                                } else blk_s: {
                                    const amt: u6 = @intCast(cnt_u64);
                                    break :blk_s switch (vs.op) {
                                        .shl => x << amt,
                                        .shr_u => x >> amt,
                                        .shr_s => @bitCast(@as(i64, @bitCast(x)) >> amt),
                                    };
                                };
                                std.mem.writeInt(u64, out[pos..][0..8], y, .little);
                            },
                            else => unreachable,
                        }
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vdot => {
                    const vd = inst.data.vdot;
                    const va = vals[vd.a.index()].vec;
                    const vb = vals[vd.b.index()].vec;
                    const vacc = vals[vd.acc.index()].vec;
                    var out: [32]u8 = @splat(0);
                    for (0..4) |lane| {
                        var sum: u32 = std.mem.readInt(u32, vacc[lane * 4 ..][0..4], .little);
                        for (0..4) |j| {
                            const idx = lane * 4 + j;
                            if (vd.signed) {
                                const a_s: i32 = @as(i8, @bitCast(va[idx]));
                                const b_s: i32 = @as(i8, @bitCast(vb[idx]));
                                sum +%= @bitCast(a_s *% b_s);
                            } else {
                                sum +%= @as(u32, va[idx]) *% @as(u32, vb[idx]);
                            }
                        }
                        std.mem.writeInt(u32, out[lane * 4 ..][0..4], sum, .little);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .a64_crc32 => {
                    const cp = inst.data.crc32;
                    const b_ty = func.instConst(cp.b).ty;
                    const poly: u32 = if (cp.castagnoli) 0x82f6_3b78 else 0xedb8_8320;
                    const nbytes: usize = switch (b_ty) {
                        .i8 => 1,
                        .i16 => 2,
                        .i32 => 4,
                        .i64 => 8,
                        else => unreachable,
                    };
                    var crc: u32 = @truncate(vals[cp.a.index()].scalar);
                    var data: u64 = vals[cp.b.index()].scalar;
                    for (0..nbytes) |_| {
                        crc ^= @as(u8, @truncate(data));
                        data >>= 8;
                        for (0..8) |_| {
                            crc = if ((crc & 1) != 0) (crc >> 1) ^ poly else (crc >> 1);
                        }
                    }
                    vals[iid.index()] = .{ .scalar = crc };
                },
                .float_to_f16 => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const h: f16 = switch (src_ty) {
                        .f32 => @floatCast(@as(f32, @bitCast(@as(u32, @truncate(vals[inst.data.un.a.index()].scalar))))),
                        .f64 => @floatCast(@as(f64, @bitCast(vals[inst.data.un.a.index()].scalar))),
                        else => unreachable,
                    };
                    vals[iid.index()] = .{ .scalar = @as(u16, @bitCast(h)) };
                },
                .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_subgroup, .gpu_mma, .gpu_mma_extract, .gpu_atomic => unreachable,
                .load => {
                    const base = vals[inst.data.load.ptr.index()].scalar;
                    const addr = base +% @as(u64, @bitCast(@as(i64, inst.data.load.off)));
                    if (inst.ty.isVector()) {
                        const sz: usize = if (inst.ty == .v256) 32 else 16;
                        var out: [32]u8 = @splat(0);
                        @memcpy(out[0..sz], mem[@intCast(addr)..][0..sz]);
                        vals[iid.index()] = .{ .vec = out };
                    } else {
                        vals[iid.index()] = .{ .scalar = readScalarMem(mem, addr, inst.ty) };
                    }
                },
                .store => {
                    const base = vals[inst.data.store.ptr.index()].scalar;
                    const addr = base +% @as(u64, @bitCast(@as(i64, inst.data.store.off)));
                    const vty = func.instConst(inst.data.store.val).ty;
                    if (vty.isVector()) {
                        const sz: usize = if (vty == .v256) 32 else 16;
                        const vv = vals[inst.data.store.val.index()].vec;
                        @memcpy(mem[@intCast(addr)..][0..sz], vv[0..sz]);
                    } else {
                        writeScalarMem(mem, addr, vty, vals[inst.data.store.val.index()].scalar);
                    }
                },
                .ptr_add => {
                    const a = vals[inst.data.bin.a.index()].scalar;
                    const b = vals[inst.data.bin.b.index()].scalar;
                    vals[iid.index()] = .{ .scalar = a +% b };
                },
                .ptr_to_int, .int_to_ptr => {
                    vals[iid.index()] = .{ .scalar = vals[inst.data.un.a.index()].scalar };
                },
                .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s => {
                    const a = vals[inst.data.bin.a.index()].scalar;
                    const b = vals[inst.data.bin.b.index()].scalar;
                    const bw: u7 = @intCast(inst.ty.bitSize(func.target));
                    const mask: u64 = switch (inst.ty) {
                        .i1 => 1,
                        .i8 => 0xff,
                        .i16 => 0xffff,
                        .i32 => 0xffff_ffff,
                        .i64 => 0xffff_ffff_ffff_ffff,
                        else => unreachable,
                    };
                    // Match `eval.zig` / x86_64 scalar shift semantics: 64-bit shifts mask
                    // count by 63 while narrower shifts (i8/i16/i32) mask count by 31; counts
                    // `>= bw` zero-fill for `.shl`/`.shr_u` and sign-fill for `.shr_s`.
                    const sh_mask: u64 = if (bw == 64) 63 else 31;
                    const amt: u6 = @intCast(b & sh_mask);
                    const r: u64 = switch (inst.op) {
                        .add => a +% b,
                        .sub => a -% b,
                        .mul => a *% b,
                        .bit_and => a & b,
                        .bit_or => a | b,
                        .bit_xor => a ^ b,
                        .shl => if (amt >= bw) 0 else (a & mask) << amt,
                        .shr_u => if (amt >= bw) 0 else (a & mask) >> amt,
                        .shr_s => blk_s: {
                            const sa = signExtendBits(a, bw);
                            break :blk_s if (amt >= bw)
                                (if (sa < 0) mask else 0)
                            else
                                @bitCast(sa >> amt);
                        },
                        else => unreachable,
                    };
                    vals[iid.index()] = .{ .scalar = r & mask };
                },
                .fadd, .fsub, .fmul => {
                    const a = vals[inst.data.bin.a.index()].scalar;
                    const b = vals[inst.data.bin.b.index()].scalar;
                    if (inst.ty == .f32) {
                        const fa: f32 = @bitCast(@as(u32, @truncate(a)));
                        const fb: f32 = @bitCast(@as(u32, @truncate(b)));
                        const fr: f32 = switch (inst.op) {
                            .fadd => fa + fb,
                            .fsub => fa - fb,
                            .fmul => fa * fb,
                            else => unreachable,
                        };
                        vals[iid.index()] = .{ .scalar = @as(u32, @bitCast(fr)) };
                    } else {
                        const fa: f64 = @bitCast(a);
                        const fb: f64 = @bitCast(b);
                        const fr: f64 = switch (inst.op) {
                            .fadd => fa + fb,
                            .fsub => fa - fb,
                            .fmul => fa * fb,
                            else => unreachable,
                        };
                        vals[iid.index()] = .{ .scalar = @bitCast(fr) };
                    }
                },
                .fma => {
                    const a = vals[inst.data.fma.a.index()].scalar;
                    const b = vals[inst.data.fma.b.index()].scalar;
                    const c = vals[inst.data.fma.c.index()].scalar;
                    if (inst.ty == .f32) {
                        const fa: f32 = @bitCast(@as(u32, @truncate(a)));
                        const fb: f32 = @bitCast(@as(u32, @truncate(b)));
                        const fc: f32 = @bitCast(@as(u32, @truncate(c)));
                        vals[iid.index()] = .{ .scalar = @as(u32, @bitCast(@mulAdd(f32, fa, fb, fc))) };
                    } else {
                        const fa: f64 = @bitCast(a);
                        const fb: f64 = @bitCast(b);
                        const fc: f64 = @bitCast(c);
                        vals[iid.index()] = .{ .scalar = @bitCast(@mulAdd(f64, fa, fb, fc)) };
                    }
                },
                .zext => {
                    vals[iid.index()] = .{ .scalar = vals[inst.data.un.a.index()].scalar };
                },
                .trunc => {
                    const dst_mask: u64 = switch (inst.ty) {
                        .i1 => 1,
                        .i8 => 0xff,
                        .i16 => 0xffff,
                        .i32 => 0xffff_ffff,
                        else => unreachable,
                    };
                    vals[iid.index()] = .{ .scalar = vals[inst.data.un.a.index()].scalar & dst_mask };
                },
                .ctz => {
                    const v = vals[inst.data.un.a.index()].scalar;
                    const res: u64 = switch (inst.ty) {
                        .i8 => @ctz(@as(u8, @truncate(v))),
                        .i16 => @ctz(@as(u16, @truncate(v))),
                        .i32 => @ctz(@as(u32, @truncate(v))),
                        .i64 => @ctz(v),
                        else => unreachable,
                    };
                    vals[iid.index()] = .{ .scalar = res };
                },
                .sext => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const src_bits: u7 = @intCast(src_ty.bitSize(func.target));
                    const dst_mask: u64 = switch (inst.ty) {
                        .i16 => 0xffff,
                        .i32 => 0xffff_ffff,
                        .i64 => 0xffff_ffff_ffff_ffff,
                        else => unreachable,
                    };
                    const sv: u64 = @bitCast(signExtendBits(vals[inst.data.un.a.index()].scalar, src_bits));
                    vals[iid.index()] = .{ .scalar = sv & dst_mask };
                },
                .icmp => {
                    const ic = inst.data.icmp;
                    const a = vals[ic.a.index()].scalar;
                    const b = vals[ic.b.index()].scalar;
                    const op_bits: u7 = @intCast(func.instConst(ic.a).ty.bitSize(func.target));
                    const sa = signExtendBits(a, op_bits);
                    const sb = signExtendBits(b, op_bits);
                    const res: bool = switch (ic.cond) {
                        .eq => a == b,
                        .ne => a != b,
                        .slt => sa < sb,
                        .sle => sa <= sb,
                        .sgt => sa > sb,
                        .sge => sa >= sb,
                        .ult => a < b,
                        .ule => a <= b,
                        .ugt => a > b,
                        .uge => a >= b,
                    };
                    vals[iid.index()] = .{ .scalar = @intFromBool(res) };
                },
                .fcmp => {
                    const fc = inst.data.fcmp;
                    const a = vals[fc.a.index()].scalar;
                    const b = vals[fc.b.index()].scalar;
                    const elem: ir.VecElem = if (func.instConst(fc.a).ty == .f32) .f32 else .f64;
                    vals[iid.index()] = .{ .scalar = @intFromBool(evalFCmpLane(elem, fc.cond, a, b)) };
                },
                .select => {
                    const sel = inst.data.select;
                    const take = (vals[sel.cond.index()].scalar & 1) != 0;
                    vals[iid.index()] = vals[(if (take) sel.t else sel.f).index()];
                },
                .bit_not => {
                    const mask = eval_mod.maskBits(std.math.maxInt(u64), inst.ty.bitSize(func.target));
                    vals[iid.index()] = .{ .scalar = (~vals[inst.data.un.a.index()].scalar) & mask };
                },
                .neg => {
                    const mask = eval_mod.maskBits(std.math.maxInt(u64), inst.ty.bitSize(func.target));
                    vals[iid.index()] = .{ .scalar = (0 -% vals[inst.data.un.a.index()].scalar) & mask };
                },
                .bitcast => {
                    vals[iid.index()] = vals[inst.data.un.a.index()];
                },
                .jmp => {
                    const dst = inst.data.jmp.target;
                    const args = func.extraInsts(inst.data.jmp.args);
                    var tmp: [16]VecEvalVal = undefined;
                    for (args, 0..) |a, idx| tmp[idx] = vals[a.index()];
                    const dst_params = func.blockConst(dst).params.items;
                    for (dst_params, 0..) |p, idx| vals[p.index()] = tmp[idx];
                    cur_bb = dst;
                    break;
                },
                .br_if => {
                    const p = func.getBrIf(inst.data.br_if.payload);
                    const take = (vals[inst.data.br_if.cond.index()].scalar & 1) != 0;
                    const dst = if (take) p.then_bb else p.else_bb;
                    const args = func.extraInsts(if (take) p.then_args else p.else_args);
                    var tmp: [16]VecEvalVal = undefined;
                    for (args, 0..) |a, idx| tmp[idx] = vals[a.index()];
                    const dst_params = func.blockConst(dst).params.items;
                    for (dst_params, 0..) |dp, idx| vals[dp.index()] = tmp[idx];
                    cur_bb = dst;
                    break;
                },
                .ret => {
                    const rvals = func.extraInsts(inst.data.ret.vals);
                    return if (rvals.len > 0) vals[rvals[0].index()].scalar else 0;
                },
                else => unreachable,
            }
        }
    }
    unreachable;
}

pub fn countBlockSpillEdits(vfunc: *const mach.VFunc, alloc: *const regalloc.AllocResult, bid: mach.MBlockId) usize {
    var count: usize = 0;
    const blk = vfunc.blockConst(bid);
    for (blk.insts.items) |iid| {
        for (alloc.beforeInstEdits(iid)) |ed| {
            if (ed == .load_spill or ed == .store_spill) count += 1;
        }
        for (alloc.afterInstEdits(iid)) |ed| {
            if (ed == .load_spill or ed == .store_spill) count += 1;
        }
    }
    return count;
}

pub fn defaultTestCacheConfig() func_cache.CacheConfig {
    return .{
        .compiler_version = "0.17.0-zest-test",
        .mir_schema_hash = @splat(0x5a),
        .optimize_mode = .fast,
        .pic = false,
        .strip = false,
        .any_error_tracing = false,
        .allow_jump_table = true,
        .needs_stack_probe = false,
        .arch = .x86_64,
        .os_tag = .linux,
        .abi = .gnu,
        .ofmt = .elf,
        .cpu_features = .empty,
        .vec_cfg = .{
            .vec_bytes = 32,
            .unroll_factor = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_float_vec = true,
            .has_int_minmax = true,
            .has_load_ext = true,
            .has_fma = true,
            .has_vselect = true,
        },
        .isel_opts = .{
            .any_error_tracing = false,
            .has_lzcnt = true,
            .has_bmi = true,
            .has_bmi2 = true,
            .has_popcnt = true,
            .has_ssse3 = true,
            .has_sse4_1 = true,
            .has_avx = true,
            .has_avx2 = true,
            .has_fma = true,
            .needs_stack_probe = false,
        },
    };
}

pub fn buildCacheTestFunc(
    gpa: std.mem.Allocator,
    nav_a: u32,
    nav_b: u32,
    const_val: u64,
    slot_size: u32,
    call_cc: u8,
    nocapture_mask: u32,
) !Func {
    var f = Func.init("cache_test_fn", .{ .ptr_bits = 64, .endian = .little });
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const s0 = try f.addSlot(gpa, .{ .size = slot_size, .alignment = 8 });
    const uav0 = try f.addUav(gpa, 1111, 2222);
    const bb0 = try f.addBlock(gpa);
    const p0 = try f.addBlockParam(gpa, bb0, .i64);
    const c = try f.addIconst(gpa, bb0, .i64, const_val);
    const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
    const up = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
    const np = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = nav_a } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = p0, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const r_call = try f.addCall(gpa, bb0, .i64, .nav, nav_b, call_cc, &.{ c, up, np });
    f.instPtr(r_call).data.call.nocapture_mask = nocapture_mask;
    _ = try f.addRet(gpa, bb0, &.{r_call});
    return f;
}

pub fn defaultA64TestCacheConfig() func_cache.CacheConfig {
    return .{
        .compiler_version = "0.17.1-zest-a64-test",
        .mir_schema_hash = @splat(0xa6),
        .optimize_mode = .fast,
        .pic = true,
        .strip = false,
        .any_error_tracing = false,
        .allow_jump_table = true,
        .needs_stack_probe = false,
        .arch = .aarch64,
        .os_tag = .macos,
        .abi = .none,
        .ofmt = .macho,
        .cpu_features = std.Target.aarch64.featureSet(&.{ .fp_armv8, .neon }),
        .vec_cfg = .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_float_vec = true,
            .has_int_minmax = true,
            .has_load_ext = true,
            .has_fma = true,
            .has_vselect = true,
        },
        .isel_opts = .{
            .any_error_tracing = false,
            .has_lzcnt = false,
            .has_bmi = false,
            .has_bmi2 = false,
            .has_popcnt = false,
            .has_ssse3 = false,
            .has_sse4_1 = false,
            .has_avx = false,
            .has_avx2 = false,
            .has_fma = false,
            .needs_stack_probe = false,
        },
    };
}

pub fn buildA64CacheTestFunc(
    gpa: std.mem.Allocator,
    nav_local: u32,
    nav_ext: u32,
    is_ext_second: bool,
    uav_val: u32,
    uav_ty: u32,
    lazy_kind: u8,
    lazy_ty: u32,
) !Func {
    var f = Func.init("a64_cache_test_fn", .{ .ptr_bits = 64, .endian = .little });
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const uav0 = try f.addUav(gpa, uav_val, uav_ty);
    const lazy0 = try f.addLazySym(gpa, lazy_kind, lazy_ty);
    const ext0 = try f.addExternSym(gpa, "__addtf3");
    const bb0 = try f.addBlock(gpa);
    const p0 = try f.addBlockParam(gpa, bb0, .i64);
    const n_loc = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{
        .sym = .{ .kind = .nav, .id = nav_local, .is_extern = false },
    });
    const n_ext = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{
        .sym = .{ .kind = .nav, .id = nav_ext, .is_extern = is_ext_second },
    });
    const u_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{
        .sym = .{ .kind = .uav, .id = uav0 },
    });
    const l_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{
        .sym = .{ .kind = .lazy_sym, .id = lazy0 },
    });
    const call_r = try f.addCall(gpa, bb0, .i64, .extern_sym, ext0, 0, &.{ p0, n_loc, n_ext, u_ptr, l_ptr });
    _ = try f.addRet(gpa, bb0, &.{call_r});
    return f;
}
