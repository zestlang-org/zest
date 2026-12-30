//! Unit tests for `arch/aarch64/emit_mir.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const InternPool = @import("../../../InternPool.zig");
const link = @import("../../../link.zig");
const Mir = @import("../../../codegen/aarch64/Mir.zig");
const encoding = @import("../../../codegen/aarch64/encoding.zig");
const Instruction = encoding.Instruction;
const Register = encoding.Register;
const ConditionCode = encoding.ConditionCode;
const MoveWideHw = Instruction.DataProcessingImmediate.MoveWideImmediate.Hw;

const ir = @import("../../ir.zig");
const mach = @import("../../mach.zig");
const mach_licm = @import("../../mach_licm.zig");
const regalloc = @import("../../regalloc.zig");
const a64_target = @import("target.zig");
const a64_isel = @import("isel.zig");
const frame_layout = @import("frame_layout.zig");
const emit_mir = @import("emit_mir.zig");

const emitMir = emit_mir.emitMir;
const EmitError = emit_mir.EmitError;
const EmitResult = emit_mir.EmitResult;
const Emitter = emit_mir.Emitter;
const A64Op = a64_isel.A64Op;
const IselResult = a64_isel.IselResult;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MBlockId = mach.MBlockId;
const PhysReg = mach.PhysReg;
const RegClass = mach.RegClass;

// ============================================================================
// Direct `emitMir` unit tests (Adversarial Review Round 1 TDD)
// ============================================================================

const cfg_mod = @import("../../cfg.zig");

fn bodyFwdAt(mir: *const Mir, fwd_idx: usize) Instruction {
    return mir.body[mir.body.len - 1 - fwd_idx];
}

test "AArch64 emitMir: memmove branch offsets target exact backward/done labels" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("t_memmove", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const src = try f.addBlockParam(gpa, bb0, .ptr);
    const len = try f.addBlockParam(gpa, bb0, .i64);
    _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
        .dst = dst,
        .src_or_byte = src,
        .len = len,
        .flags = ir.MemFlags.fromAlign(1),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Header: [0..3) staging (x16, x17, x11), [3] cbz x11 -> done, [4] sub x9, x16, x17,
    // [5] cbz x9 -> done, [6] subs xzr, x9, x11, [7] b.lo bwd_start.
    // Forward path: 32B NEON `ldp/stp q30, q31` loop + tbz tail + `b done`.
    // Backward path: `add x16, x16, x11; add x17, x17, x11` + 32B NEON pre-index loop + tbz tail.
    const done_idx = res.mir.body.len;
    const cbz_len_idx: usize = 3;
    const cbz_eq_idx: usize = 5;
    const blo_bwd_idx: usize = 7;

    // Locate `b done` immediately before `add x16, x16, x11` (start of backward path).
    const add_dst_len = Instruction.add(.x16, .x16, .{ .register = .x11 });
    var bwd_start_idx: ?usize = null;
    for (0..done_idx) |i| {
        if (instWord(bodyFwdAt(&res.mir, i)) == instWord(add_dst_len)) {
            bwd_start_idx = i;
            break;
        }
    }
    try testing.expect(bwd_start_idx != null);
    const b_done_idx = bwd_start_idx.? - 1;

    try testing.expectEqual(Instruction.cbz(.x11, @intCast((done_idx - cbz_len_idx) * 4)), bodyFwdAt(&res.mir, cbz_len_idx));
    try testing.expectEqual(Instruction.cbz(.x9, @intCast((done_idx - cbz_eq_idx) * 4)), bodyFwdAt(&res.mir, cbz_eq_idx));
    try testing.expectEqual(Instruction.@"b."(.lo, @intCast((bwd_start_idx.? - blo_bwd_idx) * 4)), bodyFwdAt(&res.mir, blo_bwd_idx));
    try testing.expectEqual(Instruction.b(@intCast((done_idx - b_done_idx) * 4)), bodyFwdAt(&res.mir, b_done_idx));
}

test "AArch64 emitMir: memset stages val into w17 so len_r in x9 is never clobbered" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("t_memset_x9", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i8);
    const len = try f.addBlockParam(gpa, bb0, .i64);
    _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
        .dst = dst,
        .src_or_byte = val,
        .len = len,
        .flags = ir.MemFlags.fromAlign(1),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    // Force `memset`'s `len` operand (`operand_regs[5]`) to `x9` to reproduce the clobber hazard.
    const memset_vi = isel_res.vfunc.insts.items[1];
    try testing.expectEqual(@backingInt(A64Op.memset), memset_vi.arch_op);
    alloc.operand_regs[memset_vi.operands.start + 2] = a64_target.gp.x9;

    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Must stage `val` into `w17` (NOT `w9`), read `x9` into `x11` intact, then broadcast via `dup v30.16b, w17`!
    try testing.expectEqual(Instruction.orr(.w17, .wzr, .{ .register = .w1 }), bodyFwdAt(&res.mir, 1));
    try testing.expectEqual(Instruction.orr(.x11, .xzr, .{ .register = .x9 }), bodyFwdAt(&res.mir, 2));
    try testing.expectEqual(Instruction.dup(Register.Alias.v30.@"16b"(), .w17), bodyFwdAt(&res.mir, 4));
}

test "AArch64 emitMir: i8/i16 rotl/rotr safe when wd == wn" {
    const testing = std.testing;
    const gpa = testing.allocator;

    for ([_]ScalarType{ .i8, .i16 }) |ty| {
        for ([_]ir.Opcode{ .rotl, .rotr }) |op| {
            var f = ir.Func.init("t_rot_alias", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const v = try f.addBlockParam(gpa, bb0, ty);
            const amt = try f.addBlockParam(gpa, bb0, ty);
            const r = try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = v, .b = amt } });
            _ = try f.addRet(gpa, bb0, &.{r});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);

            // Force `wd == wn == x0` on the rotate instruction!
            const rot_vi = isel_res.vfunc.insts.items[1];
            alloc.operand_regs[rot_vi.operands.start + 0] = a64_target.gp.x0;
            alloc.operand_regs[rot_vi.operands.start + 1] = a64_target.gp.x0;
            alloc.operand_regs[rot_vi.operands.start + 2] = a64_target.gp.x1;

            var res = try emitMir(gpa, &f, &isel_res, &alloc);
            defer res.mir.deinit(gpa);

            // Verify `w0` (`wn`) is ONLY read by instruction 0 (initial normalization into `w16`),
            // and never read again after `w0` (`wd`) is written!
            var wrote_w0 = false;
            for (0..res.mir.body.len) |fi| {
                const inst = bodyFwdAt(&res.mir, fi);
                const bits: u32 = @bitCast(inst);
                const rd: u5 = @truncate(bits);
                const rn: u5 = @truncate(bits >> 5);
                if (wrote_w0) {
                    // After `w0` is written, the only valid read of `w0` is final self-masking `ubfm w0, w0, ...`.
                    try testing.expect(fi == res.mir.body.len - 1);
                }
                if (rd == 0) wrote_w0 = true;
                _ = rn;
            }
            try testing.expect(wrote_w0);
        }
    }
}

test "AArch64 emitMir: bit_not on i1 masks upper bits to canonical 0/1" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("t_not_i1", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i1);
    const bb0 = try f.addBlock(gpa);
    const b = try f.addBlockParam(gpa, bb0, .i1);
    const nb = try f.appendInst(gpa, bb0, .bit_not, .i1, .{ .un = .{ .a = b } });
    _ = try f.addRet(gpa, bb0, &.{nb});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Must emit `orn w0, wzr, w0` followed by 1-bit mask `ubfm w0, w0, #0, #0`!
    try testing.expectEqual(@as(usize, 2), res.mir.body.len);
    try testing.expectEqual(Instruction.orn(.w0, .wzr, .{ .register = .w0 }), bodyFwdAt(&res.mir, 0));
    try testing.expectEqual(Instruction.ubfm(.w0, .w0, .{ .immr = 0, .imms = 0, .N = .word }), bodyFwdAt(&res.mir, 1));
}

test "AArch64 emitMir: emitCmpRegs normalizes rhs into w17 before overwriting w16" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("t_cmp_x16", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i1);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i8);
    const b = try f.addBlockParam(gpa, bb0, .i8);
    const c = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
    _ = try f.addRet(gpa, bb0, &.{c});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    // Force `rhs` (`operand_regs[icmp.start + 2]`) to `x16` (`raScratch`)!
    const cmp_vi = isel_res.vfunc.insts.items[1];
    alloc.operand_regs[cmp_vi.operands.start + 2] = a64_target.gp.x16;

    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Instruction 0 MUST read `w16` into `w17` BEFORE instruction 1 writes `w16`!
    try testing.expectEqual(Instruction.ubfm(.w17, .w16, .{ .immr = 0, .imms = 7, .N = .word }), bodyFwdAt(&res.mir, 0));
    try testing.expectEqual(Instruction.ubfm(.w16, .w0, .{ .immr = 0, .imms = 7, .N = .word }), bodyFwdAt(&res.mir, 1));
}

// ============================================================================
// NEON `emitMir` unit tests
// ============================================================================

const vec_loop_mod = @import("../../vec_loop.zig");
const simplify_cfg_mod = @import("../../simplify_cfg.zig");
const mach_licm_mod = @import("../../mach_licm.zig");

fn instWord(inst: Instruction) u32 {
    return @bitCast(inst);
}

const EmittedTestFunc = struct {
    isel: IselResult,
    alloc: regalloc.AllocResult,
    mir: Mir,
};

fn emitTestFuncOpts(
    gpa: Allocator,
    f: *const ir.Func,
    opts: a64_isel.IselOptions,
) !EmittedTestFunc {
    var cfg = try cfg_mod.Cfg.compute(gpa, f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, f, &cfg, opts);
    errdefer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    errdefer alloc.deinit(gpa);
    var res = try emitMir(gpa, f, &isel_res, &alloc);
    errdefer res.mir.deinit(gpa);
    return .{ .isel = isel_res, .alloc = alloc, .mir = res.mir };
}

fn emitTestFunc(gpa: Allocator, f: *const ir.Func) !EmittedTestFunc {
    return emitTestFuncOpts(gpa, f, .{});
}

fn findOp(vf: *const mach.VFunc, target_op: A64Op) ?mach.VInst {
    for (vf.insts.items) |vi| {
        if (@as(A64Op, @fromBackingInt(vi.arch_op)) == target_op) return vi;
    }
    return null;
}

test "AArch64 emitMir NEON: vzero, vsplat, vbin (incl. i64 minmax alias & disjoint), vreduce, vextract/vinsert" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. `vzero` direct + remat emits `movi vD.16b, #0`.
    {
        var f = ir.Func.init("t_vzero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vz = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vz, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const v0 = bodyFwdAt(&e.mir, 0);
        try testing.expectEqual(@as(u32, 0x4f00_e400), instWord(v0) & 0xffff_ffe0);
        // Also check `emitRemat` directly.
        var layout = try frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);
        var em: Emitter = .{ .gpa = gpa, .ssa_func = &f, .isel = &e.isel, .alloc = &e.alloc, .layout = &layout };
        defer em.deinit();
        const vz_vid = mach.VInstId.fromIndex(1);
        try em.emitRemat(vz_vid, a64_target.fp.v5);
        try testing.expectEqual(Instruction.movi(Register.Alias.v5.@"16b"(), 0, .{ .lsl = 0 }), em.body_fwd.items[0]);
    }

    // 2. `vsplat` for all 6 element types.
    inline for ([_]ir.VecElem{ .i8, .i16, .i32, .i64, .f32, .f64 }) |elem| {
        var f = ir.Func.init("t_vsplat", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const s = try f.addBlockParam(gpa, bb0, elem.scalarType());
        const vs = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = elem, .a = s } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vs, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expect(e.mir.body.len == 2);
        const dup_w = instWord(bodyFwdAt(&e.mir, 0));
        // `DUP (general)` has bits 31..21 = 0x4e00_0000 >> 21, `imm4` = 0001; `DUP (element)` has `imm4` = 0000.
        try testing.expectEqual(@as(u32, 0x4e00_0400), dup_w & 0xffe0_0400);
    }

    // 3. `vbin` `i64` minmax: disjoint `dst != lhs && dst != rhs` omits trailing `orr`; aliased `dst == lhs` uses `v30`.
    for ([_]ir.VecBinOp{ .smin, .smax, .umin, .umax }) |vop| {
        var f = ir.Func.init("t_vbin_i64_mm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = vop, .elem = .i64, .a = va, .b = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vc, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vbin).?;

        // Disjoint: `dst = v4, lhs = v1, rhs = v2` -> `ldp q, cmgt/cmhi, bsl, store` => 4 instructions (NO trailing orr!).
        e.alloc.operand_regs[vi.operands.start + 0] = a64_target.fp.v4;
        e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v1;
        e.alloc.operand_regs[vi.operands.start + 2] = a64_target.fp.v2;
        var res_d = try emitMir(gpa, &f, &e.isel, &e.alloc);
        defer res_d.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 4), res_d.mir.body.len);
        try testing.expectEqual(@as(u32, 4), instWord(bodyFwdAt(&res_d.mir, 1)) & 0x1f);
        try testing.expectEqual(Instruction.bsl(Register.Alias.v4.@"16b"(), Register.Alias.v1.@"16b"(), Register.Alias.v2.@"16b"()), bodyFwdAt(&res_d.mir, 2));

        // Aliased: `dst = v1, lhs = v1, rhs = v2` -> 3 instructions via `v30` (`cmgt`/`cmhi` + `bsl` + `orr`)!
        e.alloc.operand_regs[vi.operands.start + 0] = a64_target.fp.v1;
        var res_a = try emitMir(gpa, &f, &e.isel, &e.alloc);
        defer res_a.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 5), res_a.mir.body.len);
        try testing.expectEqual(@as(u32, 30), instWord(bodyFwdAt(&res_a.mir, 1)) & 0x1f);
        try testing.expectEqual(Instruction.bsl(Register.Alias.v30.@"16b"(), Register.Alias.v1.@"16b"(), Register.Alias.v2.@"16b"()), bodyFwdAt(&res_a.mir, 2));
        try testing.expectEqual(Instruction.orr(Register.Alias.v1.@"16b"(), Register.Alias.v30.@"16b"(), .{ .register = Register.Alias.v30.@"16b"() }), bodyFwdAt(&res_a.mir, 3));
    }

    // 4. `vbin` remaining integer & float ops.
    {
        const Spec = struct { op: ir.VecBinOp, elem: ir.VecElem, expect_mask: u32, expect_val: u32 };
        const specs = [_]Spec{
            .{ .op = .add, .elem = .i8, .expect_mask = 0xffe0_fc00, .expect_val = 0x4e20_8400 },
            .{ .op = .sub, .elem = .i16, .expect_mask = 0xffe0_fc00, .expect_val = 0x6e60_8400 },
            .{ .op = .mul, .elem = .i32, .expect_mask = 0xffe0_fc00, .expect_val = 0x4ea0_9c00 },
            .{ .op = .smin, .elem = .i16, .expect_mask = 0xffe0_fc00, .expect_val = 0x4e60_6c00 },
            .{ .op = .smax, .elem = .i32, .expect_mask = 0xffe0_fc00, .expect_val = 0x4ea0_6400 },
            .{ .op = .umin, .elem = .i8, .expect_mask = 0xffe0_fc00, .expect_val = 0x6e20_6c00 },
            .{ .op = .umax, .elem = .i16, .expect_mask = 0xffe0_fc00, .expect_val = 0x6e60_6400 },
            .{ .op = .add, .elem = .f32, .expect_mask = 0xffe0_fc00, .expect_val = 0x4e20_d400 },
            .{ .op = .sub, .elem = .f64, .expect_mask = 0xffe0_fc00, .expect_val = 0x4ee0_d400 },
            .{ .op = .mul, .elem = .f64, .expect_mask = 0xffe0_fc00, .expect_val = 0x6e60_dc00 },
        };
        for (specs) |sp| {
            var f = ir.Func.init("t_vbin", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr);
            const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
            const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
            const vc = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = sp.op, .elem = sp.elem, .a = va, .b = vb } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vc, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
            _ = try f.addRet(gpa, bb0, &.{});
            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            // Adjacent 16B loads coalesce into 1 `ldp q`, so `vbin` sits at index 1.
            try testing.expectEqual(sp.expect_val, instWord(bodyFwdAt(&e.mir, 1)) & sp.expect_mask);
        }
    }

    // 5. `vreduce` across all 8 `VecRedOp`s and all 4 integer widths (`i8..i64`).
    for ([_]ir.VecElem{ .i8, .i16, .i32, .i64 }) |elem| {
        for ([_]ir.VecRedOp{ .add, .bit_and, .bit_or, .bit_xor, .smin, .smax, .umin, .umax }) |rop| {
            var f = ir.Func.init("t_vred", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, elem.scalarType());
            const bb0 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr);
            const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
            const r = try f.appendInst(gpa, bb0, .vreduce, elem.scalarType(), .{ .vred = .{ .op = rop, .elem = elem, .a = v } });
            _ = try f.addRet(gpa, bb0, &.{r});
            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            try testing.expect(e.mir.body.len >= 3);
            if (rop == .add and elem == .i64) {
                try testing.expectEqual(Instruction.addp(Register.Alias.v30.d(), Register.Alias.v0.@"2d"(), .scalar), bodyFwdAt(&e.mir, 1));
            } else if (rop == .smax and elem == .i32) {
                try testing.expectEqual(@as(u32, 0x4eb0_a81e), instWord(bodyFwdAt(&e.mir, 1))); // smaxv s30, v0.4s
            } else if (rop == .umin and elem == .i8) {
                try testing.expectEqual(@as(u32, 0x6e31_a81e), instWord(bodyFwdAt(&e.mir, 1))); // uminv b30, v0.16b
            } else if (rop == .bit_xor and elem == .i8) {
                // Must end with byte zero-mask `ubfm w0, w0, #0, #7`.
                try testing.expectEqual(Instruction.ubfm(.w0, .w0, .{ .immr = 0, .imms = 7, .N = .word }), bodyFwdAt(&e.mir, e.mir.body.len - 1));
            }
        }
    }

    // 6. `vextract` (incl. `lane == 0` float self-extract no-op) & `vinsert` (incl. `dst != vec && dst == val` on float).
    {
        var f = ir.Func.init("t_vext_f64_noop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const x = try f.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 0, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{x});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vextract).?;
        e.alloc.operand_regs[vi.operands.start + 0] = a64_target.fp.v0;
        e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v0;
        var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
        defer res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), res.mir.body.len);
    }
    {
        var f = ir.Func.init("t_vins_f32_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .f32);
        const vec = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const ins = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .elem = .f32, .lane = 2, .vec = vec, .val = val } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = ins, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vinsert).?;
        // Force `dst == val == v0` and `vec == v2` (`dst != vec && dst == val`).
        e.alloc.operand_regs[vi.operands.start + 0] = a64_target.fp.v0;
        e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v2;
        e.alloc.operand_regs[vi.operands.start + 2] = a64_target.fp.v0;
        var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
        defer res.mir.deinit(gpa);
        // load, orr v30<-v0, orr v0<-v2, ins v0.s[2]<-v30.s[0], store => 5 insts.
        try testing.expectEqual(@as(usize, 5), res.mir.body.len);
        try testing.expectEqual(Instruction.orr(Register.Alias.v30.@"16b"(), Register.Alias.v0.@"16b"(), .{ .register = Register.Alias.v0.@"16b"() }), bodyFwdAt(&res.mir, 1));
        try testing.expectEqual(Instruction.orr(Register.Alias.v0.@"16b"(), Register.Alias.v2.@"16b"(), .{ .register = Register.Alias.v2.@"16b"() }), bodyFwdAt(&res.mir, 2));
        try testing.expectEqual(Instruction.ins(
            .{ .alias = .v0, .format = .{ .element = .{ .size = .single, .index = 2 } } },
            .{ .alias = .v30, .format = .{ .element = .{ .size = .single, .index = 0 } } },
        ), bodyFwdAt(&res.mir, 3));
    }
}

test "AArch64 emitMir NEON: all 6 vload_ext pairs, vfma/vselect/vcmp aliasing, 16B move/spill/mem" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. All 6 widening pairs (signed & unsigned) + unsigned/unscaled/large offsets.
    const Pair = struct { src: ir.VecElem, dst: ir.VecElem, steps: usize };
    const pairs = [_]Pair{
        .{ .src = .i8, .dst = .i16, .steps = 1 },
        .{ .src = .i8, .dst = .i32, .steps = 2 },
        .{ .src = .i8, .dst = .i64, .steps = 3 },
        .{ .src = .i16, .dst = .i32, .steps = 1 },
        .{ .src = .i16, .dst = .i64, .steps = 2 },
        .{ .src = .i32, .dst = .i64, .steps = 1 },
    };
    const offs = [_]i32{ 16, -7, 40001 };
    for (pairs) |pair| {
        for ([_]bool{ false, true }) |signed| {
            for (offs) |off| {
                var f = ir.Func.init("t_vload_ext", .{ .ptr_bits = 64, .endian = .little });
                defer f.deinit(gpa);
                const bb0 = try f.addBlock(gpa);
                const p = try f.addBlockParam(gpa, bb0, .ptr);
                const vl = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
                    .src_elem = pair.src,
                    .dst_elem = pair.dst,
                    .signed = signed,
                    .flags = ir.MemFlags.fromAlign(1),
                    .ptr = p,
                    .off = off,
                } });
                _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vl, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
                _ = try f.addRet(gpa, bb0, &.{});
                var e = try emitTestFunc(gpa, &f);
                defer {
                    e.mir.deinit(gpa);
                    e.alloc.deinit(gpa);
                    e.isel.deinit(gpa);
                }
                // Check `sshll`/`ushll #0` widening opcode prefix sits immediately before the final `str q`.
                const want_hi: u32 = if (signed) 0x0f00_a400 else 0x2f00_a400;
                const base_idx = e.mir.body.len - 1 - pair.steps;
                for (0..pair.steps) |s_i| {
                    const w = instWord(bodyFwdAt(&e.mir, base_idx + s_i));
                    try testing.expectEqual(want_hi, w & 0xffc0_fc00);
                }
                // For large offset `40001` (> 32760), `x17` scratch materialization precedes the load.
                if (off == 40001) {
                    try testing.expect(base_idx >= 3);
                }
            }
        }
    }

    // 2. `vfma` forced aliasing (`dst == a` and `dst == b`) stages `c` in `v30`.
    {
        var f = ir.Func.init("t_vfma_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        const fm = try f.appendInst(gpa, bb0, .vfma, .v128, .{ .vfma = .{ .elem = .f32, .a = va, .b = vb, .c = vc } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = fm, .off = 48, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vfma).?;
        for ([_]struct { d: mach.PhysReg, a: mach.PhysReg, b: mach.PhysReg, c: mach.PhysReg }{
            .{ .d = a64_target.fp.v1, .a = a64_target.fp.v1, .b = a64_target.fp.v2, .c = a64_target.fp.v3 },
            .{ .d = a64_target.fp.v2, .a = a64_target.fp.v1, .b = a64_target.fp.v2, .c = a64_target.fp.v3 },
        }) |case| {
            e.alloc.operand_regs[vi.operands.start + 0] = case.d;
            e.alloc.operand_regs[vi.operands.start + 1] = case.a;
            e.alloc.operand_regs[vi.operands.start + 2] = case.b;
            e.alloc.operand_regs[vi.operands.start + 3] = case.c;
            var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
            defer res.mir.deinit(gpa);
            // ldp q + ldr q (2 load insts), orr v30<-v3, fmla v30, v1, v2, orr dst<-v30, store => 6 insts.
            try testing.expectEqual(@as(usize, 6), res.mir.body.len);
            try testing.expectEqual(Instruction.orr(Register.Alias.v30.@"16b"(), Register.Alias.v3.@"16b"(), .{ .register = Register.Alias.v3.@"16b"() }), bodyFwdAt(&res.mir, 2));
            try testing.expectEqual(@as(u32, 0x4e22_cc3e), instWord(bodyFwdAt(&res.mir, 3))); // fmla v30.4s, v1.4s, v2.4s
        }
    }

    // 3. `vselect` forced aliasing (`dst == t` and `dst == f`) stages `mask` in `v30`.
    {
        var f = ir.Func.init("t_vsel_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vm = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vt = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vf = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        const vs = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .i32, .mask = vm, .t = vt, .f = vf } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vs, .off = 48, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vselect).?;
        for ([_]mach.PhysReg{ a64_target.fp.v2, a64_target.fp.v3 }) |dst_r| {
            e.alloc.operand_regs[vi.operands.start + 0] = dst_r;
            e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v1;
            e.alloc.operand_regs[vi.operands.start + 2] = a64_target.fp.v2;
            e.alloc.operand_regs[vi.operands.start + 3] = a64_target.fp.v3;
            var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
            defer res.mir.deinit(gpa);
            try testing.expectEqual(@as(usize, 6), res.mir.body.len);
            try testing.expectEqual(Instruction.orr(Register.Alias.v30.@"16b"(), Register.Alias.v1.@"16b"(), .{ .register = Register.Alias.v1.@"16b"() }), bodyFwdAt(&res.mir, 2));
            try testing.expectEqual(Instruction.bsl(Register.Alias.v30.@"16b"(), Register.Alias.v2.@"16b"(), Register.Alias.v3.@"16b"()), bodyFwdAt(&res.mir, 3));
        }
    }

    // 4. All 10 `ICmpCond` & all 14 `FCmpCond` `vcmp` ops (plus forced `dst == lhs`/`rhs` on compound FP preds).
    inline for ([_]ICmpCond{ .eq, .ne, .slt, .sle, .sgt, .sge, .ult, .ule, .ugt, .uge }) |ic| {
        var f = ir.Func.init("t_vcmp_i", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .i32, .is_float = false, .cond = @backingInt(ic), .a = va, .b = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vc, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, if (ic == .ne) 4 else 3), e.mir.body.len);
    }
    inline for ([_]FCmpCond{ .oeq, .one, .olt, .ole, .ogt, .oge, .ord, .ueq, .une, .ult, .ule, .ugt, .uge, .uno }) |fc| {
        var f = ir.Func.init("t_vcmp_f", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .f64, .is_float = true, .cond = @backingInt(fc), .a = va, .b = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vc, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const vi = findOp(&e.isel.vfunc, .vcmp).?;
        const is_compound = (fc == .one or fc == .ord or fc == .uno or fc == .ueq);
        if (is_compound) {
            for ([_]mach.PhysReg{ a64_target.fp.v1, a64_target.fp.v2 }) |dst_r| {
                e.alloc.operand_regs[vi.operands.start + 0] = dst_r;
                e.alloc.operand_regs[vi.operands.start + 1] = a64_target.fp.v1;
                e.alloc.operand_regs[vi.operands.start + 2] = a64_target.fp.v2;
                var res = try emitMir(gpa, &f, &e.isel, &e.alloc);
                defer res.mir.deinit(gpa);
                // Adjacent 16B loads coalesce into 1 `ldp q` at index 0; first compare writes `v30` at index 1.
                try testing.expectEqual(@as(u32, 30), instWord(bodyFwdAt(&res.mir, 1)) & 0x1f);
                try testing.expectEqual(@as(u32, dst_r.index()), instWord(bodyFwdAt(&res.mir, 2)) & 0x1f);
                const r_d = if (dst_r == a64_target.fp.v1) Register.Alias.v1.@"16b"() else Register.Alias.v2.@"16b"();
                try testing.expectEqual(Instruction.orr(r_d, r_d, .{ .register = Register.Alias.v30.@"16b"() }), bodyFwdAt(&res.mir, 3));
            }
        }
    }

    // 5. 16-byte `emitEdit(.move_reg)`, `emitSpLoad`/`emitSpStore` (`<= 65520` and `> 65520`), and `v128` `load`/`store` offsets.
    {
        var f = ir.Func.init("t_v128_mem_edits", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        const v1 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = -16, .flags = ir.MemFlags.fromAlign(16) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 70000, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v0, .off = 64, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v1, .off = -32, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v2, .off = 70016, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Check `ldr q` unsigned, `ldur q` unscaled, `add`/`mov`+`ldr q` large offset.
        try testing.expectEqual(Instruction.ldr(Register.Alias.v0.q(), .{ .unsigned_offset = .{ .base = .x0, .offset = 32 } }), bodyFwdAt(&e.mir, 0));
        try testing.expectEqual(Instruction.ldur(Register.Alias.v1.q(), .x0, -16), bodyFwdAt(&e.mir, 1));
        var layout = try frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);
        var em: Emitter = .{ .gpa = gpa, .ssa_func = &f, .isel = &e.isel, .alloc = &e.alloc, .layout = &layout };
        defer em.deinit();
        try em.emitEdit(.{ .move_reg = .{ .class = .fp, .dst = a64_target.fp.v4, .src = a64_target.fp.v2, .byte_size = 16 } });
        try testing.expectEqual(Instruction.orr(Register.Alias.v4.@"16b"(), Register.Alias.v2.@"16b"(), .{ .register = Register.Alias.v2.@"16b"() }), em.body_fwd.items[0]);
        try em.emitSpLoad(.fp, a64_target.fp.v3, 16, 65520);
        try testing.expectEqual(Instruction.ldr(Register.Alias.v3.q(), .{ .unsigned_offset = .{ .base = .sp, .offset = 65520 } }), em.body_fwd.items[1]);
        try em.emitSpStore(.fp, a64_target.fp.v3, 16, 65520);
        try testing.expectEqual(Instruction.str(Register.Alias.v3.q(), .{ .unsigned_offset = .{ .base = .sp, .offset = 65520 } }), em.body_fwd.items[2]);
        const pre_large = em.body_fwd.items.len;
        try em.emitSpLoad(.fp, a64_target.fp.v3, 16, 65536);
        try testing.expectEqual(Instruction.ldr(Register.Alias.v3.q(), .{ .base = .x17 }), em.body_fwd.items[em.body_fwd.items.len - 1]);
        try testing.expect(em.body_fwd.items.len - pre_large >= 3);
        const pre_large_s = em.body_fwd.items.len;
        try em.emitSpStore(.fp, a64_target.fp.v3, 16, 65536);
        try testing.expectEqual(Instruction.str(Register.Alias.v3.q(), .{ .base = .x17 }), em.body_fwd.items[em.body_fwd.items.len - 1]);
        try testing.expect(em.body_fwd.items.len - pre_large_s >= 3);
    }
}

test "AArch64 emitMir NEON: full vec_loop -> emitMir (red, saxpy fma, SLP dot, vload_ext+vselect) and q spill across call" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const neon_cfg: vec_loop_mod.VecConfig = .{
        .vec_bytes = 16,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
    };

    // 1. Reduction (`i32` add).
    {
        var f = ir.Func.init("t_vl_red", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        const z32 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, z32 });
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const acc_n = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = ld } });
        const iv_n = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_n, acc_n });
        _ = try f.addRet(gpa, bb_exit, &.{acc});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop_mod.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);
        _ = try simplify_cfg_mod.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, &f);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm_mod.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var res = try emitMir(gpa, &f, &isel_res, &alloc);
        defer res.mir.deinit(gpa);
        var saw_addv = false;
        for (res.mir.body) |inst| {
            if ((instWord(inst) & 0xffff_fc00) == 0x4eb1_b800) saw_addv = true; // addv s*, v*.4s
        }
        try testing.expect(saw_addv);
    }

    // 2. `f32` SAXPY FMA.
    {
        var f = ir.Func.init("t_vl_saxpy", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .ptr);
        const y = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.addBlockParam(gpa, bb0, .f32);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const px = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x, .b = off } });
        const py = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = y, .b = off } });
        const lx = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = px, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const ly = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = py, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const fm = try f.appendInst(gpa, bb_body, .fma, .f32, .{ .fma = .{ .a = a, .b = lx, .c = ly } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = py, .val = fm, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_n = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_n});
        _ = try f.addRet(gpa, bb_exit, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop_mod.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        _ = try simplify_cfg_mod.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, &f);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm_mod.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var res = try emitMir(gpa, &f, &isel_res, &alloc);
        defer res.mir.deinit(gpa);
        var saw_fmla = false;
        for (res.mir.body) |inst| {
            if ((instWord(inst) & 0xffe0_fc00) == 0x4e20_cc00) saw_fmla = true; // fmla v*.4s
        }
        try testing.expect(saw_fmla);
    }

    // 3. `f64` SLP 2-lane dot + `vload_ext`+`vselect` map.
    {
        var f = ir.Func.init("t_vl_slp_dot", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const b_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const csh3 = try f.addIconst(gpa, bb0, .i64, 3);
        const f0 = try f.addFconst(gpa, bb0, .f64, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, f0, f0 });
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const s0 = try f.addBlockParam(gpa, bb_hdr, .f64);
        const s1 = try f.addBlockParam(gpa, bb_hdr, .f64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{ s0, s1 });
        const sh0 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh3 } });
        const pa0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh0 } });
        const pb0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh0 } });
        const la0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lb0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pb0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const p0 = try f.appendInst(gpa, bb_body, .fmul, .f64, .{ .bin = .{ .a = la0, .b = lb0 } });
        const ns0 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = p0 } });
        const iv1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const sh1 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = csh3 } });
        const pa1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1 } });
        const pb1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh1 } });
        const la1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lb1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pb1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const p1 = try f.appendInst(gpa, bb_body, .fmul, .f64, .{ .bin = .{ .a = la1, .b = lb1 } });
        const ns1 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = p1 } });
        const iv_n = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_n, ns0, ns1 });
        const es0 = try f.addBlockParam(gpa, bb_exit, .f64);
        const es1 = try f.addBlockParam(gpa, bb_exit, .f64);
        const total = try f.appendInst(gpa, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es0, .b = es1 } });
        _ = try f.addRet(gpa, bb_exit, &.{total});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop_mod.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
        _ = try simplify_cfg_mod.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, &f);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm_mod.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var res = try emitMir(gpa, &f, &isel_res, &alloc);
        defer res.mir.deinit(gpa);
        var saw_fadd_2d = false;
        for (res.mir.body) |inst| {
            if ((instWord(inst) & 0xffe0_fc00) == 0x4e60_d400) saw_fadd_2d = true;
        }
        try testing.expect(saw_fadd_2d);
    }
    {
        var f = ir.Func.init("t_vl_widen_sel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        const thresh = try f.addIconst(gpa, bb0, .i32, 10);
        const z32 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        const ps = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = iv } });
        const lb = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = ps, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const ext = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = lb } });
        const gt = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = ext, .b = thresh } });
        const sel = try f.appendInst(gpa, bb_body, .select, .i32, .{ .select = .{ .cond = gt, .t = ext, .f = z32 } });
        const doff = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const pd = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = doff } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = sel, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_n = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_n});
        _ = try f.addRet(gpa, bb_exit, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop_mod.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        _ = try simplify_cfg_mod.run(gpa, &f);
        cfg.deinit(gpa);
        cfg = try cfg_mod.Cfg.compute(gpa, &f);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm_mod.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var res = try emitMir(gpa, &f, &isel_res, &alloc);
        defer res.mir.deinit(gpa);
        var saw_sshll = false;
        var saw_bsl = false;
        for (res.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffc0_fc00) == 0x0f00_a400) saw_sshll = true;
            if ((w & 0xffe0_fc00) == 0x6e60_1c00) saw_bsl = true;
        }
        try testing.expect(saw_sshll);
        try testing.expect(saw_bsl);
    }

    // 4. `str q` / `ldr q` spill/reload around a call with zero `d8..d15` prologue saves.
    {
        var f = ir.Func.init("t_q_spill_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vp = try f.addBlockParam(gpa, bb0, .v128);
        _ = try f.addCall(gpa, bb0, .void, .nav, 55, 0, &.{p});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vp, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(u64, 0), e.alloc.used_callee_saved_fp);
        var saw_str_q = false;
        var saw_ldr_q = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffc0_03e0) == 0x3d80_03e0) saw_str_q = true; // str q*, [sp, #off]
            if ((w & 0xffc0_03e0) == 0x3dc0_03e0) saw_ldr_q = true; // ldr q*, [sp, #off]
        }
        try testing.expect(saw_str_q);
        try testing.expect(saw_ldr_q);
    }
}

test "AArch64 emitMir: x8 indirect sret preserved across inner call and passed on outgoing sret call" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Entry `sret_p` in `x8`, `arg0` in `x0`; inner call clobbers `x8`, so emitMir must
    // preserve `sret_p` into a callee-saved reg (x19..x28) before `bl` and store via it after `bl`.
    {
        var f = ir.Func.init("t_a64_sret_entry", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.a64_sret = true;
        const bb0 = try f.addBlock(gpa);
        const sret_p = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const res = try f.addCall(gpa, bb0, .i64, .nav, 10, 0, &.{arg0});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sret_p, .val = res, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expect(e.alloc.used_callee_saved_gp != 0);
        try testing.expectEqual(@as(u64, 0), e.alloc.used_callee_saved_gp & a64_target.gp.x18.mask());
    }

    // 2. Outgoing `call_direct` with `is_a64_sret = true` passes `sret_slot_ptr` in `x8` and `arg0` in `x0`.
    {
        var f = ir.Func.init("t_a64_sret_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const sret_slot_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const cid = try f.addCall(gpa, bb0, .void, .nav, 20, 0, &.{ sret_slot_ptr, arg0 });
        f.instPtr(cid).data.call.flags.is_a64_sret = true;
        _ = try f.addRet(gpa, bb0, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Check `add x8, sp, #imm` (`rd == 8`, `rn == 31`, `0x9100_03e8` mask) precedes `bl`.
        var saw_add_x8_sp = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xff80_03ff) == 0x9100_03e8) saw_add_x8_sp = true;
        }
        try testing.expect(saw_add_x8_sp);
    }
}

test "AArch64 emitMir: atomic_rmw LL/SC and atomic load/store (ldar/stlr)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `atomic_rmw` emits `ldaxr`, `stlxr`, and backwards `cbnz w16, loop` across 1/2/4/8B.
    const sizes = [_]struct { sty: ScalarType, size_bits: u32 }{
        .{ .sty = .i8, .size_bits = 0 },
        .{ .sty = .i16, .size_bits = 1 },
        .{ .sty = .i32, .size_bits = 2 },
        .{ .sty = .i64, .size_bits = 3 },
    };
    const ops = [_]ir.AtomicRmwOp{ .xchg, .add, .sub, .bit_and, .bit_nand, .bit_or, .bit_xor, .max_s, .min_s, .max_u, .min_u };
    for (sizes) |sc| {
        for (ops) |op| {
            var f = ir.Func.init("t_a64_atomic_rmw", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sc.sty);
            const bb0 = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb0, .ptr);
            const val = try f.addBlockParam(gpa, bb0, sc.sty);
            var flags = ir.MemFlags.fromAlign(sc.sty.byteSize(t64));
            flags.is_atomic = true;
            flags.ordering = .seq_cst;
            const old = try f.appendInst(gpa, bb0, .atomic_rmw, sc.sty, .{
                .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr, .val = val },
            });
            _ = try f.addRet(gpa, bb0, &.{old});

            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            const expect_ldaxr_op = (sc.size_bits << 30) | 0x085f_fc00;
            const expect_stlxr_op = (sc.size_bits << 30) | 0x0800_fc00;
            var ldaxr_fwd_idx: ?usize = null;
            var stlxr_word: ?u32 = null;
            var cbnz_fwd_idx: ?usize = null;
            var cbnz_imm19: i19 = 0;
            var saw_sbfm = false;
            var saw_ubfm = false;
            // `e.mir.body` is stored reversed: iterate forward index `0..len-1`.
            for (0..e.mir.body.len) |fwd_idx| {
                const w = instWord(e.mir.body[e.mir.body.len - 1 - fwd_idx]);
                if ((w & 0xffff_fc00) == expect_ldaxr_op) ldaxr_fwd_idx = fwd_idx;
                if ((w & 0xffe0_fc00) == expect_stlxr_op) stlxr_word = w;
                // `cbnz w16, #imm19` -> sf=0, op=1, fixed=011010, rt=16
                if ((w & 0xff00_001f) == 0x3500_0010) {
                    cbnz_fwd_idx = fwd_idx;
                    cbnz_imm19 = @bitCast(@as(u19, @truncate(w >> 5)));
                }
                if ((w & 0xff80_0000) == 0x1300_0000) saw_sbfm = true;
                if ((w & 0xff80_0000) == 0x5300_0000) saw_ubfm = true;
            }
            try testing.expect(ldaxr_fwd_idx != null);
            try testing.expect(stlxr_word != null);
            try testing.expect(cbnz_fwd_idx != null);

            // Verify `cbnz w16, #imm19` jumps exactly back to `ldaxr`.
            const target_idx: i64 = @as(i64, @intCast(cbnz_fwd_idx.?)) + @as(i64, cbnz_imm19);
            try testing.expectEqual(@as(i64, @intCast(ldaxr_fwd_idx.?)), target_idx);

            // Verify `stlxr` status register `Rs == 16` is distinct from `Rt` and `Rn`.
            const sw = stlxr_word.?;
            const rs = (sw >> 16) & 0x1f;
            const rn = (sw >> 5) & 0x1f;
            const rt = sw & 0x1f;
            try testing.expectEqual(@as(u32, 16), rs);
            try testing.expect(rs != rn);
            try testing.expect(rs != rt);

            // Verify sub-32-bit `min`/`max` extend operands with `sbfm` (signed) / `ubfm` (unsigned).
            if (sc.sty == .i8 or sc.sty == .i16) {
                if (op == .max_s or op == .min_s) try testing.expect(saw_sbfm);
                if (op == .max_u or op == .min_u) try testing.expect(saw_ubfm);
            }
        }
    }

    // 2. Atomic `load` / `store` emit `ldar` / `stlr` (including non-zero offset folded into x17).
    for (sizes) |sc| {
        var f = ir.Func.init("t_a64_atomic_ldst", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, sc.sty);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, sc.sty);
        var flags = ir.MemFlags.fromAlign(sc.sty.byteSize(t64));
        flags.is_atomic = true;
        flags.ordering = .seq_cst;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 16, .flags = flags },
        });
        const loaded = try f.appendInst(gpa, bb0, .load, sc.sty, .{
            .load = .{ .ptr = ptr, .off = 16, .flags = flags },
        });
        _ = try f.addRet(gpa, bb0, &.{loaded});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const expect_ldar = (sc.size_bits << 30) | 0x08df_fc00;
        const expect_stlr = (sc.size_bits << 30) | 0x089f_fc00;
        var saw_ldar = false;
        var saw_stlr = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffff_fc00) == expect_ldar) saw_ldar = true;
            if ((w & 0xffff_fc00) == expect_stlr) saw_stlr = true;
        }
        try testing.expect(saw_ldar);
        try testing.expect(saw_stlr);
    }
}

test "AArch64 emitMir: atomic_cmpxchg LL/SC (ldaxr/stlxr/clrex)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sizes = [_]struct { sty: ScalarType, size_bits: u32, expect_ubfm: bool, imms: u6 }{
        .{ .sty = .i8, .size_bits = 0, .expect_ubfm = true, .imms = 7 },
        .{ .sty = .i16, .size_bits = 1, .expect_ubfm = true, .imms = 15 },
        .{ .sty = .i32, .size_bits = 2, .expect_ubfm = false, .imms = 0 },
        .{ .sty = .i64, .size_bits = 3, .expect_ubfm = false, .imms = 0 },
    };

    for (sizes) |sc| {
        for ([_]bool{ false, true }) |is_weak| {
            var f = ir.Func.init("t_a64_atomic_cmpxchg", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sc.sty);
            const bb0 = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb0, .ptr);
            const expected = try f.addBlockParam(gpa, bb0, sc.sty);
            const new_val = try f.addBlockParam(gpa, bb0, sc.sty);
            var flags = ir.MemFlags.fromAlign(sc.sty.byteSize(t64));
            flags.is_atomic = true;
            flags.ordering = .seq_cst;
            const old = try f.appendInst(gpa, bb0, .atomic_cmpxchg, sc.sty, .{
                .atomic_cmpxchg = .{
                    .is_weak = is_weak,
                    .flags = flags,
                    .ptr = ptr,
                    .expected = expected,
                    .new_val = new_val,
                },
            });
            _ = try f.addRet(gpa, bb0, &.{old});

            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }

            const expect_ldaxr = (sc.size_bits << 30) | 0x085f_fc00;
            const expect_stlxr = (sc.size_bits << 30) | 0x0800_fc00;
            const clrex_word = instWord(.clrex(0b1111));
            const bne_16 = instWord(.@"b."(.ne, 16));
            const cbnz_neg16 = instWord(.cbnz(.w16, -16));
            const b_8 = instWord(.b(8));

            var ldaxr_idx: ?usize = null;
            var stlxr_idx: ?usize = null;
            var clrex_idx: ?usize = null;
            var saw_ubfm = false;
            const expect_ubfm = if (sc.expect_ubfm) instWord(.ubfm(.w17, .w2, .{ .immr = 0, .imms = sc.imms, .N = .word })) else 0;

            for (0..e.mir.body.len) |idx| {
                const w = instWord(bodyFwdAt(&e.mir, idx));
                if (sc.expect_ubfm and w == expect_ubfm) saw_ubfm = true;
                if ((w & 0xffff_fc00) == expect_ldaxr) {
                    ldaxr_idx = idx;
                    // Verify `ldaxr x0, [x1]` (Rt=0, Rn=1).
                    try testing.expectEqual(@as(u32, 0), w & 0x1f);
                    try testing.expectEqual(@as(u32, 1), (w >> 5) & 0x1f);
                }
                if ((w & 0xffe0_fc00) == expect_stlxr) {
                    stlxr_idx = idx;
                    const rs = (w >> 16) & 0x1f;
                    const rn = (w >> 5) & 0x1f;
                    const rt = w & 0x1f;
                    // Verify `stlxr w16, x3, [x1]` and ARMv8-A `Rs != Rt`, `Rs != Rn`.
                    try testing.expectEqual(@as(u32, 16), rs);
                    try testing.expectEqual(@as(u32, 1), rn);
                    try testing.expectEqual(@as(u32, 3), rt);
                    try testing.expect(rs != rt and rs != rn);
                }
                if (w == clrex_word) clrex_idx = idx;
            }

            try testing.expect(ldaxr_idx != null);
            try testing.expect(stlxr_idx != null);
            try testing.expect(clrex_idx != null);
            if (sc.expect_ubfm) try testing.expect(saw_ubfm);

            const l = ldaxr_idx.?;
            // Exact instruction layout & branch offsets:
            // l+0: ldaxr, l+1: subs, l+2: b.ne +16, l+3: stlxr, l+4: cbnz w16, -16, l+5: b +8, l+6: clrex #15
            try testing.expectEqual(l + 3, stlxr_idx.?);
            try testing.expectEqual(l + 6, clrex_idx.?);
            try testing.expectEqual(bne_16, instWord(bodyFwdAt(&e.mir, l + 2)));
            try testing.expectEqual(cbnz_neg16, instWord(bodyFwdAt(&e.mir, l + 4)));
            try testing.expectEqual(b_8, instWord(bodyFwdAt(&e.mir, l + 5)));
        }
    }
}

test "AArch64 emitMir: ret_addr frameless emits mov x0, x30 and framed emits ldr x0, [x29, #8]" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64 };

    // 1. Frameless leaf: reads live `lr` (`x30`).
    {
        var f = ir.Func.init("ra_frameless", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ra = try f.appendInst(gpa, bb0, .ret_addr, .ptr, .{ .none = {} });
        _ = try f.addRet(gpa, bb0, &.{ra});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        const mov_x0_lr = instWord(.orr(.x0, .xzr, .{ .register = .lr }));
        var saw_mov = false;
        for (e.mir.body) |inst| {
            if (instWord(inst) == mov_x0_lr) saw_mov = true;
        }
        try testing.expect(saw_mov);
    }

    // 2. Framed function (has a stack slot forcing `{x29, x30}` frame record):
    //    reads saved `lr` from `[x29, #8]`.
    {
        var f = ir.Func.init("ra_framed", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sp, .val = z, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const ra = try f.appendInst(gpa, bb0, .ret_addr, .ptr, .{ .none = {} });
        _ = try f.addRet(gpa, bb0, &.{ra});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        const ldr_x0_fp_8 = instWord(.ldr(.x0, .{ .unsigned_offset = .{ .base = .fp, .offset = 8 } }));
        var saw_ldr = false;
        for (e.mir.body) |inst| {
            if (instWord(inst) == ldr_x0_fp_8) saw_ldr = true;
        }
        try testing.expect(saw_ldr);
    }
}

test "AArch64 emitMir: ptr atomic_rmw(.xchg), atomic_cmpxchg, and atomic load/store" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var flags = ir.MemFlags.fromAlign(8);
    flags.is_atomic = true;
    flags.ordering = .seq_cst;
    const expect_ldaxr_x: u32 = (3 << 30) | 0x085f_fc00;
    const expect_stlxr_x: u32 = (3 << 30) | 0x0800_fc00;
    const expect_ldar_x: u32 = (3 << 30) | 0x08df_fc00;
    const expect_stlr_x: u32 = (3 << 30) | 0x089f_fc00;

    // 1. `.ptr` `atomic_rmw(.xchg)` emits 64-bit `ldaxr x0, [x1]` / `stlxr w16, x2, [x1]`.
    {
        var f = ir.Func.init("t_a64_atomic_rmw_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .ptr);
        const old = try f.appendInst(gpa, bb0, .atomic_rmw, .ptr, .{
            .atomic_rmw = .{ .op = .xchg, .flags = flags, .ptr = ptr, .val = val },
        });
        _ = try f.addRet(gpa, bb0, &.{old});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_ldaxr = false;
        var saw_stlxr = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if (w == (expect_ldaxr_x | (1 << 5) | 0)) saw_ldaxr = true;
            if (w == (expect_stlxr_x | (16 << 16) | (1 << 5) | 2)) saw_stlxr = true;
        }
        try testing.expect(saw_ldaxr);
        try testing.expect(saw_stlxr);
    }

    // 2. `.ptr` `atomic_cmpxchg` emits 64-bit `ldaxr x0, [x1]` / `stlxr w16, x3, [x1]` / `clrex`.
    {
        var f = ir.Func.init("t_a64_atomic_cmpxchg_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const exp = try f.addBlockParam(gpa, bb0, .ptr);
        const new_val = try f.addBlockParam(gpa, bb0, .ptr);
        const old = try f.appendInst(gpa, bb0, .atomic_cmpxchg, .ptr, .{
            .atomic_cmpxchg = .{
                .is_weak = false,
                .flags = flags,
                .ptr = ptr,
                .expected = exp,
                .new_val = new_val,
            },
        });
        _ = try f.addRet(gpa, bb0, &.{old});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        const clrex_word = instWord(.clrex(0b1111));
        var saw_ldaxr = false;
        var saw_stlxr = false;
        var saw_clrex = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if (w == (expect_ldaxr_x | (1 << 5) | 0)) saw_ldaxr = true;
            if (w == (expect_stlxr_x | (16 << 16) | (1 << 5) | 3)) saw_stlxr = true;
            if (w == clrex_word) saw_clrex = true;
        }
        try testing.expect(saw_ldaxr);
        try testing.expect(saw_stlxr);
        try testing.expect(saw_clrex);
    }

    // 3. `.ptr` atomic `load` / `store` emit 64-bit `ldar` / `stlr`.
    {
        var f = ir.Func.init("t_a64_atomic_ldst_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 0, .flags = flags },
        });
        const loaded = try f.appendInst(gpa, bb0, .load, .ptr, .{
            .load = .{ .ptr = ptr, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb0, &.{loaded});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_ldar = false;
        var saw_stlr = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffff_fc00) == expect_ldar_x) saw_ldar = true;
            if ((w & 0xffff_fc00) == expect_stlr_x) saw_stlr = true;
        }
        try testing.expect(saw_ldar);
        try testing.expect(saw_stlr);
    }
}

test "AArch64 emitMir: atomic i1 load via i8 ldarb + trunc masks to bit 0" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var flags = ir.MemFlags.fromAlign(1);
    flags.is_atomic = true;
    flags.ordering = .seq_cst;
    const expect_ldarb: u32 = (0 << 30) | 0x08df_fc00;

    var f = ir.Func.init("t_a64_atomic_load_i1", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i1);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const ld = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = ptr, .off = 0, .flags = flags },
    });
    const tr = try f.appendInst(gpa, bb0, .trunc, .i1, .{
        .un = .{ .a = ld },
    });
    _ = try f.addRet(gpa, bb0, &.{tr});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }
    var saw_ldarb = false;
    var saw_ubfm_1bit = false;
    for (e.mir.body) |inst| {
        const w = instWord(inst);
        if ((w & 0xffff_fc00) == expect_ldarb) saw_ldarb = true;
        // `ubfm wd, wn, #0, #0` -> 0x5300_0000 | (rn << 5) | rd
        if ((w & 0xffff_fc00) == 0x5300_0000) saw_ubfm_1bit = true;
    }
    try testing.expect(saw_ldarb);
    try testing.expect(saw_ubfm_1bit);
}

test "AArch64 emitMir: atomic i1 store via zext to i8 + stlrb" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var flags = ir.MemFlags.fromAlign(1);
    flags.is_atomic = true;
    flags.ordering = .seq_cst;
    const expect_stlrb: u32 = (0 << 30) | 0x089f_fc00;

    var f = ir.Func.init("t_a64_atomic_store_i1", t64);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i1);
    const ext = try f.appendInst(gpa, bb0, .zext, .i8, .{
        .un = .{ .a = val },
    });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = ptr, .val = ext, .off = 0, .flags = flags },
    });
    _ = try f.addRet(gpa, bb0, &.{});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }
    var saw_stlrb = false;
    var saw_ubfm_1bit = false;
    for (e.mir.body) |inst| {
        const w = instWord(inst);
        if ((w & 0xffff_fc00) == expect_stlrb) saw_stlrb = true;
        // `ubfm wd, wn, #0, #0` -> 0x5300_0000 | (rn << 5) | rd
        if ((w & 0xffff_fc00) == 0x5300_0000) saw_ubfm_1bit = true;
    }
    try testing.expect(saw_stlrb);
    try testing.expect(saw_ubfm_1bit);
}

test "AArch64 emitMir: Darwin Mach-O TLV (tls_addr)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    var f = ir.Func.init("t_a64_tls_addr", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .ptr);
    const bb0 = try f.addBlock(gpa);
    const addr = try f.appendInst(gpa, bb0, .tls_addr, .ptr, .{
        .sym = .{ .kind = .nav, .id = 17 },
    });
    _ = try f.addRet(gpa, bb0, &.{addr});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    // Must emit exact 4-instruction sequence:
    //   0: adrp x0, #0
    //   1: ldr  x0, [x0, #0]
    //   2: ldr  x16, [x0]
    //   3: blr  x16
    try testing.expectEqual(@as(usize, 4), e.mir.body.len);
    const expect_adrp: Instruction = .adrp(.x0, 0);
    const expect_ldr_x0: Instruction = .ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } });
    const expect_ldr_x16: Instruction = .ldr(.x16, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } });
    const expect_blr_x16: Instruction = .blr(.x16);

    try testing.expectEqual(instWord(expect_adrp), instWord(bodyFwdAt(&e.mir, 0)));
    try testing.expectEqual(instWord(expect_ldr_x0), instWord(bodyFwdAt(&e.mir, 1)));
    try testing.expectEqual(instWord(expect_ldr_x16), instWord(bodyFwdAt(&e.mir, 2)));
    try testing.expectEqual(instWord(expect_blr_x16), instWord(bodyFwdAt(&e.mir, 3)));

    // Two nav relocations pointing at forward indices 0 (`adrp`) and 1 (`ldr`).
    // In `Mir`'s reversed body layout, fwd 0 -> label 3, fwd 1 -> label 2.
    try testing.expectEqual(@as(usize, 2), e.mir.nav_relocs.len);
    try testing.expectEqual(@as(u32, 17), @backingInt(e.mir.nav_relocs[0].nav));
    try testing.expectEqual(@as(u32, 3), e.mir.nav_relocs[0].reloc.label);
    try testing.expectEqual(@as(u32, 17), @backingInt(e.mir.nav_relocs[1].nav));
    try testing.expectEqual(@as(u32, 2), e.mir.nav_relocs[1].reloc.label);

    // Function has a call (`_tlv_get_addr`), so prologue/epilogue must save/restore fp/lr.
    try testing.expect(e.isel.has_calls);
    try testing.expect(e.mir.prologue.len >= 2);
}

test "AArch64 emitMir: sym_addr nav uses is_extern flag (adrp+add vs adrp+ldr) without InternPool" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64 };

    // Local nav (`is_extern = false`) -> ADRP + ADD.
    {
        var f = ir.Func.init("t_a64_sym_local", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{
            .sym = .{ .kind = .nav, .id = 31, .is_extern = false },
        });
        _ = try f.addRet(gpa, bb0, &.{addr});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(instWord(.adrp(.x0, 0)), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(instWord(.add(.x0, .x0, .{ .immediate = 0 })), instWord(bodyFwdAt(&e.mir, 1)));
    }

    // Extern nav (`is_extern = true`) -> ADRP + LDR (GOT load).
    {
        var f = ir.Func.init("t_a64_sym_extern", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{
            .sym = .{ .kind = .nav, .id = 31, .is_extern = true },
        });
        _ = try f.addRet(gpa, bb0, &.{addr});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(instWord(.adrp(.x0, 0)), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(
            instWord(.ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } })),
            instWord(bodyFwdAt(&e.mir, 1)),
        );
    }
}

test "AArch64 emitMir: asm_barrier, a64_isb, a64_xpaclri, a64_capture_context" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64 };

    // 1. `asm_barrier` emits 0 instructions; `a64_isb` emits exact `ISB SY` (`0xd5033fdf`).
    {
        var f = ir.Func.init("p21_isb_and_barrier", t64);
        defer f.deinit(gpa);
        const bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb, .i64);
        _ = try f.appendInst(gpa, bb, .asm_barrier, .void, .{ .un = .{ .a = x } });
        _ = try f.appendInst(gpa, bb, .a64_isb, .void, .{ .none = {} });
        _ = try f.addRet(gpa, bb, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xd5033fdf), instWord(bodyFwdAt(&e.mir, 0)));
    }

    // 2. `a64_xpaclri` saves `x30` in `x17`, runs `hint #7` (`0xd50320ff`), writes dst, restores `x30`.
    {
        var f = ir.Func.init("p21_xpaclri", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb, .i64);
        const r = try f.appendInst(gpa, bb, .a64_xpaclri, .i64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb, &.{r});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        try testing.expectEqual(@as(usize, 5), e.mir.body.len);
        try testing.expectEqual(instWord(.orr(.x17, .xzr, .{ .register = .lr })), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(instWord(.orr(.lr, .xzr, .{ .register = .x0 })), instWord(bodyFwdAt(&e.mir, 1)));
        try testing.expectEqual(@as(u32, 0xd50320ff), instWord(bodyFwdAt(&e.mir, 2)));
        try testing.expectEqual(instWord(.orr(.x0, .xzr, .{ .register = .lr })), instWord(bodyFwdAt(&e.mir, 3)));
        try testing.expectEqual(instWord(.orr(.lr, .xzr, .{ .register = .x17 })), instWord(bodyFwdAt(&e.mir, 4)));
    }

    // 3. `a64_capture_context` emits 15 `stp` pairs + `str x30` + `add x17, sp, #0` + `str x17` + `adr x17, #0` + `str x17`.
    {
        var f = ir.Func.init("p21_capture_ctx", t64);
        defer f.deinit(gpa);
        const bb = try f.addBlock(gpa);
        const ctx = try f.addBlockParam(gpa, bb, .ptr);
        _ = try f.appendInst(gpa, bb, .a64_capture_context, .void, .{ .un = .{ .a = ctx } });
        _ = try f.addRet(gpa, bb, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        try testing.expectEqual(@as(usize, 20), e.mir.body.len);
        try testing.expectEqual(instWord(.stp(.x0, .x1, .{ .signed_offset = .{ .base = .x0, .offset = 0x000 } })), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(instWord(.stp(.x16, .x17, .{ .signed_offset = .{ .base = .x0, .offset = 0x080 } })), instWord(bodyFwdAt(&e.mir, 8)));
        try testing.expectEqual(instWord(.stp(.x28, .x29, .{ .signed_offset = .{ .base = .x0, .offset = 0x0e0 } })), instWord(bodyFwdAt(&e.mir, 14)));
        try testing.expectEqual(instWord(.str(.lr, .{ .unsigned_offset = .{ .base = .x0, .offset = 0x0f0 } })), instWord(bodyFwdAt(&e.mir, 15)));
        try testing.expectEqual(@as(u32, 0x910003f1), instWord(bodyFwdAt(&e.mir, 16))); // add x17, sp, #0
        try testing.expectEqual(instWord(.str(.x17, .{ .unsigned_offset = .{ .base = .x0, .offset = 0x0f8 } })), instWord(bodyFwdAt(&e.mir, 17)));
        try testing.expectEqual(@as(u32, 0x10000011), instWord(bodyFwdAt(&e.mir, 18))); // adr x17, #0
        try testing.expectEqual(instWord(.str(.x17, .{ .unsigned_offset = .{ .base = .x0, .offset = 0x100 } })), instWord(bodyFwdAt(&e.mir, 19)));
    }
}

test "AArch64 emitMir: Phase 22 over-aligned stack slots (32B and 64B) realign sp and restore from x29" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const aligns = [_]u16{ 32, 64 };
    for (aligns) |al| {
        var f = ir.Func.init("p22_overalign", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = al, .alignment = al });
        const addr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.addRet(gpa, bb, &.{addr});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        // Prologue: stp x29, x30, [sp, #-16]!; add x29, sp, #0; sub x17, sp, #frame; and sp, x17, #-al
        const pro = e.mir.prologue;
        try testing.expectEqual(@as(usize, 4), pro.len);
        try testing.expectEqual(instWord(.stp(.fp, .lr, .{ .pre_index = .{ .base = .sp, .index = -16 } })), instWord(pro[0]));
        try testing.expectEqual(instWord(.add(.fp, .sp, .{ .immediate = 0 })), instWord(pro[1]));
        try testing.expectEqual(instWord(.sub(.x17, .sp, .{ .immediate = @intCast(al) })), instWord(pro[2]));
        try testing.expectEqual(instWord(.@"and"(.sp, .x17, .{ .immediate = Emitter.alignDownBitmask(al) })), instWord(pro[3]));

        // Epilogue (stored reversed in Mir): add sp, x29, #0; ldp x29, x30, [sp], #16; ret
        const epi = e.mir.epilogue;
        try testing.expectEqual(@as(usize, 3), epi.len);
        try testing.expectEqual(instWord(.add(.sp, .fp, .{ .immediate = 0 })), instWord(epi[epi.len - 1]));
        try testing.expectEqual(instWord(.ldp(.fp, .lr, .{ .post_index = .{ .base = .sp, .index = 16 } })), instWord(epi[epi.len - 2]));
        try testing.expectEqual(instWord(.ret(.lr)), instWord(epi[epi.len - 3]));

        // Verify `stack_addr` emits `add x0, sp, #0` (slot_offset == 0, a multiple of `al`).
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(instWord(.add(.x0, .sp, .{ .immediate = 0 })), instWord(bodyFwdAt(&e.mir, 0)));
    }

    // Over-aligned frame with an incoming stack argument addresses it from `x29` (`[x29 + 16 + off]`), not `sp`.
    {
        var f = ir.Func.init("p22_overalign_arg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
        _ = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const arg_ptr = try f.appendInst(gpa, bb, .arg_addr, .ptr, .{ .param_index = 8 });
        const val = try f.appendInst(gpa, bb, .load, .i64, .{ .load = .{ .ptr = arg_ptr, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb, &.{val});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        // Body must contain `add xR, x29, #24` (`16 + 8`).
        var found_fp_arg = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            // ADD (immediate) 64-bit: 0x91000000 | (imm12 << 10) | (Rn << 5) | Rd, Rn = 29, imm12 = 24
            if ((w & 0xffff_ffe0) == (0x9100_0000 | (@as(u32, 24) << 10) | (@as(u32, 29) << 5))) {
                found_fp_arg = true;
            }
        }
        try testing.expect(found_fp_arg);
    }
}

test "AArch64 emitMir: Phase 25 lazy_sym emits paired ADRP+ADD lazy_relocs" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};
    var f = ir.Func.init("p25_error_name_lazy_reloc", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .ptr);
    try f.addRetType(gpa, .i64);
    const bb = try f.addBlock(gpa);
    const err_p = try f.addBlockParam(gpa, bb, .i16);

    const lazy_id = try f.addLazySym(gpa, 1, @backingInt(InternPool.Index.anyerror_type));
    const base = try f.appendInst(gpa, bb, .sym_addr, .ptr, .{ .sym = .{ .kind = .lazy_sym, .id = lazy_id } });
    const err_i64 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = err_p } });
    const sh2 = try f.addIconst(gpa, bb, .i64, 2);
    const off = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = err_i64, .b = sh2 } });
    const entry_ptr = try f.appendInst(gpa, bb, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
    const start_u32 = try f.appendInst(gpa, bb, .load, .i32, .{ .load = .{ .ptr = entry_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const end_u32 = try f.appendInst(gpa, bb, .load, .i32, .{ .load = .{ .ptr = entry_ptr, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
    const start_i64 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = start_u32 } });
    const name_ptr = try f.appendInst(gpa, bb, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = start_i64 } });
    const one = try f.addIconst(gpa, bb, .i32, 1);
    const end_m1 = try f.appendInst(gpa, bb, .sub, .i32, .{ .bin = .{ .a = end_u32, .b = one } });
    const len_u32 = try f.appendInst(gpa, bb, .sub, .i32, .{ .bin = .{ .a = end_m1, .b = start_u32 } });
    const name_len = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = len_u32 } });
    _ = try f.addRet(gpa, bb, &.{ name_ptr, name_len });

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    try testing.expectEqual(@as(usize, 2), e.mir.lazy_relocs.len);
    const r0 = e.mir.lazy_relocs[0];
    const r1 = e.mir.lazy_relocs[1];
    try testing.expectEqual(link.File.LazySymbol.Kind.const_data, r0.symbol.kind);
    try testing.expectEqual(InternPool.Index.anyerror_type, r0.symbol.ty);
    try testing.expectEqual(link.File.LazySymbol.Kind.const_data, r1.symbol.kind);
    try testing.expectEqual(InternPool.Index.anyerror_type, r1.symbol.ty);
    try testing.expect(r0.reloc.label < e.mir.body.len);
    try testing.expect(r1.reloc.label < e.mir.body.len);
    // In reversed `mir.body` order, `add` sits immediately before `adrp` (`r0` = adrp, `r1` = add).
    try testing.expectEqual(r0.reloc.label, r1.reloc.label + 1);
    const w_adrp = instWord(e.mir.body[r0.reloc.label]);
    const w_add = instWord(e.mir.body[r1.reloc.label]);
    try testing.expectEqual(@as(u32, 0x9000_0000), w_adrp & 0x9f00_0000);
    try testing.expectEqual(@as(u32, 0x9100_0000), w_add & 0xffc0_0000);
}

test "AArch64 emitMir: Phase 33 frintm/frintp/frintz/frinta/frintn encodings for f32 and f64" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};
    const RoundCase = struct {
        op: ir.Opcode,
        f32_word: u32,
        f64_word: u32,
    };
    const cases = [_]RoundCase{
        .{ .op = .ffloor, .f32_word = 0x1E25_4000, .f64_word = 0x1E65_4000 }, // frintm
        .{ .op = .fceil, .f32_word = 0x1E24_C000, .f64_word = 0x1E64_C000 }, // frintp
        .{ .op = .ftrunc, .f32_word = 0x1E25_C000, .f64_word = 0x1E65_C000 }, // frintz
        .{ .op = .fround, .f32_word = 0x1E26_4000, .f64_word = 0x1E66_4000 }, // frinta
        .{ .op = .fround_even, .f32_word = 0x1E24_4000, .f64_word = 0x1E64_4000 }, // frintn
    };
    for (cases) |c| {
        for ([_]ir.ScalarType{ .f32, .f64 }) |fty| {
            var f = ir.Func.init("p33_frint", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, fty);
            const bb = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb, fty);
            const r = try f.appendInst(gpa, bb, c.op, fty, .{ .un = .{ .a = x } });
            _ = try f.addRet(gpa, bb, &.{r});

            var e = try emitTestFunc(gpa, &f);
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }

            const expected = if (fty == .f32) c.f32_word else c.f64_word;
            var found = false;
            for (e.mir.body) |inst| {
                const w = instWord(inst);
                if ((w & 0xFFFF_FC00) == expected) {
                    found = true;
                    break;
                }
            }
            try testing.expect(found);
        }
    }
}

test "AArch64 emitMir: extern_sym call_direct emits Mir.Reloc.Global with reversed-body label" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};

    var f = ir.Func.init("p35_global_reloc", t64);
    defer f.deinit(gpa);
    f.abi_cc = .aapcs64;
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a_lo = try f.addBlockParam(gpa, bb0, .i64);
    const a_hi = try f.addBlockParam(gpa, bb0, .i64);
    const b_lo = try f.addBlockParam(gpa, bb0, .i64);
    const b_hi = try f.addBlockParam(gpa, bb0, .i64);
    const sym_id = try f.addExternSym(gpa, "__addtf3");
    const sym_id_dup = try f.addExternSym(gpa, "__addtf3");
    try testing.expectEqual(sym_id, sym_id_dup);
    const r0 = try f.addCall(gpa, bb0, .i64, .extern_sym, sym_id, 0, &.{ a_lo, a_hi, b_lo, b_hi });
    const r1 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = r0 } });
    const sum = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    try testing.expectEqual(@as(usize, 1), e.mir.global_relocs.len);
    const gr = e.mir.global_relocs[0];
    try testing.expectEqualStrings("__addtf3", std.mem.span(gr.name));
    try testing.expect(gr.reloc.label < e.mir.body.len);
    // `bl #0` opcode is 0x9400_0000.
    try testing.expectEqual(@as(u32, 0x9400_0000), instWord(e.mir.body[gr.reloc.label]));
}

test "AArch64 emitMir: bit_reverse emits rbit (and ubfm lsr for i8/i16)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{};

    const Case = struct {
        sty: ScalarType,
        expect_rbit_mask: u32,
        expect_rbit_val: u32,
        expect_shift: ?u32,
    };
    // AArch64 encodings:
    // - `rbit wD, wN`: 0x5ac00000 (mask 0xfffffc00)
    // - `rbit xD, xN`: 0xdac00000 (mask 0xfffffc00)
    // - `ubfm wD, wN, #16, #31` (`lsr wD, wN, #16`): 0x53107c00 (mask 0xfffffc00)
    // - `ubfm wD, wN, #24, #31` (`lsr wD, wN, #24`): 0x53187c00 (mask 0xfffffc00)
    const cases = [_]Case{
        .{ .sty = .i64, .expect_rbit_mask = 0xffff_fc00, .expect_rbit_val = 0xdac0_0000, .expect_shift = null },
        .{ .sty = .i32, .expect_rbit_mask = 0xffff_fc00, .expect_rbit_val = 0x5ac0_0000, .expect_shift = null },
        .{ .sty = .i16, .expect_rbit_mask = 0xffff_fc00, .expect_rbit_val = 0x5ac0_0000, .expect_shift = 0x5310_7c00 },
        .{ .sty = .i8, .expect_rbit_mask = 0xffff_fc00, .expect_rbit_val = 0x5ac0_0000, .expect_shift = 0x5318_7c00 },
    };

    for (cases) |c| {
        var f = ir.Func.init("p49_emit_bit_reverse", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, c.sty);
        const bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb, c.sty);
        const r = try f.appendInst(gpa, bb, .bit_reverse, c.sty, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb, &.{r});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }

        var found_rbit = false;
        var found_shift = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & c.expect_rbit_mask) == c.expect_rbit_val) found_rbit = true;
            if (c.expect_shift) |sh| {
                if ((w & 0xffff_fc00) == sh) found_shift = true;
            }
        }
        try testing.expect(found_rbit);
        if (c.expect_shift != null) try testing.expect(found_shift);
    }
}

test "AArch64 emitMir: patchBranches relaxes out-of-range b_cond/cbz/cbnz (>i21) and shifts relocs" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var dummy_func = ir.Func.init("p53_branch_relax", .{});
    defer dummy_func.deinit(gpa);
    var dummy_isel: IselResult = .{
        .vfunc = mach.VFunc.init("p53_branch_relax", a64_target.aapcs64_target_desc),
    };
    defer dummy_isel.deinit(gpa);
    var dummy_alloc: regalloc.AllocResult = undefined;
    var dummy_layout: frame_layout.FrameLayout = .{
        .slot_offsets = &.{},
        .spill_offsets = &.{},
        .saved_gp_count = 0,
        .saved_fp_count = 0,
        .fp_save_offset = 0,
        .gp_save_offset = 0,
        .fp_record_offset = 0,
        .call_stack_aligned = 0,
        .total_frame_bytes = 0,
        .has_frame = false,
    };

    var em: Emitter = .{
        .gpa = gpa,
        .ssa_func = &dummy_func,
        .isel = &dummy_isel,
        .alloc = &dummy_alloc,
        .layout = &dummy_layout,
    };
    defer em.deinit();

    // Layout: [0] b_cond eq -> block 1, [1] cbz x0 -> block 1, [2] cbnz x1 -> block 1,
    // [3] dummy reloc marker, [4..262150] nops (exceeds i21 = ±1 MiB), [262150] block 1 ret.
    const nop_count: usize = 262_146;
    em.block_starts = try gpa.alloc(u32, 2);
    em.block_starts[0] = 0;
    try em.emitBranch(.b_cond, .eq, .xzr, .{ .block = @fromBackingInt(@as(u32, 1)) });
    try em.emitBranch(.cbz, .al, .x0, .{ .block = @fromBackingInt(@as(u32, 1)) });
    try em.emitBranch(.cbnz, .al, .x1, .{ .block = @fromBackingInt(@as(u32, 1)) });
    try em.global_relocs_fwd.append(gpa, .{ .fwd_idx = @intCast(em.body_fwd.items.len), .name = "sym" });
    try em.emit(.nop());
    try em.body_fwd.appendNTimes(gpa, .nop(), nop_count);
    em.block_starts[1] = @intCast(em.body_fwd.items.len);
    try em.emit(.ret(.lr));

    try em.patchBranches();

    // 3 relaxed branches add 3 instructions: block 1 shifts by +3, reloc marker shifts by +3.
    try testing.expectEqual(@as(u32, 4 + nop_count + 3), em.block_starts[1]);
    try testing.expectEqual(@as(u32, 6), em.global_relocs_fwd.items[0].fwd_idx);
    // [0] b.ne +8, [1] b target
    try testing.expectEqual(Instruction.@"b."(.ne, 8), em.body_fwd.items[0]);
    try testing.expectEqual(Instruction.b(@intCast((em.block_starts[1] - 1) * 4)), em.body_fwd.items[1]);
    // [2] cbnz x0, +8, [3] b target
    try testing.expectEqual(Instruction.cbnz(.x0, 8), em.body_fwd.items[2]);
    try testing.expectEqual(Instruction.b(@intCast((em.block_starts[1] - 3) * 4)), em.body_fwd.items[3]);
    // [4] cbz x1, +8, [5] b target
    try testing.expectEqual(Instruction.cbz(.x1, 8), em.body_fwd.items[4]);
    try testing.expectEqual(Instruction.b(@intCast((em.block_starts[1] - 5) * 4)), em.body_fwd.items[5]);
}

test "AArch64 emitMir: Phase 56 large stack frame (>256 KiB) succeeds" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("p56_large_frame", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    _ = try f.addSlot(gpa, .{ .size = 300 * 1024, .alignment = 16 });
    const bb0 = try f.addBlock(gpa);
    _ = try f.addRet(gpa, bb0, &.{});

    const slot_used = [_]bool{true};
    var layout = try frame_layout.compute(gpa, &f, .{
        .used_callee_saved_gp = 0,
        .used_callee_saved_fp = 0,
        .spill_slots = &.{},
        .slot_used = &slot_used,
        .has_calls = false,
    });
    defer layout.deinit(gpa);
    try testing.expect(layout.totalStackBytes() >= 300 * 1024 + 16);
}

test "AArch64 emitMir: Phase 57 vmovemask encodes 8-insn pure-NEON USHR + USRA + XTN + UMOV mask" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("p57_vmovemask", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const v = try f.addBlockParam(gpa, bb0, .v128);
    const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = v } });
    _ = try f.addRet(gpa, bb0, &.{mm});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    const vi = findOp(&e.isel.vfunc, .vmovemask).?;
    const dst = e.alloc.operand_regs[vi.operands.start];
    const src = e.alloc.operand_regs[vi.operands.start + 1];
    const vtmp = a64_target.emitter_scratch_fp;
    const t: u32 = vtmp.index();
    const ushr_word: u32 = 0x6f09_0400 | (@as(u32, src.index()) << 5) | t;
    const usra7_word: u32 = 0x6f19_1400 | (t << 5) | t;
    const xtn_word: u32 = 0x0e21_2800 | (t << 5) | t;
    const usra6_word: u32 = 0x2f1a_1400 | (t << 5) | t;
    const usra4_word: u32 = 0x2f1c_1400 | (t << 5) | t;
    const expected_umov = Instruction.umov(Emitter.gpW(dst), .{
        .alias = @fromBackingInt(@as(u8, @backingInt(Register.Alias.v0)) + @as(u8, @intCast(t))),
        .format = .{ .element = .{ .size = .half, .index = 0 } },
    });

    try testing.expectEqual(@as(usize, 8), e.mir.body.len);
    try testing.expectEqual(ushr_word, instWord(bodyFwdAt(&e.mir, 0)));
    try testing.expectEqual(usra7_word, instWord(bodyFwdAt(&e.mir, 1)));
    try testing.expectEqual(xtn_word, instWord(bodyFwdAt(&e.mir, 2)));
    try testing.expectEqual(usra6_word, instWord(bodyFwdAt(&e.mir, 3)));
    try testing.expectEqual(xtn_word, instWord(bodyFwdAt(&e.mir, 4)));
    try testing.expectEqual(usra4_word, instWord(bodyFwdAt(&e.mir, 5)));
    try testing.expectEqual(xtn_word, instWord(bodyFwdAt(&e.mir, 6)));
    try testing.expectEqual(instWord(expected_umov), instWord(bodyFwdAt(&e.mir, 7)));
}

test "AArch64 emitMir: Phase 65 sha256 crypto ops (encodings and v30 alias safety)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("p65_sha256", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .v128);
    const bb0 = try f.addBlock(gpa);
    const w0 = try f.addBlockParam(gpa, bb0, .v128);
    const w1 = try f.addBlockParam(gpa, bb0, .v128);
    const w2 = try f.addBlockParam(gpa, bb0, .v128);
    const w3 = try f.addBlockParam(gpa, bb0, .v128);
    const su0 = try f.appendInst(gpa, bb0, .a64_sha256su0, .v128, .{ .bin = .{ .a = w0, .b = w1 } });
    const su1 = try f.appendInst(gpa, bb0, .a64_sha256su1, .v128, .{ .fma = .{ .a = su0, .b = w2, .c = w3 } });
    const h1 = try f.appendInst(gpa, bb0, .a64_sha256h, .v128, .{ .fma = .{ .a = w0, .b = w1, .c = su1 } });
    const h2 = try f.appendInst(gpa, bb0, .a64_sha256h2, .v128, .{ .fma = .{ .a = w1, .b = w0, .c = h1 } });
    _ = try f.addRet(gpa, bb0, &.{h2});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    var saw_su0 = false;
    var saw_su1 = false;
    var saw_h = false;
    var saw_h2 = false;
    const vtmp = a64_target.emitter_scratch_fp.index();
    {
        const vi = findOp(&e.isel.vfunc, .a64_sha256su0).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const b = e.alloc.operand_regs[vi.operands.start + 2].index();
        const rd = if (dst == b) vtmp else dst;
        const exp: u32 = 0x5e282800 | (@as(u32, b) << 5) | rd;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) saw_su0 = true;
        }
    }
    inline for (.{
        .{ .a64_sha256su1, @as(u32, 0x5e006000), &saw_su1 },
        .{ .a64_sha256h, @as(u32, 0x5e004000), &saw_h },
        .{ .a64_sha256h2, @as(u32, 0x5e005000), &saw_h2 },
    }) |entry| {
        const vi = findOp(&e.isel.vfunc, entry[0]).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const b = e.alloc.operand_regs[vi.operands.start + 2].index();
        const c = e.alloc.operand_regs[vi.operands.start + 3].index();
        const rd = if (dst == b or dst == c) vtmp else dst;
        const exp: u32 = entry[1] | (@as(u32, c) << 16) | (@as(u32, b) << 5) | rd;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) entry[2].* = true;
        }
    }
    try testing.expect(saw_su0);
    try testing.expect(saw_su1);
    try testing.expect(saw_h);
    try testing.expect(saw_h2);
}

test "Phase 67 AArch64: AES, PMULL, TBL, EXT#12 exact instruction encodings" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("p67_aes_pmull", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .v128);
    const bb0 = try f.addBlock(gpa);
    const v0 = try f.addBlockParam(gpa, bb0, .v128);
    const v1 = try f.addBlockParam(gpa, bb0, .v128);
    const v2 = try f.addBlockParam(gpa, bb0, .v128);

    const e0 = try f.appendInst(gpa, bb0, .a64_aese, .v128, .{ .bin = .{ .a = v0, .b = v1 } });
    const e1 = try f.appendInst(gpa, bb0, .a64_aesmc, .v128, .{ .un = .{ .a = e0 } });
    const e2 = try f.appendInst(gpa, bb0, .a64_aesd, .v128, .{ .bin = .{ .a = e1, .b = v2 } });
    const e3 = try f.appendInst(gpa, bb0, .a64_aesimc, .v128, .{ .un = .{ .a = e2 } });
    const p1 = try f.appendInst(gpa, bb0, .a64_pmull, .v128, .{ .bin = .{ .a = e3, .b = v1 } });
    const p2 = try f.appendInst(gpa, bb0, .a64_pmull2, .v128, .{ .bin = .{ .a = p1, .b = v2 } });
    const t0 = try f.appendInst(gpa, bb0, .a64_tbl, .v128, .{ .bin = .{ .a = p2, .b = v0 } });
    const x0 = try f.appendInst(gpa, bb0, .a64_ext12, .v128, .{ .bin = .{ .a = v1, .b = t0 } });
    _ = try f.addRet(gpa, bb0, &.{x0});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    const vtmp = a64_target.emitter_scratch_fp.index();
    var saw_aese = false;
    var saw_aesd = false;
    var saw_aesmc = false;
    var saw_aesimc = false;
    var saw_pmull = false;
    var saw_pmull2 = false;
    var saw_tbl = false;
    var saw_ext12 = false;

    // 2-operand RMW ops (`aese`, `aesd`)
    inline for (.{
        .{ .a64_aese, @as(u32, 0x4e284800), &saw_aese },
        .{ .a64_aesd, @as(u32, 0x4e285800), &saw_aesd },
    }) |entry| {
        const vi = findOp(&e.isel.vfunc, entry[0]).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const b = e.alloc.operand_regs[vi.operands.start + 2].index();
        const rd = if (dst == b) vtmp else dst;
        const exp: u32 = entry[1] | (@as(u32, b) << 5) | rd;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) entry[2].* = true;
        }
    }

    // Pure unary ops (`aesmc`, `aesimc`)
    inline for (.{
        .{ .a64_aesmc, @as(u32, 0x4e286800), &saw_aesmc },
        .{ .a64_aesimc, @as(u32, 0x4e287800), &saw_aesimc },
    }) |entry| {
        const vi = findOp(&e.isel.vfunc, entry[0]).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const src = e.alloc.operand_regs[vi.operands.start + 1].index();
        const exp: u32 = entry[1] | (@as(u32, src) << 5) | dst;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) entry[2].* = true;
        }
    }

    // Pure 3-register binary ops (`pmull`, `pmull2`, `tbl`, `ext #12`)
    inline for (.{
        .{ .a64_pmull, @as(u32, 0x0ee0e000), &saw_pmull },
        .{ .a64_pmull2, @as(u32, 0x4ee0e000), &saw_pmull2 },
        .{ .a64_tbl, @as(u32, 0x4e000000), &saw_tbl },
        .{ .a64_ext12, @as(u32, 0x6e006000), &saw_ext12 },
    }) |entry| {
        const vi = findOp(&e.isel.vfunc, entry[0]).?;
        const dst = e.alloc.operand_regs[vi.operands.start].index();
        const rn = e.alloc.operand_regs[vi.operands.start + 1].index();
        const rm = e.alloc.operand_regs[vi.operands.start + 2].index();
        const exp: u32 = entry[1] | (@as(u32, rm) << 16) | (@as(u32, rn) << 5) | dst;
        for (0..e.mir.body.len) |i| {
            if (instWord(bodyFwdAt(&e.mir, i)) == exp) entry[2].* = true;
        }
    }

    try testing.expect(saw_aese);
    try testing.expect(saw_aesd);
    try testing.expect(saw_aesmc);
    try testing.expect(saw_aesimc);
    try testing.expect(saw_pmull);
    try testing.expect(saw_pmull2);
    try testing.expect(saw_tbl);
    try testing.expect(saw_ext12);
}

// ============================================================================
// Wave A1 `emitMir` unit tests (Vectorized bulk mem, LSE, LRCPC/2, crypto tied-defs)
// ============================================================================

test "AArch64 emitMir Wave A1: FEAT_LSE atomic_rmw exact llvm-mc encodings across widths & orderings" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const sizes = [_]struct { sty: ScalarType, sz: u32 }{
        .{ .sty = .i8, .sz = 0 },
        .{ .sty = .i16, .sz = 1 },
        .{ .sty = .i32, .sz = 2 },
        .{ .sty = .i64, .sz = 3 },
    };
    const orderings = [_]struct { ord: ir.AtomicOrdering, ar: u32 }{
        .{ .ord = .monotonic, .ar = 0x0000_0000 },
        .{ .ord = .acquire, .ar = 0x0080_0000 },
        .{ .ord = .release, .ar = 0x0040_0000 },
        .{ .ord = .acq_rel, .ar = 0x00c0_0000 },
        .{ .ord = .seq_cst, .ar = 0x00c0_0000 },
    };
    const lse_ops = [_]struct { op: ir.AtomicRmwOp, opc: u32, uses_scratch: bool }{
        .{ .op = .add, .opc = 0, .uses_scratch = false },
        .{ .op = .sub, .opc = 0, .uses_scratch = true },
        .{ .op = .bit_and, .opc = 1, .uses_scratch = true },
        .{ .op = .bit_xor, .opc = 2, .uses_scratch = false },
        .{ .op = .bit_or, .opc = 3, .uses_scratch = false },
        .{ .op = .max_s, .opc = 4, .uses_scratch = false },
        .{ .op = .min_s, .opc = 5, .uses_scratch = false },
        .{ .op = .max_u, .opc = 6, .uses_scratch = false },
        .{ .op = .min_u, .opc = 7, .uses_scratch = false },
        .{ .op = .xchg, .opc = 8, .uses_scratch = false },
    };

    for (sizes) |sc| {
        for (orderings) |oc| {
            for (lse_ops) |lo| {
                var f = ir.Func.init("w1_lse_rmw", t64);
                defer f.deinit(gpa);
                try f.addRetType(gpa, sc.sty);
                const bb0 = try f.addBlock(gpa);
                const ptr = try f.addBlockParam(gpa, bb0, .ptr);
                const val = try f.addBlockParam(gpa, bb0, sc.sty);
                var flags = ir.MemFlags.fromAlign(sc.sty.byteSize(t64));
                flags.is_atomic = true;
                flags.ordering = oc.ord;
                const old = try f.appendInst(gpa, bb0, .atomic_rmw, sc.sty, .{
                    .atomic_rmw = .{ .op = lo.op, .flags = flags, .ptr = ptr, .val = val },
                });
                _ = try f.addRet(gpa, bb0, &.{old});

                var e = try emitTestFuncOpts(gpa, &f, .{ .has_lse = true });
                defer {
                    e.mir.deinit(gpa);
                    e.alloc.deinit(gpa);
                    e.isel.deinit(gpa);
                }

                const vi = findOp(&e.isel.vfunc, .atomic_rmw).?;
                const dst = e.alloc.operand_regs[vi.operands.start].index();
                const rn = e.alloc.operand_regs[vi.operands.start + 1].index();
                const rs: u32 = if (lo.uses_scratch) 17 else e.alloc.operand_regs[vi.operands.start + 2].index();
                const expected_word: u32 = (sc.sz << 30) | 0x3820_0000 | oc.ar | (rs << 16) | (lo.opc << 12) | (@as(u32, rn) << 5) | dst;

                var saw_lse = false;
                for (0..e.mir.body.len) |i| {
                    if (instWord(bodyFwdAt(&e.mir, i)) == expected_word) saw_lse = true;
                }
                try testing.expect(saw_lse);
                // LSE sequence is 1 inst (or 2 for `.sub`/`.bit_and`), never an LL/SC loop!
                const max_body: usize = if (lo.uses_scratch) 3 else 2;
                try testing.expect(e.mir.body.len <= max_body);
            }
        }
    }

    // `.bit_nand` under `+lse` MUST still fall back to LL/SC (ARMv8.1-A has no `LDNAND`).
    {
        var f = ir.Func.init("w1_lse_nand_fallback", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        flags.ordering = .monotonic;
        const old = try f.appendInst(gpa, bb0, .atomic_rmw, .i64, .{
            .atomic_rmw = .{ .op = .bit_nand, .flags = flags, .ptr = ptr, .val = val },
        });
        _ = try f.addRet(gpa, bb0, &.{old});

        var e = try emitTestFuncOpts(gpa, &f, .{ .has_lse = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Monotonic LL/SC emits bare `ldxr x0, [x1]` (0xc85f_7c20) + `stxr w16, x17, [x1]` (0xc810_7c31).
        var saw_ldxr = false;
        var saw_stxr = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if (w == 0xc85f_7c20) saw_ldxr = true;
            if (w == 0xc810_7c31) saw_stxr = true;
        }
        try testing.expect(saw_ldxr);
        try testing.expect(saw_stxr);
    }
}

test "AArch64 emitMir Wave A1: FEAT_LSE CAS exact llvm-mc encodings & LL/SC ordering matrix" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const sizes = [_]struct { sty: ScalarType, sz: u32 }{
        .{ .sty = .i8, .sz = 0 },
        .{ .sty = .i16, .sz = 1 },
        .{ .sty = .i32, .sz = 2 },
        .{ .sty = .i64, .sz = 3 },
    };
    const orderings = [_]struct { ord: ir.AtomicOrdering, cas_bits: u32, ldxr_o0: u32, stxr_o0: u32 }{
        .{ .ord = .monotonic, .cas_bits = 0x0000_0000, .ldxr_o0 = 0, .stxr_o0 = 0 },
        .{ .ord = .acquire, .cas_bits = 0x0040_0000, .ldxr_o0 = 0x8000, .stxr_o0 = 0 },
        .{ .ord = .release, .cas_bits = 0x0000_8000, .ldxr_o0 = 0, .stxr_o0 = 0x8000 },
        .{ .ord = .acq_rel, .cas_bits = 0x0040_8000, .ldxr_o0 = 0x8000, .stxr_o0 = 0x8000 },
        .{ .ord = .seq_cst, .cas_bits = 0x0040_8000, .ldxr_o0 = 0x8000, .stxr_o0 = 0x8000 },
    };

    for (sizes) |sc| {
        for (orderings) |oc| {
            var f = ir.Func.init("w1_cas", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sc.sty);
            const bb0 = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb0, .ptr);
            const exp = try f.addBlockParam(gpa, bb0, sc.sty);
            const new_v = try f.addBlockParam(gpa, bb0, sc.sty);
            var flags = ir.MemFlags.fromAlign(sc.sty.byteSize(t64));
            flags.is_atomic = true;
            flags.ordering = oc.ord;
            const old = try f.appendInst(gpa, bb0, .atomic_cmpxchg, sc.sty, .{
                .atomic_cmpxchg = .{ .is_weak = false, .flags = flags, .ptr = ptr, .expected = exp, .new_val = new_v },
            });
            _ = try f.addRet(gpa, bb0, &.{old});

            // 1. With `+lse`: single `CAS{B,H,}{,A,L,AL}` instruction (zero `CLREX`, zero LL/SC loop).
            {
                var e = try emitTestFuncOpts(gpa, &f, .{ .has_lse = true });
                defer {
                    e.mir.deinit(gpa);
                    e.alloc.deinit(gpa);
                    e.isel.deinit(gpa);
                }
                const vi = findOp(&e.isel.vfunc, .atomic_cmpxchg).?;
                const dst = e.alloc.operand_regs[vi.operands.start].index();
                const rn = e.alloc.operand_regs[vi.operands.start + 1].index();
                const exp_r = e.alloc.operand_regs[vi.operands.start + 2].index();
                const rt = e.alloc.operand_regs[vi.operands.start + 3].index();
                try testing.expectEqual(exp_r, dst); // tied def == expected!
                const want_cas: u32 = (sc.sz << 30) | 0x08a0_7c00 | oc.cas_bits | (@as(u32, dst) << 16) | (@as(u32, rn) << 5) | rt;
                var saw_cas = false;
                for (e.mir.body) |inst| {
                    if (instWord(inst) == want_cas) saw_cas = true;
                    try testing.expect(instWord(inst) != instWord(.clrex(0b1111)));
                }
                try testing.expect(saw_cas);
            }

            // 2. Without `+lse`: LL/SC honors exact `ldxr`/`ldaxr` and `stxr`/`stlxr` ordering bits.
            {
                var e = try emitTestFuncOpts(gpa, &f, .{ .has_lse = false });
                defer {
                    e.mir.deinit(gpa);
                    e.alloc.deinit(gpa);
                    e.isel.deinit(gpa);
                }
                const want_ldxr: u32 = (sc.sz << 30) | 0x085f_7c00 | oc.ldxr_o0 | (1 << 5) | 0;
                const want_stxr: u32 = (sc.sz << 30) | 0x0800_7c00 | oc.stxr_o0 | (16 << 16) | (1 << 5) | 3;
                var saw_ldxr = false;
                var saw_stxr = false;
                for (e.mir.body) |inst| {
                    const w = instWord(inst);
                    if (w == want_ldxr) saw_ldxr = true;
                    if (w == want_stxr) saw_stxr = true;
                }
                try testing.expect(saw_ldxr);
                try testing.expect(saw_stxr);
            }
        }
    }
}

test "AArch64 emitMir Wave A1: atomic load/store exact ordering (LDR/STR, LDAR/STLR, LDAPR, LDAPUR/STLUR)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const sizes = [_]struct { sty: ScalarType, sz: u32 }{
        .{ .sty = .i8, .sz = 0 },
        .{ .sty = .i16, .sz = 1 },
        .{ .sty = .i32, .sz = 2 },
        .{ .sty = .i64, .sz = 3 },
    };

    for (sizes) |sc| {
        const align_b = sc.sty.byteSize(t64);

        // 1. `.unordered` and `.monotonic` emit plain `LDR`/`STR` with scaled offset (NO `LDAR`/`STLR`!).
        for ([_]ir.AtomicOrdering{ .unordered, .monotonic }) |ord| {
            var f = ir.Func.init("w1_atomic_mono", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sc.sty);
            const bb0 = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb0, .ptr);
            const val = try f.addBlockParam(gpa, bb0, sc.sty);
            var flags = ir.MemFlags.fromAlign(align_b);
            flags.is_atomic = true;
            flags.ordering = ord;
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = val, .off = 16, .flags = flags } });
            const ld = try f.appendInst(gpa, bb0, .load, sc.sty, .{ .load = .{ .ptr = ptr, .off = 16, .flags = flags } });
            _ = try f.addRet(gpa, bb0, &.{ld});

            var e = try emitTestFuncOpts(gpa, &f, .{ .has_rcpc = true, .has_rcpc_immo = true });
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            const ldar_pat = (sc.sz << 30) | 0x08df_fc00;
            const stlr_pat = (sc.sz << 30) | 0x089f_fc00;
            const ldapr_pat = (sc.sz << 30) | 0x38bf_c000;
            for (e.mir.body) |inst| {
                const w = instWord(inst);
                try testing.expect((w & 0xffff_fc00) != ldar_pat);
                try testing.expect((w & 0xffff_fc00) != stlr_pat);
                try testing.expect((w & 0xffff_fc00) != ldapr_pat);
            }
            // Plain scaled-offset `str` + `ldr` = 2 body instructions total (no `add x17`!).
            try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        }

        // 2. `.acquire` load with `off == 0`: baseline -> `LDAR`, `+rcpc` -> `LDAPR`.
        {
            var f = ir.Func.init("w1_atomic_acq0", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sc.sty);
            const bb0 = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb0, .ptr);
            var flags = ir.MemFlags.fromAlign(align_b);
            flags.is_atomic = true;
            flags.ordering = .acquire;
            const ld = try f.appendInst(gpa, bb0, .load, sc.sty, .{ .load = .{ .ptr = ptr, .off = 0, .flags = flags } });
            _ = try f.addRet(gpa, bb0, &.{ld});

            var e_base = try emitTestFuncOpts(gpa, &f, .{});
            defer {
                e_base.mir.deinit(gpa);
                e_base.alloc.deinit(gpa);
                e_base.isel.deinit(gpa);
            }
            try testing.expectEqual((sc.sz << 30) | 0x08df_fc00, instWord(bodyFwdAt(&e_base.mir, 0)) & 0xffff_fc00);

            var e_rcpc = try emitTestFuncOpts(gpa, &f, .{ .has_rcpc = true });
            defer {
                e_rcpc.mir.deinit(gpa);
                e_rcpc.alloc.deinit(gpa);
                e_rcpc.isel.deinit(gpa);
            }
            try testing.expectEqual((sc.sz << 30) | 0x38bf_c000, instWord(bodyFwdAt(&e_rcpc.mir, 0)) & 0xffff_fc00);
        }

        // 3. `.acquire` load & `.release`/`.seq_cst` store with non-zero offset in `[-256, 255]` under `+rcpc-immo`:
        //    emits single-instruction `LDAPUR` and `STLUR` (zero `add x17`), while `.seq_cst` load stays `LDAR`.
        for ([_]i32{ 16, -16 }) |off| {
            var f = ir.Func.init("w1_atomic_rcpc2", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sc.sty);
            const bb0 = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb0, .ptr);
            const val = try f.addBlockParam(gpa, bb0, sc.sty);
            var f_rel = ir.MemFlags.fromAlign(align_b);
            f_rel.is_atomic = true;
            f_rel.ordering = .release;
            var f_acq = ir.MemFlags.fromAlign(align_b);
            f_acq.is_atomic = true;
            f_acq.ordering = .acquire;
            var f_sc = ir.MemFlags.fromAlign(align_b);
            f_sc.is_atomic = true;
            f_sc.ordering = .seq_cst;
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = val, .off = off, .flags = f_rel } });
            const a = try f.appendInst(gpa, bb0, .load, sc.sty, .{ .load = .{ .ptr = ptr, .off = off, .flags = f_acq } });
            const b = try f.appendInst(gpa, bb0, .load, sc.sty, .{ .load = .{ .ptr = ptr, .off = off, .flags = f_sc } });
            const sum = try f.appendInst(gpa, bb0, .add, sc.sty, .{ .bin = .{ .a = a, .b = b } });
            _ = try f.addRet(gpa, bb0, &.{sum});

            var e = try emitTestFuncOpts(gpa, &f, .{ .has_rcpc = true, .has_rcpc_immo = true });
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            const imm9_bits: u32 = @as(u9, @bitCast(@as(i9, @intCast(off))));
            const want_stlur = (sc.sz << 30) | 0x1900_0000 | (imm9_bits << 12);
            const want_ldapur = (sc.sz << 30) | 0x1940_0000 | (imm9_bits << 12);
            const want_ldar = (sc.sz << 30) | 0x08df_fc00;
            var saw_stlur = false;
            var saw_ldapur = false;
            var saw_ldar = false;
            for (e.mir.body) |inst| {
                const w = instWord(inst);
                if ((w & 0xffff_fc00) == want_stlur) saw_stlur = true;
                if ((w & 0xffff_fc00) == want_ldapur) saw_ldapur = true;
                if ((w & 0xffff_fc00) == want_ldar) saw_ldar = true;
            }
            try testing.expect(saw_stlur);
            try testing.expect(saw_ldapur);
            try testing.expect(saw_ldar); // `.seq_cst` load MUST NOT weaken to `LDAPUR`/`LDAPR`!
        }
    }
}

test "AArch64 emitMir Wave A1: vectorized small-const & dynamic memcpy/memmove/memset (NEON & !NEON)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const isNeonOrFpInst = struct {
        fn check(w: u32) bool {
            // SIMD&FP load/store (`bit 26 == 1` with `bits 27:25 == 0b10x` / `0b11x`) or
            // Advanced SIMD data processing (`bits 28:25 == 0b0111`).
            const op0 = (w >> 25) & 0xf;
            if ((op0 & 0b0101) == 0b0100 and ((w >> 26) & 1) == 1) return true; // FP/SIMD ld/st
            if (op0 == 0b0111 or op0 == 0b1111) return true; // SIMD/FP data processing
            return false;
        }
    }.check;

    // 1. Small constant `memcpy`, `memmove`, `memset` across representative sizes 0..64B.
    const small_sizes = [_]u64{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 49, 63, 64 };
    for ([_]bool{ true, false }) |has_neon| {
        for (small_sizes) |sz| {
            // 1a. `memcpy`
            {
                var f = ir.Func.init("w1_sm_memcpy", t64);
                defer f.deinit(gpa);
                const bb0 = try f.addBlock(gpa);
                const dst = try f.addBlockParam(gpa, bb0, .ptr);
                const src = try f.addBlockParam(gpa, bb0, .ptr);
                const len_c = try f.addIconst(gpa, bb0, .i64, sz);
                _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
                    .dst = dst,
                    .src_or_byte = src,
                    .len = len_c,
                    .flags = ir.MemFlags.fromAlign(1),
                } });
                _ = try f.addRet(gpa, bb0, &.{});
                var e = try emitTestFuncOpts(gpa, &f, .{ .has_neon = has_neon });
                defer {
                    e.mir.deinit(gpa);
                    e.alloc.deinit(gpa);
                    e.isel.deinit(gpa);
                }
                if (sz == 0) {
                    try testing.expectEqual(@as(usize, 0), e.mir.body.len);
                } else {
                    try testing.expect(e.mir.body.len > 0 and e.mir.body.len <= 10);
                    // Zero branches in straight-line small const `memcpy`!
                    for (e.mir.body) |inst| {
                        const w = instWord(inst);
                        if (!has_neon) try testing.expect(!isNeonOrFpInst(w));
                        const top6 = w >> 26;
                        try testing.expect(top6 != 0b000101 and top6 != 0b010101 and top6 != 0b101101 and top6 != 0b001101);
                    }
                    // 32B/64B NEON uses `ldp q30, q31` + `stp q30, q31` (2 and 4 insts!).
                    if (has_neon and sz == 32) try testing.expectEqual(@as(usize, 2), e.mir.body.len);
                    if (has_neon and sz == 64) try testing.expectEqual(@as(usize, 4), e.mir.body.len);
                }
            }

            // 1b. `memmove` (verify all loads precede all stores for straight-line sizes!)
            {
                var f = ir.Func.init("w1_sm_memmove", t64);
                defer f.deinit(gpa);
                const bb0 = try f.addBlock(gpa);
                const dst = try f.addBlockParam(gpa, bb0, .ptr);
                const src = try f.addBlockParam(gpa, bb0, .ptr);
                const len_c = try f.addIconst(gpa, bb0, .i64, sz);
                _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
                    .dst = dst,
                    .src_or_byte = src,
                    .len = len_c,
                    .flags = ir.MemFlags.fromAlign(1),
                } });
                _ = try f.addRet(gpa, bb0, &.{});
                var e = try emitTestFuncOpts(gpa, &f, .{ .has_neon = has_neon });
                defer {
                    e.mir.deinit(gpa);
                    e.alloc.deinit(gpa);
                    e.isel.deinit(gpa);
                }
                if (sz == 0) {
                    try testing.expectEqual(@as(usize, 0), e.mir.body.len);
                } else {
                    const straight_line = (has_neon and sz <= 64) or (!has_neon and sz <= 16);
                    var saw_store = false;
                    for (0..e.mir.body.len) |i| {
                        const w = instWord(bodyFwdAt(&e.mir, i));
                        if (!has_neon) try testing.expect(!isNeonOrFpInst(w));
                        if (straight_line) {
                            // Bit 22 is `L` (1=load, 0=store) on both `LDR/STR/LDUR/STUR` and `LDP/STP`.
                            const is_load = ((w >> 22) & 1) == 1;
                            if (is_load) {
                                // Every load MUST precede every store for overlap-safe small `memmove`!
                                try testing.expect(!saw_store);
                            } else {
                                saw_store = true;
                            }
                        }
                    }
                    if (straight_line) try testing.expect(saw_store);
                }
            }

            // 1c. `memset` (zero byte, non-zero const byte `0xaa`, and dynamic byte)
            for ([_]?u8{ 0, 0xaa, null }) |byte_opt| {
                var f = ir.Func.init("w1_sm_memset", t64);
                defer f.deinit(gpa);
                const bb0 = try f.addBlock(gpa);
                const dst = try f.addBlockParam(gpa, bb0, .ptr);
                const val_id = if (byte_opt) |b|
                    try f.addIconst(gpa, bb0, .i8, b)
                else
                    try f.addBlockParam(gpa, bb0, .i8);
                const len_c = try f.addIconst(gpa, bb0, .i64, sz);
                _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
                    .dst = dst,
                    .src_or_byte = val_id,
                    .len = len_c,
                    .flags = ir.MemFlags.fromAlign(1),
                } });
                _ = try f.addRet(gpa, bb0, &.{});
                var e = try emitTestFuncOpts(gpa, &f, .{ .has_neon = has_neon });
                defer {
                    e.mir.deinit(gpa);
                    e.alloc.deinit(gpa);
                    e.isel.deinit(gpa);
                }
                if (sz == 0) {
                    try testing.expectEqual(@as(usize, 0), e.mir.body.len);
                } else {
                    try testing.expect(e.mir.body.len > 0);
                    for (e.mir.body) |inst| {
                        const w = instWord(inst);
                        if (!has_neon) try testing.expect(!isNeonOrFpInst(w));
                    }
                    // 64B zero-fill with NEON is 3 instructions (`movi v30.16b, #0` + 2x `stp q30, q30`)!
                    if (has_neon and sz == 64 and byte_opt != null and byte_opt.? == 0) {
                        try testing.expectEqual(@as(usize, 3), e.mir.body.len);
                    }
                }
            }
        }
    }

    // 2. Dynamic `memcpy`, `memmove`, `memset`: verify 32B/iter `LDP`/`STP` `Q` loops with NEON
    //    and 16B/iter `LDP`/`STP` `X` loops with ZERO NEON instructions when `!has_neon`!
    const ldp_q30_q31_post32 = instWord(.ldp(.q30, .q31, .{ .post_index = .{ .base = .x17, .index = 32 } }));
    const stp_q30_q31_post32 = instWord(.stp(.q30, .q31, .{ .post_index = .{ .base = .x16, .index = 32 } }));
    const stp_q30_q30_post32 = instWord(.stp(.q30, .q30, .{ .post_index = .{ .base = .x16, .index = 32 } }));
    const ldp_q30_q31_pre32 = instWord(.ldp(.q30, .q31, .{ .pre_index = .{ .base = .x17, .index = -32 } }));
    const stp_q30_q31_pre32 = instWord(.stp(.q30, .q31, .{ .pre_index = .{ .base = .x16, .index = -32 } }));
    const ldp_x9_x10_post16 = instWord(.ldp(.x9, .x10, .{ .post_index = .{ .base = .x17, .index = 16 } }));
    const stp_x9_x10_post16 = instWord(.stp(.x9, .x10, .{ .post_index = .{ .base = .x16, .index = 16 } }));

    for ([_]bool{ true, false }) |has_neon| {
        // 2a. Dynamic `memcpy`
        {
            var f = ir.Func.init("w1_dyn_memcpy", t64);
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const src = try f.addBlockParam(gpa, bb0, .ptr);
            const len = try f.addBlockParam(gpa, bb0, .i64);
            _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
                .dst = dst,
                .src_or_byte = src,
                .len = len,
                .flags = ir.MemFlags.fromAlign(1),
            } });
            _ = try f.addRet(gpa, bb0, &.{});
            var e = try emitTestFuncOpts(gpa, &f, .{ .has_neon = has_neon });
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            var saw_ldp = false;
            var saw_stp = false;
            for (e.mir.body) |inst| {
                const w = instWord(inst);
                if (!has_neon) try testing.expect(!isNeonOrFpInst(w));
                if (w == (if (has_neon) ldp_q30_q31_post32 else ldp_x9_x10_post16)) saw_ldp = true;
                if (w == (if (has_neon) stp_q30_q31_post32 else stp_x9_x10_post16)) saw_stp = true;
            }
            try testing.expect(saw_ldp and saw_stp);
        }

        // 2b. Dynamic `memmove` (verify both forward post-index and backward pre-index loops!)
        {
            var f = ir.Func.init("w1_dyn_memmove", t64);
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const src = try f.addBlockParam(gpa, bb0, .ptr);
            const len = try f.addBlockParam(gpa, bb0, .i64);
            _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
                .dst = dst,
                .src_or_byte = src,
                .len = len,
                .flags = ir.MemFlags.fromAlign(1),
            } });
            _ = try f.addRet(gpa, bb0, &.{});
            var e = try emitTestFuncOpts(gpa, &f, .{ .has_neon = has_neon });
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            var saw_fwd = false;
            var saw_bwd = false;
            for (e.mir.body) |inst| {
                const w = instWord(inst);
                if (!has_neon) try testing.expect(!isNeonOrFpInst(w));
                if (has_neon) {
                    if (w == ldp_q30_q31_post32) saw_fwd = true;
                    if (w == ldp_q30_q31_pre32 or w == stp_q30_q31_pre32) saw_bwd = true;
                } else {
                    if (w == ldp_x9_x10_post16) saw_fwd = true;
                    if (w == instWord(.ldp(.x9, .x10, .{ .pre_index = .{ .base = .x17, .index = -16 } }))) saw_bwd = true;
                }
            }
            try testing.expect(saw_fwd and saw_bwd);
        }

        // 2c. Dynamic `memset` (constant 0 byte AND dynamic byte)
        for ([_]bool{ true, false }) |const_zero| {
            var f = ir.Func.init("w1_dyn_memset", t64);
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const val = if (const_zero) try f.addIconst(gpa, bb0, .i8, 0) else try f.addBlockParam(gpa, bb0, .i8);
            const len = try f.addBlockParam(gpa, bb0, .i64);
            _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
                .dst = dst,
                .src_or_byte = val,
                .len = len,
                .flags = ir.MemFlags.fromAlign(1),
            } });
            _ = try f.addRet(gpa, bb0, &.{});
            var e = try emitTestFuncOpts(gpa, &f, .{ .has_neon = has_neon });
            defer {
                e.mir.deinit(gpa);
                e.alloc.deinit(gpa);
                e.isel.deinit(gpa);
            }
            const want_stp = if (has_neon)
                stp_q30_q30_post32
            else if (const_zero)
                instWord(.stp(.xzr, .xzr, .{ .post_index = .{ .base = .x16, .index = 16 } }))
            else
                instWord(.stp(.x9, .x9, .{ .post_index = .{ .base = .x16, .index = 16 } }));
            var saw_stp = false;
            for (e.mir.body) |inst| {
                const w = instWord(inst);
                if (!has_neon) try testing.expect(!isNeonOrFpInst(w));
                if (w == want_stp) saw_stp = true;
            }
            try testing.expect(saw_stp);
        }
    }
}

test "AArch64 emitMir Wave A1: crypto tied-defs eliminate redundant ORR moves on SHA-256 & AES chains" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Straight AES round chain: `aese(v0, v1) -> aesmc -> aese(_, v2) -> aesmc -> aesd(_, v1)`
    // With `.tied = 1` on `aese`/`aesd`, every step updates `v0` in place with ZERO `orr v.16b` moves!
    var f = ir.Func.init("w1_aes_chain", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .v128);
    const bb0 = try f.addBlock(gpa);
    const state = try f.addBlockParam(gpa, bb0, .v128);
    const k0 = try f.addBlockParam(gpa, bb0, .v128);
    const k1 = try f.addBlockParam(gpa, bb0, .v128);

    const r0 = try f.appendInst(gpa, bb0, .a64_aese, .v128, .{ .bin = .{ .a = state, .b = k0 } });
    const r1 = try f.appendInst(gpa, bb0, .a64_aesmc, .v128, .{ .un = .{ .a = r0 } });
    const r2 = try f.appendInst(gpa, bb0, .a64_aese, .v128, .{ .bin = .{ .a = r1, .b = k1 } });
    const r3 = try f.appendInst(gpa, bb0, .a64_aesmc, .v128, .{ .un = .{ .a = r2 } });
    const r4 = try f.appendInst(gpa, bb0, .a64_aesd, .v128, .{ .bin = .{ .a = r3, .b = k0 } });
    _ = try f.addRet(gpa, bb0, &.{r4});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    // Count `orr vD.16b, vN.16b, vM.16b` (encoding `0x4ea0_1c00`, mask `0xffe0_fc00`): MUST be 0!
    var orr_count: usize = 0;
    for (e.mir.body) |inst| {
        const w = instWord(inst);
        if ((w & 0xffe0_fc00) == 0x4ea0_1c00) orr_count += 1;
    }
    try testing.expectEqual(@as(usize, 0), orr_count);
    try testing.expectEqual(@as(usize, 5), e.mir.body.len);

    // SHA-256 schedule + hash chain: `su0(v0, v1) -> su1(_, v2, v3) -> h(_, v1, v2) -> h2(_, v2, v3)`: ZERO `orr`!
    var f_sha = ir.Func.init("w1_sha_chain", t64);
    defer f_sha.deinit(gpa);
    try f_sha.addRetType(gpa, .v128);
    const sbb = try f_sha.addBlock(gpa);
    const s0 = try f_sha.addBlockParam(gpa, sbb, .v128);
    const s1 = try f_sha.addBlockParam(gpa, sbb, .v128);
    const s2 = try f_sha.addBlockParam(gpa, sbb, .v128);
    const s3 = try f_sha.addBlockParam(gpa, sbb, .v128);
    const su0 = try f_sha.appendInst(gpa, sbb, .a64_sha256su0, .v128, .{ .bin = .{ .a = s0, .b = s1 } });
    const su1 = try f_sha.appendInst(gpa, sbb, .a64_sha256su1, .v128, .{ .fma = .{ .a = su0, .b = s2, .c = s3 } });
    const h1 = try f_sha.appendInst(gpa, sbb, .a64_sha256h, .v128, .{ .fma = .{ .a = su1, .b = s1, .c = s2 } });
    const h2 = try f_sha.appendInst(gpa, sbb, .a64_sha256h2, .v128, .{ .fma = .{ .a = h1, .b = s2, .c = s3 } });
    _ = try f_sha.addRet(gpa, sbb, &.{h2});

    var e_sha = try emitTestFunc(gpa, &f_sha);
    defer {
        e_sha.mir.deinit(gpa);
        e_sha.alloc.deinit(gpa);
        e_sha.isel.deinit(gpa);
    }
    var sha_orr_count: usize = 0;
    for (e_sha.mir.body) |inst| {
        const w = instWord(inst);
        if ((w & 0xffe0_fc00) == 0x4ea0_1c00) sha_orr_count += 1;
    }
    try testing.expectEqual(@as(usize, 0), sha_orr_count);
    try testing.expectEqual(@as(usize, 4), e_sha.mir.body.len);
}

// ============================================================================
// Wave A2: Base ARMv8.0-A codegen tests (byte-for-byte verified vs llvm-mc)
// ============================================================================

test "AArch64 emitMir Wave A2: scaled reg-offset loads/stores, LDRSB/SH/SW, and ADRP+LDR/STR fusion" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Scaled register-offset loads: `[x0, x1, lsl #3]` (shl & mul), `[x0, w1, uxtw #2]`, `[x0, w1, sxtw #3]`, NEON `[x0, x1, lsl #4]`.
    {
        var f = ir.Func.init("w2_ldr_idx_lsl3", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{ld});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Single instruction: `ldr x0, [x0, x1, lsl #3]` = 0xf861_7800 (llvm-mc oracle).
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xf861_7800), instWord(bodyFwdAt(&e.mir, 0)));
    }
    {
        // `ptr_add(base, mul(zext(idx32), 4))` -> `ldr w0, [x0, w1, uxtw #2]` = 0xb861_5800.
        var f = ir.Func.init("w2_ldr_idx_uxtw2", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx32 = try f.addBlockParam(gpa, bb0, .i32);
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx32 } });
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const scaled = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = zx, .b = c4 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = scaled } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{ld});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xb861_5800), instWord(bodyFwdAt(&e.mir, 0)));
    }
    {
        // `store` with `sxtw #3`: `str x2, [x0, w1, sxtw #3]` = 0xf821_d802.
        var f = ir.Func.init("w2_str_idx_sxtw3", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx32 = try f.addBlockParam(gpa, bb0, .i32);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = idx32 } });
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = sx, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = val, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xf821_d802), instWord(bodyFwdAt(&e.mir, 0)));
    }
    {
        // NEON `v128` scaled load & store: `ldr q0, [x0, x1, lsl #4]` (0x3ce1_7800), `str q0, [x0, x1, lsl #4]` (0x3ca1_7800).
        var f = ir.Func.init("w2_v128_idx_lsl4", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c4a = try f.addIconst(gpa, bb0, .i64, 4);
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c4a } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh1 } });
        const ld = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c4a } });
        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh2 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p2, .val = ld, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0x3ce1_7800), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(@as(u32, 0x3ca1_7800), instWord(bodyFwdAt(&e.mir, 1)));
    }

    // 2. Sign-extending loads: `LDRSB`/`LDRSH`/`LDRSW` (unsigned, unscaled `LDUR*`, and scaled indexed).
    {
        var f = ir.Func.init("w2_sext_loads", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        // `ldrsb x, [x0, #4]` + `ldursh x, [x0, #-4]` + `ldrsw x, [x0, x1, lsl #2]`
        const b8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = base, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        const s8 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = b8 } });
        const h16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = base, .off = -4, .flags = ir.MemFlags.fromAlign(2) } });
        const s16 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = h16 } });
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const pw = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh2 } });
        const w32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = pw, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const s32 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = w32 } });
        const sum0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s8, .b = s16 } });
        const sum1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sum0, .b = s32 } });
        _ = try f.addRet(gpa, bb0, &.{sum1});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Exactly 5 instructions: ldrsb, ldursh, ldrsw(idx), add, add (0 separate sbfm!).
        try testing.expectEqual(@as(usize, 5), e.mir.body.len);
        // `ldrsb x*, [x0, #4]` => top bits 0x3980_1000
        try testing.expectEqual(@as(u32, 0x3980_1000), instWord(bodyFwdAt(&e.mir, 0)) & 0xffff_ffe0);
        // `ldursh x*, [x0, #-4]` => 0x789f_c000
        try testing.expectEqual(@as(u32, 0x789f_c000), instWord(bodyFwdAt(&e.mir, 1)) & 0xffff_ffe0);
        // `ldrsw x*, [x0, x1, lsl #2]` => 0xb8a1_7800
        try testing.expectEqual(@as(u32, 0xb8a1_7800), instWord(bodyFwdAt(&e.mir, 2)) & 0xffff_ffe0);
    }

    // 3. Direct `ADRP` + `LDR`/`STR` fusion (2 insts + 2 nav_relocs) vs extern GOT preservation (3 insts).
    {
        var f = ir.Func.init("w2_adrp_ldr_str", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const sym_ld = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 7, .is_extern = false } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sym_ld, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const sym_st = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 8, .is_extern = false } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sym_st, .val = v, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{v});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // 4 instructions total: `adrp x0, 0; ldr x0, [x0, #0]; adrp x17, 0; str x0, [x17, #0]` (no `add`!).
        try testing.expectEqual(@as(usize, 4), e.mir.body.len);
        try testing.expectEqual(@as(usize, 4), e.mir.nav_relocs.len);
        try testing.expectEqual(Instruction.adrp(.x0, 0), bodyFwdAt(&e.mir, 0));
        try testing.expectEqual(Instruction.ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } }), bodyFwdAt(&e.mir, 1));
        try testing.expectEqual(Instruction.adrp(.x17, 0), bodyFwdAt(&e.mir, 2));
        try testing.expectEqual(Instruction.str(.x0, .{ .unsigned_offset = .{ .base = .x17, .offset = 0 } }), bodyFwdAt(&e.mir, 3));
    }
}

test "AArch64 emitMir Wave A2: bitmask immediates, 1-inst repeating MOV, BIC/ORN/EON, shifted ALU, CMN & LSL #12" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Bitmask immediates (`AND #0xff`, `ORR #1`, `EOR #0x80`) + 1-instruction `ORR dst, xzr, #0x0101010101010101`.
    {
        var f = ir.Func.init("w2_bitmask_ops", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const m_ff = try f.addIconst(gpa, bb0, .i64, 0xff);
        const a = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = m_ff } });
        const m_1 = try f.addIconst(gpa, bb0, .i64, 1);
        const o = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = a, .b = m_1 } });
        const m_80 = try f.addIconst(gpa, bb0, .i64, 0x80);
        const eor = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = o, .b = m_80 } });
        const rep = try f.addIconst(gpa, bb0, .i64, 0x0101_0101_0101_0101);
        const r = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = eor, .b = rep } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // `and x0, x0, #0xff`, `orr x0, x0, #1`, `eor x0, x0, #0x80`, `orr x*, xzr, #0x0101...`, `add x0, x0, x*` => 5 insts!
        try testing.expectEqual(@as(usize, 5), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0x9240_1c00), instWord(bodyFwdAt(&e.mir, 0))); // and x0, x0, #0xff
        // Repeating constant materializes in ONE `orr x*, xzr, #0x0101...` (0xb200_c3e0 | rd)!
        try testing.expectEqual(@as(u32, 0xb200_c3e0), instWord(bodyFwdAt(&e.mir, 3)) & 0xffff_ffe0);
    }

    // 2. `BIC`/`ORN`/`EON` + shifted-register `ADD`/`SUB` + `LSL #12` (`+4096`) + `CMN` (`x == -5`).
    {
        var f = ir.Func.init("w2_bic_shifted_cmn", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = b, .b = c3 } });
        const nb = try f.appendInst(gpa, bb0, .bit_not, .i64, .{ .un = .{ .a = sh } });
        const bic_v = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a, .b = nb } });
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = b, .b = c2 } });
        const add_sh = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = bic_v, .b = sh2 } });
        const c4096 = try f.addIconst(gpa, bb0, .i64, 4096);
        const add_12 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = add_sh, .b = c4096 } });
        const cm5 = try f.addIconst(gpa, bb0, .i64, @bitCast(@as(i64, -5)));
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = add_12, .b = cm5 } });
        const res = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = cmp, .t = add_12, .f = b } });
        _ = try f.addRet(gpa, bb0, &.{res});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Exactly 5 instructions: `bic x, x0, x1, lsl #3`; `add x, x, x1, lsl #2`; `add x, x, #1, lsl #12`; `cmn x, #5`; `csel x0, x, x1, eq`!
        try testing.expectEqual(@as(usize, 5), e.mir.body.len);
        // `bic x*, x0, x1, lsl #3` => 0x8a21_0c00
        try testing.expectEqual(@as(u32, 0x8a21_0c00), instWord(bodyFwdAt(&e.mir, 0)) & 0xffff_ffe0);
        // `add x*, x*, x1, lsl #2` => opcode 0x8b01_0800 (mask Rn,Rd)
        try testing.expectEqual(@as(u32, 0x8b01_0800), instWord(bodyFwdAt(&e.mir, 1)) & 0xffff_fc00);
        // `add x*, x*, #1, lsl #12` => 0x9140_0400 (mask Rn,Rd)
        try testing.expectEqual(@as(u32, 0x9140_0400), instWord(bodyFwdAt(&e.mir, 2)) & 0xffff_fc00);
        // `cmn x*, #5` (`adds xzr, x*, #5`) => 0xb100_141f (mask Rn)
        try testing.expectEqual(@as(u32, 0xb100_141f), instWord(bodyFwdAt(&e.mir, 3)) & 0xffff_fc1f);
    }

    // 3. `TST` (`(x & 0xf) == 0`) -> `ands xzr, x0, #0xf` (0xf240_0c1f).
    {
        var f = ir.Func.init("w2_tst_bitmask", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const mf = try f.addIconst(gpa, bb0, .i64, 0xf);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const a = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mf } });
        const c = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = z } });
        _ = try f.addRet(gpa, bb0, &.{c});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xf240_0c1f), instWord(bodyFwdAt(&e.mir, 0))); // tst x0, #0xf
    }
}

test "AArch64 emitMir Wave A2: TBZ/TBNZ (incl. +/-32KiB relaxation) & UBFX/SBFX/BFI/EXTR" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Plain `br_if(cond)` -> 1-instruction `tbz`/`tbnz w0, #0` (not `ands + b.cond`!).
    {
        var f = ir.Func.init("w2_br_if_tbz", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c2 = try f.addIconst(gpa, bb_f, .i64, 2);
        _ = try f.addRet(gpa, bb_f, &.{c2});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Instruction 0 MUST be `tbz w0, #0, ...` (opcode 0x3600_0000, mask 0xfff8_001f).
        try testing.expectEqual(@as(u32, 0x3600_0000), instWord(bodyFwdAt(&e.mir, 0)) & 0xfff8_001f);
    }

    // 2. Fused `br_if((x & (1 << 5)) != 0)` and `br_if(x < 0)` -> `tbnz`/`tbz x0, #5/#63`.
    {
        var f = ir.Func.init("w2_br_signbit_tbnz", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const neg_c = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = z } });
        _ = try f.addBrIf(gpa, bb0, neg_c, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i64, 10);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c2 = try f.addIconst(gpa, bb_f, .i64, 20);
        _ = try f.addRet(gpa, bb_f, &.{c2});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Falls through to `bb_t`, so skips to `bb_f` via `tbz x0, #63, ...` (0xb6f8_0000, mask 0xfff8_001f)!
        try testing.expectEqual(@as(u32, 0xb6f8_0000), instWord(bodyFwdAt(&e.mir, 0)) & 0xfff8_001f);
    }

    // 3. `TBZ`/`TBNZ` ±32 KiB `i16` relaxation in `patchBranches`: > 8192 NOPs MUST relax to `tbnz +8; b target`.
    {
        var f = ir.Func.init("w2_tbz_relax", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var layout = try frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);

        var em: Emitter = .{ .gpa = gpa, .ssa_func = &f, .isel = &isel_res, .alloc = &alloc, .layout = &layout };
        defer em.deinit();
        em.block_starts = try gpa.alloc(u32, 2);
        em.block_starts[0] = 0;
        try em.emitTbzBranch(false, .x0, 63, .{ .block = MBlockId.fromIndex(1) });
        // 9000 NOPs = 36,000 bytes > 32,764 byte `i16` TBZ limit!
        try em.body_fwd.appendNTimes(gpa, .nop(), 9000);
        em.block_starts[1] = @intCast(em.body_fwd.items.len);
        try em.emit(.nop());

        try em.patchBranches();
        // Relaxed into `tbnz x0, #63, +8` followed by `b +(9001 * 4)`!
        try testing.expectEqual(Instruction.tbnz(.x0, 63, 8), em.body_fwd.items[0]);
        try testing.expectEqual(Instruction.b(@intCast(9001 * 4)), em.body_fwd.items[1]);
        try testing.expectEqual(@as(u32, 9002), em.block_starts[1]);
    }

    // 4. `UBFX`, `SBFX`, `BFI`, `EXTR` exact encodings against `llvm-mc`.
    {
        // `ubfx x0, x0, #4, #8` = 0xd344_2c00
        var f = ir.Func.init("w2_ubfx", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const mff = try f.addIconst(gpa, bb0, .i64, 0xff);
        const sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = c4 } });
        const r = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = mff } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xd344_2c00), instWord(bodyFwdAt(&e.mir, 0)));
    }
    {
        // `sbfx w0, w0, #8, #8` = 0x1308_3c00 (`ashr(shl(x, 16), 24)`)
        var f = ir.Func.init("w2_sbfx", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        const c24 = try f.addIconst(gpa, bb0, .i32, 24);
        const lsh = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = x, .b = c16 } });
        const r = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = lsh, .b = c24 } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0x1308_3c00), instWord(bodyFwdAt(&e.mir, 0)));
    }
    {
        // `bfi x0, x1, #8, #16` = 0xb378_3c20 (`(dst & ~0xffff00) | ((src << 8) & 0xffff00)`)
        var f = ir.Func.init("w2_bfi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .i64);
        const src = try f.addBlockParam(gpa, bb0, .i64);
        const keep = try f.addIconst(gpa, bb0, .i64, ~@as(u64, 0x00ff_ff00));
        const mask = try f.addIconst(gpa, bb0, .i64, 0x00ff_ff00);
        const c8 = try f.addIconst(gpa, bb0, .i64, 8);
        const a1 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = dst, .b = keep } });
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = src, .b = c8 } });
        const a2 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = mask } });
        const r = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = a1, .b = a2 } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xb378_3c20), instWord(bodyFwdAt(&e.mir, 0)));
    }
    {
        // `extr x0, x0, x1, #12` = 0x93c1_3000 (`(hi << 52) | (lo >> 12)`)
        var f = ir.Func.init("w2_extr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const c52 = try f.addIconst(gpa, bb0, .i64, 52);
        const c12 = try f.addIconst(gpa, bb0, .i64, 12);
        const lsh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = c52 } });
        const rsh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = c12 } });
        const r = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lsh, .b = rsh } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0x93c1_3000), instWord(bodyFwdAt(&e.mir, 0)));
    }
}

test "AArch64 emitMir Wave A2: MADD/MSUB/MNEG/SMADDL/UMADDL, FMSUB/FNMUL, CSNEG/CSINC/CSINV/CSETM & CCMP" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `MADD`, `MSUB`, `MNEG`, `SMADDL`, `UMULL`
    {
        var f = ir.Func.init("w2_madd", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c = try f.addBlockParam(gpa, bb0, .i64);
        const m = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        const r = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = m, .b = c } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(Instruction.madd(.x0, .x0, .x1, .x2), bodyFwdAt(&e.mir, 0));
    }
    {
        var f = ir.Func.init("w2_smaddl", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const c = try f.addBlockParam(gpa, bb0, .i64);
        const sa = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = a } });
        const sb = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = b } });
        const m = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = sa, .b = sb } });
        const r = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = m, .b = c } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(Instruction.smaddl(.x0, .w0, .w1, .x2), bodyFwdAt(&e.mir, 0));
    }
    {
        // `fmsub d0, d0, d1, d2` (`fma(fneg(a), b, c)`)
        var f = ir.Func.init("w2_fmsub", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .f64);
        const na = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = a } });
        const r = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = na, .b = b, .c = c } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(Instruction.fmsub(.d0, .d0, .d1, .d2), bodyFwdAt(&e.mir, 0));
    }

    // 2. `CSNEG` (`abs(x)` = `CMP x0, #0; CSNEG x0, x0, x0, ge`), `CSINC` (`x + zext(cond)`), `CSETM` (`select(c, -1, 0)`).
    {
        var f = ir.Func.init("w2_abs_csneg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = z } });
        const nx = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = x } });
        const r = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = cmp, .t = nx, .f = x } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(Instruction.subs(.xzr, .x0, .{ .immediate = 0 }), bodyFwdAt(&e.mir, 0));
        try testing.expectEqual(Instruction.csneg(.x0, .x0, .x0, .ge), bodyFwdAt(&e.mir, 1));
    }
    {
        // `x + zext(a == b)` -> `cmp x1, x2; csinc x0, x0, x0, ne` (2 insts!).
        var f = ir.Func.init("w2_add_zext_csinc", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = b } });
        const zc = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = cmp } });
        const r = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = zc } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(Instruction.csinc(.x0, .x0, .x0, .ne), bodyFwdAt(&e.mir, 1));
    }
    {
        // `CSETM`: `select(x < y, -1, 0)` -> `cmp x0, x1; csinv x0, xzr, xzr, ge` (`csetm x0, lt`).
        var f = ir.Func.init("w2_csetm", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const m1 = try f.addIconst(gpa, bb0, .i64, std.math.maxInt(u64));
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = y } });
        const r = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = cmp, .t = m1, .f = z } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xda9f_a3e0), instWord(bodyFwdAt(&e.mir, 1))); // csetm x0, lt
    }

    // 3. `CCMP` range check: `(x >= 1) && (x <= 10)` -> `CMP x0, #1; CCMP x0, #10, #0, ge; B.GT else` (3 insts!).
    {
        var f = ir.Func.init("w2_ccmp_range", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c10 = try f.addIconst(gpa, bb0, .i64, 10);
        const ge1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = x, .b = c1 } });
        const le10 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sle, .a = x, .b = c10 } });
        const both = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = ge1, .b = le10 } });
        _ = try f.addBrIf(gpa, bb0, both, bb_t, &.{}, bb_f, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Entry block: `cmp x0, #1`; `ccmp x0, #10, #0, ge` (0xfa4a_a800); `b.gt bb_f`!
        try testing.expectEqual(Instruction.subs(.xzr, .x0, .{ .immediate = 1 }), bodyFwdAt(&e.mir, 0));
        try testing.expectEqual(@as(u32, 0xfa4a_a800), instWord(bodyFwdAt(&e.mir, 1)));
        try testing.expectEqual(@as(u32, 0x5400_000c), instWord(bodyFwdAt(&e.mir, 2)) & 0xff00_001f); // b.gt
    }
}

test "AArch64 emitMir Wave A2: FMOV #imm8, FCMP #0.0, and dense br_table O(1) jump table" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `FMOV d0, #1.0` (0x1e6e_1000) and `FCMP d0, #0.0` (0x1e60_2008) — 0 GP/FP moves!
    {
        var f = ir.Func.init("w2_fmov_fcmp0", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const f1 = try f.appendInst(gpa, bb0, .fconst, .f64, .{ .imm64 = @bitCast(@as(f64, 1.0)) });
        const f0 = try f.appendInst(gpa, bb0, .fconst, .f64, .{ .imm64 = @bitCast(@as(f64, 0.0)) });
        const cmp = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = x, .b = f0 } });
        const r = try f.appendInst(gpa, bb0, .select, .f64, .{ .select = .{ .cond = cmp, .t = x, .f = f1 } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_fmov1 = false;
        var saw_fcmp0 = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffff_ffe0) == 0x1e6e_1000) saw_fmov1 = true; // fmov d*, #1.0
            if (w == 0x1e60_2008) saw_fcmp0 = true; // fcmp d0, #0.0
        }
        try testing.expect(saw_fmov1);
        try testing.expect(saw_fcmp0);
    }

    // 2. Dense `br_table` (`>= 4` cases) emits O(1) `CMP + B.HS + ADR x16, #16 + LDRSW x17, [x16, x17, LSL #2] + ADD x16, x16, x17 + BR x16` + 4 signed offsets!
    {
        var f = ir.Func.init("w2_br_table_dense", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_c0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_c3 = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const cases = [_]ir.Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_c0, .args = &.{} },
            .{ .lo = 1, .hi = 1, .target = bb_c1, .args = &.{} },
            .{ .lo = 2, .hi = 2, .target = bb_c2, .args = &.{} },
            .{ .lo = 3, .hi = 3, .target = bb_c3, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb0, idx, bb_def, &.{}, &cases);
        inline for (.{ bb_c0, bb_c1, bb_c2, bb_c3, bb_def }, 0..) |bb, ci| {
            const cv = try f.addIconst(gpa, bb, .i64, @intCast(100 + ci));
            _ = try f.addRet(gpa, bb, &.{cv});
        }
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Dispatch header at [0..7):
        // [0] orr x17, xzr, x0
        // [1] subs xzr, x17, #4
        // [2] b.hs bb_def
        // [3] adr x16, #16
        // [4] ldrsw x17, [x16, x17, lsl #2]
        // [5] add x16, x16, x17
        // [6] br x16
        // [7..11) 4-byte PC-relative signed offsets from table[0] (`index 7`)!
        try testing.expectEqual(Instruction.subs(.xzr, .x17, .{ .immediate = 4 }), bodyFwdAt(&e.mir, 1));
        try testing.expectEqual(Instruction.adr(.x16, 16), bodyFwdAt(&e.mir, 3));
        try testing.expectEqual(@as(u32, 0xb8b1_7a11), instWord(bodyFwdAt(&e.mir, 4))); // ldrsw x17, [x16, x17, lsl #2]
        try testing.expectEqual(Instruction.add(.x16, .x16, .{ .register = .x17 }), bodyFwdAt(&e.mir, 5));
        try testing.expectEqual(Instruction.br(.x16), bodyFwdAt(&e.mir, 6));
        // Every table entry must be a positive multiple of 4 pointing into `body[11..]`!
        for (0..4) |ti| {
            const off_i32: i32 = @bitCast(instWord(bodyFwdAt(&e.mir, 7 + ti)));
            try testing.expect(off_i32 >= 16 and @mod(off_i32, 4) == 0);
            const target_inst_idx: usize = 7 + @as(usize, @intCast(@divExact(off_i32, 4)));
            try testing.expect(target_inst_idx < e.mir.body.len);
            // Target block starts with `movz x0, #(100 + ti)`!
            try testing.expectEqual(Instruction.movz(.x0, @intCast(100 + ti), .{ .lsl = .@"0" }), bodyFwdAt(&e.mir, target_inst_idx));
        }
    }
}

test "AArch64 emitMir Wave A2: native i128 ADDS/ADC & SUBS/SBC + body LDP/STP peephole (incl. base-clobber guard)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. 2-limb 128-bit add -> 2 instructions (`ADDS` + `ADC`), 128-bit sub -> 2 instructions (`SUBS` + `SBC`).
    {
        var f = ir.Func.init("w2_add128", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        _ = try f.addRet(gpa, bb0, &.{ lo, hi });
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_adds = false;
        var saw_adc = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffe0_fc00) == 0xab00_0000) saw_adds = true; // adds xD, xN, xM
            if ((w & 0xffe0_fc00) == 0x9a00_0000) saw_adc = true; // adc xD, xN, xM
        }
        try testing.expect(saw_adds and saw_adc);
        try testing.expect(e.mir.body.len <= 4); // `adds` + `adc` (+ at most return reg move)
    }
    {
        var f = ir.Func.init("w2_sub128", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = b1 } });
        const lo = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const hi0 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const hi = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        _ = try f.addRet(gpa, bb0, &.{ lo, hi });
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_subs = false;
        var saw_sbc = false;
        for (e.mir.body) |inst| {
            const w = instWord(inst);
            if ((w & 0xffe0_fc00) == 0xeb00_0000) saw_subs = true; // subs xD, xN, xM
            if ((w & 0xffe0_fc00) == 0xda00_0000) saw_sbc = true; // sbc xD, xN, xM
        }
        try testing.expect(saw_subs and saw_sbc);
        try testing.expect(e.mir.body.len <= 4);
    }

    // 2. Body `LDP`/`STP` peephole: contiguous GP & FP loads/stores coalesce; base-clobber & volatile MUST NOT!
    {
        var f = ir.Func.init("w2_ldp_stp_coalesce", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = src, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = src, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = v0, .off = 16, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = v1, .off = 24, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // 4 memory ops coalesce into exactly 2 instructions: 1 `ldp` + 1 `stp`!
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xa940_0000), instWord(bodyFwdAt(&e.mir, 0)) & 0xffff_8000); // ldp x, x, [x0, #0]
        try testing.expectEqual(@as(u32, 0xa901_0000), instWord(bodyFwdAt(&e.mir, 1)) & 0xffff_8000); // stp x, x, [x1, #16]
    }
    {
        // Negative test 1: pointer-chasing `ldr x0, [x0, #0]; ldr x1, [x0, #8]` (first load overwrites base `x0`) MUST NOT coalesce into `ldp`!
        var f = ir.Func.init("w2_ldp_base_clobber", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const next_p = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const val = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = next_p, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{val});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Even if regalloc puts `next_p` in `x0` (same as `p`), emitter MUST keep 2 separate `ldr`s!
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(Instruction.ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 0 } }), bodyFwdAt(&e.mir, 0));
        try testing.expectEqual(Instruction.ldr(.x0, .{ .unsigned_offset = .{ .base = .x0, .offset = 8 } }), bodyFwdAt(&e.mir, 1));
    }
    {
        // Negative test 2: volatile loads MUST NOT coalesce into `ldp`.
        var f = ir.Func.init("w2_ldp_volatile_guard", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        var vf = ir.MemFlags.fromAlign(8);
        vf.is_volatile = true;
        const a = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = vf } });
        const b = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = vf } });
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 3), e.mir.body.len);
    }
}

test "AArch64 emitMir Wave A2 R1: fneg(fma) preserves IEEE-754 fmadd+fneg while fma(-a,b,-c) fuses fnmadd" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `fneg(fma(a, b, c))` MUST NOT fuse into `fnmadd` (signed-zero & directed-rounding
    //    semantics differ under IEEE-754, e.g. a=1, b=1, c=-1 gives -0.0 vs +0.0).
    {
        var f = ir.Func.init("w2_r1_fneg_fma_no_fuse", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .f64);
        const m = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = a, .b = b, .c = c } });
        const r = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = m } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(Instruction.fmadd(.d0, .d0, .d1, .d2), bodyFwdAt(&e.mir, 0));
        try testing.expectEqual(Instruction.fneg(.d0, .d0), bodyFwdAt(&e.mir, 1));
    }

    // 2. `fma(-a, b, -c)` IS exact for `FNMADD` and MUST still fuse into 1 instruction.
    {
        var f = ir.Func.init("w2_r1_fma_neg_ac_fnmadd", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .f64);
        const na = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = a } });
        const nc = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = c } });
        const r = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = na, .b = b, .c = nc } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(Instruction.fnmadd(.d0, .d0, .d1, .d2), bodyFwdAt(&e.mir, 0));
    }

    // 3. `fneg(fmul(a, b))` IS exact for `FNMUL` and MUST still fuse into 1 instruction.
    {
        var f = ir.Func.init("w2_r1_fneg_fmul_fnmul", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const m = try f.appendInst(gpa, bb0, .fmul, .f64, .{ .bin = .{ .a = a, .b = b } });
        const r = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = m } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(Instruction.fnmul(.d0, .d0, .d1), bodyFwdAt(&e.mir, 0));
    }
}

test "AArch64 emitMir Wave A2 R1: LDP/STP peephole never coalesces across asm_barrier or compiler_barrier" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const mf8 = ir.MemFlags.fromAlign(8);

    // 1. Loads separated by `.asm_barrier` MUST emit 2 separate `ldr`s (no `ldp`).
    {
        var f = ir.Func.init("w2_r1_ldp_asm_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = mf8 } });
        _ = try f.appendInst(gpa, bb0, .asm_barrier, .void, .{ .un = .{ .a = a } });
        const b = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = mf8 } });
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Must be 2 `ldr` + 1 `add` = 3 instructions (never coalesced to `ldp` + `add` = 2).
        try testing.expectEqual(@as(usize, 3), e.mir.body.len);
        // Neither instruction 0 nor 1 is an LDP (`(w & 0x3bc0_0000) == 0x2940_0000`).
        try testing.expect((instWord(bodyFwdAt(&e.mir, 0)) & 0xffc0_0000) == 0xf940_0000); // ldr x, [x, #uimm]
        try testing.expect((instWord(bodyFwdAt(&e.mir, 1)) & 0xffc0_0000) == 0xf940_0000); // ldr x, [x, #uimm]
    }

    // 2. Stores separated by `.asm_barrier` MUST emit 2 separate `str`s (no `stp`).
    {
        var f = ir.Func.init("w2_r1_stp_asm_barrier", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.addBlockParam(gpa, bb0, .i64);
        const v1 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v0, .off = 0, .flags = mf8 } });
        _ = try f.appendInst(gpa, bb0, .asm_barrier, .void, .{ .un = .{ .a = p } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v1, .off = 8, .flags = mf8 } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expect((instWord(bodyFwdAt(&e.mir, 0)) & 0xffc0_0000) == 0xf900_0000); // str x, [x, #uimm]
        try testing.expect((instWord(bodyFwdAt(&e.mir, 1)) & 0xffc0_0000) == 0xf900_0000); // str x, [x, #uimm]
    }

    // 3. Loads separated by `.compiler_barrier` MUST emit 2 separate `ldr`s (no `ldp`),
    //    even across reverse-order offsets (`off=8` then `off=0`).
    {
        var f = ir.Func.init("w2_r1_ldp_compiler_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = mf8 } });
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
        const b = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = mf8 } });
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 3), e.mir.body.len);
        try testing.expect((instWord(bodyFwdAt(&e.mir, 0)) & 0xffc0_0000) == 0xf940_0000);
        try testing.expect((instWord(bodyFwdAt(&e.mir, 1)) & 0xffc0_0000) == 0xf940_0000);
    }

    // 4. Stores separated by `.compiler_barrier` MUST emit 2 separate `str`s (no `stp`).
    {
        var f = ir.Func.init("w2_r1_stp_compiler_barrier", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.addBlockParam(gpa, bb0, .i64);
        const v1 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v0, .off = 0, .flags = mf8 } });
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v1, .off = 8, .flags = mf8 } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expect((instWord(bodyFwdAt(&e.mir, 0)) & 0xffc0_0000) == 0xf900_0000);
        try testing.expect((instWord(bodyFwdAt(&e.mir, 1)) & 0xffc0_0000) == 0xf900_0000);
    }

    // 5. `.compiler_barrier` followed by a zero-byte pseudo-op (`bitcast` / no-op) STILL
    //    blocks coalescing across the barrier, while two contiguous loads AFTER the barrier
    //    STILL coalesce into `ldp`.
    {
        var f = ir.Func.init("w2_r1_compiler_barrier_then_pair", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = mf8 } });
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
        const p_same = try f.appendInst(gpa, bb0, .bitcast, .ptr, .{ .un = .{ .a = p } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_same, .off = 8, .flags = mf8 } });
        const v2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_same, .off = 16, .flags = mf8 } });
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v0, .b = v1 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = v2 } });
        _ = try f.addRet(gpa, bb0, &.{s1});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // `v0` stays a separate `ldr [p, #0]`; `v1` and `v2` (both after barrier) coalesce
        // into `ldp [p, #8]`; plus 2 `add`s => 4 instructions!
        try testing.expectEqual(@as(usize, 4), e.mir.body.len);
        try testing.expect((instWord(bodyFwdAt(&e.mir, 0)) & 0xffc0_0000) == 0xf940_0000); // ldr [p, #0]
        try testing.expectEqual(@as(u32, 0xa940_8000), instWord(bodyFwdAt(&e.mir, 1)) & 0xffff_8000); // ldp [p, #8]
    }
}

test "AArch64 emitMir Wave A3: 7 NEON SIMD IR ops (vshift_imm, vshift, vstore_trunc, vrev, vinterleave, vshufb) & fast vmovemask" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `vshift_imm`: SHL / USHR / SSHR across i16/i32/i64 (exact llvm-mc encodings).
    {
        var f = ir.Func.init("w3_vshift_imm", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const s1 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i16, .amt = 5, .a = v0 } });
        const s2 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 13, .a = s1 } });
        const s3 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i64, .amt = 37, .a = s2 } });
        _ = try f.addRet(gpa, bb0, &.{s3});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // shl v0.8h, v0.8h, #5 -> 0x4f155400; ushr v0.4s, v0.4s, #13 -> 0x6f330400; sshr v0.2d, v0.2d, #37 -> 0x4f5b0400
        try testing.expectEqual(@as(usize, 3), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0x4f15_5400), instWord(bodyFwdAt(&e.mir, 0)));
        try testing.expectEqual(@as(u32, 0x6f33_0400), instWord(bodyFwdAt(&e.mir, 1)));
        try testing.expectEqual(@as(u32, 0x4f5b_0400), instWord(bodyFwdAt(&e.mir, 2)));
    }

    // 2. `vshift`: variable lane shifts (`USHL`/`SSHL` with clamped count & negate on right shifts).
    {
        var f = ir.Func.init("w3_vshift", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const vcnt = try f.addBlockParam(gpa, bb0, .v128);
        const s1 = try f.appendInst(gpa, bb0, .vshift, .v128, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = v0, .cnt = vcnt } });
        const s2 = try f.appendInst(gpa, bb0, .vshift, .v128, .{ .vshift = .{ .op = .shr_u, .elem = .i16, .a = s1, .cnt = vcnt } });
        const s3 = try f.appendInst(gpa, bb0, .vshift, .v128, .{ .vshift = .{ .op = .shr_s, .elem = .i64, .a = s2, .cnt = vcnt } });
        _ = try f.addRet(gpa, bb0, &.{s3});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_ushl_4s = false;
        var saw_ushl_8h = false;
        var saw_sshl_2d = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffe0_fc00) == 0x6ea0_4400) saw_ushl_4s = true;
            if ((w & 0xffe0_fc00) == 0x6e60_4400) saw_ushl_8h = true;
            if ((w & 0xffe0_fc00) == 0x4ee0_4400) saw_sshl_2d = true;
        }
        try testing.expect(saw_ushl_4s and saw_ushl_8h and saw_sshl_2d);
    }

    // 3. `vstore_trunc` (all 4 narrowing pairs + clamped `SQXTUN`/`UQXTN` fusion).
    {
        var f = ir.Func.init("w3_vstore_trunc", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const mf1 = ir.MemFlags.fromAlign(1);
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{ .src_elem = .i32, .dst_elem = .i16, .flags = mf1, .ptr = p, .val = v0, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{ .src_elem = .i16, .dst_elem = .i8, .flags = mf1, .ptr = p, .val = v0, .off = 8 } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{ .src_elem = .i64, .dst_elem = .i32, .flags = mf1, .ptr = p, .val = v0, .off = 16 } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{ .src_elem = .i32, .dst_elem = .i8, .flags = mf1, .ptr = p, .val = v0, .off = 24 } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var xtn_8b: usize = 0;
        var xtn_4h: usize = 0;
        var xtn_2s: usize = 0;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffff_fc00) == 0x0e21_2800) xtn_8b += 1;
            if ((w & 0xffff_fc00) == 0x0e61_2800) xtn_4h += 1;
            if ((w & 0xffff_fc00) == 0x0ea1_2800) xtn_2s += 1;
        }
        try testing.expectEqual(@as(usize, 2), xtn_8b);
        try testing.expectEqual(@as(usize, 2), xtn_4h);
        try testing.expectEqual(@as(usize, 1), xtn_2s);
    }

    // 4. `vrev` (REV64 + EXT #8 for 8/16/32b; single EXT #8 for 64b), `vinterleave_lo/hi` (ZIP1/ZIP2), `vshufb` (MOVI #0x8f + AND + TBL).
    {
        var f = ir.Func.init("w3_vrev_zip_shufb", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const v1 = try f.addBlockParam(gpa, bb0, .v128);
        const r8 = try f.appendInst(gpa, bb0, .vrev, .v128, .{ .vrev = .{ .elem = .i8, .a = v0 } });
        const r64 = try f.appendInst(gpa, bb0, .vrev, .v128, .{ .vrev = .{ .elem = .i64, .a = r8 } });
        const zlo = try f.appendInst(gpa, bb0, .vinterleave_lo, .v128, .{ .vinterleave = .{ .elem = .i32, .a = r64, .b = v1 } });
        const zhi = try f.appendInst(gpa, bb0, .vinterleave_hi, .v128, .{ .vinterleave = .{ .elem = .i32, .a = zlo, .b = v1 } });
        const sh = try f.appendInst(gpa, bb0, .vshufb, .v128, .{ .bin = .{ .a = zhi, .b = v1 } });
        _ = try f.addRet(gpa, bb0, &.{sh});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_rev64 = false;
        var ext8_cnt: usize = 0;
        var saw_zip1 = false;
        var saw_zip2 = false;
        var saw_tbl = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffff_fc00) == 0x4e20_0800) saw_rev64 = true; // rev64 .16b
            if ((w & 0xffe0_fc00) == 0x6e00_4000) ext8_cnt += 1; // ext .16b, #8
            if ((w & 0xffe0_fc00) == 0x4e80_3800) saw_zip1 = true; // zip1 .4s
            if ((w & 0xffe0_fc00) == 0x4e80_7800) saw_zip2 = true; // zip2 .4s
            if ((w & 0xffe0_fc00) == 0x4e00_0000) saw_tbl = true; // tbl .16b
        }
        try testing.expect(saw_rev64 and ext8_cnt == 2 and saw_zip1 and saw_zip2 and saw_tbl);
    }

    // 5. Fast pure-NEON `vmovemask`: 8 instructions (`USHR #7 + (USRA + XTN)*3 + UMOV`), zero GP mul.
    {
        var f = ir.Func.init("w3_fast_vmovemask", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = v0 } });
        _ = try f.addRet(gpa, bb0, &.{mm});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 8), e.mir.body.len);
    }
}

test "AArch64 emitMir Wave A3: FEAT_CSSC (CNT/CTZ/ABS/SMAX/SMIN/UMAX/UMIN), FEAT_MOPS (CPYF/CPY/SET), and f16_to_f32" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. FEAT_CSSC: single-insn GP CNT, CTZ, ABS, SMAX/SMIN/UMAX/UMIN (reg + imm8).
    {
        var f = ir.Func.init("w3_cssc_ops", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const pc = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = a } });
        const tz = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = b } });
        // abs(pc)
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const neg_pc = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = pc } });
        const lt0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = pc, .b = c0 } });
        const ab = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = lt0, .t = neg_pc, .f = pc } });
        // smax(ab, tz)
        const gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = ab, .b = tz } });
        const mx = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = gt, .t = ab, .f = tz } });
        // umin(mx, 64)
        const c64 = try f.addIconst(gpa, bb0, .i64, 64);
        const ult = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = mx, .b = c64 } });
        const mn = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = ult, .t = mx, .f = c64 } });
        _ = try f.addRet(gpa, bb0, &.{mn});

        var e = try emitTestFuncOpts(gpa, &f, .{ .has_cssc = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        // Exact 5 CSSC instructions: cnt x, ctz x, abs x, smax x, umin x #64!
        try testing.expectEqual(@as(usize, 5), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0xdac0_1c00), instWord(bodyFwdAt(&e.mir, 0)) & 0xffff_fc00); // cnt x
        try testing.expectEqual(@as(u32, 0xdac0_1800), instWord(bodyFwdAt(&e.mir, 1)) & 0xffff_fc00); // ctz x
        try testing.expectEqual(@as(u32, 0xdac0_2000), instWord(bodyFwdAt(&e.mir, 2)) & 0xffff_fc00); // abs x
        try testing.expectEqual(@as(u32, 0x9ac0_6000), instWord(bodyFwdAt(&e.mir, 3)) & 0xffe0_fc00); // smax x
        try testing.expectEqual(@as(u32, 0x91cd_0000), instWord(bodyFwdAt(&e.mir, 4)) & 0xffff_fc00); // umin x, x, #64
    }

    // 2. FEAT_MOPS: dynamic memcpy -> CPYFP/M/E, memmove -> CPYP/M/E, memset -> SETP/M/E.
    {
        var f = ir.Func.init("w3_mops_memcpy", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFuncOpts(gpa, &f, .{ .has_mops = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 6), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0x1911_0570), instWord(bodyFwdAt(&e.mir, 3))); // cpyfp [x16]!, [x17]!, x11!
        try testing.expectEqual(@as(u32, 0x1951_0570), instWord(bodyFwdAt(&e.mir, 4))); // cpyfm [x16]!, [x17]!, x11!
        try testing.expectEqual(@as(u32, 0x1991_0570), instWord(bodyFwdAt(&e.mir, 5))); // cpyfe [x16]!, [x17]!, x11!
    }

    // 3. `f16_to_f32` (both GP `FMOV + FCVT` and fused `vextract(.i16, 0)` -> single `FCVT s0, h0`)
    //    and `float_to_f16` (`f32 -> f16`, `f64 -> f16`, baseline vs `+fullfp16`).
    {
        var f = ir.Func.init("w3_f16_to_f32", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const h_gp = try f.addBlockParam(gpa, bb0, .i16);
        const fval = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h_gp } });
        _ = try f.addRet(gpa, bb0, &.{fval});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 2), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0x1e27_0000), instWord(bodyFwdAt(&e.mir, 0))); // fmov s0, w0
        try testing.expectEqual(@as(u32, 0x1ee2_4000), instWord(bodyFwdAt(&e.mir, 1))); // fcvt s0, h0

        var e_fp16 = try emitTestFuncOpts(gpa, &f, .{ .has_fp16 = true });
        defer {
            e_fp16.mir.deinit(gpa);
            e_fp16.alloc.deinit(gpa);
            e_fp16.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(u32, 0x1ee7_0000), instWord(bodyFwdAt(&e_fp16.mir, 0))); // fmov h0, w0
        try testing.expectEqual(@as(u32, 0x1ee2_4000), instWord(bodyFwdAt(&e_fp16.mir, 1))); // fcvt s0, h0
    }
    {
        // Fused `f16_to_f32(vextract(.i16, 0, v0))` -> 1 single `fcvt s0, h0`!
        var f = ir.Func.init("w3_f16_to_f32_fused", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const h = try f.appendInst(gpa, bb0, .vextract, .i16, .{ .vextract = .{ .elem = .i16, .lane = 0, .a = v0 } });
        const fval = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h } });
        _ = try f.addRet(gpa, bb0, &.{fval});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 1), e.mir.body.len);
        try testing.expectEqual(@as(u32, 0x1ee2_4000), instWord(bodyFwdAt(&e.mir, 0))); // fcvt s0, h0
    }
    {
        // `float_to_f16` for both `f32 -> i16` and `f64 -> i16`.
        var f = ir.Func.init("w3_float_to_f16", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const x_f32 = try f.addBlockParam(gpa, bb0, .f32);
        const x_f64 = try f.addBlockParam(gpa, bb0, .f64);
        const h1 = try f.appendInst(gpa, bb0, .float_to_f16, .i16, .{ .un = .{ .a = x_f32 } });
        const h2 = try f.appendInst(gpa, bb0, .float_to_f16, .i16, .{ .un = .{ .a = x_f64 } });
        const s = try f.appendInst(gpa, bb0, .add, .i16, .{ .bin = .{ .a = h1, .b = h2 } });
        _ = try f.addRet(gpa, bb0, &.{s});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(u32, 0x1e23_c01e), instWord(bodyFwdAt(&e.mir, 0))); // fcvt h30, s0
        try testing.expectEqual(@as(u32, 0x1e26_03c0), instWord(bodyFwdAt(&e.mir, 1)) & 0xffff_ffe0); // fmov wD, s30
        try testing.expectEqual(@as(u32, 0x1e63_c03e), instWord(bodyFwdAt(&e.mir, 2))); // fcvt h30, d1
        try testing.expectEqual(@as(u32, 0x1e26_03c0), instWord(bodyFwdAt(&e.mir, 3)) & 0xffff_ffe0); // fmov wD, s30
    }

    // 4. FEAT_MOPS `memmove` (`CPYP/M/E`) and `memset` (`SETP/M/E` with `xzr` & `x17`).
    {
        var f = ir.Func.init("w3_mops_memmove_memset", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const byte = try f.addBlockParam(gpa, bb0, .i8);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const mf1 = ir.MemFlags.fromAlign(1);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = mf1 } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = c0, .len = len, .flags = mf1 } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = byte, .len = len, .flags = mf1 } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFuncOpts(gpa, &f, .{ .has_mops = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_cpyp = false;
        var saw_setp_xzr = false;
        var saw_setp_x17 = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if (w == 0x1d11_0570) saw_cpyp = true;
            if (w == 0x19df_0570) saw_setp_xzr = true;
            if (w == 0x19d1_0570) saw_setp_x17 = true;
        }
        try testing.expect(saw_cpyp and saw_setp_xzr and saw_setp_x17);
    }
}

test "AArch64 emitMir Wave A3: FP vreduce, saturating vstore_trunc (SQXTUN/UQXTN/SQXTN), FEAT_CRC32, FEAT_DotProd, FEAT_SHA3" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. FP `vreduce`: f32/f64 add/fmin/fmax (`FADDP`, `FMINNMV`/`FMAXNMV`, `FMINNMP`/`FMAXNMP`).
    {
        var f = ir.Func.init("w3_fp_vreduce", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const s_add = try f.appendInst(gpa, bb0, .vreduce, .f32, .{ .vred = .{ .op = .add, .elem = .f32, .a = v0 } });
        const s_min = try f.appendInst(gpa, bb0, .vreduce, .f32, .{ .vred = .{ .op = .fmin, .elem = .f32, .a = v0 } });
        const s_max = try f.appendInst(gpa, bb0, .vreduce, .f32, .{ .vred = .{ .op = .fmax, .elem = .f32, .a = v0 } });
        const s_sum0 = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = s_add, .b = s_min } });
        const s_sum1 = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = s_sum0, .b = s_max } });
        const s_d = try f.appendInst(gpa, bb0, .float_cast, .f64, .{ .un = .{ .a = s_sum1 } });
        const d_add = try f.appendInst(gpa, bb0, .vreduce, .f64, .{ .vred = .{ .op = .add, .elem = .f64, .a = v0 } });
        const d_min = try f.appendInst(gpa, bb0, .vreduce, .f64, .{ .vred = .{ .op = .fmin, .elem = .f64, .a = v0 } });
        const d_max = try f.appendInst(gpa, bb0, .vreduce, .f64, .{ .vred = .{ .op = .fmax, .elem = .f64, .a = v0 } });
        const r0 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = s_d, .b = d_add } });
        const r1 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = r0, .b = d_min } });
        const r2 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = r1, .b = d_max } });
        _ = try f.addRet(gpa, bb0, &.{r2});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_faddp_4s = false;
        var saw_faddp_2s = false;
        var saw_faddp_2d = false;
        var saw_fminnmv = false;
        var saw_fmaxnmv = false;
        var saw_fminnmp = false;
        var saw_fmaxnmp = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffe0_fc00) == 0x6e20_d400) saw_faddp_4s = true;
            if ((w & 0xffff_fc00) == 0x7e30_d800) saw_faddp_2s = true;
            if ((w & 0xffff_fc00) == 0x7e70_d800) saw_faddp_2d = true;
            if ((w & 0xffff_fc00) == 0x6eb0_c800) saw_fminnmv = true;
            if ((w & 0xffff_fc00) == 0x6e30_c800) saw_fmaxnmv = true;
            if ((w & 0xffff_fc00) == 0x7ef0_c800) saw_fminnmp = true;
            if ((w & 0xffff_fc00) == 0x7e70_c800) saw_fmaxnmp = true;
        }
        try testing.expect(saw_faddp_4s and saw_faddp_2s and saw_faddp_2d);
        try testing.expect(saw_fminnmv and saw_fmaxnmv and saw_fminnmp and saw_fmaxnmp);
    }

    // 2. Clamped `vstore_trunc` fusion: `smax(smin(x, 255), 0)` -> `SQXTUN.4H + UQXTN.8B` (FFmpeg hevc_add_res!).
    {
        var f = ir.Func.init("w3_sqxtun_clamp", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vx = try f.addBlockParam(gpa, bb0, .v128);
        const c255 = try f.addIconst(gpa, bb0, .i32, 255);
        const v255 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = c255 } });
        const v0 = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        const hi = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smin, .elem = .i32, .a = vx, .b = v255 } });
        const cl = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smax, .elem = .i32, .a = hi, .b = v0 } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .src_elem = .i32,
            .dst_elem = .i8,
            .flags = ir.MemFlags.fromAlign(1),
            .ptr = p,
            .val = cl,
            .off = 0,
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_sqxtun_4h = false;
        var saw_uqxtn_8b = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffff_fc00) == 0x2e61_2800) saw_sqxtun_4h = true; // sqxtun v30.4h, vN.4s
            if ((w & 0xffff_fc00) == 0x2e21_4800) saw_uqxtn_8b = true; // uqxtn v30.8b, v30.8h
        }
        try testing.expect(saw_sqxtun_4h and saw_uqxtn_8b);
    }

    // 3. FEAT_CRC32: all 8 CRC32/CRC32C instructions + feature gate.
    {
        var f = ir.Func.init("w3_crc32_all8", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const c_in = try f.addBlockParam(gpa, bb0, .i32);
        const b8 = try f.addBlockParam(gpa, bb0, .i8);
        const b16 = try f.addBlockParam(gpa, bb0, .i16);
        const b32 = try f.addBlockParam(gpa, bb0, .i32);
        const b64 = try f.addBlockParam(gpa, bb0, .i64);
        const r0 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = false, .a = c_in, .b = b8 } });
        const r1 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = false, .a = r0, .b = b16 } });
        const r2 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = false, .a = r1, .b = b32 } });
        const r3 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = false, .a = r2, .b = b64 } });
        const r4 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = true, .a = r3, .b = b8 } });
        const r5 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = true, .a = r4, .b = b16 } });
        const r6 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = true, .a = r5, .b = b32 } });
        const r7 = try f.appendInst(gpa, bb0, .a64_crc32, .i32, .{ .crc32 = .{ .castagnoli = true, .a = r6, .b = b64 } });
        _ = try f.addRet(gpa, bb0, &.{r7});

        // Must reject cleanly without `has_crc`.
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{ .has_crc = false }));

        var e = try emitTestFuncOpts(gpa, &f, .{ .has_crc = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        try testing.expectEqual(@as(usize, 8), e.mir.body.len);
        const expected_bases = [8]u32{
            0x1ac0_4000, 0x1ac0_4400, 0x1ac0_4800, 0x9ac0_4c00,
            0x1ac0_5000, 0x1ac0_5400, 0x1ac0_5800, 0x9ac0_5c00,
        };
        for (expected_bases, 0..) |base, idx| {
            try testing.expectEqual(base, instWord(bodyFwdAt(&e.mir, idx)) & 0xffe0_fc00);
        }
    }

    // 4. FEAT_DotProd: `SDOT` & `UDOT` exact encodings + feature gate.
    {
        var f = ir.Func.init("w3_dotprod", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const va = try f.addBlockParam(gpa, bb0, .v128);
        const vb = try f.addBlockParam(gpa, bb0, .v128);
        const vacc = try f.addBlockParam(gpa, bb0, .v128);
        const d0 = try f.appendInst(gpa, bb0, .vdot, .v128, .{ .vdot = .{ .signed = true, .a = va, .b = vb, .acc = vacc } });
        const d1 = try f.appendInst(gpa, bb0, .vdot, .v128, .{ .vdot = .{ .signed = false, .a = va, .b = vb, .acc = d0 } });
        _ = try f.addRet(gpa, bb0, &.{d1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{ .has_dotprod = false }));

        var e = try emitTestFuncOpts(gpa, &f, .{ .has_dotprod = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_sdot = false;
        var saw_udot = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffe0_fc00) == 0x4e80_9400) saw_sdot = true;
            if ((w & 0xffe0_fc00) == 0x6e80_9400) saw_udot = true;
        }
        try testing.expect(saw_sdot and saw_udot);
    }

    // 5. FEAT_SHA3: automatic fusion of `EOR3`, `BCAX`, `XAR`, `RAX1` (gated on `has_sha3`).
    {
        var f = ir.Func.init("w3_sha3_all4", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .v128);
        const b = try f.addBlockParam(gpa, bb0, .v128);
        const c = try f.addBlockParam(gpa, bb0, .v128);

        // EOR3: (a ^ b) ^ c
        const x0 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i64, .a = a, .b = b } });
        const eor3_v = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i64, .a = x0, .b = c } });

        // BCAX: eor3_v ^ (b & ~c)
        const c_m1 = try f.addIconst(gpa, bb0, .i64, std.math.maxInt(u64));
        const v_ones = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i64, .a = c_m1 } });
        const not_c = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i64, .a = c, .b = v_ones } });
        const b_and = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_and, .elem = .i64, .a = b, .b = not_c } });
        const bcax_v = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i64, .a = eor3_v, .b = b_and } });

        // XAR #7: ror64(bcax_v ^ a, 7)
        const xa = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i64, .a = bcax_v, .b = a } });
        const xr_lo = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i64, .amt = 7, .a = xa } });
        const xr_hi = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i64, .amt = 57, .a = xa } });
        const xar_v = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_or, .elem = .i64, .a = xr_lo, .b = xr_hi } });

        // RAX1: xar_v ^ rotl64(b, 1)
        const rl_hi = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i64, .amt = 1, .a = b } });
        const rl_lo = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i64, .amt = 63, .a = b } });
        const rot1 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_or, .elem = .i64, .a = rl_hi, .b = rl_lo } });
        const rax1_v = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i64, .a = xar_v, .b = rot1 } });
        _ = try f.addRet(gpa, bb0, &.{rax1_v});

        var e = try emitTestFuncOpts(gpa, &f, .{ .has_sha3 = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var saw_eor3 = false;
        var saw_bcax = false;
        var saw_xar7 = false;
        var saw_rax1 = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffe0_8000) == 0xce00_0000) saw_eor3 = true;
            if ((w & 0xffe0_8000) == 0xce20_0000) saw_bcax = true;
            if ((w & 0xffe0_fc00) == (0xce80_0000 | (7 << 10))) saw_xar7 = true;
            if ((w & 0xffe0_fc00) == 0xce60_8c00) saw_rax1 = true;
        }
        try testing.expect(saw_eor3 and saw_bcax and saw_xar7 and saw_rax1);

        // Without `has_sha3`, NONE of `EOR3`/`BCAX`/`XAR`/`RAX1` may be emitted!
        var e_off = try emitTestFuncOpts(gpa, &f, .{ .has_sha3 = false });
        defer {
            e_off.mir.deinit(gpa);
            e_off.alloc.deinit(gpa);
            e_off.isel.deinit(gpa);
        }
        for (0..e_off.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e_off.mir, i));
            try testing.expect((w & 0xff00_0000) != 0xce00_0000);
        }
    }

    // 6. End-to-end `vec_loop` -> `emitMir` with `has_dotprod`: `i8` dot product emits `SDOT`!
    {
        var f = ir.Func.init("w3_vecloop_sdot", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .ptr);
        const pb = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);

        const hdr = try f.addBlock(gpa);
        const body = try f.addBlock(gpa);
        const exit = try f.addBlock(gpa);
        const iv = try f.addBlockParam(gpa, hdr, .i64);
        const acc = try f.addBlockParam(gpa, hdr, .i32);
        _ = try f.addJmp(gpa, bb0, hdr, &.{ c0_64, c0_32 });

        const cmp = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, hdr, cmp, body, &.{}, exit, &.{});

        const ptr_a = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = iv } });
        const ptr_b = try f.appendInst(gpa, body, .ptr_add, .ptr, .{ .bin = .{ .a = pb, .b = iv } });
        const la = try f.appendInst(gpa, body, .load, .i8, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const lb = try f.appendInst(gpa, body, .load, .i8, .{ .load = .{ .ptr = ptr_b, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const sa = try f.appendInst(gpa, body, .sext, .i32, .{ .un = .{ .a = la } });
        const sb = try f.appendInst(gpa, body, .sext, .i32, .{ .un = .{ .a = lb } });
        const prod = try f.appendInst(gpa, body, .mul, .i32, .{ .bin = .{ .a = sa, .b = sb } });
        const acc_next = try f.appendInst(gpa, body, .add, .i32, .{ .bin = .{ .a = acc, .b = prod } });
        const c1 = try f.addIconst(gpa, body, .i64, 1);
        const iv_next = try f.appendInst(gpa, body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, body, hdr, &.{ iv_next, acc_next });
        _ = try f.addRet(gpa, exit, &.{acc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const vstats = try vec_loop_mod.run(gpa, &f, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_load_ext = true,
            .has_dotprod = true,
        });
        try testing.expect(vstats.reductions_vectorized >= 1);

        var e = try emitTestFuncOpts(gpa, &f, .{ .has_dotprod = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var sdot_cnt: usize = 0;
        for (0..e.mir.body.len) |i| {
            if ((instWord(bodyFwdAt(&e.mir, i)) & 0xffe0_fc00) == 0x4e80_9400) sdot_cnt += 1;
        }
        // 4x unrolled main loop (4 SDOTs) + 1x cleanup loop (1 SDOT) = 5 SDOTs!
        try testing.expectEqual(@as(usize, 5), sdot_cnt);
    }
}

test "AArch64 emit_mir Wave A3: CSSC ABS from sub(0, x) + vstore_trunc vselect clamp fusion" {
    const gpa = std.testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `if (a < 0) -%a else a` lowers to `select(icmp(slt, a, 0), sub(0, a), a)` -> CSSC `ABS Xd, Xn`.
    {
        var f = ir.Func.init("cssc_abs_sub0", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        const neg_a = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = z, .b = a } });
        const lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = z } });
        const res = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = lt, .t = neg_a, .f = a } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var e = try emitTestFuncOpts(gpa, &f, .{ .has_cssc = true });
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var found_abs = false;
        for (0..e.mir.body.len) |i| {
            if ((instWord(bodyFwdAt(&e.mir, i)) & 0xffff_fc00) == 0xdac0_2000) found_abs = true;
        }
        try std.testing.expect(found_abs);
    }

    // 2. Nested-if clamp `if (x < 0) 0 else if (x > 255) 255 else x` lowers to
    //    `vselect(vcmp(gt_s, 0, x), 0, vbin(smin, x, 255))` -> `SQXTUN.4H` + `UQXTN.8B`.
    {
        var f = ir.Func.init("vstore_trunc_vselect_clamp", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.addBlockParam(gpa, bb0, .v128);
        const c0 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 0 });
        const c255 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 255 });
        const v0 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = c0 } });
        const v255 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = c255 } });
        const mn = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smin, .elem = .i32, .a = x, .b = v255 } });
        const lt0 = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .i32, .is_float = false, .cond = @intFromEnum(ir.ICmpCond.sgt), .a = v0, .b = x } });
        const cl = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .i32, .mask = lt0, .t = v0, .f = mn } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .ptr = dst,
            .val = cl,
            .src_elem = .i32,
            .dst_elem = .i8,
            .flags = .{ .align_log2 = 0 },
            .off = 0,
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var e = try emitTestFuncOpts(gpa, &f, .{});
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var found_sqxtun = false;
        var found_uqxtn = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffff_fc00) == 0x2e61_2800) found_sqxtun = true;
            if ((w & 0xffff_fc00) == 0x2e21_4800) found_uqxtn = true;
        }
        try std.testing.expect(found_sqxtun);
        try std.testing.expect(found_uqxtn);
    }
}

test "AArch64 emit_mir Wave A4: empty-trampoline bypass eliminates loop double-branch" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Counted sum loop `for (0..n) |i| acc += ptr[i]`.
    // `splitCriticalEdges` inserts empty backedge/exit trampolines; bypassing them must
    // fold the loop latch to a single conditional backedge (`b.lo`) with ZERO unconditional
    // `b` instructions emitted in the loop!
    var f = ir.Func.init("w4_empty_trampoline_bypass", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);

    const hdr = try f.addBlock(gpa);
    const exit = try f.addBlock(gpa);
    const iv = try f.addBlockParam(gpa, hdr, .i64);
    const acc = try f.addBlockParam(gpa, hdr, .i64);
    const has_any = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = n, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, has_any, hdr, &.{ c0, c0 }, exit, &.{c0});

    const off = try f.appendInst(gpa, hdr, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
    const p = try f.appendInst(gpa, hdr, .ptr_add, .ptr, .{ .bin = .{ .a = ptr, .b = off } });
    const v = try f.appendInst(gpa, hdr, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
    const acc_next = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
    const iv_next = try f.appendInst(gpa, hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
    const cont = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_next, .b = n } });
    _ = try f.addBrIf(gpa, hdr, cont, hdr, &.{ iv_next, acc_next }, exit, &.{acc_next});

    const res = try f.addBlockParam(gpa, exit, .i64);
    _ = try f.addRet(gpa, exit, &.{res});

    var e = try emitTestFunc(gpa, &f);
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    // After bypassing empty trampolines, there must be ZERO backward unconditional `b`
    // instructions (`0x17......` = `b` with negative imm26) anywhere in the loop!
    var backward_uncond_b: usize = 0;
    var backward_cond_b: usize = 0;
    for (0..e.mir.body.len) |i| {
        const w = instWord(bodyFwdAt(&e.mir, i));
        // Unconditional `B`: bits [31:26] = 0b000101 (0x1400_0000), imm26 bit 25 = 1 => negative.
        if ((w & 0xfe00_0000) == 0x1600_0000) backward_uncond_b += 1;
        // Conditional `B.cond`: bits [31:24] = 0x54, imm19 bit 23 = 1 => negative.
        if ((w & 0xff80_0010) == 0x5480_0000) backward_cond_b += 1;
    }
    try testing.expectEqual(@as(usize, 0), backward_uncond_b);
    try testing.expectEqual(@as(usize, 1), backward_cond_b);
}

test "AArch64 emit_mir Wave A4: vshift_cnt hoisted out of loop leaving pure USHL/SSHL" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Loop doing `(src[i] << s) ^ (src[i] >> s)` with loop-invariant `vcnt`.
    // After `mach_licm`, `vshift_cnt` must be hoisted into the dedicated preheader (`pre`),
    // so the loop body contains ONLY `ushl` + `eor` with ZERO `fmov x, d` / `dup v.16b` inside!
    var f = ir.Func.init("w4_vshift_hoist", t64);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const src = try f.addBlockParam(gpa, bb0, .ptr);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const sh = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c16 = try f.addIconst(gpa, bb0, .i64, 16);
    const vcnt = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i64, .a = sh } });

    const pre = try f.addBlock(gpa);
    const loop = try f.addBlock(gpa);
    const exit = try f.addBlock(gpa);
    const has_any = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = n, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, has_any, pre, &.{}, exit, &.{});
    _ = try f.addJmp(gpa, pre, loop, &.{c0});

    const off = try f.addBlockParam(gpa, loop, .i64);
    const sp = try f.appendInst(gpa, loop, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = off } });
    const dp = try f.appendInst(gpa, loop, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off } });
    const v = try f.appendInst(gpa, loop, .load, .v128, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
    const vshl = try f.appendInst(gpa, loop, .vshift, .v128, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = v, .cnt = vcnt } });
    const vshr = try f.appendInst(gpa, loop, .vshift, .v128, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .a = v, .cnt = vcnt } });
    const vx = try f.appendInst(gpa, loop, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i32, .a = vshl, .b = vshr } });
    _ = try f.appendInst(gpa, loop, .store, .void, .{ .store = .{ .ptr = dp, .val = vx, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
    const off_next = try f.appendInst(gpa, loop, .add, .i64, .{ .bin = .{ .a = off, .b = c16 } });
    const cont = try f.appendInst(gpa, loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = off_next, .b = n } });
    _ = try f.addBrIf(gpa, loop, cont, loop, &.{off_next}, exit, &.{});
    _ = try f.addRet(gpa, exit, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    const lstats = try mach_licm.run(gpa, &isel_res.vfunc);
    try testing.expect(lstats.insts_hoisted >= 2);

    // Loop block must have ZERO `vshift_cnt` instructions left — both were hoisted into `pre`!
    const loop_mb = MBlockId.fromIndex(loop.index());
    var loop_vshift: usize = 0;
    var loop_vshift_cnt: usize = 0;
    for (isel_res.vfunc.blockConst(loop_mb).insts.items) |vid| {
        const aop: A64Op = @fromBackingInt(isel_res.vfunc.insts.items[vid.index()].arch_op);
        if (aop == .vshift) loop_vshift += 1;
        if (aop == .vshift_cnt) loop_vshift_cnt += 1;
    }
    try testing.expectEqual(@as(usize, 2), loop_vshift);
    try testing.expectEqual(@as(usize, 0), loop_vshift_cnt);

    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var res = try emitMir(gpa, &f, &isel_res, &alloc);
    defer res.mir.deinit(gpa);

    // Verify `USHL.4S` emitted twice and total `DUP v.16b, w` is only 2 (hoisted, NOT per shift).
    var ushl_cnt: usize = 0;
    var dup16b_cnt: usize = 0;
    for (0..res.mir.body.len) |i| {
        const w = instWord(bodyFwdAt(&res.mir, i));
        if ((w & 0xffe0_fc00) == 0x6ea0_4400) ushl_cnt += 1; // ushl vD.4s, vN.4s, vM.4s
        if ((w & 0xffff_fc00) == 0x4e01_0c00) dup16b_cnt += 1; // dup vD.16b, wN
    }
    try testing.expectEqual(@as(usize, 2), ushl_cnt);
    try testing.expectEqual(@as(usize, 2), dup16b_cnt);
}

test "AArch64 emit_mir Wave A4: direct f16 LDR H / STR H + FCVT with zero GP FMOV roundtrip" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Models `k_f16_roundtrip` body:
    //   x = f16_to_f32(load i16 [src + (i << 1)])
    //   y = fadd(fmul(x, 1.0005), 0.125)
    //   h = float_to_f16(y)
    //   store i16 [dst + (i << 1)], h
    //   return fadd(acc, f16_to_f32(h))
    // Must emit:
    //   - `LDR Hd, [src, i, lsl #1]` (NO `ldrh`, NO `lsl`, NO `fmov h, w`!)
    //   - `FCVT Sd, Hn` + `FCVT Hd, Sn`
    //   - `STR Hn, [dst, i, lsl #1]` (NO `strh`, NO `fmov w, h`!)
    //   - ZERO GP<->FP `FMOV W, H/S` or `FMOV H/S, W` instructions!
    var f = ir.Func.init("w4_f16_direct_mem", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .f32);
    const bb0 = try f.addBlock(gpa);
    const src = try f.addBlockParam(gpa, bb0, .ptr);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const idx = try f.addBlockParam(gpa, bb0, .i64);
    const acc = try f.addBlockParam(gpa, bb0, .f32);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const scale = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = @as(u32, @bitCast(@as(f32, 1.0005))) });
    const bias = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = @as(u32, @bitCast(@as(f32, 0.125))) });

    const byte_off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
    const sp = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = byte_off } });
    const raw_in = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
    const x = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = raw_in } });
    const mul = try f.appendInst(gpa, bb0, .fmul, .f32, .{ .bin = .{ .a = x, .b = scale } });
    const y = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = mul, .b = bias } });
    const h = try f.appendInst(gpa, bb0, .float_to_f16, .i16, .{ .un = .{ .a = y } });
    const dp = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = byte_off } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dp, .val = h, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
    const x2 = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h } });
    const sum = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = acc, .b = x2 } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    var e = try emitTestFuncOpts(gpa, &f, .{ .has_fp16 = true });
    defer {
        e.mir.deinit(gpa);
        e.alloc.deinit(gpa);
        e.isel.deinit(gpa);
    }

    var ldr_h_idx_cnt: usize = 0;
    var str_h_idx_cnt: usize = 0;
    var fcvt_s_h_cnt: usize = 0;
    var fcvt_h_s_cnt: usize = 0;
    var fmov_gp_fp_cnt: usize = 0;
    var lsl_cnt: usize = 0;
    for (0..e.mir.body.len) |i| {
        const w = instWord(bodyFwdAt(&e.mir, i));
        // `LDR Ht, [Xn, Xm, LSL #1]`: size=01, V=1, opc=01, option=011, S=1 -> 0x7c60_7800
        if ((w & 0xffe0_fc00) == 0x7c60_7800) ldr_h_idx_cnt += 1;
        // `STR Ht, [Xn, Xm, LSL #1]`: size=01, V=1, opc=00, option=011, S=1 -> 0x7c20_7800
        if ((w & 0xffe0_fc00) == 0x7c20_7800) str_h_idx_cnt += 1;
        // `FCVT Sd, Hn`: 0x1ee2_4000
        if ((w & 0xffff_fc00) == 0x1ee2_4000) fcvt_s_h_cnt += 1;
        // `FCVT Hd, Sn`: 0x1e23_c000
        if ((w & 0xffff_fc00) == 0x1e23_c000) fcvt_h_s_cnt += 1;
        // `FMOV Wd, Hn` (0x1ee6_0000) or `FMOV Hd, Wn` (0x1ee7_0000) or `FMOV Wd, Sn` (0x1e26_0000)
        // Note: `FMOV Sd, Wn` (0x1e27_0000) is legitimately used to load `1.0005` fconst into s-reg.
        if ((w & 0xffff_fc00) == 0x1ee6_0000 or (w & 0xffff_fc00) == 0x1ee7_0000 or (w & 0xffff_fc00) == 0x1e26_0000) {
            fmov_gp_fp_cnt += 1;
        }
        // `LSL Xd, Xn, #1` (`UBFM Xd, Xn, #63, #62`): 0xd37f_f800
        if ((w & 0xffff_fc00) == 0xd37f_f800) lsl_cnt += 1;
    }
    try testing.expectEqual(@as(usize, 1), ldr_h_idx_cnt);
    try testing.expectEqual(@as(usize, 1), str_h_idx_cnt);
    try testing.expectEqual(@as(usize, 2), fcvt_s_h_cnt);
    try testing.expectEqual(@as(usize, 1), fcvt_h_s_cnt);
    try testing.expectEqual(@as(usize, 0), fmov_gp_fp_cnt);
    try testing.expectEqual(@as(usize, 0), lsl_cnt);
}

test "AArch64 emit_mir Wave A4: sadd_sat/ssub_sat SQADD/SQSUB + paired vstore_trunc SQXTUN2/STR Q" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `vbin(.sadd_sat / .ssub_sat, .i16)` -> `SQADD vD.8h` (`0x4e60_0c00`) / `SQSUB vD.8h` (`0x4e60_2c00`),
    //    followed by two adjacent `vstore_trunc(.i16 -> .i8)` clamped to `[0, 255]` at offsets `0` and `8`
    //    -> fused into `SQXTUN v30.8b` (`0x2e21_2800`) + `SQXTUN2 v30.16b` (`0x6e21_2800`) + single `STR Q30` (`0x3d80_001e`)!
    {
        var f = ir.Func.init("w4_sqadd_paired_vstore_trunc_i16", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const a0 = try f.addBlockParam(gpa, bb0, .v128);
        const b0 = try f.addBlockParam(gpa, bb0, .v128);
        const a1 = try f.addBlockParam(gpa, bb0, .v128);
        const b1 = try f.addBlockParam(gpa, bb0, .v128);
        const c0 = try f.addIconst(gpa, bb0, .i16, 0);
        const c255 = try f.addIconst(gpa, bb0, .i16, 255);
        const v0 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i16, .a = c0 } });
        const v255 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i16, .a = c255 } });

        const s0 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .sadd_sat, .elem = .i16, .a = a0, .b = b0 } });
        const cl0 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{
            .op = .smax,
            .elem = .i16,
            .a = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smin, .elem = .i16, .a = s0, .b = v255 } }),
            .b = v0,
        } });
        const s1 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .ssub_sat, .elem = .i16, .a = a1, .b = b1 } });
        const cl1 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{
            .op = .smax,
            .elem = .i16,
            .a = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smin, .elem = .i16, .a = s1, .b = v255 } }),
            .b = v0,
        } });

        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .ptr = dst,
            .val = cl0,
            .src_elem = .i16,
            .dst_elem = .i8,
            .flags = ir.MemFlags.fromAlign(1),
            .off = 0,
        } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .ptr = dst,
            .val = cl1,
            .src_elem = .i16,
            .dst_elem = .i8,
            .flags = ir.MemFlags.fromAlign(1),
            .off = 8,
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var found_sqadd = false;
        var found_sqsub = false;
        var found_sqxtun = false;
        var found_sqxtun2 = false;
        var found_str_q = false;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffe0_fc00) == 0x4e60_0c00) found_sqadd = true; // sqadd vD.8h, vN.8h, vM.8h
            if ((w & 0xffe0_fc00) == 0x4e60_2c00) found_sqsub = true; // sqsub vD.8h, vN.8h, vM.8h
            if ((w & 0xffff_fc00) == 0x2e21_2800) found_sqxtun = true; // sqxtun vD.8b, vN.8h
            if ((w & 0xffff_fc00) == 0x6e21_2800) found_sqxtun2 = true; // sqxtun2 vD.16b, vN.8h
            if ((w & 0xffc0_0000) == 0x3d80_0000) found_str_q = true; // str qT, [xN, #uimm]
        }
        try testing.expect(found_sqadd);
        try testing.expect(found_sqsub);
        try testing.expect(found_sqxtun);
        try testing.expect(found_sqxtun2);
        try testing.expect(found_str_q);
    }

    // 2. Two adjacent `vstore_trunc(.i32 -> .i8)` clamped to `[0, 255]` at offsets `0` and `4`
    //    -> `SQXTUN.4H` + `SQXTUN2.8H` + single `UQXTN.8B` + `STR D30`!
    {
        var f = ir.Func.init("w4_paired_vstore_trunc_i32_to_i8", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const x0 = try f.addBlockParam(gpa, bb0, .v128);
        const x1 = try f.addBlockParam(gpa, bb0, .v128);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c255 = try f.addIconst(gpa, bb0, .i32, 255);
        const v0 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = c0 } });
        const v255 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = c255 } });
        const cl0 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{
            .op = .smax,
            .elem = .i32,
            .a = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smin, .elem = .i32, .a = x0, .b = v255 } }),
            .b = v0,
        } });
        const cl1 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{
            .op = .smax,
            .elem = .i32,
            .a = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smin, .elem = .i32, .a = x1, .b = v255 } }),
            .b = v0,
        } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .ptr = dst,
            .val = cl0,
            .src_elem = .i32,
            .dst_elem = .i8,
            .flags = ir.MemFlags.fromAlign(1),
            .off = 0,
        } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .ptr = dst,
            .val = cl1,
            .src_elem = .i32,
            .dst_elem = .i8,
            .flags = ir.MemFlags.fromAlign(1),
            .off = 4,
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var e = try emitTestFunc(gpa, &f);
        defer {
            e.mir.deinit(gpa);
            e.alloc.deinit(gpa);
            e.isel.deinit(gpa);
        }
        var found_sqxtun2_8h = false;
        var uqxtn_cnt: usize = 0;
        var str_d_cnt: usize = 0;
        for (0..e.mir.body.len) |i| {
            const w = instWord(bodyFwdAt(&e.mir, i));
            if ((w & 0xffff_fc00) == 0x6e61_2800) found_sqxtun2_8h = true; // sqxtun2 vD.8h, vN.4s
            if ((w & 0xffff_fc00) == 0x2e21_4800) uqxtn_cnt += 1; // uqxtn vD.8b, vN.8h
            if ((w & 0xffc0_0000) == 0xfd00_0000) str_d_cnt += 1; // str dT, [xN, #uimm]
        }
        try testing.expect(found_sqxtun2_8h);
        try testing.expectEqual(@as(usize, 1), uqxtn_cnt);
        try testing.expectEqual(@as(usize, 1), str_d_cnt);
    }
}
