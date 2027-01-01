//! Unit tests for `arch/x86_64/isel.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const mach = @import("../../mach.zig");
const xtarget = @import("target.zig");
const frame_layout = @import("frame_layout.zig");
const func_cache = @import("../../func_cache.zig");
const isel = @import("isel.zig");

const select = isel.select;
const IselError = isel.IselError;
const IselOptions = isel.IselOptions;
const IselResult = isel.IselResult;
const X86Op = isel.X86Op;
const BrTableCase = isel.BrTableCase;
const NONE_UAV = isel.NONE_UAV;
const shouldUseJumpTable = isel.shouldUseJumpTable;
const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const VReg = mach.VReg;
const MBlockId = mach.MBlockId;
const RegClass = mach.RegClass;
const Operand = mach.Operand;

test "M6 Neon regression: x86_64 isel rejects i1 shifts and rotates" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const verify_mod = @import("../../verify.zig");

    for ([_]ir.Opcode{ .shl, .shr_u, .shr_s, .rotl, .rotr }) |op| {
        var f = Func.init("m6_neon_i1_shift", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i1);
        const c1 = try f.addIconst(gpa, bb0, .i1, 1);
        const r = try f.appendInst(gpa, bb0, op, .i1, .{ .bin = .{ .a = x, .b = c1 } });
        _ = try f.addRet(gpa, bb0, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{}));
    }
}

test "HashMap push: x86_64 isel fuses mul+mul_hi_u (BMI2 mulx & baseline mul), rorx, and int_to_ptr(0)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const verify_mod = @import("../../verify.zig");

    // 1. Wide multiply fusion (both hi-after-lo and reversed operands) + rorx_imm
    {
        var f = Func.init("wide_mul_rorx", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c32 = try f.addIconst(gpa, bb0, .i64, 32);
        const rot = try f.appendInst(gpa, bb0, .rotl, .i64, .{ .bin = .{ .a = a, .b = c32 } });
        const lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = rot, .b = b } });
        const hi = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = b, .b = rot } });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = lo, .b = hi } });
        _ = try f.addRet(gpa, bb0, &.{x});

        try verify_mod.verify(gpa, &f);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        // BMI2 mode: 1 mulx_u + 1 rorx_imm, 0 imul, 0 mul_hi_u!
        var bmi2 = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer bmi2.deinit(gpa);
        var n_mulx: usize = 0;
        var n_rorx: usize = 0;
        var n_imul: usize = 0;
        var n_mulhi: usize = 0;
        for (bmi2.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .mulx_u) n_mulx += 1;
            if (xop == .rorx_imm) n_rorx += 1;
            if (xop == .imul) n_imul += 1;
            if (xop == .mul_hi_u) n_mulhi += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_mulx);
        try testing.expectEqual(@as(usize, 1), n_rorx);
        try testing.expectEqual(@as(usize, 0), n_imul);
        try testing.expectEqual(@as(usize, 0), n_mulhi);

        // Baseline mode: 1 mul_wide_u + 1 rol_imm, 0 imul, 0 mul_hi_u!
        var base = try select(gpa, &f, &cfg, .{ .has_bmi2 = false });
        defer base.deinit(gpa);
        var n_mw: usize = 0;
        var n_bi: usize = 0;
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .mul_wide_u) n_mw += 1;
            if (xop == .imul or xop == .mul_hi_u) n_bi += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_mw);
        try testing.expectEqual(@as(usize, 0), n_bi);
    }

    // 2. int_to_ptr(iconst 0) folded into br_if_icmp_imm (0 mov_imm emitted!)
    {
        var f = Func.init("null_ptr_cmp", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = null_p, .b = p } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb1, &.{}, bb2, &.{});

        const c1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{c1});
        const c2 = try f.addIconst(gpa, bb2, .i64, 2);
        _ = try f.addRet(gpa, bb2, &.{c2});

        try verify_mod.verify(gpa, &f);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var has_br_imm = false;
        for (res.vfunc.blockConst(MBlockId.fromIndex(0)).insts.items) |vid| {
            const xop: X86Op = @fromBackingInt(@intCast(res.vfunc.insts.items[vid.index()].arch_op));
            try testing.expect(xop != .mov_imm);
            if (xop == .br_if_icmp_imm) has_br_imm = true;
        }
        try testing.expect(has_br_imm);
    }
}

test "zest-2m3.5: 3-addr VEX FP, FMA gating, and fused cmp_select_gp / cmp_imm_select_gp" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. 3-address VEX FP when `has_avx = true` vs 2-address tied when `has_avx = false`.
    {
        var f = Func.init("isel_vex_fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const sum = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = a, .b = b } });
        const neg = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = sum } });
        _ = try f.addRet(gpa, bb0, &.{neg});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var avx_res = try select(gpa, &f, &cfg, .{ .has_avx = true });
        defer avx_res.deinit(gpa);
        var saw_fadd_any = false;
        var saw_fneg_any = false;
        for (avx_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = avx_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            if (xop == .fadd) {
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                saw_fadd_any = true;
            } else if (xop == .fneg) {
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                saw_fneg_any = true;
            }
        }
        try testing.expect(saw_fadd_any and saw_fneg_any);

        var sse_res = try select(gpa, &f, &cfg, .{ .has_avx = false });
        defer sse_res.deinit(gpa);
        var saw_fadd_tied = false;
        for (sse_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = sse_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            if (xop == .fadd) {
                try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
                saw_fadd_tied = true;
            }
        }
        try testing.expect(saw_fadd_tied);
    }

    // 2. FMA: selects `X86Op.fma` when `has_fma = true`, returns `error.Unsupported` when `has_fma = false`.
    {
        var f = Func.init("isel_fma", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .f64);
        const res = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = a, .b = b, .c = c } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_avx = true, .has_fma = false }));

        var fma_res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_fma = true });
        defer fma_res.deinit(gpa);
        var saw_fma = false;
        for (fma_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .fma) saw_fma = true;
        }
        try testing.expect(saw_fma);
    }

    // 3. Fused `cmp_select_gp` (reg-reg) and `cmp_imm_select_gp` (reg-imm) for single-use `icmp` -> GP `select`.
    {
        var f = Func.init("isel_cmp_select", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const t = try f.addBlockParam(gpa, bb0, .i64);
        const fv = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        const s1 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = c1, .t = t, .f = fv } });
        const k7 = try f.addIconst(gpa, bb0, .i64, 7);
        const c2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s1, .b = k7 } });
        const s2 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = c2, .t = s1, .f = k7 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res = try select(gpa, &f, &cfg, .{ .has_avx = true });
        defer res.deinit(gpa);
        var saw_cmp_sel = false;
        var saw_cmp_imm_sel = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .icmp);
            try testing.expect(xop != .icmp_imm);
            try testing.expect(xop != .select_gp);
            if (xop == .cmp_select_gp) saw_cmp_sel = true;
            if (xop == .cmp_imm_select_gp) saw_cmp_imm_sel = true;
        }
        try testing.expect(saw_cmp_sel and saw_cmp_imm_sel);
    }
}

test "zest-ok9: x86_64 isel folds sub-offset SIB, nested add+shl SIB, BMI1 andn, GP alu+load fusion, and commutative swap" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. SIB addressing folds `ptr_add(base, shl(sub(iv, 15), 2))` -> `disp = -60`, zero `lea`!
    //    AND `ptr_add(base, add(shl(add(iv, 1), 2), 3))` -> `scale = 4, disp = 7`, zero `shl`!
    {
        var f = Func.init("sib_sub_nested", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const iv = try f.addBlockParam(gpa, bb0, .i64);
        const c15 = try f.addIconst(gpa, bb0, .i64, 15);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);

        const iv_m15 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = iv, .b = c15 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = iv_m15, .b = c2 } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh1 } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        const iv_p1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = iv_p1, .b = c2 } });
        const off2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sh2, .b = c3 } });
        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off2 } });
        const v2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p2, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });

        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_shl: usize = 0;
        var n_lea_imm: usize = 0;
        var saw_disp_m60 = false;
        var saw_disp_p7 = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .shl_imm or xop == .shl_cl) n_shl += 1;
            if (xop == .lea_add_imm) n_lea_imm += 1;
            if (xop == .load_sib) {
                const m = res.mem_ops.items[vi.payload];
                if (m.scale == 4 and m.disp == -60) saw_disp_m60 = true;
                if (m.scale == 4 and m.disp == 7) saw_disp_p7 = true;
            }
            if (xop == .gp_alu_sib) {
                const m = res.gp_alu_mem_ops.items[vi.payload].mem;
                if (m.scale == 4 and m.disp == -60) saw_disp_m60 = true;
                if (m.scale == 4 and m.disp == 7) saw_disp_p7 = true;
            }
        }
        try testing.expectEqual(@as(usize, 0), n_shl);
        try testing.expectEqual(@as(usize, 0), n_lea_imm);
        try testing.expect(saw_disp_m60);
        try testing.expect(saw_disp_p7);
    }

    // 2. BMI1 `andn` fuses `(~a) & b` and eliminates dead `bit_not` when `has_bmi = true`.
    {
        var f = Func.init("bmi1_andn", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const na = try f.appendInst(gpa, bb0, .bit_not, .i32, .{ .un = .{ .a = a } });
        const r = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = na, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var bmi = try select(gpa, &f, &cfg, .{ .has_bmi = true });
        defer bmi.deinit(gpa);
        var n_andn: usize = 0;
        var n_not: usize = 0;
        for (bmi.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .andn) n_andn += 1;
            if (xop == .bit_not) n_not += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_andn);
        try testing.expectEqual(@as(usize, 0), n_not);

        var base = try select(gpa, &f, &cfg, .{ .has_bmi = false });
        defer base.deinit(gpa);
        var base_andn: usize = 0;
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .andn) base_andn += 1;
        }
        try testing.expectEqual(@as(usize, 0), base_andn);
    }

    // 3. GP memory-operand ALU fusion (`xor(crc, load_sib)` -> `gp_alu_sib`, blocked by intervening store).
    {
        var f = Func.init("gp_alu_sib_fuse", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const crc = try f.addBlockParam(gpa, bb0, .i32);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = tbl, .b = sh } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = crc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var n_alu_sib: usize = 0;
        var n_load_sib: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .gp_alu_sib) n_alu_sib += 1;
            if (xop == .load_sib) n_load_sib += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_alu_sib);
        try testing.expectEqual(@as(usize, 0), n_load_sib);
    }
    {
        // Negative test: intervening store MUST prevent load-ALU fusion!
        var f = Func.init("gp_alu_sib_blocked_by_store", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const crc = try f.addBlockParam(gpa, bb0, .i32);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = tbl, .b = sh } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = tbl, .val = crc, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = crc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var n_alu_sib: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .gp_alu_sib or xop == .gp_alu_mem) n_alu_sib += 1;
        }
        try testing.expectEqual(@as(usize, 0), n_alu_sib);
    }

    // 4. Commutative 2-addr operand swap: ties `dst` to single-use `b` instead of multi-use `a`.
    {
        var f = Func.init("comm_swap_tied", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = a, .b = b } });
        const r = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = x, .b = a } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        const entry_vi = res.vfunc.insts.items[0];
        const entry_ops = res.vfunc.operands.items[entry_vi.operands.start .. entry_vi.operands.start + entry_vi.operands.len];
        const b_vreg = entry_ops[1].vreg;
        var saw_swapped = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == b_vreg) saw_swapped = true;
            }
        }
        try testing.expect(saw_swapped);
    }
}

test "zest-ok9: x86_64 isel selects vextract, vinsert, vload_ext, vfma, vcmp, vselect, and int minmax vbin/vreduce" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = Func.init("vec_ops_avx2", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const p_u8 = try f.addBlockParam(gpa, bb0, .ptr);
    const iv = try f.addBlockParam(gpa, bb0, .i64);
    const s_f64 = try f.addBlockParam(gpa, bb0, .f64);

    // 1. Widening SIB load `u8 -> i32` + `smin` + `vreduce.smin`
    const pa = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p_u8, .b = iv } });
    const vl = try f.appendInst(gpa, bb0, .vload_ext, .v256, .{
        .vload_ext = .{ .src_elem = .i8, .dst_elem = .i32, .signed = false, .flags = ir.MemFlags.fromAlign(1), .ptr = pa, .off = 0 },
    });
    const vz = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
    const vmin = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .smin, .elem = .i32, .a = vl, .b = vz } });
    const vc = try f.appendInst(gpa, bb0, .vcmp, .v256, .{ .vcmp = .{ .elem = .i32, .is_float = false, .cond = @backingInt(ICmpCond.sgt), .a = vl, .b = vz } });
    const vsel = try f.appendInst(gpa, bb0, .vselect, .v256, .{ .vselect = .{ .elem = .i32, .mask = vc, .t = vl, .f = vmin } });
    const vred = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .smin, .elem = .i32, .a = vsel } });

    // 2. `vinsert` + `vfma` + `vextract` on `f64`
    const vfz = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
    const vins = try f.appendInst(gpa, bb0, .vinsert, .v256, .{ .vinsert = .{ .elem = .f64, .lane = 2, .vec = vfz, .val = s_f64 } });
    const vfm = try f.appendInst(gpa, bb0, .vfma, .v256, .{ .vfma = .{ .elem = .f64, .a = vins, .b = vins, .c = vins } });
    const vext = try f.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 2, .a = vfm } });
    const fi = try f.appendInst(gpa, bb0, .float_to_int_s, .i32, .{ .un = .{ .a = vext } });
    const out = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = vred, .b = fi } });
    _ = try f.addRet(gpa, bb0, &.{out});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true, .has_avx = true, .has_avx2 = true, .has_fma = true });
    defer res.deinit(gpa);

    var saw_vload_ext = false;
    var saw_vcmp = false;
    var saw_vselect = false;
    var saw_vinsert = false;
    var saw_vfma = false;
    var saw_vextract = false;
    for (res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .vload_ext_sib) saw_vload_ext = true;
        if (xop == .vcmp) saw_vcmp = true;
        if (xop == .vselect) saw_vselect = true;
        if (xop == .vinsert) saw_vinsert = true;
        if (xop == .vfma) saw_vfma = true;
        if (xop == .vextract) saw_vextract = true;
    }
    try testing.expect(saw_vload_ext and saw_vcmp and saw_vselect and saw_vinsert and saw_vfma and saw_vextract);
}

test "zest-ok9 Neon #3/#4: volatile vload_ext blocks GP ALU fusion and v256 vcmp/vselect uses consistent use_vex" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Volatile `.vload_ext` between `.load` and `.bit_xor` MUST prevent `gp_alu_fused_mem`.
    {
        var f = Func.init("volatile_vload_ext_barrier", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const crc = try f.addBlockParam(gpa, bb0, .i32);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const mmio = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{
            .load = .{ .ptr = tbl, .off = 0, .flags = ir.MemFlags.fromAlign(4) },
        });
        var vol_flags = ir.MemFlags.fromAlign(1);
        vol_flags.is_volatile = true;
        _ = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{
            .vload_ext = .{ .src_elem = .i8, .dst_elem = .i32, .signed = false, .flags = vol_flags, .ptr = mmio, .off = 0 },
        });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = crc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .gp_alu_mem and xop != .gp_alu_sib);
        }
    }

    // 2. `.v256` `.vcmp` (`.one` float predicate) & `.vselect` with `has_avx2 = true, has_avx = false`
    //    must use VEX 3-address `.any` def constraint consistently (matching `emit_mir.zig`).
    {
        var f = Func.init("v256_use_vex_consistent", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const va = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .elem = .f64, .a = a } });
        const vb = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .elem = .f64, .a = b } });
        const cm = try f.appendInst(gpa, bb0, .vcmp, .v256, .{
            .vcmp = .{ .elem = .f64, .is_float = true, .cond = @backingInt(FCmpCond.one), .a = va, .b = vb },
        });
        const sel = try f.appendInst(gpa, bb0, .vselect, .v256, .{
            .vselect = .{ .elem = .f64, .mask = cm, .t = va, .f = vb },
        });
        const ext = try f.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 0, .a = sel } });
        _ = try f.addRet(gpa, bb0, &.{ext});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx2 = true, .has_avx = false });
        defer res.deinit(gpa);
        var saw_vcmp = false;
        var saw_vselect = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            if (xop == .vcmp) {
                saw_vcmp = true;
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
            }
            if (xop == .vselect) {
                saw_vselect = true;
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
            }
        }
        try testing.expect(saw_vcmp and saw_vselect);
    }
}

test "zest-ahp: x86_64 isel selects BMI2 shlx/shrx/sarx/rorx, BMI1 blsr/blsi/blsmsk, ABM clz/ctz fallbacks, and AVX2 vmovemask/vshufb" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. BMI2 variable shifts (`shlx`/`shrx`/`sarx`) on 32/64-bit vs baseline `sh*_cl`, plus `i16` fallback.
    {
        var f = Func.init("bmi2_var_shifts", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const cnt64 = try f.addBlockParam(gpa, bb0, .i64);
        const x32 = try f.addBlockParam(gpa, bb0, .i32);
        const cnt32 = try f.addBlockParam(gpa, bb0, .i32);
        const x16 = try f.addBlockParam(gpa, bb0, .i16);
        const cnt16 = try f.addBlockParam(gpa, bb0, .i16);

        const l64 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x64, .b = cnt64 } });
        const ru64 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = l64, .b = cnt64 } });
        const rs64 = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = ru64, .b = cnt64 } });

        const l32 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = x32, .b = cnt32 } });
        const ru32 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = l32, .b = cnt32 } });
        const rs32 = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = ru32, .b = cnt32 } });

        const l16 = try f.appendInst(gpa, bb0, .shl, .i16, .{ .bin = .{ .a = x16, .b = cnt16 } });
        const z32 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = rs32 } });
        const z16 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = l16 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = rs64, .b = z32 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = z16 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        // BMI2 enabled: 2x shlx, 2x shrx, 2x sarx (all non-tied, non-rcx), and 1x shl_cl for i16!
        var bmi2 = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer bmi2.deinit(gpa);
        var n_shlx: usize = 0;
        var n_shrx: usize = 0;
        var n_sarx: usize = 0;
        var n_cl: usize = 0;
        for (bmi2.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = bmi2.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            switch (xop) {
                .shlx, .shrx, .sarx => {
                    if (xop == .shlx) n_shlx += 1;
                    if (xop == .shrx) n_shrx += 1;
                    if (xop == .sarx) n_sarx += 1;
                    try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                    try testing.expectEqual(mach.RegConstraint.any, ops[2].constraint);
                },
                .shl_cl, .shr_cl, .sar_cl => n_cl += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 2), n_shlx);
        try testing.expectEqual(@as(usize, 2), n_shrx);
        try testing.expectEqual(@as(usize, 2), n_sarx);
        try testing.expectEqual(@as(usize, 1), n_cl);

        // Baseline: 0 shlx/shrx/sarx, 7x *_cl.
        var base = try select(gpa, &f, &cfg, .{ .has_bmi2 = false });
        defer base.deinit(gpa);
        var base_bmi2: usize = 0;
        var base_cl: usize = 0;
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .shlx, .shrx, .sarx => base_bmi2 += 1,
                .shl_cl, .shr_cl, .sar_cl => base_cl += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 0), base_bmi2);
        try testing.expectEqual(@as(usize, 7), base_cl);
    }

    // 2. BMI1 `blsr`, `blsi`, `blsmsk` on 32/64-bit (both `sub(x,1)`/`add(x,-1)` and `neg(x)`/`sub(0,x)`),
    //    verifying dead-elimination of single-use inner ops and clean baseline fallback.
    {
        var f = Func.init("bmi1_bls_idioms", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const x32 = try f.addBlockParam(gpa, bb0, .i32);

        const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
        const cm1_32 = try f.addIconst(gpa, bb0, .i32, 0xffff_ffff);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);

        const xm1_64 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = x64, .b = c1_64 } });
        const blsr_64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x64, .b = xm1_64 } });
        const neg_64 = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = x64 } });
        const blsi_64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = neg_64, .b = x64 } });
        const blsmsk_64 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = xm1_64, .b = x64 } });

        const xm1_32 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = x32, .b = cm1_32 } });
        const blsr_32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = xm1_32, .b = x32 } });
        const neg_32 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c0_32, .b = x32 } });
        const blsi_32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = neg_32 } });
        const blsmsk_32 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = x32, .b = xm1_32 } });

        const t32_1 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = blsr_32, .b = blsi_32 } });
        const t32_2 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = t32_1, .b = blsmsk_32 } });
        const t32_z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = t32_2 } });
        const t64_1 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = blsr_64, .b = blsi_64 } });
        const t64_2 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = t64_1, .b = blsmsk_64 } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t64_2, .b = t32_z } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var bmi = try select(gpa, &f, &cfg, .{ .has_bmi = true });
        defer bmi.deinit(gpa);
        var n_blsr: usize = 0;
        var n_blsi: usize = 0;
        var n_blsmsk: usize = 0;
        var n_neg: usize = 0;
        var n_sub: usize = 0;
        for (bmi.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .blsr => n_blsr += 1,
                .blsi => n_blsi += 1,
                .blsmsk => n_blsmsk += 1,
                .neg => n_neg += 1,
                .sub, .sub_imm => n_sub += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 2), n_blsr);
        try testing.expectEqual(@as(usize, 2), n_blsi);
        try testing.expectEqual(@as(usize, 2), n_blsmsk);
        // Every `sub`/`neg` was only consumed by blsr/blsi/blsmsk -> dead-eliminated!
        try testing.expectEqual(@as(usize, 0), n_neg);
        try testing.expectEqual(@as(usize, 0), n_sub);

        var base = try select(gpa, &f, &cfg, .{ .has_bmi = false });
        defer base.deinit(gpa);
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .blsr and xop != .blsi and xop != .blsmsk);
        }
    }

    // 3. ABM/BMI1 `clz` & `ctz` native vs baseline `clz_bsr` / `ctz_bsf` fallback.
    {
        var f = Func.init("clz_ctz_fallback", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const a = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = x } });
        const b = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = x } });
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var modern = try select(gpa, &f, &cfg, .{ .has_lzcnt = true, .has_bmi = true });
        defer modern.deinit(gpa);
        var saw_clz = false;
        var saw_ctz = false;
        for (modern.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .clz) saw_clz = true;
            if (xop == .ctz) saw_ctz = true;
        }
        try testing.expect(saw_clz and saw_ctz);

        var base = try select(gpa, &f, &cfg, .{ .has_lzcnt = false, .has_bmi = false });
        defer base.deinit(gpa);
        var saw_bsr = false;
        var saw_bsf = false;
        for (base.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .clz_bsr) saw_bsr = true;
            if (xop == .ctz_bsf) saw_bsf = true;
        }
        try testing.expect(saw_bsr and saw_bsf);
    }

    // 4. AVX2 / SSSE3 / SSE2 `vmovemask` and `vshufb` feature gating.
    {
        var f = Func.init("avx2_movemask_shufb", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const sh = try f.appendInst(gpa, bb0, .vshufb, .v256, .{ .bin = .{ .a = v1, .b = v2 } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh } });
        _ = try f.addRet(gpa, bb0, &.{mm});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_avx2 = false }));
        var avx2 = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer avx2.deinit(gpa);
        var saw_shufb = false;
        var saw_mm = false;
        for (avx2.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vshufb) saw_shufb = true;
            if (xop == .vmovemask) saw_mm = true;
        }
        try testing.expect(saw_shufb and saw_mm);
    }
    {
        var f = Func.init("ssse3_v128_shufb", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        const sh = try f.appendInst(gpa, bb0, .vshufb, .v128, .{ .bin = .{ .a = v1, .b = v2 } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh } });
        _ = try f.addRet(gpa, bb0, &.{mm});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_ssse3 = false, .has_avx = false }));
        var ssse3 = try select(gpa, &f, &cfg, .{ .has_ssse3 = true, .has_avx = false });
        defer ssse3.deinit(gpa);
        for (ssse3.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vshufb) {
                const ops = ssse3.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
            }
        }
    }
}

test "isel: multi-use icmp_imm fuses into all br_if uses without materializing i1" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Simulates GVN CSE'ing `len < 6` across two `startsWith` checks in different blocks:
    // both `br_if`s should emit `br_if_icmp_imm` and ZERO `icmp_imm` / `br_if` instructions!
    var f = Func.init("multi_use_icmp_imm", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb2 = try f.addBlock(gpa);
    const bb3 = try f.addBlock(gpa);

    const len = try f.addBlockParam(gpa, bb0, .i64);
    const c6 = try f.addIconst(gpa, bb0, .i64, 6);
    const lt6 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = len, .b = c6 } });
    _ = try f.addBrIf(gpa, bb0, lt6, bb1, &.{}, bb2, &.{});

    const r1 = try f.addIconst(gpa, bb1, .i64, 1);
    _ = try f.addRet(gpa, bb1, &.{r1});

    _ = try f.addBrIf(gpa, bb2, lt6, bb3, &.{}, bb1, &.{});

    const r3 = try f.addIconst(gpa, bb3, .i64, 3);
    _ = try f.addRet(gpa, bb3, &.{r3});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var res = try select(gpa, &f, &cfg, .{});
    defer res.deinit(gpa);

    var br_if_icmp_imm_count: usize = 0;
    var icmp_imm_count: usize = 0;
    var plain_br_if_count: usize = 0;
    for (res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .br_if_icmp_imm) br_if_icmp_imm_count += 1;
        if (xop == .icmp_imm) icmp_imm_count += 1;
        if (xop == .br_if) plain_br_if_count += 1;
    }
    try testing.expectEqual(@as(usize, 2), br_if_icmp_imm_count);
    try testing.expectEqual(@as(usize, 0), icmp_imm_count);
    try testing.expectEqual(@as(usize, 0), plain_br_if_count);
}

test "isel: cross-block mul + mul_hi_u fuses into mulx_u and zext(load) elides redundant movzx" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Cross-block `mul(a, b)` in bb0 + `mul_hi_u(b, a)` in dominated bb1 -> 1 `mulx_u`, 0 `imul`/`mul_hi_u`.
    {
        var f = Func.init("cross_block_mulx", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const lo = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, flag, bb1, &.{}, bb2, &.{});

        const hi = try f.appendInst(gpa, bb1, .mul_hi_u, .i64, .{ .bin = .{ .a = b, .b = a } });
        const xored = try f.appendInst(gpa, bb1, .bit_xor, .i64, .{ .bin = .{ .a = lo, .b = hi } });
        _ = try f.addRet(gpa, bb1, &.{xored});

        _ = try f.addRet(gpa, bb2, &.{lo});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);

        var mulx_count: usize = 0;
        var imul_count: usize = 0;
        var mul_hi_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .mulx_u) mulx_count += 1;
            if (xop == .imul) imul_count += 1;
            if (xop == .mul_hi_u) mul_hi_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), mulx_count);
        try testing.expectEqual(@as(usize, 0), imul_count);
        try testing.expectEqual(@as(usize, 0), mul_hi_count);
    }

    // 2. Multi-use `load .i8` (already zero-extended by `movzbl`) followed by `zext .i64`:
    //    `fused_zext_load` cannot fire because `ld` has 2 uses, yet `zext` MUST be lowered
    //    as a coalescable 64-bit identity move (`.trunc` with `is_move = true`), NOT `.zext`.
    {
        var f = Func.init("zext_load_elide", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb1, &.{}, bb2, &.{});

        const r0 = try f.addIconst(gpa, bb1, .i64, 0);
        _ = try f.addRet(gpa, bb1, &.{r0});

        const zx = try f.appendInst(gpa, bb2, .zext, .i64, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb2, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var zext_count: usize = 0;
        var move_trunc_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) zext_count += 1;
            if (xop == .trunc and vi.flags.is_move) move_trunc_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), zext_count);
        try testing.expectEqual(@as(usize, 1), move_trunc_count);
    }
}

test "wave P3: small constant-zero memset lowering, commutative tying, br_if_bt, and jump-table density" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Small constant-zero memset (256B stack slot -> vzero + store_slot, ZERO rep_stosb;
    //    0B -> no-op; 13B -> overlapping 8B stores; 512B -> rep_stosb; non-zero byte -> rep_stosb).
    {
        var f = Func.init("memset_small_zero_256", .{});
        defer f.deinit(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 256, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const dst = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 256);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = z, .len = len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer res.deinit(gpa);

        var rep_stosb_count: usize = 0;
        var store_slot_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosb) rep_stosb_count += 1;
            if (xop == .store_slot) store_slot_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), rep_stosb_count);
        try testing.expectEqual(@as(usize, 8), store_slot_count);
    }
    {
        var f = Func.init("memset_zero_len0", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = z, .len = len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .rep_stosb and xop != .store and xop != .store_slot);
        }
    }
    {
        var f = Func.init("memset_nonzero_keeps_rep", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const b1 = try f.addIconst(gpa, bb0, .i8, 1);
        const len = try f.addIconst(gpa, bb0, .i64, 64);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = b1, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var rep_stosb_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosb) rep_stosb_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), rep_stosb_count);
    }

    // 2. Commutative 2-addr operand tying: `b` has 2 uses (earlier icmp + this bit_xor),
    //    `a` is used again AFTER bit_xor. Must tie `dst` to dead `b`, not live `a`!
    {
        var f = Func.init("comm_tie_last_use", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        // Earlier use of `b` so `use_counts[b] == 2`
        const earlier = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = b, .b = c1 } });
        // Commutative op: `a` is used again after, `b` is dead here!
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = a, .b = b } });
        // Later use of `a` (and `earlier` + `x`)
        const y = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = a } });
        const z = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = y, .b = earlier } });
        _ = try f.addRet(gpa, bb0, &.{z});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const a_v = mach.VReg.fromIndex(0);
        const b_v = mach.VReg.fromIndex(1);
        var found_xor = false;
        for (res.vfunc.insts.items, 0..) |vi, idx| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                const ops = res.vfunc.instOperands(mach.VInstId.fromIndex(@intCast(idx)));
                try testing.expectEqual(b_v, ops[1].vreg);
                try testing.expectEqual(a_v, ops[2].vreg);
                found_xor = true;
            }
        }
        try testing.expect(found_xor);
    }

    // 3. Bitmask membership `br_if_bt` branch fusion:
    //    `br_if(and(icmp_ule(d, 55), icmp_ne(and(shr_u(mask, and(d, 63)), 1), 0)), bb_t, bb_f)`
    {
        var f = Func.init("br_if_bt_fusion", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const d = try f.addBlockParam(gpa, bb0, .i64);
        const c_span = try f.addIconst(gpa, bb0, .i64, 55);
        const c_63 = try f.addIconst(gpa, bb0, .i64, 63);
        const c_mask = try f.addIconst(gpa, bb0, .i64, 0x008000010003ff0d);
        const c_1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_0 = try f.addIconst(gpa, bb0, .i64, 0);

        const in_range = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = d, .b = c_span } });
        const d_safe = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = d, .b = c_63 } });
        const shifted = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = c_mask, .b = d_safe } });
        const bit_val = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c_1 } });
        const bit_set = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_val, .b = c_0 } });
        const cond = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var bt_count: usize = 0;
        var shr_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_bt) bt_count += 1;
            if (xop == .shr_cl or xop == .shr_imm) shr_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), bt_count);
        try testing.expectEqual(@as(usize, 0), shr_count);
    }

    // 4. `shouldUseJumpTable`: 7 distinct targets over 117-entry ASCII span (9..125)
    //    must qualify under the relaxed `distinct_targets * 20 >= table_len` threshold.
    {
        const succs = [_]mach.MEdge{
            .{ .target = mach.MBlockId.fromIndex(10) }, // default
            .{ .target = mach.MBlockId.fromIndex(1) },
            .{ .target = mach.MBlockId.fromIndex(2) },
            .{ .target = mach.MBlockId.fromIndex(3) },
            .{ .target = mach.MBlockId.fromIndex(4) },
            .{ .target = mach.MBlockId.fromIndex(5) },
            .{ .target = mach.MBlockId.fromIndex(6) },
            .{ .target = mach.MBlockId.fromIndex(7) },
        };
        const cases = [_]BrTableCase{
            .{ .lo = 9, .hi = 10, .succ_idx = 1 },
            .{ .lo = 34, .hi = 34, .succ_idx = 2 },
            .{ .lo = 44, .hi = 44, .succ_idx = 3 },
            .{ .lo = 48, .hi = 57, .succ_idx = 4 },
            .{ .lo = 91, .hi = 91, .succ_idx = 5 },
            .{ .lo = 102, .hi = 102, .succ_idx = 6 },
            .{ .lo = 125, .hi = 125, .succ_idx = 7 },
        };
        const meta = shouldUseJumpTable(&cases, &succs, mach.MBlockId.fromIndex(10), 1);
        try testing.expect(meta != null);
        try testing.expectEqual(@as(usize, 117), meta.?.table_len);
    }
}

test "wave P3 Neon R1: small zero memset falls back cleanly on disp i32 overflow and volatile/atomic flags" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Finding 2: `memset(ptr_add(base, 0x7fff_fff8), 0, 16)` overflows `i32` disp;
    // `DemandHelper` and `lowerInst` must agree on fallback to `rep_stosb` without panicking.
    {
        var f = Func.init("memset_disp_overflow", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const big_off = try f.addIconst(gpa, bb0, .i64, 0x7fff_fff8);
        const dst = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = big_off } });
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 16);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var rep_stosb_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosb) rep_stosb_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), rep_stosb_count);
    }

    // Finding 3: volatile `.memset(p, 0, 13)` must NOT emit overlapping tail stores or
    // widened vector stores; it must fall back cleanly to `rep_stosb`.
    {
        var f = Func.init("memset_volatile_fallback", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 13);
        var vflags = ir.MemFlags.fromAlign(1);
        vflags.is_volatile = true;
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = vflags,
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var rep_stosb_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosb) rep_stosb_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), rep_stosb_count);
    }
}

test "isel: fuses icmp(vreduce.umax.i8 < 128) into vmovemask == 0 without horizontal vreduce" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive: `br_if (icmp ult (vreduce .umax .i8 v), 128)` lowers to `vmovemask` with ZERO `vreduce`.
    const vec_tys = [_]ir.ScalarType{ .v128, .v256 };
    for (vec_tys) |vty| {
        var f = Func.init("x86_ascii_pmovmskb", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, vty, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const max_b = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .umax, .elem = .i8, .a = v } });
        const c128 = try f.addIconst(gpa, bb0, .i8, 128);
        const all_ascii = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = max_b, .b = c128 } });
        _ = try f.addBrIf(gpa, bb0, all_ascii, bb_t, &.{}, bb_f, &.{});

        const c1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{
            .has_avx = vty == .v256,
            .has_avx2 = vty == .v256,
            .has_sse4_1 = true,
        });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
        }
        try testing.expect(saw_vmovemask);
        try testing.expect(!saw_vreduce);
    }

    // 2. Negative: `vreduce .umax .i8 v < 127` MUST NOT fold to `vmovemask`.
    {
        var f = Func.init("x86_non_ascii_threshold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const max_b = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .umax, .elem = .i8, .a = v } });
        const c127 = try f.addIconst(gpa, bb0, .i8, 127);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = max_b, .b = c127 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
        }
        try testing.expect(!saw_vmovemask);
        try testing.expect(saw_vreduce);
    }

    // 3. Variants: `ule 127`, commuted `128 ugt max_b`, negated `uge 128` (`vmovemask != 0`),
    //    and standalone `icmp` (returned directly as `i1`).
    const variants = [_]struct {
        cond: ir.ICmpCond,
        imm: u64,
        commuted: bool,
        want_cond: ICmpCond,
        standalone: bool,
    }{
        .{ .cond = .ule, .imm = 127, .commuted = false, .want_cond = .eq, .standalone = false },
        .{ .cond = .ugt, .imm = 128, .commuted = true, .want_cond = .eq, .standalone = false },
        .{ .cond = .uge, .imm = 128, .commuted = false, .want_cond = .ne, .standalone = false },
        .{ .cond = .ult, .imm = 127, .commuted = true, .want_cond = .ne, .standalone = false },
        .{ .cond = .ult, .imm = 128, .commuted = false, .want_cond = .eq, .standalone = true },
    };
    for (variants) |vc| {
        var f = Func.init("x86_ascii_variant", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, if (vc.standalone) .i1 else .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const max_b = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .umax, .elem = .i8, .a = v } });
        const c_imm = try f.addIconst(gpa, bb0, .i8, vc.imm);
        const lhs = if (vc.commuted) c_imm else max_b;
        const rhs = if (vc.commuted) max_b else c_imm;
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = vc.cond, .a = lhs, .b = rhs } });
        if (vc.standalone) {
            _ = try f.addRet(gpa, bb0, &.{cmp});
        } else {
            const bb_t = try f.addBlock(gpa);
            const bb_f = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_f, &.{});
            _ = try f.addRet(gpa, bb_t, &.{try f.addIconst(gpa, bb_t, .i64, 1)});
            _ = try f.addRet(gpa, bb_f, &.{try f.addIconst(gpa, bb_f, .i64, 0)});
        }

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true, .has_sse4_1 = true });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        var got_cond: ?ICmpCond = null;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
            if (xop == .br_if_icmp_imm or xop == .icmp_imm) {
                got_cond = res.cmp_ops.items[vi.payload].icond;
            }
        }
        try testing.expect(saw_vmovemask);
        try testing.expect(!saw_vreduce);
        try testing.expectEqual(@as(?ICmpCond, vc.want_cond), got_cond);
    }

    // 4. Multi-use `vreduce`: when a second non-ASCII user consumes `max_b`, `vreduce` MUST stay.
    {
        var f = Func.init("x86_ascii_multiuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const max_b = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .umax, .elem = .i8, .a = v } });
        const c128 = try f.addIconst(gpa, bb0, .i8, 128);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = max_b, .b = c128 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{try f.addIconst(gpa, bb_t, .i8, 0)});
        _ = try f.addRet(gpa, bb_f, &.{max_b});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
        }
        try testing.expect(saw_vmovemask);
        try testing.expect(saw_vreduce);
    }

    // 5. Additional negatives: `i16` element width and `smax` MUST NOT fold to `vmovemask`.
    const neg_cases = [_]struct { op: ir.VecRedOp, elem: ir.VecElem }{
        .{ .op = .umax, .elem = .i16 },
        .{ .op = .smax, .elem = .i8 },
    };
    for (neg_cases) |nc| {
        var f = Func.init("x86_ascii_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const red = try f.appendInst(gpa, bb0, .vreduce, nc.elem.scalarType(), .{ .vred = .{ .op = nc.op, .elem = nc.elem, .a = v } });
        const c128 = try f.addIconst(gpa, bb0, nc.elem.scalarType(), 128);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = red, .b = c128 } });
        _ = try f.addRet(gpa, bb0, &.{cond});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);

        var saw_vmovemask = false;
        var saw_vreduce = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vmovemask) saw_vmovemask = true;
            if (xop == .vreduce) saw_vreduce = true;
        }
        try testing.expect(!saw_vmovemask);
        try testing.expect(saw_vreduce);
    }
}

test "perf-hillclimb Rank 2: swap_tied uses CFG liveness so multi-branch hash^ch ties to dead hash" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const regalloc = @import("../../regalloc.zig");

    // 1. Positive (models `scanJsonFnv1a` inner string loop):
    //    `hash` is used in sibling arms `bb_quote` and `bb_bs`, so global `use_counts[hash] > 1`,
    //    but in `bb_norm`, `hash` is DEAD after `t = hash ^ ch` (redefined on backedge to `bb_hdr`).
    //    `bit_xor` MUST tie `dst` to `hash` (NOT swap to `ch`), avoiding extra register copies!
    {
        var f = Func.init("fnv1a_swap_tied_dead_hash", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_quote = try f.addBlock(gpa);
        const bb_chk_bs = try f.addBlock(gpa);
        const bb_bs = try f.addBlock(gpa);
        const bb_norm = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const init_h = try f.addBlockParam(gpa, bb0, .i64);
        const prime = try f.addIconst(gpa, bb0, .i64, 0x100000001b3);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_quote = try f.addIconst(gpa, bb0, .i8, '"');
        const c_bs = try f.addIconst(gpa, bb0, .i8, '\\');
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, init_h });

        const pos = try f.addBlockParam(gpa, bb_hdr, .i64);
        const hash = try f.addBlockParam(gpa, bb_hdr, .i64);
        const p = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = pos } });
        const ch = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const pos1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = pos, .b = c1 } });
        const is_q = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c_quote } });
        _ = try f.addBrIf(gpa, bb_hdr, is_q, bb_quote, &.{}, bb_chk_bs, &.{});

        // Sibling arm 1: uses `hash`
        _ = try f.addJmp(gpa, bb_quote, bb_exit, &.{hash});

        const is_bs = try f.appendInst(gpa, bb_chk_bs, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c_bs } });
        _ = try f.addBrIf(gpa, bb_chk_bs, is_bs, bb_bs, &.{}, bb_norm, &.{});

        // Sibling arm 2: uses `hash`
        const bs_h = try f.appendInst(gpa, bb_bs, .add, .i64, .{ .bin = .{ .a = hash, .b = c1 } });
        _ = try f.addJmp(gpa, bb_bs, bb_exit, &.{bs_h});

        // Hot arm: `hash` is DEAD after `xor`!
        const ch64 = try f.appendInst(gpa, bb_norm, .zext, .i64, .{ .un = .{ .a = ch } });
        const x = try f.appendInst(gpa, bb_norm, .bit_xor, .i64, .{ .bin = .{ .a = hash, .b = ch64 } });
        const h2 = try f.appendInst(gpa, bb_norm, .mul, .i64, .{ .bin = .{ .a = x, .b = prime } });
        const more = try f.appendInst(gpa, bb_norm, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = pos1, .b = len } });
        _ = try f.addBrIf(gpa, bb_norm, more, bb_hdr, &.{ pos1, h2 }, bb_exit, &.{h2});

        const ret_h = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ret_h});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const hdr_params = res.vfunc.blockConst(MBlockId.fromIndex(bb_hdr.index())).params.items;
        const hash_vreg = hdr_params[1];
        const norm_blk = res.vfunc.blockConst(MBlockId.fromIndex(bb_norm.index()));
        var saw_xor = false;
        var xor_tied_to_hash = false;
        for (norm_blk.insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                saw_xor = true;
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == hash_vreg) xor_tied_to_hash = true;
            }
        }
        try testing.expect(saw_xor);
        try testing.expect(xor_tied_to_hash);

        // Verify regalloc coalesces `hash -> x -> h2` in `bb_norm` with ZERO pre/post edits on `xor`/`imul`!
        _ = try mach.splitCriticalEdges(gpa, &res.vfunc);
        var alloc = try regalloc.allocate(gpa, &res.vfunc);
        defer alloc.deinit(gpa);
        for (res.vfunc.blockConst(MBlockId.fromIndex(bb_norm.index())).insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor or xop == .imul) {
                try testing.expectEqual(@as(usize, 0), alloc.beforeInstEdits(vid).len);
                try testing.expectEqual(@as(usize, 0), alloc.afterInstEdits(vid).len);
            }
        }
    }

    // 2. Negative (live-out safety): `hash` IS live-out of `bb_norm` (used directly in `bb_exit`)
    //    while `ch64` is dead after `xor`. `swap_tied` MUST swap to tie `dst` to `ch64`!
    {
        var f = Func.init("swap_tied_live_out_hash", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_norm = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const hash = try f.addBlockParam(gpa, bb0, .i64);
        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addJmp(gpa, bb0, bb_norm, &.{});

        const ch64 = try f.appendInst(gpa, bb_norm, .zext, .i64, .{ .un = .{ .a = ch } });
        const x = try f.appendInst(gpa, bb_norm, .bit_xor, .i64, .{ .bin = .{ .a = hash, .b = ch64 } });
        _ = try f.addJmp(gpa, bb_norm, bb_exit, &.{x});

        const xp = try f.addBlockParam(gpa, bb_exit, .i64);
        // Direct use of `hash` in successor `bb_exit` makes `hash` live-out of `bb_norm`!
        const out = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = xp, .b = hash } });
        _ = try f.addRet(gpa, bb_exit, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const entry_vi = res.vfunc.insts.items[0];
        const entry_ops = res.vfunc.operands.items[entry_vi.operands.start .. entry_vi.operands.start + entry_vi.operands.len];
        const hash_vreg = entry_ops[0].vreg;

        const norm_blk = res.vfunc.blockConst(MBlockId.fromIndex(bb_norm.index()));
        var saw_xor = false;
        var xor_tied_to_hash = false;
        for (norm_blk.insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                saw_xor = true;
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == hash_vreg) xor_tied_to_hash = true;
            }
        }
        try testing.expect(saw_xor);
        try testing.expect(!xor_tied_to_hash);
    }

    // 3. Review Round 1 Finding 1a: cross-block SIB `matchMemAddr` (`off = shl(idx, 3); ptr = ptr_add(base, off); load(ptr)`).
    //    `off` and `ptr` are folded (`!needed`), so `CrossBlockLiveness` MUST expand `matchMemAddr`
    //    and mark `idx` live-out of `bb0`, making `bit_xor(idx, tmp)` swap to dead `tmp`!
    {
        var f = Func.init("swap_tied_cross_block_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const tmp = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = idx, .b = tmp } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{});

        const off = try f.appendInst(gpa, bb1, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb1, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb1, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = x, .b = ld } });
        _ = try f.addRet(gpa, bb1, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const entry_vi = res.vfunc.insts.items[0];
        const entry_ops = res.vfunc.operands.items[entry_vi.operands.start .. entry_vi.operands.start + entry_vi.operands.len];
        const tmp_vreg = entry_ops[2].vreg;

        const b0_blk = res.vfunc.blockConst(MBlockId.fromIndex(bb0.index()));
        var xor_tied_to_tmp = false;
        for (b0_blk.insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == tmp_vreg) xor_tied_to_tmp = true;
            }
        }
        try testing.expect(xor_tied_to_tmp);
    }

    // 4. Review Round 1 Finding 1b: same-block `gp_alu_fused_mem` (`ld = load(p)` fused into later `add(z, ld)`).
    //    At `bit_xor(p_int, y)` between `ld` and `add`, `p_int` is still needed later by `gp_alu_mem`,
    //    so `isUsedLaterInBlock` MUST look through `gp_alu_fused_mem` and tie `bit_xor` to dead `y`!
    {
        var f = Func.init("swap_tied_same_block_gp_alu_mem", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        // `idx` is still needed at `r = add(z, ld)` because `ld` fuses into `gp_alu_mem`!
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = idx, .b = y } });
        const r = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z, .b = ld } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = r } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        const entry_vi = res.vfunc.insts.items[0];
        const entry_ops = res.vfunc.operands.items[entry_vi.operands.start .. entry_vi.operands.start + entry_vi.operands.len];
        const y_vreg = entry_ops[2].vreg;

        const b0_blk = res.vfunc.blockConst(MBlockId.fromIndex(bb0.index()));
        var xor_tied_to_y = false;
        for (b0_blk.insts.items) |vid| {
            const vi = res.vfunc.insts.items[vid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_xor) {
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops[1].vreg == y_vreg) xor_tied_to_y = true;
            }
        }
        try testing.expect(xor_tied_to_y);
    }
}

test "perf-hillclimb Rank 3: multi-use icmp(reg, reg) fuses into br_if_icmp with zero setcc/test" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive: `cond = icmp.ult(a, b)` consumed by two `br_if`s in different blocks
    //    MUST fuse into two `br_if_icmp` ops with ZERO materialized `X86Op.icmp` or `X86Op.br_if`.
    {
        var f = Func.init("multi_use_icmp_reg_reg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        const fnz = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb1, fnz, bb2, &.{}, bb3, &.{a});

        // Second `br_if` using the exact same `cond` (`icmp.ult(a, b)`)!
        _ = try f.addBrIf(gpa, bb2, cond, bb3, &.{b}, bb3, &.{c1});

        const res_v = try f.addBlockParam(gpa, bb3, .i64);
        _ = try f.addRet(gpa, bb3, &.{res_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var num_br_if_icmp: usize = 0;
        var num_icmp: usize = 0;
        var num_unfused_br_if: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .br_if_icmp => num_br_if_icmp += 1,
                .icmp => num_icmp += 1,
                .br_if => num_unfused_br_if += 1,
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 2), num_br_if_icmp);
        try testing.expectEqual(@as(usize, 0), num_icmp);
        try testing.expectEqual(@as(usize, 0), num_unfused_br_if);
    }

    // 2. Negative: `cond = icmp.ult(a, b)` used by `br_if` AND returned MUST stay materialized.
    {
        var f = Func.init("multi_use_icmp_ret_no_fuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
        _ = try f.addRet(gpa, bb1, &.{cond});
        _ = try f.addRet(gpa, bb2, &.{cond});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var num_icmp: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .icmp) num_icmp += 1;
        }
        try testing.expectEqual(@as(usize, 1), num_icmp);
    }

    // 3. Review Round 1 Finding 2 (register-pressure guard): when BOTH operands of a multi-use
    //    `icmp(reg, reg)` have `use_counts == 1` (dead immediately after `icmp`), rematerializing
    //    would keep 2 GP registers live across blocks instead of 1 `i1` flag (+1 GP pressure), so
    //    it stays materialized.
    {
        var f = Func.init("multi_use_icmp_both_dead_no_fuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        const fnz = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb1, fnz, bb2, &.{}, bb3, &.{c0});

        _ = try f.addBrIf(gpa, bb2, cond, bb3, &.{c1}, bb3, &.{c2});

        const res_v = try f.addBlockParam(gpa, bb3, .i64);
        _ = try f.addRet(gpa, bb3, &.{res_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var num_icmp: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .icmp) num_icmp += 1;
        }
        try testing.expectEqual(@as(usize, 1), num_icmp);
    }
}

test "phase2 rank6: isel avoids peeling live IV add(i, 1) into SIB disp when old i dies at add" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Pre-increment search loop (`while (a[i] < pivot) i += 1;` rotated):
    //    `i_next = add(i, 1)` is live past the load (`br_if` backedge + exit), while old `i`
    //    has `use_counts == 1` (dies at `add`). ISel MUST NOT peel `add(i, 1)` into `disp=8(base, i, 8)`,
    //    so `add(i, 1)` can run in-place (`addq $1, %reg`) and `load` uses `disp=0(base, i_next, 8)`.
    {
        var f = Func.init("qsort_preinc_no_peel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const pivot = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_loop, .i64);
        const iv_n = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const off = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = iv_n, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const val = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lt = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = val, .b = pivot } });
        _ = try f.addBrIf(gpa, bb_loop, lt, bb_loop, &.{iv_n}, bb_exit, &.{iv_n});

        const res_i = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res_i});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_load_sib_disp0 = false;
        var saw_load_sib_disp8 = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .load_sib) {
                const disp = res.mem_ops.items[vi.payload].disp;
                if (disp == 0) saw_load_sib_disp0 = true;
                if (disp == 8) saw_load_sib_disp8 = true;
            } else if (xop == .gp_alu_sib) {
                const disp = res.gp_alu_mem_ops.items[vi.payload].mem.disp;
                if (disp == 0) saw_load_sib_disp0 = true;
                if (disp == 8) saw_load_sib_disp8 = true;
            } else if (xop == .br_if_icmp_sib) {
                const disp = res.cmp_ops.items[vi.payload].imm32;
                if (disp == 0) saw_load_sib_disp0 = true;
                if (disp == 8) saw_load_sib_disp8 = true;
            }
        }
        try testing.expect(saw_load_sib_disp0);
        try testing.expect(!saw_load_sib_disp8);
    }

    // 2. Unrolled loop (`a[i] + a[i + 1]`): `i` has `use_counts > 1` and `i + 1` has `use_counts == 1`.
    //    ISel MUST STILL peel `add(i, 1)` into `disp=8(base, i, 8)` (zero extra `add`!).
    {
        var f = Func.init("unrolled_still_peels", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const iv = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);

        const sh0 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh0 } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        const iv1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = iv1, .b = c3 } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh1 } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v0, .b = v1 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_disp8 = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .load_sib) {
                if (res.mem_ops.items[vi.payload].disp == 8) saw_disp8 = true;
            } else if (xop == .gp_alu_sib) {
                if (res.gp_alu_mem_ops.items[vi.payload].mem.disp == 8) saw_disp8 = true;
            }
        }
        try testing.expect(saw_disp8);
    }
}

test "Phase 3B Rank 4: isel marks 32-bit zero-extending zext elidable and guards trunc/param/bitcast" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive: `and(i32, 0x3f)` and `shr_u(i32, 8)` -> `zext(i32 -> i64)` MUST be marked
    //    `src_zero_ext_32 = true` and `is_move = true`.
    {
        var f = Func.init("rank4_zext32_positive", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c3f = try f.addIconst(gpa, bb0, .i32, 0x3f);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x, .b = c3f } });
        const shifted = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c8 } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = masked } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = shifted } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z1, .b = z2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var elidable_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) {
                const c = res.cast_ops.items[vi.payload];
                try testing.expect(c.src_zero_ext_32);
                try testing.expect(vi.flags.is_move);
                elidable_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 2), elidable_count);
    }

    // 2. Negative: `trunc(i64 -> i32)`, `param(i32)`, and `bitcast(f32 -> i32)` -> `zext(i32 -> i64)`
    //    MUST NOT set `src_zero_ext_32`!
    {
        var f = Func.init("rank4_zext32_negative", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p64 = try f.addBlockParam(gpa, bb0, .i64);
        const p32 = try f.addBlockParam(gpa, bb0, .i32);
        const pf32 = try f.addBlockParam(gpa, bb0, .f32);
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = p64 } });
        const bc = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = pf32 } });
        const z_tr = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        const z_p32 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p32 } });
        const z_bc = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = bc } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z_tr, .b = z_p32 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = z_bc } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var non_elidable_count: usize = 0;
        var elidable_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) {
                const c = res.cast_ops.items[vi.payload];
                if (c.src_zero_ext_32) {
                    // Only `zext(trunc(p64, i32), i64)` is elidable (Wave H2-1: `trunc` to i32
                    // already emits `movl r32, r32` which zero-extends bits [63:32]).
                    try testing.expect(vi.flags.is_move);
                    elidable_count += 1;
                } else {
                    try testing.expect(!vi.flags.is_move);
                    non_elidable_count += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 1), elidable_count);
        try testing.expectEqual(@as(usize, 2), non_elidable_count);
    }

    // 3. Round 1 adversarial finding (BMI2 + constant count `(imm & 31) == 0`):
    //    `isel` checks `b_inst.op == .iconst` BEFORE `has_bmi2`, emitting legacy `shl/shr/sar r32, imm8`
    //    (which is an architectural no-op when `imm & 31 == 0` and can leave bits `[63:32]` dirty!).
    //    Therefore `shl(p32, 0)`, `shr_u(p32, 0)`, `shr_s(p32, 32)` -> `zext(i32 -> i64)` MUST NOT
    //    be marked `src_zero_ext_32` even when `has_bmi2 == true`, whereas variable-count
    //    `shl(p32, cnt)` under `has_bmi2 == true` lowers to BMI2 `shlx` and MUST stay elidable!
    {
        var f = Func.init("rank4_zext32_bmi2_shift0_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p32 = try f.addBlockParam(gpa, bb0, .i32);
        const cnt = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);

        const s_shl0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = p32, .b = c0 } });
        const s_shru0 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = p32, .b = c0 } });
        const s_shrs32 = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = p32, .b = c32 } });
        const s_var = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = p32, .b = cnt } });

        const z1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s_shl0 } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s_shru0 } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s_shrs32 } });
        const z4 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s_var } });

        const a1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z1, .b = z2 } });
        const a2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a1, .b = z3 } });
        const a3 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a2, .b = z4 } });
        _ = try f.addRet(gpa, bb0, &.{a3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);

        var elidable: usize = 0;
        var non_elidable: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) {
                const c = res.cast_ops.items[vi.payload];
                if (c.src_zero_ext_32) {
                    try testing.expect(vi.flags.is_move);
                    elidable += 1;
                } else {
                    try testing.expect(!vi.flags.is_move);
                    non_elidable += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 3), non_elidable);
        try testing.expectEqual(@as(usize, 1), elidable);
    }
}

test "Phase 3C Rank 8: isel movzbl/movzwl byte-mask, memory RMW fusion, and direct static UAV SIB (pos & neg)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Rank 8A: `(x & 0xff)` -> `.zext(1->4)`, `(x & 0xffff)` -> `.zext(2->8)`,
    //    while `(x & 0x7f)` keeps `.bit_and_imm`, and `icmp eq (x & 0xff), 0` fuses into `icmp` test!
    {
        var f = Func.init("rank8a_movzbl_mask", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const x32 = try f.addBlockParam(gpa, bb0, .i32);
        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const cff32 = try f.addIconst(gpa, bb0, .i32, 0xff);
        const cffff64 = try f.addIconst(gpa, bb0, .i64, 0xffff);
        const c7f32 = try f.addIconst(gpa, bb0, .i32, 0x7f);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);

        const m8 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = cff32 } });
        const m16 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x64, .b = cffff64 } });
        const m7 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = c7f32 } });
        const m8_cmp = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x32, .b = cff32 } });
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m8_cmp, .b = c0 } });
        const m8_64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = m8 } });
        const m7_64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = m7 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = m8_64, .b = m16 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{sum});
        _ = try f.addRet(gpa, bb_f, &.{m7_64});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_zext_1 = false;
        var saw_zext_2 = false;
        var bit_and_imm_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .zext) {
                const c = res.cast_ops.items[vi.payload];
                if (c.src_bytes == 1) saw_zext_1 = true;
                if (c.src_bytes == 2) saw_zext_2 = true;
            } else if (xop == .bit_and_imm) {
                bit_and_imm_count += 1;
            }
        }
        try testing.expect(saw_zext_1);
        try testing.expect(saw_zext_2);
        // Only `m7 = x & 0x7f` stays `.bit_and_imm` (`m8_cmp` is fused into `br_if_icmp` or `.zext`).
        try testing.expectEqual(@as(usize, 1), bit_and_imm_count);
    }

    // 2. Rank 8B: Memory RMW `counts[idx] += 1` (positive) AND intervening store / multi-use (negative).
    {
        var f = Func.init("rank8b_rmw_positive", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const delta = try f.addBlockParam(gpa, bb0, .i32);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh } });

        // counts[idx] += 1 (imm RMW)
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const a1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v1, .b = c1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = a1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // counts[idx] ^= delta (reg RMW)
        const v2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        const a2 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = v2, .b = delta } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = a2, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var rmw_imm_count: usize = 0;
        var rmw_reg_count: usize = 0;
        var load_or_store_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .gp_rmw_sib) {
                if (res.gp_rmw_mem_ops.items[vi.payload].is_imm) rmw_imm_count += 1 else rmw_reg_count += 1;
            } else if (xop == .load or xop == .load_sib or xop == .store or xop == .store_sib) {
                load_or_store_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), rmw_imm_count);
        try testing.expectEqual(@as(usize, 1), rmw_reg_count);
        try testing.expectEqual(@as(usize, 0), load_or_store_count);
    }

    // Negative RMW: intervening potentially-aliasing store between `load` and `store` MUST NOT fuse!
    {
        var f = Func.init("rank8b_rmw_alias_negative", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const a1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v1, .b = c1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = a1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .gp_rmw_mem and xop != .gp_rmw_sib);
        }
    }

    // 3. Rank 8C: Direct static UAV SIB (`allow_abs_sym_sib = true` vs `false`).
    inline for (.{ true, false }) |allow_sib| {
        var f = Func.init("rank8c_uav_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const uav0 = try f.addUav(gpa, 10, 20);
        const uav1 = try f.addUav(gpa, 11, 21);

        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const sym0 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
        const sym1 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav1 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sym0, .b = sh } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sym1, .b = sh } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const x = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = v0, .b = v1 } });
        _ = try f.addRet(gpa, bb0, &.{x});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = allow_sib });
        defer res.deinit(gpa);

        var sym_uav_count: usize = 0;
        var uav_sib_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .sym_uav) sym_uav_count += 1;
            if (xop == .load_sib and res.mem_ops.items[vi.payload].uav_id != NONE_UAV) uav_sib_count += 1;
            if (xop == .gp_alu_sib and res.gp_alu_mem_ops.items[vi.payload].mem.uav_id != NONE_UAV) uav_sib_count += 1;
        }
        if (allow_sib) {
            try testing.expectEqual(@as(usize, 0), sym_uav_count);
            try testing.expectEqual(@as(usize, 2), uav_sib_count);
        } else {
            try testing.expectEqual(@as(usize, 2), sym_uav_count);
            try testing.expectEqual(@as(usize, 0), uav_sib_count);
        }
    }

    // 4. Rank 8D: BMI2 non-destructive `rorx` for masked `shr_u` (`(x >> 8) & 0xff` -> `rorx_imm` + `zext(1)`),
    //    while a mask keeping rotated-in top bits (`(x >> 8) & 0x01ff_ffff`) MUST stay `shr_imm`!
    {
        var f = Func.init("rank8d_bmi2_rorx_masked_shr", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const cff = try f.addIconst(gpa, bb0, .i32, 0xff);
        const cwide = try f.addIconst(gpa, bb0, .i32, 0x01ff_ffff);

        const sh_ok = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c8 } });
        const m_ok = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh_ok, .b = cff } });
        const sh_bad = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c8 } });
        const m_bad = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh_bad, .b = cwide } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = m_ok, .b = m_bad } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);

        var rorx_count: usize = 0;
        var shr_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rorx_imm) rorx_count += 1;
            if (xop == .shr_imm) shr_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), rorx_count);
        try testing.expectEqual(@as(usize, 1), shr_count);
    }
}

test "Phase 4B Ranks 1 & 3: stack-base SIB addressing (pos & neg) and allow_scratch_gp_temp flags" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive: stack-base SIB for load (scales 1, 2, 4, 8), zext(load), store, gp_alu_sib,
    //    gp_rmw_sib, nested `ptr_add(ptr_add(stack_addr, shl), const_off)`, and `shl(sub(idx, 15), 2)`.
    {
        var f = Func.init("phase4b_rank1_stack_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 256, .alignment = 16 });

        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const acc0 = try f.addBlockParam(gpa, bb0, .i32);

        const sa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const c15 = try f.addIconst(gpa, bb0, .i64, 15);
        const c12 = try f.addIconst(gpa, bb0, .i64, 12);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);

        // Scale 1: `ptr_add(stack_addr, idx)` -> load i8 + zext i64
        const p_s1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = idx } });
        const ld_s1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p_s1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const z_s1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld_s1 } });

        // Scale 2: `ptr_add(stack_addr, shl(idx, 1))` -> load i16 + zext i64
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
        const p_s2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh1 } });
        const ld_s2 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p_s2, .off = 4, .flags = ir.MemFlags.fromAlign(2) } });
        const z_s2 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld_s2 } });

        // Scale 4 with negative index delta (SHA-256 `w[i - 15]`): `ptr_add(stack_addr, shl(sub(idx, 15), 2))` -> gp_alu_sib
        const sub15 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = idx, .b = c15 } });
        const sh2_m15 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = sub15, .b = c2 } });
        const p_m15 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh2_m15 } });
        const ld_m15 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p_m15, .off = 64, .flags = ir.MemFlags.fromAlign(4) } });
        const acc1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = acc0, .b = ld_m15 } });

        // Nested `ptr_add(ptr_add(stack_addr, shl(idx, 2)), iconst 12)` -> store_sib
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const p_s4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh2 } });
        const p_s4_c12 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p_s4, .b = c12 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_s4_c12, .val = acc1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // Scale 4 RMW: `slot[idx] += 1` -> gp_rmw_sib with `slot != .none`
        const ld_rmw = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p_s4, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const add_rmw = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld_rmw, .b = c1_32 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_s4, .val = add_rmw, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // Scale 8: `ptr_add(stack_addr, shl(idx, 3))` -> load i64
        const sh3 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const p_s8 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh3 } });
        const ld_s8 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_s8, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        const z_acc1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = acc1 } });
        const t0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = z_s1, .b = z_s2 } });
        const t1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t0, .b = ld_s8 } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t1, .b = z_acc1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var stack_addr_count: usize = 0;
        var stack_load_sib: usize = 0;
        var stack_store_sib: usize = 0;
        var stack_alu_sib: usize = 0;
        var stack_rmw_sib: usize = 0;
        var saw_alu_disp4 = false;
        var saw_alu_scale8 = false;
        var saw_zext32_elidable = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (xop) {
                .stack_addr => stack_addr_count += 1,
                .load_sib => {
                    const m = res.mem_ops.items[vi.payload];
                    if (m.slot != .none) {
                        stack_load_sib += 1;
                        try testing.expectEqual(@as(u32, 2), vi.operands.len); // [def, idx]
                        try testing.expect(vi.flags.allow_scratch_gp_temp);
                    }
                },
                .store_sib => {
                    const m = res.mem_ops.items[vi.payload];
                    if (m.slot != .none) {
                        stack_store_sib += 1;
                        try testing.expectEqual(@as(u32, 2), vi.operands.len); // [idx, val]
                        try testing.expectEqual(@as(i32, 12), m.disp);
                        try testing.expect(vi.flags.allow_scratch_gp_temp);
                    }
                },
                .gp_alu_sib => {
                    const am = res.gp_alu_mem_ops.items[vi.payload];
                    if (am.mem.slot != .none) {
                        stack_alu_sib += 1;
                        try testing.expectEqual(@as(u32, 3), vi.operands.len); // [def, other, idx]
                        if (am.mem.scale == 4 and am.mem.disp == 4) saw_alu_disp4 = true; // 64 - 15*4 = 4
                        if (am.mem.scale == 8 and am.mem.disp == 0) saw_alu_scale8 = true;
                        try testing.expect(vi.flags.allow_scratch_gp_temp);
                    }
                },
                .gp_rmw_sib => {
                    const rmw = res.gp_rmw_mem_ops.items[vi.payload];
                    if (rmw.mem.slot != .none) {
                        stack_rmw_sib += 1;
                        try testing.expectEqual(@as(u32, 1), vi.operands.len); // [idx] (is_imm == true)
                        try testing.expect(vi.flags.allow_scratch_gp_temp);
                    }
                },
                .zext => {
                    const c = res.cast_ops.items[vi.payload];
                    if (c.src_bytes == 4 and c.src_zero_ext_32) saw_zext32_elidable = true;
                },
                else => {},
            }
        }
        try testing.expectEqual(@as(usize, 0), stack_addr_count);
        try testing.expectEqual(@as(usize, 2), stack_load_sib); // scale 1, 2
        try testing.expectEqual(@as(usize, 1), stack_store_sib);
        try testing.expectEqual(@as(usize, 2), stack_alu_sib); // scale 4 (disp=4) + scale 8 (disp=0)
        try testing.expect(saw_alu_disp4);
        try testing.expect(saw_alu_scale8);
        try testing.expectEqual(@as(usize, 1), stack_rmw_sib);
        try testing.expect(saw_zext32_elidable);
    }

    // 2. Negative guard: huge displacement (> 16 MiB) MUST NOT fold into stack-base SIB
    //    (must keep `stack_addr` + normal reg-base `.sib` so `slot_disp + disp` can never overflow i32),
    //    and scratch-clobbering ops (`div_u`) MUST keep `allow_scratch_gp_temp == false`!
    {
        var f = Func.init("phase4b_rank1_disp_overflow_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const slot = try f.addSlot(gpa, .{ .size = 64, .alignment = 4 });

        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const d = try f.addBlockParam(gpa, bb0, .i32);
        const sa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh2 } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0x4000_0000, .flags = ir.MemFlags.fromAlign(4) } });
        const q = try f.appendInst(gpa, bb0, .div_u, .i32, .{ .bin = .{ .a = ld, .b = d } });
        _ = try f.addRet(gpa, bb0, &.{q});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_stack_addr = false;
        var saw_div = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .stack_addr) saw_stack_addr = true;
            if (xop == .load_sib) {
                try testing.expectEqual(ir.SlotId.none, res.mem_ops.items[vi.payload].slot);
            }
            if (xop == .div_u) {
                saw_div = true;
                try testing.expect(!vi.flags.allow_scratch_gp_temp);
            }
        }
        try testing.expect(saw_stack_addr);
        try testing.expect(saw_div);
    }
}

test "Phase 4C Ranks 4A, 5, 6, 7: static sym SIB disp, mem-imm br_if, FP min/max, trunc move, testb, bextr" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Rank 4A: static `.uav` & non-extern `.nav` SIB with non-zero disp (both nesting orders),
    //    plus negative guards (`allow_abs_sym_sib = false`, `is_extern = true`, disp > 16 MiB).
    {
        var f = Func.init("phase4c_rank4a_sym_sib_disp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const uav0 = try f.addUav(gpa, 10, 20);

        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const c_big = try f.addIconst(gpa, bb0, .i64, 0x0200_0000); // 32 MiB > 16 MiB limit

        const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
        // (a) `ptr_add(ptr_add(nav, idx), 4)` (BLAKE3 `blake3_msg_schedule[r][4]`)
        const nav_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 77 } });
        const nav_row = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = nav_sym, .b = idx } });
        const nav_p4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = nav_row, .b = c4 } });
        const ld_nav = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = nav_p4, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const z_nav = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld_nav } });

        // (b) `ptr_add(ptr_add(uav, 16), idx * 4)` (const offset on inner ptr_add!)
        const uav_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
        const uav_off16 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = uav_sym, .b = c16 } });
        const uav_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = uav_off16, .b = sh2 } });
        const ld_uav = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = uav_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // (c) Negative: `is_extern = true` `.nav` MUST NOT fold.
        const ext_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 88, .is_extern = true } });
        const ext_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = ext_sym, .b = sh2 } });
        const ld_ext = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ext_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // (d) Negative: out-of-range disp (32 MiB) MUST NOT fold.
        const big_off = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = uav_sym, .b = c_big } });
        const big_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = big_off, .b = sh2 } });
        const ld_big = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = big_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = z_nav, .b = ld_uav } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = ld_ext } });
        const s3 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s2, .b = ld_big } });
        _ = try f.addRet(gpa, bb0, &.{s3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer res.deinit(gpa);

        var saw_nav_disp4 = false;
        var saw_uav_disp16 = false;
        var sym_addr_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .sym_addr) sym_addr_count += 1;
            if (xop == .load_sib) {
                const m = res.mem_ops.items[vi.payload];
                if (m.nav_id == 77 and m.disp == 4) saw_nav_disp4 = true;
                if (m.uav_id == uav0 and m.disp == 16) saw_uav_disp16 = true;
                try testing.expect(m.nav_id != 88);
                try testing.expect(m.disp != 0x0200_0000);
            } else if (xop == .gp_alu_sib) {
                const m = res.gp_alu_mem_ops.items[vi.payload].mem;
                if (m.uav_id == uav0 and m.disp == 16) saw_uav_disp16 = true;
                try testing.expect(m.nav_id != 88);
                try testing.expect(m.disp != 0x0200_0000);
            }
        }
        try testing.expect(saw_nav_disp4);
        try testing.expect(saw_uav_disp16);
        try testing.expectEqual(@as(usize, 1), sym_addr_count); // only `ext_sym`!
    }

    // 2. Rank 5: fused `br_if_icmp_mem_imm` / `br_if_icmp_sib_imm` (positive: 1B SIB, swapped
    //    `zext(u8) <s 200` -> 1B `.ult`, `sext(i8) <s -5`; negative: `zext(u8) == 300`, intervening
    //    store, and static `.uav` SIB must keep `sym_uav` base reg!).
    {
        // 2a. Positive `scanLines` pattern: `data[i] == '\n'` -> `br_if_icmp_sib_imm`, zero `load_sib`.
        var f = Func.init("phase4c_rank5_scanlines", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = idx } });
        const ch = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const nl = try f.addIconst(gpa, bb0, .i8, '\n');
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = nl } });
        _ = try f.addBrIf(gpa, bb0, eq, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer res.deinit(gpa);

        var saw_sib_imm = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .load and xop != .load_sib);
            if (xop == .br_if_icmp_sib_imm) {
                saw_sib_imm = true;
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expectEqual(@as(i32, '\n'), c.imm32);
                try testing.expectEqual(ICmpCond.eq, c.icond);
            }
        }
        try testing.expect(saw_sib_imm);
    }

    {
        // 2b. Positive `zext(i8 -> i32) <s 200` -> narrows to 1B `.ult` (unsigned!), AND
        //     negative `zext(i8 -> i32) == 300` MUST NOT fuse/truncate!
        const cases = [_]struct { imm: u64, cond: ICmpCond, expect_fuse: bool, expect_cond: ICmpCond }{
            .{ .imm = 200, .cond = .slt, .expect_fuse = true, .expect_cond = .ult },
            .{ .imm = 300, .cond = .eq, .expect_fuse = false, .expect_cond = .eq },
            .{ .imm = 0xffff_ffff, .cond = .eq, .expect_fuse = false, .expect_cond = .eq },
        };
        for (cases) |tc| {
            var f = Func.init("phase4c_rank5_zext_guard", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const bb1 = try f.addBlock(gpa);
            const bb2 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr);
            const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const zx = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld } });
            const ci = try f.addIconst(gpa, bb0, .i32, tc.imm);
            const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.cond, .a = zx, .b = ci } });
            _ = try f.addBrIf(gpa, bb0, cmp, bb1, &.{}, bb2, &.{});
            const r1 = try f.addIconst(gpa, bb1, .i64, 1);
            _ = try f.addRet(gpa, bb1, &.{r1});
            const r0 = try f.addIconst(gpa, bb2, .i64, 0);
            _ = try f.addRet(gpa, bb2, &.{r0});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{});
            defer res.deinit(gpa);

            var fused = false;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .br_if_icmp_mem_imm) {
                    fused = true;
                    const c = res.cmp_ops.items[vi.payload];
                    try testing.expectEqual(@as(u8, 1), c.byte_size);
                    try testing.expectEqual(tc.expect_cond, c.icond);
                }
            }
            try testing.expectEqual(tc.expect_fuse, fused);
        }
    }

    {
        // 2c. Negative: intervening `store` MUST prevent `br_if_icmp_mem_imm`, and `.uav` SIB
        //     must materialize `sym_uav` (never relocate on trailing-imm `cmp`).
        var f = Func.init("phase4c_rank5_neg_store", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c0, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const nl = try f.addIconst(gpa, bb0, .i8, '\n');
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = nl } });
        _ = try f.addBrIf(gpa, bb0, eq, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .br_if_icmp_mem_imm and xop != .br_if_icmp_sib_imm);
        }

        // 2d. Negative: static `.uav` SIB load in `br_if_icmp_sib_imm` MUST materialize `sym_uav`
        //     (never fold `.uav` relocation into trailing-immediate `cmp $imm, [mem]`).
        var fu = Func.init("phase4c_rank5_neg_uav_reloc", .{ .ptr_bits = 64, .endian = .little });
        defer fu.deinit(gpa);
        try fu.addRetType(gpa, .i64);
        const uav0 = try fu.addUav(gpa, 1, 2);
        const ub0 = try fu.addBlock(gpa);
        const ub1 = try fu.addBlock(gpa);
        const ub2 = try fu.addBlock(gpa);
        const uidx = try fu.addBlockParam(gpa, ub0, .i64);
        const usym = try fu.appendInst(gpa, ub0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
        const up = try fu.appendInst(gpa, ub0, .ptr_add, .ptr, .{ .bin = .{ .a = usym, .b = uidx } });
        const uld = try fu.appendInst(gpa, ub0, .load, .i8, .{ .load = .{ .ptr = up, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const unl = try fu.addIconst(gpa, ub0, .i8, '\n');
        const ueq = try fu.appendInst(gpa, ub0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = uld, .b = unl } });
        _ = try fu.addBrIf(gpa, ub0, ueq, ub1, &.{}, ub2, &.{});
        const ur1 = try fu.addIconst(gpa, ub1, .i64, 1);
        _ = try fu.addRet(gpa, ub1, &.{ur1});
        const ur0 = try fu.addIconst(gpa, ub2, .i64, 0);
        _ = try fu.addRet(gpa, ub2, &.{ur0});

        var ucfg = try cfg_mod.Cfg.compute(gpa, &fu);
        defer ucfg.deinit(gpa);
        var ures = try select(gpa, &fu, &ucfg, .{ .allow_abs_sym_sib = true });
        defer ures.deinit(gpa);
        var saw_sym_uav = false;
        var saw_sib_imm = false;
        for (ures.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .sym_uav) saw_sym_uav = true;
            if (xop == .br_if_icmp_sib_imm) {
                saw_sib_imm = true;
                try testing.expectEqual(@as(u32, 2), vi.operands.len); // [base(sym_uav), index]!
            }
        }
        try testing.expect(saw_sym_uav);
        try testing.expect(saw_sib_imm);
    }

    // 3. Rank 6: IEEE-754 bit-exact FP min/max (`f32`/`f64`, AVX & SSE2, positive & negative guards).
    {
        for ([_]bool{ false, true }) |has_avx| {
            var f = Func.init("phase4c_rank6_fp_minmax", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, .f32);
            const bb0 = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, .f32);
            const b = try f.addBlockParam(gpa, bb0, .f32);
            const cm88 = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = @as(u32, @bitCast(@as(f32, -88.0))) });

            // `a > b ? a : b` -> `fp_max(src1=a, src2=b)`
            const c1 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = a, .b = b } });
            const m1 = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = c1, .t = a, .f = b } });
            // `m1 <= -88.0 ? -88.0 : m1` -> `fp_max(src1=-88.0, src2=m1)`
            const c2 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ole, .a = m1, .b = cm88 } });
            const m2 = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = c2, .t = cm88, .f = m1 } });
            // `m2 < b ? m2 : b` -> `fp_min(src1=m2, src2=b)`
            const c3 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = m2, .b = b } });
            const m3 = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = c3, .t = m2, .f = b } });
            _ = try f.addRet(gpa, bb0, &.{m3});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{ .has_avx = has_avx });
            defer res.deinit(gpa);

            var max_cnt: usize = 0;
            var min_cnt: usize = 0;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                try testing.expect(xop != .fcmp and xop != .select_fp);
                if (xop == .fp_max or xop == .fp_min) {
                    const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                    if (has_avx) {
                        try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                    } else {
                        try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
                    }
                    if (xop == .fp_max) max_cnt += 1 else min_cnt += 1;
                }
            }
            try testing.expectEqual(@as(usize, 2), max_cnt);
            try testing.expectEqual(@as(usize, 1), min_cnt);
        }

        // Negative: `.oge` with `+0.0` (or non-const) MUST NOT fuse into `fp_max` (breaks `-0.0` vs `+0.0`!).
        var fn_neg = Func.init("phase4c_rank6_neg_zero", .{ .ptr_bits = 64, .endian = .little });
        defer fn_neg.deinit(gpa);
        try fn_neg.addRetType(gpa, .f32);
        const bb0 = try fn_neg.addBlock(gpa);
        const x = try fn_neg.addBlockParam(gpa, bb0, .f32);
        const c0 = try fn_neg.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = 0 });
        const cmp = try fn_neg.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .oge, .a = x, .b = c0 } });
        const sel = try fn_neg.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = cmp, .t = x, .f = c0 } });
        _ = try fn_neg.addRet(gpa, bb0, &.{sel});

        var cfg = try cfg_mod.Cfg.compute(gpa, &fn_neg);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &fn_neg, &cfg, .{ .has_avx = true });
        defer res.deinit(gpa);
        var saw_sel_fp = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .fp_max and xop != .fp_min);
            if (xop == .select_fp) saw_sel_fp = true;
        }
        try testing.expect(saw_sel_fp);
    }

    // 4. Rank 7: coalescable `trunc` (`is_move`), `br_if_test_imm` (1B sign-bit & general mask),
    //    and BMI1 `bextr` (inside loop deduplicated ctrl vs negative outside loop).
    {
        // 4a. Coalescable `trunc` (`i16 -> i8` has `is_move = true`; `i64 -> i32` has `is_move = false`).
        var f = Func.init("phase4c_rank7_trunc_move", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x16 = try f.addBlockParam(gpa, bb0, .i16);
        const x64 = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const t8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = x16 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = t8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const t32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = x64 } });
        _ = try f.addRet(gpa, bb0, &.{t32});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_t8_move = false;
        var saw_t32_nonmove = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .trunc) {
                const c = res.cast_ops.items[vi.payload];
                if (c.dst_bytes == 1 and vi.flags.is_move) saw_t8_move = true;
                if (c.dst_bytes == 4 and !vi.flags.is_move) saw_t32_nonmove = true;
            }
        }
        try testing.expect(saw_t8_move);
        try testing.expect(saw_t32_nonmove);
    }

    {
        // 4b. `br_if_test_imm`: `(b & 0x80) == 0` -> `br_if_test_imm` (`is_sign_bit = true`, 0 `bit_and_imm`).
        var f = Func.init("phase4c_rank7_testb_sign", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const b = try f.addBlockParam(gpa, bb0, .i8);
        const c80 = try f.addIconst(gpa, bb0, .i8, 0x80);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = b, .b = c80 } });
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = masked, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, eq, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_test = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .bit_and_imm);
            if (xop == .br_if_test_imm) {
                saw_test = true;
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expect(c.is_sign_bit);
                try testing.expectEqual(ICmpCond.eq, c.icond);
            }
        }
        try testing.expect(saw_test);
    }

    {
        // 4c. BMI1 `bextr`: inside loop `(a >> 8) & 0xff` and `(b >> 8) & 0xff` emit 2 `bextr`
        //     sharing 1 hoisted/remat control `mov_imm(0x0808)`; outside loop emits 0 `bextr`.
        var f = Func.init("phase4c_rank7_bextr_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i32);
        const b0 = try f.addBlockParam(gpa, bb0, .i32);
        const n0 = try f.addBlockParam(gpa, bb0, .i32);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const cff = try f.addIconst(gpa, bb0, .i32, 0xff);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        // Outside-loop extract: should NOT emit `bextr`.
        const out_sh = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = a0, .b = c8 } });
        const out_m = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = out_sh, .b = cff } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{ out_m, b0, n0 });

        const pa = try f.addBlockParam(gpa, bb1, .i32);
        const pb = try f.addBlockParam(gpa, bb1, .i32);
        const pn = try f.addBlockParam(gpa, bb1, .i32);
        const sh_a = try f.appendInst(gpa, bb1, .shr_u, .i32, .{ .bin = .{ .a = pa, .b = c8 } });
        const ma = try f.appendInst(gpa, bb1, .bit_and, .i32, .{ .bin = .{ .a = sh_a, .b = cff } });
        const sh_b = try f.appendInst(gpa, bb1, .shr_u, .i32, .{ .bin = .{ .a = pb, .b = c8 } });
        const mb = try f.appendInst(gpa, bb1, .bit_and, .i32, .{ .bin = .{ .a = sh_b, .b = cff } });
        const next_a = try f.appendInst(gpa, bb1, .add, .i32, .{ .bin = .{ .a = ma, .b = mb } });
        const next_n = try f.appendInst(gpa, bb1, .sub, .i32, .{ .bin = .{ .a = pn, .b = c1 } });
        const keep = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = next_n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb1, keep, bb1, &.{ next_a, pb, next_n }, bb2, &.{next_a});

        const ret_v = try f.addBlockParam(gpa, bb2, .i32);
        _ = try f.addRet(gpa, bb2, &.{ret_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi = true, .has_bmi2 = true });
        defer res.deinit(gpa);

        var bextr_count: usize = 0;
        var ctrl_imm_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bextr) bextr_count += 1;
            if (xop == .mov_imm and res.imms64.items[vi.payload] == 0x0808) {
                ctrl_imm_count += 1;
                try testing.expect(vi.flags.is_hoistable and vi.flags.is_remat);
            }
        }
        try testing.expectEqual(@as(usize, 2), bextr_count);
        try testing.expectEqual(@as(usize, 1), ctrl_imm_count); // deduplicated across both `bextr`s in bb1!
    }
}

test "Phase 4C R1 Defect 3: sext narrow mem-imm br_if guards and 64-bit br_if_test_imm sign-extension boundaries" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. `sext(load i8 -> i32)` mem-imm compare-branch:
    //    - `<s -5` -> fuses to 1B `br_if_icmp_mem_imm` (`.slt`, `imm32 = -5`)
    //    - `<u 200` (unsigned predicate on `sext`) -> MUST NOT fuse!
    //    - `== -129` and `== 128` (out-of-range for signed i8) -> MUST NOT fuse!
    const sext_cases = [_]struct {
        imm: u64,
        cond: ICmpCond,
        expect_fuse: bool,
        expect_imm32: i32,
    }{
        .{ .imm = @as(u32, @bitCast(@as(i32, -5))), .cond = .slt, .expect_fuse = true, .expect_imm32 = -5 },
        .{ .imm = 200, .cond = .ult, .expect_fuse = false, .expect_imm32 = 0 },
        .{ .imm = @as(u32, @bitCast(@as(i32, -129))), .cond = .eq, .expect_fuse = false, .expect_imm32 = 0 },
        .{ .imm = 128, .cond = .eq, .expect_fuse = false, .expect_imm32 = 0 },
    };
    for (sext_cases) |tc| {
        var f = Func.init("phase4c_r1_sext_mem_imm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = ld } });
        const ci = try f.addIconst(gpa, bb0, .i32, tc.imm);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.cond, .a = sx, .b = ci } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var fused = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_icmp_mem_imm) {
                fused = true;
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expectEqual(tc.cond, c.icond);
                try testing.expectEqual(tc.expect_imm32, c.imm32);
            }
        }
        try testing.expectEqual(tc.expect_fuse, fused);
    }

    // 2. 64-bit `br_if_test_imm` sign-extension boundaries:
    //    - `0x0000_0000_8000_0000` -> narrows to `byte_size = 4` (`testl`), NOT 8B `testq` (which would sign-extend!)
    //    - `0xffff_ffff_8000_0000` -> `byte_size = 8`, `imm32 = -0x8000_0000` (`testq` imm32s)
    //    - `0x0000_0001_0000_0000` -> MUST NOT fuse to `br_if_test_imm` (cannot fit u32 or i32s!)
    //    - `0x8000_0000_0000_0000` -> `byte_size = 8`, `is_sign_bit = true` (`testq r, r; jns`)
    const test64_cases = [_]struct {
        mask: u64,
        expect_fuse: bool,
        expect_bs: u8,
        expect_sign_bit: bool,
        expect_imm32: i32,
    }{
        .{ .mask = 0x0000_0000_8000_0000, .expect_fuse = true, .expect_bs = 4, .expect_sign_bit = false, .expect_imm32 = @bitCast(@as(u32, 0x8000_0000)) },
        .{ .mask = 0xffff_ffff_8000_0000, .expect_fuse = true, .expect_bs = 8, .expect_sign_bit = false, .expect_imm32 = std.math.minInt(i32) },
        .{ .mask = 0x0000_0001_0000_0000, .expect_fuse = false, .expect_bs = 0, .expect_sign_bit = false, .expect_imm32 = 0 },
        .{ .mask = 0x8000_0000_0000_0000, .expect_fuse = true, .expect_bs = 8, .expect_sign_bit = true, .expect_imm32 = 0 },
    };
    for (test64_cases) |tc| {
        var f = Func.init("phase4c_r1_test64_bounds", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cm = try f.addIconst(gpa, bb0, .i64, tc.mask);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = cm } });
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, eq, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_test = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_test_imm) {
                saw_test = true;
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(tc.expect_bs, c.byte_size);
                try testing.expectEqual(tc.expect_sign_bit, c.is_sign_bit);
                try testing.expectEqual(tc.expect_imm32, c.imm32);
            }
        }
        try testing.expectEqual(tc.expect_fuse, saw_test);
    }
}

test "Phase 5 Rank 5.3A: vectorized inline constant-size memcpy (AVX2/SSE2) and volatile/large/dynamic negatives" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    for ([_]bool{ true, false }) |has_avx2| {
        for ([_]u64{ 16, 19, 32, 37, 48, 64 }) |len| {
            var f = Func.init("p5_rank53_const_memcpy", t64);
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const src = try f.addBlockParam(gpa, bb0, .ptr);
            const len_c = try f.addIconst(gpa, bb0, .i64, len);
            _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{
                .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len_c, .flags = ir.MemFlags.fromAlign(1) },
            });
            _ = try f.addRet(gpa, bb0, &.{});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var sel = try select(gpa, &f, &cfg, .{ .has_avx2 = has_avx2 });
            defer sel.deinit(gpa);

            var saw_rep = false;
            var load_bytes: u64 = 0;
            var store_bytes: u64 = 0;
            var load_32_count: u32 = 0;
            var load_16_count: u32 = 0;
            for (sel.vfunc.insts.items) |vinst| {
                const xop: X86Op = @fromBackingInt(@intCast(vinst.arch_op));
                if (xop == .rep_movsb) saw_rep = true;
                if (xop == .load or xop == .load_slot or xop == .load_sib) {
                    const m = sel.mem_ops.items[vinst.payload];
                    load_bytes += m.byte_size;
                    if (m.byte_size == 32) load_32_count += 1;
                    if (m.byte_size == 16) load_16_count += 1;
                }
                if (xop == .store or xop == .store_slot or xop == .store_sib) {
                    const m = sel.mem_ops.items[vinst.payload];
                    store_bytes += m.byte_size;
                }
            }
            try testing.expect(!saw_rep);
            try testing.expectEqual(len, load_bytes);
            try testing.expectEqual(len, store_bytes);
            if (len == 64) {
                if (has_avx2) {
                    try testing.expectEqual(@as(u32, 2), load_32_count);
                } else {
                    try testing.expectEqual(@as(u32, 4), load_16_count);
                }
            }
        }
    }

    // Negative guards: volatile / large (>256B) / dynamic-len `.memcpy` MUST stay `rep_movsb`.
    const NegKind = enum { volatile_mc, large_mc, dynamic_mc };
    inline for ([_]NegKind{ .volatile_mc, .large_mc, .dynamic_mc }) |nk| {
        var f = Func.init("p5_rank53_neg_mc", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dyn_len = try f.addBlockParam(gpa, bb0, .i64);
        const len_id = switch (nk) {
            .volatile_mc => try f.addIconst(gpa, bb0, .i64, 32),
            .large_mc => try f.addIconst(gpa, bb0, .i64, 300),
            .dynamic_mc => dyn_len,
        };
        _ = try f.addCall(gpa, bb0, .void, .nav, 99, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{
            .mem_op = .{
                .dst = dst,
                .src_or_byte = src,
                .len = len_id,
                .flags = .{ .align_log2 = 0, .is_volatile = (nk == .volatile_mc) },
            },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var sel = try select(gpa, &f, &cfg, .{ .has_avx2 = true });
        defer sel.deinit(gpa);
        var saw_rep = false;
        var saw_fast = false;
        var saw_call = false;
        for (sel.vfunc.insts.items) |vinst| {
            const xop: X86Op = @fromBackingInt(@intCast(vinst.arch_op));
            if (xop == .rep_movsb) saw_rep = true;
            if (xop == .rep_movsq_fast) saw_fast = true;
            if (xop == .call_memcpy) saw_call = true;
        }
        if (nk == .volatile_mc) {
            try testing.expect(saw_rep and !saw_call and !saw_fast);
        } else if (nk == .dynamic_mc) {
            // Wave I9: single dynamic non-volatile `.memcpy` uses GP-only `rep_movsq_fast`!
            try testing.expect(saw_fast and !saw_call and !saw_rep);
        } else {
            try testing.expect(saw_call and !saw_rep and !saw_fast);
            try testing.expect(sel.has_calls);
            try testing.expectEqual(.c_abi_only, sel.outgoing_calls);
        }
    }
}

test "isel: has_sse2=false compiles 16B memcpy and 64B memset strictly with GP ops" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 16-byte struct copy
    {
        var f = Func.init("gp_only_memcpy16", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, 16);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = true });
        defer res.deinit(gpa);

        for (res.vfunc.vregs.items) |vr| {
            try testing.expect(vr.class != .fp);
        }
        for (res.mem_ops.items) |mo| {
            try testing.expect(!mo.is_fp);
            try testing.expect(mo.byte_size <= 8);
        }
    }

    // 64-byte zero memset
    {
        var f = Func.init("gp_only_memset64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const byte = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 64);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = byte, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = true });
        defer res.deinit(gpa);

        for (res.vfunc.vregs.items) |vr| {
            try testing.expect(vr.class != .fp);
        }
        for (res.mem_ops.items) |mo| {
            try testing.expect(!mo.is_fp);
            try testing.expect(mo.byte_size <= 8);
        }
    }

    // Reachable float IR rejects cleanly when !has_sse2
    {
        var f = Func.init("gp_only_reject_f64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const s = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_sse2 = false }));
    }
}

test "Wave D2: x86_64 .memmove lowering (len=0, small const load-all-then-store-all, dynamic/large call_memmove)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. `len == 0`: complete no-op (zero loads, zero stores, zero call_memmove).
    {
        var f = Func.init("memmove_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx2 = true });
        defer res.deinit(gpa);
        try testing.expect(!res.has_calls);
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .load and op != .store and op != .load_slot and op != .store_slot);
        }
    }

    // 2. Small constant lengths (`1, 7, 12, 16, 24, 32`): ALL loads MUST precede ALL stores
    //    so overlapping forward (`dst > src`) and backward (`dst < src`) copies are 100% safe!
    for ([_]u64{ 1, 7, 12, 16, 24, 32 }) |n| {
        var f = Func.init("memmove_small", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, n);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx2 = true });
        defer res.deinit(gpa);
        try testing.expect(!res.has_calls);

        var load_count: usize = 0;
        var store_count: usize = 0;
        var saw_store = false;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            switch (op) {
                .load, .load_slot, .load_sib => {
                    // Overlap safety invariant: NEVER load after any store has started!
                    try testing.expect(!saw_store);
                    load_count += 1;
                },
                .store, .store_slot, .store_sib => {
                    saw_store = true;
                    store_count += 1;
                },
                else => {},
            }
        }
        try testing.expect(load_count >= 1);
        try testing.expectEqual(load_count, store_count);
    }

    // 3. Dynamic length and large constant length (`64`) lower to C ABI `call_memmove`
    //    with `has_calls = true`, `outgoing_calls = .c_abi_only`, and SysV `rdi/rsi/rdx`
    //    (or Win64 `rcx/rdx/r8` + `min_call_stack_bytes >= 32` when `needs_stack_probe`).
    for ([_]bool{ false, true }) |is_dyn| {
        var f = Func.init("memmove_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = if (is_dyn)
            try f.addBlockParam(gpa, bb0, .i64)
        else
            try f.addIconst(gpa, bb0, .i64, 64);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        try testing.expect(res.has_calls);
        try testing.expectEqual(frame_layout.OutgoingCalls.c_abi_only, res.outgoing_calls);
        var saw_call = false;
        for (res.vfunc.insts.items, 0..) |vi, ii| {
            if (vi.flags.is_call) {
                saw_call = true;
                const ops = res.vfunc.instOperands(mach.VInstId.fromIndex(@intCast(ii)));
                try testing.expectEqual(@as(usize, 3), ops.len);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rdi }, ops[0].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rsi }, ops[1].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rdx }, ops[2].constraint);
            }
        }
        try testing.expect(saw_call);
    }

    // 4. Win64/UEFI dynamic `.memmove` (`c_abi_is_win64 = true` even when `needs_stack_probe = false`,
    //    or `func.abi_cc == .win64`): uses `rcx/rdx/r8` + `min_call_stack_bytes >= 32`.
    //    Volatile small `.memmove` (`len == 8`, `is_volatile = true`) MUST NOT inline -> emits `call_memmove`.
    //    Atomic `.memmove` and `any_error_tracing` non-inlined `.memmove` MUST fail closed (`error.Unsupported`).
    //    `-sse2` small `.memmove` (`len == 24`) uses strictly GP loads before GP stores (zero FP vregs).
    for ([_]struct { win64_opt: bool, fn_cc: ir.AbiCc }{
        .{ .win64_opt = true, .fn_cc = .auto }, // x86_64-uefi (`needs_stack_probe = false`)
        .{ .win64_opt = false, .fn_cc = .win64 }, // `.win64` function without `needs_stack_probe`
    }) |tc| {
        var f = Func.init("memmove_win64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = tc.fn_cc;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, 8);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{ .is_volatile = true } },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .c_abi_is_win64 = tc.win64_opt });
        defer res.deinit(gpa);
        try testing.expect(res.has_calls);
        try testing.expect(res.min_call_stack_bytes >= 32);
        var saw_win64_call = false;
        for (res.vfunc.insts.items, 0..) |vi, ii| {
            if (vi.flags.is_call) {
                saw_win64_call = true;
                const ops = res.vfunc.instOperands(mach.VInstId.fromIndex(@intCast(ii)));
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rcx }, ops[0].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.rdx }, ops[1].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = xtarget.gp.r8 }, ops[2].constraint);
            }
        }
        try testing.expect(saw_win64_call);
    }
    // Fail-closed guards: atomic `.memmove` and `any_error_tracing` non-inlined `.memmove`.
    {
        var f_atomic = Func.init("memmove_atomic_reject", .{ .ptr_bits = 64, .endian = .little });
        defer f_atomic.deinit(gpa);
        const bb0 = try f_atomic.addBlock(gpa);
        const dst = try f_atomic.addBlockParam(gpa, bb0, .ptr);
        const src = try f_atomic.addBlockParam(gpa, bb0, .ptr);
        const len = try f_atomic.addIconst(gpa, bb0, .i64, 8);
        _ = try f_atomic.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{ .is_atomic = true } },
        });
        _ = try f_atomic.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f_atomic);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f_atomic, &cfg, .{}));
    }
    {
        var f_et = Func.init("memmove_err_trace_reject", .{ .ptr_bits = 64, .endian = .little });
        defer f_et.deinit(gpa);
        const bb0 = try f_et.addBlock(gpa);
        const dst = try f_et.addBlockParam(gpa, bb0, .ptr);
        const src = try f_et.addBlockParam(gpa, bb0, .ptr);
        const len = try f_et.addBlockParam(gpa, bb0, .i64);
        _ = try f_et.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f_et.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f_et);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f_et, &cfg, .{ .any_error_tracing = true }));
    }
    {
        var f = Func.init("memmove_gp_only_24", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addIconst(gpa, bb0, .i64, 24);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = true });
        defer res.deinit(gpa);
        try testing.expect(!res.has_calls);
        for (res.vfunc.vregs.items) |vr| try testing.expect(vr.class != .fp);
        var saw_store = false;
        var loads: usize = 0;
        var stores: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .load) {
                try testing.expect(!saw_store);
                loads += 1;
            } else if (op == .store) {
                saw_store = true;
                stores += 1;
            }
        }
        try testing.expectEqual(@as(usize, 3), loads);
        try testing.expectEqual(@as(usize, 3), stores);
    }
}

test "Wave D5.3: zext(trunc(clz/ctz/popcnt)) marks zero-extended narrow source" {
    const testing = std.testing;
    const gpa = testing.allocator;

    for ([_]ir.Opcode{ .clz, .ctz, .popcnt }) |bit_op| {
        var f = Func.init("bitcnt_zext", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const cnt = try f.appendInst(gpa, bb0, bit_op, .i32, .{ .un = .{ .a = x } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = cnt } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_lzcnt = true, .has_bmi = true, .has_popcnt = true });
        defer res.deinit(gpa);

        var saw_elidable_zext = false;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .zext) {
                const c = res.cast_ops.items[vi.payload];
                try testing.expect(vi.flags.is_move);
                try testing.expect(c.src_zero_ext_narrow);
                saw_elidable_zext = true;
            }
        }
        try testing.expect(saw_elidable_zext);
    }

    // Negative guard: `zext(trunc(add(i32)))` MUST NOT mark `src_zero_ext_narrow` (upper bits can be non-zero)!
    {
        var f = Func.init("add_trunc_zext_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = a, .b = b } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = sum } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_zext = false;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .zext) {
                const c = res.cast_ops.items[vi.payload];
                try testing.expect(!c.src_zero_ext_narrow);
                try testing.expect(!vi.flags.is_move);
                saw_zext = true;
            }
        }
        try testing.expect(saw_zext);
    }
}

test "Wave F3: sibling tail-call elimination through bare jmp shared_ret_bb" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Void SysV call followed by `jmp shared_ret_bb` (`MemoryContextReset` shape) -> `tail_call_nav`!
    {
        var f = Func.init("tail_call_jmp_void", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const ctx_ptr = try f.addBlockParam(gpa, bb_entry, .ptr);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_ret, &.{});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        _ = try f.addCall(gpa, bb_call, .void, .nav, 42, sysv_cc, &.{ctx_ptr});
        _ = try f.addJmp(gpa, bb_call, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_calls: usize = 0;
        var norm_calls: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_nav) tail_calls += 1;
            if (op == .call_nav) norm_calls += 1;
        }
        try testing.expectEqual(@as(usize, 1), tail_calls);
        try testing.expectEqual(@as(usize, 0), norm_calls);
        try testing.expect(!res.has_calls);
    }

    // 2. Non-void SysV call returning `r` followed by `jmp shared_ret_bb(r)` where `shared_ret_bb(p0): ret p0` -> `tail_call_nav`!
    {
        var f = Func.init("tail_call_jmp_val", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const arg = try f.addBlockParam(gpa, bb_entry, .i64);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        const zero = try f.addIconst(gpa, bb_entry, .i64, 0);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_ret, &.{zero});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const r = try f.addCall(gpa, bb_call, .i64, .nav, 43, sysv_cc, &.{arg});
        _ = try f.addJmp(gpa, bb_call, bb_ret, &.{r});
        const p0 = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{p0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_calls: usize = 0;
        var norm_calls: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_nav) tail_calls += 1;
            if (op == .call_nav) norm_calls += 1;
        }
        try testing.expectEqual(@as(usize, 1), tail_calls);
        try testing.expectEqual(@as(usize, 0), norm_calls);
        try testing.expect(!res.has_calls);
    }

    // 3. Negative: `jmp merge_bb(r)` where `merge_bb` computes `add(p0, 1); ret` MUST NOT tail-call!
    {
        var f = Func.init("tail_call_jmp_neg_nonempty", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const arg = try f.addBlockParam(gpa, bb_entry, .i64);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        const one = try f.addIconst(gpa, bb_entry, .i64, 1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_merge, &.{arg});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const r = try f.addCall(gpa, bb_call, .i64, .nav, 44, sysv_cc, &.{arg});
        _ = try f.addJmp(gpa, bb_call, bb_merge, &.{r});
        const p0 = try f.addBlockParam(gpa, bb_merge, .i64);
        const inc = try f.appendInst(gpa, bb_merge, .add, .i64, .{ .bin = .{ .a = p0, .b = one } });
        _ = try f.addRet(gpa, bb_merge, &.{inc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_calls: usize = 0;
        var norm_calls: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_nav) tail_calls += 1;
            if (op == .call_nav) norm_calls += 1;
        }
        try testing.expectEqual(@as(usize, 0), tail_calls);
        try testing.expectEqual(@as(usize, 1), norm_calls);
        try testing.expect(res.has_calls);
    }

    // 4. Negative: `jmp shared_ret_bb(arg)` where `args[0] != call_id` MUST NOT tail-call!
    {
        var f = Func.init("tail_call_jmp_neg_wrong_val", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const arg = try f.addBlockParam(gpa, bb_entry, .i64);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_ret, &.{arg});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        _ = try f.addCall(gpa, bb_call, .i64, .nav, 45, sysv_cc, &.{arg});
        _ = try f.addJmp(gpa, bb_call, bb_ret, &.{arg});
        const p0 = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{p0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_calls: usize = 0;
        var norm_calls: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_nav) tail_calls += 1;
            if (op == .call_nav) norm_calls += 1;
        }
        try testing.expectEqual(@as(usize, 0), tail_calls);
        try testing.expectEqual(@as(usize, 1), norm_calls);
    }

    // 5. Indirect void SysV call followed by `jmp shared_ret_bb` -> `tail_call_indirect`!
    {
        var f = Func.init("tail_call_indirect_jmp_void", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb_entry = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const fn_ptr = try f.addBlockParam(gpa, bb_entry, .ptr);
        const ctx_ptr = try f.addBlockParam(gpa, bb_entry, .ptr);
        const flag = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, flag, bb_call, &.{}, bb_ret, &.{});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const args_range = try f.addInstList(gpa, &.{ fn_ptr, ctx_ptr });
        _ = try f.appendInst(gpa, bb_call, .call_indirect, .void, .{ .call = .{
            .sym_kind = .nav,
            .sym_id = 0,
            .args = args_range,
            .cc = sysv_cc,
        } });
        _ = try f.addJmp(gpa, bb_call, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var tail_indirect: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .tail_call_indirect) tail_indirect += 1;
            try testing.expect(op != .call_indirect);
        }
        try testing.expectEqual(@as(usize, 1), tail_indirect);
    }
}

test "Wave F4.2: br_if(load.i1) -> cmpb $0, [mem] and br_if(trunc(load, i1)) -> testb $1, [mem]" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Positive (`MemoryContextReset` `if (!context->isReset)`): `br_if(load.i1 [ptr + 4])` -> `br_if_icmp_mem_imm(.ne, 0)`.
    {
        var f = Func.init("br_if_load_i1", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{ .ptr = p, .off = 4, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_fused = false;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .load and op != .br_if);
            if (op == .br_if_icmp_mem_imm) {
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(ir.ICmpCond.ne, c.icond);
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expectEqual(@as(i32, 4), c.disp);
                try testing.expectEqual(@as(i32, 0), c.imm32);
                saw_fused = true;
            }
        }
        try testing.expect(saw_fused);
    }

    // 2. Positive: `br_if(trunc(load.i8 [ptr + 4], .i1))` -> `br_if_test_mem_imm(.ne, 1)` (`testb $1, [ptr+4]`).
    {
        var f = Func.init("br_if_trunc_load_i8", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 4, .flags = .{} } });
        const cond = try f.appendInst(gpa, bb0, .trunc, .i1, .{ .un = .{ .a = ld } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_fused = false;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .load and op != .trunc and op != .br_if);
            if (op == .br_if_test_mem_imm) {
                const c = res.cmp_ops.items[vi.payload];
                try testing.expectEqual(ir.ICmpCond.ne, c.icond);
                try testing.expectEqual(@as(u8, 1), c.byte_size);
                try testing.expectEqual(@as(i32, 4), c.disp);
                try testing.expectEqual(@as(i32, 1), c.imm32);
                saw_fused = true;
            }
        }
        try testing.expect(saw_fused);
    }

    // 3. Negative: intervening `store` between `load.i1` and `br_if` MUST NOT fuse!
    {
        var f = Func.init("br_if_load_i1_barrier_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{ .ptr = p, .off = 4, .flags = .{} } });
        const z8 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = z8, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .br_if_icmp_mem_imm and op != .br_if_test_mem_imm);
        }
    }

    // 4. Negative: volatile `load.i1` MUST NOT fuse!
    {
        var f = Func.init("br_if_load_i1_volatile_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{
            .ptr = p,
            .off = 4,
            .flags = .{ .is_volatile = true },
        } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        const c1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{c1});
        const c0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .br_if_icmp_mem_imm and op != .br_if_test_mem_imm);
        }
    }

    // 5. Negative: multi-use `load.i1` (also returned) MUST NOT fuse!
    {
        var f = Func.init("br_if_load_i1_multiuse_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{ .ptr = p, .off = 4, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{cond});
        const c0 = try f.addIconst(gpa, bb_f, .i1, 0);
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .br_if_icmp_mem_imm and op != .br_if_test_mem_imm);
        }
    }
}

test "Wave H1: lea_sib folds ptr_add/add with shl(idx, 1..3) and drops dead shl" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = Func.init("h1_lea_sib", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .ptr);
    const bb0 = try f.addBlock(gpa);
    const base = try f.addBlockParam(gpa, bb0, .ptr);
    const idx = try f.addBlockParam(gpa, bb0, .i64);
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);
    const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
    const pa = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh } });
    _ = try f.addRet(gpa, bb0, &.{pa});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var res = try select(gpa, &f, &cfg, .{});
    defer res.deinit(gpa);

    var n_lea_sib: usize = 0;
    var n_shl: usize = 0;
    for (res.vfunc.insts.items) |vi| {
        const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (op == .lea_sib) n_lea_sib += 1;
        if (op == .shl_imm or op == .shl_cl or op == .shlx) n_shl += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_lea_sib);
    try testing.expectEqual(@as(usize, 0), n_shl);
}

test "Wave H1 Neon R1: commutative add(shl, base) and peeling add(1, single_use_load)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Neon R1 #1 (CRITICAL): commutative `add.i64(shl(idx, 3), base)` with single-use `shl`
    //    on `bin.a` must NOT panic calling `vregOf` on the dead `shl`.
    {
        var f = Func.init("h1_neon_r1_comm_lea_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .i64);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sh, .b = base } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_lea_sib: usize = 0;
        var n_shl: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .lea_sib) n_lea_sib += 1;
            if (op == .shl_imm or op == .shl_cl or op == .shlx) n_shl += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_lea_sib);
        try testing.expectEqual(@as(usize, 0), n_shl);
    }

    // 2. Neon R1 #3 (HIGH): `add.i64(1, single_use_load)` inside `shl(..., 3)` + `ptr_add`
    //    must NOT crash via `fused_gp_alu_load`.
    {
        var f = Func.init("h1_neon_r1_peel_fused_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const d = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = c1, .b = ld } });
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = d, .b = c3 } });
        const pa = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh } });
        _ = try f.addRet(gpa, bb0, &.{pa});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_lea_sib: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .lea_sib) n_lea_sib += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_lea_sib);
    }
}

test "Wave H2-1: zext/trunc upper-32 zero elision and mul {3,5,9}*2^k strength reduction" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. `and(x, 0xf)` -> `trunc(i32)` -> `zext(i64)`: BOTH `trunc` and `zext` MUST have
    //    `src_zero_ext_32 = true` and `is_move = true` so zero `mov eax, eax` are emitted!
    {
        var f = Func.init("h2_zext_trunc_and", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const mask = try f.addIconst(gpa, bb0, .i64, 0xf);
        const a = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mask } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = a } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_trunc = false;
        var saw_zext = false;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .trunc) {
                saw_trunc = true;
                try testing.expect(res.cast_ops.items[vi.payload].src_zero_ext_32);
                try testing.expect(vi.flags.is_move);
            } else if (op == .zext) {
                saw_zext = true;
                try testing.expect(res.cast_ops.items[vi.payload].src_zero_ext_32);
                try testing.expect(vi.flags.is_move);
            }
        }
        try testing.expect(saw_trunc and saw_zext);
    }

    // 2. NEGATIVE soundness: `param.i64` -> `trunc(i32)` MUST NOT set `src_zero_ext_32 = true`
    //    (upper 32 bits are unknown!), while the subsequent `zext(i32 -> i64)` IS guaranteed zero-ext!
    {
        var f = Func.init("h2_trunc_param_unsound_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = x } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .trunc) {
                try testing.expect(!res.cast_ops.items[vi.payload].src_zero_ext_32);
            } else if (op == .zext) {
                try testing.expect(res.cast_ops.items[vi.payload].src_zero_ext_32);
            }
        }
    }

    // 3. `mul(x, 0x48)` (72 = 9 * 8) lowers to `lea_scale(x, 8)` + `shl_imm(..., 3)`, zero `imul_imm`!
    {
        var f = Func.init("h2_mul_72_strength", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c72 = try f.addIconst(gpa, bb0, .i64, 0x48);
        const m = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = x, .b = c72 } });
        _ = try f.addRet(gpa, bb0, &.{m});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_lea_scale: usize = 0;
        var n_shl: usize = 0;
        var n_imul: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .lea_scale) n_lea_scale += 1;
            if (op == .shl_imm) n_shl += 1;
            if (op == .imul_imm or op == .imul) n_imul += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_lea_scale);
        try testing.expectEqual(@as(usize, 1), n_shl);
        try testing.expectEqual(@as(usize, 0), n_imul);
    }

    // 4. `br_if(icmp(load, imm))`: single-use load folds into `br_if_icmp_mem_imm`,
    //    multi-use load MUST NOT fold (no double-load / reload tearing!).
    {
        var f1 = Func.init("h2_br_if_single_use_load", .{ .ptr_bits = 64, .endian = .little });
        defer f1.deinit(gpa);
        try f1.addRetType(gpa, .i32);
        const bb0 = try f1.addBlock(gpa);
        const bb1 = try f1.addBlock(gpa);
        const bb2 = try f1.addBlock(gpa);
        const p = try f1.addBlockParam(gpa, bb0, .ptr);
        const ld = try f1.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const c5 = try f1.addIconst(gpa, bb0, .i32, 5);
        const c0 = try f1.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f1.addIconst(gpa, bb0, .i32, 1);
        const cmp = try f1.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = c5 } });
        _ = try f1.addBrIf(gpa, bb0, cmp, bb1, &.{}, bb2, &.{});
        _ = try f1.addRet(gpa, bb1, &.{c1});
        _ = try f1.addRet(gpa, bb2, &.{c0});

        var cfg1 = try cfg_mod.Cfg.compute(gpa, &f1);
        defer cfg1.deinit(gpa);
        var res1 = try select(gpa, &f1, &cfg1, .{});
        defer res1.deinit(gpa);
        var saw_mem_cmp = false;
        for (res1.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .br_if_icmp_mem_imm) saw_mem_cmp = true;
        }
        try testing.expect(saw_mem_cmp);

        var f2 = Func.init("h2_br_if_multi_use_load", .{ .ptr_bits = 64, .endian = .little });
        defer f2.deinit(gpa);
        try f2.addRetType(gpa, .i32);
        const b0 = try f2.addBlock(gpa);
        const b1 = try f2.addBlock(gpa);
        const b2 = try f2.addBlock(gpa);
        const p2 = try f2.addBlockParam(gpa, b0, .ptr);
        const ld2 = try f2.appendInst(gpa, b0, .load, .i32, .{ .load = .{ .ptr = p2, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const k5 = try f2.addIconst(gpa, b0, .i32, 5);
        const cmp2 = try f2.appendInst(gpa, b0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld2, .b = k5 } });
        _ = try f2.addBrIf(gpa, b0, cmp2, b1, &.{}, b2, &.{});
        _ = try f2.addRet(gpa, b1, &.{ld2});
        _ = try f2.addRet(gpa, b2, &.{k5});

        var cfg2 = try cfg_mod.Cfg.compute(gpa, &f2);
        defer cfg2.deinit(gpa);
        var res2 = try select(gpa, &f2, &cfg2, .{});
        defer res2.deinit(gpa);
        for (res2.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(op != .br_if_icmp_mem_imm and op != .br_if_test_mem_imm);
        }
    }
}

test "Wave H2-4: wide zero memset uses rep_stosq (GP-only even without SSE2)" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Constant-length 1746-byte zero memset (`PageRepairFragmentation` size) lowers to
    //    `rep_stosq_const`, NOT `rep_stosb`, with ZERO XMM/YMM instructions even when `!has_sse2`!
    {
        var f = Func.init("h2_memset_1746_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addIconst(gpa, bb0, .i64, 1746);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = false });
        defer res.deinit(gpa);

        var n_stosq: usize = 0;
        var n_stosb: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .rep_stosq_const) n_stosq += 1;
            if (op == .rep_stosb) n_stosb += 1;
            try testing.expect(op != .vzero);
        }
        try testing.expectEqual(@as(usize, 1), n_stosq);
        try testing.expectEqual(@as(usize, 0), n_stosb);
    }

    // 2. Variable-length zero memset (`palloc0`) lowers to `rep_stosq_zero` (GP-only)!
    {
        var f = Func.init("h2_memset_var_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = false });
        defer res.deinit(gpa);

        var n_stosq_var: usize = 0;
        var n_stosb: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .rep_stosq_zero) n_stosq_var += 1;
            if (op == .rep_stosb) n_stosb += 1;
            try testing.expect(op != .vzero);
        }
        try testing.expectEqual(@as(usize, 1), n_stosq_var);
        try testing.expectEqual(@as(usize, 0), n_stosb);
    }

    // 3. NEGATIVE soundness: non-zero byte `memset(dst, 0xaa, 1746)` stays `rep_stosb` under
    //    `-sse2`, and lowers to `call_memset` under hosted `has_sse2 = true`.
    {
        var f = Func.init("h2_memset_nonzero_byte", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const b = try f.addIconst(gpa, bb0, .i8, 0xaa);
        const len = try f.addIconst(gpa, bb0, .i64, 1746);
        _ = try f.addCall(gpa, bb0, .void, .nav, 99, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = b,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_nosse = try select(gpa, &f, &cfg, .{ .has_sse2 = false });
        defer res_nosse.deinit(gpa);
        var n_stosb: usize = 0;
        for (res_nosse.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .rep_stosb) n_stosb += 1;
            try testing.expect(op != .rep_stosq_const and op != .rep_stosq_zero and op != .call_memset);
        }
        try testing.expectEqual(@as(usize, 1), n_stosb);

        var res_sse = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res_sse.deinit(gpa);
        var n_call_memset: usize = 0;
        for (res_sse.vfunc.insts.items) |vi| {
            const op: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (op == .call_memset) n_call_memset += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_call_memset);
    }
}

test "Wave H3c: call_memcpy/call_memset guards, movbe load/store, bt imm/reg, and bzhi" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `call_memcpy` & `call_memset` positive (SysV + Win64) and negative guards
    //    (`has_sse2=false`, `any_error_tracing`, `is_volatile`, and self-recursion names).
    for ([_]bool{ false, true }) |is_win64| {
        var f = Func.init("h3c_call_mem_helpers", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const byte = try f.addBlockParam(gpa, bb0, .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        // Existing call marks `func_has_calls = true`, enabling `call_memcpy` (for >256B const)
        // and `call_memset` (for non-zero dynamic), while dynamic zero `memset` stays `rep_stosq_zero`
        // and single dynamic `memcpy` uses fast inline `rep_movsq_fast` (Wave I9)!
        const len512 = try f.addIconst(gpa, bb0, .i64, 512);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len512,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = byte,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .c_abi_is_win64 = is_win64 });
        defer res.deinit(gpa);
        try testing.expect(res.has_calls);
        try testing.expectEqual(.c_abi_only, res.outgoing_calls);
        if (is_win64) {
            try testing.expect(res.min_call_stack_bytes >= 32);
        }
        var n_cpy: usize = 0;
        var n_set: usize = 0;
        var n_stosq_z: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .call_memcpy) {
                n_cpy += 1;
                try testing.expect(vi.flags.is_call);
            } else if (xop == .call_memset) {
                n_set += 1;
                try testing.expect(vi.flags.is_call);
                try testing.expectEqual(@as(u32, @intFromBool(is_win64)), vi.payload);
            } else if (xop == .rep_stosq_zero) {
                n_stosq_z += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), n_cpy);
        try testing.expectEqual(@as(usize, 1), n_set);
        try testing.expectEqual(@as(usize, 1), n_stosq_z);
    }

    // Leaf function with dynamic memcpy/memset MUST stay leaf (zero `call_memcpy`/`call_memset`).
    {
        var f = Func.init("h3c_leaf_stays_leaf", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const byte = try f.addBlockParam(gpa, bb0, .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = byte, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        try testing.expect(!res.has_calls);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memcpy and xop != .call_memset);
        }
    }

    const neg_names = [_][]const u8{
        "compiler_rt.memcpy",
        "memcpySmall",
        "memcpyFast",
        "compiler_rt.memset",
        "compiler_rt.fastMemset__anon_99",
        "compiler_rt.smallMemset",
        "compiler_rt.shortMemset",
        "compiler_rt.memsetSmallPowerOf2__anon_7",
    };
    for (neg_names) |name| {
        const is_cpy = std.mem.indexOf(u8, name, "memcpy") != null;
        var f = Func.init(name, t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src_or_b = try f.addBlockParam(gpa, bb0, if (is_cpy) .ptr else .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, if (is_cpy) .memcpy else .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src_or_b,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (is_cpy) {
                try testing.expect(xop != .call_memcpy);
            } else {
                try testing.expect(xop != .call_memset);
            }
        }
    }

    // `any_error_tracing = true` suppresses `call_memcpy` and `call_memset`.
    {
        var f = Func.init("h3c_err_trace_mem", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = z, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .any_error_tracing = true });
        defer res.deinit(gpa);
        var n_movsq_fast: usize = 0;
        var n_stosq_z: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memcpy and xop != .call_memset);
            if (xop == .rep_movsq_fast) n_movsq_fast += 1;
            if (xop == .rep_stosq_zero) n_stosq_z += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_movsq_fast);
        try testing.expectEqual(@as(usize, 1), n_stosq_z);
    }

    // 2. `movbe_load` & `movbe_store` for i16/i32/i64 (and fallback when `has_movbe = false`,
    //    plus `store(dst, bswap(load(src)))` MUST NOT double-fuse / drop the load).
    for ([_]ir.ScalarType{ .i16, .i32, .i64 }) |ty| {
        var f = Func.init("h3c_movbe_ld_st", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, ty);
        const bb0 = try f.addBlock(gpa);
        const src_p = try f.addBlockParam(gpa, bb0, .ptr);
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, ty);
        const ld = try f.appendInst(gpa, bb0, .load, ty, .{ .load = .{ .ptr = src_p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const bs_ld = try f.appendInst(gpa, bb0, .bswap, ty, .{ .un = .{ .a = ld } });
        const bs_val = try f.appendInst(gpa, bb0, .bswap, ty, .{ .un = .{ .a = val } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst_p, .off = 0, .val = bs_val, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{bs_ld});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_be = try select(gpa, &f, &cfg, .{ .has_movbe = true });
        defer res_be.deinit(gpa);
        var n_be_ld: usize = 0;
        var n_be_st: usize = 0;
        for (res_be.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .movbe_load) n_be_ld += 1;
            if (xop == .movbe_store) n_be_st += 1;
            if (ty != .i16) {
                try testing.expect(xop != .bswap and xop != .load and xop != .store);
            }
        }
        try testing.expectEqual(@as(usize, if (ty == .i16) 0 else 1), n_be_ld);
        try testing.expectEqual(@as(usize, 1), n_be_st);

        var res_no_be = try select(gpa, &f, &cfg, .{ .has_movbe = false });
        defer res_no_be.deinit(gpa);
        var n_bswap: usize = 0;
        for (res_no_be.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .movbe_load and xop != .movbe_store);
            if (xop == .bswap) n_bswap += 1;
        }
        try testing.expectEqual(@as(usize, 2), n_bswap);
    }

    // `store(dst, bswap(load(src)))` emits `movbe_load` + plain `store` (no dropped load!).
    {
        var f = Func.init("h3c_movbe_ld_into_st", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const src_p = try f.addBlockParam(gpa, bb0, .ptr);
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = src_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const bs = try f.appendInst(gpa, bb0, .bswap, .i32, .{ .un = .{ .a = ld } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst_p, .off = 0, .val = bs, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_movbe = true });
        defer res.deinit(gpa);
        var n_be_ld: usize = 0;
        var n_st: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .movbe_load) n_be_ld += 1;
            if (xop == .store) n_st += 1;
            try testing.expect(xop != .movbe_store);
        }
        try testing.expectEqual(@as(usize, 1), n_be_ld);
        try testing.expectEqual(@as(usize, 1), n_st);
    }

    // Intervening store & volatile flag block `movbe_load` fusion.
    {
        var f = Func.init("h3c_movbe_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.addBlockParam(gpa, bb0, .i32);
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .off = 0, .val = v, .flags = ir.MemFlags.fromAlign(4) } });
        const bs = try f.appendInst(gpa, bb0, .bswap, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{bs});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_movbe = true });
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .movbe_load);
        }
    }

    // 3. `br_if_bt_imm` (bits 32, 35, 62 -> `br_if_bt_imm`; bit 63 stays `br_if_test_imm` sign-bit).
    for ([_]u6{ 32, 35, 62, 63 }) |bit| {
        var f = Func.init("h3c_bt_imm", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const mask = try f.addIconst(gpa, bb0, .i64, @as(u64, 1) << bit);
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mask } });
        const ne = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m, .b = zero } });
        _ = try f.addBrIf(gpa, bb0, ne, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var saw_bt_imm = false;
        var saw_test_sign = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_bt_imm) {
                saw_bt_imm = true;
                try testing.expectEqual(@as(i32, bit), res.cmp_ops.items[vi.payload].imm32);
            } else if (xop == .br_if_test_imm and res.cmp_ops.items[vi.payload].is_sign_bit) {
                saw_test_sign = true;
            }
        }
        if (bit < 63) {
            try testing.expect(saw_bt_imm);
        } else {
            try testing.expect(saw_test_sign);
        }
    }

    // 4. `br_if_bt_reg` (both `and(x, shl(1, k))` and `and(shr_u(x, k), 1)` on i32/i64).
    for ([_]ir.ScalarType{ .i32, .i64 }) |ty| {
        for ([_]bool{ false, true }) |use_shr| {
            var f = Func.init("h3c_bt_reg", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const bb1 = try f.addBlock(gpa);
            const bb2 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, ty);
            const k = try f.addBlockParam(gpa, bb0, ty);
            const one = try f.addIconst(gpa, bb0, ty, 1);
            const zero = try f.addIconst(gpa, bb0, ty, 0);
            const m = if (use_shr) blk: {
                const sh = try f.appendInst(gpa, bb0, .shr_u, ty, .{ .bin = .{ .a = x, .b = k } });
                break :blk try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = sh, .b = one } });
            } else blk: {
                const sh = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = one, .b = k } });
                break :blk try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = x, .b = sh } });
            };
            const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = if (use_shr) .eq else .ne, .a = m, .b = zero } });
            _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
            const r1 = try f.addIconst(gpa, bb1, .i64, 1);
            _ = try f.addRet(gpa, bb1, &.{r1});
            const r0 = try f.addIconst(gpa, bb2, .i64, 0);
            _ = try f.addRet(gpa, bb2, &.{r0});
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{});
            defer res.deinit(gpa);
            var saw_bt_reg = false;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .br_if_bt_reg) {
                    saw_bt_reg = true;
                    try testing.expectEqual(@as(u8, if (ty == .i32) 4 else 8), res.cmp_ops.items[vi.payload].byte_size);
                }
                try testing.expect(xop != .shl_cl and xop != .shr_cl and xop != .bit_and);
            }
            try testing.expect(saw_bt_reg);
        }
    }

    // 5. BMI2 `bzhi` on i32/i64: requires static `< width` proof (`isKnownBelowWidth`).
    //    Unconstrained `n` and `n & width` MUST NOT emit `bzhi`, while `n & (width - 1)`,
    //    `zext(b_i1)`, and `shr_u(_, bits - log2(width))` MUST emit `bzhi`!
    for ([_]ir.ScalarType{ .i32, .i64 }) |ty| {
        const width_mask: u64 = if (ty == .i32) 31 else 63;
        const bad_mask: u64 = if (ty == .i32) 32 else 64;
        for ([_]bool{ false, true }) |use_add_neg1| {
            // Positive: masked `n & (width - 1)`.
            var f = Func.init("h3c_bzhi_proven", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, ty);
            const raw_n = try f.addBlockParam(gpa, bb0, ty);
            const cm = try f.addIconst(gpa, bb0, ty, width_mask);
            const n = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = raw_n, .b = cm } });
            const one = try f.addIconst(gpa, bb0, ty, 1);
            const sh = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = one, .b = n } });
            const mask = if (use_add_neg1) blk: {
                const neg1 = try f.addIconst(gpa, bb0, ty, if (ty == .i32) 0xffff_ffff else std.math.maxInt(u64));
                break :blk try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = sh, .b = neg1 } });
            } else try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = sh, .b = one } });
            const out_v = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = mask, .b = x } });
            _ = try f.addRet(gpa, bb0, &.{out_v});
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);

            var res_bmi2 = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
            defer res_bmi2.deinit(gpa);
            var n_bzhi: usize = 0;
            for (res_bmi2.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .bzhi) n_bzhi += 1;
                try testing.expect(xop != .shl_cl and xop != .shlx and xop != .bit_and);
            }
            try testing.expectEqual(@as(usize, 1), n_bzhi);

            var res_base = try select(gpa, &f, &cfg, .{ .has_bmi2 = false });
            defer res_base.deinit(gpa);
            for (res_base.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                try testing.expect(xop != .bzhi);
            }
        }

        // Negative soundness: unconstrained `n` and `n & width` MUST NOT emit `bzhi`!
        for ([_]bool{ false, true }) |with_bad_mask| {
            var f = Func.init("h3c_bzhi_unproven", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, ty);
            const raw_n = try f.addBlockParam(gpa, bb0, ty);
            const n = if (with_bad_mask) blk: {
                const cm = try f.addIconst(gpa, bb0, ty, bad_mask);
                break :blk try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = raw_n, .b = cm } });
            } else raw_n;
            const one = try f.addIconst(gpa, bb0, ty, 1);
            const sh = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = one, .b = n } });
            const mask = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = sh, .b = one } });
            const out_v = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = x, .b = mask } });
            _ = try f.addRet(gpa, bb0, &.{out_v});
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
            defer res.deinit(gpa);
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                try testing.expect(xop != .bzhi);
            }
        }

        // Positive: `zext(b_i1)` and `shr_u(raw, bits - log2(width))` emit `bzhi`.
        for ([_]bool{ false, true }) |use_shr| {
            var f = Func.init("h3c_bzhi_zext_shr", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, ty);
            const n = if (use_shr) blk: {
                const raw = try f.addBlockParam(gpa, bb0, ty);
                const sh_c = try f.addIconst(gpa, bb0, ty, if (ty == .i32) 27 else 58);
                break :blk try f.appendInst(gpa, bb0, .shr_u, ty, .{ .bin = .{ .a = raw, .b = sh_c } });
            } else blk: {
                const b1 = try f.addBlockParam(gpa, bb0, .i1);
                break :blk try f.appendInst(gpa, bb0, .zext, ty, .{ .un = .{ .a = b1 } });
            };
            const one = try f.addIconst(gpa, bb0, ty, 1);
            const sh = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = one, .b = n } });
            const mask = try f.appendInst(gpa, bb0, .sub, ty, .{ .bin = .{ .a = sh, .b = one } });
            const out_v = try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = x, .b = mask } });
            _ = try f.addRet(gpa, bb0, &.{out_v});
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
            defer res.deinit(gpa);
            var saw_bzhi = false;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .bzhi) saw_bzhi = true;
            }
            try testing.expect(saw_bzhi);
        }
    }

    // Soundness: `bzhi` MUST keep `and(raw_n, 63)` so `raw_n = 64` produces `0`, not `x`!
    {
        var f = Func.init("h3c_bzhi_keep_mask", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const raw_n = try f.addBlockParam(gpa, bb0, .i64);
        const c63 = try f.addIconst(gpa, bb0, .i64, 63);
        const n_masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw_n, .b = c63 } });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = one, .b = n_masked } });
        const mask = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = sh, .b = one } });
        const out_v = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mask } });
        _ = try f.addRet(gpa, bb0, &.{out_v});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);
        var saw_and63 = false;
        var saw_bzhi = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_and_imm and res.imms64.items[vi.payload] == 63) saw_and63 = true;
            if (xop == .bzhi) saw_bzhi = true;
        }
        try testing.expect(saw_and63);
        try testing.expect(saw_bzhi);
    }
}

test "Wave H3d/I5: has_fsrm keeps large constant memcpy as rep_movsb while non-leaf dynamic memcpy calls memcpy" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    var f = Func.init("h3d_fsrm_const_memcpy", t64);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const src = try f.addBlockParam(gpa, bb0, .ptr);
    const len = try f.addIconst(gpa, bb0, .i64, 512);
    _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
    _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
        .dst = dst,
        .src_or_byte = src,
        .len = len,
        .flags = ir.MemFlags.fromAlign(1),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    var res_fsrm = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_fsrm = true });
    defer res_fsrm.deinit(gpa);
    var n_rep: usize = 0;
    for (res_fsrm.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        try testing.expect(xop != .call_memcpy);
        if (xop == .rep_movsb) n_rep += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_rep);

    var res_nofsrm = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_fsrm = false });
    defer res_nofsrm.deinit(gpa);
    var n_call: usize = 0;
    for (res_nofsrm.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        try testing.expect(xop != .rep_movsb);
        if (xop == .call_memcpy) n_call += 1;
    }
    try testing.expectEqual(@as(usize, 1), n_call);
}

test "Wave I2: incoming stack params (>6 GP / >8 FP SysV, mixed GP+FP, >4 Win64) and tail-call rejection" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. SysV 10 GP params: first 6 in rdi..r9, params 6..9 via load_arg at offsets 0, 8, 16, 24.
    {
        var f = Func.init("i2_sysv_10_gp", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        var sum = try f.addBlockParam(gpa, bb0, .i64);
        for (1..10) |_| {
            const p = try f.addBlockParam(gpa, bb0, .i64);
            sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sum, .b = p } });
        }
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        try testing.expect(res.has_arg_addr);
        var load_disps: [8]i32 = undefined;
        var n_loads: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .load_arg) {
                load_disps[n_loads] = res.mem_ops.items[vi.payload].disp;
                n_loads += 1;
            }
        }
        try testing.expectEqual(@as(usize, 4), n_loads);
        try testing.expectEqualSlices(i32, &.{ 0, 8, 16, 24 }, load_disps[0..4]);
    }

    // 2. SysV mixed GP+FP overflow: 7 GP + 10 FP interleaved -> overflow GP (7th) gets off 0,
    //    overflow FP (9th) gets off 8, overflow FP (10th) gets off 16 (left-to-right order!).
    {
        var f = Func.init("i2_sysv_mixed_gp_fp", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        for (0..6) |_| _ = try f.addBlockParam(gpa, bb0, .i64);
        for (0..8) |_| _ = try f.addBlockParam(gpa, bb0, .f64);
        const gp7 = try f.addBlockParam(gpa, bb0, .i64); // stack off 0
        const fp9 = try f.addBlockParam(gpa, bb0, .f64); // stack off 8
        const fp10 = try f.addBlockParam(gpa, bb0, .f64); // stack off 16
        const gp7_f = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = gp7 } });
        const s1 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = fp9, .b = fp10 } });
        const s2 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = s1, .b = gp7_f } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        try testing.expect(res.has_arg_addr);
        var disps: [3]i32 = undefined;
        var fps: [3]bool = undefined;
        var n: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .load_arg) {
                const m = res.mem_ops.items[vi.payload];
                disps[n] = m.disp;
                fps[n] = m.is_fp;
                n += 1;
            }
        }
        try testing.expectEqual(@as(usize, 3), n);
        try testing.expectEqualSlices(i32, &.{ 0, 8, 16 }, &disps);
        try testing.expectEqualSlices(bool, &.{ false, true, true }, &fps);
    }

    // 3. Win64 6 params (mixed GP/FP): slots 0..3 in rcx/xmm1/r8/xmm3; slots 4..5 start at +32 (shadow space!).
    {
        var f = Func.init("i2_win64_6_params", t64);
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64); // rcx
        _ = try f.addBlockParam(gpa, bb0, .f64); // xmm1
        const p2 = try f.addBlockParam(gpa, bb0, .i64); // r8
        _ = try f.addBlockParam(gpa, bb0, .f32); // xmm3
        const p4 = try f.addBlockParam(gpa, bb0, .i64); // [rsp+40] / [rbp+48] (off=32)
        const p5 = try f.addBlockParam(gpa, bb0, .f64); // [rsp+48] / [rbp+56] (off=40)
        const p5_i = try f.appendInst(gpa, bb0, .float_to_int_s, .i64, .{ .un = .{ .a = p5 } });
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = p2 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = p4 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = p5_i } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        try testing.expect(res.has_arg_addr);
        var disps: [2]i32 = undefined;
        var fps: [2]bool = undefined;
        var n: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .load_arg) {
                const m = res.mem_ops.items[vi.payload];
                disps[n] = m.disp;
                fps[n] = m.is_fp;
                n += 1;
            }
        }
        try testing.expectEqual(@as(usize, 2), n);
        try testing.expectEqualSlices(i32, &.{ 32, 40 }, &disps);
        try testing.expectEqualSlices(bool, &.{ false, true }, &fps);
    }

    // 4. Tail call with >6 GP params MUST NOT emit tail_call_nav (must fall back to normal call+ret).
    {
        var f = Func.init("i2_no_tail_with_stack_params", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        for (0..6) |_| _ = try f.addBlockParam(gpa, bb0, .i64);
        const p7 = try f.addBlockParam(gpa, bb0, .i64);
        const rv = try f.addCall(gpa, bb0, .i64, .nav, 99, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p7});
        _ = try f.addRet(gpa, bb0, &.{rv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_call = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .tail_call_nav and xop != .tail_call_indirect and xop != .tail_call_indirect_mem);
            if (xop == .call_nav) saw_call = true;
        }
        try testing.expect(saw_call);
    }
}

test "Wave I2: fallback census isel fixes (ret (i64,i64), SSE4.1 fround, extern_sym call, float_to_int_u i64, bswap i8)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. 2-GP SysV struct return `-> (i64, i64)` (PG ObjectAddress: 74 fallback functions!).
    {
        var f = Func.init("i2_ret_i64_pair", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addRet(gpa, bb0, &.{ a, b });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        try testing.expect(res.vfunc.insts.items.len > 0);
    }

    // 2. SSE4.1 `ffloor` / `fceil` / `ftrunc` -> `X86Op.fround` (fails closed without SSE4.1).
    {
        var f = Func.init("i2_fround_sse41", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const a = try f.appendInst(gpa, bb0, .fceil, .f64, .{ .un = .{ .a = x } });
        const b = try f.appendInst(gpa, bb0, .ffloor, .f64, .{ .un = .{ .a = a } });
        const c = try f.appendInst(gpa, bb0, .ftrunc, .f64, .{ .un = .{ .a = b } });
        _ = try f.addRet(gpa, bb0, &.{c});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_sse4_1 = false, .has_avx = false }));
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);
        var n_round: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .fround) n_round += 1;
        }
        try testing.expectEqual(@as(usize, 3), n_round);
    }

    // 3. `call extern_sym` (`sin`/`cos`/`log`/`exp`), `float_to_int_u i64`, `bswap i8`.
    {
        var f = Func.init("i2_extern_and_u64_and_bswap8", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const b8 = try f.addBlockParam(gpa, bb0, .i8);
        const sym_id = try f.addExternSym(gpa, "sin");
        const sx = try f.addCall(gpa, bb0, .f64, .extern_sym, sym_id, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{x});
        const u = try f.appendInst(gpa, bb0, .float_to_int_u, .i64, .{ .un = .{ .a = sx } });
        const bs8 = try f.appendInst(gpa, bb0, .bswap, .i8, .{ .un = .{ .a = b8 } });
        const bs64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = bs8 } });
        const out_v = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = u, .b = bs64 } });
        _ = try f.addRet(gpa, bb0, &.{out_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var saw_ext = false;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .call_extern_sym) saw_ext = true;
        }
        try testing.expect(saw_ext);
    }

    // 4. Escaped `stack_addr` on an `align(32)` local slot (materialized `X86Op.stack_addr`,
    //    not folded into `load_slot`/`store_slot`) MUST succeed in `selectInst`.
    {
        var f = Func.init("i2_escaped_align32_stack_addr", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);
        const s32 = try f.addSlot(gpa, .{ .size = 32, .alignment = 32, .escaped = true });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s32, .off = 0 } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{sp});
        _ = try f.addRet(gpa, bb0, &.{sp});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer res.deinit(gpa);
        var saw_stack_addr = false;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .stack_addr) saw_stack_addr = true;
        }
        try testing.expect(saw_stack_addr);
    }
}

test "Wave I5/I9: dynamic memcpy (<=3 sites) uses rep_movsq_fast even with has_fsrm while large-const FSRM keeps rep_movsb" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Non-leaf + single dynamic length + `has_fsrm = true` -> emits `rep_movsq_fast` (zero PLT call, zero rep movsb)!
    {
        var f = Func.init("i5_nonleaf_dyn_memcpy", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, sysv_cc, &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_fsrm = true });
        defer res.deinit(gpa);
        var n_fast: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .rep_movsb and xop != .call_memcpy);
            if (xop == .rep_movsq_fast) n_fast += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_fast);
    }

    // 2. Non-leaf + large constant length (512B) + `has_fsrm = true` -> keeps compact `rep_movsb`!
    {
        var f = Func.init("i5_nonleaf_const_memcpy_fsrm", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len512 = try f.addIconst(gpa, bb0, .i64, 512);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, sysv_cc, &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len512,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_fsrm = true });
        defer res.deinit(gpa);
        var n_rep: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memcpy and xop != .rep_movsq_fast);
            if (xop == .rep_movsb) n_rep += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_rep);
    }

    // 3. Leaf + dynamic length + `has_fsrm = true` -> emits `rep_movsq_fast` (0 pushes, 0 rep movsb)!
    {
        var f = Func.init("i5_leaf_dyn_memcpy", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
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

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_fsrm = true });
        defer res.deinit(gpa);
        var n_fast: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memcpy and xop != .rep_movsb);
            if (xop == .rep_movsq_fast) n_fast += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_fast);
    }
}

test "Wave I7: isel dead load demand, arg_addr+load folding, br_table default pruning & 1/2/4/8B RMW" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Dead non-volatile `.load` is NOT emitted by isel demand marking,
    //    whereas dead volatile `.load` and dead atomic `.load` ARE emitted!
    {
        var f = Func.init("i7_isel_dead_load_demand", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = .{ .is_volatile = true } } });
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 16, .flags = .{ .is_atomic = true, .align_log2 = 3 } } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var n_loads: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .load) n_loads += 1;
        }
        try testing.expectEqual(@as(usize, 2), n_loads);
    }

    // 2. `arg_addr + load` (with optional `ptr_add(const)` + `off`) folds directly into `X86Op.load_arg`
    //    with ZERO `X86Op.arg_addr`, setting `res.has_arg_addr = true`. Volatile `load(arg_addr)` does NOT fold.
    {
        var f = Func.init("i7_isel_arg_addr_load_fold", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 8 });
        const ld0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = a0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const a1 = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 16 });
        const a1p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = a1, .b = c4 } });
        const ld1_raw = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = a1p, .off = 2, .flags = ir.MemFlags.fromAlign(2) } });
        const ld1 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = ld1_raw } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld0, .b = ld1 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        try testing.expect(res.has_arg_addr);

        var n_arg_addr: usize = 0;
        var n_load_arg: usize = 0;
        var saw_disp8 = false;
        var saw_disp22_signed = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .arg_addr) n_arg_addr += 1;
            if (xop == .load_arg) {
                n_load_arg += 1;
                const m = res.mem_ops.items[vi.payload];
                if (m.disp == 8 and m.byte_size == 8 and !m.is_signed) saw_disp8 = true;
                if (m.disp == 22 and m.byte_size == 2 and m.is_signed) saw_disp22_signed = true;
            }
        }
        try testing.expectEqual(@as(usize, 0), n_arg_addr);
        try testing.expectEqual(@as(usize, 2), n_load_arg);
        try testing.expect(saw_disp8);
        try testing.expect(saw_disp22_signed);
    }

    // 3. 1-insn RMW for 1B (`i8`) & 2B (`i16`) direct AND widened `trunc16(and32(zext32(load16), 0xfff8))` (`heap_fill_tuple`)!
    {
        var f = Func.init("i7_isel_rmw_1_2_byte_and_widened", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        // Widened 16-bit RMW: `trunc16(and32(zext32(load16 [p]), 0xfff8))` -> `andw $-8, [p]`
        const ld16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        const z32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld16 } });
        const mask = try f.addIconst(gpa, bb0, .i32, 0xfff8);
        const and32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = z32, .b = mask } });
        const t16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = and32 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = t16, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });

        // Direct 8-bit RMW: `or8(load8 [p+2], 0x80)` -> `orb $-128, [p+2]`
        const ld8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = ir.MemFlags.fromAlign(1) } });
        const c80 = try f.addIconst(gpa, bb0, .i8, 0x80);
        const or8 = try f.appendInst(gpa, bb0, .bit_or, .i8, .{ .bin = .{ .a = ld8, .b = c80 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = or8, .off = 2, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_andw = false;
        var saw_orb = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .load and xop != .store);
            if (xop == .gp_rmw_mem) {
                const rmw = res.gp_rmw_mem_ops.items[vi.payload];
                if (rmw.kind == .bit_and and rmw.mem.byte_size == 2 and rmw.is_imm and rmw.imm32 == -8) saw_andw = true;
                if (rmw.kind == .bit_or and rmw.mem.byte_size == 1 and rmw.is_imm and rmw.imm32 == -128) saw_orb = true;
            }
        }
        try testing.expect(saw_andw);
        try testing.expect(saw_orb);
    }

    // 4. RMW negative: intervening aliasing store MUST block fusion; 64-bit imm outside i32 MUST keep `is_imm == false`.
    {
        var f = Func.init("i7_isel_rmw_neg_barrier_and_imm64", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);

        // Intervening store to `q` between load16(p) and store16(p) MUST prevent fusion!
        const ld16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        const c0_16 = try f.addIconst(gpa, bb0, .i16, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = c0_16, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        const cfff8 = try f.addIconst(gpa, bb0, .i16, 0xfff8);
        const and16 = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = ld16, .b = cfff8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = and16, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });

        // 64-bit `and` with `0x0000_0000_ffff_fff8` (positive u64 > maxInt(i32)) MUST NOT use `is_imm = true`!
        const ld64 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        const c_pos_big = try f.addIconst(gpa, bb0, .i64, 0x0000_0000_ffff_fff8);
        const and64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = ld64, .b = c_pos_big } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = and64, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_i16_rmw = false;
        var saw_i64_reg_rmw = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .gp_rmw_mem) {
                const rmw = res.gp_rmw_mem_ops.items[vi.payload];
                if (rmw.mem.byte_size == 2) saw_i16_rmw = true;
                if (rmw.mem.byte_size == 8) {
                    try testing.expect(!rmw.is_imm);
                    saw_i64_reg_rmw = true;
                }
            }
        }
        try testing.expect(!saw_i16_rmw);
        try testing.expect(saw_i64_reg_rmw);
    }

    // 5. Neon R1 #2 (HIGH): `matchArgAddrLoad` MUST NOT fold offsets so close to `maxInt(i32)`
    //    that `arg_addr_base_disp + total_off` overflows `i32` under `omit_frame_pointer`!
    {
        var f = Func.init("i7_r1_arg_addr_huge_off_no_overflow", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const huge = try f.addIconst(gpa, bb0, .i64, std.math.maxInt(i32) - 128);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = a0, .b = huge } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{ld});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .load_arg);
        }
    }

    // 6. Neon R1 LOW: `br_table` where ALL cases match `(default_bb, default_args)` lowers directly
    //    to `X86Op.jmp` (zero `X86Op.br_table`).
    {
        var f = Func.init("i7_r1_br_table_all_default_jmp", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addBrTable(gpa, bb0, x, bb_def, &.{c1}, &.{
            .{ .lo = 0, .hi = 0, .target = bb_def, .args = &.{c1} },
            .{ .lo = 5, .hi = 5, .target = bb_def, .args = &.{c1} },
        });
        const p = try f.addBlockParam(gpa, bb_def, .i64);
        _ = try f.addRet(gpa, bb_def, &.{p});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var n_jmp: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .br_table);
            if (xop == .jmp) n_jmp += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_jmp);
    }
}

test "Wave I8: isel dynamic non-zero memset lowers to rep_stosq_var while volatile/atomic stay rep_stosb" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Leaf dynamic non-zero memset -> `rep_stosq_var` (clobbers rdi|rax|rcx|r10), zero `rep_stosb`!
    {
        var f = Func.init("i8_isel_dyn_var_leaf", t64);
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
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        var n_var: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .rep_stosb and xop != .call_memset);
            if (xop == .rep_stosq_var) {
                n_var += 1;
                try testing.expectEqual(
                    xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask() | xtarget.gp.r10.mask(),
                    vi.clobbers_gp,
                );
            }
        }
        try testing.expectEqual(@as(usize, 1), n_var);
    }

    // 2. Dynamic zero memset -> `rep_stosq_zero` does NOT clobber `r10`!
    {
        var f = Func.init("i8_isel_dyn_zero_clobbers", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        var n_zero: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosq_zero) {
                n_zero += 1;
                try testing.expectEqual(
                    xtarget.gp.rdi.mask() | xtarget.gp.rax.mask() | xtarget.gp.rcx.mask(),
                    vi.clobbers_gp,
                );
            }
        }
        try testing.expectEqual(@as(usize, 1), n_zero);
    }

    // 3. Negative guard: volatile & atomic dynamic memset MUST stay `rep_stosb` (no overlapping stores!).
    for ([_]ir.MemFlags{ .{ .is_volatile = true }, .{ .is_atomic = true } }) |flags| {
        var f = Func.init("i8_isel_dyn_vol_atomic_stosb", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = val,
            .len = len,
            .flags = flags,
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        var n_stosb: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .rep_stosq_zero and xop != .rep_stosq_var and xop != .call_memset);
            if (xop == .rep_stosb) n_stosb += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_stosb);
    }
}

test "Wave I9: rep_movsq_fast clobbers & volatile/atomic guards, test_imm_setcc & test_imm_select_gp" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Dynamic non-volatile `.memcpy` lowers to `rep_movsq_fast` with exact clobbers `rdi|rsi|rcx|rax|r10`,
    //    while volatile/atomic dynamic `.memcpy` stays strictly `rep_movsb`!
    {
        var f = Func.init("i9_isel_dyn_memcpy_fast", t64);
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

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        var n_fast: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_movsq_fast) {
                n_fast += 1;
                try testing.expectEqual(
                    xtarget.gp.rdi.mask() | xtarget.gp.rsi.mask() | xtarget.gp.rcx.mask() | xtarget.gp.rax.mask() | xtarget.gp.r10.mask(),
                    vi.clobbers_gp,
                );
            }
        }
        try testing.expectEqual(@as(usize, 1), n_fast);
    }
    for ([_]ir.MemFlags{ .{ .is_volatile = true }, .{ .is_atomic = true } }) |flags| {
        var f = Func.init("i9_isel_dyn_memcpy_vol_atomic", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = flags,
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        var n_movsb: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .rep_movsq_fast and xop != .call_memcpy);
            if (xop == .rep_movsb) n_movsb += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_movsb);
    }

    // 2. Materialized boolean `icmp_ne(and(x, 0x880), 0)` lowers to `test_imm_setcc` with ZERO `bit_and_imm`!
    {
        var f = Func.init("i9_isel_test_imm_setcc", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const mask = try f.addIconst(gpa, bb0, .i32, 0x880);
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x, .b = mask } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = z } });
        _ = try f.addRet(gpa, bb0, &.{cmp});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var n_test_setcc: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .bit_and_imm and xop != .icmp_imm);
            if (xop == .test_imm_setcc) n_test_setcc += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_test_setcc);
    }

    // 3. Fused `select(icmp_eq(and(x, 0x880), 0), a, b)` lowers to `test_imm_select_gp` with ZERO `bit_and_imm`!
    {
        var f = Func.init("i9_isel_test_imm_select", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const mask = try f.addIconst(gpa, bb0, .i32, 0x880);
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x, .b = mask } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = masked, .b = z } });
        const sel = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = cmp, .t = a, .f = b } });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var n_test_sel: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .bit_and_imm and xop != .cmp_imm_select_gp);
            if (xop == .test_imm_select_gp) n_test_sel += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_test_sel);
    }
}

test "Wave I10: non-leaf rep_movsq_fast cap (1 site or <=2 in-loop uses inline fast; >=2 non-loop uses compact call_memcpy)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Non-leaf with 2 straight-line (non-loop) dynamic memcpy sites -> BOTH use compact `call_memcpy`!
    {
        var f = Func.init("i10_nonleaf_2_straight_memcpy", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, sysv_cc, &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        var n_call: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .rep_movsq_fast);
            if (xop == .call_memcpy) n_call += 1;
        }
        try testing.expectEqual(@as(usize, 2), n_call);
    }

    // 2. Non-leaf with 2 dynamic memcpy sites inside loops -> BOTH keep inline `rep_movsq_fast`!
    {
        var f = Func.init("i10_nonleaf_2_loop_memcpy", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, sysv_cc, &.{});
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{len});

        const rem = try f.addBlockParam(gpa, bb_hdr, .i64);
        _ = try f.appendInst(gpa, bb_hdr, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = rem,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.appendInst(gpa, bb_hdr, .memcpy, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = rem,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        const next_rem = try f.appendInst(gpa, bb_hdr, .sub, .i64, .{ .bin = .{ .a = rem, .b = c1 } });
        const more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = next_rem, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_hdr, more, bb_hdr, &.{next_rem}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        var n_fast: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memcpy);
            if (xop == .rep_movsq_fast) n_fast += 1;
        }
        try testing.expectEqual(@as(usize, 2), n_fast);
    }

    // 3. Leaf with 3 dynamic memcpy sites -> ALL 3 stay on inline `rep_movsq_fast` (no `call_memcpy` in leaf)!
    {
        var f = Func.init("i10_leaf_3_memcpy", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        for (0..3) |_| {
            _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{
                .dst = dst,
                .src_or_byte = src,
                .len = len,
                .flags = ir.MemFlags.fromAlign(1),
            } });
        }
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);
        var n_fast: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memcpy and xop != .rep_movsb);
            if (xop == .rep_movsq_fast) n_fast += 1;
        }
        try testing.expectEqual(@as(usize, 3), n_fast);
    }

    // 4. Neon R1 #1: `calls_returns_twice == true` MUST block sibling tail-call unwinding in `isel`!
    {
        var f = Func.init("i10_returns_twice_no_tail_call", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        f.calls_returns_twice = true;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cid = try f.addCall(gpa, bb0, .i64, .nav, 781, sysv_cc, &.{x});
        _ = try f.addRet(gpa, bb0, &.{cid});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var saw_call = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .tail_call_nav and xop != .tail_call_indirect and xop != .tail_call_indirect_mem);
            if (xop == .call_nav) saw_call = true;
        }
        try testing.expect(saw_call);
    }
}

test "Wave I11: non-leaf cold/fallback dynamic zero memset uses call_memset / tail_call_memset" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. `palloc0` shape: non-leaf SysV function returning `ret` with aligned loop-idiom zero-fill
    //    on hot arm AND fallback `memset(ret, 0, size); jmp bb_ret(ret)` on secondary arm.
    //    Hot arm stays `rep_stosq_zero`; fallback lowers to sibling `tail_call_memset`!
    {
        var f = Func.init("i11_palloc0_dual_memset", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);

        const bb0 = try f.addBlock(gpa);
        const bb_hot = try f.addBlock(gpa);
        const bb_fb = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);

        const size = try f.addBlockParam(gpa, bb0, .i64);
        const ret = try f.addCall(gpa, bb0, .ptr, .nav, 801, sysv_cc, &.{size});
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        const z64 = try f.addIconst(gpa, bb0, .i64, 0);
        const rem = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = size, .b = c7 } });
        const is_aligned = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = rem, .b = z64 } });
        _ = try f.addBrIf(gpa, bb0, is_aligned, bb_hot, &.{}, bb_fb, &.{});

        // Hot aligned arm: `((size - 1) & ~7) + 8` -> `rep_stosq_zero`.
        const c1 = try f.addIconst(gpa, bb_hot, .i64, 1);
        const cm8 = try f.addIconst(gpa, bb_hot, .i64, ~@as(u64, 7));
        const c8 = try f.addIconst(gpa, bb_hot, .i64, 8);
        const z8_hot = try f.addIconst(gpa, bb_hot, .i8, 0);
        const sm1 = try f.appendInst(gpa, bb_hot, .sub, .i64, .{ .bin = .{ .a = size, .b = c1 } });
        const am1 = try f.appendInst(gpa, bb_hot, .bit_and, .i64, .{ .bin = .{ .a = sm1, .b = cm8 } });
        const aligned_len = try f.appendInst(gpa, bb_hot, .add, .i64, .{ .bin = .{ .a = am1, .b = c8 } });
        _ = try f.appendInst(gpa, bb_hot, .memset, .void, .{ .mem_op = .{
            .dst = ret,
            .src_or_byte = z8_hot,
            .len = aligned_len,
            .flags = ir.MemFlags.fromAlign(8),
        } });
        _ = try f.addJmp(gpa, bb_hot, bb_ret, &.{ret});

        // Fallback arm: `memset(ret, 0, size); jmp bb_ret(ret)` -> `tail_call_memset`!
        const z8_fb = try f.addIconst(gpa, bb_fb, .i8, 0);
        _ = try f.appendInst(gpa, bb_fb, .memset, .void, .{ .mem_op = .{
            .dst = ret,
            .src_or_byte = z8_fb,
            .len = size,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addJmp(gpa, bb_fb, bb_ret, &.{ret});

        const ret_p = try f.addBlockParam(gpa, bb_ret, .ptr);
        _ = try f.addRet(gpa, bb_ret, &.{ret_p});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);

        var n_stosq_z: usize = 0;
        var n_tail_memset: usize = 0;
        var n_call_memset: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .rep_stosq_zero) n_stosq_z += 1;
            if (xop == .tail_call_memset) n_tail_memset += 1;
            if (xop == .call_memset) n_call_memset += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_stosq_z);
        try testing.expectEqual(@as(usize, 1), n_tail_memset);
        try testing.expectEqual(@as(usize, 0), n_call_memset);
    }

    // 2. Non-leaf function with a single COLD dynamic zero `.memset` not in tail position -> `call_memset`!
    {
        var f = Func.init("i11_cold_zero_memset", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        f.blockPtr(bb_cold).is_cold = true;

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 802, sysv_cc, &.{});
        _ = try f.addBrIf(gpa, bb0, cond, bb_cold, &.{}, bb_exit, &.{});

        const z8 = try f.addIconst(gpa, bb_cold, .i8, 0);
        _ = try f.appendInst(gpa, bb_cold, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = z8,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 803, sysv_cc, &.{});
        _ = try f.addJmp(gpa, bb_cold, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);

        var n_call_memset: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .rep_stosq_zero);
            if (xop == .call_memset) n_call_memset += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_call_memset);
    }

    // 3. Leaf function with 2 dynamic zero `.memset` sites MUST stay leaf (2 `rep_stosq_zero`, 0 calls).
    {
        var f = Func.init("i11_leaf_dual_memset", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst1 = try f.addBlockParam(gpa, bb0, .ptr);
        const dst2 = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const z8 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst1, .src_or_byte = z8, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst2, .src_or_byte = z8, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);

        var n_stosq_z: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .call_memset and xop != .tail_call_memset);
            if (xop == .rep_stosq_zero) n_stosq_z += 1;
        }
        try testing.expectEqual(@as(usize, 2), n_stosq_z);
    }
}

test "Wave I12: per-block stack_addr reachability for sibling tail calls" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Switch/branch dispatcher with 2 hot tail-call arms and 1 cold arm taking `&local_slot`:
    //    both hot arms MUST lower to `tail_call_nav`, while the cold arm MUST stay `call_nav`.
    {
        var f = Func.init("i12_per_block_stack_addr_switch", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const slot0 = try f.addSlot(gpa, .{ .size = 4, .alignment = 4 });

        const bb0 = try f.addBlock(gpa);
        const bb_hot1 = try f.addBlock(gpa);
        const bb_hot2 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const tag = try f.addBlockParam(gpa, bb0, .i32);
        const arg0 = try f.addBlockParam(gpa, bb0, .ptr);
        const arg1 = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addBrTable(gpa, bb0, tag, bb_cold, &.{}, &.{
            .{ .lo = 0, .hi = 0, .target = bb_hot1, .args = &.{} },
            .{ .lo = 1, .hi = 1, .target = bb_hot2, .args = &.{} },
        });

        const r1 = try f.addCall(gpa, bb_hot1, .i32, .nav, 101, sysv_cc, &.{ arg0, arg1 });
        _ = try f.addRet(gpa, bb_hot1, &.{r1});

        const r2 = try f.addCall(gpa, bb_hot2, .i32, .nav, 102, sysv_cc, &.{ arg0, arg1 });
        _ = try f.addRet(gpa, bb_hot2, &.{r2});

        const saddr = try f.appendInst(gpa, bb_cold, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot0, .off = 0 } });
        const z32 = try f.addIconst(gpa, bb_cold, .i32, 0);
        _ = try f.appendInst(gpa, bb_cold, .store, .void, .{ .store = .{ .ptr = saddr, .val = z32, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const r3 = try f.addCall(gpa, bb_cold, .i32, .nav, 103, sysv_cc, &.{ arg0, saddr });
        _ = try f.addRet(gpa, bb_cold, &.{r3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);

        var n_tail: usize = 0;
        var n_call: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .tail_call_nav) n_tail += 1;
            if (xop == .call_nav) n_call += 1;
        }
        try testing.expectEqual(@as(usize, 2), n_tail);
        try testing.expectEqual(@as(usize, 1), n_call);
    }

    // 2. Negative: `stack_addr` in a dominating predecessor propagates along CFG edges and
    //    MUST block sibling tail calls in successor blocks (e.g. saved to global/out-param).
    {
        var f = Func.init("i12_stack_addr_reaches_succ", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const slot0 = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });

        const bb0 = try f.addBlock(gpa);
        const bb_after = try f.addBlock(gpa);
        const out_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const saddr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot0, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = saddr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_after, &.{});

        const r = try f.addCall(gpa, bb_after, .i32, .nav, 104, sysv_cc, &.{out_ptr});
        _ = try f.addRet(gpa, bb_after, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .tail_call_nav);
        }
    }

    // 3. Negative: `stack_addr` in a loop body propagates along the backedge to the header
    //    and MUST block a sibling tail call on the header's exit arm.
    {
        var f = Func.init("i12_stack_addr_loop_backedge", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const slot0 = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const out_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n0 = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{n0});

        const n = try f.addBlockParam(gpa, bb_hdr, .i32);
        const z32 = try f.addIconst(gpa, bb_hdr, .i32, 0);
        const done = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = z32 } });
        _ = try f.addBrIf(gpa, bb_hdr, done, bb_exit, &.{}, bb_body, &.{});

        const saddr = try f.appendInst(gpa, bb_body, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot0, .off = 0 } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = saddr, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const one = try f.addIconst(gpa, bb_body, .i32, 1);
        const n_next = try f.appendInst(gpa, bb_body, .sub, .i32, .{ .bin = .{ .a = n, .b = one } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{n_next});

        const r = try f.addCall(gpa, bb_exit, .i32, .nav, 105, sysv_cc, &.{out_ptr});
        _ = try f.addRet(gpa, bb_exit, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .tail_call_nav);
        }
    }

    // 4. Negative: opaque `slot.escaped = true` with no materialized `stack_addr` still fails
    //    closed conservatively (0 sibling tail calls).
    {
        var f = Func.init("i12_opaque_escaped_slot_guard", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        _ = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .escaped = true });
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const r = try f.addCall(gpa, bb0, .i32, .nav, 106, sysv_cc, &.{p});
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);

        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .tail_call_nav);
        }
    }
}

test "Phase 3 R1: x86_64 ISel preserves 0-use tls_addr & float_to_int_{s,u} and blocks fusion across barriers" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const isel_match = @import("isel_match.zig");
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. 0-use `.float_to_int_s` and `.float_to_int_u` may trap on NaN/out-of-range inputs
    //    and MUST NOT be pruned as dead by ISel demand seeding.
    {
        var f = Func.init("p3_r1_keep_dead_ftoi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.appendInst(gpa, bb0, .float_to_int_s, .i64, .{ .un = .{ .a = x } });
        _ = try f.appendInst(gpa, bb0, .float_to_int_u, .i64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{zero});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer res.deinit(gpa);

        var saw_s: usize = 0;
        var saw_u: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .float_to_int_s) saw_s += 1;
            if (xop == .float_to_int_u) saw_u += 1;
        }
        try testing.expectEqual(@as(usize, 1), saw_s);
        try testing.expectEqual(@as(usize, 1), saw_u);
    }

    // 2. 0-use `.tls_addr` MUST NOT be pruned as dead by ISel (x86_64 has no Mach-O TLV
    //    lowering, so keeping it as a demand root causes `select` to fail closed with
    //    `error.Unsupported` instead of silently deleting the barrier).
    {
        var f = Func.init("p3_r1_keep_dead_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.appendInst(gpa, bb0, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 0 } });
        _ = try f.addRet(gpa, bb0, &.{zero});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_sse2 = true }));
    }

    // 3. `isBarrierFreeBetween` (shared by vbin, RMW, and gp_alu load fusion) MUST treat
    //    `.tls_addr` as a barrier between a load and its consumer.
    {
        var f = Func.init("p3_r1_barrier_free_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb0, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 1 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        const insts = f.blockConst(bb0).insts.items;
        var sum_pos: usize = 0;
        for (insts, 0..) |iid, idx| {
            if (iid == sum) sum_pos = idx;
        }
        try testing.expect(!isel_match.isBarrierFreeBetween(&f, insts, ld, sum_pos));
    }

    // 4. End-to-end fusion barrier checks for `gp_alu`, `rmw`, and `vbin`: an intervening
    //    `.compiler_barrier` MUST block fusing the load across the barrier, while an
    //    intervening plain non-volatile `.load` still permits RMW fusion (since the fused
    //    RMW executes at `st_pos`, after the intervening load).
    {
        var f = Func.init("p3_r1_fusion_barriers", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const v0 = try f.addBlockParam(gpa, bb0, .v256);

        // `gp_alu` blocked by `.compiler_barrier` between `ld1` and `add1`.
        const ld1 = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
        const add1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = ld1 } });

        // `rmw` blocked by `.compiler_barrier` between `ld2` and `add2` (so neither `rmw`
        // nor `gp_alu` may fuse `ld2` across the barrier).
        const ld2 = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
        const add2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld2, .b = add1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = p, .val = add2, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });

        // `vbin` load fusion blocked by `.compiler_barrier` between `vld` and `vadd`.
        const vld = try f.appendInst(gpa, bb0, .load, .v256, .{
            .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) },
        });
        _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
        const vadd = try f.appendInst(gpa, bb0, .vbin, .v256, .{
            .vbin = .{ .op = .add, .elem = .i64, .a = v0, .b = vld },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = p, .val = vadd, .off = 64, .flags = ir.MemFlags.fromAlign(32) },
        });

        // `rmw` ALLOWED across an intervening non-volatile load (RMW stays at `st_pos`).
        const ld3 = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(8) },
        });
        const other = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = q, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const add3 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld3, .b = other } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = p, .val = add3, .off = 16, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.addRet(gpa, bb0, &.{add1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_avx = true, .has_avx2 = true });
        defer res.deinit(gpa);

        var gp_alu_mem_count: usize = 0;
        var gp_rmw_mem_count: usize = 0;
        var vbin_mem_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .gp_alu_mem or xop == .gp_alu_sib) gp_alu_mem_count += 1;
            if (xop == .gp_rmw_mem or xop == .gp_rmw_sib) gp_rmw_mem_count += 1;
            if (xop == .vbin_mem) vbin_mem_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), gp_alu_mem_count);
        try testing.expectEqual(@as(usize, 0), vbin_mem_count);
        try testing.expectEqual(@as(usize, 1), gp_rmw_mem_count);
    }
}

test "Wave F2: x86_64 ISel atomic_store_seq_cst & atomic_rmw constraints and aliasing" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const regalloc = @import("../../regalloc.zig");
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `store` with `is_atomic + ordering=.seq_cst` emits `atomic_store_sc*` (NEVER `store_imm*`),
    //    marks `allow_scratch_gp_temp = false`, and clobbers `r10`, even for constant values!
    for ([_]ir.ScalarType{ .i8, .i16, .i32, .i64, .ptr }) |ty| {
        var f = Func.init("f2_isel_store_sc_imm", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = if (ty == .ptr)
            try f.addBlockParam(gpa, bb0, .ptr)
        else
            try f.addIconst(gpa, bb0, ty, 42);
        var fl = ir.MemFlags.fromAlign(ty.byteSize(t64));
        fl.is_atomic = true;
        fl.ordering = .seq_cst;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = val, .off = 0, .flags = fl } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_sc: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .store_imm and xop != .store_slot_imm and xop != .store_sib_imm and xop != .store_imm_rip);
            if (xop == .atomic_store_sc) {
                n_sc += 1;
                try testing.expect(!vi.flags.allow_scratch_gp_temp);
                try testing.expect((vi.clobbers_gp & xtarget.gp.r10.mask()) != 0);
            }
        }
        try testing.expectEqual(@as(usize, 1), n_sc);
    }

    // 2. All 11 `AtomicRmwOp` values across 1/2/4/8B (plus 0-use preservation, same-VReg
    //    `ptr == val` aliasing, and live-through `rax` arriving from a preceding call).
    const all_ops = [_]ir.AtomicRmwOp{
        .xchg,    .add,   .sub,
        .bit_and, .bit_or, .bit_xor, .bit_nand,
        .max_s,   .min_s, .max_u,   .min_u,
    };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
    for (all_ops) |op| {
        const is_cas = switch (op) {
            .xchg, .add, .sub => false,
            else => true,
        };
        for ([_]ir.ScalarType{ .i8, .i16, .i32, .i64 }) |ty| {
            var f = Func.init("f2_isel_atomic_rmw", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr);
            // Value arrives in `rax` from a call AND stays live after the RMW!
            const v_from_call = try f.addCall(gpa, bb0, ty, .nav, 901, sysv_cc, &.{});
            var fl = ir.MemFlags.fromAlign(ty.byteSize(t64));
            fl.is_atomic = true;
            fl.ordering = .seq_cst;
            // First RMW is 0-use (must NOT be dropped by ISel!).
            _ = try f.appendInst(gpa, bb0, .atomic_rmw, ty, .{ .atomic_rmw = .{ .op = op, .flags = fl, .ptr = p, .val = v_from_call } });
            // Second RMW result is combined with live-through `v_from_call`.
            const old = try f.appendInst(gpa, bb0, .atomic_rmw, ty, .{ .atomic_rmw = .{ .op = op, .flags = fl, .ptr = p, .val = v_from_call } });
            const out = try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = old, .b = v_from_call } });
            _ = try f.addRet(gpa, bb0, &.{out});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{});
            defer res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &res.vfunc);
            defer alloc.deinit(gpa);

            var n_rmw: usize = 0;
            for (res.vfunc.insts.items, 0..) |vi, vi_idx| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop != .atomic_rmw) continue;
                n_rmw += 1;
                try testing.expect(!vi.flags.allow_scratch_gp_temp);
                const ops = res.vfunc.instOperands(mach.VInstId.fromIndex(@intCast(vi_idx)));
                const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 3), ops.len);
                try testing.expectEqual(mach.OperandKind.early_def, ops[0].kind);
                try testing.expect(regs[0] != regs[1]);
                try testing.expect(regs[0] != regs[2]);
                try testing.expect(regs[0] != xtarget.gp.r10);
                try testing.expect(regs[1] != xtarget.gp.r10);
                try testing.expect(regs[2] != xtarget.gp.r10);
                if (is_cas) {
                    try testing.expectEqual(xtarget.gp.rax, regs[0]);
                    try testing.expect(regs[1] != xtarget.gp.rax);
                    try testing.expect(regs[2] != xtarget.gp.rax);
                }
            }
            try testing.expectEqual(@as(usize, 2), n_rmw);
        }
    }

    // 3. Same-VReg aliasing (`ptr_to_int(p)` aliases `p`): `atomic_rmw(.sub, p, ptr_to_int(p))`
    //    MUST assign `dst != ptr` so `neg dst` NEVER destroys `ptr`!
    {
        var f = Func.init("f2_isel_atomic_rmw_same_vreg", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const p_int = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
        var fl = ir.MemFlags.fromAlign(8);
        fl.is_atomic = true;
        fl.ordering = .seq_cst;
        const old = try f.appendInst(gpa, bb0, .atomic_rmw, .i64, .{ .atomic_rmw = .{ .op = .sub, .flags = fl, .ptr = p, .val = p_int } });
        _ = try f.addRet(gpa, bb0, &.{old});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &res.vfunc);
        defer alloc.deinit(gpa);

        var n_rmw: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) != .atomic_rmw) continue;
            n_rmw += 1;
            const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
            try testing.expect(regs[0] != regs[1]);
            try testing.expect(regs[0] != regs[2]);
        }
        try testing.expectEqual(@as(usize, 1), n_rmw);
    }
}

test "Wave F3: scalar fmin/fmax x86_64 ISel and SysV SSE/mixed 2-reg returns + call_ret2" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const regalloc = @import("../../regalloc.zig");
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    // 1. Scalar `.fmin`/`.fmax` (`f32` & `f64`, SSE2 & AVX) select `fmin_num`/`fmax_num`
    //    with `.early_def` guaranteeing `dst != a` and `dst != b` (even when `a == b`!).
    for ([_]bool{ false, true }) |has_avx| {
        for ([_]ScalarType{ .f32, .f64 }) |ty| {
            for ([_]ir.Opcode{ .fmin, .fmax }) |op| {
                var f = Func.init("f3_isel_fminmax", .{ .ptr_bits = 64, .endian = .little });
                defer f.deinit(gpa);
                f.abi_cc = .sysv;
                try f.addRetType(gpa, ty);
                const bb0 = try f.addBlock(gpa);
                const a = try f.addBlockParam(gpa, bb0, ty);
                const b = try f.addBlockParam(gpa, bb0, ty);
                const r = try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = b } });
                // Also test `a == b` self-aliasing: `fmin(r, r)` or `fmax(a, a)`.
                const r2 = try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = r, .b = r } });
                _ = try f.addRet(gpa, bb0, &.{r2});

                var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                defer cfg.deinit(gpa);
                var res = try select(gpa, &f, &cfg, .{ .has_avx = has_avx });
                defer res.deinit(gpa);
                var alloc = try regalloc.allocate(gpa, &res.vfunc);
                defer alloc.deinit(gpa);

                const want_xop: X86Op = if (op == .fmin) .fmin_num else .fmax_num;
                var n_found: usize = 0;
                for (res.vfunc.insts.items) |vi| {
                    if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) != want_xop) continue;
                    n_found += 1;
                    const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                    try testing.expectEqual(@as(usize, 3), ops.len);
                    try testing.expect(ops[0].kind == .early_def);
                    const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    try testing.expect(regs[0] != regs[1]);
                    try testing.expect(regs[0] != regs[2]);
                }
                try testing.expectEqual(@as(usize, 2), n_found);
            }
        }
    }

    // 2. `-sse2` rejects `.fmin`/`.fmax` cleanly with `error.Unsupported`.
    {
        var f = Func.init("f3_isel_nosse2_fmin", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f32);
        const b = try f.addBlockParam(gpa, bb0, .f32);
        const r = try f.appendInst(gpa, bb0, .fmin, .f32, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_sse2 = false }));
    }

    // 3. SysV 2-reg returns and `call` + `call_ret2` register pinning across all 4 class pairs:
    //    (f64, f32) -> (xmm0, xmm1), (f64, f64) -> (xmm0, xmm1),
    //    (i64, f64) -> (rax, xmm0),  (f64, i64) -> (xmm0, rax).
    const PairCase = struct {
        t0: ScalarType,
        t1: ScalarType,
        r0: mach.PhysReg,
        r1: mach.PhysReg,
    };
    const pair_cases = [_]PairCase{
        .{ .t0 = .f64, .t1 = .f32, .r0 = xtarget.fp.xmm0, .r1 = xtarget.fp.xmm1 },
        .{ .t0 = .f64, .t1 = .f64, .r0 = xtarget.fp.xmm0, .r1 = xtarget.fp.xmm1 },
        .{ .t0 = .i64, .t1 = .f64, .r0 = xtarget.gp.rax, .r1 = xtarget.fp.xmm0 },
        .{ .t0 = .f64, .t1 = .i64, .r0 = xtarget.fp.xmm0, .r1 = xtarget.gp.rax },
        .{ .t0 = .f64, .t1 = .i32, .r0 = xtarget.fp.xmm0, .r1 = xtarget.gp.rax },
    };
    for (pair_cases) |pc| {
        var f = Func.init("f3_isel_sysv_pair", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, pc.t0);
        try f.addRetType(gpa, pc.t1);
        const bb0 = try f.addBlock(gpa);
        const c0 = try f.addCall(gpa, bb0, pc.t0, .nav, 42, sysv_cc, &.{});
        const c1 = try f.appendInst(gpa, bb0, .call_ret2, pc.t1, .{ .un = .{ .a = c0 } });
        _ = try f.addRet(gpa, bb0, &.{ c0, c1 });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &res.vfunc);
        defer alloc.deinit(gpa);

        var saw_call = false;
        var saw_ret = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            if (xop == .call_nav) {
                saw_call = true;
                try testing.expectEqual(@as(usize, 2), ops.len);
                try testing.expectEqual(mach.RegConstraint{ .fixed = pc.r0 }, ops[0].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = pc.r1 }, ops[1].constraint);
            } else if (xop == .ret) {
                saw_ret = true;
                try testing.expectEqual(@as(usize, 2), ops.len);
                try testing.expectEqual(mach.RegConstraint{ .fixed = pc.r0 }, ops[0].constraint);
                try testing.expectEqual(mach.RegConstraint{ .fixed = pc.r1 }, ops[1].constraint);
            }
        }
        try testing.expect(saw_call and saw_ret);
    }

    // 4. Reject 2-value vector returns cleanly (`v128` pair is NOT a valid 2-reg SysV return).
    {
        var f = Func.init("f3_isel_reject_v128_pair", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .v128);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .v128);
        const b = try f.addBlockParam(gpa, bb0, .v128);
        _ = try f.addRet(gpa, bb0, &.{ a, b });
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{}));
    }
}

test "Wave F4: x86_64 isel selects vstore_trunc (reg/disp/sib/stack) and vrev (SSE2 tied vs AVX/AVX2 any)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // 1. `.vstore_trunc` selects `vstore_trunc_mem` / `vstore_trunc_sib` across v128 SSE2 and v256 AVX2.
    {
        var f = Func.init("f4_isel_vstore_trunc_v256", t64);
        defer f.deinit(gpa);
        const s0 = try f.addSlot(gpa, .{ .size = 32, .alignment = 16 });
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const v = try f.addBlockParam(gpa, bb0, .v256);

        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const scaled = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
        const sib_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = scaled } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .src_elem = .i32,
            .dst_elem = .i16,
            .flags = ir.MemFlags.fromAlign(1),
            .ptr = sib_p,
            .val = v,
            .off = 16,
        } });
        const st_p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .src_elem = .i32,
            .dst_elem = .i8,
            .flags = ir.MemFlags.fromAlign(1),
            .ptr = st_p,
            .val = v,
            .off = 0,
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        // Reject v256 without AVX2.
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_avx2 = false }));

        var res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer res.deinit(gpa);
        var saw_sib = false;
        var saw_mem = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vstore_trunc_sib) {
                saw_sib = true;
                try testing.expectEqual(@as(u8, 16), res.vstore_trunc_ops.items[vi.payload].mem.byte_size);
            } else if (xop == .vstore_trunc_mem) {
                saw_mem = true;
                try testing.expectEqual(@as(u8, 8), res.vstore_trunc_ops.items[vi.payload].mem.byte_size);
                try testing.expectEqual(s0, res.vstore_trunc_ops.items[vi.payload].mem.slot);
            }
        }
        try testing.expect(saw_sib and saw_mem);
    }

    // 2. `.vrev` uses `.tied = 1` on SSE2, `.any` on AVX/AVX2, and rejects v256 without AVX2.
    {
        var fv128 = Func.init("f4_isel_vrev_v128", t64);
        defer fv128.deinit(gpa);
        try fv128.addRetType(gpa, .v128);
        const bb0 = try fv128.addBlock(gpa);
        const v = try fv128.addBlockParam(gpa, bb0, .v128);
        const r = try fv128.appendInst(gpa, bb0, .vrev, .v128, .{ .vrev = .{ .elem = .f32, .a = v } });
        _ = try fv128.addRet(gpa, bb0, &.{r});
        var cfg = try cfg_mod.Cfg.compute(gpa, &fv128);
        defer cfg.deinit(gpa);

        var res_sse = try select(gpa, &fv128, &cfg, .{ .has_avx = false });
        defer res_sse.deinit(gpa);
        var saw_tied = false;
        for (res_sse.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vrev) {
                const ops = res_sse.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
                saw_tied = true;
            }
        }
        try testing.expect(saw_tied);

        var res_avx = try select(gpa, &fv128, &cfg, .{ .has_avx = true });
        defer res_avx.deinit(gpa);
        var saw_any = false;
        for (res_avx.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vrev) {
                const ops = res_avx.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                saw_any = true;
            }
        }
        try testing.expect(saw_any);
    }

    {
        var f256 = Func.init("f4_isel_vrev_v256_reject", t64);
        defer f256.deinit(gpa);
        try f256.addRetType(gpa, .v256);
        const bb0 = try f256.addBlock(gpa);
        const v = try f256.addBlockParam(gpa, bb0, .v256);
        const r = try f256.appendInst(gpa, bb0, .vrev, .v256, .{ .vrev = .{ .elem = .i32, .a = v } });
        _ = try f256.addRet(gpa, bb0, &.{r});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f256);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f256, &cfg, .{ .has_avx = true, .has_avx2 = false }));
    }
}

test "Wave F4 R1: x86_64 isel marks xmm15 clobbers_fp on all vstore_trunc forms and vrev .i8 only" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    const xmm15_mask = xtarget.fp.xmm15.mask();

    // 1. All 5 `matchMemAddr` variants of `.vstore_trunc` (`stack_sib`, `sib`, `stack`, `reg_disp`, `reg`)
    //    MUST record `.clobbers_fp = xtarget.fp.xmm15.mask()`.
    {
        var f = Func.init("f4_r1_isel_vstore_trunc_clobbers_fp", t64);
        defer f.deinit(gpa);
        const s0 = try f.addSlot(gpa, .{ .size = 64, .alignment = 16 });
        const bb0 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const v = try f.addBlockParam(gpa, bb0, .v128);

        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const st_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
        const scaled_st = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
        const st_sib = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = st_base, .b = scaled_st } });
        const scaled_reg = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
        const reg_sib = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = scaled_reg } });
        const st_direct = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 8 } });
        const reg_disp = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c16 } });

        for ([_]InstId{ st_sib, reg_sib, st_direct, reg_disp, base }) |p| {
            _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
                .src_elem = .i32,
                .dst_elem = .i8,
                .flags = ir.MemFlags.fromAlign(1),
                .ptr = p,
                .val = v,
                .off = 0,
            } });
        }
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = false });
        defer res.deinit(gpa);

        var count: u32 = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vstore_trunc_mem or xop == .vstore_trunc_sib) {
                try testing.expectEqual(xmm15_mask, vi.clobbers_fp);
                count += 1;
            }
        }
        try testing.expectEqual(@as(u32, 5), count);
    }

    // 2. `.vrev` marks `xmm15.mask()` iff `elem == .i8` (and `0` for `.i16/.i32/.i64/.f32/.f64`).
    for ([_]ir.VecElem{ .i8, .i16, .i32, .i64, .f32, .f64 }) |elem| {
        var f = Func.init("f4_r1_isel_vrev_clobbers_fp", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const r = try f.appendInst(gpa, bb0, .vrev, .v128, .{ .vrev = .{ .elem = elem, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = false });
        defer res.deinit(gpa);

        var saw = false;
        const expected: u64 = if (elem == .i8) xmm15_mask else 0;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vrev) {
                try testing.expectEqual(expected, vi.clobbers_fp);
                saw = true;
            }
        }
        try testing.expect(saw);
    }
}

test "Wave F5: x86_64 isel lowers vinterleave_lo/hi with SSE2 tied=1, AVX/AVX2 any, v256 xmm15 clobbers_fp" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    const xmm15_mask = xtarget.fp.xmm15.mask();

    for ([_]ir.Opcode{ .vinterleave_lo, .vinterleave_hi }) |op| {
        const expected_xop: X86Op = if (op == .vinterleave_lo) .vinterleave_lo else .vinterleave_hi;
        // v128: SSE2 ties dst to op1 (`a`) with clobbers_fp == 0; AVX uses `.any` with clobbers_fp == 0.
        var fv128 = Func.init("f5_isel_vinterleave_v128", t64);
        defer fv128.deinit(gpa);
        try fv128.addRetType(gpa, .v128);
        const bb0 = try fv128.addBlock(gpa);
        const va = try fv128.addBlockParam(gpa, bb0, .v128);
        const vb = try fv128.addBlockParam(gpa, bb0, .v128);
        const r = try fv128.appendInst(gpa, bb0, op, .v128, .{ .vinterleave = .{ .elem = .i32, .a = va, .b = vb } });
        _ = try fv128.addRet(gpa, bb0, &.{r});
        var cfg = try cfg_mod.Cfg.compute(gpa, &fv128);
        defer cfg.deinit(gpa);

        var res_sse = try select(gpa, &fv128, &cfg, .{ .has_avx = false });
        defer res_sse.deinit(gpa);
        var saw_sse = false;
        for (res_sse.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == expected_xop) {
                const ops = res_sse.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint);
                try testing.expectEqual(@as(u64, 0), vi.clobbers_fp);
                saw_sse = true;
            }
        }
        try testing.expect(saw_sse);

        var res_avx = try select(gpa, &fv128, &cfg, .{ .has_avx = true });
        defer res_avx.deinit(gpa);
        var saw_avx = false;
        for (res_avx.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == expected_xop) {
                const ops = res_avx.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                try testing.expectEqual(@as(u64, 0), vi.clobbers_fp);
                saw_avx = true;
            }
        }
        try testing.expect(saw_avx);

        // v256: rejects without AVX2; with AVX2 uses `.any` and marks `xmm15` clobbers_fp!
        var fv256 = Func.init("f5_isel_vinterleave_v256", t64);
        defer fv256.deinit(gpa);
        try fv256.addRetType(gpa, .v256);
        const bb2 = try fv256.addBlock(gpa);
        const va2 = try fv256.addBlockParam(gpa, bb2, .v256);
        const vb2 = try fv256.addBlockParam(gpa, bb2, .v256);
        const r2 = try fv256.appendInst(gpa, bb2, op, .v256, .{ .vinterleave = .{ .elem = .i32, .a = va2, .b = vb2 } });
        _ = try fv256.addRet(gpa, bb2, &.{r2});
        var cfg2 = try cfg_mod.Cfg.compute(gpa, &fv256);
        defer cfg2.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &fv256, &cfg2, .{ .has_avx = true, .has_avx2 = false }));
        var res_avx2 = try select(gpa, &fv256, &cfg2, .{ .has_avx = true, .has_avx2 = true });
        defer res_avx2.deinit(gpa);
        var saw_avx2 = false;
        for (res_avx2.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == expected_xop) {
                const ops = res_avx2.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(mach.RegConstraint.any, ops[0].constraint);
                try testing.expectEqual(xmm15_mask, vi.clobbers_fp);
                saw_avx2 = true;
            }
        }
        try testing.expect(saw_avx2);
    }
}

test "Wave X1: x86_64 isel FMA3 231/213/132 tie & mem fusion, vsplat_mem, vreduce temp, vextract/fneg clobbers, loop vconst_shuf" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    const xmm15_mask = xtarget.fp.xmm15.mask();

    // 1. Register FMA3 liveness-guided tie selection:
    //    - Dead `c` -> `tied_is_addend == 1` (`vfmadd231`)
    //    - Live `c`, dead `a` -> `tied_is_addend == 0` (`vfmadd213`, tied to `a`)
    //    - Live `c`, live `a`, dead `b` -> `tied_is_addend == 0` (`vfmadd213`, tied to `b`)
    {
        var f = Func.init("x1_isel_fma_ties", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .f64);
        // fma1: `c` is live later (used in fma2), `a` is dead after fma1 -> ties to `a` (`tied_is_addend == 0`)
        const fma1 = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = a, .b = b, .c = c } });
        // fma2: `c` is dead after fma2 -> ties to `c` (`tied_is_addend == 1`)
        const fma2 = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = fma1, .b = b, .c = c } });
        const out = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = fma2, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_fma = true });
        defer res.deinit(gpa);

        var fma_payloads: [2]u32 = undefined;
        var fma_cnt: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .fma) {
                fma_payloads[fma_cnt] = vi.payload;
                fma_cnt += 1;
            }
        }
        try testing.expectEqual(@as(usize, 2), fma_cnt);
        try testing.expectEqual(@as(u32, 0), fma_payloads[0]); // tied to dead `a`
        try testing.expectEqual(@as(u32, 1), fma_payloads[1]); // tied to dead `c` (231)
    }

    // 2. Memory-operand FMA fusion:
    //    - `fma(a, load(p), acc)` -> `fma_mem` with `.madd231` (dead acc)
    //    - `fma(a, load(p), live_c)` with dead `a` -> `fma_mem` with `.madd132`
    //    - `fma(a, b, load(p))` -> `fma_mem` with `.madd213`
    //    - Volatile load MUST NOT fuse!
    {
        var f = Func.init("x1_isel_fma_mem", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v256);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.addBlockParam(gpa, bb0, .v256);
        const acc = try f.addBlockParam(gpa, bb0, .v256);

        const ld1 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        // `acc` live (used in fm2), `a` dead -> `madd132`!
        const fm1 = try f.appendInst(gpa, bb0, .vfma, .v256, .{ .vfma = .{ .elem = .f32, .a = a, .b = ld1, .c = acc } });

        const ld2 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        // `acc` dead -> `madd231`!
        const fm2 = try f.appendInst(gpa, bb0, .vfma, .v256, .{ .vfma = .{ .elem = .f32, .a = fm1, .b = ld2, .c = acc } });

        const ld3 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(1) } });
        // `c` is load -> `madd213`!
        const fm3 = try f.appendInst(gpa, bb0, .vfma, .v256, .{ .vfma = .{ .elem = .f32, .a = fm1, .b = fm2, .c = ld3 } });

        // Volatile load must NOT fuse!
        var vflags = ir.MemFlags.fromAlign(1);
        vflags.is_volatile = true;
        const ld_vol = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 96, .flags = vflags } });
        const fm4 = try f.appendInst(gpa, bb0, .vfma, .v256, .{ .vfma = .{ .elem = .f32, .a = fm3, .b = ld_vol, .c = fm2 } });
        _ = try f.addRet(gpa, bb0, &.{fm4});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true, .has_fma = true });
        defer res.deinit(gpa);

        var forms: [3]isel.FmaForm = undefined;
        var mem_cnt: usize = 0;
        var reg_cnt: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .fma_mem) {
                forms[mem_cnt] = res.fma_mem_ops.items[vi.payload].form;
                mem_cnt += 1;
            } else if (xop == .vfma) {
                reg_cnt += 1;
            }
        }
        try testing.expectEqual(@as(usize, 3), mem_cnt);
        try testing.expectEqual(@as(usize, 1), reg_cnt); // volatile load stayed unfused
        try testing.expectEqual(isel.FmaForm.madd132, forms[0]);
        try testing.expectEqual(isel.FmaForm.madd231, forms[1]);
        try testing.expectEqual(isel.FmaForm.madd213, forms[2]);
    }

    // 3. `vsplat_mem` load fusion: fuses AVX FP and AVX2 INT; rejects AVX-only INT and volatile.
    {
        var f = Func.init("x1_isel_vsplat_mem", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ldi = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const si = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = ldi } });
        _ = try f.addRet(gpa, bb0, &.{si});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_avx = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = false });
        defer res_avx.deinit(gpa);
        var saw_mem_avx = false;
        for (res_avx.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vsplat_mem) saw_mem_avx = true;
        }
        try testing.expect(!saw_mem_avx); // AVX1 lacks `vpbroadcastd`

        var res_avx2 = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer res_avx2.deinit(gpa);
        var saw_mem_avx2 = false;
        for (res_avx2.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vsplat_mem) saw_mem_avx2 = true;
        }
        try testing.expect(saw_mem_avx2);
    }

    // 4. `vreduce` has `.early_def` temp + `xmm15` clobber; `vextract` on v128 AVX has 0 `clobbers_fp`;
    //    `fneg`/`fabs` have `xmm15` clobber.
    {
        var f = Func.init("x1_isel_clobbers", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const r = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = v } });
        const e = try f.appendInst(gpa, bb0, .vextract, .i8, .{ .vextract = .{ .elem = .i8, .lane = 7, .a = v } });
        const ez = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = e } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = r, .b = ez } });
        const sf = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = sum } });
        const nx = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = x } });
        const ax = try f.appendInst(gpa, bb0, .fabs, .f64, .{ .un = .{ .a = sf } });
        const out = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = nx, .b = ax } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = true });
        defer res.deinit(gpa);

        var saw_vred = false;
        var saw_vext = false;
        var saw_fneg = false;
        var saw_fabs = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            switch (xop) {
                .vreduce => {
                    try testing.expectEqual(@as(usize, 3), ops.len);
                    try testing.expectEqual(@as(@TypeOf(ops[2].kind), .early_def), ops[2].kind);
                    try testing.expectEqual(xmm15_mask, vi.clobbers_fp);
                    saw_vred = true;
                },
                .vextract => {
                    try testing.expectEqual(@as(u64, 0), vi.clobbers_fp);
                    saw_vext = true;
                },
                .fneg => {
                    try testing.expectEqual(xmm15_mask, vi.clobbers_fp);
                    saw_fneg = true;
                },
                .fabs => {
                    try testing.expectEqual(xmm15_mask, vi.clobbers_fp);
                    saw_fabs = true;
                },
                else => {},
            }
        }
        try testing.expect(saw_vred and saw_vext and saw_fneg and saw_fabs);
    }

    // 5. Loop `vrev .i8` and `vstore_trunc` emit hoistable `vconst_shuf` masks!
    {
        var f = Func.init("x1_isel_loop_shuf", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{c0});

        const i = try f.addBlockParam(gpa, bb_loop, .i64);
        const v = try f.appendInst(gpa, bb_loop, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const rv = try f.appendInst(gpa, bb_loop, .vrev, .v256, .{ .vrev = .{ .elem = .i8, .a = v } });
        _ = try f.appendInst(gpa, bb_loop, .vstore_trunc, .void, .{ .vstore_trunc = .{
            .src_elem = .i16,
            .dst_elem = .i8,
            .flags = ir.MemFlags.fromAlign(1),
            .ptr = p,
            .val = rv,
            .off = 0,
        } });
        const c1 = try f.addIconst(gpa, bb_loop, .i64, 1);
        const ni = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ni, .b = n } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ni}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer res.deinit(gpa);

        var shuf_cnt: usize = 0;
        var vrev_has_mask = false;
        var vrev_clobbers: u64 = 999;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vconst_shuf) {
                try testing.expect(vi.flags.is_hoistable and vi.flags.is_remat);
                shuf_cnt += 1;
            } else if (xop == .vrev) {
                vrev_has_mask = vi.operands.len == 3;
                vrev_clobbers = vi.clobbers_fp;
            }
        }
        try testing.expectEqual(@as(usize, 2), shuf_cnt);
        try testing.expect(vrev_has_mask);
        try testing.expectEqual(@as(u64, 0), vrev_clobbers);
        try testing.expect(res.vstore_trunc_ops.items[0].has_mask);
    }
}

test "Wave X2: ADC/SBB, SHLD/SHRD, BTS/BTR/BTC, standalone MULX, and 128-bit VEX vbin_mem" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // 1. 128-bit add (`add; adc`) — standard + symmetric (`lo < b_lo` & `add(a_hi, add(b_hi, c))`) + `b_hi == 0`!
    {
        var f = Func.init("x2_isel_add128", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);

        const lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = b_lo } });
        const c = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c1 } });
        const inner = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = b_hi, .b = c } });
        const hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_hi, .b = inner } });
        _ = try f.addRet(gpa, bb0, &.{ lo, hi });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var carry_cnt: usize = 0;
        var icmp_cnt: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .add_sub_carry) {
                try testing.expect(!res.add_sub_carry_ops.items[vi.payload].is_sub);
                carry_cnt += 1;
            }
            if (xop == .icmp) icmp_cnt += 1;
        }
        try testing.expectEqual(@as(usize, 1), carry_cnt);
        try testing.expectEqual(@as(usize, 0), icmp_cnt);
    }

    // 1b. 128-bit sub (`sub; sbb`) + `b_hi == 0` add (`lo + 1; adc hi, 0`).
    {
        var f = Func.init("x2_isel_sub128", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);

        const b1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const brw = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = b1 } });
        const lo = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const hi0 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const hi = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = hi0, .b = brw } });
        _ = try f.addRet(gpa, bb0, &.{ lo, hi });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var sub_carry_cnt: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .add_sub_carry and res.add_sub_carry_ops.items[vi.payload].is_sub) {
                sub_carry_cnt += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), sub_carry_cnt);
    }

    // 1c. Single-limb carry/borrow (`cmp; adc 0` / `cmp; sbb 0`) + branchless mask (`neg; sbb`).
    {
        var f = Func.init("x2_isel_single_carry_and_mask", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const cm1 = try f.addIconst(gpa, bb0, .i64, @bitCast(@as(i64, -1)));

        const ult = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = x, .b = y } });
        const z_ult = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ult } });
        const r1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = z_ult } });

        const ugt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = y, .b = x } });
        const z_ugt = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ugt } });
        const r2 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = r1, .b = z_ugt } });

        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c0 } });
        const m1 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = ne0, .t = cm1, .f = c0 } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r2, .b = m1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var cmp_adc: usize = 0;
        var cmp_sbb: usize = 0;
        var neg_sbb: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .cmp_carry_alu) {
                if (res.cmp_ops.items[vi.payload].is_sub) cmp_sbb += 1 else cmp_adc += 1;
            } else if (xop == .neg_sbb_mask) {
                neg_sbb += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), cmp_adc);
        try testing.expectEqual(@as(usize, 1), cmp_sbb);
        try testing.expectEqual(@as(usize, 1), neg_sbb);
    }

    // 2. Baseline `SHLD` / `SHRD` (constant + dynamic funnel shift).
    {
        var f = Func.init("x2_isel_funnel", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const sh = try f.addBlockParam(gpa, bb0, .i64);
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        const c57 = try f.addIconst(gpa, bb0, .i64, 57);
        const s1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = c7 } });
        const s2 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = c57 } });
        const f_const = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = s1, .b = s2 } });

        // Dynamic `lowerShift128` funnel pattern:
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c63 = try f.addIconst(gpa, bb0, .i64, 63);
        const sh64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = c63 } });
        const inv = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
        const isz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = c0 } });
        const hi_shl1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = f_const, .b = c1 } });
        const carry_raw = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
        const carry = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = isz, .t = c0, .f = carry_raw } });
        const lo_sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = sh64 } });
        const f_dyn = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lo_sh, .b = carry } });
        _ = try f.addRet(gpa, bb0, &.{f_dyn});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_fast_shld_imm = true });
        defer res.deinit(gpa);

        var shld_imm_cnt: usize = 0;
        var shrd_cl_cnt: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .shld_imm or xop == .shrd_imm) shld_imm_cnt += 1;
            if (xop == .shrd_cl) shrd_cl_cnt += 1;
        }
        try testing.expectEqual(@as(usize, 1), shld_imm_cnt);
        try testing.expectEqual(@as(usize, 1), shrd_cl_cnt);
    }

    // 3. Baseline register-register `BTS`/`BTR`/`BTC` (including `btr` beating BMI1 `andn`!).
    {
        var f = Func.init("x2_isel_bt_mod", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);

        const m1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = k } });
        const r1 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = x, .b = m1 } });

        const m2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = k } });
        const nm2 = try f.appendInst(gpa, bb0, .bit_not, .i64, .{ .un = .{ .a = m2 } });
        const r2 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = r1, .b = nm2 } });

        const m3 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = k } });
        const r3 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r2, .b = m3 } });
        _ = try f.addRet(gpa, bb0, &.{r3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi = true, .has_bmi2 = false });
        defer res.deinit(gpa);

        var bts_cnt: usize = 0;
        var btr_cnt: usize = 0;
        var btc_cnt: usize = 0;
        var andn_cnt: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_mod_reg) {
                switch (@as(isel.BitModKind, @fromBackingInt(@as(u8, @truncate(vi.payload))))) {
                    .bts => bts_cnt += 1,
                    .btr => btr_cnt += 1,
                    .btc => btc_cnt += 1,
                }
            } else if (xop == .andn) {
                andn_cnt += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), bts_cnt);
        try testing.expectEqual(@as(usize, 1), btr_cnt);
        try testing.expectEqual(@as(usize, 1), btc_cnt);
        try testing.expectEqual(@as(usize, 0), andn_cnt);
    }

    // 4. Standalone BMI2 `mulx_hi_u` vs legacy `mul_hi_u`, and 128-bit VEX `vbin_mem`!
    {
        var f = Func.init("x2_isel_mulx_and_v128", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{hi});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_bmi2 = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res_bmi2.deinit(gpa);
        var saw_mulx_hi = false;
        for (res_bmi2.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .mulx_hi_u) {
                try testing.expectEqual(@as(u64, 0), vi.clobbers_gp);
                saw_mulx_hi = true;
            }
        }
        try testing.expect(saw_mulx_hi);

        var res_base = try select(gpa, &f, &cfg, .{ .has_bmi2 = false });
        defer res_base.deinit(gpa);
        var saw_legacy_mul = false;
        for (res_base.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .mul_hi_u) saw_legacy_mul = true;
        }
        try testing.expect(saw_legacy_mul);
    }

    // 5. 128-bit VEX `vbin_mem` when `has_avx = true` (even with `has_avx2 = false`!), unfused when `!has_avx`.
    {
        var f = Func.init("x2_isel_vbin128_mem", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .v128);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        const sum = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .f32, .a = a, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_avx = try select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = false });
        defer res_avx.deinit(gpa);
        var saw_vbin_mem_16 = false;
        for (res_avx.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vbin_mem) {
                try testing.expectEqual(@as(u8, 16), res_avx.vbin_mem_ops.items[vi.payload].mem.byte_size);
                saw_vbin_mem_16 = true;
            }
        }
        try testing.expect(saw_vbin_mem_16);

        var res_sse = try select(gpa, &f, &cfg, .{ .has_avx = false, .has_avx2 = false });
        defer res_sse.deinit(gpa);
        var saw_vbin_mem_sse = false;
        for (res_sse.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vbin_mem) saw_vbin_mem_sse = true;
        }
        try testing.expect(!saw_vbin_mem_sse);
    }

    // 6. Edge-case guards:
    //    - `add_sub_carry` dominance barrier: `lo` used by a store BEFORE `b_hi` is loaded -> MUST NOT fuse!
    //    - `add_sub_carry` dead `hi` -> plan cancelled cleanly!
    //    - `add_sub_carry` `b_hi == 0` increment (`lo + 1; adc hi, 0`) -> fuses with immediates!
    //    - 64-bit high-bit constant `x | (1 << 40)` / `x & ~(1 << 40)` / `x ^ (1 << 40)` -> `bit_mod_imm`!
    {
        var f = Func.init("x2_isel_carry_dom_guard", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);

        const lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        // Store uses `lo` BEFORE `b_hi` is loaded! Neither `lo_pos` nor `hi_pos` is legal!
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = lo, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const b_hi = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const c = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = hi0, .b = c } });
        _ = try f.addRet(gpa, bb0, &.{hi});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var carry_cnt: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .add_sub_carry) carry_cnt += 1;
        }
        try testing.expectEqual(@as(usize, 0), carry_cnt);
    }
    {
        var f = Func.init("x2_isel_inc128_and_bt_imm", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_lo, .b = c1 } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = cmp } });
        const hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_hi, .b = carry } });
        const b40 = try f.addIconst(gpa, bb0, .i64, @as(u64, 1) << 40);
        const hi_set = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi, .b = b40 } });
        _ = try f.addRet(gpa, bb0, &.{ lo, hi_set });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var saw_inc_carry = false;
        var saw_bt_imm = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .add_sub_carry) {
                const op = res.add_sub_carry_ops.items[vi.payload];
                try testing.expect(!op.is_sub and op.lo_has_imm and op.lo_imm32 == 1 and op.hi_has_imm and op.hi_imm32 == 0);
                saw_inc_carry = true;
            } else if (xop == .bit_mod_imm) {
                try testing.expectEqual(@as(u32, (@as(u32, @backingInt(isel.BitModKind.bts)) << 8) | 40), vi.payload);
                saw_bt_imm = true;
            }
        }
        try testing.expect(saw_inc_carry and saw_bt_imm);
    }
}

test "Wave X2 Neon R1 #1: dynamic funnel shift rejects >=256 masks" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // R1 #1: `sh = raw & 0x13f` (i64) MUST NOT match `shld_cl` because `sh == 0` is a full-width
    // compare (`raw = 0x100` -> `sh = 0x100 != 0`, whereas `shld` masks `cl & 63 == 0`).
    // Meanwhile `sh = raw & 63` MUST still match `shld_cl`.
    for ([_]u64{ 0x13f, 63 }) |mask_val| {
        var f = Func.init("x2_r1_funnel_mask_guard", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const raw = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c64 = try f.addIconst(gpa, bb0, .i64, 64);
        const cmask = try f.addIconst(gpa, bb0, .i64, mask_val);
        const sh = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw, .b = cmask } });
        const inv = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c64, .b = sh } });
        const isz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh, .b = c0 } });
        const carry_raw = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = inv } });
        const carry = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = isz, .t = c0, .f = carry_raw } });
        const hi_sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh } });
        const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi_sh, .b = carry } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var shld_cl_cnt: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .shld_cl) shld_cl_cnt += 1;
        }
        try testing.expectEqual(@as(usize, if (mask_val == 63) 1 else 0), shld_cl_cnt);
    }
}

test "Wave X2 Neon R1 #2: interleaved carry chains update inst_pos when emit_at == hi_id" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // R1 #2: Interleaved 2-limb carry chains where Plan 1 defers `emit_at = hi1` and Plan 2's
    // `hi2` reads `lo1` with `lo1_pos < lo2_pos < hi1_pos < hi2_pos`. Plan 2 MUST NOT hoist
    // to `lo2` (which would read `lo1` before Plan 1 defines it!).
    var f = Func.init("x2_r1_interleaved_carry_pos", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a1 = try f.addBlockParam(gpa, bb0, .i64);
    const b1 = try f.addBlockParam(gpa, bb0, .i64);
    const p = try f.addBlockParam(gpa, bb0, .i64);
    const q = try f.addBlockParam(gpa, bb0, .i64);
    const a2 = try f.addBlockParam(gpa, bb0, .i64);
    const b2 = try f.addBlockParam(gpa, bb0, .i64);

    const lo1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a1, .b = b1 } });
    const x = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = p, .b = q } });
    const lo2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a2, .b = b2 } });
    const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo1, .b = a1 } });
    const z1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c1 } });
    const hi1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = z1 } });
    const c2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo2, .b = a2 } });
    const z2 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c2 } });
    const hi2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = lo1, .b = z2 } });
    const out = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = hi1, .b = hi2 } });
    _ = try f.addRet(gpa, bb0, &.{out});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var res = try select(gpa, &f, &cfg, .{});
    defer res.deinit(gpa);

    // Verify strict SSA def-before-use across all VInsts in `bb0` (Plan 1 MUST precede Plan 2).
    const defined = try gpa.alloc(bool, res.vfunc.vregs.items.len);
    defer gpa.free(defined);
    @memset(defined, false);
    var carry_cnt: usize = 0;
    for (res.vfunc.blockConst(mach.MBlockId.fromIndex(0)).insts.items) |vi_id| {
        const vi = res.vfunc.insts.items[vi_id.index()];
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .add_sub_carry) carry_cnt += 1;
        const ops = res.vfunc.instOperands(vi_id);
        for (ops) |op| {
            if (op.kind == .use) {
                try testing.expect(defined[op.vreg.index()]);
            }
        }
        for (ops) |op| {
            if (op.kind == .def or op.kind == .early_def) {
                defined[op.vreg.index()] = true;
            }
        }
    }
    try testing.expectEqual(@as(usize, 2), carry_cnt);
}

test "Wave X2 Neon R1 #3: shift count bit_and(carry_lo, 63) with fused_carry_skip does not panic" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // R1 #3: Shift count `bit_and(carry_lo, 63)` where `carry_lo` is skipped via `fused_carry_skip`
    // (`emit_at == hi_id`). Must NOT panic with unallocated VReg!
    var f = Func.init("x2_r1_carry_skip_shift_peel", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a_lo = try f.addBlockParam(gpa, bb0, .i64);
    const b_lo = try f.addBlockParam(gpa, bb0, .i64);
    const p = try f.addBlockParam(gpa, bb0, .i64);
    const q = try f.addBlockParam(gpa, bb0, .i64);
    const val = try f.addBlockParam(gpa, bb0, .i64);

    const lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
    const x = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = p, .b = q } });
    const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
    const z1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c1 } });
    const hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = z1 } });
    const c63 = try f.addIconst(gpa, bb0, .i64, 63);
    const k = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = c63 } });
    const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = val, .b = k } });
    const out = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = hi, .b = sh } });
    _ = try f.addRet(gpa, bb0, &.{out});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
    defer res.deinit(gpa);

    var carry_cnt: usize = 0;
    var shlx_cnt: usize = 0;
    for (res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .add_sub_carry) carry_cnt += 1;
        if (xop == .shlx) shlx_cnt += 1;
    }
    try testing.expectEqual(@as(usize, 1), carry_cnt);
    try testing.expectEqual(@as(usize, 1), shlx_cnt);
}

test "Wave X2 Neon R1 #4: bit_mod_reg gated on !has_bmi2, bit_mod_imm unconditional" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    var f = Func.init("x2_r1_bit_mod_bmi2_gate", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const x = try f.addBlockParam(gpa, bb0, .i64);
    const k = try f.addBlockParam(gpa, bb0, .i64);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);

    const m1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = k } });
    const r1 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = x, .b = m1 } });

    const m2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = k } });
    const nm2 = try f.appendInst(gpa, bb0, .bit_not, .i64, .{ .un = .{ .a = m2 } });
    const r2 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = r1, .b = nm2 } });

    const m3 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = k } });
    const r3 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r2, .b = m3 } });

    const b40 = try f.addIconst(gpa, bb0, .i64, @as(u64, 1) << 40);
    const r4 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = r3, .b = b40 } });
    _ = try f.addRet(gpa, bb0, &.{r4});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    // Non-BMI2: emits 3 `bit_mod_reg` + 1 `bit_mod_imm`.
    var res_nobmi2 = try select(gpa, &f, &cfg, .{ .has_bmi = true, .has_bmi2 = false });
    defer res_nobmi2.deinit(gpa);
    var bm_reg_no: usize = 0;
    var bm_imm_no: usize = 0;
    for (res_nobmi2.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .bit_mod_reg) bm_reg_no += 1;
        if (xop == .bit_mod_imm) bm_imm_no += 1;
    }
    try testing.expectEqual(@as(usize, 3), bm_reg_no);
    try testing.expectEqual(@as(usize, 1), bm_imm_no);

    // BMI2: emits 0 `bit_mod_reg` (uses `shlx` + `or`/`andn`/`xor`), STILL emits 1 `bit_mod_imm`!
    var res_bmi2 = try select(gpa, &f, &cfg, .{ .has_bmi = true, .has_bmi2 = true });
    defer res_bmi2.deinit(gpa);
    var bm_reg_yes: usize = 0;
    var bm_imm_yes: usize = 0;
    var shlx_yes: usize = 0;
    var andn_yes: usize = 0;
    for (res_bmi2.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .bit_mod_reg) bm_reg_yes += 1;
        if (xop == .bit_mod_imm) bm_imm_yes += 1;
        if (xop == .shlx) shlx_yes += 1;
        if (xop == .andn) andn_yes += 1;
    }
    try testing.expectEqual(@as(usize, 0), bm_reg_yes);
    try testing.expectEqual(@as(usize, 1), bm_imm_yes);
    try testing.expectEqual(@as(usize, 3), shlx_yes);
    try testing.expectEqual(@as(usize, 1), andn_yes);
}

test "Wave X2 Neon R1 #5: shld_imm/shrd_imm gated on has_fast_shld_imm, dynamic shrd_cl unconditional" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    var f = Func.init("x2_r1_shld_imm_gate", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const hi = try f.addBlockParam(gpa, bb0, .i64);
    const lo = try f.addBlockParam(gpa, bb0, .i64);
    const sh = try f.addBlockParam(gpa, bb0, .i64);
    const c7 = try f.addIconst(gpa, bb0, .i64, 7);
    const c57 = try f.addIconst(gpa, bb0, .i64, 57);
    const s1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = c7 } });
    const s2 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = c57 } });
    const f_const = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = s1, .b = s2 } });

    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c63 = try f.addIconst(gpa, bb0, .i64, 63);
    const sh64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = c63 } });
    const inv = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
    const isz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = c0 } });
    const hi_shl1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = f_const, .b = c1 } });
    const carry_raw = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
    const carry = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = isz, .t = c0, .f = carry_raw } });
    const lo_sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = sh64 } });
    const f_dyn = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lo_sh, .b = carry } });
    _ = try f.addRet(gpa, bb0, &.{f_dyn});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    // `has_fast_shld_imm = false` (default / AMD Zen / generic x86_64): NO `shld_imm`/`shrd_imm`,
    // while dynamic `shrd_cl` STILL emits!
    var res_off = try select(gpa, &f, &cfg, .{ .has_fast_shld_imm = false });
    defer res_off.deinit(gpa);

    var shld_imm_off: usize = 0;
    var shrd_cl_off: usize = 0;
    for (res_off.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .shld_imm or xop == .shrd_imm) shld_imm_off += 1;
        if (xop == .shrd_cl) shrd_cl_off += 1;
    }
    try testing.expectEqual(@as(usize, 0), shld_imm_off);
    try testing.expectEqual(@as(usize, 1), shrd_cl_off);

    // `has_fast_shld_imm = true` (Intel Haswell+ / x86_64_v2+): emits BOTH `shld_imm`/`shrd_imm`
    // and dynamic `shrd_cl`!
    var res_on = try select(gpa, &f, &cfg, .{ .has_fast_shld_imm = true });
    defer res_on.deinit(gpa);

    var shld_imm_on: usize = 0;
    var shrd_cl_on: usize = 0;
    for (res_on.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .shld_imm or xop == .shrd_imm) shld_imm_on += 1;
        if (xop == .shrd_cl) shrd_cl_on += 1;
    }
    try testing.expectEqual(@as(usize, 1), shld_imm_on);
    try testing.expectEqual(@as(usize, 1), shrd_cl_on);
}

test "Wave X2 Neon R1 #4b: bit_mod_imm emits outside loops and skips loop bodies so mach_licm hoists movabs" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // 1. Outside a loop: high-bit i64 `|` / `& ~` / `^` (`bit >= 31`) emit 3 `bit_mod_imm`.
    {
        var f = Func.init("x2_r1_bt_imm_no_loop", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const m40 = try f.addIconst(gpa, bb0, .i64, @as(u64, 1) << 40);
        const m52 = try f.addIconst(gpa, bb0, .i64, ~(@as(u64, 1) << 52));
        const m63 = try f.addIconst(gpa, bb0, .i64, @as(u64, 1) << 63);
        const r1 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = x, .b = m40 } });
        const r2 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = r1, .b = m52 } });
        const r3 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r2, .b = m63 } });
        _ = try f.addRet(gpa, bb0, &.{r3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);

        var bm_imm: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .bit_mod_imm) bm_imm += 1;
        }
        try testing.expectEqual(@as(usize, 3), bm_imm);
    }

    // 2. Inside a loop: MUST NOT emit `bit_mod_imm` (leaves hoistable `mov_imm` + 1-cycle
    //    4-port `or`/`and`/`xor` so `mach_licm` hoists `movabs` out of the loop).
    {
        var f = Func.init("x2_r1_bt_imm_in_loop", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const x0 = try f.addBlockParam(gpa, bb0, .i64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ x0, c0 });

        const acc = try f.addBlockParam(gpa, bb_loop, .i64);
        const i = try f.addBlockParam(gpa, bb_loop, .i64);
        const m40 = try f.addIconst(gpa, bb_loop, .i64, @as(u64, 1) << 40);
        const m52 = try f.addIconst(gpa, bb_loop, .i64, ~(@as(u64, 1) << 52));
        const m63 = try f.addIconst(gpa, bb_loop, .i64, @as(u64, 1) << 63);
        const r1 = try f.appendInst(gpa, bb_loop, .bit_or, .i64, .{ .bin = .{ .a = acc, .b = m40 } });
        const r2 = try f.appendInst(gpa, bb_loop, .bit_and, .i64, .{ .bin = .{ .a = r1, .b = m52 } });
        const r3 = try f.appendInst(gpa, bb_loop, .bit_xor, .i64, .{ .bin = .{ .a = r2, .b = m63 } });
        const c1 = try f.addIconst(gpa, bb_loop, .i64, 1);
        const ni = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ni, .b = n } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ r3, ni }, bb_exit, &.{r3});

        const ret_v = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ret_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer res.deinit(gpa);

        var bm_imm: usize = 0;
        var bit_alu: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .bit_mod_imm) bm_imm += 1;
            if (xop == .bit_or or xop == .bit_and or xop == .bit_xor) bit_alu += 1;
        }
        try testing.expectEqual(@as(usize, 0), bm_imm);
        try testing.expectEqual(@as(usize, 3), bit_alu);
    }
}

test "Wave X3: scalar & atomic gaps (fround_even, atomic_cmpxchg, bit_reverse) and SSE4.1 pcmpeqq/pblendvb" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // 1. `fround_even` lowers to `X86Op.fround` with `imm8 = 0x8` when `has_sse4_1` or `has_avx`,
    //    and rejects cleanly on baseline SSE2.
    {
        var f = Func.init("x3_fround_even", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const r = try f.appendInst(gpa, bb0, .fround_even, .f64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_sse4_1 = false, .has_avx = false }));

        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true });
        defer res.deinit(gpa);
        var saw = false;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .fround and vi.payload == 0x8) saw = true;
        }
        try testing.expect(saw);
    }

    // 2. `atomic_cmpxchg` lowers cleanly for i8/i16/i32/i64/ptr.
    for ([_]ir.ScalarType{ .i8, .i16, .i32, .i64, .ptr }) |sty| {
        var f = Func.init("x3_atomic_cmpxchg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, sty);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const exp = try f.addBlockParam(gpa, bb0, sty);
        const new_v = try f.addBlockParam(gpa, bb0, sty);
        var fl = ir.MemFlags.fromAlign(sty.byteSize(t64));
        fl.is_atomic = true;
        fl.ordering = .seq_cst;
        const old = try f.appendInst(gpa, bb0, .atomic_cmpxchg, sty, .{
            .atomic_cmpxchg = .{ .is_weak = false, .flags = fl, .ptr = ptr, .expected = exp, .new_val = new_v },
        });
        _ = try f.addRet(gpa, bb0, &.{old});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
    }

    // 3. `bit_reverse` lowers cleanly for i1/i8/i16/i32/i64.
    for ([_]ir.ScalarType{ .i1, .i8, .i16, .i32, .i64 }) |sty| {
        var f = Func.init("x3_bit_reverse", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, sty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, sty);
        const r = try f.appendInst(gpa, bb0, .bit_reverse, sty, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);
    }

    // 4. SSE4.1 (non-AVX) `vcmp(.eq, .i64)` (`pcmpeqq`) and `vselect` (`pblendvb` pinned `mask=xmm0`).
    {
        var f = Func.init("x3_sse41_pcmpeqq_pblendvb", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .v128);
        const b = try f.addBlockParam(gpa, bb0, .v128);
        const t = try f.addBlockParam(gpa, bb0, .v128);
        const fv = try f.addBlockParam(gpa, bb0, .v128);
        const mask = try f.appendInst(gpa, bb0, .vcmp, .v128, .{
            .vcmp = .{ .elem = .i64, .is_float = false, .cond = @backingInt(ir.ICmpCond.eq), .a = a, .b = b },
        });
        const sel = try f.appendInst(gpa, bb0, .vselect, .v128, .{
            .vselect = .{ .elem = .i64, .mask = mask, .t = t, .f = fv },
        });
        _ = try f.addRet(gpa, bb0, &.{sel});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{ .has_sse4_1 = true, .has_avx = false, .has_avx2 = false });
        defer res.deinit(gpa);

        var saw_vcmp = false;
        var saw_vselect_xmm0 = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vcmp) saw_vcmp = true;
            if (xop == .vselect) {
                const ops = res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                if (ops.len == 4 and std.meta.eql(ops[0].constraint, mach.RegConstraint{ .tied = 3 }) and std.meta.eql(ops[1].constraint, mach.RegConstraint{ .fixed = xtarget.fp.xmm0 })) {
                    saw_vselect_xmm0 = true;
                }
            }
        }
        try testing.expect(saw_vcmp);
        try testing.expect(saw_vselect_xmm0);
    }
}

test "Wave X3: feature-gating, CRC32 load fusion, vptest/vpandn, AVX2 variable shifts, F16C, DSP & crypto ISel" {
    const testing = std.testing;
    const Cfg = @import("../../cfg.zig").Cfg;
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    const full_opts: IselOptions = .{
        .has_sse2 = true,
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_crc32 = true,
        .has_avx = true,
        .has_avx2 = true,
        .has_f16c = true,
        .has_pclmul = true,
        .has_aes = true,
        .has_vaes = true,
        .has_sha = true,
        .has_prfchw = true,
    };

    // 1. F16C feature gating (`f16_to_f32` / `f32_to_f16` require `has_f16c`).
    {
        var f = Func.init("x3_f16c_gate", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const h = try f.addBlockParam(gpa, bb0, .i16);
        const flt = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h } });
        const back = try f.appendInst(gpa, bb0, .f32_to_f16, .i16, .{ .un = .{ .a = flt } });
        _ = try f.addRet(gpa, bb0, &.{back});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var no_f16c = full_opts;
        no_f16c.has_f16c = false;
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, no_f16c));

        // F16C encodings are VEX-only (`vmovd`/`vcvtph2ps`/`vcvtps2ph`/`vpextrw`): `has_f16c`
        // with `has_avx = false` MUST fail closed cleanly!
        var no_avx = full_opts;
        no_avx.has_avx = false;
        no_avx.has_avx2 = false;
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, no_avx));

        // Also check `f32_to_f16` standalone with `has_f16c = true, has_avx = false`.
        {
            var fs = Func.init("x3_f32_to_f16_no_avx", t64);
            defer fs.deinit(gpa);
            try fs.addRetType(gpa, .i16);
            const sbb = try fs.addBlock(gpa);
            const sx = try fs.addBlockParam(gpa, sbb, .f32);
            const sh = try fs.appendInst(gpa, sbb, .f32_to_f16, .i16, .{ .un = .{ .a = sx } });
            _ = try fs.addRet(gpa, sbb, &.{sh});
            var scfg = try Cfg.compute(gpa, &fs);
            defer scfg.deinit(gpa);
            try testing.expectError(error.Unsupported, select(gpa, &fs, &scfg, no_avx));
        }

        var res = try select(gpa, &f, &cfg, full_opts);
        defer res.deinit(gpa);
        var saw_h2s = false;
        var saw_s2h = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .f16_to_f32) saw_h2s = true;
            if (xop == .f32_to_f16) saw_s2h = true;
        }
        try testing.expect(saw_h2s and saw_s2h);
    }

    // 2. SSE4.2 `pcmpgtq` feature gating (`vcmp .sgt .i64` requires `has_sse4_2` or `has_avx2`).
    {
        var f = Func.init("x3_pcmpgtq_gate", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const b = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        const c = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .is_float = false, .cond = @backingInt(ir.ICmpCond.sgt), .elem = .i64, .a = a, .b = b } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_sse4_1 = true }));
        var res = try select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_sse4_1 = true, .has_sse4_2 = true });
        defer res.deinit(gpa);
    }

    // 3. `vptest` fusion (`icmp(.eq, vmovemask(vcmp), 0)`) and `vpandn` fusion (`vbin(.bit_and, vbin(.bit_xor, a, -1), b)`).
    {
        var f = Func.init("x3_vptest_vpandn", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const b = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        const neg1 = try f.addIconst(gpa, bb0, .i32, 0xffff_ffff);
        const all1 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = neg1 } });
        const nota = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i32, .a = a, .b = all1 } });
        const andn = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_and, .elem = .i32, .a = nota, .b = b } });
        const eqv = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .is_float = false, .cond = @backingInt(ir.ICmpCond.eq), .elem = .i8, .a = andn, .b = b } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = eqv } });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = mm, .b = c0 } });
        _ = try f.addRet(gpa, bb0, &.{is_zero});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res = try select(gpa, &f, &cfg, full_opts);
        defer res.deinit(gpa);
        var saw_vpandn = false;
        var saw_vptest = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .vpandn) saw_vpandn = true;
            if (xop == .vptest_setcc) saw_vptest = true;
        }
        try testing.expect(saw_vpandn);
        try testing.expect(saw_vptest);
    }

    // 4. `x86_crc32` memory-operand load fusion (`crc32_mem`) + feature gating (`has_crc32`).
    {
        var f = Func.init("x3_crc32_mem_fuse", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const acc = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(8) } });
        const crc = try f.appendInst(gpa, bb0, .x86_crc32, .i64, .{ .bin = .{ .a = acc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{crc});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var no_crc = full_opts;
        no_crc.has_crc32 = false;
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, no_crc));

        var res = try select(gpa, &f, &cfg, full_opts);
        defer res.deinit(gpa);
        var saw_crc_mem = false;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .crc32_mem) saw_crc_mem = true;
            try testing.expect(xop != .load);
        }
        try testing.expect(saw_crc_mem);
    }

    // 5. Crypto & AVX2 variable shift gating (`has_pclmul`, `has_aes`, `has_vaes`, `has_sha`, `has_avx2`).
    {
        var f = Func.init("x3_vaes_gate", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const b = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const r = try f.appendInst(gpa, bb0, .x86_aes, .v256, .{ .x86_aes = .{ .op = .enc, .imm = 0, .a = a, .b = b } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = r, .off = 64, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var no_vaes = full_opts;
        no_vaes.has_vaes = false;
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, no_vaes));
        var res = try select(gpa, &f, &cfg, full_opts);
        defer res.deinit(gpa);
    }
    {
        var f = Func.init("x3_vshift_var_gate", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const b = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        const r = try f.appendInst(gpa, bb0, .vshift, .v128, .{ .vshift = .{ .op = .shr_s, .elem = .i32, .per_lane = true, .a = a, .cnt = b } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = r, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var no_avx2 = full_opts;
        no_avx2.has_avx2 = false;
        try testing.expectError(error.Unsupported, select(gpa, &f, &cfg, no_avx2));
        var res = try select(gpa, &f, &cfg, full_opts);
        defer res.deinit(gpa);
    }
    {
        var f = Func.init("x3_prefetch_sel", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .prefetch, .void, .{ .prefetch = .{ .ptr = p, .rw = 0, .locality = 3, .cache = 0 } });
        _ = try f.appendInst(gpa, bb0, .prefetch, .void, .{ .prefetch = .{ .ptr = p, .rw = 1, .locality = 3, .cache = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res = try select(gpa, &f, &cfg, full_opts);
        defer res.deinit(gpa);
        var pf_count: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .prefetch_mem) pf_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), pf_count);
    }
}

test "fnv1a opt: br_if_test_reg, mul(x, 2^k - 1) strength reduction, and cross-block index delta peel guard" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `br_if(icmp eq/ne (bit_and(a, b), 0))` lowers to `br_if_test_reg` across
    //    `.i8`/`.i16`/`.i32`/`.i64` with zero `bit_and`; multi-use `bit_and` does NOT fuse.
    {
        const width_cases = [_]struct { ty: ir.ScalarType, cond: ir.ICmpCond }{
            .{ .ty = .i8, .cond = .eq },
            .{ .ty = .i16, .cond = .ne },
            .{ .ty = .i32, .cond = .eq },
            .{ .ty = .i64, .cond = .ne },
        };
        for (width_cases) |wc| {
            var f = Func.init("isel_br_if_test_reg", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const bt = try f.addBlock(gpa);
            const bf = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, wc.ty);
            const b = try f.addBlockParam(gpa, bb0, wc.ty);
            const masked = try f.appendInst(gpa, bb0, .bit_and, wc.ty, .{ .bin = .{ .a = a, .b = b } });
            const zero = try f.addIconst(gpa, bb0, wc.ty, 0);
            const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = wc.cond, .a = masked, .b = zero } });
            _ = try f.addBrIf(gpa, bb0, cond, bt, &.{}, bf, &.{});
            const r1 = try f.addIconst(gpa, bt, .i64, 1);
            _ = try f.addRet(gpa, bt, &.{r1});
            const r0 = try f.addIconst(gpa, bf, .i64, 0);
            _ = try f.addRet(gpa, bf, &.{r0});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{});
            defer res.deinit(gpa);

            var n_test_reg: usize = 0;
            var n_bit_and: usize = 0;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .br_if_test_reg) n_test_reg += 1;
                if (xop == .bit_and) n_bit_and += 1;
            }
            try testing.expectEqual(@as(usize, 1), n_test_reg);
            try testing.expectEqual(@as(usize, 0), n_bit_and);
        }

        // Negative guard: multi-use `bit_and` MUST NOT fuse into `br_if_test_reg`.
        var f = Func.init("isel_br_if_test_reg_multi_use", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bt = try f.addBlock(gpa);
        const bf = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a, .b = b } });
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = zero } });
        _ = try f.addBrIf(gpa, bb0, cond, bt, &.{}, bf, &.{});
        _ = try f.addRet(gpa, bt, &.{masked});
        const r0 = try f.addIconst(gpa, bf, .i64, 0);
        _ = try f.addRet(gpa, bf, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try select(gpa, &f, &cfg, .{});
        defer res.deinit(gpa);

        var n_test_reg: usize = 0;
        var n_bit_and: usize = 0;
        for (res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .br_if_test_reg) n_test_reg += 1;
            if (xop == .bit_and) n_bit_and += 1;
        }
        try testing.expectEqual(@as(usize, 0), n_test_reg);
        try testing.expectEqual(@as(usize, 1), n_bit_and);
    }

    // 2. `mul(x, 2^k - 1)` for `k in 3..31` lowers to `shl_imm` + `sub` (zero `imul_imm`)
    //    on both `.i32` and `.i64`; non-Mersenne constants stay `imul_imm`.
    {
        const cases = [_]struct { ty: ir.ScalarType, imm: u64, expect_reduced: bool }{
            .{ .ty = .i64, .imm = 7, .expect_reduced = true },
            .{ .ty = .i64, .imm = 15, .expect_reduced = true },
            .{ .ty = .i64, .imm = 31, .expect_reduced = true },
            .{ .ty = .i64, .imm = 63, .expect_reduced = true },
            .{ .ty = .i32, .imm = 31, .expect_reduced = true },
            .{ .ty = .i32, .imm = 0x7fff_ffff, .expect_reduced = true },
            .{ .ty = .i64, .imm = 17, .expect_reduced = false },
            .{ .ty = .i64, .imm = 30, .expect_reduced = false },
            .{ .ty = .i64, .imm = @bitCast(@as(i64, -31)), .expect_reduced = false },
        };
        for (cases) |tc| {
            var f = Func.init("isel_mul_mersenne", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, tc.ty);
            const bb0 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, tc.ty);
            const c = try f.addIconst(gpa, bb0, tc.ty, tc.imm);
            const m = try f.appendInst(gpa, bb0, .mul, tc.ty, .{ .bin = .{ .a = x, .b = c } });
            _ = try f.addRet(gpa, bb0, &.{m});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var res = try select(gpa, &f, &cfg, .{});
            defer res.deinit(gpa);

            var n_shl: usize = 0;
            var n_sub: usize = 0;
            var n_imul: usize = 0;
            for (res.vfunc.insts.items) |vi| {
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .shl_imm) n_shl += 1;
                if (xop == .sub) n_sub += 1;
                if (xop == .imul_imm or xop == .imul) n_imul += 1;
            }
            if (tc.expect_reduced) {
                try testing.expectEqual(@as(usize, 1), n_shl);
                try testing.expectEqual(@as(usize, 1), n_sub);
                try testing.expectEqual(@as(usize, 0), n_imul);
            } else {
                try testing.expectEqual(@as(usize, 1), n_imul);
            }
        }
    }

    // 3. Cross-block multi-use `next = add(pos, 1)` MUST NOT be peeled inside
    //    `matchMemAddr(ptr_add(base, next))` in a successor block (keeps `pos` dead
    //    after `next`, allowing in-place `add $1, %pos` coalescing!).
    {
        var f = Func.init("isel_cross_block_index_delta_guard", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const pos = try f.addBlockParam(gpa, bb0, .i64);
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const next = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = pos, .b = one } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{});

        const p = try f.appendInst(gpa, bb1, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = next } });
        const ld = try f.appendInst(gpa, bb1, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const z = try f.appendInst(gpa, bb1, .zext, .i64, .{ .un = .{ .a = ld } });
        const out = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = z, .b = next } });
        _ = try f.addRet(gpa, bb1, &.{out});

        const use_counts = try gpa.alloc(u32, f.insts.items.len);
        defer gpa.free(use_counts);
        @memset(use_counts, 0);
        use_counts[next.index()] = 2;
        use_counts[pos.index()] = 2;

        const addr = @import("isel_match.zig").matchMemAddr(&f, p, 0, use_counts);
        try testing.expect(addr == .sib);
        try testing.expectEqual(next, addr.sib.index);
        try testing.expectEqual(@as(i32, 0), addr.sib.disp);
    }
}
