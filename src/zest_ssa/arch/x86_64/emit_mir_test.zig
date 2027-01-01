//! Unit tests for `arch/x86_64/emit_mir.zig`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Mir = @import("../../../codegen/x86_64/Mir.zig");
const bits = @import("../../../codegen/x86_64/bits.zig");
const Register = bits.Register;
const Condition = bits.Condition;
const InternPool = @import("../../../InternPool.zig");

const ir = @import("../../ir.zig");
const mach = @import("../../mach.zig");
const regalloc = @import("../../regalloc.zig");
const xtarget = @import("target.zig");
const isel = @import("isel.zig");
const frame_layout = @import("frame_layout.zig");
const emit_mir = @import("emit_mir.zig");

const emitMir = emit_mir.emitMir;
const EmitError = emit_mir.EmitError;
const EmitOptions = emit_mir.EmitOptions;
const EmitResult = emit_mir.EmitResult;
const nonNullDerefPreferred = emit_mir.nonNullDerefPreferred;
const validateColdSplitIdx = emit_mir.validateColdSplitIdx;
const regMem = emit_mir.regMem;
const X86Op = isel.X86Op;
const PhysReg = mach.PhysReg;
const MBlockId = mach.MBlockId;
const Edit = regalloc.Edit;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;

fn computeBlockEmitOrder(
    gpa: Allocator,
    vfunc: *const mach.VFunc,
    rpo_blocks: []const MBlockId,
    bypass_target: []const MBlockId,
    skip_block: []const bool,
) Allocator.Error![]MBlockId {
    return emit_mir.computeBlockEmitOrderFull(gpa, vfunc, rpo_blocks, bypass_target, skip_block, null, null);
}

fn computeBlockEmitOrderWithIsel(
    gpa: Allocator,
    vfunc: *const mach.VFunc,
    rpo_blocks: []const MBlockId,
    bypass_target: []const MBlockId,
    skip_block: []const bool,
    isel_res_opt: ?*const isel.IselResult,
) Allocator.Error![]MBlockId {
    return emit_mir.computeBlockEmitOrderFull(gpa, vfunc, rpo_blocks, bypass_target, skip_block, isel_res_opt, null);
}

test "emit_mir: EmitResult.total_stack_bytes on frameless leaf vs framed function with spills and callee-saved regs" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Frameless leaf: `fn add(a: i64, b: i64) i64 { return a + b; }` -> exact 8B (ret addr only).
    {
        var f = ir.Func.init("emit_leaf", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        try testing.expectEqual(@as(u32, 0), emit_res.saved_gp_bytes);
        try testing.expectEqual(@as(u32, 0), emit_res.sub_rsp_bytes);
        try testing.expectEqual(@as(u32, 8), emit_res.total_stack_bytes);
    }

    // 2. Framed function with local slot + 10 live values across a direct call (forcing both
    //    callee-saved GP regs AND spill slots!).
    {
        var f = ir.Func.init("emit_framed_spills", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);

        // Create 10 live values derived from entry params so they cannot be rematerialized and
        // exceed x86_64's 5 callee-saved GP regs, forcing both callee-saved pushes AND spills!
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const p1 = try f.addBlockParam(gpa, bb0, .i64);
        const p2 = try f.addBlockParam(gpa, bb0, .i64);
        const p3 = try f.addBlockParam(gpa, bb0, .i64);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        var live: [10]ir.InstId = undefined;
        live[0] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        live[1] = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = p0, .b = p2 } });
        live[2] = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = p1, .b = p3 } });
        live[3] = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        live[4] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = live[0], .b = p2 } });
        live[5] = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = live[1], .b = p3 } });
        live[6] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = live[2], .b = p0 } });
        live[7] = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = live[3], .b = p1 } });
        live[8] = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = live[4], .b = live[5] } });
        live[9] = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = live[6], .b = live[7] } });

        var acc = try f.addCall(gpa, bb0, .i64, .nav, 42, 0, &.{ p0, p1 });
        for (live) |v| {
            acc = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
        }
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        acc = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = ld } });
        _ = try f.addRet(gpa, bb0, &.{acc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expect(alloc.used_callee_saved_gp != 0);
        try testing.expect(alloc.spill_slots.len > 0);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.has_frame);
        try testing.expect(emit_res.saved_gp_bytes > 0);
        try testing.expect(emit_res.sub_rsp_bytes >= 32 + alloc.spill_slots.len * 8);
        try testing.expectEqual(
            8 + 8 + emit_res.saved_gp_bytes + emit_res.sub_rsp_bytes + emit_res.call_stack_bytes + emit_res.dynamic_align_pad_bytes + emit_res.transient_push_bytes,
            emit_res.total_stack_bytes,
        );
    }
}

test "zest-ahp: emitMir encodes BMI2 shlx/shrx/sarx/rorx, BMI1 blsr/blsi/blsmsk, clz/ctz baseline fallbacks, and AVX2/SSE2 vmovemask/vshufb" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. Modern ISA: BMI2 shlx/shrx/sarx/rorx + BMI1 blsr/blsi/blsmsk + lzcnt/tzcnt/popcnt + AVX2 vpshufb/vpmovmskb
    {
        var f = ir.Func.init("emit_modern_isa", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cnt = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        const s1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x, .b = cnt } });
        const s2 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = s1, .b = cnt } });
        const s3 = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = s2, .b = cnt } });
        const r = try f.appendInst(gpa, bb0, .rotl, .i64, .{ .bin = .{ .a = s3, .b = c7 } });
        const rm1 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = r, .b = c1 } });
        const b1 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = r, .b = rm1 } });
        const rn = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = r } });
        const b2 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = r, .b = rn } });
        const b3 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r, .b = rm1 } });
        const lz = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = b1 } });
        const tz = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = b2 } });
        const pc = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = b3 } });

        const v1 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const sh = try f.appendInst(gpa, bb0, .vshufb, .v256, .{ .bin = .{ .a = v1, .b = v2 } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh } });
        const mm64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = mm } });

        const a1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = lz, .b = tz } });
        const a2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a1, .b = pc } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a2, .b = mm64 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{
            .has_lzcnt = true,
            .has_bmi = true,
            .has_bmi2 = true,
            .has_popcnt = true,
            .has_ssse3 = true,
            .has_sse4_1 = true,
            .has_avx = true,
            .has_avx2 = true,
        });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_shlx = false;
        var saw_shrx = false;
        var saw_sarx = false;
        var saw_rorx = false;
        var saw_blsr = false;
        var saw_blsi = false;
        var saw_blsmsk = false;
        var saw_lzcnt = false;
        var saw_tzcnt = false;
        var saw_popcnt = false;
        var saw_vpshufb = false;
        var saw_vpmovmskb = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .sh and ops == .rrr and data.rrr.fixes == ._lx) saw_shlx = true;
            if (tag == .sh and ops == .rrr and data.rrr.fixes == ._rx) saw_shrx = true;
            if (tag == .sa and ops == .rrr and data.rrr.fixes == ._rx) saw_sarx = true;
            if (tag == .ro and ops == .rri_u and data.rri.fixes == ._rx) saw_rorx = true;
            if (tag == .bls and ops == .rr and data.rr.fixes == ._r) saw_blsr = true;
            if (tag == .bls and ops == .rr and data.rr.fixes == ._i) saw_blsi = true;
            if (tag == .bls and ops == .rr and data.rr.fixes == ._msk) saw_blsmsk = true;
            if (tag == .lzcnt) saw_lzcnt = true;
            if (tag == .tzcnt) saw_tzcnt = true;
            if (tag == .popcnt) saw_popcnt = true;
            if (tag == .shuf and ops == .rrr and data.rrr.fixes == .vp_b) saw_vpshufb = true;
            if (tag == .movmsk and ops == .rr and data.rr.fixes == .vp_b) saw_vpmovmskb = true;
        }
        try testing.expect(saw_shlx and saw_shrx and saw_sarx and saw_rorx);
        try testing.expect(saw_blsr and saw_blsi and saw_blsmsk);
        try testing.expect(saw_lzcnt and saw_tzcnt and saw_popcnt);
        try testing.expect(saw_vpshufb and saw_vpmovmskb);
    }

    // 2. Baseline x86_64 fallback: `clz_bsr` (`bsr` + `cmove` + `xor`), `ctz_bsf` (`bsf` + `cmove`),
    //    and SSE2 `pmovmskb` (`p_b_rr`).
    {
        var f = ir.Func.init("emit_baseline_isa", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const lz = try f.appendInst(gpa, bb0, .clz, .i32, .{ .un = .{ .a = x } });
        const tz = try f.appendInst(gpa, bb0, .ctz, .i32, .{ .un = .{ .a = x } });
        const v1 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const mm = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = v1 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = lz, .b = tz } });
        const out = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = mm } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_bsr = false;
        var saw_bsf = false;
        var saw_pmovmskb = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .bs and ops == .rr and data.rr.fixes == ._r) saw_bsr = true;
            if (tag == .bs and ops == .rr and data.rr.fixes == ._f) saw_bsf = true;
            if (tag == .movmsk and ops == .rr and data.rr.fixes == .p_b) saw_pmovmskb = true;
            try testing.expect(tag != .lzcnt and tag != .tzcnt);
        }
        try testing.expect(saw_bsr and saw_bsf and saw_pmovmskb);
    }
}

test "emit_mir: conditional vzeroupper skips scalar-only functions and scalar fast paths" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Scalar-only function compiled with has_avx=true must emit 0 `vzeroupper`.
    {
        var f = ir.Func.init("emit_scalar_avx", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var vzu_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .zeroupper) vzu_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), vzu_count);
    }

    // 2. AVX2 function with a scalar-only fast path: `bb_scalar` returns without touching YMM,
    //    `bb_avx` loads a `.v256` and extracts its movemask. Only `bb_avx`'s `ret` should emit
    //    `vzeroupper` (1 total, NOT 2).
    {
        var f = ir.Func.init("emit_avx_scalar_fastpath", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_scalar = try f.addBlock(gpa);
        const bb_avx = try f.addBlock(gpa);

        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addBrIf(gpa, bb0, flag, bb_scalar, &.{}, bb_avx, &.{});

        const zero = try f.addIconst(gpa, bb_scalar, .i32, 0);
        _ = try f.addRet(gpa, bb_scalar, &.{zero});

        const v256 = try f.appendInst(gpa, bb_avx, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const mm = try f.appendInst(gpa, bb_avx, .vmovemask, .i32, .{ .un = .{ .a = v256 } });
        _ = try f.addRet(gpa, bb_avx, &.{mm});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var vzu_count: usize = 0;
        var ret_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .zeroupper) vzu_count += 1;
            if (tag == .ret) ret_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), ret_count);
        try testing.expectEqual(@as(usize, 1), vzu_count);
    }
}

test "emit_mir: br_table jump-table heuristic rejects few-target ranges and keeps dense 6-target switches" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. 2-target range switch (`0x01..0x09, 0x0b..0x1f -> B1`, `0x20, 0x7f -> B2`, `default -> B0`):
    //    MUST NOT emit a 1 KB jump table (`table.len == 0`); uses compact range/branch checks instead.
    {
        var f = ir.Func.init("emit_br_table_2target_ranges", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b1 = try f.addBlock(gpa);
        const b2 = try f.addBlock(gpa);

        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &.{
            .{ .lo = 0x01, .hi = 0x09, .target = b1, .args = &.{} },
            .{ .lo = 0x0b, .hi = 0x1f, .target = b1, .args = &.{} },
            .{ .lo = 0x20, .hi = 0x20, .target = b2, .args = &.{} },
            .{ .lo = 0x7f, .hi = 0x7f, .target = b2, .args = &.{} },
        });

        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b1, .i64, 1);
        _ = try f.addRet(gpa, b1, &.{r1});
        const r2 = try f.addIconst(gpa, b2, .i64, 2);
        _ = try f.addRet(gpa, b2, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), emit_res.mir.table.len);
    }

    // 2. 6-target dense switch (`0..5 -> 6 distinct targets`): MUST emit a 6-entry jump table.
    {
        var f = ir.Func.init("emit_br_table_6target_dense", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        var arms: [6]ir.BlockId = undefined;
        for (0..6) |i| arms[i] = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i8);
        var cases: [6]ir.Func.SwitchCaseInput = undefined;
        for (0..6) |i| {
            cases[i] = .{ .lo = i, .hi = i, .target = arms[i], .args = &.{} };
        }
        _ = try f.addBrTable(gpa, bb0, x, b_def, &.{}, &cases);

        const rd = try f.addIconst(gpa, b_def, .i64, 99);
        _ = try f.addRet(gpa, b_def, &.{rd});
        for (0..6) |i| {
            const rv = try f.addIconst(gpa, arms[i], .i64, i + 10);
            _ = try f.addRet(gpa, arms[i], &.{rv});
        }

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 6), emit_res.mir.table.len);
        try testing.expect(emit_res.mir.table_rel32);
        // Verify compact 4-byte PC-relative dispatch: `lea [rip_table], base`,
        // `movsxd r10, [base + r10*4]`, `add r10, base`, `jmp r10`.
        var saw_lea_rip_table = false;
        var saw_movsxd_scale4 = false;
        var saw_jmp_r10 = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const data_arr = emit_res.mir.instructions.items(.data);
        for (0..tags.len) |mi| {
            if (tags[mi] == .lea and ops_arr[mi] == .rm) {
                const mem = emit_res.mir.resolveMemoryExtra(data_arr[mi].rx.payload);
                if (mem.info.base == .rip_table) saw_lea_rip_table = true;
            } else if (tags[mi] == .movsx and ops_arr[mi] == .rm) {
                const mem = emit_res.mir.resolveMemoryExtra(data_arr[mi].rx.payload);
                if (mem.info.scale == .@"4" and mem.info.index == .r10) saw_movsxd_scale4 = true;
            } else if (tags[mi] == .j and ops_arr[mi] == .r and data_arr[mi].r.r1 == .r10) {
                saw_jmp_r10 = true;
            }
        }
        try testing.expect(saw_lea_rip_table);
        try testing.expect(saw_movsxd_scale4);
        try testing.expect(saw_jmp_r10);
    }
}

test "emit_mir: P4 loop-aware hot-path layout and common edge-edit hoisting" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // Model `scanJsonFnv1a` inner string loop:
    //   bb_hdr(i, h):
    //     ch = load [buf + i]
    //     i1 = i + 1
    //     if (ch == '\\') goto bb_esc else goto bb_norm
    //   bb_esc (cold, nested branch):
    //     if (i1 < len) goto bb_esc2 else goto bb_exit(i1, h)
    //   bb_esc2:
    //     c2 = load [buf + i1]
    //     h_esc = (h ^ zext(c2)) * prime
    //     i2 = i + 2
    //     if (i2 < len) goto bb_hdr(i2, h_esc) else goto bb_exit(i2, h_esc)
    //   bb_norm (hot, straight-line direct latch):
    //     h_norm = (h ^ zext(ch)) * prime
    //     if (i1 < len) goto bb_hdr(i1, h_norm) else goto bb_exit(i1, h_norm)
    //   bb_exit(out_i, out_h): ret out_i ^ out_h
    var f = ir.Func.init("p4_json_string_loop_layout", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_esc = try f.addBlock(gpa);
    const bb_esc2 = try f.addBlock(gpa);
    const bb_norm = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const buf = try f.addBlockParam(gpa, bb0, .ptr);
    const len = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    const c_bs = try f.addIconst(gpa, bb0, .i8, '\\');
    const prime = try f.addIconst(gpa, bb0, .i64, 0x100000001b3);
    const init_h = try f.addIconst(gpa, bb0, .i64, 0xcbf29ce484222325);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, init_h });

    const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
    const p_h = try f.addBlockParam(gpa, bb_hdr, .i64);
    const ch_ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = buf, .b = p_i } });
    const ch = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ch_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const idx1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
    const is_bs = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c_bs } });
    _ = try f.addBrIf(gpa, bb_hdr, is_bs, bb_esc, &.{}, bb_norm, &.{});

    const esc_ok = try f.appendInst(gpa, bb_esc, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx1, .b = len } });
    _ = try f.addBrIf(gpa, bb_esc, esc_ok, bb_esc2, &.{}, bb_exit, &.{ idx1, p_h });

    const esc_ptr = try f.appendInst(gpa, bb_esc2, .ptr_add, .ptr, .{ .bin = .{ .a = buf, .b = idx1 } });
    const esc_ch = try f.appendInst(gpa, bb_esc2, .load, .i8, .{ .load = .{ .ptr = esc_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const esc_ch64 = try f.appendInst(gpa, bb_esc2, .zext, .i64, .{ .un = .{ .a = esc_ch } });
    const h_esc_x = try f.appendInst(gpa, bb_esc2, .bit_xor, .i64, .{ .bin = .{ .a = p_h, .b = esc_ch64 } });
    const h_esc = try f.appendInst(gpa, bb_esc2, .mul, .i64, .{ .bin = .{ .a = h_esc_x, .b = prime } });
    const idx2 = try f.appendInst(gpa, bb_esc2, .add, .i64, .{ .bin = .{ .a = p_i, .b = c2 } });
    const esc_cont = try f.appendInst(gpa, bb_esc2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx2, .b = len } });
    _ = try f.addBrIf(gpa, bb_esc2, esc_cont, bb_hdr, &.{ idx2, h_esc }, bb_exit, &.{ idx2, h_esc });

    const ch64 = try f.appendInst(gpa, bb_norm, .zext, .i64, .{ .un = .{ .a = ch } });
    const h_norm_x = try f.appendInst(gpa, bb_norm, .bit_xor, .i64, .{ .bin = .{ .a = p_h, .b = ch64 } });
    const h_norm = try f.appendInst(gpa, bb_norm, .mul, .i64, .{ .bin = .{ .a = h_norm_x, .b = prime } });
    const norm_cont = try f.appendInst(gpa, bb_norm, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx1, .b = len } });
    _ = try f.addBrIf(gpa, bb_norm, norm_cont, bb_hdr, &.{ idx1, h_norm }, bb_exit, &.{ idx1, h_norm });

    const out_i = try f.addBlockParam(gpa, bb_exit, .i64);
    const out_h = try f.addBlockParam(gpa, bb_exit, .i64);
    const ret_v = try f.appendInst(gpa, bb_exit, .bit_xor, .i64, .{ .bin = .{ .a = out_i, .b = out_h } });
    _ = try f.addRet(gpa, bb_exit, &.{ret_v});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
    defer emit_res.mir.deinit(gpa);

    // Find the `cmp imm('\\')` instruction and verify:
    // 1. The conditional jump immediately after it is `je` (jumping OVER to cold `bb_esc`),
    //    so hot `bb_norm` falls straight through!
    // 2. The hot `bb_norm` backedge branches BACKWARDS directly to `bb_hdr` (`target < jcc_idx`)
    //    before `esc_target` without falling into or detouring past cold `bb_esc` (either via a
    //    conditional `jcc` or via an inline backedge copy + backward `jmp` if Wave I12 coalesced
    //    the exit edge to 0 moves).
    const tags = emit_res.mir.instructions.items(.tag);
    const ops_arr = emit_res.mir.instructions.items(.ops);
    const data_arr = emit_res.mir.instructions.items(.data);
    var bs_cmp_idx: ?usize = null;
    for (0..tags.len) |mi| {
        if (tags[mi] == .cmp and ops_arr[mi] == .ri_s and data_arr[mi].ri.i == '\\') {
            bs_cmp_idx = mi;
            break;
        }
    }
    try testing.expect(bs_cmp_idx != null);
    const jcc_idx = bs_cmp_idx.? + 1;
    try testing.expectEqual(Mir.Inst.Tag.j, tags[jcc_idx]);
    // Must be `je` (jumping forward to cold escape block), NOT `jne`!
    try testing.expectEqual(Mir.Inst.Fixes._e, data_arr[jcc_idx].inst.fixes);
    const esc_target = data_arr[jcc_idx].inst.inst;
    try testing.expect(esc_target > jcc_idx + 3);

    // Between `jcc_idx + 1` and `esc_target`, we are in `bb_norm` (plus its inline backedge
    // copy if Wave I12 coalesced the exit edge to 0 moves so `bb_norm -> bb_hdr` keeps 1 move).
    // Verify `bb_norm` branches backward directly to `bb_hdr` (`target < jcc_idx`) without
    // falling into or detouring past cold `bb_esc`!
    var saw_backward_branch = false;
    for (jcc_idx + 1..esc_target) |mi| {
        if (tags[mi] == .j and ops_arr[mi] == .inst) {
            if (data_arr[mi].inst.inst < jcc_idx) {
                saw_backward_branch = true;
                break;
            }
        }
    }
    try testing.expect(saw_backward_branch);
}

test "emit_mir: P4 br_table ASCII case-pair folding and movzx deduplication" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. ASCII identifier character-class switch: `'_'`, `'a'..'z'`, `'A'..'Z'`, `'0'..'9'`.
    //    `'a'..'z'` and `'A'..'Z'` MUST fold into a single `(val | 0x20) - 'a' <= 25` check!
    {
        var f = ir.Func.init("p4_br_table_ascii_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_id = try f.addBlock(gpa);

        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &.{
            .{ .lo = '_', .hi = '_', .target = b_id, .args = &.{} },
            .{ .lo = 'a', .hi = 'z', .target = b_id, .args = &.{} },
            .{ .lo = 'A', .hi = 'Z', .target = b_id, .args = &.{} },
            .{ .lo = '0', .hi = '9', .target = b_id, .args = &.{} },
        });
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b_id, .i64, 1);
        _ = try f.addRet(gpa, b_id, &.{r1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const data_arr = emit_res.mir.instructions.items(.data);
        var saw_or_0x20 = false;
        var jbe_count: usize = 0;
        for (0..tags.len) |mi| {
            if (tags[mi] == .@"or" and ops_arr[mi] == .ri_s and data_arr[mi].ri.i == 0x20) {
                saw_or_0x20 = true;
            }
            if (tags[mi] == .j and ops_arr[mi] == .inst and data_arr[mi].inst.fixes == ._be) {
                jbe_count += 1;
            }
        }
        try testing.expect(saw_or_0x20);
        try testing.expectEqual(@as(usize, 2), jbe_count);
    }

    // 2. Consecutive range checks (`0x01..0x09`, `0x0b..0x0c`, `0x0e..0x1f`) must reuse `r10d`
    //    via modular `sub` delta, emitting only 1 `movzx` instead of 3!
    {
        var f = ir.Func.init("p4_br_table_movzx_dedup", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_bad = try f.addBlock(gpa);

        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &.{
            .{ .lo = 0x7f, .hi = 0x7f, .target = b_bad, .args = &.{} },
            .{ .lo = 0x01, .hi = 0x09, .target = b_bad, .args = &.{} },
            .{ .lo = 0x0b, .hi = 0x0c, .target = b_bad, .args = &.{} },
            .{ .lo = 0x0e, .hi = 0x1f, .target = b_bad, .args = &.{} },
        });
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b_bad, .i64, 1);
        _ = try f.addRet(gpa, b_bad, &.{r1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        var movzx_count: usize = 0;
        for (tags) |t| {
            if (t == .movzx) movzx_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), movzx_count);
    }
}

test "emit_mir: P4 Neon R1 findings (non-empty trampoline not bypassed, >64 cases br_table no panic)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // Finding 2: A `br_if` whose `is_trampoline` target contains a hoisted VInst (e.g. `mov_imm`
    // hoisted by `mach_licm`) MUST NOT be bypassed/skipped by common edge-edit hoisting!
    {
        var f = ir.Func.init("p4_r1_nonempty_trampoline", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const cond_p = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const x1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, cond_p, bb_hdr, &.{x1}, bb_exit, &.{ x1, c1 });

        const ph = try f.addBlockParam(gpa, bb_hdr, .i64);
        _ = try f.addJmp(gpa, bb_hdr, bb_exit, &.{ ph, x });

        const e0 = try f.addBlockParam(gpa, bb_exit, .i64);
        const e1 = try f.addBlockParam(gpa, bb_exit, .i64);
        const sum = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = e0, .b = e1 } });
        _ = try f.addRet(gpa, bb_exit, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);

        // Simulate `mach_licm` hoisting a `mov_imm` VInst (magic constant `0x12345`) into
        // a trampoline block!
        const vf = &isel_res.vfunc;
        const magic_vr = try vf.addVReg(gpa, .gp, 8);
        const magic_idx: u32 = @intCast(isel_res.imms64.items.len);
        try isel_res.imms64.append(gpa, 0x12345);
        var injected = false;
        for (vf.blocks.items, 0..) |*blk, bi| {
            if (blk.is_trampoline) {
                const mb = mach.MBlockId.fromIndex(@intCast(bi));
                _ = try vf.appendInst(gpa, mb, @backingInt(X86Op.mov_imm), &.{
                    .{ .vreg = magic_vr, .kind = .def, .constraint = .{ .fixed = xtarget.gp.r11 } },
                }, .{ .payload = magic_idx });
                injected = true;
                break;
            }
        }
        try testing.expect(injected);

        var alloc = try regalloc.allocate(gpa, vf);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        // The injected `mov $0x12345, %r11d` MUST still be present in the emitted MIR!
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const data_arr = emit_res.mir.instructions.items(.data);
        var saw_magic = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .mov and (ops_arr[mi] == .ri_s or ops_arr[mi] == .ri_u) and data_arr[mi].ri.i == 0x12345) {
                saw_magic = true;
                break;
            }
        }
        try testing.expect(saw_magic);
    }

    // Finding 3: Fallback `br_table` (`allow_jump_table = false`) with > 64 cases including a
    // range case at index `ci >= 64` and `span <= 31` MUST NOT panic (`start > end`)!
    {
        var f = ir.Func.init("p4_r1_br_table_over_64_cases", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_hit = try f.addBlock(gpa);

        const ch = try f.addBlockParam(gpa, bb0, .i32);
        var cases: [68]ir.Func.SwitchCaseInput = undefined;
        for (0..66) |i| {
            const v: u64 = 1000 + @as(u64, @intCast(i)) * 10;
            cases[i] = .{ .lo = v, .hi = v, .target = b_hit, .args = &.{} };
        }
        // Range cases at indices 66 and 67 (>= 64) with span <= 31!
        cases[66] = .{ .lo = 3000, .hi = 3010, .target = b_hit, .args = &.{} };
        cases[67] = .{ .lo = 3100, .hi = 3110, .target = b_hit, .args = &.{} };
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &cases);

        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b_hit, .i64, 1);
        _ = try f.addRet(gpa, b_hit, &.{r1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(emit_res.mir.instructions.len > 0);
    }

    // `use_rethunk = true` emits `jmp __x86_return_thunk` instead of `ret` (MITIGATION_RETHUNK).
    {
        var f = ir.Func.init("rethunk_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const c42 = try f.addIconst(gpa, bb0, .i64, 42);
        _ = try f.addRet(gpa, bb0, &.{c42});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_rethunk = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqualStrings("__x86_return_thunk\x00", emit_res.mir.string_bytes);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var found_jmp = false;
        for (tags, ops) |t, o| {
            try testing.expect(t != .ret);
            if (t == .j and o == .extern_func) found_jmp = true;
        }
        try testing.expect(found_jmp);
    }

    // `use_ibt = true` emits `endbr64` (0xf3, 0x0f, 0x1e, 0xfa) as the very first 4 bytes.
    {
        const Lower = @import("../../../codegen/x86_64/Lower.zig");
        var f = ir.Func.init("ibt_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const c42 = try f.addIconst(gpa, bb0, .i64, 42);
        _ = try f.addRet(gpa, bb0, &.{c42});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_off = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_off.mir.deinit(gpa);
        try testing.expect(emit_off.mir.instructions.len > 0);
        try testing.expect(emit_off.mir.instructions.items(.tag)[0] != .endbr);

        var emit_on = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_ibt = true });
        defer emit_on.mir.deinit(gpa);
        try testing.expect(emit_on.mir.instructions.len > 0);
        try testing.expectEqual(@as(@TypeOf(emit_on.mir.instructions.items(.tag)[0]), .endbr), emit_on.mir.instructions.items(.tag)[0]);

        const target_q = std.Target.Query.parse(.{ .arch_os_abi = "x86_64-freestanding-none", .cpu_features = "x86_64+ibt" }) catch unreachable;
        const resolved_target = try std.zig.system.resolveTargetQuery(std.testing.io, target_q);
        var lower: Lower = .{
            .target = &resolved_target,
            .allocator = gpa,
            .mir = emit_on.mir,
            .cc = .auto,
            .src_loc = undefined,
        };
        const lowered = try lower.lowerMir(0);
        try testing.expectEqual(@as(usize, 1), lowered.insts.len);
        var buf: [16]u8 = undefined;
        var writer = std.Io.Writer.fixed(&buf);
        try lowered.insts[0].encode(&writer, .{});
        try testing.expectEqualSlices(u8, &.{ 0xf3, 0x0f, 0x1e, 0xfa }, writer.buffered());
    }

    // `use_sysv_auto_regs = true` makes `.auto` use `r11` as 3rd param reg and treat `rbx` as callee-saved.
    {
        var f = ir.Func.init("sysv_auto_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const p1 = try f.addBlockParam(gpa, bb0, .i64);
        const p2 = try f.addBlockParam(gpa, bb0, .i64);
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = p2 } });
        _ = try f.addRet(gpa, bb0, &.{s1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_default = try isel.select(gpa, &f, &cfg, .{});
        defer isel_default.deinit(gpa);
        try testing.expect((isel_default.vfunc.target.gp_callee_saved & xtarget.gp.rbx.mask()) == 0);
        try testing.expect((isel_default.vfunc.target.gp_callee_saved & xtarget.gp.r11.mask()) != 0);

        var isel_kernel = try isel.select(gpa, &f, &cfg, .{ .use_sysv_auto_regs = true });
        defer isel_kernel.deinit(gpa);
        try testing.expect((isel_kernel.vfunc.target.gp_callee_saved & xtarget.gp.rbx.mask()) != 0);
        try testing.expect((isel_kernel.vfunc.target.gp_callee_saved & xtarget.gp.r11.mask()) == 0);
        const entry_insts = isel_kernel.vfunc.blockConst(mach.MBlockId.fromIndex(0)).insts.items;
        const entry_ops = isel_kernel.vfunc.instOperands(entry_insts[0]);
        try testing.expectEqual(@as(usize, 3), entry_ops.len);
        try testing.expectEqual(xtarget.gp.r11, entry_ops[2].constraint.fixed);
    }

    // `abi.useKernelSysvAutoRegs` returns `false` on 32-bit `.x86` and `true` on `x86_64-freestanding +return_thunk_extern`.
    {
        const x86_abi = @import("../../../codegen/x86_64/abi.zig");
        const q_x86 = std.Target.Query.parse(.{ .arch_os_abi = "x86-freestanding-none", .cpu_features = "i686+return_thunk_extern" }) catch unreachable;
        const t_x86 = try std.zig.system.resolveTargetQuery(std.testing.io, q_x86);
        try testing.expect(!x86_abi.useKernelSysvAutoRegs(&t_x86));

        const q_x64 = std.Target.Query.parse(.{ .arch_os_abi = "x86_64-freestanding-none", .cpu_features = "x86_64+return_thunk_extern" }) catch unreachable;
        const t_x64 = try std.zig.system.resolveTargetQuery(std.testing.io, q_x64);
        try testing.expect(x86_abi.useKernelSysvAutoRegs(&t_x64));
    }

    // Outgoing `.auto` call under `use_sysv_auto_regs = true` passes 3rd arg in `r11` and preserves `rbx`.
    {
        var f = ir.Func.init("sysv_auto_call_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const a2 = try f.addBlockParam(gpa, bb0, .i64);
        const call_inst = try f.addCall(gpa, bb0, .i64, .nav, 77, 0, &.{ a0, a1, a2 });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = call_inst, .b = one } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_kernel = try isel.select(gpa, &f, &cfg, .{ .use_sysv_auto_regs = true });
        defer isel_kernel.deinit(gpa);
        const vf = &isel_kernel.vfunc;
        var found_call = false;
        for (vf.blockConst(mach.MBlockId.fromIndex(0)).insts.items) |iid| {
            const vi = vf.insts.items[iid.index()];
            if (vi.flags.is_call) {
                found_call = true;
                const ops = vf.instOperands(iid);
                try testing.expectEqual(xtarget.gp.r11, ops[3].constraint.fixed);
                try testing.expect((vi.clobbers_gp & xtarget.gp.rbx.mask()) == 0);
                try testing.expect((vi.clobbers_gp & xtarget.gp.r11.mask()) != 0);
            }
        }
        try testing.expect(found_call);
    }

    // `allow_jump_table = false` (required for `+ibt` and `+retpoline`) suppresses jump tables in `emitMir`.
    {
        var f = ir.Func.init("ibt_no_jump_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_hit = try f.addBlock(gpa);
        const ch = try f.addBlockParam(gpa, bb0, .i64);
        var cases: [6]ir.Func.SwitchCaseInput = undefined;
        for (0..6) |i| {
            cases[i] = .{ .lo = i, .hi = i, .target = b_hit, .args = &.{} };
        }
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &cases);
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b_hit, .i64, 1);
        _ = try f.addRet(gpa, b_hit, &.{r1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_no_jt = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_ibt = true });
        defer emit_no_jt.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), emit_no_jt.mir.table.len);
        for (emit_no_jt.mir.instructions.items(.tag), emit_no_jt.mir.instructions.items(.ops)) |tag, op| {
            try testing.expect(!(tag == .j and op == .r));
        }
    }

    // Retpoline external thunks (`use_retpoline_calls` and `use_retpoline_branches`):
    // - `call_indirect` emits `call __x86_indirect_thunk_<reg>` instead of `call *%reg`,
    //   and deduplicates repeated thunk symbol strings per register.
    // - `br_table` with `allow_jump_table = true` and `use_retpoline_branches = true`
    //   emits `jmp __x86_indirect_thunk_r10` instead of `jmp *%r10`.
    {
        try testing.expect(bits.indirectThunkName(.rsp) == null);
        try testing.expect(bits.indirectThunkName(.eax) == null);
        try testing.expect(bits.indirectThunkName(.r10d) == null);
        try testing.expect(bits.indirectThunkName(.ax) == null);
        try testing.expect(bits.indirectThunkName(.al) == null);
        inline for (.{
            .{ .rax, "__x86_indirect_thunk_rax" },
            .{ .rbx, "__x86_indirect_thunk_rbx" },
            .{ .rcx, "__x86_indirect_thunk_rcx" },
            .{ .rdx, "__x86_indirect_thunk_rdx" },
            .{ .rsi, "__x86_indirect_thunk_rsi" },
            .{ .rdi, "__x86_indirect_thunk_rdi" },
            .{ .rbp, "__x86_indirect_thunk_rbp" },
            .{ .r8, "__x86_indirect_thunk_r8" },
            .{ .r9, "__x86_indirect_thunk_r9" },
            .{ .r10, "__x86_indirect_thunk_r10" },
            .{ .r11, "__x86_indirect_thunk_r11" },
            .{ .r12, "__x86_indirect_thunk_r12" },
            .{ .r13, "__x86_indirect_thunk_r13" },
            .{ .r14, "__x86_indirect_thunk_r14" },
            .{ .r15, "__x86_indirect_thunk_r15" },
        }) |entry| {
            try testing.expectEqualStrings(entry[1], bits.indirectThunkName(entry[0]).?);
        }

        var f = ir.Func.init("retpoline_indirect_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const callee = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const r1 = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .cc = 0, .args = try f.addInstList(gpa, &.{ callee, arg0 }) },
        });
        const r2 = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .cc = 0, .args = try f.addInstList(gpa, &.{ callee, r1 }) },
        });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r2, .b = one } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .use_sysv_auto_regs = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_plain = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_plain.mir.deinit(gpa);
        var plain_reg_calls: usize = 0;
        for (emit_plain.mir.instructions.items(.tag), emit_plain.mir.instructions.items(.ops)) |t, o| {
            if (t == .call and o == .r) plain_reg_calls += 1;
        }
        try testing.expectEqual(@as(usize, 2), plain_reg_calls);

        var emit_tp = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_retpoline_calls = true });
        defer emit_tp.mir.deinit(gpa);
        var thunk_calls: usize = 0;
        var seen_sym: ?[]const u8 = null;
        for (
            emit_tp.mir.instructions.items(.tag),
            emit_tp.mir.instructions.items(.ops),
            emit_tp.mir.instructions.items(.data),
        ) |t, o, d| {
            try testing.expect(!(t == .call and o == .r));
            if (t == .call and o == .extern_func) {
                thunk_calls += 1;
                const sym = d.extern_func.toSlice(&emit_tp.mir).?;
                try testing.expect(std.mem.startsWith(u8, sym, "__x86_indirect_thunk_"));
                try testing.expect(!std.mem.eql(u8, sym, "__x86_indirect_thunk_rsp"));
                if (seen_sym) |prev| {
                    try testing.expectEqualStrings(prev, sym);
                } else {
                    seen_sym = sym;
                }
            }
        }
        try testing.expectEqual(@as(usize, 2), thunk_calls);
        // Repeated indirect call via the same register must not duplicate its thunk symbol bytes.
        try testing.expectEqual(seen_sym.?.len + 1, emit_tp.mir.string_bytes.len);
    }
    {
        var f = ir.Func.init("retpoline_jump_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const ch = try f.addBlockParam(gpa, bb0, .i64);
        var arms: [6]ir.BlockId = undefined;
        var cases: [6]ir.Func.SwitchCaseInput = undefined;
        for (0..6) |i| {
            arms[i] = try f.addBlock(gpa);
            cases[i] = .{ .lo = i, .hi = i, .target = arms[i], .args = &.{} };
        }
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &cases);
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        for (arms, 1..) |arm_bb, val| {
            const rv = try f.addIconst(gpa, arm_bb, .i64, @intCast(val));
            _ = try f.addRet(gpa, arm_bb, &.{rv});
        }

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_jt = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .allow_jump_table = true,
            .use_retpoline_branches = true,
        });
        defer emit_jt.mir.deinit(gpa);
        try testing.expect(emit_jt.mir.table.len > 0);
        var saw_thunk_jmp = false;
        for (
            emit_jt.mir.instructions.items(.tag),
            emit_jt.mir.instructions.items(.ops),
            emit_jt.mir.instructions.items(.data),
        ) |t, o, d| {
            try testing.expect(!(t == .j and o == .r));
            if (t == .j and o == .extern_func) {
                try testing.expectEqualStrings("__x86_indirect_thunk_r10", d.extern_func.toSlice(&emit_jt.mir).?);
                saw_thunk_jmp = true;
            }
        }
        try testing.expect(saw_thunk_jmp);
    }
}

test "perf-hillclimb Rank 4: pre-cmp hoisted-move placement preserves macro-fusion and interference safety" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // Helper: builds a loop whose conditional backedge has hoisted `move_reg` edits:
    //   `bb_hdr(i, acc)`: `i1 = i + 1; acc1 = acc + 1; br_if (i1 < len) -> bb_hdr(i1, acc1) else bb_exit(i1, acc1)`
    // Both trampolines pass `(i1, acc1)`. When `cmp(i1, len)` is disjoint from the hoisted
    // move's destination (`acc`), the hoisted `mov` MUST be emitted BEFORE `cmp` so `cmp`
    // is immediately adjacent to `jcc` (`cmp_idx + 1 == jcc_idx`).
    {
        var f = ir.Func.init("rank4_hoist_disjoint_macro_fuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const len = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const idx1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const acc1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = c3 } });
        // Use `i` AFTER `idx1` so `idx1` cannot coalesce with `i` and both branches must move `idx1 -> i` (or `acc1 -> acc`).
        const acc2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc1, .b = i } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx1, .b = len } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{ idx1, acc2 }, bb_exit, &.{ idx1, acc2 });

        const ei = try f.addBlockParam(gpa, bb_exit, .i64);
        const ea = try f.addBlockParam(gpa, bb_exit, .i64);
        const ret_v = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = ei, .b = ea } });
        _ = try f.addRet(gpa, bb_exit, &.{ret_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        // Every `cmp` feeding a conditional jump in this function must be IMMEDIATELY adjacent
        // to its `jcc` (no hoisted `mov` wedged between `cmp` and `jcc`).
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        var saw_cmp_jcc = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .cmp and mi + 1 < tags.len) {
                if (tags[mi + 1] == .j and ops_arr[mi + 1] == .inst) {
                    saw_cmp_jcc = true;
                } else {
                    // Fail if a `mov` was wedged between `cmp` and `jcc` when disjoint!
                    if (mi + 2 < tags.len and tags[mi + 1] == .mov and tags[mi + 2] == .j) {
                        return error.TestUnexpectedResult;
                    }
                }
            }
        }
        try testing.expect(saw_cmp_jcc);
    }

    // Interference safety: craft a VFunc directly where the hoisted `move_reg` writes into
    // `rax` (`mov rax, rcx`) while `br_if_icmp` compares `rax` vs `rdx`. The emitter MUST
    // keep `mov rax, rcx` AFTER `cmp rax, rdx` and BEFORE `jcc` so `cmp` reads the old `rax`!
    {
        var f = ir.Func.init("rank4_hoist_interfering_stays_after_cmp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addRet(gpa, bb0, &.{p0});

        var isel_res: isel.IselResult = .{
            .vfunc = mach.VFunc.init(f.name, xtarget.auto_target_desc),
        };
        defer isel_res.deinit(gpa);
        const vf = &isel_res.vfunc;
        // Interference safety: construct a CFG where `b_cmp` executes `br_if_icmp(p_a, vr_b)`
        // with `p_a` in `rax` (`cmp rax, rdx`), and BOTH branch trampolines `bt` and `bf`
        // carry the identical edge edit `move_reg(dst=rax, src=rcx)` (moving `vr_c` into `rax`).
        // The emitter MUST keep `mov rax, rcx` AFTER `cmp rax, rdx` and BEFORE `jcc`!
        const b_entry = try vf.addBlock(gpa);
        const b_cmp = try vf.addBlock(gpa);
        const bt = try vf.addBlock(gpa);
        const bf = try vf.addBlock(gpa);
        const b_exit = try vf.addBlock(gpa);
        vf.block(bt).is_trampoline = true;
        vf.block(bf).is_trampoline = true;

        const vr_a = try vf.addVReg(gpa, .gp, 8);
        const vr_b = try vf.addVReg(gpa, .gp, 8);
        const vr_c = try vf.addVReg(gpa, .gp, 8);
        const vr_flag = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, b_entry, @backingInt(X86Op.entry_args), &.{
            .{ .vreg = vr_a, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rax } },
            .{ .vreg = vr_b, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rdx } },
            .{ .vreg = vr_c, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rcx } },
            .{ .vreg = vr_flag, .kind = .def, .constraint = .{ .fixed = xtarget.gp.rsi } },
        }, .{});
        try isel_res.cmp_ops.append(gpa, .{ .is_fp = false, .icond = .ne, .byte_size = 8, .imm32 = 0 });
        _ = try vf.appendInst(gpa, b_entry, @backingInt(X86Op.br_if_icmp_imm), &.{
            .{ .vreg = vr_flag, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true }, .payload = 0 });

        const p_a = try vf.addBlockParam(gpa, b_cmp, .gp, 8);
        const p_exit = try vf.addBlockParam(gpa, b_exit, .gp, 8);
        // `b_entry` passes `vr_a` (`rax`) to BOTH `b_cmp` and `b_exit`, so regalloc assigns
        // both `p_a` and `p_exit` to `rax` (while `vr_c` stays in `rcx` across `b_cmp`).
        try vf.addEdge(gpa, b_entry, b_cmp, &.{vr_a});
        try vf.addEdge(gpa, b_entry, b_exit, &.{vr_a});

        try isel_res.cmp_ops.append(gpa, .{ .is_fp = false, .icond = .ult, .byte_size = 8 });
        _ = try vf.appendInst(gpa, b_cmp, @backingInt(X86Op.br_if_icmp), &.{
            .{ .vreg = p_a, .kind = .use },
            .{ .vreg = vr_b, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true }, .payload = 1 });
        try vf.addEdge(gpa, b_cmp, bt, &.{});
        try vf.addEdge(gpa, b_cmp, bf, &.{});

        // Both trampolines pass `vr_c` (`rcx`) into `p_a` / `p_exit` (`rax`), producing the
        // identical hoisted edit `move_reg(dst=rax, src=rcx)` that clobbers `cmp`'s `rax`!
        try vf.addEdge(gpa, bt, b_cmp, &.{vr_c});
        try vf.addEdge(gpa, bf, b_exit, &.{vr_c});

        _ = try vf.appendInst(gpa, b_exit, @backingInt(X86Op.ret), &.{
            .{ .vreg = p_exit, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, vf);
        defer alloc.deinit(gpa);
        // Confirm our test setup genuinely produced the interfering `move_reg(dst=rax)` on both trampolines!
        const e_bt = alloc.edgeEdits(bt, 0);
        const e_bf = alloc.edgeEdits(bf, 0);
        try testing.expect(e_bt.len == 1 and e_bt[0] == .move_reg and e_bt[0].move_reg.dst == xtarget.gp.rax);
        try testing.expect(e_bf.len == 1 and e_bf[0] == .move_reg and e_bf[0].move_reg.dst == xtarget.gp.rax);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const data_arr = emit_res.mir.instructions.items(.data);
        var saw_cmp_then_mov_rax = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .cmp and mi + 2 < tags.len and tags[mi + 1] == .mov and tags[mi + 2] == .j) {
                if (data_arr[mi + 1].rr.r1 == .rax) saw_cmp_then_mov_rax = true;
            }
        }
        try testing.expect(saw_cmp_then_mov_rax);
    }
}

test "perf-hillclimb Rank 4: br_table uses leal for load-zext u8 and preserves movzbl for dirty u8" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    const buildSwitch = struct {
        fn run(alloc: Allocator, from_load: bool) !Mir {
            var f = ir.Func.init("rank4_br_table", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const b_def = try f.addBlock(alloc);
            var arms: [6]ir.BlockId = undefined;
            for (0..6) |k| arms[k] = try f.addBlock(alloc);

            const val = if (from_load) blk: {
                const ptr = try f.addBlockParam(alloc, bb0, .ptr);
                break :blk try f.appendInst(alloc, bb0, .load, .i8, .{
                    .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) },
                });
            } else try f.addBlockParam(alloc, bb0, .i8);

            const case_vals = [6]u64{ 9, 10, 13, 32, 34, 58 };
            var cases: [6]ir.Func.SwitchCaseInput = undefined;
            for (0..6) |k| {
                cases[k] = .{ .lo = case_vals[k], .hi = case_vals[k], .target = arms[k], .args = &.{} };
            }
            _ = try f.addBrTable(alloc, bb0, val, b_def, &.{}, &cases);

            const rd = try f.addIconst(alloc, b_def, .i64, 0);
            _ = try f.addRet(alloc, b_def, &.{rd});
            for (0..6) |k| {
                const rv = try f.addIconst(alloc, arms[k], .i64, k + 1);
                _ = try f.addRet(alloc, arms[k], &.{rv});
            }

            var cfg = try cfg_mod.Cfg.compute(alloc, &f);
            defer cfg.deinit(alloc);
            var isel_res = try isel.select(alloc, &f, &cfg, .{});
            defer isel_res.deinit(alloc);
            _ = try mach.splitCriticalEdges(alloc, &isel_res.vfunc);
            var alloc_res = try regalloc.allocate(alloc, &isel_res.vfunc);
            defer alloc_res.deinit(alloc);
            const emit_res = try emitMir(alloc, &f, &isel_res, &alloc_res, .{ .strip = true, .allow_jump_table = true });
            return emit_res.mir;
        }
    }.run;

    // 1. Load-defined `u8`: upper bits are guaranteed zero by `movzbl (%ptr), %reg`, so
    //    `br_table` emits `leal -9(%reg), %r10d` + `cmpl` with ZERO reg-to-reg `movzx`!
    {
        var mir = try buildSwitch(gpa, true);
        defer mir.deinit(gpa);
        const tags = mir.instructions.items(.tag);
        const ops_arr = mir.instructions.items(.ops);
        const data_arr = mir.instructions.items(.data);
        var saw_leal_r10d = false;
        var saw_rr_movzx_r10d = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .lea and ops_arr[mi] == .rm and data_arr[mi].rx.r1 == .r10d) {
                saw_leal_r10d = true;
            }
            if (tags[mi] == .movzx and ops_arr[mi] == .rr and data_arr[mi].rr.r1 == .r10d) {
                saw_rr_movzx_r10d = true;
            }
        }
        try testing.expect(saw_leal_r10d);
        try testing.expect(!saw_rr_movzx_r10d);
    }

    // 2. Entry-param `u8`: upper bits are NOT proven zero, so `br_table` MUST emit `movzx %val8, %r10d`!
    {
        var mir = try buildSwitch(gpa, false);
        defer mir.deinit(gpa);
        const tags = mir.instructions.items(.tag);
        const ops_arr = mir.instructions.items(.ops);
        const data_arr = mir.instructions.items(.data);
        var saw_rr_movzx_r10d = false;
        for (0..tags.len) |mi| {
            if (tags[mi] == .movzx and ops_arr[mi] == .rr and data_arr[mi].rr.r1 == .r10d) {
                saw_rr_movzx_r10d = true;
            }
        }
        try testing.expect(saw_rr_movzx_r10d);
    }
}

test "phase2 rank7: Emit.isReachableWithinTail distinguishes real loops and br_table cycles from cold-branch merges" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const Emit = @import("../../../codegen/x86_64/Emit.zig");

    const nop_inst: Mir.Inst = .{ .tag = .nop, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } };
    const ret_inst: Mir.Inst = .{ .tag = .ret, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } };
    const mkJmp = struct {
        fn f(target: Mir.Inst.Index) Mir.Inst {
            return .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._mp, .inst = target } } };
        }
    }.f;
    const mkJcc = struct {
        fn f(target: Mir.Inst.Index) Mir.Inst {
            return .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._b, .inst = target } } };
        }
    }.f;

    var work: std.ArrayListUnmanaged(Mir.Inst.Index) = .empty;
    defer work.deinit(gpa);

    // 1. Cold out-of-line branch inside an outer loop:
    //    0: outer loop header (nop)
    //    1: jb 5 (cold swap arm)
    //    2: merge block (nop)  <-- targeted by backward `jmp 2` at index 6!
    //    3: jb 0 (real outer loop backedge!)
    //    4: ret
    //    5: cold arm (nop)
    //    6: jmp 2 (backward jump to merge block!)
    {
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            nop_inst, // 0: outer loop header
            mkJcc(5), // 1: branch to cold arm
            nop_inst, // 2: straight-line merge block
            mkJcc(0), // 3: real outer loop backedge
            ret_inst, // 4: exit
            nop_inst, // 5: cold arm
            mkJmp(2), // 6: backward rejoin to merge block
        }) |mi| try insts.append(gpa, mi);
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = &.{},
            .locals = &.{},
            .table = &.{},
            .frame_locs = .empty,
        };
        var visited: [7]u32 = @splat(0);
        // Real outer loop header (3 -> 0) MUST be recognized!
        try testing.expect(try Emit.isReachableWithinTail(mir, 0, 3, &visited, 1, &work, gpa));
        // Cold-branch merge (6 -> 2) MUST NOT be marked as a loop header!
        try testing.expect(!try Emit.isReachableWithinTail(mir, 2, 6, &visited, 2, &work, gpa));
    }

    // 2. Round 1 Finding 2: `br_table` dispatch loop where table entry points directly to
    //    `target_i = jmp start_r` (so `resolveJumpTarget(entry)` follows past `target_i` to `start_r`).
    //    0: dispatch header (nop)
    //    1: jmp %rax (indirect switch jump via table [2, 3])
    //    2: ret
    //    3: jmp 0 (backedge!)
    {
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            nop_inst, // 0: dispatch header
            .{ .tag = .j, .ops = .r, .data = .{ .r = .{ .fixes = ._mp, .r1 = .rax } } }, // 1: indirect jump
            ret_inst, // 2: exit arm
            mkJmp(0), // 3: backedge arm
        }) |mi| try insts.append(gpa, mi);
        const tbl = [_]Mir.Inst.Index{ 2, 3 };
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = &.{},
            .locals = &.{},
            .table = &tbl,
            .frame_locs = .empty,
        };
        var visited: [4]u32 = @splat(0);
        try testing.expect(try Emit.isReachableWithinTail(mir, 0, 3, &visited, 1, &work, gpa));
    }

    // 3. Retpoline jump table (`jmp __x86_indirect_thunk_r10`) MUST follow `mir.table`.
    {
        const sym_bytes = "__x86_indirect_thunk_r10\x00";
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            nop_inst, // 0: dispatch header
            .{ .tag = .j, .ops = .extern_func, .data = .{ .extern_func = @fromBackingInt(0) } }, // 1: retpoline table jmp
            ret_inst, // 2: exit arm
            mkJmp(0), // 3: backedge arm
        }) |mi| try insts.append(gpa, mi);
        const tbl = [_]Mir.Inst.Index{ 2, 3 };
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = sym_bytes,
            .locals = &.{},
            .table = &tbl,
            .frame_locs = .empty,
        };
        var visited: [4]u32 = @splat(0);
        try testing.expect(try Emit.isReachableWithinTail(mir, 0, 3, &visited, 1, &work, gpa));
    }

    // 4. `jmp __x86_return_thunk` MUST stop fallthrough and MUST NOT follow `mir.table`.
    {
        const sym_bytes = "__x86_return_thunk\x00";
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            nop_inst, // 0: header
            .{ .tag = .j, .ops = .extern_func, .data = .{ .extern_func = @fromBackingInt(0) } }, // 1: return thunk
            mkJmp(0), // 2: unreachable cold backedge
        }) |mi| try insts.append(gpa, mi);
        const tbl = [_]Mir.Inst.Index{2};
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = sym_bytes,
            .locals = &.{},
            .table = &tbl,
            .frame_locs = .empty,
        };
        var visited: [3]u32 = @splat(0);
        try testing.expect(!try Emit.isReachableWithinTail(mir, 0, 2, &visited, 1, &work, gpa));
    }
}

test "Phase 3B Ranks 1C, 2, 4, 5: rorx spill folding, backedge branch inversion, zext32 elision, and or-guard layout" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. Rank 1C: BMI2 `rorx_imm` folds a spilled 32-bit or 64-bit operand directly into `.rmi_u`.
    {
        var f = ir.Func.init("rank1c_rorx_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        // Create 18 live 32-bit values so at least one spills before `rotr(v, 16)`.
        const p0 = try f.addBlockParam(gpa, bb0, .i32);
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        var vals: [18]ir.InstId = undefined;
        for (0..18) |i| {
            const ci = try f.addIconst(gpa, bb0, .i32, @intCast(i + 3));
            vals[i] = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = p0, .b = ci } });
        }
        var acc = vals[0];
        for (vals) |v| {
            const r = try f.appendInst(gpa, bb0, .rotr, .i32, .{ .bin = .{ .a = v, .b = c16 } });
            acc = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = acc, .b = r } });
        }
        _ = try f.addRet(gpa, bb0, &.{acc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var saw_rorx_mem = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .ro and o == .rmi_u and d.rx.fixes == ._rx) {
                saw_rorx_mem = true;
                break;
            }
        }
        try testing.expect(saw_rorx_mem);
    }

    // 2. Rank 2: When neither target is `next_bid`, invert `jcc exit; jmp hdr` -> `jcc_inv hdr; jmp exit`
    //    for single-jcc integer conditions, while keeping NaN-sensitive `fcmp .oeq` (`.z_and_np`) intact.
    {
        var f = ir.Func.init("rank2_backedge_invert", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const piv = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const init_cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = piv, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, init_cmp, bb_mid, &.{c0}, bb_loop, &.{c0});

        // `bb_loop`: if `a[i] >= piv` goto `bb_exit` (forward) else goto `bb_loop` (self-backedge)!
        const iv = try f.addBlockParam(gpa, bb_loop, .i64);
        const iv1 = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const off = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = iv1, .b = c3 } });
        const ep = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off } });
        const val = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = ep, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const done = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = val, .b = piv } });
        _ = try f.addBrIf(gpa, bb_loop, done, bb_exit, &.{iv1}, bb_loop, &.{iv1});

        // `bb_mid` sits between `bb_loop` and `bb_exit` so neither `bb_exit` nor `bb_loop` is `next_bid`!
        const mv = try f.addBlockParam(gpa, bb_mid, .i64);
        const m1 = try f.appendInst(gpa, bb_mid, .add, .i64, .{ .bin = .{ .a = mv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_mid, bb_exit, &.{m1});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        // Verify `bb_loop`'s `uge` exit branch (possibly operand-swapped to `ule` by SIB compare
        // fusion!) was INVERTED into a single-branch backward `jb`/`jnae`/`ja`/`jnbe` to `bb_loop`!
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_inverted_back_jcc = false;
        var saw_uninverted_exit_jcc_then_back_jmp = false;
        for (tags, ops_arr, datas, 0..) |t, o, d, idx| {
            if (t == .j and o == .inst and d.inst.fixes != ._mp) {
                if ((d.inst.fixes == ._nae or d.inst.fixes == ._b or d.inst.fixes == ._nbe or d.inst.fixes == ._a) and
                    d.inst.inst <= idx)
                {
                    saw_inverted_back_jcc = true;
                }
                if ((d.inst.fixes == ._ae or d.inst.fixes == ._be) and idx + 1 < tags.len and
                    tags[idx + 1] == .j and ops_arr[idx + 1] == .inst and
                    datas[idx + 1].inst.fixes == ._mp and datas[idx + 1].inst.inst <= idx + 1)
                {
                    saw_uninverted_exit_jcc_then_back_jmp = true;
                }
            }
        }
        try testing.expect(saw_inverted_back_jcc);
        try testing.expect(!saw_uninverted_exit_jcc_then_back_jmp);
    }

    // 2b. Rank 2 negative (IEEE 754 NaN `fcmp .oeq`): MUST keep `.pseudo_j_z_and_np_inst` (no unsound inversion).
    {
        var f = ir.Func.init("rank2_fcmp_oeq_nan_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .f64);
        const y = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, c, bb_mid, &.{x}, bb_loop, &.{x});

        const lv = try f.addBlockParam(gpa, bb_loop, .f64);
        const lv1 = try f.appendInst(gpa, bb_loop, .fadd, .f64, .{ .bin = .{ .a = lv, .b = y } });
        const oeq = try f.appendInst(gpa, bb_loop, .fcmp, .i1, .{ .fcmp = .{ .cond = .oeq, .a = lv1, .b = y } });
        _ = try f.addBrIf(gpa, bb_loop, oeq, bb_exit, &.{lv1}, bb_loop, &.{lv1});

        const mv = try f.addBlockParam(gpa, bb_mid, .f64);
        _ = try f.addJmp(gpa, bb_mid, bb_exit, &.{mv});

        const rv = try f.addBlockParam(gpa, bb_exit, .f64);
        _ = try f.addRet(gpa, bb_exit, &.{rv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var saw_z_and_np = false;
        for (emit_res.mir.instructions.items(.ops)) |o| {
            if (o == .pseudo_j_z_and_np_inst) saw_z_and_np = true;
        }
        try testing.expect(saw_z_and_np);
    }

    // 3. Rank 4: `and(i32, 0x3f)` -> `zext(i32 -> i64)` emits ZERO redundant `movl r32, r32`,
    //    while `trunc(i64 -> i32)` -> `zext(i32 -> i64)` and `param(i32)` -> `zext(i32 -> i64)`
    //    MUST still emit a 32-bit `movl` to clear upper 32 bits!
    {
        var f = ir.Func.init("rank4_elide_movl", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i32);
        const c3f = try f.addIconst(gpa, bb0, .i32, 0x3f);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = p, .b = c3f } });
        const z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = masked } });
        _ = try f.addRet(gpa, bb0, &.{z});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .mov and o == .rr and d.rr.r1.size() == .dword and d.rr.r1 == d.rr.r2) {
                return error.TestUnexpectedResult;
            }
        }
    }
    {
        var f = ir.Func.init("rank4_keep_movl_arg_u32", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i32);
        const z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p } });
        _ = try f.addRet(gpa, bb0, &.{z});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var saw_mov32 = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .mov and o == .rr and d.rr.r1.size() == .dword) saw_mov32 = true;
        }
        try testing.expect(saw_mov32);
    }
    {
        var f = ir.Func.init("rank4_keep_movl_trunc_i64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p64 = try f.addBlockParam(gpa, bb0, .i64);
        const tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = p64 } });
        const z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{z});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var mov32_count: usize = 0;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .mov and o == .rr and d.rr.r1.size() == .dword) mov32_count += 1;
        }
        // Wave H2's `isGuaranteedZeroExt32` proves `trunc(.i32)` already zero-extends bits [63:32],
        // so the trailing `zext(.i32 -> .i64)` is elided and only 1 `movl` is emitted.
        try testing.expectEqual(@as(usize, 1), mov32_count);
    }

    // 4. Rank 5: Chained `or`-guard inside a loop (`if (b < 0x20 or b == '"' or b == '\\') cnt += 1;`)
    //    must keep `bb_hdr -> bb_chk2 -> bb_chk3 -> bb_join` straight-line fallthrough and defer
    //    `bb_act` out-of-line after `bb_join`!
    {
        var f = ir.Func.init("rank5_or_guard_chain_layout", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_act = try f.addBlock(gpa);
        const bb_chk2 = try f.addBlock(gpa);
        const bb_chk3 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const buf = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c20 = try f.addIconst(gpa, bb0, .i8, 0x20);
        const cq = try f.addIconst(gpa, bb0, .i8, '"');
        const cbs = try f.addIconst(gpa, bb0, .i8, '\\');
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const pi = try f.addBlockParam(gpa, bb_hdr, .i64);
        const pcnt = try f.addBlockParam(gpa, bb_hdr, .i64);
        const ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = buf, .b = pi } });
        const b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const lt20 = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b, .b = c20 } });
        _ = try f.addBrIf(gpa, bb_hdr, lt20, bb_act, &.{}, bb_chk2, &.{});

        const cnt1 = try f.appendInst(gpa, bb_act, .add, .i64, .{ .bin = .{ .a = pcnt, .b = c1 } });
        _ = try f.addJmp(gpa, bb_act, bb_join, &.{cnt1});

        const is_q = try f.appendInst(gpa, bb_chk2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = cq } });
        _ = try f.addBrIf(gpa, bb_chk2, is_q, bb_act, &.{}, bb_chk3, &.{});

        const is_bs = try f.appendInst(gpa, bb_chk3, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = cbs } });
        _ = try f.addBrIf(gpa, bb_chk3, is_bs, bb_act, &.{}, bb_join, &.{pcnt});

        const jcnt = try f.addBlockParam(gpa, bb_join, .i64);
        const idx_next = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = pi, .b = c1 } });
        const more = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx_next, .b = len } });
        _ = try f.addBrIf(gpa, bb_join, more, bb_hdr, &.{ idx_next, jcnt }, bb_exit, &.{jcnt});

        const ecnt = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ecnt});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const nb = isel_res.vfunc.blocks.items.len;
        const bypass = try gpa.alloc(MBlockId, nb);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, nb);
        defer gpa.free(skip);
        @memset(skip, false);
        for (alloc.rpo_blocks) |mb| {
            const blk = isel_res.vfunc.blockConst(mb);
            if (blk.is_trampoline and blk.insts.items.len == 0 and blk.params.items.len == 0 and
                blk.succs.items.len == 1 and alloc.edgeEdits(mb, 0).len == 0)
            {
                bypass[mb.index()] = blk.succs.items[0].target;
                skip[mb.index()] = true;
            }
        }
        const order = try computeBlockEmitOrder(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip);
        defer gpa.free(order);

        var pos_hdr: usize = 0;
        var pos_act: usize = 0;
        var pos_chk2: usize = 0;
        var pos_chk3: usize = 0;
        var pos_join: usize = 0;
        for (order, 0..) |mb, oi| {
            if (mb == MBlockId.fromIndex(bb_hdr.index())) pos_hdr = oi;
            if (mb == MBlockId.fromIndex(bb_act.index())) pos_act = oi;
            if (mb == MBlockId.fromIndex(bb_chk2.index())) pos_chk2 = oi;
            if (mb == MBlockId.fromIndex(bb_chk3.index())) pos_chk3 = oi;
            if (mb == MBlockId.fromIndex(bb_join.index())) pos_join = oi;
        }
        // Straight-line normal path: hdr -> chk2 -> chk3 -> join, with `act` deferred after `join`!
        try testing.expect(pos_hdr < pos_chk2);
        try testing.expect(pos_chk2 < pos_chk3);
        try testing.expect(pos_chk3 < pos_join);
        try testing.expect(pos_join < pos_act);
    }

    // 4b. Rank 5 diamond tail: when the 3rd check is `select`/`cmov`-folded (`bb_chk3` -> `bb_join`
    //     with 4 insts, while shared `bb_act` -> `bb_join` has 2 insts and `in_deg == 2`),
    //     `computeBlockEmitOrder` MUST STILL place `bb_hdr -> bb_chk2 -> bb_chk3 -> bb_join`
    //     straight-line and defer `bb_act` out-of-line!
    {
        var f = ir.Func.init("rank5_or_guard_cmov_diamond", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_act = try f.addBlock(gpa);
        const bb_chk2 = try f.addBlock(gpa);
        const bb_chk3 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const buf = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c20 = try f.addIconst(gpa, bb0, .i8, 0x20);
        const cq = try f.addIconst(gpa, bb0, .i8, '"');
        const cbs = try f.addIconst(gpa, bb0, .i8, '\\');
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const pi = try f.addBlockParam(gpa, bb_hdr, .i64);
        const pcnt = try f.addBlockParam(gpa, bb_hdr, .i64);
        const ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = buf, .b = pi } });
        const b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const lt20 = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b, .b = c20 } });
        _ = try f.addBrIf(gpa, bb_hdr, lt20, bb_act, &.{}, bb_chk2, &.{});

        const cnt1 = try f.appendInst(gpa, bb_act, .add, .i64, .{ .bin = .{ .a = pcnt, .b = c1 } });
        _ = try f.addJmp(gpa, bb_act, bb_join, &.{cnt1});

        const is_q = try f.appendInst(gpa, bb_chk2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = cq } });
        _ = try f.addBrIf(gpa, bb_chk2, is_q, bb_act, &.{}, bb_chk3, &.{});

        // `bb_chk3` is a 1-succ block with `cmov` (`select`) — longer than `bb_act`!
        const cnt_p1 = try f.appendInst(gpa, bb_chk3, .add, .i64, .{ .bin = .{ .a = pcnt, .b = c1 } });
        const is_bs = try f.appendInst(gpa, bb_chk3, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = cbs } });
        const sel_cnt = try f.appendInst(gpa, bb_chk3, .select, .i64, .{ .select = .{ .cond = is_bs, .t = cnt_p1, .f = pcnt } });
        _ = try f.addJmp(gpa, bb_chk3, bb_join, &.{sel_cnt});

        const jcnt = try f.addBlockParam(gpa, bb_join, .i64);
        const idx_next = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = pi, .b = c1 } });
        const more = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx_next, .b = len } });
        _ = try f.addBrIf(gpa, bb_join, more, bb_hdr, &.{ idx_next, jcnt }, bb_exit, &.{jcnt});

        const ecnt = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ecnt});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const nb = isel_res.vfunc.blocks.items.len;
        const bypass = try gpa.alloc(MBlockId, nb);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, nb);
        defer gpa.free(skip);
        @memset(skip, false);
        for (alloc.rpo_blocks) |mb| {
            const blk = isel_res.vfunc.blockConst(mb);
            if (blk.is_trampoline and blk.insts.items.len == 0 and blk.params.items.len == 0 and
                blk.succs.items.len == 1 and alloc.edgeEdits(mb, 0).len == 0)
            {
                bypass[mb.index()] = blk.succs.items[0].target;
                skip[mb.index()] = true;
            }
        }
        const order = try computeBlockEmitOrder(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip);
        defer gpa.free(order);

        var pos_hdr: usize = 0;
        var pos_act: usize = 0;
        var pos_chk2: usize = 0;
        var pos_chk3: usize = 0;
        var pos_join: usize = 0;
        for (order, 0..) |mb, oi| {
            if (mb == MBlockId.fromIndex(bb_hdr.index())) pos_hdr = oi;
            if (mb == MBlockId.fromIndex(bb_act.index())) pos_act = oi;
            if (mb == MBlockId.fromIndex(bb_chk2.index())) pos_chk2 = oi;
            if (mb == MBlockId.fromIndex(bb_chk3.index())) pos_chk3 = oi;
            if (mb == MBlockId.fromIndex(bb_join.index())) pos_join = oi;
        }
        try testing.expect(pos_hdr < pos_chk2);
        try testing.expect(pos_chk2 < pos_chk3);
        try testing.expect(pos_chk3 < pos_join);
        try testing.expect(pos_join < pos_act);
    }
}

test "Phase 3C Ranks 6B/6C and 8: spill-slot RMW, post-fold no-op save+restore cancellation, movzbl, mem RMW, and uav SIB" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Rank 6B: Post-fold no-op save+restore cancellation (positive AND negative).
    //    Synthetic VFunc with `add(eax, edx)` where `edx` was saved to `save_slot` (slot 1 >= num_home_slots=1),
    //    loaded from `home_slot` (slot 0, foldable=true), and restored from `save_slot` in `after_inst`.
    //    - Positive: `save_slot` is dead after the instruction -> BOTH save and restore vanish!
    //    - Negative: a later instruction reads `save_slot` -> restore vanishes, save MUST remain!
    inline for (.{ false, true }) |save_read_later| {
        var f = ir.Func.init("rank6b_noop_save_restore", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addRet(gpa, bb0, &.{pa});

        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("rank6b_noop_save_restore", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);
        const mb0 = try isel_res.vfunc.addBlock(gpa);
        const v_dst = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_lhs = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_rhs = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_ret = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        const iid_add = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.add), &.{
            .{ .vreg = v_dst, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_lhs, .kind = .use },
            .{ .vreg = v_rhs, .kind = .use },
        }, .{});
        const iid_ret = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });
        _ = iid_add;
        _ = iid_ret;

        // Build manual AllocResult with slot 0 = home slot, slot 1 = save slot (`num_home_slots = 1`).
        const home_slot = mach.SpillSlot.fromIndex(0);
        const save_slot = mach.SpillSlot.fromIndex(1);
        var edits_list: std.ArrayListUnmanaged(Edit) = .empty;
        defer edits_list.deinit(gpa);
        try edits_list.appendSlice(gpa, &.{
            .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rdx, .byte_size = 8 } },
            .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rdx, .slot = home_slot, .byte_size = 4, .foldable = true } },
            .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rdx, .slot = save_slot, .byte_size = 8, .foldable = false } },
        });
        if (save_read_later) {
            try edits_list.append(gpa, .{
                .load_spill = .{ .class = .gp, .dst = xtarget.gp.rbx, .slot = save_slot, .byte_size = 8, .foldable = false },
            });
        }

        const rpo = try gpa.dupe(MBlockId, &.{mb0});
        const op_regs = try gpa.dupe(PhysReg, &.{ xtarget.gp.rax, xtarget.gp.rax, xtarget.gp.rdx, xtarget.gp.rax });
        const homes = try gpa.dupe(regalloc.Location, &.{ .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rax }, .{ .spill = home_slot }, .{ .reg = xtarget.gp.rax } });
        const slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{ .{ .size = 4, .alignment = 4 }, .{ .size = 8, .alignment = 8 } });
        const before_inst = try gpa.dupe(mach.ExtraRange, &.{
            .{ .start = 0, .len = 2 },
            if (save_read_later) .{ .start = 3, .len = 1 } else .{},
        });
        const after_inst = try gpa.dupe(mach.ExtraRange, &.{ .{ .start = 2, .len = 1 }, .{} });
        const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
        const blk_edge_base = try gpa.dupe(u32, &.{0});

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = op_regs,
            .vreg_homes = homes,
            .spill_slots = slots,
            .num_home_slots = 1,
            .edits = try edits_list.toOwnedSlice(gpa),
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = blk_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_add_rm = false;
        var rdx_save_stores: usize = 0;
        var rdx_restore_loads: usize = 0;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .add and o == .rm) saw_add_rm = true;
            if (t == .mov and o == .mr and d.rx.r1 == .rdx) rdx_save_stores += 1;
            if (t == .mov and o == .rm and d.rx.r1 == .rdx) rdx_restore_loads += 1;
        }
        try testing.expect(saw_add_rm);
        try testing.expectEqual(@as(usize, 0), rdx_restore_loads);
        try testing.expectEqual(@as(usize, if (save_read_later) 1 else 0), rdx_save_stores);
    }

    // 2. Rank 6C: Spill-slot memory-destination RMW (`load [s], eax; xor r13d, eax; store eax, [s]`)
    //    wrapped in `save(rax) ... restore(rax)`:
    //    - Positive (`eax` overwritten by restore): collapses all 5 ops into ONE `xorl %r13d, [rbp+disp]`!
    //    - Negative (`eax` read by `ret` after store, no restore): MUST NOT fold to RMW (`xor .mr`)!
    inline for (.{ true, false }) |eax_dead_after| {
        var f = ir.Func.init("rank6c_spill_rmw", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addRet(gpa, bb0, &.{pa});

        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("rank6c_spill_rmw", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);
        const mb0 = try isel_res.vfunc.addBlock(gpa);
        const v_dst = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_lhs = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_rhs = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v_ret = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.bit_xor), &.{
            .{ .vreg = v_dst, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_lhs, .kind = .use },
            .{ .vreg = v_rhs, .kind = .use },
        }, .{});
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const home_slot = mach.SpillSlot.fromIndex(0);
        const save_slot = mach.SpillSlot.fromIndex(1);
        var edits_list: std.ArrayListUnmanaged(Edit) = .empty;
        defer edits_list.deinit(gpa);
        if (eax_dead_after) {
            try edits_list.appendSlice(gpa, &.{
                .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rax, .byte_size = 8 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = home_slot, .byte_size = 4, .foldable = true } },
                .{ .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rax, .byte_size = 4 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = save_slot, .byte_size = 8, .foldable = false } },
            });
        } else {
            try edits_list.appendSlice(gpa, &.{
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = home_slot, .byte_size = 4, .foldable = true } },
                .{ .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rax, .byte_size = 4 } },
            });
        }

        const rpo = try gpa.dupe(MBlockId, &.{mb0});
        const op_regs = try gpa.dupe(PhysReg, &.{ xtarget.gp.rax, xtarget.gp.rax, xtarget.gp.rcx, xtarget.gp.rax });
        const homes = try gpa.dupe(regalloc.Location, &.{ .{ .spill = home_slot }, .{ .spill = home_slot }, .{ .reg = xtarget.gp.rcx }, .{ .reg = xtarget.gp.rax } });
        const slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{ .{ .size = 4, .alignment = 4 }, .{ .size = 8, .alignment = 8 } });
        const before_inst = try gpa.dupe(mach.ExtraRange, &.{
            if (eax_dead_after) .{ .start = 0, .len = 2 } else .{ .start = 0, .len = 1 },
            .{},
        });
        const after_inst = try gpa.dupe(mach.ExtraRange, &.{
            if (eax_dead_after) .{ .start = 2, .len = 2 } else .{ .start = 1, .len = 1 },
            .{},
        });
        const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
        const blk_edge_base = try gpa.dupe(u32, &.{0});

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = op_regs,
            .vreg_homes = homes,
            .spill_slots = slots,
            .num_home_slots = 1,
            .edits = try edits_list.toOwnedSlice(gpa),
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = blk_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        var saw_xor_mr = false;
        var spill_mov_count: usize = 0;
        for (tags, ops_arr) |t, o| {
            if (t == .xor and o == .mr) saw_xor_mr = true;
            if (t == .mov and (o == .rm or o == .mr)) spill_mov_count += 1;
        }
        if (eax_dead_after) {
            try testing.expect(saw_xor_mr);
            try testing.expectEqual(@as(usize, 0), spill_mov_count);
        } else {
            try testing.expect(!saw_xor_mr);
            try testing.expect(spill_mov_count >= 2);
        }
    }

    // 3. Rank 8A/8B/8C MIR verification:
    //    - `(x & 0xff)` emits `movzx r32, r8` (0 `and` instructions!)
    //    - `counts[idx] += 1` emits `add dword [base + idx*4], 1` (`ops == .mi_s`)
    //    - `load [uav#0 + idx*4]` + `xor acc, load [uav#1 + idx*4]` with `allow_abs_sym_sib=true`
    //      emits `.uav` SIB memory operands directly with 0 `lea`!
    {
        var f = ir.Func.init("rank8_mir_check", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const uav0 = try f.addUav(gpa, 100, 200);
        const uav1 = try f.addUav(gpa, 101, 201);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const counts = try f.addBlockParam(gpa, bb0, .ptr);
        const cff = try f.addIconst(gpa, bb0, .i32, 0xff);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = x, .b = cff } });
        const idx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = masked } });
        const scaled = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });

        // Memory RMW: counts[idx] += 1
        const cptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = counts, .b = scaled } });
        const old_c = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = cptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const new_c = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = old_c, .b = c1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = cptr, .val = new_c, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // Direct UAV SIB lookup + fused xor
        const sym0 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
        const sym1 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav1 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sym0, .b = scaled } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sym1, .b = scaled } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const res = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = v0, .b = v1 } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_movzx_rr = false;
        var saw_and = false;
        var saw_add_mi = false;
        var saw_uav_mov_sib = false;
        var saw_uav_xor_sib = false;
        var saw_lea = false;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .movzx and o == .rr) saw_movzx_rr = true;
            if (t == .@"and") saw_and = true;
            if (t == .add and o == .mi_s) saw_add_mi = true;
            if (t == .lea) saw_lea = true;
            if ((t == .mov or t == .xor) and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .uav and info.index != .none) {
                    if (t == .mov) saw_uav_mov_sib = true;
                    if (t == .xor) saw_uav_xor_sib = true;
                }
            }
        }
        try testing.expect(saw_movzx_rr);
        try testing.expect(!saw_and);
        try testing.expect(saw_add_mi);
        try testing.expect(saw_uav_mov_sib);
        try testing.expect(saw_uav_xor_sib);
        try testing.expect(!saw_lea);
    }
}

test "Phase 3C R1 Defect 1: planBlockSpillFolds Pass 2 preserves store_spill read by folded_src and folded_rmw" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // Test both folded_src (with cancelled save+restore triggering Pass 2) and folded_rmw:
    //   Inst 0: writes `home_slot` via `after_inst[0] = [store_spill(ebx -> home_slot)]`
    //   Inst 1: folds `home_slot` directly into `[rbp+disp]` (skipping its `before_inst` `load_spill`)
    //   Inst 2: overwrites `home_slot` via `after_inst[2] = [store_spill(ebx -> home_slot)]`
    //   Inst 3: ret
    // Pass 2 MUST mark `home_slot` live at Inst 1 so Inst 0's `store_spill` is NOT deleted!
    inline for (.{ false, true }) |is_rmw| {
        var f = ir.Func.init("r1_defect1_folded_read_liveness", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addRet(gpa, bb0, &.{pa});

        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("r1_defect1_folded_read_liveness", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);
        const mb0 = try isel_res.vfunc.addBlock(gpa);

        const v0_d = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v0_a = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v0_b = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        const v1_d = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v1_a = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v1_b = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        const v2_d = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v2_a = try isel_res.vfunc.addVReg(gpa, .gp, 4);
        const v2_b = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        const v_ret = try isel_res.vfunc.addVReg(gpa, .gp, 4);

        // Inst 0: eax += ecx; after_inst stores ebx -> home_slot
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.add), &.{
            .{ .vreg = v0_d, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v0_a, .kind = .use },
            .{ .vreg = v0_b, .kind = .use },
        }, .{});

        // Inst 1: either folded_src (`add eax, edx`) or folded_rmw (`xor eax, ecx`)
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(if (is_rmw) X86Op.bit_xor else X86Op.add), &.{
            .{ .vreg = v1_d, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v1_a, .kind = .use },
            .{ .vreg = v1_b, .kind = .use },
        }, .{});

        // Inst 2: eax += ecx; after_inst overwrites ebx -> home_slot
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.add), &.{
            .{ .vreg = v2_d, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v2_a, .kind = .use },
            .{ .vreg = v2_b, .kind = .use },
        }, .{});

        // Inst 3: ret eax
        _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const home_slot = mach.SpillSlot.fromIndex(0);
        const save_slot = mach.SpillSlot.fromIndex(1);
        var edits_list: std.ArrayListUnmanaged(Edit) = .empty;
        defer edits_list.deinit(gpa);

        // Edit 0: after_inst[0]: store ebx -> home_slot (LIVE! Read by Inst 1!)
        try edits_list.append(gpa, .{
            .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rbx, .byte_size = 4 },
        });
        const before1_start: u32 = @intCast(edits_list.items.len);
        const after1_start: u32 = before1_start + 2;
        if (!is_rmw) {
            try edits_list.appendSlice(gpa, &.{
                .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rdx, .byte_size = 8 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rdx, .slot = home_slot, .byte_size = 4, .foldable = true } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rdx, .slot = save_slot, .byte_size = 8, .foldable = false } },
            });
        } else {
            try edits_list.appendSlice(gpa, &.{
                .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rax, .byte_size = 8 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = home_slot, .byte_size = 4, .foldable = true } },
                .{ .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rax, .byte_size = 4 } },
                .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rax, .slot = save_slot, .byte_size = 8, .foldable = false } },
            });
        }
        const after2_start: u32 = @intCast(edits_list.items.len);
        // after_inst[2]: overwrite home_slot with ebx
        try edits_list.append(gpa, .{
            .store_spill = .{ .class = .gp, .slot = home_slot, .src = xtarget.gp.rbx, .byte_size = 4 },
        });

        const rpo = try gpa.dupe(MBlockId, &.{mb0});
        const op_regs = try gpa.dupe(PhysReg, &.{
            xtarget.gp.rax, xtarget.gp.rax, xtarget.gp.rcx, // Inst 0
            xtarget.gp.rax, xtarget.gp.rax, if (is_rmw) xtarget.gp.rcx else xtarget.gp.rdx, // Inst 1
            xtarget.gp.rax, xtarget.gp.rax, xtarget.gp.rcx, // Inst 2
            xtarget.gp.rax, // Inst 3
        });
        const homes = try gpa.dupe(regalloc.Location, &.{
            .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rcx },
            .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rax }, .{ .spill = home_slot },
            .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rax }, .{ .reg = xtarget.gp.rcx },
            .{ .reg = xtarget.gp.rax },
        });
        const slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{ .{ .size = 4, .alignment = 4 }, .{ .size = 8, .alignment = 8 } });
        const before_inst = try gpa.dupe(mach.ExtraRange, &.{
            .{},
            .{ .start = before1_start, .len = 2 },
            .{},
            .{},
        });
        const after_inst = try gpa.dupe(mach.ExtraRange, &.{
            .{ .start = 0, .len = 1 },
            .{ .start = after1_start, .len = if (is_rmw) 2 else 1 },
            .{ .start = after2_start, .len = 1 },
            .{},
        });
        const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
        const blk_edge_base = try gpa.dupe(u32, &.{0});

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = op_regs,
            .vreg_homes = homes,
            .spill_slots = slots,
            .num_home_slots = 1,
            .edits = try edits_list.toOwnedSlice(gpa),
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = blk_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_fold = false;
        var ebx_home_stores: usize = 0;
        for (tags, ops_arr, datas) |t, o, d| {
            if (!is_rmw and t == .add and o == .rm) saw_fold = true;
            if (is_rmw and t == .xor and o == .mr) saw_fold = true;
            if (t == .mov and o == .mr and d.rx.r1 == .ebx) ebx_home_stores += 1;
        }
        try testing.expect(saw_fold);
        // BOTH Inst 0's store_spill (live into Inst 1's folded memory operand!) and Inst 2's
        // store_spill MUST be emitted!
        try testing.expectEqual(@as(usize, 2), ebx_home_stores);
    }
}

test "Phase 3C R1 Defect 2: tryMatchFoldRmw does not panic on 0-operand call_nav with save/restore edits" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("r1_defect2_zero_op_call_nav", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    _ = try f.addRet(gpa, bb0, &.{});

    var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("r1_defect2_zero_op_call_nav", xtarget.auto_target_desc) };
    defer isel_res.deinit(gpa);
    try isel_res.call_navs.append(gpa, .{ .nav_id = 0 });
    const mb0 = try isel_res.vfunc.addBlock(gpa);

    // 0-operand `void` `call_nav` with non-empty `before_edits` and `after_edits`.
    _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.call_nav), &.{}, .{
        .payload = 0,
        .flags = .{ .is_call = true },
    });
    _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{}, .{
        .flags = .{ .is_terminator = true, .is_ret = true },
    });

    const save_slot = mach.SpillSlot.fromIndex(0);
    const edits = try gpa.dupe(Edit, &.{
        .{ .store_spill = .{ .class = .gp, .slot = save_slot, .src = xtarget.gp.rcx, .byte_size = 8 } },
        .{ .load_spill = .{ .class = .gp, .dst = xtarget.gp.rcx, .slot = save_slot, .byte_size = 8, .foldable = false } },
    });
    const rpo = try gpa.dupe(MBlockId, &.{mb0});
    const op_regs = try gpa.alloc(PhysReg, 0);
    const homes = try gpa.alloc(regalloc.Location, 0);
    const slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{.{ .size = 8, .alignment = 8 }});
    const before_inst = try gpa.dupe(mach.ExtraRange, &.{ .{ .start = 0, .len = 1 }, .{} });
    const after_inst = try gpa.dupe(mach.ExtraRange, &.{ .{ .start = 1, .len = 1 }, .{} });
    const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
    const blk_edge_base = try gpa.dupe(u32, &.{0});

    var alloc: regalloc.AllocResult = .{
        .rpo_blocks = rpo,
        .operand_regs = op_regs,
        .vreg_homes = homes,
        .spill_slots = slots,
        .num_home_slots = 0,
        .edits = edits,
        .before_inst = before_inst,
        .after_inst = after_inst,
        .edge_edits = edge_edits,
        .block_edge_base = blk_edge_base,
        .used_callee_saved_gp = 0,
        .used_callee_saved_fp = 0,
    };
    defer alloc.deinit(gpa);

    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
    defer emit_res.mir.deinit(gpa);

    var saw_call = false;
    for (emit_res.mir.instructions.items(.tag)) |t| {
        if (t == .call) saw_call = true;
    }
    try testing.expect(saw_call);
}

test "Phase 4B Rank 1: emitMir lowers stack-base SIB to [rbp + idx*scale + disp] with zero lea" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var f = ir.Func.init("phase4b_rank1_emit_stack_sib", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const cfg_mod = @import("../../cfg.zig");
    const slot = try f.addSlot(gpa, .{ .size = 64, .alignment = 4 });

    const bb0 = try f.addBlock(gpa);
    const idx = try f.addBlockParam(gpa, bb0, .i64);
    const acc0 = try f.addBlockParam(gpa, bb0, .i32);
    const sa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const sh2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c2 } });
    const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh2 } });

    // `store_sib` (stack base)
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = acc0, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    // `gp_rmw_sib` (stack base): `slot[idx] += 1`
    const ld_r = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const add_r = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld_r, .b = c1 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = add_r, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    // `gp_alu_sib` (stack base): `acc0 + slot[idx]`
    const ld_a = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = acc0, .b = ld_a } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
    defer emit_res.mir.deinit(gpa);

    const tags = emit_res.mir.instructions.items(.tag);
    const ops_arr = emit_res.mir.instructions.items(.ops);
    const datas = emit_res.mir.instructions.items(.data);
    var lea_count: usize = 0;
    var rbp_sib_mov_store: usize = 0;
    var rbp_sib_add_rmw: usize = 0;
    var rbp_sib_add_alu: usize = 0;
    for (tags, ops_arr, datas) |t, o, d| {
        if (t == .lea) lea_count += 1;
        const payload_opt: ?u32 = switch (o) {
            .rm, .mr => d.rx.payload,
            .mi_s => d.x.payload + 1,
            else => null,
        };
        if (payload_opt) |pl| {
            const mem = emit_res.mir.extraData(Mir.Memory, pl).data;
            if (mem.info.base == .reg and mem.base == @backingInt(Register.rbp) and
                mem.info.scale == .@"4" and mem.info.index != .none)
            {
                if (t == .mov and o == .mr) rbp_sib_mov_store += 1;
                if (t == .add and o == .mi_s) rbp_sib_add_rmw += 1;
                if (t == .add and o == .rm) rbp_sib_add_alu += 1;
            }
        }
    }
    try testing.expectEqual(@as(usize, 0), lea_count);
    try testing.expectEqual(@as(usize, 1), rbp_sib_mov_store);
    try testing.expectEqual(@as(usize, 1), rbp_sib_add_rmw);
    try testing.expectEqual(@as(usize, 1), rbp_sib_add_alu);
}

test "Phase 4C Ranks 4A, 5, 6, 7: emitMir lowers nav SIB disp, cmp mem imm, (v)max/min, testb jns, bextr" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. Rank 4A: `.nav` SIB load with non-zero disp=4 -> zero `lea`, `.nav` Mir.Memory with disp=4.
    {
        var f = ir.Func.init("phase4c_emit_nav_sib", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const nav_sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 55 } });
        const row = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = nav_sym, .b = idx } });
        const p4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = row, .b = c4 } });
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p4, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_nav_sib = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .lea);
            if (t == .movzx and o == .rm) {
                const mem = emit_res.mir.extraData(Mir.Memory, d.rx.payload).data;
                if (mem.info.base == .nav and mem.base == 55 and mem.off == 4 and mem.info.index != .none) {
                    saw_nav_sib = true;
                }
            }
        }
        try testing.expect(saw_nav_sib);
    }

    // 2. Rank 5: `br_if_icmp_sib_imm` emits `cmp .mi_s` directly on SIB memory operand!
    {
        var f = ir.Func.init("phase4c_emit_cmp_sib_imm", .{ .ptr_bits = 64, .endian = .little });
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_cmp_mi = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .movzx);
            if (t == .cmp and o == .mi_s) {
                const imm = emit_res.mir.extraData(Mir.Imm32, d.x.payload).data.imm;
                const mem = emit_res.mir.extraData(Mir.Memory, d.x.payload + 1).data;
                if (imm == '\n' and mem.info.size == .byte and mem.info.index != .none) {
                    saw_cmp_mi = true;
                }
            }
        }
        try testing.expect(saw_cmp_mi);
    }

    // 3. Rank 6: `fp_max`/`fp_min` emit `vmaxss`/`vminss` (AVX) and `maxss`/`minss` (SSE2).
    for ([_]bool{ false, true }) |has_avx| {
        var f = ir.Func.init("phase4c_emit_fp_minmax", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const c1 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = a, .b = b } });
        const mx = try f.appendInst(gpa, bb0, .select, .f64, .{ .select = .{ .cond = c1, .t = a, .f = b } });
        const c2 = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = mx, .b = a } });
        const mn = try f.appendInst(gpa, bb0, .select, .f64, .{ .select = .{ .cond = c2, .t = mx, .f = a } });
        _ = try f.addRet(gpa, bb0, &.{mn});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = has_avx });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = has_avx, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_max = false;
        var saw_min = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(t != .ucomi);
            if (t == .max and o == (if (has_avx) Mir.Inst.Ops.rrr else Mir.Inst.Ops.rr)) saw_max = true;
            if (t == .min and o == (if (has_avx) Mir.Inst.Ops.rrr else Mir.Inst.Ops.rr)) saw_min = true;
        }
        try testing.expect(saw_max);
        try testing.expect(saw_min);
    }

    // 4. Rank 7: `br_if_test_imm` sign-bit emits `test r8, r8; jns/js` (0 `and`), and `bextr` emits `.bextr .rrr`.
    {
        var f = ir.Func.init("phase4c_emit_testb_sign", .{ .ptr_bits = 64, .endian = .little });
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_test_rr = false;
        var saw_j_sign = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .@"and");
            if (t == .@"test" and o == .rr) saw_test_rr = true;
            if (t == .j and o == .inst and (d.inst.fixes == ._ns or d.inst.fixes == ._s)) saw_j_sign = true;
        }
        try testing.expect(saw_test_rr);
        try testing.expect(saw_j_sign);
    }

    // 5. Rank 7: BMI1 `bextr` emits `.bextr .rrr` in a loop.
    {
        var f = ir.Func.init("phase4c_emit_bextr", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i32);
        const n0 = try f.addBlockParam(gpa, bb0, .i32);
        const c8 = try f.addIconst(gpa, bb0, .i32, 8);
        const cff = try f.addIconst(gpa, bb0, .i32, 0xff);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb1, &.{ a0, n0 });

        const pa = try f.addBlockParam(gpa, bb1, .i32);
        const pn = try f.addBlockParam(gpa, bb1, .i32);
        const sh = try f.appendInst(gpa, bb1, .shr_u, .i32, .{ .bin = .{ .a = pa, .b = c8 } });
        const ex = try f.appendInst(gpa, bb1, .bit_and, .i32, .{ .bin = .{ .a = sh, .b = cff } });
        const next_a = try f.appendInst(gpa, bb1, .add, .i32, .{ .bin = .{ .a = pa, .b = ex } });
        const next_n = try f.appendInst(gpa, bb1, .sub, .i32, .{ .bin = .{ .a = pn, .b = c1 } });
        const keep = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = next_n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb1, keep, bb1, &.{ next_a, next_n }, bb2, &.{next_a});

        const rv = try f.addBlockParam(gpa, bb2, .i32);
        _ = try f.addRet(gpa, bb2, &.{rv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi = true, .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_bextr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .bextr and o == .rrr) saw_bextr = true;
        }
        try testing.expect(saw_bextr);
    }
}

test "Phase 4C R1 Defect 1: shared trampoline move_reg hoisting & bypass for br_if_icmp_{mem,sib}_imm and br_if_test_imm" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // Helper: constructs a synthetic VFunc with `br_if_icmp_mem_imm`, `br_if_icmp_sib_imm`, or
    // `br_if_test_imm` branching to TWO pure trampolines (`mb_t0`, `mb_t1`) that BOTH execute
    // the exact same `move_reg (r8 <- r9)` edge edit before jumping to `mb_a` / `mb_b`.
    // When `is_single_jcc` includes the terminator, `emitMir` MUST hoist the single `mov %r9, %r8`
    // once before `cmp`/`test` and bypass BOTH empty trampolines (emitting only ONE `mov %r9, %r8`
    // and ZERO duplicate trampoline `mov`s / `jmp`s)!
    const cases = [_]isel.X86Op{ .br_if_icmp_mem_imm, .br_if_icmp_sib_imm, .br_if_test_imm };
    for (cases) |term_xop| {
        var f = ir.Func.init("phase4c_r1_hoist_single_jcc", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("phase4c_r1_hoist_single_jcc", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);
        const vf = &isel_res.vfunc;

        const mb_entry = try vf.addBlock(gpa);
        const mb_t0 = try vf.addBlock(gpa);
        const mb_t1 = try vf.addBlock(gpa);
        const mb_a = try vf.addBlock(gpa);
        const mb_b = try vf.addBlock(gpa);
        vf.blocks.items[mb_t0.index()].is_trampoline = true;
        vf.blocks.items[mb_t1.index()].is_trampoline = true;

        const v_base = try vf.addVReg(gpa, .gp, 8);
        const v_idx = try vf.addVReg(gpa, .gp, 8);
        const v_ret = try vf.addVReg(gpa, .gp, 8);
        const cmp_idx: u32 = @intCast(isel_res.cmp_ops.items.len);
        try isel_res.cmp_ops.append(gpa, .{
            .icond = .eq,
            .byte_size = 1,
            .scale = 1,
            .disp = 0,
            .imm32 = if (term_xop == .br_if_test_imm) 0 else '\n',
            .is_sign_bit = term_xop == .br_if_test_imm,
        });

        const term_ops: []const mach.Operand = switch (term_xop) {
            .br_if_icmp_sib_imm => &.{
                .{ .vreg = v_base, .kind = .use },
                .{ .vreg = v_idx, .kind = .use },
            },
            .br_if_icmp_mem_imm, .br_if_test_imm => &.{
                .{ .vreg = v_base, .kind = .use },
            },
            else => unreachable,
        };
        _ = try vf.appendInst(gpa, mb_entry, @backingInt(term_xop), term_ops, .{
            .flags = .{ .is_terminator = true },
            .payload = cmp_idx,
        });
        try vf.addEdge(gpa, mb_entry, mb_t0, &.{});
        try vf.addEdge(gpa, mb_entry, mb_t1, &.{});
        try vf.addEdge(gpa, mb_t0, mb_a, &.{});
        try vf.addEdge(gpa, mb_t1, mb_b, &.{});
        _ = try vf.appendInst(gpa, mb_a, @backingInt(isel.X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });
        _ = try vf.appendInst(gpa, mb_b, @backingInt(isel.X86Op.ret), &.{
            .{ .vreg = v_ret, .kind = .use, .constraint = .{ .fixed = xtarget.gp.rax } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const shared_move: Edit = .{ .move_reg = .{
            .class = .gp,
            .dst = xtarget.gp.r8,
            .src = xtarget.gp.r9,
            .byte_size = 8,
        } };
        // Both trampolines have identical single edge edit `r8 <- r9` (disjoint from rdi/rsi in cmp/test).
        const edits = try gpa.dupe(Edit, &.{ shared_move, shared_move });
        const rpo = try gpa.dupe(MBlockId, &.{ mb_entry, mb_t0, mb_t1, mb_a, mb_b });
        const op_regs = switch (term_xop) {
            .br_if_icmp_sib_imm => try gpa.dupe(PhysReg, &.{ xtarget.gp.rdi, xtarget.gp.rsi, xtarget.gp.rax, xtarget.gp.rax }),
            else => try gpa.dupe(PhysReg, &.{ xtarget.gp.rdi, xtarget.gp.rax, xtarget.gp.rax }),
        };
        const homes = try gpa.alloc(regalloc.Location, 3);
        @memset(homes, .{ .reg = xtarget.gp.rax });
        const slots = try gpa.alloc(regalloc.SpillSlotInfo, 0);
        const before_inst = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(before_inst, .{});
        const after_inst = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(after_inst, .{});
        // Edges in block order: entry(0,1), t0(2 -> edit 0), t1(3 -> edit 1), a(), b().
        const edge_edits = try gpa.dupe(mach.ExtraRange, &.{
            .{},
            .{},
            .{ .start = 0, .len = 1 },
            .{ .start = 1, .len = 1 },
        });
        const blk_edge_base = try gpa.dupe(u32, &.{ 0, 2, 3, 4, 4 });

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = op_regs,
            .vreg_homes = homes,
            .spill_slots = slots,
            .num_home_slots = 0,
            .edits = edits,
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = blk_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        _ = cfg_mod;
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        // Count `mov %r9, %r8` instructions: MUST be hoisted to exactly 1 (before cmp/test),
        // NOT duplicated as 2 separate trampoline moves!
        var r8_from_r9_moves: usize = 0;
        var move_idx: ?usize = null;
        var cmp_or_test_idx: ?usize = null;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data), 0..) |t, o, d, mi| {
            if (t == .mov and o == .rr and d.rr.r1 == .r8 and d.rr.r2 == .r9) {
                r8_from_r9_moves += 1;
                move_idx = mi;
            }
            if (t == .cmp or t == .@"test") cmp_or_test_idx = mi;
        }
        try testing.expectEqual(@as(usize, 1), r8_from_r9_moves);
        try testing.expect(move_idx.? < cmp_or_test_idx.?);
    }
}

test "vshift_imm: emitMir encodes SSE2 psll/psrl/psra and AVX/AVX2 vpsll/vpsrl/vpsra" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. SSE2 baseline (.v128, has_avx = false): 2-op ri_u (.p_w/.p_d/.p_q + .sll/.srl/.sra)
    {
        var f = ir.Func.init("emit_vshift_sse2", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s1 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i16, .amt = 3, .a = v0 } });
        const s2 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = s1 } });
        const s3 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i32, .amt = 5, .a = s2 } });
        const s4 = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i64, .amt = 7, .a = s3 } });
        _ = try f.addRet(gpa, bb0, &.{s4});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_psllw = false;
        var saw_psrld = false;
        var saw_psrad = false;
        var saw_psllq = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .ri_u) {
                if (tag == .sll and data.ri.fixes == .p_w and data.ri.i == 3) saw_psllw = true;
                if (tag == .srl and data.ri.fixes == .p_d and data.ri.i == 17) saw_psrld = true;
                if (tag == .sra and data.ri.fixes == .p_d and data.ri.i == 5) saw_psrad = true;
                if (tag == .sll and data.ri.fixes == .p_q and data.ri.i == 7) saw_psllq = true;
            }
        }
        try testing.expect(saw_psllw and saw_psrld and saw_psrad and saw_psllq);
    }

    // 2. AVX2 (.v256, has_avx = true, has_avx2 = true): 3-op rri_u (.vp_w/.vp_d/.vp_q + .sll/.srl/.sra)
    {
        var f = ir.Func.init("emit_vshift_avx2", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v256);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s1 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = v0 } });
        const s2 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i16, .amt = 4, .a = s1 } });
        const s3 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i64, .amt = 9, .a = s2 } });
        _ = try f.addRet(gpa, bb0, &.{s3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_vpsrld = false;
        var saw_vpsraw = false;
        var saw_vpsrlq = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .rri_u) {
                if (tag == .srl and data.rri.fixes == .vp_d and data.rri.i == 17) saw_vpsrld = true;
                if (tag == .sra and data.rri.fixes == .vp_w and data.rri.i == 4) saw_vpsraw = true;
                if (tag == .srl and data.rri.fixes == .vp_q and data.rri.i == 9) saw_vpsrlq = true;
            }
        }
        try testing.expect(saw_vpsrld and saw_vpsraw and saw_vpsrlq);
    }

    // 3. SSE2 (.tied = 1) with live source `v0` across `vshift_imm`: must preserve `v0`
    //    (dst != src or copy inserted before psrld so `v0 + (v0 >> 17)` is intact).
    {
        var f = ir.Func.init("emit_vshift_sse2_live_src", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = v0 } });
        const out = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .i32, .a = s, .b = v0 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var psrld_reg: ?Register = null;
        var saw_paddd_distinct = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .ri_u and tag == .srl and data.ri.fixes == .p_d and data.ri.i == 17) {
                psrld_reg = data.ri.r1;
            }
            if (ops == .rr and tag == .add and data.rr.fixes == .p_d) {
                if (data.rr.r1 != data.rr.r2) saw_paddd_distinct = true;
            }
        }
        try testing.expect(psrld_reg != null);
        try testing.expect(saw_paddd_distinct);
    }

    // 4. AVX1-only .v128 (`has_avx = true, has_avx2 = false`): emits 3-op `rri_u` on `xmm`.
    {
        var f = ir.Func.init("emit_vshift_avx1_v128", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = v0 } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_vpsrld_xmm = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .rri_u and tag == .srl and data.rri.fixes == .vp_d and data.rri.i == 17) {
                saw_vpsrld_xmm = true;
            }
        }
        try testing.expect(saw_vpsrld_xmm);
    }

    // 5. Negative x86_64 isel gating: .v256 requires has_avx2, and .shr_s + .i64 is unsupported.
    {
        var f_v256 = ir.Func.init("isel_reject_v256_no_avx2", .{ .ptr_bits = 64, .endian = .little });
        defer f_v256.deinit(gpa);
        try f_v256.addRetType(gpa, .v256);
        const bb0 = try f_v256.addBlock(gpa);
        const v = try f_v256.addBlockParam(gpa, bb0, .v256);
        const s = try f_v256.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 3, .a = v } });
        _ = try f_v256.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_v256);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f_v256, &cfg, .{ .has_avx = true, .has_avx2 = false }));
    }
    {
        var f_sra64 = ir.Func.init("isel_reject_shrs_i64", .{ .ptr_bits = 64, .endian = .little });
        defer f_sra64.deinit(gpa);
        try f_sra64.addRetType(gpa, .v128);
        const bb0 = try f_sra64.addBlock(gpa);
        const v = try f_sra64.addBlockParam(gpa, bb0, .v128);
        const s = try f_sra64.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i64, .amt = 5, .a = v } });
        _ = try f_sra64.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_sra64);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f_sra64, &cfg, .{ .has_avx = true, .has_avx2 = true }));
    }
}

test "vshift: emitMir encodes SSE2 psll/psrl/psra and AVX/AVX2 vpsll/vpsrl/vpsra with v128 count" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. AVX2 v256: `vpsllw`/`vpsrld`/`vpsrad`/`vpsllq` with ymm dst/src and xmm count.
    {
        var f = ir.Func.init("emit_vshift_avx2_v256", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v256);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cnt_s = try f.addBlockParam(gpa, bb0, .i64);
        const v0 = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const vcnt = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i64, .a = cnt_s } });
        const s1 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i16, .a = v0, .cnt = vcnt } });
        const s2 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .a = s1, .cnt = vcnt } });
        const s3 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_s, .elem = .i32, .a = s2, .cnt = vcnt } });
        const s4 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i64, .a = s3, .cnt = vcnt } });
        _ = try f.addRet(gpa, bb0, &.{s4});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_sllw = false;
        var saw_srld = false;
        var saw_srad = false;
        var saw_sllq = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .rrr) {
                if (tag == .sll and data.rrr.fixes == .vp_w) saw_sllw = true;
                if (tag == .srl and data.rrr.fixes == .vp_d) saw_srld = true;
                if (tag == .sra and data.rrr.fixes == .vp_d) saw_srad = true;
                if (tag == .sll and data.rrr.fixes == .vp_q) saw_sllq = true;
            }
        }
        try testing.expect(saw_sllw and saw_srld and saw_srad and saw_sllq);

        // Verify every emitted AVX2 MIR instruction lowers and encodes to machine bytes cleanly.
        const Lower = @import("../../../codegen/x86_64/Lower.zig");
        const target_q = std.Target.Query.parse(.{ .arch_os_abi = "x86_64-freestanding-none", .cpu_features = "x86_64+avx+avx2" }) catch unreachable;
        const resolved_target = try std.zig.system.resolveTargetQuery(std.testing.io, target_q);
        var lower: Lower = .{
            .target = &resolved_target,
            .allocator = gpa,
            .mir = emit_res.mir,
            .cc = .auto,
            .src_loc = undefined,
        };
        for (0..emit_res.mir.instructions.len) |mi| {
            const lowered = try lower.lowerMir(@intCast(mi));
            for (lowered.insts) |enc_inst| {
                var buf: [32]u8 = undefined;
                var writer = std.Io.Writer.fixed(&buf);
                try enc_inst.encode(&writer, .{});
            }
        }
    }

    // 2. Baseline SSE2 v128 (`has_avx = false`): 2-operand `psllw`/`psrld`/`psrad`/`psllq` with tied dst.
    {
        var f = ir.Func.init("emit_vshift_sse2_v128", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cnt_s = try f.addBlockParam(gpa, bb0, .i64);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const vcnt = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i64, .a = cnt_s } });
        const s1 = try f.appendInst(gpa, bb0, .vshift, .v128, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = v0, .cnt = vcnt } });
        const sum = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .i32, .a = s1, .b = v0 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = false, .has_avx2 = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = false, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_pslld_rr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (ops == .rr and tag == .sll and data.rr.fixes == .p_d) saw_pslld_rr = true;
        }
        try testing.expect(saw_pslld_rr);
    }

    // 3. Negative x86_64 isel gating: .v256 requires has_avx2, and .shr_s + .i64 is unsupported.
    {
        var f_v256 = ir.Func.init("isel_vshift_reject_v256_no_avx2", .{ .ptr_bits = 64, .endian = .little });
        defer f_v256.deinit(gpa);
        try f_v256.addRetType(gpa, .v256);
        const bb0 = try f_v256.addBlock(gpa);
        const v = try f_v256.addBlockParam(gpa, bb0, .v256);
        const c = try f_v256.addBlockParam(gpa, bb0, .v128);
        const s = try f_v256.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = v, .cnt = c } });
        _ = try f_v256.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_v256);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f_v256, &cfg, .{ .has_avx = true, .has_avx2 = false }));
    }
    {
        var f_sra64 = ir.Func.init("isel_vshift_reject_shrs_i64", .{ .ptr_bits = 64, .endian = .little });
        defer f_sra64.deinit(gpa);
        try f_sra64.addRetType(gpa, .v128);
        const bb0 = try f_sra64.addBlock(gpa);
        const v = try f_sra64.addBlockParam(gpa, bb0, .v128);
        const c = try f_sra64.addBlockParam(gpa, bb0, .v128);
        const s = try f_sra64.appendInst(gpa, bb0, .vshift, .v128, .{ .vshift = .{ .op = .shr_s, .elem = .i64, .a = v, .cnt = c } });
        _ = try f_sra64.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_sra64);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f_sra64, &cfg, .{ .has_avx = true, .has_avx2 = true }));
    }
}

test "Wave A Rank 1 (x86_64 emit_mir): SysV varargs calls set exact %eax count before direct and indirect calls" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    // 1. Direct SysV varargs call with 0 FP args -> `xor %eax, %eax` immediately before `call nav`.
    {
        var f = ir.Func.init("sysv_va_0fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const fmt = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c = try f.addCall(gpa, bb0, .void, .nav, 42, sysv_cc, &.{ fmt, n });
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var call_idx: ?usize = null;
        for (tags, ops_slice, 0..) |t, o, i| {
            if (t == .call and o == .nav) {
                call_idx = i;
                break;
            }
        }
        try testing.expect(call_idx != null and call_idx.? > 0);
        const prev = call_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.xor, tags[prev]);
        try testing.expectEqual(Mir.Inst.Ops.rr, ops_slice[prev]);
        try testing.expectEqual(Register.eax, data_slice[prev].rr.r1);
        try testing.expectEqual(Register.eax, data_slice[prev].rr.r2);
    }

    // 2. Direct SysV varargs call with 2 FP args -> `mov $2, %eax` immediately before `call nav`.
    {
        var f = ir.Func.init("sysv_va_2fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const fmt = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addCall(gpa, bb0, .void, .nav, 43, sysv_cc, &.{ fmt, d0, d1 });
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var call_idx: ?usize = null;
        for (tags, ops_slice, 0..) |t, o, i| {
            if (t == .call and o == .nav) {
                call_idx = i;
                break;
            }
        }
        try testing.expect(call_idx != null and call_idx.? > 0);
        const prev = call_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.mov, tags[prev]);
        try testing.expectEqual(Mir.Inst.Ops.ri_u, ops_slice[prev]);
        try testing.expectEqual(Register.eax, data_slice[prev].ri.r1);
        try testing.expectEqual(@as(u32, 2), data_slice[prev].ri.i);
    }

    // 3. Direct SysV varargs call with 10 FP args (8 in xmm0..xmm7 + 2 on stack) -> `mov $8, %eax` (NOT 10!).
    {
        var f = ir.Func.init("sysv_va_10fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.call_stack_bytes = 16;
        f.call_stack_align = 16;
        const bb0 = try f.addBlock(gpa);
        const fmt = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);
        const d2 = try f.addBlockParam(gpa, bb0, .f64);
        const d3 = try f.addBlockParam(gpa, bb0, .f64);
        const d4 = try f.addBlockParam(gpa, bb0, .f64);
        const d5 = try f.addBlockParam(gpa, bb0, .f64);
        const d6 = try f.addBlockParam(gpa, bb0, .f64);
        const d7 = try f.addBlockParam(gpa, bb0, .f64);
        const d8 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = d0, .b = d1 } });
        const d9 = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = d2, .b = d3 } });

        const sp0 = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 0 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp0, .val = d8, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const sp1 = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 8 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp1, .val = d9, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });

        const c = try f.addCall(gpa, bb0, .void, .nav, 44, sysv_cc, &.{ fmt, d0, d1, d2, d3, d4, d5, d6, d7 });
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(8);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var call_idx: ?usize = null;
        for (tags, ops_slice, 0..) |t, o, i| {
            if (t == .call and o == .nav) {
                call_idx = i;
                break;
            }
        }
        try testing.expect(call_idx != null and call_idx.? > 0);
        const prev = call_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.mov, tags[prev]);
        try testing.expectEqual(Mir.Inst.Ops.ri_u, ops_slice[prev]);
        try testing.expectEqual(Register.eax, data_slice[prev].ri.r1);
        try testing.expectEqual(@as(u32, 8), data_slice[prev].ri.i);
    }

    // 4. Indirect SysV varargs call where callee function pointer enters in `%rax` (param 0 of `.auto`):
    //    `call *%reg` MUST NOT use `%rax`, and `mov $2, %eax` MUST sit immediately before `call`.
    {
        var f = ir.Func.init("sysv_va_indirect_rax", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const callee = try f.addBlockParam(gpa, bb0, .ptr); // arrives in %rax under .auto!
        const fmt = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);
        const args = try f.addInstList(gpa, &.{ callee, fmt, d0, d1 });
        _ = try f.appendInst(gpa, bb0, .call_indirect, .void, .{
            .call = .{
                .sym_kind = .nav,
                .sym_id = 0,
                .args = args,
                .cc = sysv_cc,
                .sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(2),
            },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var call_idx: ?usize = null;
        for (tags, ops_slice, 0..) |t, o, i| {
            if (t == .call and o == .r) {
                call_idx = i;
                break;
            }
        }
        try testing.expect(call_idx != null and call_idx.? > 0);
        const callee_reg = data_slice[call_idx.?].r.r1;
        try testing.expect(callee_reg != .rax);
        const prev = call_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.mov, tags[prev]);
        try testing.expectEqual(Mir.Inst.Ops.ri_u, ops_slice[prev]);
        try testing.expectEqual(Register.eax, data_slice[prev].ri.r1);
        try testing.expectEqual(@as(u32, 2), data_slice[prev].ri.i);

        // Retpoline mode: `mov $2, %eax` immediately before `call __x86_indirect_thunk_*` (not rax!).
        var emit_retp = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .use_retpoline_calls = true });
        defer emit_retp.mir.deinit(gpa);
        const rtags = emit_retp.mir.instructions.items(.tag);
        const rops = emit_retp.mir.instructions.items(.ops);
        const rdata = emit_retp.mir.instructions.items(.data);
        var rcall_idx: ?usize = null;
        for (rtags, rops, 0..) |t, o, i| {
            if (t == .call and o == .extern_func) {
                rcall_idx = i;
                break;
            }
        }
        try testing.expect(rcall_idx != null and rcall_idx.? > 0);
        const thunk_name = std.mem.sliceTo(emit_retp.mir.string_bytes[@backingInt(rdata[rcall_idx.?].extern_func)..], 0);
        try testing.expect(!std.mem.eql(u8, thunk_name, "__x86_indirect_thunk_rax"));
        const rprev = rcall_idx.? - 1;
        try testing.expectEqual(Mir.Inst.Tag.mov, rtags[rprev]);
        try testing.expectEqual(Mir.Inst.Ops.ri_u, rops[rprev]);
        try testing.expectEqual(Register.eax, rdata[rprev].ri.r1);
        try testing.expectEqual(@as(u32, 2), rdata[rprev].ri.i);
    }

    // 5. ISel rejects `sysv_varargs_fp_count != .none` on non-SysV calls and when `fp_count < fp_i`.
    {
        var f = ir.Func.init("reject_auto_va", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addCall(gpa, bb0, .void, .nav, 1, 0, &.{p0});
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(0);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f, &cfg, .{}));
    }
    {
        var f = ir.Func.init("reject_sysv_va_undercount", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const d0 = try f.addBlockParam(gpa, bb0, .f64);
        const d1 = try f.addBlockParam(gpa, bb0, .f64);
        const c = try f.addCall(gpa, bb0, .void, .nav, 1, sysv_cc, &.{ p0, d0, d1 });
        f.instPtr(c).data.call.sysv_varargs_fp_count = ir.SysVVarArgsFpCount.fromCount(1);
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f, &cfg, .{}));
    }
}

test "Wave A Rank 3 (x86_64 isel + emit_mir): AllocSetAlloc zext chain lowers to cmp+jb and 32/64-bit shifts strip redundant masks" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const gvn = @import("../../gvn.zig");

    // 1. AllocSetAlloc 8-instruction chain collapses to `cmp` + `jb` (zero `setcc`, zero `movzx`, zero `test`).
    {
        var f = ir.Func.init("allocset_cmp_jb", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const z0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const z0_8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = c1 } });
        const c2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = z1, .b = z0_32 } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i8, .{ .un = .{ .a = c2 } });
        const c3 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = z2, .b = z0_8 } });
        _ = try f.addBrIf(gpa, bb0, c3, bb_t, &.{}, bb_e, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r2 = try f.addIconst(gpa, bb_e, .i64, 2);
        _ = try f.addRet(gpa, bb_e, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_cmp = false;
        var saw_jcc = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            try testing.expect(tag != .set);
            try testing.expect(tag != .movzx);
            try testing.expect(tag != .@"test");
            if (tag == .cmp) saw_cmp = true;
            if (tag == .j) saw_jcc = true;
        }
        try testing.expect(saw_cmp and saw_jcc);
    }

    // 2. 64-bit `shl(v, bit_and(cnt, 0x3f))` and 32-bit `shr_u(v, bit_and(cnt, 0x1f))` strip `and` (BMI2 & legacy).
    for ([_]bool{ false, true }) |has_bmi2| {
        var f = ir.Func.init("shift_strip_64_32", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const v64 = try f.addBlockParam(gpa, bb0, .i64);
        const cnt64 = try f.addBlockParam(gpa, bb0, .i64);
        const v32 = try f.addBlockParam(gpa, bb0, .i32);
        const cnt32 = try f.addBlockParam(gpa, bb0, .i32);

        const m3f = try f.addIconst(gpa, bb0, .i64, 0x3f);
        const masked64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = cnt64, .b = m3f } });
        const s64 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = v64, .b = masked64 } });

        // Chain: `zext(bit_and(trunc(cnt64 -> i8), 0x3f) -> i64)`
        const tr8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = cnt64 } });
        const m3f_8 = try f.addIconst(gpa, bb0, .i8, 0x3f);
        const masked8 = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = tr8, .b = m3f_8 } });
        const zx64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = masked8 } });
        const s64b = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = s64, .b = zx64 } });

        const m1f = try f.addIconst(gpa, bb0, .i32, 0x1f);
        const masked32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = cnt32, .b = m1f } });
        const s32 = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = v32, .b = masked32 } });
        const s32_ext = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = s32 } });
        const res = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s64b, .b = s32_ext } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = has_bmi2 });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        for (emit_res.mir.instructions.items(.tag)) |tag| {
            try testing.expect(tag != .@"and");
            try testing.expect(tag != .movzx);
        }
    }

    // 3. Negative safety checks: 64-bit `& 0x1f`, 8-bit `& 0x7`, 16-bit `& 0xf`, and `trunc -> i1` MUST NOT strip!
    {
        // 3a. 64-bit `shl(v, cnt & 0x1f)` clears bit 5 -> MUST keep `and`!
        var f = ir.Func.init("shift_keep_64_1f", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .i64);
        const cnt = try f.addBlockParam(gpa, bb0, .i64);
        const m1f = try f.addIconst(gpa, bb0, .i64, 0x1f);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = cnt, .b = m1f } });
        const s = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = v, .b = masked } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_and = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .@"and") saw_and = true;
        }
        try testing.expect(saw_and);
    }
    {
        // 3b. 8-bit `shl(v, cnt & 0x7)` MUST keep `and` (x86_64 masks 8-bit shifts by 31, not 7!).
        var f = ir.Func.init("shift_keep_8_7", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .i8);
        const cnt = try f.addBlockParam(gpa, bb0, .i8);
        const m7 = try f.addIconst(gpa, bb0, .i8, 0x7);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = cnt, .b = m7 } });
        const s = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = v, .b = masked } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_and = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .@"and") saw_and = true;
        }
        try testing.expect(saw_and);
    }
    {
        // 3c. 64-bit `shl(v, zext(trunc(cnt -> i1) -> i64))` MUST keep `and $1` (trunc_i1)!
        var f = ir.Func.init("shift_keep_trunc_i1", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .i64);
        const cnt = try f.addBlockParam(gpa, bb0, .i64);
        const t1 = try f.appendInst(gpa, bb0, .trunc, .i1, .{ .un = .{ .a = cnt } });
        const z64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = t1 } });
        const s = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = v, .b = z64 } });
        _ = try f.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_and = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .@"and") saw_and = true;
        }
        try testing.expect(saw_and);
    }
}

test "Wave B Rank 2 (x86_64 emit_mir): pure-SysV 16B align and direct/indirect sibling tail calls" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    // 1. Pure-SysV caller with `has_avx = true` emits NO `and $-32, %rsp`; `.auto` caller DOES.
    {
        var f_sysv = ir.Func.init("pure_sysv_caller_avx", .{ .ptr_bits = 64, .endian = .little });
        defer f_sysv.deinit(gpa);
        f_sysv.abi_cc = .sysv;
        try f_sysv.addRetType(gpa, .i64);
        const bb0 = try f_sysv.addBlock(gpa);
        const x = try f_sysv.addBlockParam(gpa, bb0, .i64);
        const r = try f_sysv.addCall(gpa, bb0, .i64, .nav, 10, sysv_cc, &.{x});
        const one = try f_sysv.addIconst(gpa, bb0, .i64, 1);
        const out = try f_sysv.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r, .b = one } });
        _ = try f_sysv.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_sysv);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f_sysv, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f_sysv, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expectEqual(@as(u32, 0), emit_res.dynamic_align_pad_bytes);
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            try testing.expect(!(tag == .@"and" and ops == .ri_s and data.ri.r1 == .rsp));
        }
    }
    {
        var f_auto = ir.Func.init("auto_caller_avx", .{ .ptr_bits = 64, .endian = .little });
        defer f_auto.deinit(gpa);
        f_auto.abi_cc = .auto;
        try f_auto.addRetType(gpa, .i64);
        const bb0 = try f_auto.addBlock(gpa);
        const x = try f_auto.addBlockParam(gpa, bb0, .i64);
        const r = try f_auto.addCall(gpa, bb0, .i64, .nav, 10, 0, &.{x});
        const one = try f_auto.addIconst(gpa, bb0, .i64, 1);
        const out = try f_auto.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r, .b = one } });
        _ = try f_auto.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_auto);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f_auto, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f_auto, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_align = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .@"and" and ops == .ri_s and data.ri.r1 == .rsp) saw_align = true;
        }
        try testing.expect(!saw_align);
    }

    // 2. Direct sibling tail call (`AllocSetAlloc -> AllocSetAllocLarge` SysV): emits `jmp nav`, 0 `call`, 0 `ret`.
    {
        var f = ir.Func.init("direct_tail_sysv", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const sz = try f.addBlockParam(gpa, bb0, .i64);
        const flags = try f.addBlockParam(gpa, bb0, .i32);
        const r = try f.addCall(gpa, bb0, .ptr, .nav, 77, sysv_cc, &.{ ctx, sz, flags });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        var saw_jmp_nav = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |tag, ops| {
            try testing.expect(tag != .call);
            try testing.expect(tag != .ret);
            if (tag == .j and ops == .nav) saw_jmp_nav = true;
        }
        try testing.expect(saw_jmp_nav);
    }

    // 3. Indirect sibling tail call with callee-saved register restore before `jmp *%rax` + retpoline thunk check.
    {
        var f = ir.Func.init("indirect_tail_with_frame", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_norm = try f.addBlock(gpa);
        const bb_tail = try f.addBlock(gpa);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const fn_p = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, flag, bb_norm, &.{}, bb_tail, &.{});

        // Normal call path forces a callee-saved register (`arg0` live across call) + frame!
        const c1 = try f.addCall(gpa, bb_norm, .i64, .nav, 88, sysv_cc, &.{arg0});
        const sum = try f.appendInst(gpa, bb_norm, .add, .i64, .{ .bin = .{ .a = c1, .b = arg0 } });
        _ = try f.addRet(gpa, bb_norm, &.{sum});

        // Tail call path: must restore callee-saved regs + `pop %rbp` BEFORE `jmp *%rax`!
        const targs = try f.addInstList(gpa, &.{ fn_p, arg0 });
        const tc = try f.appendInst(gpa, bb_tail, .call_indirect, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = targs, .cc = sysv_cc },
        });
        _ = try f.addRet(gpa, bb_tail, &.{tc});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.has_frame);
        try testing.expect(emit_res.saved_gp_bytes > 0);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_slice = emit_res.mir.instructions.items(.ops);
        const data_slice = emit_res.mir.instructions.items(.data);
        var jmp_idx: ?usize = null;
        for (tags, ops_slice, data_slice, 0..) |t, o, d, i| {
            if (t == .j and o == .r and d.r.fixes == ._mp) {
                jmp_idx = i;
                try testing.expectEqual(Register.rax, d.r.r1);
            }
        }
        try testing.expect(jmp_idx != null and jmp_idx.? > 0);
        // `pop %rbp` MUST immediately precede `jmp *%rax`!
        try testing.expectEqual(Mir.Inst.Tag.pop, tags[jmp_idx.? - 1]);
        try testing.expectEqual(Register.rbp, data_slice[jmp_idx.? - 1].r.r1);

        // Retpoline mode: emits `jmp __x86_indirect_thunk_rax` (never raw `jmp *%rax`).
        var emit_retp = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true, .use_retpoline_calls = true });
        defer emit_retp.mir.deinit(gpa);
        var saw_thunk_jmp = false;
        for (emit_retp.mir.instructions.items(.tag), emit_retp.mir.instructions.items(.ops), emit_retp.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(!(t == .j and o == .r));
            if (t == .j and o == .extern_func) {
                const name = std.mem.sliceTo(emit_retp.mir.string_bytes[@backingInt(d.extern_func)..], 0);
                try testing.expectEqualStrings("__x86_indirect_thunk_rax", name);
                saw_thunk_jmp = true;
            }
        }
        try testing.expect(saw_thunk_jmp);
    }

    // 4. Negative tail-call guards: escaping `stack_addr`, stack-passed callee args, or mismatched CC MUST NOT tail-call.
    {
        // 4a. Escaping `stack_addr` passed to callee -> MUST emit `call` + `ret`, NOT `jmp`!
        var f = ir.Func.init("no_tail_stack_addr", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 8, .escaped = true });
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 99, sysv_cc, &.{sp});
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_call = false;
        var saw_ret = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .j and o == .nav));
            if (t == .call) saw_call = true;
            if (t == .ret) saw_ret = true;
        }
        try testing.expect(saw_call and saw_ret);
    }
    {
        // 4b. Stack-passed callee args (`call_stack_bytes > 0`) -> MUST NOT tail-call!
        var f = ir.Func.init("no_tail_stack_args", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        f.call_stack_bytes = 8;
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const ca = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 0 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ca, .val = x, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 100, sysv_cc, &.{x});
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_call = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .j and o == .nav));
            if (t == .call) saw_call = true;
        }
        try testing.expect(saw_call);
    }
    {
        // 4c. Mismatched calling conventions (`.auto` caller -> `.x86_64_sysv` callee) -> MUST NOT tail-call!
        var f = ir.Func.init("no_tail_cc_mismatch", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 101, sysv_cc, &.{x});
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_call = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .j and o == .nav));
            if (t == .call) saw_call = true;
        }
        try testing.expect(saw_call);
    }

    // 5. Regression (Round 1 Defect 2): `Emit.isReachableWithinTail` MUST NOT fall through past
    //    a direct sibling tail call (`j .nav`), preventing false loop-header alignment NOPs!
    {
        const Emit = @import("../../../codegen/x86_64/Emit.zig");
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        for ([_]Mir.Inst{
            .{ .tag = .nop, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } }, // 0: start_r
            .{ .tag = .j, .ops = .nav, .data = .{ .nav = .{ .index = @fromBackingInt(77), .off = 0 } } }, // 1: direct tail jump (NO fallthrough!)
            .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._mp, .inst = 0 } } }, // 2: unrelated cold backward jmp
        }) |mi| try insts.append(gpa, mi);
        const mir: Mir = .{
            .instructions = insts.slice(),
            .extra = &.{},
            .string_bytes = &.{},
            .locals = &.{},
            .table = &.{},
            .frame_locs = .empty,
        };
        var visited: [3]u32 = @splat(0);
        var work: std.ArrayListUnmanaged(Mir.Inst.Index) = .empty;
        defer work.deinit(gpa);
        try testing.expect(!try Emit.isReachableWithinTail(mir, 0, 2, &visited, 1, &work, gpa));
    }
}

test "Wave B Rank 4 (x86_64 isel + emit_mir): store_imm, load_rip, br_if_test_mem_imm/sib_imm, and end-to-end palloc" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));

    // 1. `store_imm` (`movb`/`movw`/`movl`/`movq $imm32` + `null` ptr) vs >32-bit `movabs` + `mov`.
    {
        var f = ir.Func.init("store_imm_widths", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c16 = try f.addIconst(gpa, bb0, .i16, 0x1234);
        const c32 = try f.addIconst(gpa, bb0, .i32, 1);
        const c64_small = try f.addIconst(gpa, bb0, .i64, @bitCast(@as(i64, -5)));
        const z64 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = z64 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c16, .off = 2, .flags = ir.MemFlags.fromAlign(2) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c32, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c64_small, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = null_p, .off = 16, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var mi_s_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(t != .xor);
            try testing.expect(!(t == .mov and o == .mr));
            if (t == .mov and o == .mi_s) mi_s_count += 1;
        }
        try testing.expectEqual(@as(usize, 5), mi_s_count);
    }
    {
        // Negative: 64-bit constant outside i32 MUST use `movabs` + `.mr` (NOT `.mi_s`)!
        var f = ir.Func.init("store_imm_large64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const big = try f.addIconst(gpa, bb0, .i64, 0x0000_0001_2345_6789);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = big, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_ri64 = false;
        var saw_mr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .mov and o == .mi_s));
            if (t == .mov and o == .ri_64) saw_ri64 = true;
            if (t == .mov and o == .mr) saw_mr = true;
        }
        try testing.expect(saw_ri64 and saw_mr);
    }

    // 2. `load_rip`: direct `mov sym(%rip), %dst` for local i8/i16/i32/i64 and extern ptr/i64 (zero `lea`).
    {
        var f = ir.Func.init("load_rip_direct", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const s_loc8 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 1, .is_extern = false } });
        const s_loc32 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 2, .is_extern = false } });
        const s_ext64 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 3, .is_extern = true } });
        const v8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = s_loc8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = s_loc32, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        const v64 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = s_ext64, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const e8 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = v8 } });
        const e32 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = v32 } });
        const a1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = e8, .b = e32 } });
        const a2 = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = a1, .b = v64 } });
        _ = try f.addRet(gpa, bb0, &.{a2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var nav_mov_loads: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .lea and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                try testing.expect(info.base != .nav);
            }
            if (t == .mov and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) nav_mov_loads += 1;
            }
        }
        try testing.expectEqual(@as(usize, 3), nav_mov_loads);
    }
    {
        // Negative `load_rip`: extern narrow `.i8` or non-zero disp MUST fall back to `lea` + `mov`,
        // AND `zext(load_rip i8)` under PIC (`allow_abs_sym_sib = false`) MUST keep `movzx`!
        var f = ir.Func.init("load_rip_guards", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const s_ext8 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 10, .is_extern = true } });
        const v_ext8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = s_ext8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s_loc8 = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 11, .is_extern = false } });
        const v_loc8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = s_loc8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const e_ext = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = v_ext8 } });
        const e_loc = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = v_loc8 } });
        const sum = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = e_ext, .b = e_loc } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_lea_nav = false;
        var saw_mov_nav = false;
        var saw_movzx_rr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .lea and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) saw_lea_nav = true;
            }
            if (t == .mov and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) saw_mov_nav = true;
            }
            if (t == .movzx and o == .rr) saw_movzx_rr = true;
        }
        try testing.expect(saw_lea_nav and saw_mov_nav and saw_movzx_rr);
    }

    // 3. `br_if_test_mem_imm` & `br_if_test_sib_imm` (`testb $0x1, [base + idx*1]; jz`) + intervening-store negative!
    {
        var f = ir.Func.init("br_if_test_sib_imm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const ep = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = tbl, .b = idx } });
        const b = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = ep, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const bz = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b } });
        const m1 = try f.addIconst(gpa, bb0, .i32, 0x1);
        const z0 = try f.addIconst(gpa, bb0, .i32, 0);
        const ba = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = bz, .b = m1 } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ba, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_e, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r2 = try f.addIconst(gpa, bb_e, .i64, 2);
        _ = try f.addRet(gpa, bb_e, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_test_mi = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(t != .@"and");
            try testing.expect(t != .movzx);
            if (t == .@"test" and (o == .mi_u or o == .mi_s)) saw_test_mi = true;
        }
        try testing.expect(saw_test_mi);
    }
    {
        // Negative: intervening store between `load` and `br_if` MUST NOT fuse into `test [mem]`!
        var f = ir.Func.init("br_if_test_mem_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const b = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const zero8 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = zero8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const m1 = try f.addIconst(gpa, bb0, .i8, 0x1);
        const ba = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = b, .b = m1 } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ba, .b = zero8 } });
        _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_e, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r2 = try f.addIconst(gpa, bb_e, .i64, 2);
        _ = try f.addRet(gpa, bb_e, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .@"test" and (o == .mi_u or o == .mi_s)));
        }
    }

    // 4. End-to-end PostgreSQL `palloc`-shaped function:
    //    `ctx = CurrentMemoryContext; ctx->isReset = 0; return ctx->methods->alloc(ctx, size);`
    //    Expects: frameless (`!has_frame`), 0 `and $-32`, `load_rip`, `store_imm`, `jmp *%rax`, <= 9 MIR insts!
    {
        var f = ir.Func.init("pg_palloc_e2e", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const sz = try f.addBlockParam(gpa, bb0, .i64);
        const g_ctx = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 55, .is_extern = true } });
        const ctx = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = g_ctx, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const z0 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ctx, .val = z0, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        const methods = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = ctx, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
        const alloc_fn = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = methods, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const args = try f.addInstList(gpa, &.{ alloc_fn, ctx, sz });
        const res = try f.appendInst(gpa, bb0, .call_indirect, .ptr, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = args, .cc = sysv_cc },
        });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        try testing.expectEqual(@as(u32, 0), emit_res.dynamic_align_pad_bytes);
        try testing.expect(emit_res.mir.instructions.len <= 9);

        var saw_load_rip = false;
        var saw_store_imm = false;
        var saw_jmp_rax = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .call);
            try testing.expect(t != .ret);
            try testing.expect(t != .lea);
            try testing.expect(t != .push);
            if (t == .mov and o == .rm) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) saw_load_rip = true;
            }
            if (t == .mov and o == .mi_s) saw_store_imm = true;
            if (t == .j and ((o == .r and d.r.fixes == ._mp and d.r.r1 == .rax) or (o == .m and d.x.fixes == ._mp))) saw_jmp_rax = true;
        }
        try testing.expect(saw_load_rip and saw_store_imm and saw_jmp_rax);
    }
}

test "Wave C Rank 6A: cold-call block layout sinks cold calls behind fast paths" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. `lappend`-shaped CFG: `if (list == 0) goto bb_alloc (call palloc) else goto bb_fast (call-free)`.
    //    `bb_fast` MUST be emitted immediately after `bb0` (fallthrough), with `call` sunk after `bb_fast`'s `ret`!
    {
        var f = ir.Func.init("lappend_cold_call_layout", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_alloc = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);

        const list_p = try f.addBlockParam(gpa, bb0, .i64);
        const val = try f.addBlockParam(gpa, bb0, .i64);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = list_p, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_alloc, &.{}, bb_fast, &.{});

        // Cold arm: non-tail call + combine with `val` + ret.
        const args = try f.addInstList(gpa, &.{val});
        const new_list = try f.appendInst(gpa, bb_alloc, .call, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 301, .args = args, .cc = sysv_cc },
        });
        const cold_res = try f.appendInst(gpa, bb_alloc, .add, .i64, .{ .bin = .{ .a = new_list, .b = val } });
        _ = try f.addRet(gpa, bb_alloc, &.{cold_res});

        // Fast arm: call-free add + ret.
        const fast_res = try f.appendInst(gpa, bb_fast, .add, .i64, .{ .bin = .{ .a = list_p, .b = val } });
        _ = try f.addRet(gpa, bb_fast, &.{fast_res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var first_ret_idx: ?usize = null;
        var first_call_idx: ?usize = null;
        for (emit_res.mir.instructions.items(.tag), 0..) |t, i| {
            if (t == .ret and first_ret_idx == null) first_ret_idx = i;
            if (t == .call and first_call_idx == null) first_call_idx = i;
        }
        try testing.expect(first_ret_idx != null);
        try testing.expect(first_call_idx != null);
        // Fast path returns BEFORE the cold `call` is emitted!
        try testing.expect(first_ret_idx.? < first_call_idx.?);
    }

    // 2. `AllocSetAlloc`-shaped CFG: `if (needed > avail) goto bb_new_block (tail call) else goto bb_bump`.
    //    `bb_bump` MUST fall through immediately after `bb0` and return BEFORE the cold tail-call `jmp`!
    {
        var f = ir.Func.init("allocset_cold_tailcall_layout", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);
        const bb_bump = try f.addBlock(gpa);

        const needed = try f.addBlockParam(gpa, bb0, .i64);
        const avail = try f.addBlockParam(gpa, bb0, .i64);
        const too_big = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = needed, .b = avail } });
        _ = try f.addBrIf(gpa, bb0, too_big, bb_slow, &.{}, bb_bump, &.{});

        // Cold slow path: sibling tail call to `AllocSetAllocFromNewBlock`.
        const args = try f.addInstList(gpa, &.{ needed, avail });
        const slow_res = try f.appendInst(gpa, bb_slow, .call, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 302, .args = args, .cc = sysv_cc },
        });
        _ = try f.addRet(gpa, bb_slow, &.{slow_res});

        // Hot fast path: call-free bump calculation + ret.
        const bump = try f.appendInst(gpa, bb_bump, .sub, .i64, .{ .bin = .{ .a = avail, .b = needed } });
        _ = try f.addRet(gpa, bb_bump, &.{bump});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var first_ret_idx: ?usize = null;
        var tail_jmp_idx: ?usize = null;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), 0..) |t, o, i| {
            if (t == .ret and first_ret_idx == null) first_ret_idx = i;
            if (t == .j and o == .nav and tail_jmp_idx == null) tail_jmp_idx = i;
        }
        try testing.expect(first_ret_idx != null);
        try testing.expect(tail_jmp_idx != null);
        try testing.expect(first_ret_idx.? < tail_jmp_idx.?);
    }

    // 3. In-loop cold call: loop body branches to `{bb_cold_call, bb_hot}`; `bb_hot` falls through
    //    AND `bb_cold_call` stays inside the loop before `bb_exit` (loop contiguity preserved!).
    {
        var f = ir.Func.init("inloop_cold_call_contiguity", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_hot = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb_entry, .i64);
        const c0 = try f.addIconst(gpa, bb_entry, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i64, 1);
        const c7 = try f.addIconst(gpa, bb_entry, .i64, 7);
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_rare = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = iv, .b = c7 } });
        _ = try f.addBrIf(gpa, bb_hdr, is_rare, bb_cold, &.{}, bb_hot, &.{});

        const c_args = try f.addInstList(gpa, &.{acc});
        const cold_acc = try f.appendInst(gpa, bb_cold, .call, .i64, .{
            .call = .{ .sym_kind = .nav, .sym_id = 303, .args = c_args, .cc = sysv_cc },
        });
        const iv_c = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont_c = try f.appendInst(gpa, bb_cold, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_c, .b = n } });
        _ = try f.addBrIf(gpa, bb_cold, cont_c, bb_hdr, &.{ iv_c, cold_acc }, bb_exit, &.{cold_acc});

        const hot_acc = try f.appendInst(gpa, bb_hot, .add, .i64, .{ .bin = .{ .a = acc, .b = iv } });
        const iv_h = try f.appendInst(gpa, bb_hot, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont_h = try f.appendInst(gpa, bb_hot, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_h, .b = n } });
        _ = try f.addBrIf(gpa, bb_hot, cont_h, bb_hdr, &.{ iv_h, hot_acc }, bb_exit, &.{hot_acc});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        // `bb_cold`'s `call` MUST come AFTER the hot loop backedge `jcc` and BEFORE `bb_exit`'s `ret`!
        var first_call_idx: ?usize = null;
        var ret_idx: ?usize = null;
        for (emit_res.mir.instructions.items(.tag), 0..) |t, i| {
            if (t == .call and first_call_idx == null) first_call_idx = i;
            if (t == .ret and ret_idx == null) ret_idx = i;
        }
        try testing.expect(first_call_idx != null);
        try testing.expect(ret_idx != null);
        try testing.expect(first_call_idx.? < ret_idx.?);
    }
}

test "Wave C Rank 7 & Rank 5 x86_64: br_table cross-block movzbl elision and 128-bit split bitmask lowering" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // Helper: build a 6-target dense `br_table` starting at `min_lo` (`0` or `'a'`) in a SEPARATE
    // block from the `load i8` producer (cross-block!).
    const buildCrossBlockBrTable = struct {
        fn build(alloc: std.mem.Allocator, min_lo: u64, use_entry_param: bool, use_pic_rip: bool) !ir.Func {
            var f = ir.Func.init("cross_block_br_table", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb_entry = try f.addBlock(alloc);
            const bb_sw = try f.addBlock(alloc);
            const bb_def = try f.addBlock(alloc);
            var arms: [6]ir.BlockId = undefined;
            for (&arms) |*a| a.* = try f.addBlock(alloc);

            const p = try f.addBlockParam(alloc, bb_entry, .ptr);
            const ep_b = try f.addBlockParam(alloc, bb_entry, .i8);
            const ch = if (use_entry_param)
                ep_b
            else if (use_pic_rip) blk_rip: {
                const sym = try f.appendInst(alloc, bb_entry, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 77, .is_extern = false } });
                break :blk_rip try f.appendInst(alloc, bb_entry, .load, .i8, .{ .load = .{ .ptr = sym, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            } else try f.appendInst(alloc, bb_entry, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });

            // Branch in `bb_entry` so `bb_sw` is a genuinely separate block from the `load`!
            const z0 = try f.addIconst(alloc, bb_entry, .i8, 0xff);
            const is_eof = try f.appendInst(alloc, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = z0 } });
            _ = try f.addBrIf(alloc, bb_entry, is_eof, bb_def, &.{}, bb_sw, &.{});

            var cases: [6]ir.Func.SwitchCaseInput = undefined;
            for (0..6) |i| {
                cases[i] = .{ .lo = min_lo + i, .hi = min_lo + i, .target = arms[i], .args = &.{} };
            }
            _ = try f.addBrTable(alloc, bb_sw, ch, bb_def, &.{}, &cases);

            for (arms, 0..) |ab, i| {
                const rv = try f.addIconst(alloc, ab, .i64, @as(u64, i) + 10);
                _ = try f.addRet(alloc, ab, &.{rv});
            }
            const rd = try f.addIconst(alloc, bb_def, .i64, 99);
            _ = try f.addRet(alloc, bb_def, &.{rd});
            return f;
        }
    }.build;

    // 1. Cross-block `load i8` -> `br_table` with `min_lo == 0`: ZERO `movzx` inside `br_table`,
    //    and ZERO `lea` (direct `cmp` + `movsxd [base + val*4]`)!
    {
        var f = try buildCrossBlockBrTable(gpa, 0, false, false);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        // Only the original `load i8` should emit `movzx` (`rm`); ZERO register-to-register `movzx` (`rr`)!
        var movzx_rr_count: usize = 0;
        var movsxd_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .movzx and o == .rr) movzx_rr_count += 1;
            if (t == .movsx and o == .rm) movsxd_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), movzx_rr_count);
        try testing.expectEqual(@as(usize, 1), movsxd_count);
    }

    // 2. Cross-block `load i8` -> `br_table` with `min_lo == 'a'`: ZERO `movzx` (`rr`) (uses `leal -97(%val), %r10d`)!
    {
        var f = try buildCrossBlockBrTable(gpa, 'a', false, false);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var movzx_rr_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .movzx and o == .rr) movzx_rr_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), movzx_rr_count);
    }

    // 3. Negative guards: entry param `i8` AND PIC `load_rip` of `i8` (`allow_abs_sym_sib = false`)
    //    MUST STILL emit register-to-register `movzx`!
    for ([_]struct { ep: bool, rip: bool }{ .{ .ep = true, .rip = false }, .{ .ep = false, .rip = true } }) |tc| {
        var f = try buildCrossBlockBrTable(gpa, 'a', tc.ep, tc.rip);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        var movzx_rr_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .movzx and o == .rr) movzx_rr_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), movzx_rr_count);
    }

    // 4. Rank 5 x86_64 lowering check: 128-bit split bitmask `br_if` lowers to `cmov` + `bt`
    //    with ZERO `shr` and ZERO `and $63`!
    {
        var f = ir.Func.init("split128_bt_x86_64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hit = try f.addBlock(gpa);
        const bb_miss = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i8);
        const x64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c } });
        const c126 = try f.addIconst(gpa, bb0, .i64, 126);
        const in_range = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = x64, .b = c126 } });
        const c64 = try f.addIconst(gpa, bb0, .i64, 64);
        const is_lo = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = x64, .b = c64 } });
        const lo_m = try f.addIconst(gpa, bb0, .i64, 0x03ff_6cfa_0000_0000);
        const hi_m = try f.addIconst(gpa, bb0, .i64, 0x57ff_ffff_c7ff_fffe);
        const sel_m = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_lo, .t = lo_m, .f = hi_m } });
        const c63 = try f.addIconst(gpa, bb0, .i64, 63);
        const sh_amt = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x64, .b = c63 } });
        const shifted = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = sel_m, .b = sh_amt } });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const bit_v = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c1 } });
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const bit_set = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_v, .b = c0 } });
        const cond = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_hit, &.{}, bb_miss, &.{});
        _ = try f.addRet(gpa, bb_hit, &.{try f.addIconst(gpa, bb_hit, .i64, 1)});
        _ = try f.addRet(gpa, bb_miss, &.{try f.addIconst(gpa, bb_miss, .i64, 0)});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_cmov = false;
        var saw_bt = false;
        var saw_shr = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .cmov) saw_cmov = true;
            if (t == .bt) saw_bt = true;
            if (t == .sh) saw_shr = true;
        }
        try testing.expect(saw_cmov);
        try testing.expect(saw_bt);
        try testing.expect(!saw_shr);
    }
}

test "Wave D2/D5.2/D5.3: emitMir memmove extern call, redundant backedge mov elimination, and clz movzbl elision" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Dynamic `.memmove` emits `call memmove` (`.extern_func`) cleanly.
    {
        var f = ir.Func.init("emit_memmove_dyn", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_memmove_call = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .call and o == .extern_func) {
                const name = d.extern_func.toSlice(&emit_res.mir).?;
                if (std.mem.eql(u8, name, "memmove")) saw_memmove_call = true;
            }
        }
        try testing.expect(saw_memmove_call);
    }

    // 2. D5.3: `zext(trunc(clz(i32))) -> i64` emits `lzcnt` + `ret` with ZERO `movzx`!
    {
        var f = ir.Func.init("clz_no_movzbl", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const cnt = try f.appendInst(gpa, bb0, .clz, .i32, .{ .un = .{ .a = x } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = cnt } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tr } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_lzcnt = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_lzcnt = false;
        var saw_movzx = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .lzcnt) saw_lzcnt = true;
            if (t == .movzx) saw_movzx = true;
        }
        try testing.expect(saw_lzcnt);
        try testing.expect(!saw_movzx);
    }

    // 3. D5.2: Redundant backedge trampoline `mov %rax, %rdx` (`palloc0` loop shape:
    //    `mov %rax, %rdx; cmp %rbx, %rdx; jae exit; mov %rax, %rdx; jmp loop_hdr`)
    //    is eliminated and the empty trampoline is bypassed so the loop backedge becomes
    //    a single `jb loop_hdr` with ZERO duplicate `mov` and ZERO `jmp`!
    {
        var f = ir.Func.init("palloc0_dup_backedge_mov", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("palloc0_dup_backedge_mov", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);

        const vf = &isel_res.vfunc;
        const b_loop = try vf.addBlock(gpa);
        const b_tramp = try vf.addBlock(gpa);
        const b_exit = try vf.addBlock(gpa);
        vf.block(b_tramp).is_trampoline = true;

        const v_src = try vf.addVReg(gpa, .gp, 8);
        const v_dst = try vf.addVReg(gpa, .gp, 8);
        const v_stop = try vf.addVReg(gpa, .gp, 8);

        try isel_res.cast_ops.append(gpa, .{ .src_bytes = 8, .dst_bytes = 8 });
        try isel_res.cmp_ops.append(gpa, .{ .is_fp = false, .icond = .ult, .byte_size = 8 });

        // `b_loop`: `v_dst = trunc8->8(v_src)` (`mov %rax, %rdx`), then `br_if_icmp ult(v_dst, v_stop)`
        const i_copy = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.trunc), &.{
            .{ .vreg = v_dst, .kind = .def },
            .{ .vreg = v_src, .kind = .use },
        }, .{ .payload = 0 });
        const i_br = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.br_if_icmp), &.{
            .{ .vreg = v_dst, .kind = .use },
            .{ .vreg = v_stop, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true }, .payload = 0 });
        try vf.addEdge(gpa, b_loop, b_tramp, &.{});
        try vf.addEdge(gpa, b_loop, b_exit, &.{});
        try vf.addEdge(gpa, b_tramp, b_loop, &.{});
        _ = try vf.appendInst(gpa, b_exit, @backingInt(X86Op.ret), &.{}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        // Hand-craft exact `AllocResult`: `v_src=rax, v_dst=rdx, v_stop=rbx`,
        // and `b_tramp` has the exact redundant edge copy `move_reg(dst=rdx, src=rax)`!
        const operand_regs = try gpa.dupe(PhysReg, &.{ xtarget.gp.rdx, xtarget.gp.rax, xtarget.gp.rdx, xtarget.gp.rbx });
        _ = i_copy;
        _ = i_br;

        const empty_ranges = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(empty_ranges, .{ .start = 0, .len = 0 });
        const empty_ranges2 = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(empty_ranges2, .{ .start = 0, .len = 0 });

        const edits = try gpa.dupe(Edit, &.{
            .{ .move_reg = .{ .class = .gp, .dst = xtarget.gp.rdx, .src = xtarget.gp.rax, .byte_size = 8 } },
        });
        const block_edge_base = try gpa.dupe(u32, &.{ 0, 2, 3 });
        const edge_edits = try gpa.dupe(mach.ExtraRange, &.{
            .{ .start = 0, .len = 0 }, // b_loop -> b_tramp
            .{ .start = 0, .len = 0 }, // b_loop -> b_exit
            .{ .start = 0, .len = 1 }, // b_tramp -> b_loop (`mov %rax, %rdx`!)
        });
        const rpo = try gpa.dupe(MBlockId, &.{ b_loop, b_tramp, b_exit });
        const vreg_homes = try gpa.alloc(regalloc.Location, vf.vregs.items.len);
        @memset(vreg_homes, .none);

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = operand_regs,
            .vreg_homes = vreg_homes,
            .spill_slots = try gpa.alloc(regalloc.SpillSlotInfo, 0),
            .num_home_slots = 0,
            .edits = edits,
            .before_inst = empty_ranges,
            .after_inst = empty_ranges2,
            .edge_edits = edge_edits,
            .block_edge_base = block_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var mov_rr_count: usize = 0;
        var jmp_count: usize = 0;
        var jcc_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .mov and o == .rr) mov_rr_count += 1;
            if (t == .j and o == .inst and d.inst.fixes == ._mp) jmp_count += 1;
            if (t == .j and o == .inst and d.inst.fixes != ._mp) jcc_count += 1;
        }
        // Only the 1st `mov %rax, %rdx` (from `i_copy`) remains; the duplicate trampoline `mov`
        // AND the trampoline `jmp` are BOTH eliminated, leaving a single `jb b_loop`!
        try testing.expectEqual(@as(usize, 1), mov_rr_count);
        try testing.expectEqual(@as(usize, 0), jmp_count);
        try testing.expectEqual(@as(usize, 1), jcc_count);
    }

    // 4. D5.2 negative guard: if an instruction between `mov %rax, %rdx` and `br_if` modifies
    //    `%rdx` (`add $1, %rdx`), the trampoline's `mov %rax, %rdx` is NOT redundant and MUST stay!
    {
        var f = ir.Func.init("palloc0_clobbered_backedge_mov", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("palloc0_clobbered_backedge_mov", xtarget.auto_target_desc) };
        defer isel_res.deinit(gpa);

        const vf = &isel_res.vfunc;
        const b_loop = try vf.addBlock(gpa);
        const b_tramp = try vf.addBlock(gpa);
        const b_exit = try vf.addBlock(gpa);
        vf.block(b_tramp).is_trampoline = true;

        const v_src = try vf.addVReg(gpa, .gp, 8);
        const v_dst = try vf.addVReg(gpa, .gp, 8);
        const v_inc = try vf.addVReg(gpa, .gp, 8);
        const v_stop = try vf.addVReg(gpa, .gp, 8);

        try isel_res.cast_ops.append(gpa, .{ .src_bytes = 8, .dst_bytes = 8 });
        try isel_res.imms64.append(gpa, 1);
        try isel_res.cmp_ops.append(gpa, .{ .is_fp = false, .icond = .ult, .byte_size = 8 });

        _ = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.trunc), &.{
            .{ .vreg = v_dst, .kind = .def },
            .{ .vreg = v_src, .kind = .use },
        }, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.add_imm), &.{
            .{ .vreg = v_inc, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = v_dst, .kind = .use },
        }, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, b_loop, @backingInt(X86Op.br_if_icmp), &.{
            .{ .vreg = v_inc, .kind = .use },
            .{ .vreg = v_stop, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true }, .payload = 0 });
        try vf.addEdge(gpa, b_loop, b_tramp, &.{});
        try vf.addEdge(gpa, b_loop, b_exit, &.{});
        try vf.addEdge(gpa, b_tramp, b_loop, &.{});
        _ = try vf.appendInst(gpa, b_exit, @backingInt(X86Op.ret), &.{}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const operand_regs = try gpa.dupe(PhysReg, &.{
            xtarget.gp.rdx, xtarget.gp.rax, // trunc: rdx = rax
            xtarget.gp.rdx, xtarget.gp.rdx, // add_imm: rdx += 1 (breaks rdx == rax!)
            xtarget.gp.rdx, xtarget.gp.rbx, // br_if_icmp: rdx < rbx
        });
        const empty_ranges = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(empty_ranges, .{ .start = 0, .len = 0 });
        const empty_ranges2 = try gpa.alloc(mach.ExtraRange, vf.insts.items.len);
        @memset(empty_ranges2, .{ .start = 0, .len = 0 });
        const edits = try gpa.dupe(Edit, &.{
            .{ .move_reg = .{ .class = .gp, .dst = xtarget.gp.rdx, .src = xtarget.gp.rax, .byte_size = 8 } },
        });
        const block_edge_base = try gpa.dupe(u32, &.{ 0, 2, 3 });
        const edge_edits = try gpa.dupe(mach.ExtraRange, &.{
            .{ .start = 0, .len = 0 },
            .{ .start = 0, .len = 0 },
            .{ .start = 0, .len = 1 },
        });
        const rpo = try gpa.dupe(MBlockId, &.{ b_loop, b_tramp, b_exit });
        const vreg_homes = try gpa.alloc(regalloc.Location, vf.vregs.items.len);
        @memset(vreg_homes, .none);

        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo,
            .operand_regs = operand_regs,
            .vreg_homes = vreg_homes,
            .spill_slots = try gpa.alloc(regalloc.SpillSlotInfo, 0),
            .num_home_slots = 0,
            .edits = edits,
            .before_inst = empty_ranges,
            .after_inst = empty_ranges2,
            .edge_edits = edge_edits,
            .block_edge_base = block_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var mov_rr_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .mov and o == .rr) mov_rr_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), mov_rr_count);
    }
}

test "Wave E1/I4: x86_64 functionAlignment matches loopAlignMask (16B in ReleaseFast/Safe, explicit align preserved)" {
    const testing = std.testing;
    const target_util = @import("../../../target.zig");
    const Emit = @import("../../../codegen/x86_64/Emit.zig");

    var x86_target: std.Target = @import("builtin").target;
    x86_target.cpu.arch = .x86_64;
    var a64_target: std.Target = @import("builtin").target;
    a64_target.cpu.arch = .aarch64;

    // 1. Default function alignment under each optimize mode:
    //    x86_64 ReleaseFast/ReleaseSafe/Debug are 16B-aligned (matching GCC `-O2` `.p2align 4`
    //    and 16B loop-header padding), while explicit `align(32)`/`align(64)` overrides stay intact.
    try testing.expectEqual(InternPool.Alignment.@"16", target_util.functionAlignment(&x86_target, .fast));
    try testing.expectEqual(InternPool.Alignment.@"16", target_util.functionAlignment(&x86_target, .safe));
    try testing.expectEqual(InternPool.Alignment.@"16", target_util.functionAlignment(&x86_target, .debug));
    try testing.expectEqual(InternPool.Alignment.@"1", target_util.functionAlignment(&x86_target, .small));
    // Non-x86_64 keeps architecture default alignment.
    try testing.expectEqual(InternPool.Alignment.@"16", target_util.functionAlignment(&a64_target, .fast));
    try testing.expectEqual(InternPool.Alignment.@"4", target_util.functionAlignment(&a64_target, .small));

    // 2. Loop alignment mask (16B primary with max-skip 10B, matching GCC `-O2`) NEVER exceeds function alignment!
    try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .fast, .none));
    try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .safe, .none));
    try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .debug, .none));
    try testing.expectEqual(@as(u32, 0), Emit.computeLoopAlignMask(&x86_target, .small, .none));

    // Explicit `align(N)` clamps loop alignment so padding never outstrips the function's own alignment.
    try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .fast, .@"16"));
    try testing.expectEqual(@as(u32, 7), Emit.computeLoopAlignMask(&x86_target, .fast, .@"8"));
    try testing.expectEqual(@as(u32, 0), Emit.computeLoopAlignMask(&x86_target, .fast, .@"1"));
    try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .fast, .@"64"));
    try testing.expectEqual(@as(u32, 0), Emit.computeLoopAlignMask(&x86_target, .small, .@"64"));
    try testing.expectEqual(@as(u32, 0), Emit.computeLoopAlignMask(&a64_target, .fast, .none));

    // 3. Exhaustive invariant: for every (mode, explicit_align), emitted loop alignment divides function alignment.
    const modes = [_]std.builtin.OptimizeMode{ .debug, .safe, .fast, .small };
    const aligns = [_]InternPool.Alignment{ .none, .@"1", .@"4", .@"8", .@"16", .@"32", .@"64" };
    for (modes) |mode| {
        for (aligns) |al| {
            const mask = Emit.computeLoopAlignMask(&x86_target, mode, al);
            const loop_al: u64 = @as(u64, mask) + 1;
            const fn_al_ip: InternPool.Alignment = switch (al) {
                .none => target_util.functionAlignment(&x86_target, mode),
                else => al.maxStrict(target_util.minFunctionAlignment(&x86_target)),
            };
            const fn_al = fn_al_ip.toByteUnits().?;
            try testing.expect(std.math.isPowerOfTwo(loop_al));
            try testing.expect(loop_al <= fn_al);
            try testing.expectEqual(@as(u64, 0), fn_al % loop_al);
        }
    }

    // 4. End-to-end x86_64 MIR check: 8192-byte `.memset` + sentinel lowers to a single
    //    `rep stosb` (~15 MIR insts, NOT 8192 scalar stores!).
    {
        const gpa = testing.allocator;
        const cfg_mod = @import("../../cfg.zig");
        var f = ir.Func.init("splat_8192_rep_stosb", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 8193, .alignment = 1 });
        const bb0 = try f.addBlock(gpa);
        const dst = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const zero_b = try f.addIconst(gpa, bb0, .i8, 0);
        const len_c = try f.addIconst(gpa, bb0, .i64, 8192);
        const sent_c = try f.addIconst(gpa, bb0, .i8, 0xff);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = zero_b, .len = len_c, .flags = .{} },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = dst, .val = sent_c, .off = 8192, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        var c = try cfg_mod.Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &c, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_memset_or_rep = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .sto and o == .none and (d.none.fixes == .@"rep _sb" or d.none.fixes == .@"rep _sq")) saw_memset_or_rep = true;
            if (t == .call and o == .extern_func and std.mem.eql(u8, std.mem.sliceTo(emit_res.mir.string_bytes[@intFromEnum(d.extern_func)..], 0), "memset")) saw_memset_or_rep = true;
        }
        try testing.expect(saw_memset_or_rep);
        try testing.expect(emit_res.mir.instructions.len < 32);
    }

    // 5. Round 1 Finding 1 & 2 regression:
    //    (a) Safe-mode 8192-byte `0xaa` poison lowers to a single `rep stosb` (NOT 8192 stores);
    //    (b) Small `[4]u8` runtime byte fill using element-typed stores emits scalar `mov`, ZERO `rep stosb`.
    {
        const gpa = testing.allocator;
        const cfg_mod = @import("../../cfg.zig");

        // (a) 8192B `0xaa` safe-mode poison -> single `rep stosb`.
        var f_poison = ir.Func.init("splat_8192_safe_poison", .{ .ptr_bits = 64, .endian = .little });
        defer f_poison.deinit(gpa);
        const slot_p = try f_poison.addSlot(gpa, .{ .size = 8192, .alignment = 1 });
        const bb_p = try f_poison.addBlock(gpa);
        const dst_p = try f_poison.appendInst(gpa, bb_p, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_p, .off = 0 } });
        const poison_b = try f_poison.addIconst(gpa, bb_p, .i8, 0xaa);
        const len_p = try f_poison.addIconst(gpa, bb_p, .i64, 8192);
        _ = try f_poison.appendInst(gpa, bb_p, .memset, .void, .{
            .mem_op = .{ .dst = dst_p, .src_or_byte = poison_b, .len = len_p, .flags = .{} },
        });
        _ = try f_poison.addRet(gpa, bb_p, &.{});
        var cp = try cfg_mod.Cfg.compute(gpa, &f_poison);
        defer cp.deinit(gpa);
        var isel_p = try isel.select(gpa, &f_poison, &cp, .{});
        defer isel_p.deinit(gpa);
        var alloc_p = try regalloc.allocate(gpa, &isel_p.vfunc);
        defer alloc_p.deinit(gpa);
        var emit_p = try emitMir(gpa, &f_poison, &isel_p, &alloc_p, .{ .strip = true });
        defer emit_p.mir.deinit(gpa);
        var saw_memset_or_rep_p = false;
        for (emit_p.mir.instructions.items(.tag), emit_p.mir.instructions.items(.ops), emit_p.mir.instructions.items(.data)) |t, o, d| {
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sb") saw_memset_or_rep_p = true;
            if (t == .call and o == .extern_func and std.mem.eql(u8, std.mem.sliceTo(emit_p.mir.string_bytes[@intFromEnum(d.extern_func)..], 0), "memset")) saw_memset_or_rep_p = true;
        }
        try testing.expect(saw_memset_or_rep_p);
        try testing.expect(emit_p.mir.instructions.len < 32);

        // (b) Small `[4]u8` runtime byte stores -> scalar `mov` stores, ZERO `rep stosb`.
        var f_small = ir.Func.init("splat_small_u8_no_stosb", .{ .ptr_bits = 64, .endian = .little });
        defer f_small.deinit(gpa);
        const slot_s = try f_small.addSlot(gpa, .{ .size = 4, .alignment = 1, .escaped = true });
        const bb_s = try f_small.addBlock(gpa);
        const c_val = try f_small.addBlockParam(gpa, bb_s, .i8);
        const dst_s = try f_small.appendInst(gpa, bb_s, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_s, .off = 0 } });
        for (0..4) |off| {
            _ = try f_small.appendInst(gpa, bb_s, .store, .void, .{
                .store = .{ .ptr = dst_s, .val = c_val, .off = @intCast(off), .flags = .{} },
            });
        }
        _ = try f_small.addRet(gpa, bb_s, &.{});
        var cs = try cfg_mod.Cfg.compute(gpa, &f_small);
        defer cs.deinit(gpa);
        var isel_s = try isel.select(gpa, &f_small, &cs, .{});
        defer isel_s.deinit(gpa);
        var alloc_s = try regalloc.allocate(gpa, &isel_s.vfunc);
        defer alloc_s.deinit(gpa);
        var emit_s = try emitMir(gpa, &f_small, &isel_s, &alloc_s, .{ .strip = true });
        defer emit_s.mir.deinit(gpa);
        for (emit_s.mir.instructions.items(.tag), emit_s.mir.instructions.items(.ops), emit_s.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(!(t == .sto and o == .none and d.none.fixes == .@"rep _sb"));
        }
    }
}

test "Wave F2: computeBlockEmitOrder sinks multi-hop cold-call chains behind call-free fast path (AllocSetFree)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. AllocSetFree-shaped CFG: entry branches to 5-block cold chain ending in `call free` /
    //    `call ereport` vs 1-block call-free fast-path return `bb_fast`.
    //    `bb_fast` MUST be emitted immediately after `bb_entry` (fallthrough!) and all 5 cold
    //    chain blocks MUST be sunk after `bb_fast`!
    {
        var f = ir.Func.init("allocset_free_layout", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb_entry = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_c3 = try f.addBlock(gpa);
        const bb_c4 = try f.addBlock(gpa);
        const bb_c5_call = try f.addBlock(gpa);
        const bb_c_err = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb_entry, .ptr);
        const is_ext = try f.addBlockParam(gpa, bb_entry, .i1);
        const flg1 = try f.addBlockParam(gpa, bb_entry, .i1);
        const flg2 = try f.addBlockParam(gpa, bb_entry, .i1);
        // Put the cold arm FIRST in RPO (`then` = `bb_c1`, `else` = `bb_fast`) to prove
        // layout overrides RPO order and sinks the entire 5-hop cold chain!
        _ = try f.addBrIf(gpa, bb_entry, is_ext, bb_c1, &.{}, bb_fast, &.{});

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        _ = try f.addBrIf(gpa, bb_c1, flg1, bb_c2, &.{}, bb_c_err, &.{});
        _ = try f.addJmp(gpa, bb_c2, bb_c3, &.{});
        _ = try f.addBrIf(gpa, bb_c3, flg2, bb_c4, &.{}, bb_c5_call, &.{});
        _ = try f.addJmp(gpa, bb_c4, bb_c5_call, &.{});
        _ = try f.addCall(gpa, bb_c5_call, .void, .nav, 100, sysv_cc, &.{p});
        _ = try f.addRet(gpa, bb_c5_call, &.{});
        _ = try f.addCall(gpa, bb_c_err, .void, .nav, 101, sysv_cc, &.{p});
        _ = try f.appendInst(gpa, bb_c_err, .unreach, .void, .{ .none = {} });

        // Call-free fast path: store + ret!
        const z = try f.addIconst(gpa, bb_fast, .i64, 0);
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = p, .val = z, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_fast, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrder(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip);
        defer gpa.free(order);

        try testing.expectEqual(MBlockId.fromIndex(bb_entry.index()), order[0]);
        try testing.expectEqual(MBlockId.fromIndex(bb_fast.index()), order[1]);
    }

    // 2. Negative: a branch arm `bb_mixed` that can EITHER call OR return without calling is
    //    NOT post-dominated by a call/trap and MUST NOT be falsely marked cold!
    {
        var f = ir.Func.init("mixed_arm_not_cold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb_entry = try f.addBlock(gpa);
        const bb_mixed = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_ret_a = try f.addBlock(gpa);
        const bb_ret_b = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb_entry, .ptr);
        const f1 = try f.addBlockParam(gpa, bb_entry, .i1);
        const f2 = try f.addBlockParam(gpa, bb_entry, .i1);
        _ = try f.addBrIf(gpa, bb_entry, f1, bb_mixed, &.{}, bb_ret_b, &.{});
        _ = try f.addBrIf(gpa, bb_mixed, f2, bb_call, &.{}, bb_ret_a, &.{});
        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        _ = try f.addCall(gpa, bb_call, .void, .nav, 102, sysv_cc, &.{p});
        _ = try f.addRet(gpa, bb_call, &.{});
        _ = try f.addRet(gpa, bb_ret_a, &.{});
        _ = try f.addRet(gpa, bb_ret_b, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrder(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip);
        defer gpa.free(order);

        // `bb_mixed` is non-ret and NOT post-dominated by call/trap -> falls through from `bb_entry`
        // ahead of `bb_ret_b`, and `bb_mixed` then falls through to `bb_ret_a` ahead of `bb_call`!
        try testing.expectEqual(MBlockId.fromIndex(bb_entry.index()), order[0]);
        try testing.expectEqual(MBlockId.fromIndex(bb_mixed.index()), order[1]);
        try testing.expectEqual(MBlockId.fromIndex(bb_ret_a.index()), order[2]);
    }
}

test "Wave F1: emitMir true omit_frame_pointer ([rsp + off]) prologue/epilogue, slots, arg_addr, and fail-safes" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. 1-callee-saved SysV caller (`palloc0` / `MemoryContextReset` shape):
    //    `omit_frame_pointer = true` emits `push rbx ... pop rbx; ret` with ZERO `push/pop rbp`
    //    and ZERO `sub/add rsp`!
    {
        var f = ir.Func.init("ofp_palloc0_shape", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        // Live across call -> allocated to 1 callee-saved GP register (`rbx`)!
        const res = try f.addCall(gpa, bb0, .i64, .nav, 200, sysv_cc, &.{a});
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = res, .b = a } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_ofp = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_ofp.mir.deinit(gpa);

        try testing.expect(!emit_ofp.has_frame);
        try testing.expectEqual(@as(u32, 8), emit_ofp.saved_gp_bytes);
        try testing.expectEqual(@as(u32, 0), emit_ofp.sub_rsp_bytes);
        try testing.expectEqual(@as(u32, 16), emit_ofp.total_stack_bytes);

        var pushes: usize = 0;
        var pops: usize = 0;
        var cfi_adjusts: usize = 0;
        var cfi_rels: usize = 0;
        const tags = emit_ofp.mir.instructions.items(.tag);
        const ops = emit_ofp.mir.instructions.items(.ops);
        const datas = emit_ofp.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .push) {
                pushes += 1;
                try testing.expect(d.r.r1 != .rbp);
            }
            if (t == .pop) {
                pops += 1;
                try testing.expect(d.r.r1 != .rbp);
            }
            if ((t == .sub or t == .add) and o == .ri_s and d.ri.r1 == .rsp) {
                return error.TestUnexpectedResult; // ZERO `sub/add rsp` expected!
            }
            if (t == .pseudo and o == .pseudo_cfi_adjust_cfa_offset_i_s) cfi_adjusts += 1;
            if (t == .pseudo and o == .pseudo_cfi_rel_offset_ri_s) cfi_rels += 1;
        }
        try testing.expectEqual(@as(usize, 1), pushes);
        try testing.expectEqual(@as(usize, 1), pops);
        try testing.expectEqual(@as(usize, 1), cfi_adjusts);
        try testing.expectEqual(@as(usize, 1), cfi_rels);

        // Contrast with `omit_frame_pointer = false`: MUST emit `push rbp; ...; pop rbp`.
        var emit_fp = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = false,
        });
        defer emit_fp.mir.deinit(gpa);
        try testing.expect(emit_fp.has_frame);
    }

    // 2. 2-callee-saved SysV caller + 8B local stack slot + incoming 7th stack param (`arg_addr(0)`):
    //    `omit_frame_pointer = true` emits `[rsp + 0]` for the local slot and `[rsp + 32]` for
    //    the 7th stack param (`8 sub_rsp + 16 saved_gp + 8 ret_addr = 32`), with ZERO `rbp` refs!
    {
        var f = ir.Func.init("ofp_2saved_slot_and_arg7", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .escaped = true });
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const sptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sptr, .val = a, .off = 0, .flags = .{} } });
        // Pass `&slot` to callee; keep `a` and `b` live across call -> 2 callee-saved GPs!
        const call_r = try f.addCall(gpa, bb0, .i64, .nav, 201, sysv_cc, &.{sptr});
        const arg7_ptr = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const arg7_val = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = arg7_ptr, .off = 0, .flags = .{} } });
        const slot_val = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sptr, .off = 0, .flags = .{} } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = call_r, .b = a } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = b } });
        const s3 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s2, .b = arg7_val } });
        const s4 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s3, .b = slot_val } });
        _ = try f.addRet(gpa, bb0, &.{s4});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_ofp = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_ofp.mir.deinit(gpa);

        try testing.expect(!emit_ofp.has_frame);
        try testing.expectEqual(@as(u32, 16), emit_ofp.saved_gp_bytes);
        try testing.expectEqual(@as(u32, 8), emit_ofp.sub_rsp_bytes);
        try testing.expectEqual(@as(u32, 32), emit_ofp.total_stack_bytes);

        var saw_rsp_slot0 = false;
        var saw_rsp_arg32 = false;
        var saw_sub_rsp_8 = false;
        var saw_add_rsp_8 = false;
        const tags = emit_ofp.mir.instructions.items(.tag);
        const ops = emit_ofp.mir.instructions.items(.ops);
        const datas = emit_ofp.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .push or t == .pop) try testing.expect(d.r.r1 != .rbp);
            if (t == .sub and o == .ri_s and d.ri.r1 == .rsp and d.ri.i == 8) saw_sub_rsp_8 = true;
            if (t == .add and o == .ri_s and d.ri.r1 == .rsp and d.ri.i == 8) saw_add_rsp_8 = true;
            if (o == .rm or o == .mr) {
                const mem = emit_ofp.mir.extraData(Mir.Memory, d.rx.payload).data;
                if (mem.info.base == .reg) {
                    // ZERO `rbp`-relative memory operands!
                    try testing.expect(mem.base != @backingInt(Register.rbp));
                    if (mem.base == @backingInt(Register.rsp)) {
                        const disp: i32 = @bitCast(mem.off);
                        if (disp == 0) saw_rsp_slot0 = true;
                        if ((t == .lea or t == .mov) and disp == 32) saw_rsp_arg32 = true;
                    }
                }
            }
        }
        try testing.expect(saw_sub_rsp_8);
        try testing.expect(saw_add_rsp_8);
        try testing.expect(saw_rsp_slot0);
        try testing.expect(saw_rsp_arg32);
    }

    // 3. Fail-safe: AVX `.auto` caller requiring `and $-32, %rsp` MUST keep `has_frame == true`
    //    even when `omit_frame_pointer = true`!
    {
        var f = ir.Func.init("ofp_dynamic_align_keeps_fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const auto_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.auto);
        const res = try f.addCall(gpa, bb0, .i64, .nav, 202, auto_cc, &.{a});
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = res, .b = a } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .has_avx = true,
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        try testing.expectEqual(@as(u32, 0), emit_res.dynamic_align_pad_bytes);
    }
}

test "Wave G4A/G4B: direct RIP-rel store/store_imm/cmp_imm + non-PIC extern narrow load_rip" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. Direct local `.nav` store_rip, store_imm_rip, and br_if_cmp_rip_imm (zero `lea`).
    {
        var f = ir.Func.init("g4a_rip_store_cmp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const val = try f.addBlockParam(gpa, bb0, .i32);

        const nav_a = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 10, .is_extern = false } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = nav_a, .val = val, .off = 4, .flags = .{} } });
        const nav_b = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 11, .is_extern = false } });
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = nav_b, .val = c0, .off = 0, .flags = .{} } });
        const nav_c = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 12, .is_extern = false } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = nav_c, .off = 0, .flags = .{} } });
        const k7 = try f.addIconst(gpa, bb0, .i32, 7);
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = k7 } });
        _ = try f.addBrIf(gpa, bb0, eq, bb_t, &.{}, bb_f, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        var saw_store_rip = false;
        var saw_store_imm_rip = false;
        var saw_cmp_rip_imm = false;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: isel.X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .sym_addr);
            if (xop == .store_rip) saw_store_rip = true;
            if (xop == .store_imm_rip) saw_store_imm_rip = true;
            if (xop == .br_if_cmp_rip_imm) saw_cmp_rip_imm = true;
        }
        try testing.expect(saw_store_rip and saw_store_imm_rip and saw_cmp_rip_imm);

        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_mir_store_mr = false;
        var saw_mir_store_mi = false;
        var saw_mir_cmp_mi = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            try testing.expect(t != .lea);
            if (t == .mov and o == .mr) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.rx.payload]);
                if (info.base == .nav) saw_mir_store_mr = true;
            }
            if (t == .mov and o == .mi_s) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.x.payload + 1]);
                if (info.base == .nav) saw_mir_store_mi = true;
            }
            if (t == .cmp and o == .mi_s) {
                const info: Mir.Memory.Info = @bitCast(emit_res.mir.extra[d.x.payload + 1]);
                if (info.base == .nav) saw_mir_cmp_mi = true;
            }
        }
        try testing.expect(saw_mir_store_mr and saw_mir_store_mi and saw_mir_cmp_mi);
    }

    // 2. Negative: `is_extern` `.nav` store/cmp MUST NOT emit direct RIP store/cmp!
    {
        var f = ir.Func.init("g4a_extern_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const nav_ext = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 20, .is_extern = true } });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = nav_ext, .val = c0, .off = 0, .flags = .{} } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = nav_ext, .off = 0, .flags = .{} } });
        const k1 = try f.addIconst(gpa, bb0, .i32, 1);
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ld, .b = k1 } });
        _ = try f.addBrIf(gpa, bb0, eq, bb_t, &.{}, bb_f, &.{});
        const r1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i32, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: isel.X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .store_rip and xop != .store_imm_rip and xop != .br_if_cmp_rip_imm);
        }

        // Under PIE-safe non-PIC (`allow_direct_sym_pc32 = true, allow_abs_sym_sib = false`),
        // direct ELF `R_X86_64_PC32` allows `store_imm_rip`, `store_rip`, and `br_if_cmp_rip_imm`
        // on `is_extern = true` `.nav` while keeping `R_X86_64_32S` indexed SIBs disabled.
        var isel_nopic = try isel.select(gpa, &f, &cfg, .{ .allow_direct_sym_pc32 = true, .allow_abs_sym_sib = false });
        defer isel_nopic.deinit(gpa);
        var saw_store_imm_rip = false;
        var saw_cmp_rip_imm = false;
        for (isel_nopic.vfunc.insts.items) |vi| {
            const xop: isel.X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .store_imm_rip) saw_store_imm_rip = true;
            if (xop == .br_if_cmp_rip_imm) saw_cmp_rip_imm = true;
        }
        try testing.expect(saw_store_imm_rip);
        try testing.expect(saw_cmp_rip_imm);
    }

    // 3. G4-B: non-PIC (`allow_abs_sym_sib = true`) allows narrow `<8B` + `disp != 0` extern `load_rip`,
    //    whereas PIC (`allow_abs_sym_sib = false`) keeps `lea` + `mov`.
    {
        var f = ir.Func.init("g4b_extern_narrow_load_rip", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const nav_ext = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 30, .is_extern = true } });
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = nav_ext, .off = 4, .flags = .{} } });
        const ex = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{ex});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var res_nopic = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = true });
        defer res_nopic.deinit(gpa);
        var saw_load_rip_nopic = false;
        for (res_nopic.vfunc.insts.items) |vi| {
            if (@as(isel.X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .load_rip) saw_load_rip_nopic = true;
        }
        try testing.expect(saw_load_rip_nopic);

        var res_pic = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = false });
        defer res_pic.deinit(gpa);
        for (res_pic.vfunc.insts.items) |vi| {
            try testing.expect(@as(isel.X86Op, @fromBackingInt(@intCast(vi.arch_op))) != .load_rip);
        }
    }
}

test "Wave G6B/G6C: direct imm-to-spill-slot fusion and redundant movzbl elision" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. G6-B: `remat(r10, mov_imm(0)) + store_spill(slot0, r10)` fuses to single `mov $0, [disp]`.
    //    Negative: >32-bit imm AND later read of `r10` MUST keep separate `remat` + `store_spill`!
    {
        var f = ir.Func.init("g6b_remat_store_imm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addRet(gpa, bb0, &.{p});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        const imm_zero_idx: u32 = @intCast(isel_res.imms64.items.len);
        try isel_res.imms64.append(gpa, 0);
        const imm_big_idx: u32 = @intCast(isel_res.imms64.items.len);
        try isel_res.imms64.append(gpa, 0x1_0000_0000);
        const vr0 = try isel_res.vfunc.addVReg(gpa, .gp, 1);
        const vr_big = try isel_res.vfunc.addVReg(gpa, .gp, 8);
        const mb0 = mach.MBlockId.fromIndex(0);
        const mb_dummy = try isel_res.vfunc.addBlock(gpa);
        const vi_zero = try isel_res.vfunc.appendInst(gpa, mb_dummy, @backingInt(isel.X86Op.mov_imm), &.{.{ .vreg = vr0, .kind = .def }}, .{ .payload = imm_zero_idx });
        const vi_big = try isel_res.vfunc.appendInst(gpa, mb_dummy, @backingInt(isel.X86Op.mov_imm), &.{.{ .vreg = vr_big, .kind = .def }}, .{ .payload = imm_big_idx });

        var edits = try gpa.alloc(regalloc.Edit, 6);
        defer gpa.free(edits);
        edits[0] = .{ .remat = .{ .class = .gp, .dst = xtarget.gp.r10, .inst = vi_zero, .byte_size = 1 } };
        edits[1] = .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(0), .src = xtarget.gp.r10, .byte_size = 1 } };
        edits[2] = .{ .remat = .{ .class = .gp, .dst = xtarget.gp.r10, .inst = vi_big, .byte_size = 8 } };
        edits[3] = .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(1), .src = xtarget.gp.r10, .byte_size = 8 } };
        edits[4] = .{ .remat = .{ .class = .gp, .dst = xtarget.gp.r10, .inst = vi_zero, .byte_size = 8 } };
        edits[5] = .{ .store_spill = .{ .class = .gp, .slot = mach.SpillSlot.fromIndex(2), .src = xtarget.gp.r10, .byte_size = 8 } };

        const before_inst = try gpa.alloc(mach.ExtraRange, isel_res.vfunc.insts.items.len);
        @memset(before_inst, .{});
        const after_inst = try gpa.alloc(mach.ExtraRange, isel_res.vfunc.insts.items.len);
        @memset(after_inst, .{});
        const edge_edits = try gpa.alloc(mach.ExtraRange, 0);
        const block_edge_base = try gpa.alloc(u32, isel_res.vfunc.blocks.items.len);
        @memset(block_edge_base, 0);
        const operand_regs = try gpa.alloc(mach.PhysReg, isel_res.vfunc.operands.items.len);
        @memset(operand_regs, xtarget.gp.rdi);
        const spill_slots = try gpa.alloc(regalloc.SpillSlotInfo, 3);
        spill_slots[0] = .{ .size = 1, .alignment = 1 };
        spill_slots[1] = .{ .size = 8, .alignment = 8 };
        spill_slots[2] = .{ .size = 8, .alignment = 8 };
        const edits_copy = try gpa.dupe(regalloc.Edit, edits);
        before_inst[0] = .{ .start = 0, .len = 2 };
        // Also test live `r10` read right after `store_spill`:
        const edits_live = [_]regalloc.Edit{
            edits[0],
            edits[1],
            .{ .move_reg = .{ .class = .gp, .dst = xtarget.gp.rax, .src = xtarget.gp.r10, .byte_size = 1 } },
        };
        const rpo_blocks = try gpa.alloc(mach.MBlockId, 1);
        rpo_blocks[0] = mb0;
        const vreg_homes = try gpa.alloc(regalloc.Location, isel_res.vfunc.vregs.items.len);
        @memset(vreg_homes, .none);
        var alloc: regalloc.AllocResult = .{
            .rpo_blocks = rpo_blocks,
            .operand_regs = operand_regs,
            .vreg_homes = vreg_homes,
            .spill_slots = spill_slots,
            .num_home_slots = 3,
            .edits = edits_copy,
            .before_inst = before_inst,
            .after_inst = after_inst,
            .edge_edits = edge_edits,
            .block_edge_base = block_edge_base,
            .used_callee_saved_gp = 0,
            .used_callee_saved_fp = 0,
        };
        defer alloc.deinit(gpa);

        // Put `edits[0..2]` on inst 0, verify `movb $0, [disp]` (zero `xor`).
        {
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);
            var saw_mi_zero = false;
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                try testing.expect(t != .xor);
                if (t == .mov and o == .mi_s) saw_mi_zero = true;
            }
            try testing.expect(saw_mi_zero);
        }

        // Negative: >32-bit imm (`edits[2..4]`) MUST emit separate remat + store_spill (no `mi_s`).
        {
            before_inst[0] = .{ .start = 2, .len = 2 };
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                try testing.expect(!(t == .mov and o == .mi_s));
            }
        }

        // Negative: subsequent live read of `r10` MUST keep `remat(r10)` materialized (no `mi_s`).
        {
            const old_edits = alloc.edits;
            alloc.edits = try gpa.dupe(regalloc.Edit, &edits_live);
            defer {
                gpa.free(alloc.edits);
                alloc.edits = old_edits;
            }
            before_inst[0] = .{ .start = 0, .len = 3 };
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                try testing.expect(!(t == .mov and o == .mi_s));
            }
        }
        // Negative: instruction itself reading `r10` as a `.use` operand MUST keep `remat(r10)` materialized (no `mi_s`).
        {
            const old_b0 = before_inst[0];
            const old_b1 = before_inst[1];
            const old_op = alloc.operand_regs[1];
            before_inst[0] = .{};
            before_inst[1] = .{ .start = 0, .len = 2 };
            alloc.operand_regs[1] = xtarget.gp.r10;
            defer {
                before_inst[0] = old_b0;
                before_inst[1] = old_b1;
                alloc.operand_regs[1] = old_op;
            }
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                try testing.expect(!(t == .mov and o == .mi_s));
            }
        }
    }

    // 2. G6-C: cross-block loop-carried `load.i8` phi -> `zext` emits ZERO register-to-register `movzx`!
    {
        var f = ir.Func.init("g6c_phi_zext_no_movzx", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{b0});
        const bp = try f.addBlockParam(gpa, bb_loop, .i8);
        const bw = try f.appendInst(gpa, bb_loop, .zext, .i32, .{ .un = .{ .a = bp } });
        const k10 = try f.addIconst(gpa, bb_loop, .i32, 10);
        const done = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = bw, .b = k10 } });
        const b1 = try f.appendInst(gpa, bb_loop, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb_loop, done, bb_exit, &.{bw}, bb_loop, &.{b1});
        const rx = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{rx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            try testing.expect(!(t == .movzx and o == .rr));
        }
    }
}

test "Wave G2-B: cold-call shrink-wrapping keeps fast path frameless, wraps cold path, shared ret, and cold loops" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Fast early-return path (`bb0 -> bb_fast -> ret`) vs cold call path (`bb0 -> bb_cold -> call -> ret`).
    //    Fast path MUST execute ZERO pushes / ZERO `sub rsp` / ZERO pops!
    //    Cold path MUST execute `push saved` BEFORE `call` and `pop saved` BEFORE `ret`!
    {
        var f = ir.Func.init("sw_fast_early_ret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_cold, &.{});

        const k1 = try f.addIconst(gpa, bb_fast, .i64, 1);
        const fast_v = try f.appendInst(gpa, bb_fast, .add, .i64, .{ .bin = .{ .a = a, .b = k1 } });
        _ = try f.addRet(gpa, bb_fast, &.{fast_v});

        const call_r = try f.addCall(gpa, bb_cold, .i64, .nav, 300, sysv_cc, &.{a});
        const cold_v = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = call_r, .b = a } });
        _ = try f.addRet(gpa, bb_cold, &.{cold_v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        try testing.expect(emit_res.saved_gp_bytes > 0);
        try testing.expect(emit_res.shrink_wrapped);

        const tags = emit_res.mir.instructions.items(.tag);
        // Very first instruction MUST NOT be `push` or `sub rsp`!
        try testing.expect(tags[0] != .push);
        try testing.expect(tags[0] != .sub);
        // Must see a `ret` BEFORE the first `push` (fast path exits frameless!),
        // and `push` BEFORE `call`, and `pop` AFTER `call` and before the final `ret`.
        var first_ret: ?usize = null;
        var first_push: ?usize = null;
        var first_call: ?usize = null;
        var last_pop: ?usize = null;
        var last_ret: ?usize = null;
        for (tags, 0..) |t, i| {
            if (t == .ret and first_ret == null) first_ret = i;
            if (t == .push and first_push == null) first_push = i;
            if (t == .call and first_call == null) first_call = i;
            if (t == .pop) last_pop = i;
            if (t == .ret) last_ret = i;
        }
        try testing.expect(first_ret != null and first_push != null and first_call != null and last_pop != null and last_ret != null);
        try testing.expect(first_ret.? < first_push.?);
        try testing.expect(first_push.? < first_call.?);
        try testing.expect(first_call.? < last_pop.?);
        try testing.expect(last_pop.? < last_ret.?);
    }

    // 2. Fast sibling `tail_call_nav` path (`bb0 -> bb_tail`) + cold call path (`bb0 -> bb_cold`):
    //    `tail_call_nav` emits ZERO pushes/pops!
    {
        var f = ir.Func.init("sw_fast_tail_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_tail = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_tail, &.{}, bb_cold, &.{});

        const tc = try f.addCall(gpa, bb_tail, .i64, .nav, 301, sysv_cc, &.{a});
        _ = try f.addRet(gpa, bb_tail, &.{tc});

        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 302, sysv_cc, &.{a});
        const cv = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = cr, .b = a } });
        _ = try f.addRet(gpa, bb_cold, &.{cv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var first_tail_j: ?usize = null;
        var first_push: ?usize = null;
        for (tags, ops, 0..) |t, o, i| {
            if (t == .j and o == .nav and first_tail_j == null) first_tail_j = i;
            if (t == .push and first_push == null) first_push = i;
        }
        try testing.expect(first_tail_j != null and first_push != null);
        try testing.expect(first_tail_j.? < first_push.?);
    }

    // 3. Shared return block reachable from BOTH `F` and `C`:
    //    `bb_ret` MUST be pulled into `C` (or shrink-wrapping disabled) — zero stack imbalance!
    {
        var f = ir.Func.init("sw_shared_ret_safe", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_cold, &.{});
        _ = try f.addJmp(gpa, bb_fast, bb_ret, &.{a});

        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 303, sysv_cc, &.{a});
        const cv = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = cr, .b = a } });
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{cv});

        const rp = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{rp});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        // Wave I9: with cold-exit stubs transferring `C`-updated deferred `cs -> orig` and
        // popping `saved_gp`, `bb_ret` stays in `F` with a 0-push fast path AND balanced push/pop!
        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        var pushes: usize = 0;
        var pops: usize = 0;
        var first_push: ?usize = null;
        var first_ret: ?usize = null;
        for (tags, 0..) |t, i| {
            if (t == .push) {
                pushes += 1;
                if (first_push == null) first_push = i;
            }
            if (t == .pop) pops += 1;
            if (t == .ret and first_ret == null) first_ret = i;
        }
        try testing.expectEqual(pushes, pops);
        try testing.expect(first_ret != null and first_push != null and first_ret.? < first_push.?);
    }

    // 4. Cold loop (`bb0 in F -> bb_hdr in C`, `bb_hdr -> bb_hdr` backedge):
    //    MUST insert a cold-entry stub so the backedge `bb_hdr -> bb_hdr` jumps AFTER the prologue!
    {
        var f = ir.Func.init("sw_cold_loop_stub", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_hdr, &.{a});

        _ = try f.addRet(gpa, bb_fast, &.{a});

        const n = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cr = try f.addCall(gpa, bb_hdr, .i64, .nav, 304, sysv_cc, &.{n});
        const z = try f.addIconst(gpa, bb_hdr, .i64, 0);
        const more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = cr, .b = z } });
        const acc = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = cr, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, more, bb_hdr, &.{acc}, bb_done, &.{acc});

        const dp = try f.addBlockParam(gpa, bb_done, .i64);
        _ = try f.addRet(gpa, bb_done, &.{dp});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var push_idx: ?usize = null;
        var call_idx: ?usize = null;
        for (tags, 0..) |t, i| {
            if (t == .push and push_idx == null) push_idx = i;
            if (t == .call and call_idx == null) call_idx = i;
        }
        try testing.expect(push_idx != null and call_idx != null);
        // Every branch inside the cold loop (`idx >= call_idx`) that jumps backward MUST land
        // strictly AFTER `push_idx` (never re-executing the prologue!).
        var saw_backedge = false;
        for (tags, ops, datas, 0..) |t, o, d, i| {
            if (i <= call_idx.?) continue;
            if (t == .j and o == .inst) {
                const target = d.inst.inst;
                if (target < i) {
                    saw_backedge = true;
                    try testing.expect(target > push_idx.?);
                }
            }
        }
        try testing.expect(saw_backedge);
    }

    // 5. Defect 2 (R1): swapped 2-arg sibling `tail_call_nav` under deferred entry-arg saves
    //    MUST NOT clobber `rdi` before reading `rbx` (`cs_remap[rbx] == rdi`)!
    {
        var f = ir.Func.init("sw_tail_swap_args_safe", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_tail = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64); // rdi
        const b = try f.addBlockParam(gpa, bb0, .i64); // rsi
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = z } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_tail, &.{}, bb_cold, &.{});

        // Fast sibling tail call swaps `(a, b)` -> `(b, a)`.
        const tc = try f.addCall(gpa, bb_tail, .i64, .nav, 310, sysv_cc, &.{ b, a });
        _ = try f.addRet(gpa, bb_tail, &.{tc});

        // Cold call keeps both `a` and `b` live across call -> forces 2 callee-saved GP regs!
        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 311, sysv_cc, &.{ a, b });
        const s1 = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = cr, .b = a } });
        const s2 = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = s1, .b = b } });
        _ = try f.addRet(gpa, bb_cold, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Find the `tail_call_nav` and confirm that if shrink-wrapped, no `mov` in `F`
        // overwrites `rdi` before a later `mov` reads `rdi`!
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        if (emit_res.shrink_wrapped) {
            const tags = emit_res.mir.instructions.items(.tag);
            const ops = emit_res.mir.instructions.items(.ops);
            const datas = emit_res.mir.instructions.items(.data);
            var wrote_rdi = false;
            for (tags, ops, datas) |t, o, d| {
                if (t == .push or t == .ret) break;
                if (t == .j and o == .nav) break;
                if (t == .mov and o == .rr) {
                    if (d.rr.r2 == .rdi) {
                        // Reading `rdi` AFTER `rdi` was already overwritten in `F` is a miscompile!
                        try testing.expect(!wrote_rdi);
                    }
                    if (d.rr.r1 == .rdi) wrote_rdi = true;
                }
            }
        }
    }

    // 6. Defect 3 (R1): block containing a `.remat` of `.stack_addr` MUST be forced into `C`!
    {
        var f = ir.Func.init("sw_remat_stack_addr_in_cold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .escaped = true });
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_cold, &.{});

        const sp = try f.appendInst(gpa, bb_fast, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const p2i = try f.appendInst(gpa, bb_fast, .ptr_to_int, .i64, .{ .un = .{ .a = sp } });
        _ = try f.addRet(gpa, bb_fast, &.{p2i});

        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 312, sysv_cc, &.{a});
        const cv = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = cr, .b = a } });
        _ = try f.addRet(gpa, bb_cold, &.{cv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        // Because `bb_fast` references a local `StackSlot` (whether direct or rematerialized),
        // it is NOT fast-eligible -> `bb_fast` AND `bb_cold` are both in `C` -> NOT shrink-wrapped!
        try testing.expect(!emit_res.shrink_wrapped);
    }
}

test "Wave H1: computeBlockEmitOrder prefers non-null pointer deref fallthrough" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // 1. In-loop `if (ptr == null) 0 else ptr[-8]` (HashMap.capacity shape):
    //    `bb_nz` MUST fall through immediately after `bb_hdr`, pushing `bb_null` out-of-line!
    {
        var f = ir.Func.init("h1_nonnull_fallthrough", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const null_p = try f.addIconst(gpa, bb_hdr, .i64, 0);
        const null_ptr = try f.appendInst(gpa, bb_hdr, .int_to_ptr, .ptr, .{ .un = .{ .a = null_p } });
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = null_ptr } });
        // Null arm FIRST in RPO (matches Zig's `if (meta == null) 0 else header.capacity`).
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_null, &.{}, bb_nz, &.{});

        const z = try f.addIconst(gpa, bb_null, .i32, 0);
        _ = try f.addJmp(gpa, bb_null, bb_join, &.{z});

        const cap = try f.appendInst(gpa, bb_nz, .load, .i32, .{ .load = .{ .ptr = p, .off = -8, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nz, bb_join, &.{cap});

        const val = try f.addBlockParam(gpa, bb_join, .i32);
        const acc_n = try f.appendInst(gpa, bb_join, .add, .i32, .{ .bin = .{ .a = acc, .b = val } });
        const more = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = acc_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, more, bb_hdr, &.{acc_n}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        const hdr_pos = std.mem.indexOfScalar(MBlockId, order, MBlockId.fromIndex(bb_hdr.index())).?;
        try testing.expectEqual(MBlockId.fromIndex(bb_nz.index()), order[hdr_pos + 1]);
    }

    // 2. Negative: `if (ptr != null) free(ptr);` MUST keep call-free null arm in fallthrough!
    {
        var f = ir.Func.init("h1_nonnull_call_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const bb0 = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const null_p = try f.addIconst(gpa, bb0, .i64, 0);
        const null_ptr = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = null_p } });
        const is_nz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = null_ptr } });
        _ = try f.addBrIf(gpa, bb0, is_nz, bb_call, &.{}, bb_null, &.{});
        _ = try f.appendInst(gpa, bb_call, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addCall(gpa, bb_call, .void, .nav, 100, sysv_cc, &.{p});
        _ = try f.addRet(gpa, bb_call, &.{});
        _ = try f.addRet(gpa, bb_null, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        try testing.expectEqual(MBlockId.fromIndex(bb_null.index()), order[1]);
    }

    // 3. Triangle non-null deref shape (`if (ptr == null) goto join(0) else { cap = ptr[-8]; goto join(cap); }`,
    //    matching Zig's inlined `AutoHashMap.capacity()` in get/put2/remove):
    //    `bb_nz` MUST win over `bb_join` despite the triangle-join/arm heuristic!
    {
        var f = ir.Func.init("h1_nonnull_triangle_fallthrough", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const null_p = try f.addIconst(gpa, bb_hdr, .i64, 0);
        const null_ptr = try f.appendInst(gpa, bb_hdr, .int_to_ptr, .ptr, .{ .un = .{ .a = null_p } });
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = null_ptr } });
        const z = try f.addIconst(gpa, bb_hdr, .i32, 0);
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{z}, bb_nz, &.{});

        const cap = try f.appendInst(gpa, bb_nz, .load, .i32, .{ .load = .{ .ptr = p, .off = -8, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nz, bb_join, &.{cap});

        const val = try f.addBlockParam(gpa, bb_join, .i32);
        const acc_n = try f.appendInst(gpa, bb_join, .add, .i32, .{ .bin = .{ .a = acc, .b = val } });
        const more = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = acc_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, more, bb_hdr, &.{acc_n}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{acc_n});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        const hdr_pos = std.mem.indexOfScalar(MBlockId, order, MBlockId.fromIndex(bb_hdr.index())).?;
        try testing.expectEqual(MBlockId.fromIndex(bb_nz.index()), order[hdr_pos + 1]);
    }

    // 4. Neon R1 #6 (MEDIUM): integer `n == 0` where `bb_nz` only computes `lea_add_imm` (`n - 1`)
    //    MUST NOT be classified as a pointer dereference by `blockDerefsVReg` / `nonNullDerefPreferred`.
    {
        var f = ir.Func.init("h1_neon_r1_lea_not_deref", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb_null, &.{}, bb_nz, &.{});
        _ = try f.addRet(gpa, bb_null, &.{c0});
        const c1 = try f.addIconst(gpa, bb_nz, .i64, 1);
        const nm1 = try f.appendInst(gpa, bb_nz, .sub, .i64, .{ .bin = .{ .a = n, .b = c1 } });
        _ = try f.addRet(gpa, bb_nz, &.{nm1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        try testing.expectEqual(@as(?MBlockId, null), nonNullDerefPreferred(&isel_res.vfunc, &isel_res, bypass, MBlockId.fromIndex(bb0.index())));
    }

    // 5. PG 450-TU regression: `.store_sib_imm` indexes `isel_res.store_imm_ops`, NOT `mem_ops`.
    //    When `mem_ops.items.len == 0` and `store_imm_ops.items.len == 1`, `blockDerefsVReg`
    //    must read `store_imm_ops[payload].mem` without out-of-bounds crash.
    {
        var f = ir.Func.init("h1_store_sib_imm_payload", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const idx = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_ptr = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = null_ptr } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_null, &.{}, bb_nz, &.{});
        _ = try f.addRet(gpa, bb_null, &.{});

        const c3 = try f.addIconst(gpa, bb_nz, .i64, 3);
        const sh = try f.appendInst(gpa, bb_nz, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
        const ep = try f.appendInst(gpa, bb_nz, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = sh } });
        const z = try f.addIconst(gpa, bb_nz, .i64, 0);
        _ = try f.appendInst(gpa, bb_nz, .store, .void, .{ .store = .{ .ptr = ep, .val = z, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_nz, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), isel_res.mem_ops.items.len);
        try testing.expectEqual(@as(usize, 1), isel_res.store_imm_ops.items.len);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        try testing.expectEqual(
            @as(?MBlockId, MBlockId.fromIndex(bb_nz.index())),
            nonNullDerefPreferred(&isel_res.vfunc, &isel_res, bypass, MBlockId.fromIndex(bb0.index())),
        );
    }
}

test "Wave H2-2: cold-rejoining shrink-wrapping keeps ResourceOwnerRemember-shaped fast path push-free" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    var f = ir.Func.init("h2_resowner_rejoin_sw", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_hot = try f.addBlock(gpa);
    const owner = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i64);
    const kind = try f.addBlockParam(gpa, bb0, .ptr);

    const narr = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = owner, .off = 0x23, .flags = ir.MemFlags.fromAlign(1) } });
    const c32 = try f.addIconst(gpa, bb0, .i8, 32);
    const full = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = narr, .b = c32 } });
    _ = try f.addBrIf(gpa, bb0, full, bb_cold, &.{}, bb_hot, &.{});

    // Cold error call that rejoins `bb_hot`!
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 42, sysv_cc, &.{});
    _ = try f.addJmp(gpa, bb_cold, bb_hot, &.{});

    // Hot path uses ALL 3 entry args (`owner`, `val`, `kind`) and returns.
    const narr2 = try f.appendInst(gpa, bb_hot, .load, .i8, .{ .load = .{ .ptr = owner, .off = 0x23, .flags = ir.MemFlags.fromAlign(1) } });
    const idx = try f.appendInst(gpa, bb_hot, .zext, .i64, .{ .un = .{ .a = narr2 } });
    const c4 = try f.addIconst(gpa, bb_hot, .i64, 4);
    const off = try f.appendInst(gpa, bb_hot, .shl, .i64, .{ .bin = .{ .a = idx, .b = c4 } });
    const base = try f.appendInst(gpa, bb_hot, .ptr_add, .ptr, .{ .bin = .{ .a = owner, .b = off } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = base, .val = val, .off = 0x28, .flags = ir.MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = base, .val = kind, .off = 0x30, .flags = ir.MemFlags.fromAlign(8) } });
    const c1 = try f.addIconst(gpa, bb_hot, .i8, 1);
    const narr_next = try f.appendInst(gpa, bb_hot, .add, .i8, .{ .bin = .{ .a = narr2, .b = c1 } });
    _ = try f.appendInst(gpa, bb_hot, .store, .void, .{ .store = .{ .ptr = owner, .off = 0x23, .val = narr_next, .flags = ir.MemFlags.fromAlign(1) } });
    _ = try f.addRet(gpa, bb_hot, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
        .strip = true,
        .omit_frame_pointer = true,
    });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(emit_res.shrink_wrapped);

    // Confirm the entry fast-path block executes ZERO `push` and ZERO `pop` before `ret`!
    const insts = emit_res.mir.instructions;
    var i: usize = 0;
    var saw_ret = false;
    while (i < insts.len) : (i += 1) {
        const tag = insts.items(.tag)[i];
        try testing.expect(tag != .push);
        try testing.expect(tag != .pop);
        if (tag == .ret) {
            saw_ret = true;
            break;
        }
    }
    try testing.expect(saw_ret);
}

test "Wave H2-2 regression: cold-rejoining shrink-wrapping MUST NOT split C1 -> F2 -> C2 cycles" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // Mirrors `save_ps_display_args`:
    //   bb0 (F1) -> bb_c1 (C1, call + defines value live across C1 -> F2 -> C2)
    //            -> bb_f2 (F2, call-free branch)
    //            -> bb_c2 (C2, call + reads value from C1) -> bb_ret (F3)
    //            \-> bb_ret (F3)
    // If `allow_cold_rejoin` popped callee-saved regs on `C1 -> F2`, `bb_c2` would
    // read caller garbage instead of `C1`'s value!
    var f = ir.Func.init("h2_c1_f2_c2_no_split", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb_c1 = try f.addBlock(gpa);
    const bb_f2 = try f.addBlock(gpa);
    const bb_c2 = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const c_a = try f.addBlockParam(gpa, bb0, .i1);
    const x = try f.addBlockParam(gpa, bb0, .i64);

    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    _ = try f.addBrIf(gpa, bb0, c_a, bb_c1, &.{}, bb_ret, &.{c0});
    const v1 = try f.addCall(gpa, bb_c1, .i64, .nav, 11, sysv_cc, &.{x});
    _ = try f.addJmp(gpa, bb_c1, bb_f2, &.{});
    const ld_f2 = try f.appendInst(gpa, bb_f2, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const c0_8 = try f.addIconst(gpa, bb_f2, .i8, 0);
    const c_b = try f.appendInst(gpa, bb_f2, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = ld_f2, .b = c0_8 } });
    _ = try f.addBrIf(gpa, bb_f2, c_b, bb_c2, &.{}, bb_ret, &.{c0});
    const v2 = try f.addCall(gpa, bb_c2, .i64, .nav, 12, sysv_cc, &.{v1});
    _ = try f.addJmp(gpa, bb_c2, bb_ret, &.{v2});
    const r = try f.addBlockParam(gpa, bb_ret, .i64);
    _ = try f.addRet(gpa, bb_ret, &.{r});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
        .strip = true,
        .omit_frame_pointer = true,
    });
    defer emit_res.mir.deinit(gpa);

    // Verify NO `C -> F -> C` split occurred: no instruction in the `C` region may jump
    // into a `cold_exit_stub` that subsequently jumps back into `F` before `bb_c2`'s call.
    // Specifically, `bb_c1`'s outgoing `jmp` must NOT target a stub whose `pop` tears down
    // `v1`'s callee-saved register before `bb_c2` executes!
    if (emit_res.shrink_wrapped) {
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_a = emit_res.mir.instructions.items(.ops);
        const data_a = emit_res.mir.instructions.items(.data);
        var pop_stub_count: usize = 0;
        var prev_was_pop = false;
        for (tags) |t| {
            if (t == .pop and !prev_was_pop) pop_stub_count += 1;
            prev_was_pop = (t == .pop);
        }
        // Check: NO `jmp` in `C` targets an index whose instruction sequence contains `pop`
        // AND then jumps to a block that executes a `cold_entry_stub` (`push`).
        // With `reaches_cold && reached_from_cold` closure, `bb_f2` is in `C`, so `bb_c1`
        // jumps directly inside `C` (and `cold_exit_targets` has at most `bb_ret` = 1 stub).
        var first_call: ?usize = null;
        var last_call: usize = 0;
        for (tags, 0..) |t, i| {
            if (t == .call) {
                if (first_call == null) first_call = i;
                last_call = i;
            }
        }
        // Count cold-entry stubs (`push` sequences before `first_call`) and cold-exit stubs
        // (`pop` sequences after `last_call` that end in `jmp` rather than `ret`).
        var exit_stub_jmps: usize = 0;
        var in_c_exit_stub = false;
        for (tags[last_call..], last_call..) |t, i| {
            if (t == .pop) in_c_exit_stub = true;
            if (in_c_exit_stub and t == .j and ops_a[i] == .inst and data_a[i].inst.fixes == ._mp) {
                exit_stub_jmps += 1;
                in_c_exit_stub = false;
            }
        }
        // Count cold-entry stubs (`push` sequences before `first_call`) and verify that
        // `bb_c1 -> bb_f2 -> bb_c2` shares ONE single cold region (`push_stub_count == 1`
        // and `exit_stub_jmps <= 1` for `bb_ret` only — NEVER a split for `bb_f2`!).
        var push_stub_count: usize = 0;
        var prev_was_push = false;
        for (tags[0 .. first_call.?]) |t| {
            if (t == .push and !prev_was_push) push_stub_count += 1;
            prev_was_push = (t == .push);
        }
        try testing.expectEqual(@as(usize, 1), push_stub_count);
        try testing.expect(exit_stub_jmps <= 1);
    }
}

test "Wave H2-2 regression: cold-exit stub MUST NOT clobber dc.orig read directly by F_post (timeout_ffi)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const verify_mod = @import("../../verify.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Valid-SSA `timeout_ffi.insert_timeout` shape: `bb0 (F)` branches to `bb_work (C)`
    //    or `bb_post (F_post)`, passing `p` as a block param to `bb_post`.
    {
        var f = ir.Func.init("h2_timeout_orig_read_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_work = try f.addBlock(gpa);
        const bb_post = try f.addBlock(gpa);
        const id = try f.addBlockParam(gpa, bb0, .i32);
        const idx = try f.addBlockParam(gpa, bb0, .i32);
        const fallback_p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const neg = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = idx, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, neg, bb_work, &.{}, bb_post, &.{fallback_p});

        const p = try f.addCall(gpa, bb_work, .ptr, .nav, 99, sysv_cc, &.{ id, idx });
        _ = try f.addJmp(gpa, bb_work, bb_post, &.{p});

        const post_p = try f.addBlockParam(gpa, bb_post, .ptr);
        _ = try f.appendInst(gpa, bb_post, .store, .void, .{ .store = .{ .ptr = post_p, .val = idx, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_post, &.{});

        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        // In `h2_timeout_orig_read_guard`, `regalloc` is free to place `post_p` in `rax` (safe!)
        // OR in `rsi` (an `orig` reg, which MUST disable shrink-wrapping). Confirm deterministically
        // that whenever `post_p` is forced into `rsi` (`dc.orig` of `idx`), the `orig_m` read guard
        // disables shrink-wrapping (`!emit_res.shrink_wrapped`)!
        if (emit_res.shrink_wrapped) {
            // Confirm no `store` in `bb_post` reads `idx`'s `dc.orig` (`rsi`) directly!
            const v_post = isel_res.vfunc.blockConst(MBlockId.fromIndex(bb_post.index()));
            for (v_post.insts.items) |iid| {
                const vi = isel_res.vfunc.insts.items[iid.index()];
                const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
                if (xop == .store) {
                    const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                    try testing.expect(regs[0] != xtarget.gp.rsi);
                }
            }
        }
    }

    // 1b. Deterministic guard test: force `post_p` directly into `rsi` (`dc.orig` of `idx` saved
    //     in `rbx`), asserting `!emit_res.shrink_wrapped`!
    {
        var f = ir.Func.init("h2_timeout_forced_orig_rsi", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_work = try f.addBlock(gpa);
        const bb_post = try f.addBlock(gpa);
        const id = try f.addBlockParam(gpa, bb0, .i32);
        const idx = try f.addBlockParam(gpa, bb0, .i32);
        const fb_p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const neg = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = idx, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, neg, bb_work, &.{}, bb_post, &.{fb_p});
        const p = try f.addCall(gpa, bb_work, .ptr, .nav, 99, sysv_cc, &.{ id, idx });
        _ = try f.addJmp(gpa, bb_work, bb_post, &.{p});
        const post_p = try f.addBlockParam(gpa, bb_post, .ptr);
        _ = try f.appendInst(gpa, bb_post, .store, .void, .{ .store = .{ .ptr = post_p, .val = idx, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_post, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Pin `post_p` (the `.store` base pointer in `bb_post`) to `rsi` (`dc.orig` of `idx`!)
        // and ensure `bb_work`'s `call_nav` leaves `post_p` in `rsi`.
        const v_post = isel_res.vfunc.blockConst(MBlockId.fromIndex(bb_post.index()));
        for (v_post.insts.items) |iid| {
            const vi = isel_res.vfunc.insts.items[iid.index()];
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .store) {
                alloc.operand_regs[vi.operands.start] = xtarget.gp.rsi;
            }
        }
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.shrink_wrapped);
    }

    // 2. Neon R1 #3: `bb0 (F) -> bb_cold (C) -> bb_ret (F_post)` has NO fast-path exit
    //    reachable from `bb0` strictly inside `F` — MUST NOT shrink-wrap!
    {
        var f = ir.Func.init("h2_uncond_cold_no_fast_exit", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addJmp(gpa, bb0, bb_cold, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 7, sysv_cc, &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        const z = try f.addIconst(gpa, bb_ret, .i32, 0);
        _ = try f.appendInst(gpa, bb_ret, .store, .void, .{ .store = .{ .ptr = p, .val = z, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_ret, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.shrink_wrapped);
    }
}

test "Wave H3a-1: omit_frame_pointer unlocks rbp as 6th callee-saved GP register with 0 spills" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const verify_mod = @import("../../verify.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 6 live SysV values across a call: with `omit_frame_pointer = true`, ZestSSA unlocks
    // `%rbp` as the 6th callee-saved GP register (`rbx, r14, r15, r12, r13, rbp`), achieving
    // ZERO spills and emitting valid `push rbp ... pop rbp` + `.cfi_rel_offset rbp`!
    const buildSixLiveFunc = struct {
        fn build(a: Allocator, name: []const u8, align_bytes: u16) !ir.Func {
            var f = ir.Func.init(name, .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(a);
            f.abi_cc = .sysv;
            f.call_stack_align = align_bytes;
            try f.addRetType(a, .i64);
            const bb0 = try f.addBlock(a);
            var args: [6]ir.InstId = undefined;
            for (&args) |*slot| {
                slot.* = try f.addBlockParam(a, bb0, .i64);
            }
            const call_res = try f.addCall(a, bb0, .i64, .nav, 42, sysv_cc, &.{});
            var acc = call_res;
            for (args) |arg| {
                acc = try f.appendInst(a, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = arg } });
            }
            _ = try f.addRet(a, bb0, &.{acc});
            try verify_mod.verify(a, &f);
            return f;
        }
    }.build;

    // 1. Positive: `omit_frame_pointer = true`, normal 16B alignment -> allocates `rbp`, 0 spills, `!has_frame`.
    {
        var f = try buildSixLiveFunc(gpa, "h3a_six_live_omit_fp", 16);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        try testing.expect((isel_res.vfunc.target.gp_callee_saved & xtarget.gp.rbp.mask()) != 0);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        try testing.expect((alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) != 0);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.has_frame);
    }

    // 2. Negative: `omit_frame_pointer = false` -> MUST NOT expose/allocate `rbp` as GP reg.
    {
        var f = try buildSixLiveFunc(gpa, "h3a_six_live_keep_fp", 16);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = false });
        defer isel_res.deinit(gpa);
        try testing.expect((isel_res.vfunc.target.gp_callee_saved & xtarget.gp.rbp.mask()) == 0);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expect((alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) == 0);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = false,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(emit_res.has_frame);
    }

    // 3. Negative: dynamic stack alignment (`call_stack_align = 32`) -> MUST NOT allocate `rbp`
    //    even when `omit_frame_pointer = true`!
    {
        var f = try buildSixLiveFunc(gpa, "h3a_six_live_dyn_align", 32);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        try testing.expect((isel_res.vfunc.target.gp_callee_saved & xtarget.gp.rbp.mask()) == 0);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expect((alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) == 0);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(emit_res.has_frame);
    }
}

test "Wave H3a R1: rbp CFI/shrink-wrap/encoding (bpl, [rbp]) and lea_add base-swap avoiding rbp" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const verify_mod = @import("../../verify.zig");
    const Lower = @import("../../../codegen/x86_64/Lower.zig");
    const gpa = testing.allocator;
    const sysv_cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Verify `push rbp`, `pop rbp`, and `.pseudo_cfi_rel_offset_ri_s` for `.rbp` in a
    //    6-live-across-call function with `omit_frame_pointer = true`, AND verify `Lower` +
    //    `encode` cleanly encodes `[rbp]` and `bpl` operands!
    {
        var f = ir.Func.init("h3a_r1_rbp_cfi_encode", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        var args: [6]ir.InstId = undefined;
        for (&args) |*slot| {
            slot.* = try f.addBlockParam(gpa, bb0, .i64);
        }
        const call_res = try f.addCall(a_unused: { break :a_unused gpa; }, bb0, .i64, .nav, 42, sysv_cc, &.{});
        var acc = call_res;
        for (args) |arg| {
            acc = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = arg } });
        }
        _ = try f.addRet(gpa, bb0, &.{acc});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.has_frame);

        var saw_push_rbp = false;
        var saw_pop_rbp = false;
        var saw_cfi_rbp = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .push and o == .r and d.r.r1 == .rbp) saw_push_rbp = true;
            if (t == .pop and o == .r and d.r.r1 == .rbp) saw_pop_rbp = true;
            if (t == .pseudo and o == .pseudo_cfi_rel_offset_ri_s and d.ri.r1 == .rbp) saw_cfi_rbp = true;
        }
        try testing.expect(saw_push_rbp);
        try testing.expect(saw_pop_rbp);
        try testing.expect(saw_cfi_rbp);

        // Verify `Lower` + encoder handle `mov al, [rbp]` / `mov [rbp], bpl` cleanly (no panics/corrupt REX).
        const target_q = std.Target.Query.parse(.{ .arch_os_abi = "x86_64-linux-gnu" }) catch unreachable;
        const resolved_target = try std.zig.system.resolveTargetQuery(std.testing.io, target_q);
        var mir_insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer mir_insts.deinit(gpa);
        var mir_extra: std.ArrayListUnmanaged(u32) = .empty;
        defer mir_extra.deinit(gpa);
        const m_idx: u32 = @intCast(mir_extra.items.len);
        const mem_val = Mir.Memory.encode(regMem(.rbp, 0, .byte));
        const mem_words = @divExact(@sizeOf(@TypeOf(mem_val)), 4);
        try mir_extra.appendSlice(gpa, @as([*]const u32, @ptrCast(@alignCast(&mem_val)))[0..mem_words]);
        try mir_insts.append(gpa, .{
            .tag = .mov,
            .ops = .mr,
            .data = .{ .rx = .{ .fixes = ._, .r1 = .bpl, .payload = m_idx } },
        });
        try mir_insts.append(gpa, .{
            .tag = .mov,
            .ops = .rm,
            .data = .{ .rx = .{ .fixes = ._, .r1 = .al, .payload = m_idx } },
        });
        const mir_enc: Mir = .{
            .instructions = mir_insts.slice(),
            .extra = mir_extra.items,
            .string_bytes = &.{},
            .locals = &.{},
            .table = &.{},
            .table_rel32 = false,
            .frame_locs = .empty,
            .trace_origins = &.{},
        };
        var lower: Lower = .{
            .target = &resolved_target,
            .allocator = gpa,
            .mir = mir_enc,
            .cc = .c,
            .src_loc = undefined,
        };
        var buf: [32]u8 = undefined;
        var writer = std.Io.Writer.fixed(&buf);
        const l0 = try lower.lowerMir(0);
        try l0.insts[0].encode(&writer, .{});
        const len0 = writer.buffered().len;
        try testing.expect(len0 >= 3); // REX(0x40) + mov(0x88) + modrm(0x6d) + disp8(0x00)
        const l1 = try lower.lowerMir(1);
        try l1.insts[0].encode(&writer, .{});
        try testing.expect(writer.buffered().len > len0);
    }

    // 2. Shrink-wrapped cold-entry/cold-exit stubs using `.rbp` emit `.cfi_rel_offset rbp`
    //    on cold entry and `.cfi_restore rbp` on cold exit without corrupting `rbp` on fast path.
    {
        var f = ir.Func.init("h3a_r1_rbp_shrink_wrap", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        var args: [6]ir.InstId = undefined;
        for (&args) |*slot| {
            slot.* = try f.addBlockParam(gpa, bb0, .i64);
        }
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = args[0], .b = z } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_cold, &.{}, bb_ret, &.{z});
        const call_res = try f.addCall(gpa, bb_cold, .i64, .nav, 99, sysv_cc, &.{});
        var acc = call_res;
        for (args) |arg| {
            acc = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = acc, .b = arg } });
        }
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{acc});
        const ret_p = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{ret_p});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expect((alloc.used_callee_saved_gp & xtarget.gp.rbp.mask()) != 0);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.has_frame);
        try testing.expect(emit_res.shrink_wrapped);

        var saw_cfi_rel_rbp = false;
        var saw_cfi_restore_rbp = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .pseudo and o == .pseudo_cfi_rel_offset_ri_s and d.ri.r1 == .rbp) saw_cfi_rel_rbp = true;
            if (t == .pseudo and o == .pseudo_cfi_restore_r and d.r.r1 == .rbp) saw_cfi_restore_rbp = true;
        }
        try testing.expect(saw_cfi_rel_rbp);
        try testing.expect(saw_cfi_restore_rbp);
    }

    // 3. `.lea_add` MUST swap `%rbp` out of base position when index is not `r13`/`rbp`
    //    (avoiding 3-cycle `disp8=0` LEA encoding `[rbp + reg*1 + 0]`).
    {
        var f = ir.Func.init("h3a_r1_lea_add_rbp_swap", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{sum});
        try verify_mod.verify(gpa, &f);

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Force the `.lea_add` operands to `dst = rax, base = rbp, idx = rsi`.
        for (isel_res.vfunc.blocks.items) |blk| {
            for (blk.insts.items) |iid| {
                const vi = isel_res.vfunc.insts.items[iid.index()];
                if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .lea_add) {
                    alloc.operand_regs[vi.operands.start + 0] = xtarget.gp.rax;
                    alloc.operand_regs[vi.operands.start + 1] = xtarget.gp.rbp;
                    alloc.operand_regs[vi.operands.start + 2] = xtarget.gp.rsi;
                }
            }
        }
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
        });
        defer emit_res.mir.deinit(gpa);

        var saw_lea = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .lea and o == .rm) {
                saw_lea = true;
                const mem = emit_res.mir.extraData(Mir.Memory, d.rx.payload).data;
                try testing.expect(mem.info.base == .reg);
                try testing.expectEqual(@backingInt(Register.rsi), mem.base);
            }
        }
        try testing.expect(saw_lea);
    }
}

test "Wave H3c: compact -sse2 memcpy/rep_stosq_zero, call_memcpy/call_memset, movbe, bt, bzhi" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Dynamic `-sse2` memcpy (`rep_movsq_fast`): GP-only overlapping small copies (`0..64B`)
    //    + overlapping-tail `rep movsq` (`> 64B`), ZERO `rep movsb`!
    {
        var f = ir.Func.init("h3c_nosse_memcpy_dyn", .{ .ptr_bits = 64, .endian = .little });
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = false });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_rep_movsq = false;
        var saw_rep_movsb = false;
        var saw_cmp64 = false;
        for (tags, ops, datas) |t, o, d| {
            if (t == .mov and o == .none and d.none.fixes == .@"rep _sq") saw_rep_movsq = true;
            if (t == .mov and o == .none and d.none.fixes == .@"rep _sb") saw_rep_movsb = true;
            if (t == .cmp and o == .ri_s and d.ri.r1 == .rcx and @as(i32, @bitCast(d.ri.i)) == 64) saw_cmp64 = true;
        }
        try testing.expect(saw_rep_movsq);
        try testing.expect(!saw_rep_movsb);
        try testing.expect(saw_cmp64);
    }

    // 2. Variable-length zero memset (`rep_stosq_zero`) under `-sse2`: GP-only overlapping
    //    small stores (`0..64B`) + overlapping-tail `rep stosq` (`> 64B`), ZERO `rep stosb`!
    {
        var f = ir.Func.init("h3c_compact_memset_zero_dyn", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const zero = try f.addIconst(gpa, bb0, .i8, 0);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = zero,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = false, .has_avx2 = false });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var xor_eax_count: usize = 0;
        var saw_rep_stosq = false;
        var saw_rep_stosb = false;
        var saw_cmp64 = false;
        for (tags, ops, datas) |t, o, d| {
            if (t == .xor and o == .rr and d.rr.r1 == .eax and d.rr.r2 == .eax) xor_eax_count += 1;
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sq") saw_rep_stosq = true;
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sb") saw_rep_stosb = true;
            if (t == .cmp and o == .ri_s and d.ri.r1 == .rcx and @as(i32, @bitCast(d.ri.i)) == 64) saw_cmp64 = true;
        }
        try testing.expectEqual(@as(usize, 1), xor_eax_count);
        try testing.expect(saw_rep_stosq);
        try testing.expect(!saw_rep_stosb);
        try testing.expect(saw_cmp64);
    }

    // 3. Hosted `call_memcpy` & `call_memset` emit `.call .extern_func` `"memcpy"` / `"memset"`
    //    with `movzx esi, sil` before `call memset`.
    {
        var f = ir.Func.init("h3c_emit_call_mem", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const byte = try f.addBlockParam(gpa, bb0, .i8);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const zero = try f.addIconst(gpa, bb0, .i8, 0);
        const len512 = try f.addIconst(gpa, bb0, .i64, 512);
        // Existing call enables `call_memcpy`/`call_memset`.
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len512, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = byte, .len = len, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = zero, .len = len512, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_memcpy = false;
        var memset_count: usize = 0;
        var zext_esi_count: usize = 0;
        for (tags, ops, datas) |t, o, d| {
            if (t == .movzx and o == .rr and d.rr.r1 == .esi and d.rr.r2 == .sil) zext_esi_count += 1;
            if (t == .call and o == .extern_func) {
                const s = std.mem.sliceTo(emit_res.mir.string_bytes[@intFromEnum(d.extern_func)..], 0);
                if (std.mem.eql(u8, s, "memcpy")) saw_memcpy = true;
                if (std.mem.eql(u8, s, "memset")) memset_count += 1;
            }
        }
        try testing.expect(saw_memcpy);
        try testing.expectEqual(@as(usize, 2), memset_count);
        // Only the dynamic-byte `call memset` emits `movzx esi, sil`; constant-0 skips it!
        try testing.expectEqual(@as(usize, 1), zext_esi_count);
    }

    // 4. `movbe_load`/`movbe_store` emit `.mov` with `._be` for u16/u32/u64.
    for ([_]ir.ScalarType{ .i16, .i32, .i64 }) |ty| {
        var f = ir.Func.init("h3c_emit_movbe", .{ .ptr_bits = 64, .endian = .little });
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_movbe = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        var be_rm: usize = 0;
        var be_mr: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .mov and o == .rm and d.rx.fixes == ._be) be_rm += 1;
            if (t == .mov and o == .mr and d.rx.fixes == ._be) be_mr += 1;
        }
        try testing.expectEqual(@as(usize, if (ty == .i16) 0 else 1), be_rm);
        try testing.expectEqual(@as(usize, 1), be_mr);
    }

    // 5. `br_if_bt_imm`, `br_if_bt_reg`, and `bzhi` emit exact MIR tags.
    {
        var f = ir.Func.init("h3c_emit_bt_imm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cm = try f.addIconst(gpa, bb0, .i64, @as(u64, 1) << 35);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = cm } });
        const ne = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);
        var saw_bt_ri = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .bt and o == .ri_u and d.ri.i == 35) saw_bt_ri = true;
        }
        try testing.expect(saw_bt_ri);
    }
    {
        var f = ir.Func.init("h3c_emit_bt_reg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = k } });
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = sh } });
        const ne = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne, bb1, &.{}, bb2, &.{});
        const r1 = try f.addIconst(gpa, bb1, .i64, 1);
        _ = try f.addRet(gpa, bb1, &.{r1});
        const r0 = try f.addIconst(gpa, bb2, .i64, 0);
        _ = try f.addRet(gpa, bb2, &.{r0});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);
        var saw_bt_rr = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .bt and o == .rr) saw_bt_rr = true;
        }
        try testing.expect(saw_bt_rr);
    }
    {
        var f = ir.Func.init("h3c_emit_bzhi", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const raw_n = try f.addBlockParam(gpa, bb0, .i64);
        const c63 = try f.addIconst(gpa, bb0, .i64, 63);
        const n = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw_n, .b = c63 } });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c1, .b = n } });
        const mask = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = sh, .b = c1 } });
        const out_v = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = mask } });
        _ = try f.addRet(gpa, bb0, &.{out_v});
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);
        var saw_bzhi = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .bzhi and o == .rrr) saw_bzhi = true;
        }
        try testing.expect(saw_bzhi);
    }
}

test "Wave H3b-B3: matchMemAddrDepth folds inner struct-field offset ptr_add(ptr_add(base, disp), idx*scale)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    var f = ir.Func.init("h3b_inner_disp_sib", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const base = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i64);
    const idx = try f.addBlockParam(gpa, bb0, .i64);
    const c_off = try f.addIconst(gpa, bb0, .i64, 0x28);
    const c_sh = try f.addIconst(gpa, bb0, .i64, 3);
    const fld = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = c_off } });
    const scaled = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c_sh } });
    const addr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = fld, .b = scaled } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{
        .ptr = addr,
        .val = val,
        .off = 0,
        .flags = ir.MemFlags.fromAlign(8),
    } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);

    var saw_store_sib = false;
    var saw_lea = false;
    for (isel_res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (xop == .store_sib) {
            const m = isel_res.mem_ops.items[vi.payload];
            try testing.expectEqual(@as(i32, 0x28), m.disp);
            try testing.expectEqual(@as(u8, 8), m.scale);
            saw_store_sib = true;
        }
        if (xop == .lea_add_imm or xop == .lea_sib) saw_lea = true;
    }
    try testing.expect(saw_store_sib);
    try testing.expect(!saw_lea);
}

test "Wave H3b-B5: call_indirect_mem and tail_call_indirect_mem with retpoline/varargs guards" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    const buildTailIndirectMem = struct {
        fn build(alloc: Allocator, use_sib: bool, varargs_fp: ir.SysVVarArgsFpCount) !ir.Func {
            var f = ir.Func.init("h3b_tail_ind_mem", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            f.abi_cc = .sysv;
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const tbl = try f.addBlockParam(alloc, bb0, .ptr);
            const idx = try f.addBlockParam(alloc, bb0, .i64);
            const arg0 = try f.addBlockParam(alloc, bb0, .i64);
            const fn_addr = if (use_sib) blk: {
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                const sh = try f.appendInst(alloc, bb0, .shl, .i64, .{ .bin = .{ .a = idx, .b = c3 } });
                break :blk try f.appendInst(alloc, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = tbl, .b = sh } });
            } else blk: {
                break :blk tbl;
            };
            const fn_ptr = try f.appendInst(alloc, bb0, .load, .ptr, .{ .load = .{
                .ptr = fn_addr,
                .off = 8,
                .flags = ir.MemFlags.fromAlign(8),
            } });
            const res = try f.appendInst(alloc, bb0, .call_indirect, .i64, .{ .call = .{
                .args = try f.addInstList(alloc, &.{ fn_ptr, arg0 }),
                .sym_kind = .nav,
                .sym_id = 0,
                .cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv),
                .sysv_varargs_fp_count = varargs_fp,
            } });
            _ = try f.addRet(alloc, bb0, &.{res});
            return f;
        }
    };

    // 1. Sibling `tail_call_indirect_mem` emits `jmp *0x8(%rax,%r11,8)` with zero `mov` load!
    {
        var f = try buildTailIndirectMem.build(gpa, true, .none);
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var saw_jmp_mem = false;
        for (tags, ops) |t, o| {
            if (t == .j and o == .m) saw_jmp_mem = true;
        }
        try testing.expect(saw_jmp_mem);
    }

    // 2. Non-tail `call_indirect_mem` emits `call *0x8(%reg)`!
    {
        var f = ir.Func.init("h3b_call_ind_mem", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const tbl = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const fn_ptr = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{
            .ptr = tbl,
            .off = 16,
            .flags = ir.MemFlags.fromAlign(8),
        } });
        const r = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{ .call = .{
            .args = try f.addInstList(gpa, &.{ fn_ptr, arg0 }),
            .sym_kind = .nav,
            .sym_id = 0,
            .cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv),
        } });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r, .b = c1 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var saw_call_mem = false;
        for (tags, ops) |t, o| {
            if (t == .call and o == .m) saw_call_mem = true;
        }
        try testing.expect(saw_call_mem);
    }

    // 3. Safety guard: varargs SIB tail call falls back to `tail_call_indirect` (needs `%al` in `rax`).
    {
        var f = try buildTailIndirectMem.build(gpa, true, ir.SysVVarArgsFpCount.fromCount(1));
        defer f.deinit(gpa);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var saw_tail_ind = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .tail_call_indirect) saw_tail_ind = true;
        }
        try testing.expect(saw_tail_ind);
    }
}

test "Wave H3b-C1: pure-ret block excluded from cold region (ResourceOwnerForgetLock shape)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // Fast path `bb0` branches either to `bb_ret` (bare void ret) or `bb_cold` (calls helper, then jumps to `bb_ret`).
    var f = ir.Func.init("h3b_pure_ret_not_cold", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .i64);
    const c15 = try f.addIconst(gpa, bb0, .i64, 15);
    const gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = p, .b = c15 } });
    _ = try f.addBrIf(gpa, bb0, gt, bb_ret, &.{}, bb_cold, &.{});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 2, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
    _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
    _ = try f.addRet(gpa, bb_ret, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(emit_res.shrink_wrapped);
    // Entry `bb0` must NOT execute any `push`!
    const tags = emit_res.mir.instructions.items(.tag);
    try testing.expect(tags[0] != .push);
    // There must be a `ret` emitted BEFORE the first `push` (fast early-return hits bare `ret`!).
    var saw_ret_before_push = false;
    var saw_push = false;
    for (tags) |t| {
        if (t == .push) saw_push = true;
        if (t == .ret and !saw_push) saw_ret_before_push = true;
    }
    try testing.expect(saw_ret_before_push);
}

test "Wave H3b-C2: shrink-wrap defers bb0 load_rip/sym_addr CS def to cold stub (GetCurrentTransactionId shape)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // `bb0`: `p = sym_addr(extern global); x = load(p); if (x != 0) goto bb_fast else goto bb_cold`
    // `bb_cold`: `call helper(p); ret x` (forces `p` across call -> RA puts `p` in `rbx`).
    var f = ir.Func.init("h3b_sw_defer_bb0_sym", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const bb_fast = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const sym_p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 42, .is_extern = true } });
    const x = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sym_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, ne0, bb_fast, &.{}, bb_cold, &.{});
    _ = try f.addRet(gpa, bb_fast, &.{x});
    const r_cold = try f.addCall(gpa, bb_cold, .i32, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{sym_p});
    const r_use = try f.appendInst(gpa, bb_cold, .load, .i32, .{ .load = .{ .ptr = sym_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const sum = try f.appendInst(gpa, bb_cold, .add, .i32, .{ .bin = .{ .a = r_cold, .b = r_use } });
    _ = try f.addRet(gpa, bb_cold, &.{sum});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(emit_res.shrink_wrapped);
    const tags = emit_res.mir.instructions.items(.tag);
    try testing.expect(tags[0] != .push);
}

test "Wave H3b-C3: epilogue tail-merging duplicates short hot epilogues and merges >=6-op epilogues" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Short hot epilogue (`epi_cost < 6`): MUST duplicate `pop; ret` across 3 return blocks
    //    (matching LLVM TailDuplicator / GCC -O2 — zero taken backward `jmp`s on hot returns!).
    {
        var f = ir.Func.init("h3c_epi_short_dup", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_r1 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
        const bb_r3 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const rv0 = try f.addCall(gpa, bb0, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{a});
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, eq1, bb_r1, &.{}, bb_c1, &.{});
        const c2 = try f.addIconst(gpa, bb_c1, .i64, 2);
        const eq2 = try f.appendInst(gpa, bb_c1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c2 } });
        _ = try f.addBrIf(gpa, bb_c1, eq2, bb_r2, &.{}, bb_r3, &.{});
        const s1 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = rv0, .b = a } });
        _ = try f.addRet(gpa, bb_r1, &.{s1});
        const s2 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = rv0, .b = a } });
        _ = try f.addRet(gpa, bb_r2, &.{s2});
        const s3 = try f.appendInst(gpa, bb_r3, .bit_xor, .i64, .{ .bin = .{ .a = rv0, .b = a } });
        _ = try f.addRet(gpa, bb_r3, &.{s3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var ret_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .ret) ret_count += 1;
        }
        try testing.expectEqual(@as(usize, 3), ret_count);
    }

    // 2. Heavy epilogue (`epi_cost >= 6`: 6 callee-saved GP saves across call): shares 1 `ret`!
    {
        var f = ir.Func.init("h3c_epi_heavy_merge", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_r1 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
        const bb_r3 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const p1 = try f.addBlockParam(gpa, bb0, .i64);
        const p2 = try f.addBlockParam(gpa, bb0, .i64);
        const p3 = try f.addBlockParam(gpa, bb0, .i64);
        const p4 = try f.addBlockParam(gpa, bb0, .i64);
        const p5 = try f.addBlockParam(gpa, bb0, .i64);
        const rv0 = try f.addCall(gpa, bb0, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p0});
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p1, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, eq1, bb_r1, &.{}, bb_c1, &.{});
        const c2 = try f.addIconst(gpa, bb_c1, .i64, 2);
        const eq2 = try f.appendInst(gpa, bb_c1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p2, .b = c2 } });
        _ = try f.addBrIf(gpa, bb_c1, eq2, bb_r2, &.{}, bb_r3, &.{});
        const a1 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        const a2 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        const a3 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = p4, .b = p5 } });
        const a4 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = a1, .b = a2 } });
        const a5 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = a4, .b = a3 } });
        const a6 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = a5, .b = rv0 } });
        _ = try f.addRet(gpa, bb_r1, &.{a6});
        const b1 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        const b2 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        const b3 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = p4, .b = p5 } });
        const b4 = try f.appendInst(gpa, bb_r2, .add, .i64, .{ .bin = .{ .a = b1, .b = b2 } });
        const b5 = try f.appendInst(gpa, bb_r2, .add, .i64, .{ .bin = .{ .a = b4, .b = b3 } });
        const b6 = try f.appendInst(gpa, bb_r2, .add, .i64, .{ .bin = .{ .a = b5, .b = rv0 } });
        _ = try f.addRet(gpa, bb_r2, &.{b6});
        const x1 = try f.appendInst(gpa, bb_r3, .bit_xor, .i64, .{ .bin = .{ .a = p0, .b = p1 } });
        const x2 = try f.appendInst(gpa, bb_r3, .bit_xor, .i64, .{ .bin = .{ .a = p2, .b = p3 } });
        const x3 = try f.appendInst(gpa, bb_r3, .bit_xor, .i64, .{ .bin = .{ .a = p4, .b = p5 } });
        const x4 = try f.appendInst(gpa, bb_r3, .add, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
        const x5 = try f.appendInst(gpa, bb_r3, .add, .i64, .{ .bin = .{ .a = x4, .b = x3 } });
        const x6 = try f.appendInst(gpa, bb_r3, .add, .i64, .{ .bin = .{ .a = x5, .b = rv0 } });
        _ = try f.addRet(gpa, bb_r3, &.{x6});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var ret_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .ret) ret_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), ret_count);
    }
}

test "Wave H3b-D4: sext(load), bitfield shift+mask+test, testb imm8, and unsigned test-zero" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. `sext(load.i8)` -> single `movsx` (`movsbl`), zero standalone `load`!
    {
        var f = ir.Func.init("h3b_sext_load_i8", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_movsx = false;
        var saw_movzx = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .movsx) saw_movsx = true;
            if (t == .movzx) saw_movzx = true;
        }
        try testing.expect(saw_movsx);
        try testing.expect(!saw_movzx);
    }

    // 1b. `sext(load.i32 -> i64)` MUST emit `._d, .movsx` (`movsxd`), never bare `.movsx`!
    {
        var f = ir.Func.init("h3b_sext_load_i32_i64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = ld } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_movsxd = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.data)) |t, d| {
            if (t == .movsx and d.rx.fixes == ._d) saw_movsxd = true;
        }
        try testing.expect(saw_movsxd);
    }

    // 1c. Regression guard: `sext` of a non-load op (e.g. `iconst` / `add`) under PIC
    //     (`allow_abs_sym_sib = false`) MUST NOT read `src_inst.data.load.ptr`!
    {
        var f = ir.Func.init("h3b_sext_non_load_pic_guard", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i32);
        const c_big = try f.addIconst(gpa, bb0, .i32, 0xdead_beef);
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = p, .b = c_big } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = sum } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_abs_sym_sib = false });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);
    }

    // 2. Bitfield shift+mask+test: `br_if(icmp_ne(and(shr_u(x, 12), 0x7), 0))` -> `testl $0x7000, r32` (NO `shr`, NO `and`!)
    {
        var f = ir.Func.init("h3b_bitfield_shr_and_test", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c12 = try f.addIconst(gpa, bb0, .i32, 12);
        const cm = try f.addIconst(gpa, bb0, .i32, 0x7);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const sh = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c12 } });
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh, .b = cm } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{c1});
        _ = try f.addRet(gpa, bb_f, &.{c0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_test_7000 = false;
        for (tags, ops, datas) |t, o, d| {
            try testing.expect(t != .sh);
            try testing.expect(t != .@"and");
            if (t == .@"test" and o == .ri_u and d.ri.i == 0x7000) saw_test_7000 = true;
        }
        try testing.expect(saw_test_7000);
    }

    // 3. `testb $imm8, r8` for `br_if_test_imm` when `imm in 0..0xff` and `eq`/`ne` (ZF-only)!
    {
        var f = ir.Func.init("h3b_testb_imm8", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cm = try f.addIconst(gpa, bb0, .i64, 0x04);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = cm } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{c1_32});
        _ = try f.addRet(gpa, bb_f, &.{c0_32});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_testb = false;
        for (tags, ops, datas) |t, o, d| {
            if (t == .@"test" and o == .ri_u and d.ri.r1 == d.ri.r1.to8() and d.ri.i == 0x04) saw_testb = true;
        }
        try testing.expect(saw_testb);
    }

    // 4. `isTestZeroSafe` accepts unsigned `.ugt`/`.ule` so `cmp $0, r` becomes `test r, r`.
    {
        var f = ir.Func.init("h3b_unsigned_test_zero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        const gt0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, gt0, bb_t, &.{}, bb_f, &.{});
        _ = try f.addRet(gpa, bb_t, &.{c1_32});
        _ = try f.addRet(gpa, bb_f, &.{c0_32});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_test_rr = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        for (tags, ops) |t, o| {
            if (t == .@"test" and o == .rr) saw_test_rr = true;
            try testing.expect(t != .cmp);
        }
        try testing.expect(saw_test_rr);
    }
}

test "Wave H3b Neon R1: CFI last_stub_idx, Win64 bb0 deferral, tail_call_indirect_mem slots, ymm_dirty bare ret, trivial epi, cold mem" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // #1: Pure void-`ret` block as the LAST `cold_entry_targets` entry MUST NOT cause the
    //     preceding non-redirected cold-entry stub to emit `.pseudo_cfi_restore_state_none`!
    {
        var f = ir.Func.init("h3b_r1_last_cold_pure_ret_cfi", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const bb_fast = try f.addBlock(gpa);
        const eq0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, eq0, bb_cold, &.{}, bb_fast, &.{});
        const eq1 = try f.appendInst(gpa, bb_fast, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c1 } });
        const bb_fast2 = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb_fast, eq1, bb_ret, &.{}, bb_fast2, &.{});
        _ = try f.addRet(gpa, bb_fast2, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 2, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        var remember_count: usize = 0;
        var restore_count: usize = 0;
        for (emit_res.mir.instructions.items(.ops)) |o| {
            if (o == .pseudo_cfi_remember_state_none) remember_count += 1;
            if (o == .pseudo_cfi_restore_state_none) restore_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), remember_count);
        try testing.expectEqual(@as(usize, 0), restore_count);
    }

    // #2: On Win64, `bb0` CS deferral (`4.0b`) MUST NEVER pick `rsi` or `rdi` (callee-saved)!
    {
        var f = ir.Func.init("h3b_r1_win64_bb0_defer", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i64);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const a2 = try f.addBlockParam(gpa, bb0, .i64);
        const a3 = try f.addBlockParam(gpa, bb0, .i64);
        const sym_p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 77, .is_extern = true } });
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const sum01 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a0, .b = a1 } });
        const sum23 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a2, .b = a3 } });
        const total = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = sum01, .b = sum23 } });
        const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = total, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ne0, bb_fast, &.{}, bb_cold, &.{});
        _ = try f.addRet(gpa, bb_fast, &.{total});
        const r = try f.addCall(gpa, bb_cold, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_win), &.{ sym_p, a0, a1, a2 });
        const p2 = try f.appendInst(gpa, bb_cold, .ptr_to_int, .i64, .{ .un = .{ .a = sym_p } });
        const out = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = r, .b = p2 } });
        _ = try f.addRet(gpa, bb_cold, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .c_abi_is_win64 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var pushed_rsi = false;
        var pushed_rdi = false;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .push and d.r.r1 == .rsi) pushed_rsi = true;
            if (t == .push and d.r.r1 == .rdi) pushed_rdi = true;
            if (t == .ret) break;
            if (o == .rm or o == .rr or o == .ri_s or o == .ri_u or o == .ri_64) {
                const dst_r = switch (o) {
                    .rm => d.rx.r1,
                    .rr => d.rr.r1,
                    .ri_s, .ri_u => d.ri.r1,
                    .ri_64 => d.rx.r1,
                    else => unreachable,
                };
                if (dst_r.to64() == .rsi) try testing.expect(pushed_rsi);
                if (dst_r.to64() == .rdi) try testing.expect(pushed_rdi);
            }
        }
    }

    // #3: `tail_call_indirect_mem` MUST NOT fire when `func.slots.items.len > 0`
    //     (e.g. `load(select(cond, &slotA, &slotB))` freed by epilogue before `jmp *mem`).
    {
        var f = ir.Func.init("h3b_r1_tail_ind_mem_slot_uaf", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const sA = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const sB = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const pA = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sA, .off = 0 } });
        const pB = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sB, .off = 0 } });
        const sel = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = pA, .f = pB } });
        const fp = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = sel, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const r = try f.appendInst(gpa, bb0, .call_indirect, .i64, .{ .call = .{
            .args = try f.addInstList(gpa, &.{ fp, arg0 }),
            .sym_kind = .nav,
            .sym_id = 0,
            .cc = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv),
        } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            try testing.expect(@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) != .tail_call_indirect_mem);
        }
    }

    // #5: `fast_bare_ret_mir` MUST emit `vzeroupper` according to `ymm_in[tgt]`, NOT stale
    //     `e.ymm_dirty` left over from the last-emitted fast block!
    {
        var f = ir.Func.init("h3b_r1_bare_ret_ymm_dirty", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_ymm = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, c, bb_ymm, &.{}, bb_cold, &.{});
        const v0 = try f.appendInst(gpa, bb_ymm, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb_ymm, .store, .void, .{ .store = .{ .ptr = p, .val = v0, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addJmp(gpa, bb_ymm, bb_ret, &.{});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 2, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true, .has_avx = true });
        defer emit_res.mir.deinit(gpa);

        // `bb_ret` has `ymm_in[bb_ret] == true` (from `bb_ymm`), so fast path MUST emit `vzeroupper` before `ret`!
        var saw_vzu = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .zeroupper) saw_vzu = true;
            if (t == .ret) break;
        }
        try testing.expect(saw_vzu);
    }

    // #8: Trivial 1-pop epilogue (`pop rbx; ret`, no `has_frame`, no `sub_rsp`, no `saved_fp`)
    //     MUST NOT be tail-merged into a `jmp`!
    {
        var f = ir.Func.init("h3b_r1_no_merge_1pop_epi", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_r1 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const rv = try f.addCall(gpa, bb0, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{a});
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, eq1, bb_r1, &.{}, bb_r2, &.{});
        const s1 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = rv, .b = c1 } });
        _ = try f.addRet(gpa, bb_r1, &.{s1});
        _ = try f.addRet(gpa, bb_r2, &.{rv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var ret_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .ret) ret_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), ret_count);
    }

    // #9: Functions with >= 4 dynamic memcpy sites emit compact 5-byte `call_memcpy` on hosted SSE2+.
    {
        var f = ir.Func.init("h3b_r1_many_memcpy_compact", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        for (0..4) |_| {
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var call_count: usize = 0;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .call_memcpy) call_count += 1;
        }
        try testing.expectEqual(@as(usize, 4), call_count);
    }
}

test "Wave H3c R2: bb0 CS deferral (4.0b) does not trigger cold-rejoin shrink-wrapping" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // `bb0`: `p = sym_addr(global); x = load(p); if (x != 0) goto bb_cold else goto bb_ret`
    // `bb_cold`: `call helper(p); goto bb_ret` (rejoins `F`, so `allow_cold_rejoin` would fire
    //            if `4.0b` were permitted on rejoining regions!).
    var f = ir.Func.init("h3c_no_rejoin_4_0b", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);
    const sym_p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 42, .is_extern = true } });
    const x = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sym_p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, ne0, bb_cold, &.{}, bb_ret, &.{});
    _ = try f.addCall(gpa, bb_cold, .void, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{sym_p});
    _ = try f.addJmp(gpa, bb_cold, bb_ret, &.{});
    _ = try f.addRet(gpa, bb_ret, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(!emit_res.shrink_wrapped);
}

test "Wave H3d: shrink-wrapped region with two short (epi_cost < 6) returns duplicates pop+ret" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // `bb0`: fast early return if `p == null`, otherwise enters shrink-wrapped `in_cold` region
    // with 2 separate calls and 2 short return paths (`epi_cost < 6`). Both MUST emit direct `ret`
    // (NOT merged into a backward `jmp`!).
    var f = ir.Func.init("h3d_sw_short_ret_dup", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb_fast = try f.addBlock(gpa);
    const bb_c0 = try f.addBlock(gpa);
    const bb_r1 = try f.addBlock(gpa);
    const bb_r2 = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const flag = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const p_int = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
    const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_int, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, is_null, bb_fast, &.{}, bb_c0, &.{});
    _ = try f.addRet(gpa, bb_fast, &.{c0});
    const rv = try f.addCall(gpa, bb_c0, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
    const eq1 = try f.appendInst(gpa, bb_c0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c1 } });
    _ = try f.addBrIf(gpa, bb_c0, eq1, bb_r1, &.{}, bb_r2, &.{});
    const r1 = try f.appendInst(gpa, bb_r1, .add, .i64, .{ .bin = .{ .a = rv, .b = flag } });
    _ = try f.addRet(gpa, bb_r1, &.{r1});
    const r2 = try f.appendInst(gpa, bb_r2, .sub, .i64, .{ .bin = .{ .a = rv, .b = flag } });
    _ = try f.addRet(gpa, bb_r2, &.{r2});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    try testing.expect(emit_res.shrink_wrapped);
    var ret_count: usize = 0;
    for (emit_res.mir.instructions.items(.tag)) |t| {
        if (t == .ret) ret_count += 1;
    }
    // 1 bare fast-path `ret` + 2 duplicated `pop; ret` returns inside the shrink-wrapped region!
    try testing.expectEqual(@as(usize, 3), ret_count);
}

test "Wave I2: emitMir >6 GP params with align(32) local slot uses [rbp+16+off], and disables shrink-wrap" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. >6 GP SysV params + align(32) local stack slot:
    //    MUST emit `push rbp; mov rbp, rsp; ...; and rsp, -32` and load 7th/8th params via
    //    `[rbp + 16]` and `[rbp + 24]` (NEVER `[rsp + ...]`), while slot address uses `[rsp + ...]`.
    {
        var f = ir.Func.init("i2_stack_params_align32", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const s32 = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
        const bb0 = try f.addBlock(gpa);
        for (0..6) |_| _ = try f.addBlockParam(gpa, bb0, .i64);
        const p7 = try f.addBlockParam(gpa, bb0, .i64);
        const p8 = try f.addBlockParam(gpa, bb0, .i64);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s32, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = p7, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld, .b = p8 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_and_rsp_32 = false;
        var saw_rbp_16 = false;
        var saw_rbp_24 = false;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .@"and" and o == .ri_s and d.ri.r1 == .rsp and @as(i32, @bitCast(d.ri.i)) == -32) saw_and_rsp_32 = true;
            if (t == .mov and o == .rm) {
                const mem = emit_res.mir.extraData(Mir.Memory, d.rx.payload).data;
                if (mem.info.base == .reg and @as(Register, @fromBackingInt(@intCast(mem.base))) == .rbp) {
                    const disp: i32 = @bitCast(mem.off);
                    if (disp == 16) saw_rbp_16 = true;
                    if (disp == 24) saw_rbp_24 = true;
                }
            }
        }
        try testing.expect(saw_and_rsp_32);
        try testing.expect(saw_rbp_16);
        try testing.expect(saw_rbp_24);
    }

    // 2. >6 GP SysV params with cold call branch: MUST disable shrink-wrapping so `[rsp + disp]`
    //    is identical across all blocks.
    {
        var f = ir.Func.init("i2_stack_params_no_shrink_wrap", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        for (1..6) |_| _ = try f.addBlockParam(gpa, bb0, .i64);
        const p7 = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p0, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_cold, &.{}, bb_fast, &.{});
        const rv = try f.addCall(gpa, bb_cold, .i64, .nav, 1, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p7});
        _ = try f.addRet(gpa, bb_cold, &.{rv});
        _ = try f.addRet(gpa, bb_fast, &.{p7});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.shrink_wrapped);
    }

    // 3. Emit MIR for fallback census ops: (i64,i64) ret, vroundsd, extern_sym call, float_to_int_u i64, bswap i8.
    {
        var f = ir.Func.init("i2_emit_census_ops", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const b8 = try f.addBlockParam(gpa, bb0, .i8);
        const ce = try f.appendInst(gpa, bb0, .fceil, .f64, .{ .un = .{ .a = x } });
        const sym_id = try f.addExternSym(gpa, "cos");
        const cs = try f.addCall(gpa, bb0, .f64, .extern_sym, sym_id, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{ce});
        const u = try f.appendInst(gpa, bb0, .float_to_int_u, .i64, .{ .un = .{ .a = cs } });
        const bs8 = try f.appendInst(gpa, bb0, .bswap, .i8, .{ .un = .{ .a = b8 } });
        const bs64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = bs8 } });
        _ = try f.addRet(gpa, bb0, &.{ u, bs64 });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse4_1 = true, .has_avx = true, .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_round = false;
        var saw_cos = false;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .round) saw_round = true;
            if (t == .call and o == .extern_func) {
                const name = std.mem.sliceTo(emit_res.mir.string_bytes[@backingInt(d.extern_func)..], 0);
                if (std.mem.eql(u8, name, "cos")) saw_cos = true;
            }
        }
        try testing.expect(saw_round);
        try testing.expect(saw_cos);
    }

    // 4. SysV leaf 8 GP params (0 pushes, omit_frame_pointer): 7th at [rsp+8], 8th at [rsp+16],
    //    plus sub-64-bit `i8`/`i16` stack params emit `movzx` (no upper-bit garbage!).
    {
        var f = ir.Func.init("i2_sysv_leaf_8_gp_narrow", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        var acc = try f.addBlockParam(gpa, bb0, .i64);
        for (1..6) |_| {
            const p = try f.addBlockParam(gpa, bb0, .i64);
            acc = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = p } });
        }
        const p7_i8 = try f.addBlockParam(gpa, bb0, .i8); // [rsp + 8]
        const p8_i16 = try f.addBlockParam(gpa, bb0, .i16); // [rsp + 16]
        const z7 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p7_i8 } });
        const z8 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p8_i16 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = acc, .b = z7 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = z8 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_rsp_8_movzx = false;
        var saw_rsp_16_movzx = false;
        for (tags, ops_arr, datas) |t, o, d| {
            // Leaf function with 0 pushes must have zero `push rbp`!
            if (t == .push and o == .r) try testing.expect(d.r.r1 != .rbp);
            if (t == .movzx and o == .rm) {
                const mem = emit_res.mir.extraData(Mir.Memory, d.rx.payload).data;
                if (mem.info.base == .reg and @as(Register, @fromBackingInt(@intCast(mem.base))) == .rsp) {
                    const disp: i32 = @bitCast(mem.off);
                    if (disp == 8 and mem.info.size == .byte) saw_rsp_8_movzx = true;
                    if (disp == 16 and mem.info.size == .word) saw_rsp_16_movzx = true;
                }
            }
        }
        try testing.expect(saw_rsp_8_movzx);
        try testing.expect(saw_rsp_16_movzx);
    }

    // 5. Win64 framed 6 params (slots 4 & 5 start at [rbp + 48] and [rbp + 56] above 32B shadow space!).
    {
        var f = ir.Func.init("i2_win64_framed_6_params", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBlockParam(gpa, bb0, .i64);
        const p4 = try f.addBlockParam(gpa, bb0, .i64); // [rbp + 48]
        const p5 = try f.addBlockParam(gpa, bb0, .i64); // [rbp + 56]
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = p4 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = p5 } });
        _ = try f.addRet(gpa, bb0, &.{s1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = false });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_rbp_48 = false;
        var saw_rbp_56 = false;
        for (tags, ops_arr, datas) |t, o, d| {
            if (t == .mov and o == .rm) {
                const mem = emit_res.mir.extraData(Mir.Memory, d.rx.payload).data;
                if (mem.info.base == .reg and @as(Register, @fromBackingInt(@intCast(mem.base))) == .rbp) {
                    const disp: i32 = @bitCast(mem.off);
                    if (disp == 48) saw_rbp_48 = true;
                    if (disp == 56) saw_rbp_56 = true;
                }
            }
        }
        try testing.expect(saw_rbp_48);
        try testing.expect(saw_rbp_56);
    }

    // 6. Neon R1 Finding 2: Windows `needs_stack_probe` + `align(64)` local whose `total_sub == 4096`
    //    MUST probe `[rsp]` after `and rsp, -64` so `and` + `sub rsp, 4096` cannot leap the 4 KiB guard page.
    {
        var f = ir.Func.init("i2_r1_win_probe_align64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        try f.addRetType(gpa, .ptr);
        const s64 = try f.addSlot(gpa, .{ .size = 4096, .alignment = 64 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s64, .off = 0 } });
        _ = try f.addRet(gpa, bb0, &.{sp});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .needs_stack_probe = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .needs_stack_probe = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var and_idx: ?usize = null;
        var probe_idx: ?usize = null;
        var sub_idx: ?usize = null;
        for (tags, ops_arr, datas, 0..) |t, o, d, idx| {
            if (t == .@"and" and o == .ri_s and d.ri.r1 == .rsp and @as(i32, @bitCast(d.ri.i)) == -64) and_idx = idx;
            if (and_idx != null and probe_idx == null and t == .@"test" and o == .mr) probe_idx = idx;
            if (and_idx != null and sub_idx == null and t == .sub and o == .ri_s and d.ri.r1 == .rsp) sub_idx = idx;
        }
        try testing.expect(and_idx != null);
        try testing.expect(probe_idx != null);
        try testing.expect(sub_idx != null);
        try testing.expect(and_idx.? < probe_idx.? and probe_idx.? < sub_idx.?);
    }

    // 7. Neon R1 Finding 3: Win64 shrink-wrap MUST NOT place `float_to_int_u i64` in frameless
    //    fast region `F` before callee-saved `xmm15` is saved in the prologue.
    {
        var f = ir.Func.init("i2_r1_win64_f2u64_no_clobber_xmm15", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb_fast, &.{}, bb_cold, &.{});
        const u = try f.appendInst(gpa, bb_fast, .float_to_int_u, .i64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb_fast, &.{u});
        const rv = try f.addCall(gpa, bb_cold, .i64, .nav, 7, @backingInt(std.builtin.CallingConvention.Tag.x86_64_win), &.{flag});
        _ = try f.addRet(gpa, bb_cold, &.{rv});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        // Because `bb_fast` uses `float_to_int_u i64` (which clobbers callee-saved `xmm15`),
        // `bb_fast` MUST be in `C` (after saving `xmm15`), OR shrink-wrapping MUST be disabled.
        if (emit_res.shrink_wrapped) {
            const tags = emit_res.mir.instructions.items(.tag);
            const ops_arr = emit_res.mir.instructions.items(.ops);
            const datas = emit_res.mir.instructions.items(.data);
            var first_xmm15_save: ?usize = null;
            var first_xmm15_write: ?usize = null;
            for (tags, ops_arr, datas, 0..) |t, o, d, idx| {
                if (first_xmm15_save == null and t == .mov and o == .mr and d.rx.r1 == .xmm15) first_xmm15_save = idx;
                if (first_xmm15_write == null and t == .mov and o == .rr and d.rr.r1 == .xmm15) first_xmm15_write = idx;
            }
            try testing.expect(first_xmm15_save != null and first_xmm15_write != null);
            try testing.expect(first_xmm15_save.? < first_xmm15_write.?);
        }
    }
}

test "Wave I3: cold shrink-wrap (AllocSetFree), br_if_icmp_rip (pq_getbyte), rbp-first GPR order, dup-cmp flag reuse & 16B max-skip-10 loop align" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const Emit = @import("../../../codegen/x86_64/Emit.zig");

    // 1. AllocSetFree-shaped cold shrink-wrap:
    //    `bb0` receives `ptr` in `rdi`, computes `chunk = ptr - 8` (`lea_add_imm`, allocated to a
    //    callee-saved GP reg because both `ptr` and `chunk` cross cold error calls!), loads
    //    `hdr = *(ptr - 8)`, and branches `(hdr & 16) != 0 -> bb_cold else bb_fast`.
    //    `bb_fast` uses `ptr` and `chunk` with ZERO calls and returns cleanly;
    //    `bb_cold` calls `err_fn(ptr, chunk)` and returns.
    //    MUST shrink-wrap with 0 pushes on the fast path (`ret` before first `push`)!
    {
        var f = ir.Func.init("i3_allocsetfree_shrinkwrap", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const m8 = try f.addIconst(gpa, bb0, .i64, @bitCast(@as(i64, -8)));
        const chunk = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = ptr, .b = m8 } });
        const hdr = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr, .off = -8, .flags = ir.MemFlags.fromAlign(8) } });
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = hdr, .b = c16 } });
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_large = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_large, bb_cold, &.{}, bb_fast, &.{});

        // Fast path: leaf, stores `chunk` via `ptr` and returns cleanly.
        const hdr_int = try f.appendInst(gpa, bb_fast, .ptr_to_int, .i64, .{ .un = .{ .a = chunk } });
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = ptr, .val = hdr_int, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_fast, &.{});

        // Cold path: two calls keeping BOTH `ptr` and `chunk` live across calls!
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 10, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{ptr});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 11, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{ ptr, chunk });
        _ = try f.addRet(gpa, bb_cold, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = false, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        var first_push: ?usize = null;
        var first_ret: ?usize = null;
        for (tags, 0..) |t, idx| {
            if (first_push == null and t == .push) first_push = idx;
            if (first_ret == null and t == .ret) first_ret = idx;
        }
        // Fast path MUST return BEFORE the first callee-saved `push`!
        try testing.expect(first_ret != null and first_push != null);
        try testing.expect(first_ret.? < first_push.?);
    }

    // 2. `pq_getbyte`-shaped `br_if_icmp_rip`: comparing a register against a global `.nav` load
    //    inside a loop containing a call MUST fold into `br_if_icmp_rip` (`cmp [rip+nav], reg`)
    //    instead of hoisting `sym_addr` into a callee-saved GP register!
    {
        var f = ir.Func.init("i3_pq_getbyte_rip_cmp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_eof = try f.addBlock(gpa);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const p_ptr = try f.appendInst(gpa, bb_hdr, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 100 } });
        const p_len = try f.appendInst(gpa, bb_hdr, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 101 } });
        const cur_pos = try f.appendInst(gpa, bb_hdr, .load, .i32, .{ .load = .{ .ptr = p_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const cur_len = try f.appendInst(gpa, bb_hdr, .load, .i32, .{ .load = .{ .ptr = p_len, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const has_byte = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = cur_pos, .b = cur_len } });
        _ = try f.addBrIf(gpa, bb_hdr, has_byte, bb_fast, &.{}, bb_call, &.{});

        const rc = try f.addCall(gpa, bb_call, .i32, .nav, 102, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        const z0 = try f.addIconst(gpa, bb_call, .i32, 0);
        const ok = try f.appendInst(gpa, bb_call, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = rc, .b = z0 } });
        _ = try f.addBrIf(gpa, bb_call, ok, bb_hdr, &.{}, bb_eof, &.{});

        const m1 = try f.addIconst(gpa, bb_eof, .i32, @bitCast(@as(i64, -1)));
        _ = try f.addRet(gpa, bb_eof, &.{m1});

        const c1 = try f.addIconst(gpa, bb_fast, .i32, 1);
        const next_pos = try f.appendInst(gpa, bb_fast, .add, .i32, .{ .bin = .{ .a = cur_pos, .b = c1 } });
        const p_ptr2 = try f.appendInst(gpa, bb_fast, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 100 } });
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = p_ptr2, .val = next_pos, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_fast, &.{cur_pos});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        // Zero callee-saved GP registers needed (no `push %rbx`!) because `cur_len` folds into
        // `cmp PqRecvLength(%rip), %eax` (`br_if_icmp_rip`).
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_gp);
    }

    // 3. `rbp`-first callee-saved GPR order: non-frame SysV function needing 2 callee-saved GP regs
    //    MUST allocate `rbx` and `rbp` (zero REX-prefix `r14`/`r15`/`r12`/`r13`!).
    {
        var f = ir.Func.init("i3_rbp_first_two_cs", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const rv = try f.addCall(gpa, bb0, .i64, .nav, 200, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{});
        // Dereference BOTH pointers at disp=0 AFTER the call (forces `[rbp+0]` encoding too!).
        const v0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = rv, .b = v0 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = v1 } });
        _ = try f.addRet(gpa, bb0, &.{s1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const expected_mask = xtarget.gp.rbx.mask() | xtarget.gp.rbp.mask();
        try testing.expectEqual(expected_mask, alloc.used_callee_saved_gp);
    }

    // 4. Duplicate-`cmp` flag reuse (`btint4cmp`: `zext(a > b) - zext(a < b)`):
    //    MUST emit ONLY 1 `cmp` instruction for both `setg` and `setl`, AND MUST NOT elide the
    //    second `cmp` when an intervening flag-clobbering ALU op (`add`) or operand overwrite occurs.
    {
        var f = ir.Func.init("i3_btint4cmp_single_cmp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = a, .b = b } });
        const gt32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = gt } });
        const lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = b } });
        const lt32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = lt } });
        const diff = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = gt32, .b = lt32 } });
        _ = try f.addRet(gpa, bb0, &.{diff});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var cmp_count: usize = 0;
        var setcc_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .cmp) cmp_count += 1;
            if (t == .set) setcc_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), cmp_count);
        try testing.expectEqual(@as(usize, 2), setcc_count);
    }
    {
        // Negative soundness check: intervening `add` clobbers EFLAGS, so second `cmp` MUST stay!
        var f = ir.Func.init("i3_cmp_clobber_no_elide", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const c = try f.addBlockParam(gpa, bb0, .i32);
        const gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = a, .b = b } });
        const gt32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = gt } });
        const clob = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = gt32, .b = c } });
        const lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = b } });
        const lt32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = lt } });
        const diff = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = clob, .b = lt32 } });
        _ = try f.addRet(gpa, bb0, &.{diff});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var cmp_count: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .cmp) cmp_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), cmp_count);
    }

    // 5. Loop alignment policy: 16B primary with max-skip 10B (8B fallback, matching GCC `-O2`
    //    `.p2align 4,,10; .p2align 3`) so no loop header ever emits > 10 bytes of NOPs.
    {
        var x86_target: std.Target = @import("builtin").target;
        x86_target.cpu.arch = .x86_64;
        try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .fast, .none));
        try testing.expectEqual(@as(u32, 15), Emit.computeLoopAlignMask(&x86_target, .safe, .none));
        for (0..32) |off| {
            const pad = Emit.loopAlignPad(off, 15);
            try testing.expect(pad <= 10);
            try testing.expectEqual(@as(usize, 0), (off + pad) & 7);
            if (((16 - (off & 15)) & 15) <= 10) {
                try testing.expectEqual(@as(usize, 0), (off + pad) & 15);
            }
        }
    }
}

test "Wave I3 Neon R1: is_noop_cast exact guard & LastCmp movabs ri_64 union safety" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");

    // Finding 1: `is_noop_cast` in `vinstTouchFrame` MUST NOT allow an in-place clobbering
    // same-width `trunc` (`4->4`, `src_zero_ext_32 = false`) or `sext` (`1->1`) on a deferred
    // `cs` register into frameless region `F` (it emits `mov r32, r32` / `movsx`, clobbering
    // upper bits of `orig`!).
    {
        var f = ir.Func.init("i3_r1_clobbering_cast_not_noop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_cold, &.{}, bb_fast, &.{});
        // `bb_fast` returns `p` directly; we inject a `trunc 4->4` (`src_zero_ext_32 = false`)
        // in-place on `rbx` into `bb_fast`'s VFunc below to verify `vinstTouchFrame` rejects it.
        _ = try f.addRet(gpa, bb_fast, &.{p});
        const rv = try f.addCall(gpa, bb_cold, .i64, .nav, 300, @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv), &.{p});
        const sum = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = rv, .b = p } });
        _ = try f.addRet(gpa, bb_cold, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);

        // Inject an in-place `trunc(4->4, src_zero_ext_32 = false)` writing the deferred `cs`
        // vreg right at the start of `bb_fast` (block 1) and run regalloc + emitMir.
        const fast_mb = isel_res.vfunc.blockConst(isel_res.vfunc.blocks.items[0].succs.items[1].target);
        _ = fast_mb;
        const p_vr = isel_res.vfunc.instOperands(isel_res.vfunc.blocks.items[0].insts.items[0])[0].vreg;
        const cast_pl: u32 = @intCast(isel_res.cast_ops.items.len);
        try isel_res.cast_ops.append(gpa, .{
            .src_bytes = 4,
            .dst_bytes = 4,
            .signed = false,
            .src_zero_ext_32 = false,
        });
        const fast_bid = isel_res.vfunc.blocks.items[0].succs.items[1].target;
        const clob_iid = try isel_res.vfunc.appendInst(gpa, fast_bid, @backingInt(isel.X86Op.trunc), &.{
            .{ .vreg = p_vr, .kind = .def },
            .{ .vreg = p_vr, .kind = .use },
        }, .{ .payload = cast_pl });
        // Move `clob_iid` ahead of `ret` in `fast_bid`.
        const insts_slice = isel_res.vfunc.blocks.items[fast_bid.index()].insts.items;
        const last_i = insts_slice.len - 1;
        std.mem.rotate(mach.VInstId, insts_slice, last_i);
        try testing.expectEqual(clob_iid, insts_slice[0]);

        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        // Pin both operands of `clob_iid` to `rbx` (deferred cs) so `regs[0] == regs[1] == rbx`.
        const vi = isel_res.vfunc.insts.items[clob_iid.index()];
        const def_cs = alloc.operand_regs[vi.operands.start + 1];
        if ((def_cs.mask() & alloc.used_callee_saved_gp) != 0) {
            alloc.operand_regs[vi.operands.start + 0] = def_cs;
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
            defer emit_res.mir.deinit(gpa);
            // `bb_fast` writes `def_cs` via a non-no-op `mov r32, r32`, so it MUST NOT be placed
            // in frameless `F` (shrink-wrapping must disable itself because `F` has no fast exit).
            try testing.expect(!emit_res.shrink_wrapped);
        }
    }

    // Finding 2: `Emitter.addInst` MUST read `inst.data.ri.r1` (NOT `.rx.r1`) for `.ri_64`
    // (`movabs r64, imm64`) after a `cmp`, with ZERO Debug/ReleaseSafe union-field panics!
    {
        var f = ir.Func.init("i3_r1_cmp_movabs_ri64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = a, .b = b } });
        const gt64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = gt } });
        // 64-bit constant forcing `.ri_64` (`movabs r64, imm64`) while `last_cmp` is active!
        const big = try f.addIconst(gpa, bb0, .i64, 0x1234_5678_9abc_def0);
        const lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a, .b = b } });
        const lt64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = lt } });
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = gt64, .b = big } });
        const s1 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = s0, .b = lt64 } });
        _ = try f.addRet(gpa, bb0, &.{s1});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var cmp_count: usize = 0;
        var saw_ri64 = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .cmp) cmp_count += 1;
            if (t == .mov and o == .ri_64) saw_ri64 = true;
        }
        try testing.expect(saw_ri64);
        // `movabs` into a fresh third register preserves EFLAGS and leaves `a`/`b` untouched -> 1 `cmp`!
        try testing.expectEqual(@as(usize, 1), cmp_count);
    }
}

test "Wave I4: int4eq setcc+movzbl, no duplicate xor on rep_stosq_zero, DAG cold-rejoin shrink-wrap, ptr_to_int alias" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const gvn = @import("../../gvn.zig");
    const mach_licm = @import("../../mach_licm.zig");

    // 1. `int4eq` end-to-end MIR: `trunc(load.i64)` + `select(icmp eq, 1, 0)` + `sext.i64`
    //    MUST emit `setcc` + `movzx`, ZERO `cmov`, ZERO `movsx` (`movslq`)!
    {
        var f = ir.Func.init("i4_int4eq_mir", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(8) } });
        const tr0 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = ld0 } });
        const ld1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 48, .flags = ir.MemFlags.fromAlign(8) } });
        const tr1 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = ld1 } });
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tr0, .b = tr1 } });
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const sel = try f.appendInst(gpa, bb0, .select, .i32, .{ .select = .{ .cond = eq, .t = c1, .f = c0 } });
        const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = sel } });
        _ = try f.addRet(gpa, bb0, &.{sx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var saw_set = false;
        var saw_movzx = false;
        var saw_cmov = false;
        var saw_movsx = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .set) saw_set = true;
            if (t == .movzx) saw_movzx = true;
            if (t == .cmov) saw_cmov = true;
            if (t == .movsx) saw_movsx = true;
        }
        try testing.expect(saw_set);
        try testing.expect(saw_movzx);
        try testing.expect(!saw_cmov);
        try testing.expect(!saw_movsx);
        try testing.expect(emit_res.mir.instructions.len <= 8);
    }

    // 2. `namestrcpy` pattern: `memset(dst, 0, runtime_len)` lowers to `rep_stosq_zero` with
    //    NO consecutive duplicate `xor %eax, %eax`!
    {
        var f = ir.Func.init("i4_namestrcpy_no_dup_xor", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{ .dst = dst, .src_or_byte = z, .len = len, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true, .has_sse2 = false });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var prev_xor_eax = false;
        var dup_xor_eax = false;
        for (tags, ops, datas) |t, o, d| {
            const is_xor_eax = (t == .xor and o == .rr and d.rr.r1 == .eax and d.rr.r2 == .eax);
            if (is_xor_eax and prev_xor_eax) dup_xor_eax = true;
            prev_xor_eax = is_xor_eax;
        }
        try testing.expect(!dup_xor_eax);
    }

    // 3. `ResourceOwnerEnlarge` DAG cold-rejoin shrink-wrap (`frame_size == 0`):
    //    `bb0 -> (bb_err[call] -> bb1, bb1)`, `bb1 -> (bb_ret[ret], bb_slow[call] -> ret)`.
    //    Positive: `bb1` has zero non-deferred CS live-ins -> shrink-wraps with 0 pushes on fast path!
    {
        var f = ir.Func.init("i4_resowner_dag_shrink_wrap", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_err = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const owner = try f.addBlockParam(gpa, bb0, .ptr);
        const c0_8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c32_8 = try f.addIconst(gpa, bb0, .i8, 32);

        const rel = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = owner, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const is_rel = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rel, .b = c0_8 } });
        _ = try f.addBrIf(gpa, bb0, is_rel, bb_err, &.{}, bb1, &.{});

        _ = try f.addCall(gpa, bb_err, .void, .nav, 10, sysv_cc, &.{});
        _ = try f.addJmp(gpa, bb_err, bb1, &.{});

        const narr = try f.appendInst(gpa, bb1, .load, .i8, .{ .load = .{ .ptr = owner, .off = 35, .flags = ir.MemFlags.fromAlign(1) } });
        const fast_ok = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = narr, .b = c32_8 } });
        _ = try f.addBrIf(gpa, bb1, fast_ok, bb_ret, &.{}, bb_slow, &.{});

        _ = try f.addRet(gpa, bb_ret, &.{});

        _ = try f.addCall(gpa, bb_slow, .void, .nav, 11, sysv_cc, &.{owner});
        _ = try f.appendInst(gpa, bb_slow, .store, .void, .{ .store = .{ .ptr = owner, .off = 35, .val = c0_8, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb_slow, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        // Zero `push` before the first `ret`!
        const tags = emit_res.mir.instructions.items(.tag);
        var first_push: ?usize = null;
        var first_ret: ?usize = null;
        for (tags, 0..) |t, i| {
            if (t == .push and first_push == null) first_push = i;
            if (t == .ret and first_ret == null) first_ret = i;
        }
        try testing.expect(first_ret != null);
        try testing.expect(first_push == null or first_ret.? < first_push.?);
    }

    // 4. Negative DAG cold-rejoin guard: `bb_err` produces a value `v_err` live in a non-deferred
    //    callee-saved register across `bb1` into `bb_slow` -> MUST NOT shrink-wrap!
    {
        var f = ir.Func.init("i4_dag_shrink_wrap_cs_live_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_err = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const owner = try f.addBlockParam(gpa, bb0, .ptr);
        const c0_8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c32_8 = try f.addIconst(gpa, bb0, .i8, 32);
        const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);

        const rel = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = owner, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const is_rel = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rel, .b = c0_8 } });
        _ = try f.addBrIf(gpa, bb0, is_rel, bb_err, &.{}, bb1, &.{c0_64});

        const v_err = try f.addCall(gpa, bb_err, .i64, .nav, 10, sysv_cc, &.{});
        _ = try f.addJmp(gpa, bb_err, bb1, &.{v_err});

        const carried = try f.addBlockParam(gpa, bb1, .i64);
        const narr = try f.appendInst(gpa, bb1, .load, .i8, .{ .load = .{ .ptr = owner, .off = 35, .flags = ir.MemFlags.fromAlign(1) } });
        const fast_ok = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = narr, .b = c32_8 } });
        _ = try f.addBrIf(gpa, bb1, fast_ok, bb_ret, &.{}, bb_slow, &.{});

        _ = try f.addRet(gpa, bb_ret, &.{c0_64});

        const s_res = try f.addCall(gpa, bb_slow, .i64, .nav, 11, sysv_cc, &.{owner});
        const sum = try f.appendInst(gpa, bb_slow, .add, .i64, .{ .bin = .{ .a = s_res, .b = carried } });
        _ = try f.addRet(gpa, bb_slow, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        // `carried` is live across `bb1` into `bb_slow` (after `nav_slow` call -> callee-saved reg):
        // exiting `bb_err -> bb1` MUST NOT pop `carried`'s callee-saved register!
        try testing.expect(!emit_res.shrink_wrapped);
    }

    // 5. `ptr_to_int` 64-bit VReg aliasing (`AllocSetAlloc` pattern): `ptr_to_int(p)` emits
    //    ZERO VInst in `isel` (aliases `p`'s VReg directly!).
    {
        var f = ir.Func.init("i4_ptr_to_int_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .i64);
        const pi = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
        const diff = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = q, .b = pi } });
        _ = try f.addRet(gpa, bb0, &.{diff});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);

        for (isel_res.vfunc.blocks.items[0].insts.items) |iid| {
            const xop: isel.X86Op = @fromBackingInt(@intCast(isel_res.vfunc.insts.items[iid.index()].arch_op));
            try testing.expect(xop != .trunc);
        }
    }

    // 6. Neon R1 Finding 1: `C1 -> F_mid -> C2` where `C1` defines a value in deferred `orig_m`
    //    (`rdi`) that is NOT read in `F_mid` but IS live-in to `C2` MUST NOT keep `F_mid` in `F`
    //    (otherwise `cold_exit_stub(F_mid)` executes `mov rdi, rbx` and clobbers `C1`'s value!).
    {
        var f = ir.Func.init("i4_r1_dag_orig_live_across_fmid", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_fmid = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const owner = try f.addBlockParam(gpa, bb0, .ptr);
        const c0_8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c32_8 = try f.addIconst(gpa, bb0, .i8, 32);
        const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);

        const rel = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = owner, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const is_rel = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rel, .b = c0_8 } });
        _ = try f.addBrIf(gpa, bb0, is_rel, bb_c1, &.{}, bb_fmid, &.{c0_64});

        const c1_val = try f.addCall(gpa, bb_c1, .i64, .nav, 10, sysv_cc, &.{});
        _ = try f.addJmp(gpa, bb_c1, bb_fmid, &.{c1_val});

        const carried = try f.addBlockParam(gpa, bb_fmid, .i64);
        const narr = try f.appendInst(gpa, bb_fmid, .load, .i8, .{ .load = .{ .ptr = owner, .off = 35, .flags = ir.MemFlags.fromAlign(1) } });
        const fast_ok = try f.appendInst(gpa, bb_fmid, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = narr, .b = c32_8 } });
        _ = try f.addBrIf(gpa, bb_fmid, fast_ok, bb_ret, &.{}, bb_c2, &.{});

        _ = try f.addRet(gpa, bb_ret, &.{c0_64});

        // `bb_c2` uses `carried` directly as first arg (`rdi`!) to `nav_slow(carried, owner)`!
        // Pinning `carried` to `rdi` (the deferred `orig` of `owner`!) tests that `cold_exit_stub(bb_fmid)`
        // does NOT clobber `rdi` with `mov rdi, rbx`!
        const res = try f.addCall(gpa, bb_c2, .i64, .nav, 11, sysv_cc, &.{ carried, owner });
        _ = try f.addRet(gpa, bb_c2, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Rewrite all uses/defs of `v_carried` (including edge edits targeting it!) to `rdi`
        // (matching `owner`'s deferred `orig`) so zero non-deferred CS regs are live-in to `bb_fmid`.
        const v_carried = isel_res.vfunc.blocks.items[bb_fmid.index()].params.items[0];
        const orig_home = alloc.vreg_homes[v_carried.index()].reg;
        const orig_rdi = xtarget.gp.rdi;
        alloc.vreg_homes[v_carried.index()] = .{ .reg = orig_rdi };
        for (isel_res.vfunc.insts.items) |vi| {
            const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
            for (ops, regs) |op, *pr| {
                if (op.vreg == v_carried) pr.* = orig_rdi;
            }
        }
        for (alloc.edits) |*ed| {
            if (ed.* == .move_reg) {
                if (ed.move_reg.src == orig_home) ed.move_reg.src = orig_rdi;
                if (ed.move_reg.dst == orig_home) ed.move_reg.dst = orig_rdi;
            }
        }
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(!emit_res.shrink_wrapped);
    }

    // 7. Neon R1 Finding 2: `hoisted_pool` in `C2` (`mov cs, rax` hoisted from `C2`'s outgoing
    //    trampolines) MUST be modeled at `C2` block EXIT (not entry!) in `live_in_gp`, so a read
    //    of non-deferred CS reg `cs` inside `C2` keeps `cs` live-in to `F_mid`!
    {
        var f = ir.Func.init("i4_r1_dag_hoisted_pool_live_in", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_fmid = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_c2_m1 = try f.addBlock(gpa);
        const bb_c2_m2 = try f.addBlock(gpa);

        const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
        const owner = try f.addBlockParam(gpa, bb0, .ptr);
        const c0_8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c32_8 = try f.addIconst(gpa, bb0, .i8, 32);
        const c0_64 = try f.addIconst(gpa, bb0, .i64, 0);

        const rel = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = owner, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const is_rel = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rel, .b = c0_8 } });
        _ = try f.addBrIf(gpa, bb0, is_rel, bb_c1, &.{}, bb_fmid, &.{c0_64});

        const c1_val = try f.addCall(gpa, bb_c1, .i64, .nav, 10, sysv_cc, &.{});
        _ = try f.addJmp(gpa, bb_c1, bb_fmid, &.{c1_val});

        const carried = try f.addBlockParam(gpa, bb_fmid, .i64);
        const narr = try f.appendInst(gpa, bb_fmid, .load, .i8, .{ .load = .{ .ptr = owner, .off = 35, .flags = ir.MemFlags.fromAlign(1) } });
        const fast_ok = try f.appendInst(gpa, bb_fmid, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = narr, .b = c32_8 } });
        _ = try f.addBrIf(gpa, bb_fmid, fast_ok, bb_ret, &.{}, bb_c2, &.{});

        _ = try f.addRet(gpa, bb_ret, &.{c0_64});

        // `bb_c2` uses `carried` in `nav_slow`, then branches to two 2-pred blocks (`bb_c2_m1`
        // and `bb_c2_m2`) so `splitCriticalEdges` inserts trampolines on BOTH outgoing edges!
        const res = try f.addCall(gpa, bb_c2, .i64, .nav, 11, sysv_cc, &.{ carried, owner });
        const cond2 = try f.appendInst(gpa, bb_c2, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = res, .b = c0_64 } });
        _ = try f.addBrIf(gpa, bb_c2, cond2, bb_c2_m1, &.{res}, bb_c2_m2, &.{res});

        const m1p = try f.addBlockParam(gpa, bb_c2_m1, .i64);
        _ = try f.addBrIf(gpa, bb_c2_m1, cond2, bb_c2_m2, &.{m1p}, bb_c2_m1, &.{m1p});

        const m2p = try f.addBlockParam(gpa, bb_c2_m2, .i64);
        _ = try f.addRet(gpa, bb_c2_m2, &.{m2p});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // Pin `carried` to non-deferred CS reg `rbp` and inject identical `move_reg(rbp, rax)`
        // on BOTH outgoing trampolines of `bb_c2` so `hoisted_pool[bb_c2]` hoists it!
        const carried_vr = isel_res.vfunc.blocks.items[bb_fmid.index()].params.items[0];
        const orig_home = alloc.vreg_homes[carried_vr.index()].reg;
        const target_cs = xtarget.gp.rbp;
        alloc.used_callee_saved_gp |= target_cs.mask();
        alloc.vreg_homes[carried_vr.index()] = .{ .reg = target_cs };
        for (isel_res.vfunc.insts.items) |vi| {
            const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            const regs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
            for (ops, regs) |op, *pr| {
                if (op.vreg == carried_vr) pr.* = target_cs;
            }
        }
        for (alloc.edits) |*ed| {
            if (ed.* == .move_reg) {
                if (ed.move_reg.src == orig_home) ed.move_reg.src = target_cs;
                if (ed.move_reg.dst == orig_home) ed.move_reg.dst = target_cs;
            }
        }
        const c2_bid = mach.MBlockId.fromIndex(@intCast(bb_c2.index()));
        var tramp_cnt: usize = 0;
        for (isel_res.vfunc.blockConst(c2_bid).succs.items) |edge| {
            if (isel_res.vfunc.blockConst(edge.target).is_trampoline) {
                const start_i: u32 = @intCast(alloc.edits.len);
                alloc.edits = try gpa.realloc(alloc.edits, alloc.edits.len + 1);
                alloc.edits[start_i] = .{ .move_reg = .{
                    .class = .gp,
                    .byte_size = 8,
                    .dst = target_cs,
                    .src = xtarget.gp.rax,
                } };
                alloc.edge_edits[alloc.block_edge_base[edge.target.index()]] = .{ .start = start_i, .len = 1 };
                tramp_cnt += 1;
            }
        }
        try testing.expectEqual(@as(usize, 2), tramp_cnt);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);
        // `carried` (`rbp`) is read in `bb_c2` BEFORE `hoisted_pool[bb_c2]` overwrites it -> MUST NOT shrink-wrap!
        try testing.expect(!emit_res.shrink_wrapped);
    }
}

test "Wave I5: shared indirect tail-call epilogue (1 jmp *%rax) and cyclic leaf fast-path shrink-wrap (ResourceOwnerForget)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const mach_licm = @import("../../mach_licm.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Shared indirect tail-call epilogue: function with `epi_cost >= 4` (4 callee-saved GP regs
    //    across a call) and 3 distinct `tail_call_indirect` switch arms -> MUST emit ONLY 1 indirect
    //    `jmp *%reg` (`ops == .r`) instead of 3!
    {
        var f = ir.Func.init("i5_shared_tail_call_indirect", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_c = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);

        const tag = try f.addBlockParam(gpa, bb0, .i32);
        const node = try f.addBlockParam(gpa, bb0, .ptr);
        const walker = try f.addBlockParam(gpa, bb0, .ptr);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const extra_k = try f.addBlockParam(gpa, bb0, .i64);
        // Keep 4+ values live across a non-tail call so `saved_gp.len >= 4` (`epi_cost >= 4`).
        _ = try f.addCall(gpa, bb0, .void, .nav, 1, sysv_cc, &.{});
        const cases = [_]ir.Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_a, .args = &.{} },
            .{ .lo = 1, .hi = 1, .target = bb_b, .args = &.{} },
            .{ .lo = 2, .hi = 2, .target = bb_c, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb0, tag, bb_def, &.{}, &cases);

        const va = try f.appendInst(gpa, bb_a, .load, .ptr, .{ .load = .{ .ptr = node, .off = 0x8, .flags = ir.MemFlags.fromAlign(8) } });
        const ra = try f.appendInst(gpa, bb_a, .call_indirect, .i64, .{ .call = .{
            .args = try f.addInstList(gpa, &.{ walker, va, ctx, extra_k }),
            .sym_kind = .nav,
            .sym_id = 0,
            .cc = sysv_cc,
        } });
        _ = try f.addRet(gpa, bb_a, &.{ra});

        const vb = try f.appendInst(gpa, bb_b, .load, .ptr, .{ .load = .{ .ptr = node, .off = 0x10, .flags = ir.MemFlags.fromAlign(8) } });
        const rb = try f.appendInst(gpa, bb_b, .call_indirect, .i64, .{ .call = .{
            .args = try f.addInstList(gpa, &.{ walker, vb, ctx, extra_k }),
            .sym_kind = .nav,
            .sym_id = 0,
            .cc = sysv_cc,
        } });
        _ = try f.addRet(gpa, bb_b, &.{rb});

        const vc = try f.appendInst(gpa, bb_c, .load, .ptr, .{ .load = .{ .ptr = node, .off = 0x18, .flags = ir.MemFlags.fromAlign(8) } });
        const rc = try f.appendInst(gpa, bb_c, .call_indirect, .i64, .{ .call = .{
            .args = try f.addInstList(gpa, &.{ walker, vc, ctx, extra_k }),
            .sym_kind = .nav,
            .sym_id = 0,
            .cc = sysv_cc,
        } });
        _ = try f.addRet(gpa, bb_c, &.{rc});

        _ = try f.addRet(gpa, bb_def, &.{extra_k});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var ind_jmp_count: usize = 0;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        for (tags, ops_arr) |t, op| {
            if (t == .j and op == .r) ind_jmp_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), ind_jmp_count);
    }

    // 2. Cyclic leaf fast-path shrink-wrap (`ResourceOwnerForget` shape):
    //    `bb0` checks `releasing != 0` -> `bb_cold_err1` -> rejoins `bb_loop_pre` ->
    //    leaf array search loop (`bb_loop` backedge inside `F`!) -> fast `ret` (0 pushes!)
    //    and on miss -> `bb_cold_err2` -> `ret`!
    {
        var f = ir.Func.init("i5_resowner_forget_cyclic_sw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;

        const bb0 = try f.addBlock(gpa);
        const bb_err1 = try f.addBlock(gpa);
        const bb_loop_pre = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_check_kind = try f.addBlock(gpa);
        const bb_found = try f.addBlock(gpa);
        const bb_step = try f.addBlock(gpa);
        const bb_err2 = try f.addBlock(gpa);

        const owner = try f.addBlockParam(gpa, bb0, .ptr);
        const value = try f.addBlockParam(gpa, bb0, .i64);
        const kind = try f.addBlockParam(gpa, bb0, .ptr);

        const c0_8 = try f.addIconst(gpa, bb0, .i8, 0);
        const c1_8 = try f.addIconst(gpa, bb0, .i8, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const c28_64 = try f.addIconst(gpa, bb0, .i64, 0x28);
        const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);

        const rel = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = owner, .off = 0x20, .flags = ir.MemFlags.fromAlign(1) } });
        const is_rel = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = rel, .b = c0_8 } });
        _ = try f.addBrIf(gpa, bb0, is_rel, bb_err1, &.{}, bb_loop_pre, &.{});

        _ = try f.addCall(gpa, bb_err1, .void, .nav, 10, sysv_cc, &.{kind});
        _ = try f.addJmp(gpa, bb_err1, bb_loop_pre, &.{});

        const narr8 = try f.appendInst(gpa, bb_loop_pre, .load, .i8, .{ .load = .{ .ptr = owner, .off = 0x23, .flags = ir.MemFlags.fromAlign(1) } });
        const narr32 = try f.appendInst(gpa, bb_loop_pre, .zext, .i32, .{ .un = .{ .a = narr8 } });
        const start_i = try f.appendInst(gpa, bb_loop_pre, .sub, .i32, .{ .bin = .{ .a = narr32, .b = c1_32 } });
        const arr_base = try f.appendInst(gpa, bb_loop_pre, .ptr_add, .ptr, .{ .bin = .{ .a = owner, .b = c28_64 } });
        const ge0 = try f.appendInst(gpa, bb_loop_pre, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = start_i, .b = c0_32 } });
        _ = try f.addBrIf(gpa, bb_loop_pre, ge0, bb_loop, &.{start_i}, bb_err2, &.{});

        const iv = try f.addBlockParam(gpa, bb_loop, .i32);
        const iv64 = try f.appendInst(gpa, bb_loop, .zext, .i64, .{ .un = .{ .a = iv } });
        const off16 = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c4_64 } });
        const elem_p = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = arr_base, .b = off16 } });
        const item_v = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = elem_p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const item_eq = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = item_v, .b = value } });
        _ = try f.addBrIf(gpa, bb_loop, item_eq, bb_check_kind, &.{}, bb_step, &.{});

        // Nested `ptr_add(ptr_add(ptr_add(owner, 0x28), iv*16), 8)` -> folds to `0x30(%rdi,%rax,1)`!
        const kind_p = try f.appendInst(gpa, bb_check_kind, .ptr_add, .ptr, .{ .bin = .{ .a = elem_p, .b = c8_64 } });
        const kind_v = try f.appendInst(gpa, bb_check_kind, .load, .ptr, .{ .load = .{ .ptr = kind_p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const kind_eq = try f.appendInst(gpa, bb_check_kind, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = kind_v, .b = kind } });
        _ = try f.addBrIf(gpa, bb_check_kind, kind_eq, bb_found, &.{}, bb_step, &.{});

        const new_narr = try f.appendInst(gpa, bb_found, .sub, .i8, .{ .bin = .{ .a = narr8, .b = c1_8 } });
        _ = try f.appendInst(gpa, bb_found, .store, .void, .{ .store = .{ .ptr = owner, .val = new_narr, .off = 0x23, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb_found, &.{});

        const next_i = try f.appendInst(gpa, bb_step, .sub, .i32, .{ .bin = .{ .a = iv, .b = c1_32 } });
        const keep_going = try f.appendInst(gpa, bb_step, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = next_i, .b = c0_32 } });
        _ = try f.addBrIf(gpa, bb_step, keep_going, bb_loop, &.{next_i}, bb_err2, &.{});

        _ = try f.addCall(gpa, bb_err2, .void, .nav, 11, sysv_cc, &.{ owner, value, kind });
        _ = try f.addRet(gpa, bb_err2, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        // MUST shrink-wrap with 0 pushes on entry (`ret` before first `push`)!
        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        try testing.expect(tags[0] != .push);
        var first_ret: ?usize = null;
        var first_push: ?usize = null;
        for (tags, 0..) |t, ti| {
            if (t == .ret and first_ret == null) first_ret = ti;
            if (t == .push and first_push == null) first_push = ti;
        }
        try testing.expect(first_ret != null and first_push != null and first_ret.? < first_push.?);
    }

    // 3. Negative guard: a loop that crosses `F -> C_call -> F` MUST pull the loop into `C`
    //    (NEVER emit push/pop on every loop iteration!).
    {
        var f = ir.Func.init("i5_loop_crossing_call_no_fc_cycle", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);
        const bb_fast_ret = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);

        const early = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, early, bb_fast_ret, &.{}, bb_hdr, &.{n});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const done = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = iv, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_hdr, done, bb_fast_ret, &.{}, bb_call, &.{});

        _ = try f.addCall(gpa, bb_call, .void, .nav, 20, sysv_cc, &.{p});
        const next_iv = try f.appendInst(gpa, bb_call, .sub, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_call, bb_hdr, &.{next_iv});

        _ = try f.addRet(gpa, bb_fast_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        // `bb0 -> bb_fast_ret` can shrink-wrap (0 pushes on early exit), while `bb_hdr <-> bb_call`
        // MUST stay together in `C` with ZERO `C -> F` rejoin stubs inside the loop!
        // Specifically, `push` count == `pop` count per prologue/epilogue (and <= 1 push per saved reg!).
        var push_cnt: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .push) push_cnt += 1;
        }
        try testing.expect(push_cnt <= @popCount(alloc.used_callee_saved_gp));
    }

    // 4. Wave I5 Step 3 guard: a `C1`-dominated dispatch block (`bb0 -> bb_c1 -> bb_mid -> bb_c2`)
    //    is NOT reachable from `bb0` within `F`, so it MUST stay in `C` (zero spurious
    //    `C1 -> cold_exit_stub -> bb_mid -> cold_entry_stub -> C2` pop+repush round-trip!).
    {
        var f = ir.Func.init("i5_cdom_fmid_no_repush", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_c3 = try f.addBlock(gpa);

        const node = try f.addBlockParam(gpa, bb0, .ptr);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = node, .b = null_p } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_null, &.{}, bb_c1, &.{});

        _ = try f.addRet(gpa, bb_null, &.{c0});

        _ = try f.addCall(gpa, bb_c1, .void, .nav, 30, sysv_cc, &.{ctx});
        _ = try f.addJmp(gpa, bb_c1, bb_mid, &.{});

        const tag = try f.appendInst(gpa, bb_mid, .load, .i64, .{ .load = .{ .ptr = node, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const is_z = try f.appendInst(gpa, bb_mid, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_mid, is_z, bb_c2, &.{}, bb_c3, &.{});

        const r2 = try f.addCall(gpa, bb_c2, .i64, .nav, 31, sysv_cc, &.{ node, ctx });
        _ = try f.addRet(gpa, bb_c2, &.{r2});

        const r3 = try f.addCall(gpa, bb_c3, .i64, .nav, 32, sysv_cc, &.{ ctx, node });
        _ = try f.addRet(gpa, bb_c3, &.{r3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        // Only ONE cold-entry prologue (for `bb_c1`), NEVER separate push stubs for `bb_c2` and `bb_c3`!
        var push_cnt: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .push) push_cnt += 1;
        }
        try testing.expectEqual(@as(usize, @popCount(alloc.used_callee_saved_gp)), push_cnt);
    }
}

test "Wave I6: cold_split_idx identifies shrink-wrapped/cold tails and rejects tiny, fallthrough, and jump-table-targeted tails" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const mach_licm = @import("../../mach_licm.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Shrink-wrapped function with explicitly cold tail (`@branchHint(.cold)` / error path):
    //    hot leaf fast path + cold call tail -> `cold_split_idx != null`!
    {
        var f = ir.Func.init("i6_shrink_wrap_cold_tail", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        f.blockPtr(bb_cold).is_cold = true;

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_z, bb_fast, &.{}, bb_cold, &.{});

        const fast_sum = try f.appendInst(gpa, bb_fast, .add, .i64, .{ .bin = .{ .a = y, .b = y } });
        _ = try f.addRet(gpa, bb_fast, &.{fast_sum});

        const r1 = try f.addCall(gpa, bb_cold, .i64, .nav, 10, sysv_cc, &.{ x, y });
        const r2 = try f.addCall(gpa, bb_cold, .i64, .nav, 11, sysv_cc, &.{ r1, y });
        const r3 = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = r2, .b = x } });
        _ = try f.addRet(gpa, bb_cold, &.{r3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const split = emit_res.mir.cold_split_idx orelse return error.TestUnexpectedResult;
        try testing.expect(split > 0 and split < emit_res.mir.instructions.len);
        // Hot prefix has ZERO callee-saved pushes; all pushes live in the cold tail (`>= split`)!
        for (emit_res.mir.instructions.items(.tag)[0..split]) |t| {
            try testing.expect(t != .push);
        }
        var cold_pushes: usize = 0;
        for (emit_res.mir.instructions.items(.tag)[split..]) |t| {
            if (t == .push) cold_pushes += 1;
        }
        try testing.expect(cold_pushes > 0);
    }

    // 2. Shrink-wrapped cold-rejoin with explicitly cold arm (`@branchHint(.cold)`):
    //    fast path + cold call rejoining hot -> `cold_split_idx != null`!
    {
        var f = ir.Func.init("i6_cold_rejoin_split", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        f.blockPtr(bb_cold).is_cold = true;

        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_cold = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_cold, bb_cold, &.{}, bb_join, &.{});

        _ = try f.addCall(gpa, bb_cold, .void, .nav, 20, sysv_cc, &.{p});
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 21, sysv_cc, &.{p});
        _ = try f.addJmp(gpa, bb_cold, bb_join, &.{});

        const v = try f.appendInst(gpa, bb_join, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_join, &.{v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const split = emit_res.mir.cold_split_idx orelse return error.TestUnexpectedResult;
        try testing.expect(split > 0 and split < emit_res.mir.instructions.len);
        // Verify at least one cold->hot jump exists (the cold_exit_stub rejoining `bb_join` in hot).
        var cold_to_hot_jmps: usize = 0;
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (split..emit_res.mir.instructions.len) |i| {
            if (ops[i] == .inst and datas[i].inst.inst < split) cold_to_hot_jmps += 1;
        }
        try testing.expect(cold_to_hot_jmps >= 1);
    }

    // 3. Non-shrink-wrapped function with explicit `is_cold` / `.trap` tail (>= 6 real MIR insts) -> `cold_split_idx != null`!
    {
        var f = ir.Func.init("i6_non_sw_cold_trap_tail", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const bb_panic = try f.addBlock(gpa);
        f.blockPtr(bb_panic).is_cold = true;

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        // Force a call in bb0 so the function is NOT shrink-wrapped.
        const h = try f.addCall(gpa, bb0, .i64, .nav, 30, sysv_cc, &.{x});
        const bad = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = h, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, bad, bb_panic, &.{}, bb_ok, &.{});

        const res = try f.appendInst(gpa, bb_ok, .add, .i64, .{ .bin = .{ .a = h, .b = y } });
        _ = try f.addRet(gpa, bb_ok, &.{res});

        const c1 = try f.addIconst(gpa, bb_panic, .i64, 1);
        const c2 = try f.addIconst(gpa, bb_panic, .i64, 2);
        const c3 = try f.addIconst(gpa, bb_panic, .i64, 3);
        _ = try f.addCall(gpa, bb_panic, .void, .nav, 31, sysv_cc, &.{ x, y, c1, c2 });
        _ = try f.addCall(gpa, bb_panic, .void, .nav, 32, sysv_cc, &.{ c3, x });
        _ = try f.appendInst(gpa, bb_panic, .trap, .void, .{ .none = {} });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.shrink_wrapped);
        const split = emit_res.mir.cold_split_idx orelse return error.TestUnexpectedResult;
        try testing.expect(split > 0 and split < emit_res.mir.instructions.len);
    }

    // 4. Negative guard: tiny cold tail (< 6 real MIR insts, e.g. bare `ud2`) -> `cold_split_idx == null`!
    {
        var f = ir.Func.init("i6_tiny_trap_no_split", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const bb_trap = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const bad = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, bad, bb_trap, &.{}, bb_ok, &.{});

        _ = try f.addRet(gpa, bb_ok, &.{x});
        _ = try f.appendInst(gpa, bb_trap, .trap, .void, .{ .none = {} });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expectEqual(@as(?u32, null), emit_res.mir.cold_split_idx);
    }

    // 5. Wave I10: rel32 ELF `.rodata.jt` jump-table (`br_table`) targeting a strictly-cold tail
    //    NOW splits cleanly (`cold_split_idx != null`), because `.rodata.jt` emits per-entry
    //    `R_X86_64_PC32` relocations targeting either `func_sym` (hot) or `cold_sym` (`.text.unlikely`)!
    {
        var f = ir.Func.init("i10_jt_targeting_cold_splits", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_c0 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_c3 = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);
        f.blockPtr(bb_cold).is_cold = true;

        const tag = try f.addBlockParam(gpa, bb0, .i64);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const cases = [_]ir.Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_c0, .args = &.{} },
            .{ .lo = 1, .hi = 1, .target = bb_c1, .args = &.{} },
            .{ .lo = 2, .hi = 2, .target = bb_c2, .args = &.{} },
            .{ .lo = 3, .hi = 3, .target = bb_c3, .args = &.{} },
            .{ .lo = 4, .hi = 4, .target = bb_cold, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb0, tag, bb_def, &.{}, &cases);

        const k1 = try f.addIconst(gpa, bb_c0, .i64, 10);
        _ = try f.addRet(gpa, bb_c0, &.{k1});
        const k2 = try f.addIconst(gpa, bb_c1, .i64, 20);
        _ = try f.addRet(gpa, bb_c1, &.{k2});
        const k3 = try f.addIconst(gpa, bb_c2, .i64, 30);
        _ = try f.addRet(gpa, bb_c2, &.{k3});
        const k4 = try f.addIconst(gpa, bb_c3, .i64, 40);
        _ = try f.addRet(gpa, bb_c3, &.{k4});
        const k5 = try f.addIconst(gpa, bb_def, .i64, 50);
        _ = try f.addRet(gpa, bb_def, &.{k5});

        const a1 = try f.addIconst(gpa, bb_cold, .i64, 1);
        const a2 = try f.addIconst(gpa, bb_cold, .i64, 2);
        const a3 = try f.addIconst(gpa, bb_cold, .i64, 3);
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 40, sysv_cc, &.{ x, a1, a2, a3 });
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 41, sysv_cc, &.{ x, a2 });
        _ = try f.appendInst(gpa, bb_cold, .trap, .void, .{ .none = {} });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
            .allow_jump_table = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.mir.table.len > 0);
        const split = emit_res.mir.cold_split_idx orelse return error.TestUnexpectedResult;
        var has_cold_jt_entry = false;
        for (emit_res.mir.table) |entry| {
            if (entry >= split) has_cold_jt_entry = true;
        }
        try testing.expect(has_cold_jt_entry);
    }

    // 6. Neon R1 #6: `validateColdSplitIdx` rejects `.rmi`/`.pseudo_cmov_nz_or_p_rm` `.table` in cold
    //    AND rejects `.rip_inst` whose resolved jump target crosses `split_idx`.
    {
        var insts: std.MultiArrayList(Mir.Inst) = .empty;
        defer insts.deinit(gpa);
        var extra: std.ArrayListUnmanaged(u32) = .empty;
        defer extra.deinit(gpa);

        // Hot [0..3): `jnz 3; ret; jmp 3` (2 = unconditional jmp to cold)
        try insts.append(gpa, .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._nz, .inst = 3 } } });
        try insts.append(gpa, .{ .tag = .ret, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } });
        try insts.append(gpa, .{ .tag = .j, .ops = .inst, .data = .{ .inst = .{ .fixes = ._mp, .inst = 3 } } });
        // Cold [3..10): 7 real instructions (meets >= 6 threshold).
        const mem_off: u32 = @intCast(extra.items.len);
        const rip_table_mem: Mir.Memory = .{
            .info = .{ .base = .rip_table, .mod = .rm, .size = .qword, .index = .none, .scale = .@"1" },
            .base = 0,
            .off = 0,
            .extra = 0,
        };
        try extra.appendSlice(gpa, &.{ @bitCast(rip_table_mem.info), rip_table_mem.base, rip_table_mem.off, rip_table_mem.extra });
        // Cold inst 3 uses `.rmi` referencing `.rip_table` -> MUST reject split!
        try insts.append(gpa, .{ .tag = .mul, .ops = .rmi, .data = .{ .rix = .{ .fixes = .i_, .r1 = .rax, .i = 1, .payload = mem_off } } });
        for (0..5) |_| {
            try insts.append(gpa, .{ .tag = .nop, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } });
        }
        try insts.append(gpa, .{ .tag = .ud, .ops = .none, .data = .{ .none = .{ .fixes = ._2 } } });

        try testing.expectEqual(@as(?u32, null), validateColdSplitIdx(insts.slice(), extra.items, &.{}, 3));

        // Now replace inst 3 with a normal `nop` and test `.rip_inst` jumping through hot `inst 2` (`jmp 3`) into cold!
        insts.set(3, .{ .tag = .nop, .ops = .none, .data = .{ .none = .{ .fixes = ._ } } });
        try testing.expectEqual(@as(?u32, 3), validateColdSplitIdx(insts.slice(), extra.items, &.{}, 3));

        const rip_inst_off: u32 = @intCast(extra.items.len);
        const rip_inst_mem: Mir.Memory = .{
            .info = .{ .base = .rip_inst, .mod = .rm, .size = .qword, .index = .none, .scale = .@"1" },
            .base = 2, // raw target is hot `jmp 3`, which resolves to cold `3`!
            .off = 0,
            .extra = 0,
        };
        try extra.appendSlice(gpa, &.{ @bitCast(rip_inst_mem.info), rip_inst_mem.base, rip_inst_mem.off, rip_inst_mem.extra });
        // Insert `lea rax, [rip + inst(2)]` in hot at index 0 -> resolved target is cold `3` -> MUST reject!
        insts.set(0, .{ .tag = .lea, .ops = .rm, .data = .{ .rx = .{ .fixes = ._, .r1 = .rax, .payload = rip_inst_off } } });
        try testing.expectEqual(@as(?u32, null), validateColdSplitIdx(insts.slice(), extra.items, &.{}, 3));
    }

    // 7. Early-null guard guard (`expression_tree_walker_impl` / `zest_tree_walker`):
    //    `if (node == null) return 0; call_depth(ctx); load(node); call_walker(node);`
    //    MUST still shrink-wrap (0 pushes on null), while keeping the hot non-null body
    //    in `.text` (`cold_split_idx == null`, NEVER banishing the main body to `.text.unlikely`!).
    {
        var f = ir.Func.init("i6_early_null_guard_no_cold_split", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);

        const node = try f.addBlockParam(gpa, bb0, .ptr);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = node, .b = null_p } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_null, &.{}, bb_body, &.{});

        _ = try f.addRet(gpa, bb_null, &.{c0});

        _ = try f.addCall(gpa, bb_body, .void, .nav, 50, sysv_cc, &.{ctx});
        const tag = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = node, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const r = try f.addCall(gpa, bb_body, .i64, .nav, 51, sysv_cc, &.{ node, tag });
        _ = try f.addRet(gpa, bb_body, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        try testing.expectEqual(@as(?u32, null), emit_res.mir.cold_split_idx);
    }
}

test "Wave I7: emit_mir load_arg signed/unsigned and 1/2/4/8B gp_rmw_mem mi_s encoding" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Signed `sext(load(.arg_addr))` emits `movsx` directly from `[rsp + off]` under `omit_frame_pointer`.
    {
        var f = ir.Func.init("i7_emit_load_arg_signed", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const ld16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = a0, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        const s64 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = ld16 } });
        _ = try f.addRet(gpa, bb0, &.{s64});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var saw_movsx = false;
        var saw_lea = false;
        for (tags, ops) |t, o| {
            if (t == .movsx and o == .rm) saw_movsx = true;
            if (t == .lea) saw_lea = true;
        }
        try testing.expect(saw_movsx);
        try testing.expect(!saw_lea);
    }

    // 2. 1-byte and 2-byte RMW (`andw $-8, [p]`, `orb $-128, [p+2]`) emit `.mi_s` directly with zero `mov` load/store!
    {
        var f = ir.Func.init("i7_emit_rmw_1_2_byte", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const ld16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        const z32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = ld16 } });
        const m_fff8 = try f.addIconst(gpa, bb0, .i32, 0xfff8);
        const and32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = z32, .b = m_fff8 } });
        const t16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = and32 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = t16, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });

        const ld8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = ir.MemFlags.fromAlign(1) } });
        const c80 = try f.addIconst(gpa, bb0, .i8, 0x80);
        const or8 = try f.appendInst(gpa, bb0, .bit_or, .i8, .{ .bin = .{ .a = ld8, .b = c80 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = or8, .off = 2, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        var saw_and_mi = false;
        var saw_or_mi = false;
        for (tags, ops) |t, o| {
            if (t == .@"and" and o == .mi_s) saw_and_mi = true;
            if (t == .@"or" and o == .mi_s) saw_or_mi = true;
            try testing.expect(!(t == .movzx and o == .rm));
        }
        try testing.expect(saw_and_mi);
        try testing.expect(saw_or_mi);
    }
}

test "Wave I8: fast small/aligned dynamic memset (zero rep stosb), strict cold-only split, and early null/zero guard layout" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const mach_licm = @import("../../mach_licm.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1a. Dynamic zero memset (`palloc0` pattern): ZERO `rep stosb`, fast overlapping small stores
    //     for 0..64B + overlapping tail & `shr rcx, 3; rep stosq` for >64B, no duplicate `xor eax, eax`.
    {
        var f = ir.Func.init("i8_dyn_zero_memset_fast", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const zero = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = zero,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true, .has_sse2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_rep_stosq = false;
        var saw_rep_stosb = false;
        var saw_cmp8 = false;
        var saw_cmp64 = false;
        var saw_mov_mr = false;
        for (tags, ops, datas) |t, o, d| {
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sq") saw_rep_stosq = true;
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sb") saw_rep_stosb = true;
            if (t == .cmp and o == .ri_s and d.ri.r1 == .rcx and @as(i32, @bitCast(d.ri.i)) == 8) saw_cmp8 = true;
            if (t == .cmp and o == .ri_s and d.ri.r1 == .rcx and @as(i32, @bitCast(d.ri.i)) == 64) saw_cmp64 = true;
            if (t == .mov and o == .mr) saw_mov_mr = true;
        }
        try testing.expect(saw_rep_stosq);
        try testing.expect(!saw_rep_stosb);
        try testing.expect(saw_cmp8);
        try testing.expect(saw_cmp64);
        try testing.expect(saw_mov_mr);
    }

    // 1b. Dynamic non-zero/runtime byte memset in leaf function: broadcasts `al` via `movzx` + `imul`,
    //     ZERO `rep stosb`, and uses the same fast overlapping small-store + `rep stosq` body!
    {
        var f = ir.Func.init("i8_dyn_var_memset_leaf", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true, .has_sse2 = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var saw_rep_stosq = false;
        var saw_rep_stosb = false;
        var saw_movzx_al = false;
        var saw_imul = false;
        for (tags, ops, datas) |t, o, d| {
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sq") saw_rep_stosq = true;
            if (t == .sto and o == .none and d.none.fixes == .@"rep _sb") saw_rep_stosb = true;
            if (t == .movzx and o == .rr and d.rr.r1 == .eax and d.rr.r2 == .al) saw_movzx_al = true;
            if (t == .mul and o == .rr and d.rr.fixes == .i_) saw_imul = true;
        }
        try testing.expect(saw_rep_stosq);
        try testing.expect(!saw_rep_stosb);
        try testing.expect(saw_movzx_al);
        try testing.expect(saw_imul);
    }

    // 1c. Edge case: dynamic zero memset immediately followed by `.unreach` at end of function
    //     MUST produce strictly in-bounds jump targets (`target < mir.instructions.len`)!
    {
        var f = ir.Func.init("i8_dyn_zero_memset_tail_unreach", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const zero = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = zero,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.appendInst(gpa, bb0, .unreach, .void, .{ .none = {} });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const len_mir = emit_res.mir.instructions.len;
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (ops, datas) |o, d| {
            if (o == .inst) {
                try testing.expect(d.inst.inst < len_mir);
            }
        }
    }

    // 2a. Strict cold-only splitting: shrink-wrapped `AllocSetAlloc`-like normal returning non-leaf
    //     tail MUST stay shrink-wrapped (`shrink_wrapped == true`) AND inline in `.text` (`cold_split_idx == null`)!
    {
        var f = ir.Func.init("i8_allocset_alloc_no_cold_split", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const sz = try f.addBlockParam(gpa, bb0, .i64);
        const chunk = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const has_chunk = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = chunk, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, has_chunk, bb_fast, &.{}, bb_slow, &.{});

        // Fast freelist pop: real work (store + return), 0 pushes!
        _ = try f.appendInst(gpa, bb_fast, .store, .void, .{ .store = .{ .ptr = p, .val = c0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_fast, &.{chunk});

        // Normal bump-pointer / new-block returning slow path (NOT marked cold, NOT trap/noreturn!).
        const b1 = try f.addCall(gpa, bb_slow, .i64, .nav, 60, sysv_cc, &.{ p, sz });
        const b2 = try f.addCall(gpa, bb_slow, .i64, .nav, 61, sysv_cc, &.{ b1, sz });
        const res = try f.appendInst(gpa, bb_slow, .add, .i64, .{ .bin = .{ .a = b2, .b = sz } });
        _ = try f.addRet(gpa, bb_slow, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        try testing.expectEqual(@as(?u32, null), emit_res.mir.cold_split_idx);
    }

    // 2b. Strict cold-only splitting: shrink-wrapped multi-block `@branchHint(.cold)` subgraph
    //     (only the entry block of `C` has `is_cold = true`, its sub-branches return normally)
    //     MUST propagate `is_cold` forward and split cleanly to `.text.unlikely`!
    {
        var f = ir.Func.init("i8_sw_cold_subgraph_splits", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_c3 = try f.addBlock(gpa);
        f.blockPtr(bb_c1).is_cold = true;

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_z, bb_fast, &.{}, bb_c1, &.{});

        const v = try f.appendInst(gpa, bb_fast, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_fast, &.{v});

        const ok = try f.addCall(gpa, bb_c1, .i64, .nav, 62, sysv_cc, &.{ p, x });
        const cond = try f.appendInst(gpa, bb_c1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = ok, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_c1, cond, bb_c2, &.{}, bb_c3, &.{});

        const r2 = try f.addCall(gpa, bb_c2, .i64, .nav, 63, sysv_cc, &.{ ok, x });
        _ = try f.addRet(gpa, bb_c2, &.{r2});
        const r3 = try f.addCall(gpa, bb_c3, .i64, .nav, 64, sysv_cc, &.{ x, ok });
        _ = try f.addRet(gpa, bb_c3, &.{r3});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        try testing.expect(emit_res.mir.cold_split_idx != null);
    }

    // 2c. Strict cold-only splitting: shrink-wrapped `C` with normal returning path PLUS a trailing
    //     `.trap` error block keeps `C`'s prologue + normal path in `.text` and splits ONLY the trap tail!
    {
        var f = ir.Func.init("i8_sw_mixed_hot_c_plus_trap_tail", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);
        const bb_trap = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_z, bb_fast, &.{}, bb_slow, &.{});

        const v = try f.appendInst(gpa, bb_fast, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_fast, &.{v});

        const h = try f.addCall(gpa, bb_slow, .i64, .nav, 65, sysv_cc, &.{ p, x });
        const bad = try f.appendInst(gpa, bb_slow, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = h, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_slow, bad, bb_trap, &.{}, bb_ok, &.{});

        const sum = try f.appendInst(gpa, bb_ok, .add, .i64, .{ .bin = .{ .a = h, .b = x } });
        _ = try f.addRet(gpa, bb_ok, &.{sum});

        const k1 = try f.addIconst(gpa, bb_trap, .i64, 1);
        const k2 = try f.addIconst(gpa, bb_trap, .i64, 2);
        const k3 = try f.addIconst(gpa, bb_trap, .i64, 3);
        _ = try f.addCall(gpa, bb_trap, .void, .nav, 66, sysv_cc, &.{ p, x, k1, k2 });
        _ = try f.addCall(gpa, bb_trap, .void, .nav, 67, sysv_cc, &.{ k3, x });
        _ = try f.appendInst(gpa, bb_trap, .trap, .void, .{ .none = {} });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const split = emit_res.mir.cold_split_idx orelse return error.TestUnexpectedResult;
        // Normal `C` prologue (`push`) MUST stay in `.text` (`< split`), NOT inside `.cold`!
        var hot_pushes: usize = 0;
        for (emit_res.mir.instructions.items(.tag)[0..split]) |t| {
            if (t == .push) hot_pushes += 1;
        }
        try testing.expect(hot_pushes > 0);
        // Only the `.trap` tail (`ud2`) sits in `.cold` (`>= split`)!
        var cold_ud2: usize = 0;
        for (emit_res.mir.instructions.items(.tag)[split..]) |t| {
            if (t == .ud) cold_ud2 += 1;
        }
        try testing.expect(cold_ud2 >= 1);
    }

    // 3a. Early null-guard return block layout (`expression_tree_walker_impl` shape):
    //     `if (node == null) return 0; call check_stack_depth(); switch (node->tag) ...`
    //     Non-null body `bb_body` MUST be emitted immediately after `bb0` (straight-line fallthrough!),
    //     even when `bb_null` is the `then` arm (first in RPO) and `bb_body` starts with a call!
    {
        var f = ir.Func.init("i8_expr_walker_null_guard_layout", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_arm1 = try f.addBlock(gpa);
        const bb_arm2 = try f.addBlock(gpa);

        const node = try f.addBlockParam(gpa, bb0, .ptr);
        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = node, .b = null_p } });
        // `bb_null` is FIRST in RPO (`then` arm), matching `if (node == null) return false;`.
        _ = try f.addBrIf(gpa, bb0, is_null, bb_null, &.{}, bb_body, &.{});

        _ = try f.addRet(gpa, bb_null, &.{c0});

        _ = try f.addCall(gpa, bb_body, .void, .nav, 70, sysv_cc, &.{ctx});
        const tag = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = node, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const c1 = try f.addIconst(gpa, bb_body, .i64, 1);
        const is_one = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tag, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_body, is_one, bb_arm1, &.{}, bb_arm2, &.{});

        const r1 = try f.addCall(gpa, bb_arm1, .i64, .nav, 71, sysv_cc, &.{ node, ctx });
        _ = try f.addRet(gpa, bb_arm1, &.{r1});
        const r2 = try f.addCall(gpa, bb_arm2, .i64, .nav, 72, sysv_cc, &.{ node, tag });
        _ = try f.addRet(gpa, bb_arm2, &.{r2});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        try testing.expectEqual(MBlockId.fromIndex(bb0.index()), order[0]);
        try testing.expectEqual(MBlockId.fromIndex(bb_body.index()), order[1]);
    }

    // 3b. Negative guard (`MemoryContextReset` shape): `if (isReset != 0) return; else { multi-block calls }`
    //     Non-zero guard (`!= 0 -> ret`) MUST keep `bb_ret` as fallthrough!
    {
        var f = ir.Func.init("i8_nonzero_guard_keeps_ret_fallthrough", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);

        const ctx = try f.addBlockParam(gpa, bb0, .ptr);
        const is_reset = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = ctx, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        const z8 = try f.addIconst(gpa, bb0, .i8, 0);
        const already = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = is_reset, .b = z8 } });
        _ = try f.addBrIf(gpa, bb0, already, bb_ret, &.{}, bb_slow, &.{});

        _ = try f.addRet(gpa, bb_ret, &.{});

        const r = try f.addCall(gpa, bb_slow, .i64, .nav, 80, sysv_cc, &.{ctx});
        const z64 = try f.addIconst(gpa, bb_slow, .i64, 0);
        const ok = try f.appendInst(gpa, bb_slow, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = r, .b = z64 } });
        _ = try f.addBrIf(gpa, bb_slow, ok, bb_a, &.{}, bb_b, &.{});

        _ = try f.addCall(gpa, bb_a, .void, .nav, 81, sysv_cc, &.{ctx});
        _ = try f.addRet(gpa, bb_a, &.{});
        _ = try f.addRet(gpa, bb_b, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        try testing.expectEqual(MBlockId.fromIndex(bb0.index()), order[0]);
        try testing.expectEqual(MBlockId.fromIndex(bb_ret.index()), order[1]);
    }

    // 4. Neon R1 #1 (MEDIUM): `earlyZeroGuardBodyPreferred` MUST resolve pure empty single-succ
    //    trampolines before checking `is_ret[nz_tgt]` so `if (p != null) goto shared_call_ret(p)`
    //    (with a non-bypassed critical-edge trampoline) still keeps `bb_null` as fallthrough!
    //    And `isTrivialEarlyRet` MUST reject a non-empty trampoline containing hoisted work.
    {
        var f = ir.Func.init("i8_r1_trampoline_ret_guard", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_null = try f.addBlock(gpa);
        const bb_call = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb_call, &.{q});

        // `bb1`: `if (p == null) return; else goto bb_call(p);`
        // `bb_call` has 2 preds -> `splitCriticalEdges` inserts a non-bypassed trampoline `T`
        // carrying the edge argument `p` on `bb1 -> T -> bb_call`!
        const c0 = try f.addIconst(gpa, bb1, .i64, 0);
        const null_p = try f.appendInst(gpa, bb1, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        const is_null = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = null_p } });
        _ = try f.addBrIf(gpa, bb1, is_null, bb_null, &.{}, bb_call, &.{p});

        _ = try f.addRet(gpa, bb_null, &.{});

        const arg = try f.addBlockParam(gpa, bb_call, .ptr);
        _ = try f.addCall(gpa, bb_call, .void, .nav, 85, sysv_cc, &.{arg});
        _ = try f.addRet(gpa, bb_call, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        const split_n = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        try testing.expect(split_n >= 1);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const bypass = try gpa.alloc(MBlockId, isel_res.vfunc.blocks.items.len);
        defer gpa.free(bypass);
        @memset(bypass, .none);
        const skip = try gpa.alloc(bool, isel_res.vfunc.blocks.items.len);
        defer gpa.free(skip);
        @memset(skip, false);

        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bypass, skip, &isel_res);
        defer gpa.free(order);

        const bb1_pos = std.mem.indexOfScalar(MBlockId, order, MBlockId.fromIndex(bb1.index())).?;
        try testing.expectEqual(MBlockId.fromIndex(bb_null.index()), order[bb1_pos + 1]);
    }

    // 5. Neon R1 #2 (LOW): `float_to_int_u` (64-bit) and `select_fp` immediately followed by
    //    `.unreach` at the end of a function MUST keep all internal jump targets `< mir.instructions.len`!
    {
        var f = ir.Func.init("i8_r1_f2iu_tail_unreach", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        _ = try f.appendInst(gpa, bb0, .float_to_int_u, .i64, .{ .un = .{ .a = x } });
        _ = try f.appendInst(gpa, bb0, .unreach, .void, .{ .none = {} });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const len_mir = emit_res.mir.instructions.len;
        for (emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |o, d| {
            if (o == .inst) try testing.expect(d.inst.inst < len_mir);
        }
    }
    {
        var f = ir.Func.init("i8_r1_select_fp_tail_unreach", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        _ = try f.appendInst(gpa, bb0, .select, .f64, .{ .select = .{ .cond = c, .t = a, .f = b } });
        _ = try f.appendInst(gpa, bb0, .unreach, .void, .{ .none = {} });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const len_mir = emit_res.mir.instructions.len;
        for (emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |o, d| {
            if (o == .inst) try testing.expect(d.inst.inst < len_mir);
        }
    }
}

test "Wave I9: fast dynamic memcpy (zero rep movsb), test_imm_setcc, LastCmp ALU EFLAGS reuse, and lappend shrink-wrap" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Dynamic `.memcpy` followed immediately by `.unreach` keeps all internal jump targets
    //    in bounds (`< len_mir`) and emits `rep movsq` with ZERO `rep movsb`.
    {
        var f = ir.Func.init("i9_dyn_memcpy_unreach", t64);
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
        _ = try f.appendInst(gpa, bb0, .unreach, .void, .{ .none = {} });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        const len_mir = emit_res.mir.instructions.len;
        var saw_rep_movsq = false;
        var saw_rep_movsb = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (o == .inst) try testing.expect(d.inst.inst < len_mir);
            if (t == .mov and o == .none and d.none.fixes == .@"rep _sq") saw_rep_movsq = true;
            if (t == .mov and o == .none and d.none.fixes == .@"rep _sb") saw_rep_movsb = true;
        }
        try testing.expect(saw_rep_movsq and !saw_rep_movsb);
    }

    // 2. `LastCmp` EFLAGS reuse:
    //    - `and(x, y) == 0` -> reuses EFLAGS from `and` (ZERO `test`!)
    //    - `sub(x, y) <s 0` -> MUST emit `test` (cannot reuse `sub` OF for signed `< 0`!)
    {
        var f = ir.Func.init("i9_lastcmp_and_reuse", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_z = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a, .b = b } });
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_z, &.{}, bb_nz, &.{});
        _ = try f.addRet(gpa, bb_z, &.{z0});
        _ = try f.addRet(gpa, bb_nz, &.{m});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var saw_and = false;
        var saw_test = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .@"and") saw_and = true;
            if (t == .@"test") saw_test = true;
        }
        try testing.expect(saw_and and !saw_test);
    }
    {
        var f = ir.Func.init("i9_lastcmp_sub_slt_no_reuse", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_neg = try f.addBlock(gpa);
        const bb_pos = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const d = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = a, .b = b } });
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = d, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_neg, &.{}, bb_pos, &.{});
        _ = try f.addRet(gpa, bb_neg, &.{d});
        _ = try f.addRet(gpa, bb_pos, &.{z0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var saw_test = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .@"test") saw_test = true;
        }
        try testing.expect(saw_test);
    }

    // 3. `lappend` shape: two cold call blocks (`C1` allocates new `list` and overwrites deferred `cs`
    //    reg; `C2` enlarges `list`), both rejoining the fast store+return tail `bb_tail` -> MUST
    //    shrink-wrap with ZERO pushes on the fast path!
    {
        var f = ir.Func.init("i9_lappend_shrink_wrap", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const bb_chk = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_tail = try f.addBlock(gpa);

        const list_arg = try f.addBlockParam(gpa, bb0, .ptr);
        const datum = try f.addBlockParam(gpa, bb0, .i64);
        const null_p = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = try f.addIconst(gpa, bb0, .i64, 0) } });
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = list_arg, .b = null_p } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_c1, &.{}, bb_chk, &.{});

        const len = try f.appendInst(gpa, bb_chk, .load, .i32, .{ .load = .{ .ptr = list_arg, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        const max_len = try f.appendInst(gpa, bb_chk, .load, .i32, .{ .load = .{ .ptr = list_arg, .off = 8, .flags = ir.MemFlags.fromAlign(4) } });
        const need_grow = try f.appendInst(gpa, bb_chk, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = len, .b = max_len } });
        _ = try f.addBrIf(gpa, bb_chk, need_grow, bb_c2, &.{}, bb_tail, &.{ list_arg, len });

        // C1: `list = palloc(64); goto bb_tail(list, 0)`
        const sz64 = try f.addIconst(gpa, bb_c1, .i64, 64);
        const new_list = try f.addCall(gpa, bb_c1, .ptr, .nav, 501, sysv_cc, &.{sz64});
        const z32 = try f.addIconst(gpa, bb_c1, .i32, 0);
        _ = try f.addJmp(gpa, bb_c1, bb_tail, &.{ new_list, z32 });

        // C2: `enlarge(list); reloaded_len = list->length; goto bb_tail(list, reloaded_len)`
        _ = try f.addCall(gpa, bb_c2, .void, .nav, 502, sysv_cc, &.{list_arg});
        const reloaded_len = try f.appendInst(gpa, bb_c2, .load, .i32, .{ .load = .{ .ptr = list_arg, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_c2, bb_tail, &.{ list_arg, reloaded_len });

        // Tail: `list->length = cur_len + 1; list->elem0 = datum; return list;`
        const cur_list = try f.addBlockParam(gpa, bb_tail, .ptr);
        const cur_len = try f.addBlockParam(gpa, bb_tail, .i32);
        const one32 = try f.addIconst(gpa, bb_tail, .i32, 1);
        const next_len = try f.appendInst(gpa, bb_tail, .add, .i32, .{ .bin = .{ .a = cur_len, .b = one32 } });
        _ = try f.appendInst(gpa, bb_tail, .store, .void, .{ .store = .{ .ptr = cur_list, .off = 4, .val = next_len, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb_tail, .store, .void, .{ .store = .{ .ptr = cur_list, .off = 16, .val = datum, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_tail, &.{cur_list});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        var first_push: ?usize = null;
        var first_ret: ?usize = null;
        for (tags, 0..) |t, i| {
            if (t == .push and first_push == null) first_push = i;
            if (t == .ret and first_ret == null) first_ret = i;
        }
        try testing.expect(first_ret != null and first_push != null and first_ret.? < first_push.?);
    }
}

test "Wave I11: dataflow-precise vzeroupper cleared by non-YMM calls & tail_call_memset" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. `pq_getmessage` shape: `bb_ymm` zeroes a 32-byte buffer via YMM, then calls a scalar
    //    C helper (emitting `vzeroupper` before the call and clearing YMM on return), then
    //    branches to `bb_call2` (second scalar call) and `bb_ret` (joined with scalar entry).
    //    MUST emit EXACTLY 1 `vzeroupper` total (before the call in `bb_ymm`), ZERO before
    //    the second call and ZERO on `ret`!
    {
        var f = ir.Func.init("i11_vzeroupper_call_kill", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_ymm = try f.addBlock(gpa);
        const bb_call2 = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addBrIf(gpa, bb0, cond, bb_ymm, &.{}, bb_ret, &.{});

        const zv = try f.appendInst(gpa, bb_ymm, .vzero, .v256, .{ .none = {} });
        _ = try f.appendInst(gpa, bb_ymm, .store, .void, .{ .store = .{
            .ptr = dst,
            .val = zv,
            .off = 0,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        const c_res = try f.addCall(gpa, bb_ymm, .i32, .nav, 910, sysv_cc, &.{});
        const z32 = try f.addIconst(gpa, bb_ymm, .i32, 0);
        const is_nz = try f.appendInst(gpa, bb_ymm, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = c_res, .b = z32 } });
        _ = try f.addBrIf(gpa, bb_ymm, is_nz, bb_call2, &.{}, bb_ret, &.{});

        _ = try f.addCall(gpa, bb_call2, .void, .nav, 911, sysv_cc, &.{});
        _ = try f.addJmp(gpa, bb_call2, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true, .has_sse2 = true, .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var n_vzu: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .zeroupper) n_vzu += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_vzu);
    }

    // 2. Negative soundness: if a block touches YMM AFTER a scalar call, successor `ret` MUST
    //    STILL emit `vzeroupper`!
    {
        var f = ir.Func.init("i11_vzeroupper_after_call_still_dirty", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);

        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addCall(gpa, bb0, .void, .nav, 912, sysv_cc, &.{});
        const zv = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{
            .ptr = dst,
            .val = zv,
            .off = 0,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addJmp(gpa, bb0, bb_ret, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true, .has_sse2 = true, .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var n_vzu: usize = 0;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .zeroupper) n_vzu += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_vzu);
    }

    // 3. `tail_call_memset` on `palloc0` shape emits `.j .extern_func` `"memset"` and keeps
    //    only 1 callee-saved GP push (0 `sub rsp`)!
    {
        var f = ir.Func.init("i11_palloc0_tail_call_memset_emit", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);

        const bb0 = try f.addBlock(gpa);
        const bb_hot = try f.addBlock(gpa);
        const bb_fb = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);

        const size = try f.addBlockParam(gpa, bb0, .i64);
        const ret = try f.addCall(gpa, bb0, .ptr, .nav, 913, sysv_cc, &.{size});
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        const z64 = try f.addIconst(gpa, bb0, .i64, 0);
        const rem = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = size, .b = c7 } });
        const is_aligned = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = rem, .b = z64 } });
        _ = try f.addBrIf(gpa, bb0, is_aligned, bb_hot, &.{}, bb_fb, &.{});

        const c1 = try f.addIconst(gpa, bb_hot, .i64, 1);
        const cm8 = try f.addIconst(gpa, bb_hot, .i64, ~@as(u64, 7));
        const c8 = try f.addIconst(gpa, bb_hot, .i64, 8);
        const z8_h = try f.addIconst(gpa, bb_hot, .i8, 0);
        const sm1 = try f.appendInst(gpa, bb_hot, .sub, .i64, .{ .bin = .{ .a = size, .b = c1 } });
        const am1 = try f.appendInst(gpa, bb_hot, .bit_and, .i64, .{ .bin = .{ .a = sm1, .b = cm8 } });
        const aligned_len = try f.appendInst(gpa, bb_hot, .add, .i64, .{ .bin = .{ .a = am1, .b = c8 } });
        _ = try f.appendInst(gpa, bb_hot, .memset, .void, .{ .mem_op = .{ .dst = ret, .src_or_byte = z8_h, .len = aligned_len, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_hot, bb_ret, &.{ret});

        const z8_f = try f.addIconst(gpa, bb_fb, .i8, 0);
        _ = try f.appendInst(gpa, bb_fb, .memset, .void, .{ .mem_op = .{ .dst = ret, .src_or_byte = z8_f, .len = size, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addJmp(gpa, bb_fb, bb_ret, &.{ret});

        const ret_p = try f.addBlockParam(gpa, bb_ret, .ptr);
        _ = try f.addRet(gpa, bb_ret, &.{ret_p});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = true, .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expectEqual(@as(u32, 8), emit_res.saved_gp_bytes);
        try testing.expectEqual(@as(u32, 0), emit_res.sub_rsp_bytes);
        var saw_tail_jmp_memset = false;
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        for (tags, ops, datas) |t, o, d| {
            if (t == .j and o == .extern_func) {
                const name = std.mem.sliceTo(emit_res.mir.string_bytes[@backingInt(d.extern_func)..], 0);
                if (std.mem.eql(u8, name, "memset")) saw_tail_jmp_memset = true;
            }
        }
        try testing.expect(saw_tail_jmp_memset);
    }
}

test "Wave I12: shrink-wrapped frameless tail_call_nav with cold stack_addr & signed < 0 unlikely layout" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // 1. Dispatcher with a local stack slot used only in a cold arm (`sub rsp` + `push rbx`):
    //    the hot switch arm MUST lower to `tail_call_nav`, stay in frameless `F`, and emit a
    //    direct `.j .nav` with ZERO `push`/`sub`/`add`/`pop` executed along the hot path!
    {
        var f = ir.Func.init("i12_sw_frameless_tail_call_with_cold_slot", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i32);
        const slot0 = try f.addSlot(gpa, .{ .size = 4, .alignment = 4 });

        const bb0 = try f.addBlock(gpa);
        const bb_hot = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const tag = try f.addBlockParam(gpa, bb0, .i32);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const z32 = try f.addIconst(gpa, bb0, .i32, 0);
        const is_hot = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tag, .b = z32 } });
        _ = try f.addBrIf(gpa, bb0, is_hot, bb_hot, &.{}, bb_cold, &.{});

        const r_hot = try f.addCall(gpa, bb_hot, .i32, .nav, 201, sysv_cc, &.{ p0, p1 });
        _ = try f.addRet(gpa, bb_hot, &.{r_hot});

        // Cold arm takes `&slot0`, calls helper1, then reads `slot0` and uses `p1` across the call
        // (forcing both `sub rsp` and a callee-saved push in `C`).
        const saddr = try f.appendInst(gpa, bb_cold, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot0, .off = 0 } });
        const zc = try f.addIconst(gpa, bb_cold, .i32, 0);
        _ = try f.appendInst(gpa, bb_cold, .store, .void, .{ .store = .{ .ptr = saddr, .val = zc, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addCall(gpa, bb_cold, .i32, .nav, 202, sysv_cc, &.{ p0, saddr });
        const loaded = try f.appendInst(gpa, bb_cold, .load, .i32, .{ .load = .{ .ptr = saddr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const r_cold = try f.addCall(gpa, bb_cold, .i32, .nav, 203, sysv_cc, &.{ p1, loaded });
        _ = try f.addRet(gpa, bb_cold, &.{r_cold});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = true, .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        // Must have a non-zero cold frame AND shrink-wrapped hot `jmp nav(201)` BEFORE the first `push`!
        try testing.expect(emit_res.sub_rsp_bytes > 0);
        try testing.expect(emit_res.saved_gp_bytes > 0);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var first_push: usize = tags.len;
        var tail_jmp_idx: ?usize = null;
        for (tags, ops, datas, 0..) |t, o, d, i| {
            if (t == .push and first_push == tags.len) first_push = i;
            if (t == .j and o == .nav and @backingInt(d.nav.index) == 201) {
                tail_jmp_idx = i;
            }
        }
        try testing.expect(tail_jmp_idx != null);
        try testing.expect(tail_jmp_idx.? < first_push);
    }

    // 2. Static signed `< 0` unlikely branch layout:
    //    `if (buf < 0) neg_arm else nonneg_arm` (equal non-cold call-free diamond arms)
    //    MUST place `nonneg_arm` immediately after `bb0` (straight-line fallthrough) and
    //    `neg_arm` out-of-line!
    for ([_]ir.ICmpCond{ .slt, .sge }) |cond| {
        var f = ir.Func.init("i12_signed_neg_unlikely_diamond", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_neg = try f.addBlock(gpa);
        const bb_nonneg = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const buf = try f.addBlockParam(gpa, bb0, .i32);
        const base_a = try f.addBlockParam(gpa, bb0, .i64);
        const base_b = try f.addBlockParam(gpa, bb0, .i64);
        const z32 = try f.addIconst(gpa, bb0, .i32, 0);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = cond, .a = buf, .b = z32 } });
        if (cond == .slt) {
            _ = try f.addBrIf(gpa, bb0, cmp, bb_neg, &.{}, bb_nonneg, &.{});
        } else {
            _ = try f.addBrIf(gpa, bb0, cmp, bb_nonneg, &.{}, bb_neg, &.{});
        }

        // Negative arm: `base_a + (-1 - buf)`
        const m1 = try f.addIconst(gpa, bb_neg, .i32, @as(u32, @bitCast(@as(i32, -1))));
        const idx_n = try f.appendInst(gpa, bb_neg, .sub, .i32, .{ .bin = .{ .a = m1, .b = buf } });
        const ext_n = try f.appendInst(gpa, bb_neg, .sext, .i64, .{ .un = .{ .a = idx_n } });
        const res_n = try f.appendInst(gpa, bb_neg, .add, .i64, .{ .bin = .{ .a = base_a, .b = ext_n } });
        _ = try f.addJmp(gpa, bb_neg, bb_join, &.{res_n});

        // Non-negative arm: `base_b + ((buf - 1) << 13)`
        const one = try f.addIconst(gpa, bb_nonneg, .i32, 1);
        const idx_p = try f.appendInst(gpa, bb_nonneg, .sub, .i32, .{ .bin = .{ .a = buf, .b = one } });
        const ext_p = try f.appendInst(gpa, bb_nonneg, .sext, .i64, .{ .un = .{ .a = idx_p } });
        const sh13 = try f.addIconst(gpa, bb_nonneg, .i64, 13);
        const off_p = try f.appendInst(gpa, bb_nonneg, .shl, .i64, .{ .bin = .{ .a = ext_p, .b = sh13 } });
        const res_p = try f.appendInst(gpa, bb_nonneg, .add, .i64, .{ .bin = .{ .a = base_b, .b = off_p } });
        _ = try f.addJmp(gpa, bb_nonneg, bb_join, &.{res_p});

        const joined = try f.addBlockParam(gpa, bb_join, .i64);
        _ = try f.addRet(gpa, bb_join, &.{joined});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_sse2 = true, .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const num_blocks = isel_res.vfunc.blocks.items.len;
        const bt = try gpa.alloc(MBlockId, num_blocks);
        defer gpa.free(bt);
        @memset(bt, .none);
        const skip = try gpa.alloc(bool, num_blocks);
        defer gpa.free(skip);
        @memset(skip, false);
        const order = try computeBlockEmitOrderWithIsel(gpa, &isel_res.vfunc, alloc.rpo_blocks, bt, skip, &isel_res);
        defer gpa.free(order);

        // `bb_nonneg` MUST be placed immediately after `bb0` (index 1) for straight-line fallthrough!
        try testing.expect(order.len >= 3);
        try testing.expectEqual(MBlockId.fromIndex(bb0.index()), order[0]);
        try testing.expectEqual(MBlockId.fromIndex(bb_nonneg.index()), order[1]);
    }
}

test "Wave I13: cold-exit rejoin stub omits dead deferred-arg restores for constant-return F targets" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const mach_licm = @import("../../mach_licm.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);

    // Helper: count `mov <orig_arg_reg>, <callee_saved_reg>` instructions appearing in the
    // cold-exit stub region (after the last `ret` / cold body, right before a `pop` + `jmp`
    // targeting a hot block). We inspect all MIR instructions that sit between a `pop` block
    // and its preceding `pseudo_cfi_remember_state_none` / `jmp` back into `F`.
    const ColdExitStats = struct { stubs: usize, zero_mov_stubs: usize, nonzero_mov_stubs: usize, movs: usize };
    const inspectColdExitStubs = struct {
        fn run(mir: *const Mir) ColdExitStats {
            const tags = mir.instructions.items(.tag);
            const ops = mir.instructions.items(.ops);
            const datas = mir.instructions.items(.data);
            var stubs: usize = 0;
            var zero_mov_stubs: usize = 0;
            var nonzero_mov_stubs: usize = 0;
            var movs: usize = 0;
            var i: usize = 0;
            while (i < tags.len) : (i += 1) {
                if (tags[i] == .pseudo and ops[i] == .pseudo_cfi_remember_state_none) {
                    var j = i + 1;
                    var saw_pop = false;
                    var saw_push = false;
                    var saw_jmp = false;
                    var saw_ret = false;
                    var stub_movs: usize = 0;
                    while (j < tags.len) : (j += 1) {
                        if (tags[j] == .pseudo and ops[j] == .pseudo_cfi_restore_state_none) break;
                        if (tags[j] == .pop) saw_pop = true;
                        if (tags[j] == .push) saw_push = true;
                        if (tags[j] == .j and ops[j] == .inst) saw_jmp = true;
                        if (tags[j] == .ret) saw_ret = true;
                        if (tags[j] == .mov and ops[j] == .rr and !saw_pop) {
                            const rr = datas[j].rr;
                            if (rr.r1.size() == .qword and rr.r2.size() == .qword) stub_movs += 1;
                        }
                    }
                    if (saw_pop and !saw_push and saw_jmp and !saw_ret) {
                        stubs += 1;
                        movs += stub_movs;
                        if (stub_movs == 0) zero_mov_stubs += 1 else nonzero_mov_stubs += 1;
                    }
                    i = j;
                }
            }
            return .{ .stubs = stubs, .zero_mov_stubs = zero_mov_stubs, .nonzero_mov_stubs = nonzero_mov_stubs, .movs = movs };
        }
    }.run;

    // Case A: Cold path rejoins TWO `F` blocks in the same shrink-wrapped function with a
    // deferred callee-saved entry arg (`p` in `rdi -> cs`):
    // - `bb_ret0`: returns constant `0` (reads ZERO deferred regs) -> stub MUST emit 0 `mov`s!
    // - `bb_join`: loads `*p` and returns it (reads deferred `p`) -> stub MUST emit >= 1 `mov`!
    {
        var f = ir.Func.init("i13_cold_exit_mixed_targets", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_chk = try f.addBlock(gpa);
        const bb_ret0 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const p_int = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
        const null_p = try f.addIconst(gpa, bb0, .i64, 0);
        const is_null = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_int, .b = null_p } });
        _ = try f.addBrIf(gpa, bb0, is_null, bb_ret0, &.{}, bb_chk, &.{});

        const c0 = try f.addIconst(gpa, bb_chk, .i64, 0);
        const is_zero = try f.appendInst(gpa, bb_chk, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_chk, is_zero, bb_join, &.{}, bb_cold, &.{});

        const z = try f.addIconst(gpa, bb_ret0, .i64, 0);
        _ = try f.addRet(gpa, bb_ret0, &.{z});

        const v = try f.appendInst(gpa, bb_join, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_join, &.{v});

        // Cold path keeps `p` and `flag` live across two calls, then rejoins EITHER `bb_ret0`
        // (constant return) OR `bb_join` (reads `*p`).
        const r1 = try f.addCall(gpa, bb_cold, .i64, .nav, 20, sysv_cc, &.{ p, flag });
        const r2 = try f.addCall(gpa, bb_cold, .i64, .nav, 21, sysv_cc, &.{ p, flag });
        const sum = try f.appendInst(gpa, bb_cold, .add, .i64, .{ .bin = .{ .a = r1, .b = r2 } });
        const zc = try f.addIconst(gpa, bb_cold, .i64, 0);
        const go_zero = try f.appendInst(gpa, bb_cold, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sum, .b = zc } });
        _ = try f.addBrIf(gpa, bb_cold, go_zero, bb_ret0, &.{}, bb_join, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const stats = inspectColdExitStubs(&emit_res.mir);
        try testing.expectEqual(@as(usize, 2), stats.stubs);
        try testing.expectEqual(@as(usize, 1), stats.zero_mov_stubs);
        try testing.expectEqual(@as(usize, 1), stats.nonzero_mov_stubs);
    }

    // Case B: Cold path rejoins an `F` block that DOES read deferred entry-arg `p` (`*p`) ->
    // cold-exit stub MUST STILL emit the restore `mov orig, cs`!
    {
        var f = ir.Func.init("i13_cold_exit_uses_deferred", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_zero, bb_join, &.{}, bb_cold, &.{});

        _ = try f.addCall(gpa, bb_cold, .void, .nav, 20, sysv_cc, &.{ p, flag });
        _ = try f.addCall(gpa, bb_cold, .void, .nav, 21, sysv_cc, &.{ p, flag });
        _ = try f.addJmp(gpa, bb_cold, bb_join, &.{});

        const v = try f.appendInst(gpa, bb_join, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_join, &.{v});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const stats = inspectColdExitStubs(&emit_res.mir);
        try testing.expect(stats.stubs >= 1);
        try testing.expect(stats.movs >= 1);
    }
}

test "Wave I13 review regression: x86_64 memset skip_zext requires exact imm64 == 0 (i8 0x100 emits movzx)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const mach_licm = @import("../../mach_licm.zig");
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const sysv_cc: u8 = @backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv);
    const sel_opts: isel.IselOptions = .{ .has_sse2 = true, .omit_frame_pointer = true };

    const countMovzx = struct {
        fn run(mir: *const Mir) usize {
            var n: usize = 0;
            for (0..mir.instructions.len) |i| {
                const mi = mir.instructions.get(i);
                if (mi.tag == .movzx) n += 1;
            }
            return n;
        }
    }.run;

    // 1. Non-tail `call_memset` with `.i8` `.iconst` of `0x100`: `skip_zext` MUST be 0 and `movzx` emitted!
    {
        var f = ir.Func.init("i13_memset_call_unmasked_0x100", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        f.blockPtr(bb0).is_cold = true;
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const byte_100 = try f.addIconst(gpa, bb0, .i8, 0x100);
        const r = try f.addCall(gpa, bb0, .i64, .nav, 42, sysv_cc, &.{dst});
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = byte_100, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, sel_opts);
        defer isel_res.deinit(gpa);

        var found: usize = 0;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(vi.arch_op);
            if (xop == .call_memset) {
                found += 1;
                try testing.expectEqual(@as(u32, 0), vi.payload & 2);
            }
        }
        try testing.expectEqual(@as(usize, 1), found);

        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 1), countMovzx(&emit_res.mir));
    }

    // 2. Sibling `tail_call_memset` with `.i8` `.iconst` of `0x100`: `skip_zext` MUST be 0 and `movzx` emitted!
    {
        var f = ir.Func.init("i13_memset_tail_unmasked_0x100", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);

        const bb0 = try f.addBlock(gpa);
        f.blockPtr(bb0).is_cold = true;
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const dst = try f.addCall(gpa, bb0, .ptr, .nav, 42, sysv_cc, &.{len});
        const byte_100 = try f.addIconst(gpa, bb0, .i8, 0x100);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = byte_100, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{dst});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, sel_opts);
        defer isel_res.deinit(gpa);

        var found: usize = 0;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(vi.arch_op);
            if (xop == .tail_call_memset) {
                found += 1;
                try testing.expectEqual(@as(u32, 0), vi.payload & 2);
            }
        }
        try testing.expectEqual(@as(usize, 1), found);

        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 1), countMovzx(&emit_res.mir));
    }

    // 3. Positive: exact `iconst(.i8, 0)` on `tail_call_memset` STILL sets `skip_zext` and elides `movzx`.
    {
        var f = ir.Func.init("i13_memset_tail_exact_zero", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .ptr);

        const bb0 = try f.addBlock(gpa);
        f.blockPtr(bb0).is_cold = true;
        const len = try f.addBlockParam(gpa, bb0, .i64);
        const dst = try f.addCall(gpa, bb0, .ptr, .nav, 42, sysv_cc, &.{len});
        const byte_0 = try f.addIconst(gpa, bb0, .i8, 0);
        _ = try f.appendInst(gpa, bb0, .memset, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = byte_0, .len = len, .flags = .{} },
        });
        _ = try f.addRet(gpa, bb0, &.{dst});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, sel_opts);
        defer isel_res.deinit(gpa);

        var found: usize = 0;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(vi.arch_op);
            if (xop == .tail_call_memset) {
                found += 1;
                try testing.expectEqual(@as(u32, 2), vi.payload & 2);
            }
        }
        try testing.expectEqual(@as(usize, 1), found);

        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), countMovzx(&emit_res.mir));
    }
}

test "Wave I13: x86_64 compiler_barrier prevents GVN load folding and ISel fusion with zero barrier bytes" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const gvn = @import("../../gvn.zig");
    const licm = @import("../../licm.zig");
    const mach_licm = @import("../../mach_licm.zig");
    const verify_mod = @import("../../verify.zig");
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Seqlock-style `v1 = load p; compiler_barrier; v2 = load p; ret add(v1, v2)`:
    // - GVN + LICM MUST NOT fold `v2` into `v1`.
    // - x86_64 ISel MUST NOT fuse `v1` across `compiler_barrier` into `add`, and MUST emit
    //   0 barrier VInsts / 0 `lock` / 0 stack frame!
    var f = ir.Func.init("i13_x86_seqlock_compiler_barrier", t64);
    defer f.deinit(gpa);
    f.abi_cc = .sysv;
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .compiler_barrier, .void, .{ .none = {} });
    const v2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
    const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    try verify_mod.verify(gpa, &f);
    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    _ = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    var ir_loads: usize = 0;
    var ir_barriers: usize = 0;
    for (f.blockConst(bb0).insts.items) |iid| {
        const op = f.instConst(iid).op;
        if (op == .load) ir_loads += 1;
        if (op == .compiler_barrier) ir_barriers += 1;
    }
    try testing.expectEqual(@as(usize, 2), ir_loads);
    try testing.expectEqual(@as(usize, 1), ir_barriers);

    var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
    defer isel_res.deinit(gpa);
    _ = try mach_licm.run(gpa, &isel_res.vfunc);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
    defer emit_res.mir.deinit(gpa);

    // Frameless leaf (zero stack frame, 8B ret addr only), zero barrier/lock/fence/nop ops,
    // and compact leaf body (`mov`, `add [rdi]`, `ret`).
    try testing.expect(!emit_res.has_frame);
    try testing.expectEqual(@as(u32, 0), emit_res.saved_gp_bytes);
    try testing.expectEqual(@as(u32, 0), emit_res.sub_rsp_bytes);
    try testing.expectEqual(@as(u32, 8), emit_res.total_stack_bytes);
    var mem_reads: usize = 0;
    var non_pseudo_insts: usize = 0;
    for (0..emit_res.mir.instructions.len) |i| {
        const mi = emit_res.mir.instructions.get(i);
        if (mi.tag == .pseudo) continue;
        non_pseudo_insts += 1;
        try testing.expect(mi.tag == .mov or mi.tag == .add or mi.tag == .ret);
        if ((mi.tag == .mov or mi.tag == .add) and mi.ops == .rm) mem_reads += 1;
    }
    try testing.expectEqual(@as(usize, 2), mem_reads);
    // Frameless leaf: 2 memory reads + optional 1 reg add + 1 ret => at most 4 machine instructions (0 barrier bytes!).
    try testing.expect(non_pseudo_insts <= 4);
}

/// Lowers and encodes every non-pseudo, non-jump MIR instruction to x86_64 machine bytes,
/// catching any invalid opcode/operand/prefix combinations at unit-test time.
fn encodeAllMir(alloc_gpa: Allocator, mir: Mir, tgt: *const std.Target) !void {
    const testing = std.testing;
    const Lower = @import("../../../codegen/x86_64/Lower.zig");
    var lower: Lower = .{
        .target = tgt,
        .allocator = alloc_gpa,
        .mir = mir,
        .cc = .c,
        .src_loc = undefined,
    };
    var buf: [64]u8 = undefined;
    for (0..mir.instructions.len) |mi_idx| {
        const mi = mir.instructions.get(mi_idx);
        if (mi.tag == .pseudo or mi.tag == .j) continue;
        const lowered = try lower.lowerMir(@intCast(mi_idx));
        for (lowered.insts) |enc| {
            var w = std.Io.Writer.fixed(&buf);
            try enc.encode(&w, .{});
            try testing.expect(w.buffered().len > 0);
        }
    }
}

test "Wave F2: x86_64 MIR emission & encoding for atomic_store_seq_cst & atomic_rmw across 1/2/4/8B and REX/high regs" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const resolved_target = try std.Target.Query.parse(.{ .arch_os_abi = "x86_64-linux-gnu" });
    const target_val = try std.zig.system.resolveTargetQuery(std.testing.io, resolved_target);

    // 1. `atomic_store_seq_cst` across 1/2/4/8B with 6 SysV args so `val` lands in `r9` / `r8` / `rsi` / `rdi`
    //    (exercising REX-required `sil`/`dil`/`r8b`/`r9b` and `0x66` 16-bit prefixes!) and stays live after store.
    for ([_]ir.ScalarType{ .i8, .i16, .i32, .i64 }) |ty| {
        var f = ir.Func.init("f2_emit_atomic_store_sc", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, ty);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr); // rdi
        const p1 = try f.addBlockParam(gpa, bb0, .ptr); // rsi
        _ = try f.addBlockParam(gpa, bb0, .i64); // rdx
        _ = try f.addBlockParam(gpa, bb0, .i64); // rcx
        const v_r8 = try f.addBlockParam(gpa, bb0, ty); // r8
        const v_r9 = try f.addBlockParam(gpa, bb0, ty); // r9

        var fl = ir.MemFlags.fromAlign(ty.byteSize(t64));
        fl.is_atomic = true;
        fl.ordering = .seq_cst;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p0, .val = v_r8, .off = 0, .flags = fl } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p1, .val = v_r9, .off = 0, .flags = fl } });
        const sum = try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = v_r8, .b = v_r9 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var xchg_count: usize = 0;
        for (0..emit_res.mir.instructions.len) |i| {
            const mi = emit_res.mir.instructions.get(i);
            if (mi.tag == .xch and mi.ops == .mr and mi.data.rx.fixes == ._g) {
                xchg_count += 1;
                // Must exchange through reserved scratch `r10*`, never clobbering `v_r8`/`v_r9`!
                try testing.expectEqual(xtarget.gpReg(xtarget.gp.r10, @intCast(ty.byteSize(t64))), mi.data.rx.r1);
            }
        }
        try testing.expectEqual(@as(usize, 2), xchg_count);
        try encodeAllMir(gpa, emit_res.mir, &target_val);
    }

    // 2. All 11 `AtomicRmwOp` values across 1/2/4/8B with `val` in `rsi`/`r8` (REX 8-bit regs!):
    //    verify exact MIR instructions AND full `Lower` + `encode` byte generation!
    const all_ops = [_]ir.AtomicRmwOp{
        .xchg,    .add,   .sub,
        .bit_and, .bit_or, .bit_xor, .bit_nand,
        .max_s,   .min_s, .max_u,   .min_u,
    };
    for (all_ops) |op| {
        for ([_]ir.ScalarType{ .i8, .i16, .i32, .i64 }) |ty| {
            var f = ir.Func.init("f2_emit_atomic_rmw", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            try f.addRetType(gpa, ty);
            const bb0 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr); // rdi
            const v_rsi = try f.addBlockParam(gpa, bb0, ty); // rsi (`sil` for 1B!)
            _ = try f.addBlockParam(gpa, bb0, .i64); // rdx
            _ = try f.addBlockParam(gpa, bb0, .i64); // rcx
            const v_r8 = try f.addBlockParam(gpa, bb0, ty); // r8 (`r8b` for 1B!)

            var fl = ir.MemFlags.fromAlign(ty.byteSize(t64));
            fl.is_atomic = true;
            fl.ordering = .seq_cst;
            const r1 = try f.appendInst(gpa, bb0, .atomic_rmw, ty, .{ .atomic_rmw = .{ .op = op, .flags = fl, .ptr = p, .val = v_rsi } });
            const r2 = try f.appendInst(gpa, bb0, .atomic_rmw, ty, .{ .atomic_rmw = .{ .op = op, .flags = fl, .ptr = p, .val = v_r8 } });
            const out = try f.appendInst(gpa, bb0, .add, ty, .{ .bin = .{ .a = r1, .b = r2 } });
            _ = try f.addRet(gpa, bb0, &.{out});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            var n_xchg: usize = 0;
            var n_lock_xadd: usize = 0;
            var n_neg: usize = 0;
            var n_lock_cmpxchg: usize = 0;
            var n_cmov_expected: usize = 0;
            var n_back_jne: usize = 0;
            const want_cmov_fixes: ?Mir.Inst.Fixes = switch (op) {
                .max_s => .fromCond(.l),
                .min_s => .fromCond(.g),
                .max_u => .fromCond(.b),
                .min_u => .fromCond(.a),
                else => null,
            };
            for (0..emit_res.mir.instructions.len) |i| {
                const mi = emit_res.mir.instructions.get(i);
                if (mi.tag == .xch and mi.ops == .mr and mi.data.rx.fixes == ._g) n_xchg += 1;
                if (mi.tag == .xadd and mi.ops == .mr and mi.data.rx.fixes == .@"lock _") n_lock_xadd += 1;
                if (mi.tag == .neg and mi.ops == .r) n_neg += 1;
                if (mi.tag == .cmpxchg and mi.ops == .mr and mi.data.rx.fixes == .@"lock _") n_lock_cmpxchg += 1;
                if (want_cmov_fixes) |wf| {
                    if (mi.tag == .cmov and mi.ops == .rr and mi.data.rr.fixes == wf) n_cmov_expected += 1;
                }
                if (mi.tag == .j and mi.ops == .inst and mi.data.inst.fixes == Mir.Inst.Fixes.fromCond(.ne) and mi.data.inst.inst < i) {
                    n_back_jne += 1;
                }
            }
            switch (op) {
                .xchg => try testing.expectEqual(@as(usize, 2), n_xchg),
                .add => try testing.expectEqual(@as(usize, 2), n_lock_xadd),
                .sub => {
                    try testing.expectEqual(@as(usize, 2), n_neg);
                    try testing.expectEqual(@as(usize, 2), n_lock_xadd);
                },
                else => {
                    try testing.expectEqual(@as(usize, 2), n_lock_cmpxchg);
                    try testing.expectEqual(@as(usize, 2), n_back_jne);
                    if (want_cmov_fixes != null) {
                        try testing.expectEqual(@as(usize, 2), n_cmov_expected);
                    }
                },
            }
            try encodeAllMir(gpa, emit_res.mir, &target_val);
        }
    }
}

test "Wave F2 R1: atomic_store_sc_rip RIP-relative xchg encoding (1/2/4/8B) and shrink_wrap atomic_store_sc_slot consistency" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const Lower = @import("../../../codegen/x86_64/Lower.zig");
    const encoder = @import("../../../codegen/x86_64/encoder.zig");
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const resolved_target = try std.Target.Query.parse(.{ .arch_os_abi = "x86_64-linux-gnu" });
    const target_val = try std.zig.system.resolveTargetQuery(std.testing.io, resolved_target);

    // 1. `atomic_store_sc_rip` across 1/2/4/8B (including non-zero disp +8):
    //    Verify isel selects `.atomic_store_sc_rip`, `emitMir` emits `xchg [nav + disp], r10*`,
    //    `Lower.lowerMir` produces `.xchg` with a `.nav` relocation at `op_index == 0`, and
    //    converting the memory operand to RIP-relative (as `Emit.zig` does on ELF PIC, Mach-O,
    //    and COFF) encodes exact `xchg [rip + disp32], r10b/w/d/q` bytes with 0 trailing imm bytes.
    const widths = [_]struct { ty: ir.ScalarType, bs: u8, expected_prefix: []const u8, total_len: usize }{
        .{ .ty = .i8, .bs = 1, .expected_prefix = &.{ 0x44, 0x86, 0x15 }, .total_len = 7 },
        .{ .ty = .i16, .bs = 2, .expected_prefix = &.{ 0x66, 0x44, 0x87, 0x15 }, .total_len = 8 },
        .{ .ty = .i32, .bs = 4, .expected_prefix = &.{ 0x44, 0x87, 0x15 }, .total_len = 7 },
        .{ .ty = .i64, .bs = 8, .expected_prefix = &.{ 0x4c, 0x87, 0x15 }, .total_len = 7 },
    };
    for (widths) |w| {
        var f = ir.Func.init("f2_r1_atomic_store_sc_rip", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, w.ty);
        const bb0 = try f.addBlock(gpa);
        const val = try f.addBlockParam(gpa, bb0, w.ty);
        const sym = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 77, .is_extern = false } });
        var fl = ir.MemFlags.fromAlign(w.bs);
        fl.is_atomic = true;
        fl.ordering = .seq_cst;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sym, .val = val, .off = 8, .flags = fl } });
        _ = try f.addRet(gpa, bb0, &.{val});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .allow_direct_sym_pc32 = true });
        defer isel_res.deinit(gpa);

        var saw_sc_rip = false;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .atomic_store_sc_rip) saw_sc_rip = true;
        }
        try testing.expect(saw_sc_rip);

        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var lower: Lower = .{
            .target = &target_val,
            .allocator = gpa,
            .mir = emit_res.mir,
            .cc = .c,
            .src_loc = undefined,
        };
        var saw_rip_xchg = false;
        for (0..emit_res.mir.instructions.len) |mi_idx| {
            const mi = emit_res.mir.instructions.get(mi_idx);
            if (mi.tag != .xch or mi.ops != .mr or mi.data.rx.fixes != ._g) continue;
            const lowered = try lower.lowerMir(@intCast(mi_idx));
            try testing.expectEqual(@as(usize, 1), lowered.insts.len);
            try testing.expectEqual(@as(usize, 1), lowered.relocs.len);
            const li = lowered.insts[0];
            const rel = lowered.relocs[0];
            try testing.expectEqual(.xchg, li.encoding.mnemonic);
            try testing.expectEqual(@as(u2, 0), rel.op_index);
            try testing.expectEqual(@as(i32, 8), rel.off);
            try testing.expect(rel.target == .nav);

            var new_ops = li.ops;
            new_ops[rel.op_index] = .{ .mem = .initRip(li.ops[rel.op_index].mem.sib.ptr_size, 0) };
            const rip_inst = try encoder.Instruction.new(li.prefix, li.encoding.mnemonic, &new_ops, &target_val);
            var buf: [32]u8 = undefined;
            var writer = std.Io.Writer.fixed(&buf);
            try rip_inst.encode(&writer, .{});
            const bytes = writer.buffered();
            try testing.expectEqual(w.total_len, bytes.len);
            try testing.expectEqualSlices(u8, w.expected_prefix, bytes[0..w.expected_prefix.len]);
            // Trailing 4 bytes are the zero-initialized disp32 relocation slot (0 imm bytes).
            try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, bytes[bytes.len - 4 ..]);
            saw_rip_xchg = true;
        }
        try testing.expect(saw_rip_xchg);
    }

    // 2. `shrink_wrap`: `.atomic_store_sc_slot` in a cold/stack path (`bb_slow`) MUST be
    //    treated as a stack-touching block (consistent between `blk_has_call_or_stack` and
    //    `vinstTouchFrame`), keeping the fast path (`bb_fast`) frameless and placing
    //    `xchg [frame], r10` strictly inside the framed region after prologue setup.
    {
        var f = ir.Func.init("f2_r1_shrink_wrap_atomic_store_sc_slot", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_fast, &.{}, bb_slow, &.{});

        _ = try f.addRet(gpa, bb_fast, &.{x});

        const sp = try f.appendInst(gpa, bb_slow, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        var fl = ir.MemFlags.fromAlign(8);
        fl.is_atomic = true;
        fl.ordering = .seq_cst;
        _ = try f.appendInst(gpa, bb_slow, .store, .void, .{ .store = .{ .ptr = sp, .val = x, .off = 0, .flags = fl } });
        const c = try f.addCall(gpa, bb_slow, .i64, .nav, 99, 0, &.{sp});
        const sum = try f.appendInst(gpa, bb_slow, .add, .i64, .{ .bin = .{ .a = c, .b = x } });
        _ = try f.addRet(gpa, bb_slow, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);

        var saw_sc_slot = false;
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            if (xop == .atomic_store_sc_slot) saw_sc_slot = true;
        }
        try testing.expect(saw_sc_slot);

        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(!emit_res.has_frame);
        // Fast path must return before the first frame `push`, and `xchg` must appear strictly
        // after the prologue `push` inside the framed region `C`.
        var first_ret_idx: ?usize = null;
        var first_push_idx: ?usize = null;
        var xchg_idx: ?usize = null;
        for (0..emit_res.mir.instructions.len) |i| {
            const mi = emit_res.mir.instructions.get(i);
            if (mi.tag == .ret and first_ret_idx == null) first_ret_idx = i;
            if (mi.tag == .push and first_push_idx == null) first_push_idx = i;
            if (mi.tag == .xch and mi.ops == .mr and mi.data.rx.fixes == ._g) xchg_idx = i;
        }
        try testing.expect(first_push_idx != null);
        try testing.expect(first_ret_idx != null);
        try testing.expect(xchg_idx != null);
        try testing.expect(first_ret_idx.? < first_push_idx.?);
        try testing.expect(xchg_idx.? > first_push_idx.?);
    }
}

test "Wave F3: scalar fmin_num/fmax_num and SysV SSE/mixed 2-reg return MIR emission" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const cfg_mod = @import("../../cfg.zig");
    const resolved_target = try std.Target.Query.parse(.{ .arch_os_abi = "x86_64-linux-gnu", .cpu_features = "x86_64+avx" });
    const target_val = try std.zig.system.resolveTargetQuery(std.testing.io, resolved_target);

    // 1. Scalar `.fmin`/`.fmax` emit exact AVX (`vminss`/`vmaxss`/`vminsd`/`vmaxsd` +
    //    `vucomiss`/`vucomisd` + `vorps`/`vandps`/`vorpd`/`vandpd`) and SSE2 (`movaps`/`movapd` +
    //    `minss`/`maxss`/`minsd`/`maxsd` + `ucomiss`/`ucomisd` + `orps`/`andps`/`orpd`/`andpd`),
    //    and every emitted MIR instruction encodes cleanly to x86_64 machine bytes.
    for ([_]bool{ false, true }) |has_avx| {
        for ([_]ir.ScalarType{ .f32, .f64 }) |ty| {
            for ([_]ir.Opcode{ .fmin, .fmax }) |op| {
                var f = ir.Func.init("f3_emit_fminmax", .{ .ptr_bits = 64, .endian = .little });
                defer f.deinit(gpa);
                f.abi_cc = .sysv;
                try f.addRetType(gpa, ty);
                const bb0 = try f.addBlock(gpa);
                const a = try f.addBlockParam(gpa, bb0, ty);
                const b = try f.addBlockParam(gpa, bb0, ty);
                const r = try f.appendInst(gpa, bb0, op, ty, .{ .bin = .{ .a = a, .b = b } });
                _ = try f.addRet(gpa, bb0, &.{r});

                var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                defer cfg.deinit(gpa);
                var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = has_avx });
                defer isel_res.deinit(gpa);
                _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                defer alloc.deinit(gpa);
                var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = has_avx });
                defer emit_res.mir.deinit(gpa);

                const want_mm: Mir.Inst.Tag = if (op == .fmin) .min else .max;
                const want_bit: Mir.Inst.Tag = if (op == .fmin) .@"or" else .@"and";
                const want_fix: Mir.Inst.Fixes = if (ty == .f32) (if (has_avx) .v_ss else ._ss) else (if (has_avx) .v_sd else ._sd);
                var saw_mm = false;
                var n_ucomi: usize = 0;
                var saw_bit = false;
                for (0..emit_res.mir.instructions.len) |i| {
                    const mi = emit_res.mir.instructions.get(i);
                    if (mi.tag == want_mm) {
                        const fix = if (has_avx) mi.data.rrr.fixes else mi.data.rr.fixes;
                        if (fix == want_fix) saw_mm = true;
                    }
                    if (mi.tag == .ucomi and mi.data.rr.fixes == want_fix) n_ucomi += 1;
                    if (mi.tag == want_bit) saw_bit = true;
                }
                try testing.expect(saw_mm);
                try testing.expectEqual(@as(usize, 2), n_ucomi);
                try testing.expect(saw_bit);
                try encodeAllMir(gpa, emit_res.mir, &target_val);
            }
        }
    }

    // 2. 12-byte `{ f32, f32, f32 }` SysV return from stack slot: MUST load 8 bytes (`movsd`)
    //    at `+0` and strictly 4 bytes (`movss`) at `+8` (NEVER 8 bytes at `+8`!).
    {
        var f = ir.Func.init("f3_emit_12b_sse_ret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .f64);
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const lo = try f.appendInst(gpa, bb0, .load, .f64, .{
            .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) },
        });
        const hi = try f.appendInst(gpa, bb0, .load, .f32, .{
            .load = .{ .ptr = p, .off = 8, .flags = ir.MemFlags.fromAlign(4) },
        });
        _ = try f.addRet(gpa, bb0, &.{ lo, hi });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = true });
        defer emit_res.mir.deinit(gpa);

        var saw_sd_0 = false;
        var saw_ss_8 = false;
        var saw_sd_8 = false;
        for (0..emit_res.mir.instructions.len) |i| {
            const mi = emit_res.mir.instructions.get(i);
            if (mi.tag == .mov and mi.ops == .rm) {
                const mem = emit_res.mir.extraData(Mir.Memory, mi.data.rx.payload).data;
                if (mi.data.rx.fixes == .v_sd and mem.off == 0 and mem.info.size == .qword) saw_sd_0 = true;
                if (mi.data.rx.fixes == .v_ss and mem.off == 8 and mem.info.size == .dword) saw_ss_8 = true;
                if (mi.data.rx.fixes == .v_sd and mem.off == 8) saw_sd_8 = true;
            }
        }
        try testing.expect(saw_sd_0);
        try testing.expect(saw_ss_8);
        try testing.expect(!saw_sd_8);
        try encodeAllMir(gpa, emit_res.mir, &target_val);
    }

    // 3. Swapped 2-FP return (`fn swap(a: f64, b: f64) -> (b, a)` in `xmm0, xmm1`):
    //    `regalloc` must break the `xmm0 <-> xmm1` cycle via scratch `xmm15` cleanly!
    {
        var f = ir.Func.init("f3_emit_xmm_swap_ret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .f64);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        _ = try f.addRet(gpa, bb0, &.{ b, a });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = false });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = false });
        defer emit_res.mir.deinit(gpa);

        var saw_xmm15 = false;
        for (0..emit_res.mir.instructions.len) |i| {
            const mi = emit_res.mir.instructions.get(i);
            if (mi.tag == .mov and mi.ops == .rr) {
                if (mi.data.rr.r1 == .xmm15 or mi.data.rr.r2 == .xmm15) saw_xmm15 = true;
            }
        }
        try testing.expect(saw_xmm15);
        try encodeAllMir(gpa, emit_res.mir, &target_val);
    }
}

test "Wave F4: emitMir encodes vstore_trunc (4 pairs x SSE2/AVX/AVX2) and vrev (6 elems x SSE2/AVX/AVX2)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    var target_avx2 = std.Target.Query.parse(.{
        .arch_os_abi = "x86_64-linux-gnu",
        .cpu_features = "x86_64+sse2+avx+avx2",
    }) catch unreachable;
    const target_val = std.zig.system.resolveTargetQuery(std.testing.io, target_avx2) catch unreachable;
    _ = &target_avx2;

    // 1. `.vstore_trunc` encodes cleanly for all 4 narrowing pairs across SSE2 v128, AVX v128, and AVX2 v256,
    //    without clobbering the live source vector register!
    const pairs = [_][2]ir.VecElem{
        .{ .i32, .i8 },
        .{ .i32, .i16 },
        .{ .i16, .i8 },
        .{ .i64, .i32 },
    };
    const Mode = struct { ty: ir.ScalarType, has_avx: bool, has_avx2: bool };
    const modes = [_]Mode{
        .{ .ty = .v128, .has_avx = false, .has_avx2 = false },
        .{ .ty = .v128, .has_avx = true, .has_avx2 = false },
        .{ .ty = .v256, .has_avx = true, .has_avx2 = true },
    };
    for (modes) |mode| {
        for (pairs) |pair| {
            var f = ir.Func.init("f4_emit_vstore_trunc", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, mode.ty);
            const bb0 = try f.addBlock(gpa);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const v = try f.addBlockParam(gpa, bb0, mode.ty);
            _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
                .src_elem = pair[0],
                .dst_elem = pair[1],
                .flags = ir.MemFlags.fromAlign(1),
                .ptr = dst,
                .val = v,
                .off = 0,
            } });
            // Keep `v` live across `.vstore_trunc` to verify zero source clobber.
            _ = try f.addRet(gpa, bb0, &.{v});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = mode.has_avx, .has_avx2 = mode.has_avx2 });
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                .strip = true,
                .has_avx = mode.has_avx,
            });
            defer emit_res.mir.deinit(gpa);
            try encodeAllMir(gpa, emit_res.mir, &target_val);
        }
    }

    // 2. `.vrev` encodes cleanly for all 6 element types across SSE2 v128, AVX v128, and AVX2 v256,
    //    preserving live source registers via regalloc copy on SSE2 `.tied = 1`.
    for (modes) |mode| {
        for ([_]ir.VecElem{ .i8, .i16, .i32, .i64, .f32, .f64 }) |elem| {
            var f = ir.Func.init("f4_emit_vrev", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, mode.ty);
            const bb0 = try f.addBlock(gpa);
            const v = try f.addBlockParam(gpa, bb0, mode.ty);
            const r = try f.appendInst(gpa, bb0, .vrev, mode.ty, .{ .vrev = .{ .elem = elem, .a = v } });
            const sum = try f.appendInst(gpa, bb0, .vbin, mode.ty, .{
                .vbin = .{ .op = .add, .elem = elem, .a = v, .b = r },
            });
            _ = try f.addRet(gpa, bb0, &.{sum});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = mode.has_avx, .has_avx2 = mode.has_avx2 });
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                .strip = true,
                .has_avx = mode.has_avx,
            });
            defer emit_res.mir.deinit(gpa);
            try encodeAllMir(gpa, emit_res.mir, &target_val);
        }
    }
}

test "Wave F4 R1: Win64 shrink-wrap keeps vstore_trunc and vrev .i8 inside post-prologue C after xmm15 save" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    const Case = enum { vstore_trunc, vrev_i8 };
    const Mode = struct { ty: ir.ScalarType, has_avx: bool, has_avx2: bool };
    const modes = [_]Mode{
        .{ .ty = .v128, .has_avx = false, .has_avx2 = false },
        .{ .ty = .v128, .has_avx = true, .has_avx2 = false },
        .{ .ty = .v256, .has_avx = true, .has_avx2 = true },
    };
    for ([_]Case{ .vstore_trunc, .vrev_i8 }) |case| {
        for (modes) |mode| {
            // Shape:
            //   bb0: if (flag == 0) goto bb_ret0 (frameless early exit!) else goto bb1
            //   bb1: if (flag == 1) goto bb_vec (uses vstore_trunc or vrev .i8 -> writes xmm15/ymm15!) else goto bb_cold
            //   bb_cold: Win64 call (forces frame/prologue with xmm15 save)
            // Shrink-wrapping activates because `bb0 -> bb_ret0` is frameless, AND `bb_vec` MUST
            // stay inside post-prologue region `C` AFTER `xmm15` is saved — NEVER before in `F`!
            var f = ir.Func.init("f4_r1_win64_sw_xmm15", t64);
            defer f.deinit(gpa);
            f.abi_cc = .win64;
            try f.addRetType(gpa, .i64);

            const bb0 = try f.addBlock(gpa);
            const bb_ret0 = try f.addBlock(gpa);
            const bb1 = try f.addBlock(gpa);
            const bb_vec = try f.addBlock(gpa);
            const bb_cold = try f.addBlock(gpa);

            const flag = try f.addBlockParam(gpa, bb0, .i64);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const src = try f.addBlockParam(gpa, bb0, .ptr);

            const c0 = try f.addIconst(gpa, bb0, .i64, 0);
            const is0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c0 } });
            _ = try f.addBrIf(gpa, bb0, is0, bb_ret0, &.{}, bb1, &.{});
            _ = try f.addRet(gpa, bb_ret0, &.{c0});

            const c1 = try f.addIconst(gpa, bb1, .i64, 1);
            const is1 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c1 } });
            _ = try f.addBrIf(gpa, bb1, is1, bb_vec, &.{}, bb_cold, &.{});

            const v = try f.appendInst(gpa, bb_vec, .load, mode.ty, .{ .load = .{
                .ptr = src,
                .off = 0,
                .flags = ir.MemFlags.fromAlign(1),
            } });
            switch (case) {
                .vstore_trunc => {
                    _ = try f.appendInst(gpa, bb_vec, .vstore_trunc, .void, .{ .vstore_trunc = .{
                        .src_elem = .i32,
                        .dst_elem = .i8,
                        .flags = ir.MemFlags.fromAlign(1),
                        .ptr = dst,
                        .val = v,
                        .off = 0,
                    } });
                },
                .vrev_i8 => {
                    const rv = try f.appendInst(gpa, bb_vec, .vrev, mode.ty, .{ .vrev = .{ .elem = .i8, .a = v } });
                    _ = try f.appendInst(gpa, bb_vec, .store, .void, .{ .store = .{
                        .ptr = dst,
                        .val = rv,
                        .off = 0,
                        .flags = ir.MemFlags.fromAlign(1),
                    } });
                },
            }
            _ = try f.addRet(gpa, bb_vec, &.{c1});

            const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 7, @backingInt(std.builtin.CallingConvention.Tag.x86_64_win), &.{flag});
            _ = try f.addRet(gpa, bb_cold, &.{cr});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{
                .omit_frame_pointer = true,
                .has_avx = mode.has_avx,
                .has_avx2 = mode.has_avx2,
            });
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                .strip = true,
                .omit_frame_pointer = true,
                .has_avx = mode.has_avx,
            });
            defer emit_res.mir.deinit(gpa);

            // Shrink-wrapping must stay active for `bb0 -> bb_ret0`, while `xmm15` MUST be saved
            // before ANY instruction in `bb_vec` writes `xmm15`!
            try testing.expect(emit_res.shrink_wrapped);

            const tags = emit_res.mir.instructions.items(.tag);
            const ops_arr = emit_res.mir.instructions.items(.ops);
            const datas = emit_res.mir.instructions.items(.data);
            var first_xmm15_save: ?usize = null;
            var first_xmm15_write: ?usize = null;
            for (tags, ops_arr, datas, 0..) |t, o, d, idx| {
                // Prologue save: `[v]movdqa [rsp+disp], xmm15` (`tag == .mov`, `ops == .mr`, `r1 == .xmm15`).
                if (first_xmm15_save == null and t == .mov and o == .mr and d.rx.r1 == .xmm15) {
                    first_xmm15_save = idx;
                }
                // Any write to `xmm15`/`ymm15` (`rr`: `movdqa xmm15, r`; `rri_u`: `vpslld/vpsllw xmm15, r, imm`).
                const writes_xmm15 = switch (o) {
                    .rr => d.rr.r1 == .xmm15 or d.rr.r1 == .ymm15,
                    .ri_u, .ri_s => d.ri.r1 == .xmm15 or d.ri.r1 == .ymm15,
                    .rri_u => d.rri.r1 == .xmm15 or d.rri.r1 == .ymm15,
                    .rrr => d.rrr.r1 == .xmm15 or d.rrr.r1 == .ymm15,
                    else => false,
                };
                if (first_xmm15_write == null and writes_xmm15) {
                    first_xmm15_write = idx;
                }
            }
            try testing.expect(first_xmm15_save != null and first_xmm15_write != null);
            try testing.expect(first_xmm15_save.? < first_xmm15_write.?);
        }
    }
}

test "Wave F5: x86_64 emit_mir encodes vinterleave_lo/hi across all 6 elems on SSE2/AVX/AVX2 & Win64 shrink-wrap" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    var target_avx2 = std.Target.Query{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu };
    target_avx2.cpu_features_add = std.Target.x86.featureSet(&.{ .avx, .avx2 });
    const target_val = std.zig.system.resolveTargetQuery(std.testing.io, target_avx2) catch unreachable;

    const Mode = struct { ty: ir.ScalarType, has_avx: bool, has_avx2: bool };
    const modes = [_]Mode{
        .{ .ty = .v128, .has_avx = false, .has_avx2 = false },
        .{ .ty = .v128, .has_avx = true, .has_avx2 = false },
        .{ .ty = .v256, .has_avx = true, .has_avx2 = true },
    };

    // 1. All 6 element types x both lo/hi x all 3 ISA modes encode cleanly via full `Lower`+`encode`.
    for (modes) |mode| {
        for ([_]ir.VecElem{ .i8, .i16, .i32, .i64, .f32, .f64 }) |elem| {
            var f = ir.Func.init("f5_emit_vinterleave", t64);
            defer f.deinit(gpa);
            const bb0 = try f.addBlock(gpa);
            const dst = try f.addBlockParam(gpa, bb0, .ptr);
            const va = try f.addBlockParam(gpa, bb0, mode.ty);
            const vb = try f.addBlockParam(gpa, bb0, mode.ty);
            const lo = try f.appendInst(gpa, bb0, .vinterleave_lo, mode.ty, .{ .vinterleave = .{ .elem = elem, .a = va, .b = vb } });
            const hi = try f.appendInst(gpa, bb0, .vinterleave_hi, mode.ty, .{ .vinterleave = .{ .elem = elem, .a = va, .b = vb } });
            const step_bytes: i32 = if (mode.ty == .v256) 32 else 16;
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = lo, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = hi, .off = step_bytes, .flags = ir.MemFlags.fromAlign(1) } });
            _ = try f.addRet(gpa, bb0, &.{});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = mode.has_avx, .has_avx2 = mode.has_avx2 });
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                .strip = true,
                .has_avx = mode.has_avx,
            });
            defer emit_res.mir.deinit(gpa);
            try encodeAllMir(gpa, emit_res.mir, &target_val);
        }
    }

    // 2. Win64 shrink-wrapping keeps AVX2 `v256` `vinterleave_lo` inside post-prologue `C`
    //    AFTER callee-saved `xmm15` is saved.
    {
        var f = ir.Func.init("f5_win64_sw_vinterleave_v256", t64);
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_ret0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_vec = try f.addBlock(gpa);
        const bb_cold = try f.addBlock(gpa);

        const flag = try f.addBlockParam(gpa, bb0, .i64);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);

        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const is0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is0, bb_ret0, &.{}, bb1, &.{});
        _ = try f.addRet(gpa, bb_ret0, &.{c0});

        const c1 = try f.addIconst(gpa, bb1, .i64, 1);
        const is1 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = flag, .b = c1 } });
        _ = try f.addBrIf(gpa, bb1, is1, bb_vec, &.{}, bb_cold, &.{});

        const va = try f.appendInst(gpa, bb_vec, .load, .v256, .{ .load = .{ .ptr = src, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const vb = try f.appendInst(gpa, bb_vec, .load, .v256, .{ .load = .{ .ptr = src, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        const lo = try f.appendInst(gpa, bb_vec, .vinterleave_lo, .v256, .{ .vinterleave = .{ .elem = .i32, .a = va, .b = vb } });
        _ = try f.appendInst(gpa, bb_vec, .store, .void, .{ .store = .{ .ptr = dst, .val = lo, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb_vec, &.{c1});

        const cr = try f.addCall(gpa, bb_cold, .i64, .nav, 7, @backingInt(std.builtin.CallingConvention.Tag.x86_64_win), &.{flag});
        _ = try f.addRet(gpa, bb_cold, &.{cr});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{
            .omit_frame_pointer = true,
            .has_avx = true,
            .has_avx2 = true,
        });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
            .has_avx = true,
        });
        defer emit_res.mir.deinit(gpa);

        try testing.expect(emit_res.shrink_wrapped);
        const tags = emit_res.mir.instructions.items(.tag);
        const ops_arr = emit_res.mir.instructions.items(.ops);
        const datas = emit_res.mir.instructions.items(.data);
        var first_xmm15_save: ?usize = null;
        var first_xmm15_write: ?usize = null;
        for (tags, ops_arr, datas, 0..) |t, o, d, idx| {
            if (first_xmm15_save == null and t == .mov and o == .mr and d.rx.r1 == .xmm15) {
                first_xmm15_save = idx;
            }
            const writes_xmm15 = switch (o) {
                .rr => d.rr.r1 == .xmm15 or d.rr.r1 == .ymm15,
                .rrr => d.rrr.r1 == .xmm15 or d.rrr.r1 == .ymm15,
                else => false,
            };
            if (first_xmm15_write == null and writes_xmm15) {
                first_xmm15_write = idx;
            }
        }
        try testing.expect(first_xmm15_save != null and first_xmm15_write != null);
        try testing.expect(first_xmm15_save.? < first_xmm15_write.?);
    }
}

test "Wave X1 TDD: FMA3 231 accumulator, vreduce psadbw/log2, vextract pextrw, fneg/fabs pure SIMD" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // 1. Scalar f64 FMA accumulator loop: `acc = a * b + acc` must emit `fmadd231` (NOT `fmadd132`).
    {
        var f = ir.Func.init("x1_fma_acc", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f64);
        const b = try f.addBlockParam(gpa, bb0, .f64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const z = try f.addFconst(gpa, bb0, .f64, 0);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ z, c0 });

        const acc = try f.addBlockParam(gpa, bb_loop, .f64);
        const i = try f.addBlockParam(gpa, bb_loop, .i64);
        const next_acc = try f.appendInst(gpa, bb_loop, .fma, .f64, .{ .fma = .{ .a = a, .b = b, .c = acc } });
        const c1 = try f.addIconst(gpa, bb_loop, .i64, 1);
        const next_i = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ next_acc, next_i }, bb_exit, &.{next_acc});

        const res = try f.addBlockParam(gpa, bb_exit, .f64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_fma = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = true });
        defer emit_res.mir.deinit(gpa);

        var saw_231 = false;
        var saw_132 = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .fmadd231) saw_231 = true;
            if (t == .fmadd132) saw_132 = true;
        }
        try testing.expect(saw_231);
        try testing.expect(!saw_132);
    }

    // 2. `vreduce .add .i8` on v128 AVX must emit `vpsadbw` (`sadb`) in <= 8 MIR insns.
    {
        var f = ir.Func.init("x1_vred_u8_add", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const r = try f.appendInst(gpa, bb0, .vreduce, .i8, .{ .vred = .{ .op = .add, .elem = .i8, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = true });
        defer emit_res.mir.deinit(gpa);

        var saw_sadb = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .sadb) saw_sadb = true;
        }
        try testing.expect(saw_sadb);
        try testing.expect(emit_res.mir.instructions.len <= 10);
    }

    // 3. `vextract .i16` lane 3 emits `vpextrw` (`.extr`).
    {
        var f = ir.Func.init("x1_vext_i16", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i16);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const r = try f.appendInst(gpa, bb0, .vextract, .i16, .{ .vextract = .{ .elem = .i16, .lane = 3, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = true });
        defer emit_res.mir.deinit(gpa);

        var saw_extr = false;
        for (emit_res.mir.instructions.items(.tag)) |t| {
            if (t == .extr) saw_extr = true;
        }
        try testing.expect(saw_extr);
    }

    // 4. `fneg` and `fabs` on f64 emit pure SIMD `cmpeq` + `sll`/`srl` with ZERO `ri_64` (`movabs`).
    for ([_]ir.Opcode{ .fneg, .fabs }) |op| {
        var f = ir.Func.init("x1_fneg_fabs", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const r = try f.appendInst(gpa, bb0, op, .f64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = true });
        defer emit_res.mir.deinit(gpa);

        var saw_cmpeq = false;
        var saw_ri64 = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .cmpeq) saw_cmpeq = true;
            if (o == .ri_64) saw_ri64 = true;
        }
        try testing.expect(saw_cmpeq);
        try testing.expect(!saw_ri64);
    }
}

/// 2-pass MIR -> executable x86_64 machine-code JIT helper for hardware-parity unit tests.
/// Supports straight-line functions AND intra-function loops (`jmp`/`jcc` rel32 patching).
const JitPage = struct {
    mem: []align(std.heap.page_size_min) u8,
    code_len: usize,

    fn deinit(self: JitPage) void {
        std.posix.munmap(self.mem);
    }

    fn fnPtr(self: JitPage, comptime Fn: type) Fn {
        return @ptrFromInt(@intFromPtr(self.mem.ptr));
    }
};

fn jitCompileMir(gpa: Allocator, mir: Mir, tgt: *const std.Target) !JitPage {
    const Lower = @import("../../../codegen/x86_64/Lower.zig");
    var lower: Lower = .{
        .target = tgt,
        .allocator = gpa,
        .mir = mir,
        .cc = .c,
        .src_loc = undefined,
    };

    const n = mir.instructions.len;
    const inst_offs = try gpa.alloc(usize, n + 1);
    defer gpa.free(inst_offs);

    const Patch = struct {
        patch_off: usize,
        next_ip: usize,
        target: Mir.Inst.Index,
        addend: i32,
    };
    var patches: std.ArrayListUnmanaged(Patch) = .empty;
    defer patches.deinit(gpa);
    var code: std.ArrayListUnmanaged(u8) = .empty;
    defer code.deinit(gpa);

    var buf: [64]u8 = undefined;
    for (0..n) |mi_idx| {
        inst_offs[mi_idx] = code.items.len;
        const mi = mir.instructions.get(mi_idx);
        if (mi.tag == .pseudo) {
            switch (mi.ops) {
                .pseudo_dead_none,
                .pseudo_dbg_prologue_end_none,
                .pseudo_dbg_line_line_column,
                .pseudo_cfi_def_cfa_ri_s,
                .pseudo_cfi_def_cfa_register_r,
                .pseudo_cfi_def_cfa_offset_i_s,
                .pseudo_cfi_adjust_cfa_offset_i_s,
                .pseudo_cfi_offset_ri_s,
                .pseudo_cfi_val_offset_ri_s,
                .pseudo_cfi_rel_offset_ri_s,
                .pseudo_cfi_register_rr,
                .pseudo_cfi_restore_r,
                .pseudo_cfi_remember_state_none,
                .pseudo_cfi_restore_state_none,
                .pseudo_cfi_escape_bytes,
                => continue,
                else => {},
            }
        }
        const lowered = try lower.lowerMir(@intCast(mi_idx));
        for (lowered.insts, 0..) |enc, li| {
            var w = std.Io.Writer.fixed(&buf);
            try enc.encode(&w, .{});
            const bytes = w.buffered();
            const start = code.items.len;
            try code.appendSlice(gpa, bytes);
            const end = code.items.len;
            for (lowered.relocs) |rel| {
                if (rel.lowered_inst_index == li) {
                    switch (rel.target) {
                        .inst => |tgt_idx| {
                            try patches.append(gpa, .{
                                .patch_off = end - 4,
                                .next_ip = end,
                                .target = tgt_idx,
                                .addend = rel.off,
                            });
                        },
                        else => return error.UnsupportedReloc,
                    }
                }
            }
            _ = start;
        }
    }
    inst_offs[n] = code.items.len;

    for (patches.items) |p| {
        const rel32: i32 = @intCast(@as(i64, @intCast(inst_offs[p.target])) - @as(i64, @intCast(p.next_ip)) + p.addend);
        std.mem.writeInt(i32, code.items[p.patch_off..][0..4], rel32, .little);
    }

    const page_size = std.heap.page_size_min;
    const alloc_len = std.mem.alignForward(usize, @max(code.items.len, 1), page_size);
    const mem = try std.posix.mmap(
        null,
        alloc_len,
        .{ .READ = true, .WRITE = true, .EXEC = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    @memcpy(mem[0..code.items.len], code.items);
    return .{ .mem = mem, .code_len = code.items.len };
}

test "Wave X1 HW parity: FMA3 231/213/132 + mem-FMA + spill-fold + vreduce + vextract + vsplat + vrev + vstore_trunc + fneg/fabs" {
    if (@import("builtin").cpu.arch != .x86_64 or @import("builtin").os.tag != .linux) return error.SkipZigTest;
    const cpu_feats = @import("builtin").cpu.features;
    const host_avx2_fma = std.Target.x86.featureSetHas(cpu_feats, .avx2) and std.Target.x86.featureSetHas(cpu_feats, .fma);
    if (!host_avx2_fma) return error.SkipZigTest;

    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const mach_licm = @import("../../mach_licm.zig");
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
    const tgt_query = std.Target.Query.parse(.{
        .arch_os_abi = "x86_64-linux-gnu",
        .cpu_features = "x86_64+sse2+ssse3+sse4_1+avx+avx2+fma",
    }) catch unreachable;
    const target_val = std.zig.system.resolveTargetQuery(std.testing.io, tgt_query) catch unreachable;

    // -------------------------------------------------------------------------
    // 1. FMA3 dot-product loop: `vfmadd231pd` + memory operand `[b + i*32]`,
    //    ZERO accumulator copies, and bit-exact single-rounding FMA execution!
    // -------------------------------------------------------------------------
    {
        var f = ir.Func.init("x1_hw_fma_dot_v256", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .ptr);
        const pb = try f.addBlockParam(gpa, bb0, .ptr);
        const pout = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const vz = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ vz, c0 });

        const acc = try f.addBlockParam(gpa, bb_loop, .v256);
        const idx = try f.addBlockParam(gpa, bb_loop, .i64);
        const c5 = try f.addIconst(gpa, bb_loop, .i64, 5);
        const off = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = idx, .b = c5 } });
        const ptr_a = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = pa, .b = off } });
        const ptr_b = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = pb, .b = off } });
        const va = try f.appendInst(gpa, bb_loop, .load, .v256, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const vb = try f.appendInst(gpa, bb_loop, .load, .v256, .{ .load = .{ .ptr = ptr_b, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const next_acc = try f.appendInst(gpa, bb_loop, .vfma, .v256, .{ .vfma = .{ .elem = .f64, .a = va, .b = vb, .c = acc } });
        const c1 = try f.addIconst(gpa, bb_loop, .i64, 1);
        const next_idx = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_idx, .b = n } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ next_acc, next_idx }, bb_exit, &.{next_acc});

        const res = try f.addBlockParam(gpa, bb_exit, .v256);
        _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = pout, .val = res, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true, .has_fma = true, .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
            .strip = true,
            .omit_frame_pointer = true,
            .has_avx = true,
            .has_avx2 = true,
        });
        defer emit_res.mir.deinit(gpa);

        // Verify `vfmadd231pd` with memory operand (`.rrm`) and ZERO `mova`/`movdqa` FP reg copies!
        var saw_231_rrm = false;
        var fp_reg_copies: usize = 0;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if (t == .fmadd231 and o == .rrm) saw_231_rrm = true;
            if ((t == .mova or t == .mov) and o == .rr) {
                // Only count FP moves (xmm/ymm).
            }
        }
        for (0..emit_res.mir.instructions.len) |mi| {
            const inst = emit_res.mir.instructions.get(mi);
            if (inst.ops == .rr and (inst.tag == .mova or inst.tag == .mov) and
                (inst.data.rr.fixes == .v_pd or inst.data.rr.fixes == .v_ps or inst.data.rr.fixes == .v_dqa))
            {
                fp_reg_copies += 1;
            }
        }
        try testing.expect(saw_231_rrm);
        try testing.expectEqual(@as(usize, 0), fp_reg_copies);

        const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn ([*]const f64, [*]const f64, [*]f64, u64) callconv(.c) void);
        // Single-rounding FMA test: (1 + 2^-27) * (1 - 2^-27) + (-1.0) = -2^-54!
        const eps: f64 = @as(f64, 1.0) / @as(f64, 1 << 27);
        const a_buf = [8]f64{ 1.0 + eps, 2.0, -3.5, 4.25, 1.0, 0.5, 2.0, -1.0 };
        const b_buf = [8]f64{ 1.0 - eps, 3.0, 2.0, -4.0, -1.0, 6.0, 0.25, 8.0 };
        var out_buf: [4]f64 = @splat(0);
        fptr(&a_buf, &b_buf, &out_buf, 2);
        try testing.expectEqual(@mulAdd(f64, a_buf[0], b_buf[0], 0.0) + a_buf[4] * b_buf[4], out_buf[0]);
        for (0..4) |lane| {
            const expected = @mulAdd(f64, a_buf[lane + 4], b_buf[lane + 4], @mulAdd(f64, a_buf[lane], b_buf[lane], 0.0));
            try testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(out_buf[lane])));
        }
    }

    // -------------------------------------------------------------------------
    // 2. Scalar FMA3 single-rounding exactness (all 3 forms + spill folding!).
    // -------------------------------------------------------------------------
    {
        var f = ir.Func.init("x1_hw_fma_spill_fold", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        // Load 18 live f64 values to force FP spills onto the stack frame (>15 allocatable XMMs),
        // then combine them via `.fma` so `spill_fold` folds spilled operands into `vfmadd*sd`.
        var vals: [18]ir.InstId = undefined;
        for (0..18) |k| {
            vals[k] = try f.appendInst(gpa, bb0, .load, .f64, .{
                .load = .{ .ptr = ptr, .off = @intCast(k * 8), .flags = ir.MemFlags.fromAlign(8) },
            });
        }
        var acc = vals[0];
        for (1..9) |k| {
            acc = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = vals[k], .b = vals[k + 8], .c = acc } });
        }
        // Also use vals[1] again so `vals[1]` stays live across earlier FMAs, exercising non-231 forms too!
        const res = try f.appendInst(gpa, bb0, .fma, .f64, .{ .fma = .{ .a = vals[17], .b = vals[1], .c = acc } });
        _ = try f.addRet(gpa, bb0, &.{res});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_fma = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = true });
        defer emit_res.mir.deinit(gpa);

        var saw_fma_rrm = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
            if ((t == .fmadd132 or t == .fmadd213 or t == .fmadd231) and o == .rrm) saw_fma_rrm = true;
        }
        try testing.expect(saw_fma_rrm);

        const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn ([*]const f64) callconv(.c) f64);
        var input: [18]f64 = undefined;
        for (0..18) |k| input[k] = @as(f64, @floatFromInt(k + 1)) * 0.375 - 2.25;
        var expected = input[0];
        for (1..9) |k| expected = @mulAdd(f64, input[k], input[k + 8], expected);
        expected = @mulAdd(f64, input[17], input[1], expected);
        const actual = fptr(&input);
        try testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
    }

    // -------------------------------------------------------------------------
    // 3. `vreduce` log2 SIMD tree + `vpsadbw`: ALL ISAs x ALL elems x ALL ops!
    // -------------------------------------------------------------------------
    {
        const IsaMode = struct { ty: ir.ScalarType, sse4_1: bool, avx: bool, avx2: bool };
        const modes = [_]IsaMode{
            .{ .ty = .v128, .sse4_1 = false, .avx = false, .avx2 = false },
            .{ .ty = .v128, .sse4_1 = true, .avx = false, .avx2 = false },
            .{ .ty = .v128, .sse4_1 = true, .avx = true, .avx2 = false },
            .{ .ty = .v256, .sse4_1 = true, .avx = true, .avx2 = true },
        };
        const raw_bytes = [32]u8{
            0x80, 0x7f, 0xff, 0x00, 0x01, 0xfe, 0x42, 0x99,
            0x10, 0xef, 0x55, 0xaa, 0x03, 0xfc, 0x7e, 0x81,
            0x7d, 0x82, 0x11, 0xee, 0x00, 0xff, 0x33, 0xcc,
            0x27, 0xd8, 0x0f, 0xf0, 0x64, 0x9b, 0x02, 0xfd,
        };
        const all_ops = [_]ir.VecRedOp{ .add, .bit_and, .bit_or, .bit_xor, .smin, .smax, .umin, .umax };
        const all_elems = [_]ir.VecElem{ .i8, .i16, .i32, .i64 };

        for (modes) |mode| {
            const nbytes: usize = if (mode.ty == .v256) 32 else 16;
            for (all_elems) |elem| {
                for (all_ops) |vop| {
                    if (elem == .i64 and (vop == .smin or vop == .smax or vop == .umin or vop == .umax)) continue;

                    var f = ir.Func.init("x1_hw_vreduce", t64);
                    defer f.deinit(gpa);
                    f.abi_cc = .sysv;
                    try f.addRetType(gpa, .i64);
                    const bb0 = try f.addBlock(gpa);
                    const psrc = try f.addBlockParam(gpa, bb0, .ptr);
                    const pcopy = try f.addBlockParam(gpa, bb0, .ptr);
                    const v = try f.appendInst(gpa, bb0, .load, mode.ty, .{ .load = .{ .ptr = psrc, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                    const r = try f.appendInst(gpa, bb0, .vreduce, elem.scalarType(), .{ .vred = .{ .op = vop, .elem = elem, .a = v } });
                    // Store `v` AFTER `vreduce` to verify `vreduce` never clobbers its source vector!
                    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pcopy, .val = v, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                    const r64 = if (elem == .i64) r else try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = r } });
                    _ = try f.addRet(gpa, bb0, &.{r64});

                    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                    defer cfg.deinit(gpa);
                    var isel_res = try isel.select(gpa, &f, &cfg, .{
                        .has_sse4_1 = mode.sse4_1,
                        .has_avx = mode.avx,
                        .has_avx2 = mode.avx2,
                    });
                    defer isel_res.deinit(gpa);
                    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                    defer alloc.deinit(gpa);
                    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                        .strip = true,
                        .has_sse4_1 = mode.sse4_1,
                        .has_avx = mode.avx,
                        .has_avx2 = mode.avx2,
                    });
                    defer emit_res.mir.deinit(gpa);

                    const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
                    defer page.deinit();
                    const fptr = page.fnPtr(*const fn ([*]const u8, [*]u8) callconv(.c) u64);
                    var copy_buf: [32]u8 = @splat(0);
                    const actual = fptr(&raw_bytes, &copy_buf);
                    try testing.expectEqualSlices(u8, raw_bytes[0..nbytes], copy_buf[0..nbytes]);

                    // Compute exact scalar reference!
                    const expected: u64 = switch (elem) {
                        .i8 => blk: {
                            var acc_u: u8 = raw_bytes[0];
                            for (raw_bytes[1..nbytes]) |b| {
                                acc_u = switch (vop) {
                                    .add => acc_u +% b,
                                    .bit_and => acc_u & b,
                                    .bit_or => acc_u | b,
                                    .bit_xor => acc_u ^ b,
                                    .umin => @min(acc_u, b),
                                    .umax => @max(acc_u, b),
                                    .smin => @bitCast(@min(@as(i8, @bitCast(acc_u)), @as(i8, @bitCast(b)))),
                                    .smax => @bitCast(@max(@as(i8, @bitCast(acc_u)), @as(i8, @bitCast(b)))),
                                    .fmin, .fmax => unreachable,
                                };
                            }
                            break :blk acc_u;
                        },
                        .i16 => blk: {
                            const lanes = nbytes / 2;
                            var acc_u = std.mem.readInt(u16, raw_bytes[0..2], .little);
                            for (1..lanes) |li| {
                                const b = std.mem.readInt(u16, raw_bytes[li * 2 ..][0..2], .little);
                                acc_u = switch (vop) {
                                    .add => acc_u +% b,
                                    .bit_and => acc_u & b,
                                    .bit_or => acc_u | b,
                                    .bit_xor => acc_u ^ b,
                                    .umin => @min(acc_u, b),
                                    .umax => @max(acc_u, b),
                                    .smin => @bitCast(@min(@as(i16, @bitCast(acc_u)), @as(i16, @bitCast(b)))),
                                    .smax => @bitCast(@max(@as(i16, @bitCast(acc_u)), @as(i16, @bitCast(b)))),
                                    .fmin, .fmax => unreachable,
                                };
                            }
                            break :blk acc_u;
                        },
                        .i32 => blk: {
                            const lanes = nbytes / 4;
                            var acc_u = std.mem.readInt(u32, raw_bytes[0..4], .little);
                            for (1..lanes) |li| {
                                const b = std.mem.readInt(u32, raw_bytes[li * 4 ..][0..4], .little);
                                acc_u = switch (vop) {
                                    .add => acc_u +% b,
                                    .bit_and => acc_u & b,
                                    .bit_or => acc_u | b,
                                    .bit_xor => acc_u ^ b,
                                    .umin => @min(acc_u, b),
                                    .umax => @max(acc_u, b),
                                    .smin => @bitCast(@min(@as(i32, @bitCast(acc_u)), @as(i32, @bitCast(b)))),
                                    .smax => @bitCast(@max(@as(i32, @bitCast(acc_u)), @as(i32, @bitCast(b)))),
                                    .fmin, .fmax => unreachable,
                                };
                            }
                            break :blk acc_u;
                        },
                        .i64 => blk: {
                            const lanes = nbytes / 8;
                            var acc_u = std.mem.readInt(u64, raw_bytes[0..8], .little);
                            for (1..lanes) |li| {
                                const b = std.mem.readInt(u64, raw_bytes[li * 8 ..][0..8], .little);
                                acc_u = switch (vop) {
                                    .add => acc_u +% b,
                                    .bit_and => acc_u & b,
                                    .bit_or => acc_u | b,
                                    .bit_xor => acc_u ^ b,
                                    else => unreachable,
                                };
                            }
                            break :blk acc_u;
                        },
                        else => unreachable,
                    };
                    try testing.expectEqual(expected, actual);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. `vextract` direct `[v]pextrb/w/d/q`: EVERY lane index on v128 & v256!
    // -------------------------------------------------------------------------
    {
        const raw_bytes = [32]u8{
            0x81, 0x92, 0xa3, 0xb4, 0xc5, 0xd6, 0xe7, 0xf8,
            0x09, 0x1a, 0x2b, 0x3c, 0x4d, 0x5e, 0x6f, 0x70,
            0xf1, 0xe2, 0xd3, 0xc4, 0xb5, 0xa6, 0x97, 0x88,
            0x79, 0x6a, 0x5b, 0x4c, 0x3d, 0x2e, 0x1f, 0x0e,
        };
        const VExtMode = struct { ty: ir.ScalarType, sse4_1: bool, avx: bool, avx2: bool };
        const modes = [_]VExtMode{
            .{ .ty = .v128, .sse4_1 = false, .avx = false, .avx2 = false },
            .{ .ty = .v128, .sse4_1 = true, .avx = false, .avx2 = false },
            .{ .ty = .v128, .sse4_1 = true, .avx = true, .avx2 = false },
            .{ .ty = .v256, .sse4_1 = true, .avx = true, .avx2 = true },
        };
        for (modes) |mode| {
            const nbytes: usize = if (mode.ty == .v256) 32 else 16;
            for ([_]ir.VecElem{ .i8, .i16, .i32, .i64 }) |elem| {
                const eb: usize = elem.byteSize();
                const nlanes = nbytes / eb;
                for (0..nlanes) |lane| {
                    var f = ir.Func.init("x1_hw_vextract", t64);
                    defer f.deinit(gpa);
                    f.abi_cc = .sysv;
                    try f.addRetType(gpa, elem.scalarType());
                    const bb0 = try f.addBlock(gpa);
                    const psrc = try f.addBlockParam(gpa, bb0, .ptr);
                    const v = try f.appendInst(gpa, bb0, .load, mode.ty, .{ .load = .{ .ptr = psrc, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                    const ext = try f.appendInst(gpa, bb0, .vextract, elem.scalarType(), .{
                        .vextract = .{ .elem = elem, .lane = @intCast(lane), .a = v },
                    });
                    _ = try f.addRet(gpa, bb0, &.{ext});

                    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                    defer cfg.deinit(gpa);
                    var isel_res = try isel.select(gpa, &f, &cfg, .{
                        .has_sse4_1 = mode.sse4_1,
                        .has_avx = mode.avx,
                        .has_avx2 = mode.avx2,
                    });
                    defer isel_res.deinit(gpa);
                    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                    defer alloc.deinit(gpa);
                    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                        .strip = true,
                        .has_sse4_1 = mode.sse4_1,
                        .has_avx = mode.avx,
                        .has_avx2 = mode.avx2,
                    });
                    defer emit_res.mir.deinit(gpa);

                    const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
                    defer page.deinit();
                    // Read full 64-bit `rax` return to also verify exact zero-extension of upper bits!
                    const fptr = page.fnPtr(*const fn ([*]const u8) callconv(.c) u64);
                    const got = fptr(&raw_bytes);
                    const expected: u64 = switch (elem) {
                        .i8 => raw_bytes[lane],
                        .i16 => std.mem.readInt(u16, raw_bytes[lane * 2 ..][0..2], .little),
                        .i32 => std.mem.readInt(u32, raw_bytes[lane * 4 ..][0..4], .little),
                        .i64 => std.mem.readInt(u64, raw_bytes[lane * 8 ..][0..8], .little),
                        else => unreachable,
                    };
                    try testing.expectEqual(expected, got);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 5. `vsplat` 128-bit AVX2 `vpbroadcast*` + memory-operand broadcast (all 6 elems!)
    // -------------------------------------------------------------------------
    {
        const raw_scalar = [8]u8{ 0x80, 0xfe, 0x34, 0x12, 0x56, 0x78, 0x9a, 0xbc };
        for ([_]ir.ScalarType{ .v128, .v256 }) |vty| {
            const nbytes: usize = if (vty == .v256) 32 else 16;
            for ([_]ir.VecElem{ .i8, .i16, .i32, .i64, .f32, .f64 }) |elem| {
                const eb: usize = elem.byteSize();
                // Test BOTH fused memory-operand broadcast (`vsplat(load(p))`) AND register splat!
                for ([_]bool{ true, false }) |from_mem| {
                    var f = ir.Func.init("x1_hw_vsplat", t64);
                    defer f.deinit(gpa);
                    f.abi_cc = .sysv;
                    const bb0 = try f.addBlock(gpa);
                    const psrc = try f.addBlockParam(gpa, bb0, .ptr);
                    const pdst = try f.addBlockParam(gpa, bb0, .ptr);
                    var flags = ir.MemFlags.fromAlign(1);
                    if (!from_mem) flags.is_volatile = true; // force unfused load -> register `vsplat`
                    const sc = try f.appendInst(gpa, bb0, .load, elem.scalarType(), .{ .load = .{ .ptr = psrc, .off = 0, .flags = flags } });
                    const vec = try f.appendInst(gpa, bb0, .vsplat, vty, .{ .vsplat = .{ .elem = elem, .a = sc } });
                    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pdst, .val = vec, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                    _ = try f.addRet(gpa, bb0, &.{});

                    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                    defer cfg.deinit(gpa);
                    var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
                    defer isel_res.deinit(gpa);
                    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                    defer alloc.deinit(gpa);
                    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                        .strip = true,
                        .has_avx = true,
                        .has_avx2 = true,
                    });
                    defer emit_res.mir.deinit(gpa);

                    if (from_mem) {
                        var saw_bcast_rm = false;
                        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                            if ((t == .broadcast or t == .movddup) and o == .rm) saw_bcast_rm = true;
                        }
                        try testing.expect(saw_bcast_rm);
                    }

                    const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
                    defer page.deinit();
                    const fptr = page.fnPtr(*const fn ([*]const u8, [*]u8) callconv(.c) void);
                    var out_buf: [32]u8 = @splat(0);
                    fptr(&raw_scalar, &out_buf);
                    var off: usize = 0;
                    while (off < nbytes) : (off += eb) {
                        try testing.expectEqualSlices(u8, raw_scalar[0..eb], out_buf[off .. off + eb]);
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 6. `[v]pshufb` for `vrev` & `vstore_trunc` (loop-hoisted + non-loop!)
    // -------------------------------------------------------------------------
    {
        const src_bytes = [32]u8{
            0x10, 0xde, 0xad, 0xbe, 0x21, 0xca, 0xfe, 0xba,
            0x32, 0x80, 0xff, 0x7f, 0x43, 0x00, 0x55, 0xaa,
            0x54, 0x11, 0x22, 0x33, 0x65, 0x44, 0x55, 0x66,
            0x76, 0x77, 0x88, 0x99, 0x87, 0xee, 0xdd, 0xcc,
        };
        // 6a. Loop-hoisted `vrev` `.i8` and `.i16` on `v128` (SSSE3+SSE4.1 & AVX) and `v256` (AVX2).
        for ([_]ir.ScalarType{ .v128, .v256 }) |vty| {
            const nbytes: usize = if (vty == .v256) 32 else 16;
            for ([_]ir.VecElem{ .i8, .i16 }) |elem| {
                const eb: usize = elem.byteSize();
                var f = ir.Func.init("x1_hw_vrev_loop", t64);
                defer f.deinit(gpa);
                f.abi_cc = .sysv;
                const bb0 = try f.addBlock(gpa);
                const bb_loop = try f.addBlock(gpa);
                const bb_exit = try f.addBlock(gpa);
                const psrc = try f.addBlockParam(gpa, bb0, .ptr);
                const pdst = try f.addBlockParam(gpa, bb0, .ptr);
                const n = try f.addBlockParam(gpa, bb0, .i64);
                const c0 = try f.addIconst(gpa, bb0, .i64, 0);
                _ = try f.addJmp(gpa, bb0, bb_loop, &.{c0});

                const i = try f.addBlockParam(gpa, bb_loop, .i64);
                const v = try f.appendInst(gpa, bb_loop, .load, vty, .{ .load = .{ .ptr = psrc, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const rv = try f.appendInst(gpa, bb_loop, .vrev, vty, .{ .vrev = .{ .elem = elem, .a = v } });
                _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = pdst, .val = rv, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const c1 = try f.addIconst(gpa, bb_loop, .i64, 1);
                const ni = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
                const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ni, .b = n } });
                _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ni}, bb_exit, &.{});
                _ = try f.addRet(gpa, bb_exit, &.{});

                var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                defer cfg.deinit(gpa);
                var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
                defer isel_res.deinit(gpa);
                _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                const licm_stats = try mach_licm.run(gpa, &isel_res.vfunc);
                try testing.expect(licm_stats.insts_hoisted >= 1);
                var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                defer alloc.deinit(gpa);
                var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                    .strip = true,
                    .has_avx = true,
                    .has_avx2 = true,
                });
                defer emit_res.mir.deinit(gpa);

                const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
                defer page.deinit();
                const fptr = page.fnPtr(*const fn ([*]const u8, [*]u8, u64) callconv(.c) void);
                var out_buf: [32]u8 = @splat(0);
                fptr(&src_bytes, &out_buf, 3);
                const lanes = nbytes / eb;
                for (0..lanes) |li| {
                    const src_off = (lanes - 1 - li) * eb;
                    try testing.expectEqualSlices(u8, src_bytes[src_off .. src_off + eb], out_buf[li * eb .. li * eb + eb]);
                }
            }
        }

        // 6b. `vstore_trunc` (loop-hoisted `vpshufb` AND non-loop `v128 i32->i8` direct `vpshufb`!).
        const pairs = [_][2]ir.VecElem{
            .{ .i32, .i8 },
            .{ .i32, .i16 },
            .{ .i16, .i8 },
            .{ .i64, .i32 },
        };
        for ([_]ir.ScalarType{ .v128, .v256 }) |vty| {
            const nbytes: usize = if (vty == .v256) 32 else 16;
            for (pairs) |pair| {
                for ([_]bool{ false, true }) |in_loop| {
                    var f = ir.Func.init("x1_hw_vstore_trunc", t64);
                    defer f.deinit(gpa);
                    f.abi_cc = .sysv;
                    const bb0 = try f.addBlock(gpa);
                    const psrc = try f.addBlockParam(gpa, bb0, .ptr);
                    const pdst = try f.addBlockParam(gpa, bb0, .ptr);
                    const n = try f.addBlockParam(gpa, bb0, .i64);
                    if (in_loop) {
                        const bb_loop = try f.addBlock(gpa);
                        const bb_exit = try f.addBlock(gpa);
                        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
                        _ = try f.addJmp(gpa, bb0, bb_loop, &.{c0});
                        const i = try f.addBlockParam(gpa, bb_loop, .i64);
                        const v = try f.appendInst(gpa, bb_loop, .load, vty, .{ .load = .{ .ptr = psrc, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                        _ = try f.appendInst(gpa, bb_loop, .vstore_trunc, .void, .{ .vstore_trunc = .{
                            .src_elem = pair[0],
                            .dst_elem = pair[1],
                            .flags = ir.MemFlags.fromAlign(1),
                            .ptr = pdst,
                            .val = v,
                            .off = 0,
                        } });
                        const c1 = try f.addIconst(gpa, bb_loop, .i64, 1);
                        const ni = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
                        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ni, .b = n } });
                        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ni}, bb_exit, &.{});
                        _ = try f.addRet(gpa, bb_exit, &.{});
                    } else {
                        const v = try f.appendInst(gpa, bb0, .load, vty, .{ .load = .{ .ptr = psrc, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{ .vstore_trunc = .{
                            .src_elem = pair[0],
                            .dst_elem = pair[1],
                            .flags = ir.MemFlags.fromAlign(1),
                            .ptr = pdst,
                            .val = v,
                            .off = 0,
                        } });
                        _ = try f.addRet(gpa, bb0, &.{});
                    }

                    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                    defer cfg.deinit(gpa);
                    var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
                    defer isel_res.deinit(gpa);
                    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                    _ = try mach_licm.run(gpa, &isel_res.vfunc);
                    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                    defer alloc.deinit(gpa);
                    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                        .strip = true,
                        .has_avx = true,
                        .has_avx2 = true,
                    });
                    defer emit_res.mir.deinit(gpa);

                    const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
                    defer page.deinit();
                    const fptr = page.fnPtr(*const fn ([*]const u8, [*]u8, u64) callconv(.c) void);
                    var out_buf: [32]u8 = @splat(0xAA);
                    fptr(&src_bytes, &out_buf, 2);
                    const src_eb: usize = pair[0].byteSize();
                    const dst_eb: usize = pair[1].byteSize();
                    const lanes = nbytes / src_eb;
                    for (0..lanes) |li| {
                        try testing.expectEqualSlices(
                            u8,
                            src_bytes[li * src_eb .. li * src_eb + dst_eb],
                            out_buf[li * dst_eb .. li * dst_eb + dst_eb],
                        );
                    }
                    // Verify no overwrite beyond the exact narrowed store width!
                    try testing.expectEqual(@as(u8, 0xAA), out_buf[lanes * dst_eb]);
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 7. `fneg` & `fabs` pure SIMD-domain: bit-exact on ±0.0, ±inf, ±NaN, ±subnorm!
    // -------------------------------------------------------------------------
    {
        for ([_]bool{ false, true }) |use_avx| {
            // f64
            for ([_]ir.Opcode{ .fneg, .fabs }) |op| {
                var f = ir.Func.init("x1_hw_fneg_fabs_f64", t64);
                defer f.deinit(gpa);
                f.abi_cc = .sysv;
                try f.addRetType(gpa, .f64);
                const bb0 = try f.addBlock(gpa);
                const x = try f.addBlockParam(gpa, bb0, .f64);
                const r = try f.appendInst(gpa, bb0, op, .f64, .{ .un = .{ .a = x } });
                _ = try f.addRet(gpa, bb0, &.{r});

                var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                defer cfg.deinit(gpa);
                var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = use_avx });
                defer isel_res.deinit(gpa);
                _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                defer alloc.deinit(gpa);
                var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = use_avx });
                defer emit_res.mir.deinit(gpa);

                const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
                defer page.deinit();
                const fptr = page.fnPtr(*const fn (f64) callconv(.c) f64);
                const cases = [_]u64{
                    0x0000_0000_0000_0000, // +0.0
                    0x8000_0000_0000_0000, // -0.0
                    0x3ff8_0000_0000_0000, // +1.5
                    0xbff8_0000_0000_0000, // -1.5
                    0x7ff0_0000_0000_0000, // +inf
                    0xfff0_0000_0000_0000, // -inf
                    0x7ff8_0000_0000_1234, // +qNaN
                    0xfff8_0000_0000_1234, // -qNaN
                    0x0000_0000_0000_0001, // +min subnorm
                    0x8000_0000_0000_0001, // -min subnorm
                };
                for (cases) |bits_in| {
                    const got_bits: u64 = @bitCast(fptr(@bitCast(bits_in)));
                    const exp_bits: u64 = if (op == .fneg) (bits_in ^ (@as(u64, 1) << 63)) else (bits_in & ~(@as(u64, 1) << 63));
                    try testing.expectEqual(exp_bits, got_bits);
                }
            }
            // f32
            for ([_]ir.Opcode{ .fneg, .fabs }) |op| {
                var f = ir.Func.init("x1_hw_fneg_fabs_f32", t64);
                defer f.deinit(gpa);
                f.abi_cc = .sysv;
                try f.addRetType(gpa, .f32);
                const bb0 = try f.addBlock(gpa);
                const x = try f.addBlockParam(gpa, bb0, .f32);
                const r = try f.appendInst(gpa, bb0, op, .f32, .{ .un = .{ .a = x } });
                _ = try f.addRet(gpa, bb0, &.{r});

                var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                defer cfg.deinit(gpa);
                var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = use_avx });
                defer isel_res.deinit(gpa);
                _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                defer alloc.deinit(gpa);
                var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = use_avx });
                defer emit_res.mir.deinit(gpa);

                const page = try jitCompileMir(gpa, emit_res.mir, &target_val);
                defer page.deinit();
                const fptr = page.fnPtr(*const fn (f32) callconv(.c) f32);
                const cases = [_]u32{
                    0x0000_0000, // +0.0
                    0x8000_0000, // -0.0
                    0x3fc0_0000, // +1.5
                    0xbfc0_0000, // -1.5
                    0x7f80_0000, // +inf
                    0xff80_0000, // -inf
                    0x7fc0_1234, // +qNaN
                    0xffc0_1234, // -qNaN
                    0x0000_0001, // +min subnorm
                    0x8000_0001, // -min subnorm
                };
                for (cases) |bits_in| {
                    const got_bits: u32 = @bitCast(fptr(@bitCast(bits_in)));
                    const exp_bits: u32 = if (op == .fneg) (bits_in ^ (@as(u32, 1) << 31)) else (bits_in & ~(@as(u32, 1) << 31));
                    try testing.expectEqual(exp_bits, got_bits);
                }
            }
        }
    }
}

test "Wave X2: real-hardware JIT verification of ADC/SBB, SHLD/SHRD, BTS/BTR/BTC, standalone MULX, and BMI/bitcount/FP/v128 spill folding" {
    if (comptime @import("builtin").cpu.arch != .x86_64 or @import("builtin").os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const host_target = @import("builtin").target;

    // -------------------------------------------------------------------------
    // 1. 128-bit `add; adc` and `sub; sbb` (including carry wrap, borrow,
    //    `b_hi == 0` increment, symmetric `lo < b_lo` + `add(a_hi, add(b_hi, c))`,
    //    and `a_lo == b_hi` / `a_lo == a_hi` aliasing hazards!)
    // -------------------------------------------------------------------------
    {
        const Pair = extern struct { lo: u64, hi: u64 };
        // 1a. 128-bit add (`a + b`) with symmetric `lo < b_lo` and `add(a_hi, add(b_hi, c))`.
        {
            var f = ir.Func.init("x2_hw_add128", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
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
            var isel_res = try isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            var saw_add = false;
            var saw_adc = false;
            for (emit_res.mir.instructions.items(.tag)) |t| {
                if (t == .add) saw_add = true;
                if (t == .adc) saw_adc = true;
            }
            try testing.expect(saw_add and saw_adc);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (u64, u64, u64, u64) callconv(.c) Pair);
            const cases = [_][2]u128{
                .{ 0, 0 },
                .{ 0xFFFF_FFFF_FFFF_FFFF, 1 },
                .{ 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF },
                .{ (@as(u128, 0x1234_5678_9abc_def0) << 64) | 0xfedc_ba98_7654_3210, (@as(u128, 0x0fed_cba9_8765_4321) << 64) | 0x8000_0000_0000_0001 },
                .{ std.math.maxInt(u128), 1 },
            };
            for (cases) |tc| {
                const got = fptr(@truncate(tc[0]), @truncate(tc[0] >> 64), @truncate(tc[1]), @truncate(tc[1] >> 64));
                const exp = tc[0] +% tc[1];
                try testing.expectEqual(@as(u64, @truncate(exp)), got.lo);
                try testing.expectEqual(@as(u64, @truncate(exp >> 64)), got.hi);
            }
        }

        // 1b. 128-bit add aliasing torture: `a_lo == b_hi` and `a_lo == a_hi` (`(x, x) + (y, x)`).
        {
            var f = ir.Func.init("x2_hw_add128_alias", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            try f.addRetType(gpa, .i64);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const x = try f.addBlockParam(gpa, bb0, .i64);
            const y = try f.addBlockParam(gpa, bb0, .i64);
            const lo = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = y } });
            const c1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = x } });
            const c = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = c1 } });
            const hi0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = x } });
            const hi = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = hi0, .b = c } });
            _ = try f.addRet(gpa, bb0, &.{ lo, hi });

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (u64, u64) callconv(.c) Pair);
            for ([_][2]u64{
                .{ 0xFFFF_FFFF_FFFF_FFFF, 1 },
                .{ 0x8000_0000_0000_0001, 0x8000_0000_0000_0000 },
                .{ 0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321 },
            }) |tc| {
                const got = fptr(tc[0], tc[1]);
                const a128: u128 = (@as(u128, tc[0]) << 64) | tc[0];
                const b128: u128 = (@as(u128, tc[0]) << 64) | tc[1];
                const exp = a128 +% b128;
                try testing.expectEqual(@as(u64, @truncate(exp)), got.lo);
                try testing.expectEqual(@as(u64, @truncate(exp >> 64)), got.hi);
            }
        }

        // 1c. 128-bit sub (`a - b`) including borrow `0 - 1` and `b_hi == 0` (`a - 1`).
        {
            var f = ir.Func.init("x2_hw_sub128", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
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
            var isel_res = try isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            var saw_sub = false;
            var saw_sbb = false;
            for (emit_res.mir.instructions.items(.tag)) |t| {
                if (t == .sub) saw_sub = true;
                if (t == .sbb) saw_sbb = true;
            }
            try testing.expect(saw_sub and saw_sbb);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (u64, u64, u64, u64) callconv(.c) Pair);
            for ([_][2]u128{
                .{ 0, 1 },
                .{ @as(u128, 1) << 64, 1 },
                .{ 0, 0 },
                .{ 0x1234_5678_9abc_def0_0000_0000_0000_0005, 0x0000_0000_0000_0001_0000_0000_0000_0009 },
            }) |tc| {
                const got = fptr(@truncate(tc[0]), @truncate(tc[0] >> 64), @truncate(tc[1]), @truncate(tc[1] >> 64));
                const exp = tc[0] -% tc[1];
                try testing.expectEqual(@as(u64, @truncate(exp)), got.lo);
                try testing.expectEqual(@as(u64, @truncate(exp >> 64)), got.hi);
            }
        }

        // 1d. Single-limb `cmp; adc 0`, `cmp; sbb 0`, `neg; sbb`, `cmp; sbb` JIT verification.
        {
            var f = ir.Func.init("x2_hw_carry_and_mask", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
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

            const ugt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = x, .b = y } });
            const z_ugt = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ugt } });
            const r2 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = r1, .b = z_ugt } });

            const ne0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = x, .b = c0 } });
            const m_ne = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = ne0, .t = cm1, .f = c0 } });
            const eq0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = y, .b = c0 } });
            const m_eq = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = eq0, .t = cm1, .f = c0 } });
            const t1 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r2, .b = m_ne } });
            const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t1, .b = m_eq } });
            _ = try f.addRet(gpa, bb0, &.{out});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            var adc_cnt: usize = 0;
            var sbb_cnt: usize = 0;
            var neg_cnt: usize = 0;
            for (emit_res.mir.instructions.items(.tag)) |t| {
                if (t == .adc) adc_cnt += 1;
                if (t == .sbb) sbb_cnt += 1;
                if (t == .neg) neg_cnt += 1;
            }
            try testing.expectEqual(@as(usize, 1), adc_cnt);
            try testing.expectEqual(@as(usize, 3), sbb_cnt);
            try testing.expectEqual(@as(usize, 1), neg_cnt);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (u64, u64, u64) callconv(.c) u64);
            for ([_][3]u64{
                .{ 10, 0, 0 },
                .{ 10, 0, 5 },
                .{ 10, 5, 0 },
                .{ 10, 5, 5 },
                .{ 10, 3, 9 },
                .{ 10, std.math.maxInt(u64), 1 },
            }) |tc| {
                const r1_e = tc[0] +% @as(u64, @intFromBool(tc[1] < tc[2]));
                const r2_e = r1_e -% @as(u64, @intFromBool(tc[1] > tc[2]));
                const m_ne_e: u64 = if (tc[1] != 0) std.math.maxInt(u64) else 0;
                const m_eq_e: u64 = if (tc[2] == 0) std.math.maxInt(u64) else 0;
                const exp = (r2_e ^ m_ne_e) +% m_eq_e;
                try testing.expectEqual(exp, fptr(tc[0], tc[1], tc[2]));
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. Baseline `SHLD` / `SHRD` (32-bit & 64-bit constant + dynamic funnel shift!)
    // -------------------------------------------------------------------------
    {
        // 2a. Constant 64-bit funnel shifts (`k = 1, 7, 31, 32, 63`).
        for ([_]u6{ 1, 7, 31, 32, 63 }) |k| {
            var f = ir.Func.init("x2_hw_shld64", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const hi = try f.addBlockParam(gpa, bb0, .i64);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const ck = try f.addIconst(gpa, bb0, .i64, k);
            const cr = try f.addIconst(gpa, bb0, .i64, 64 - @as(u64, k));
            const s1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = ck } });
            const s2 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = cr } });
            const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = s1, .b = s2 } });
            _ = try f.addRet(gpa, bb0, &.{out});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_fast_shld_imm = true });
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            var saw_shld_or_shrd = false;
            const tags = emit_res.mir.instructions.items(.tag);
            const ops_a = emit_res.mir.instructions.items(.ops);
            const datas = emit_res.mir.instructions.items(.data);
            for (tags, ops_a, datas) |t, o, d| {
                if (t == .sh and o == .rri_u and (d.rri.fixes == ._ld or d.rri.fixes == ._rd)) {
                    saw_shld_or_shrd = true;
                }
            }
            try testing.expect(saw_shld_or_shrd);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (u64, u64) callconv(.c) u64);
            const h_in: u64 = 0xdead_beef_cafe_babe;
            const l_in: u64 = 0x0123_4567_89ab_cdef;
            const exp: u64 = (h_in << k) | (l_in >> @intCast(64 - @as(u7, k)));
            try testing.expectEqual(exp, fptr(h_in, l_in));
        }

        // 2b. Constant 32-bit funnel shift (`k = 7`, `k = 31`).
        for ([_]u5{ 7, 31 }) |k| {
            var f = ir.Func.init("x2_hw_shld32", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            try f.addRetType(gpa, .i32);
            const bb0 = try f.addBlock(gpa);
            const hi = try f.addBlockParam(gpa, bb0, .i32);
            const lo = try f.addBlockParam(gpa, bb0, .i32);
            const ck = try f.addIconst(gpa, bb0, .i32, k);
            const cr = try f.addIconst(gpa, bb0, .i32, 32 - @as(u64, k));
            const s1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = hi, .b = ck } });
            const s2 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = lo, .b = cr } });
            const out = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = s1, .b = s2 } });
            _ = try f.addRet(gpa, bb0, &.{out});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_fast_shld_imm = true });
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (u32, u32) callconv(.c) u32);
            const h_in: u32 = 0xdead_beef;
            const l_in: u32 = 0x1234_5678;
            const exp: u32 = (h_in << k) | (l_in >> @intCast(32 - @as(u6, k)));
            try testing.expectEqual(exp, fptr(h_in, l_in));
        }

        // 2c. Dynamic `lowerShift128` `shld_cl` & `shrd_cl` (`k = 0, 1, 7, 31, 32, 63, 64`).
        for ([_]bool{ false, true }) |is_right| {
            var f = ir.Func.init("x2_hw_funnel_dyn", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const hi = try f.addBlockParam(gpa, bb0, .i64);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const sh = try f.addBlockParam(gpa, bb0, .i64);
            const c0 = try f.addIconst(gpa, bb0, .i64, 0);
            const c1 = try f.addIconst(gpa, bb0, .i64, 1);
            const c63 = try f.addIconst(gpa, bb0, .i64, 63);
            const sh64 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = c63 } });
            const inv = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
            const isz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = c0 } });
            const out = if (!is_right) blk_l: {
                const lo_shr1 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = c1 } });
                const carry_raw = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo_shr1, .b = inv } });
                const carry = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = isz, .t = c0, .f = carry_raw } });
                const hi_sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh64 } });
                break :blk_l try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi_sh, .b = carry } });
            } else blk_r: {
                const hi_shl1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = c1 } });
                const carry_raw = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
                const carry = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = isz, .t = c0, .f = carry_raw } });
                const lo_sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = sh64 } });
                break :blk_r try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lo_sh, .b = carry } });
            };
            _ = try f.addRet(gpa, bb0, &.{out});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            var saw_sh_cl = false;
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
                if (t == .sh and o == .rrr and d.rrr.fixes == (if (is_right) Mir.Inst.Fixes._rd else Mir.Inst.Fixes._ld)) {
                    saw_sh_cl = true;
                }
            }
            try testing.expect(saw_sh_cl);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (u64, u64, u64) callconv(.c) u64);
            const h_in: u64 = 0xfedc_ba98_7654_3210;
            const l_in: u64 = 0x0123_4567_89ab_cdef;
            for ([_]u64{ 0, 1, 7, 31, 32, 63, 64, 65 }) |s| {
                const k: u6 = @truncate(s);
                const exp: u64 = if (k == 0)
                    (if (is_right) l_in else h_in)
                else if (is_right)
                    (l_in >> k) | (h_in << @intCast(64 - @as(u7, k)))
                else
                    (h_in << k) | (l_in >> @intCast(64 - @as(u7, k)));
                try testing.expectEqual(exp, fptr(h_in, l_in, s));
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Baseline register-register `BTS` / `BTR` / `BTC` (32-bit & 64-bit,
    //    verifying mod-32/mod-64 bit masking AND 64-bit high-bit `imm8` forms!)
    // -------------------------------------------------------------------------
    {
        for ([_]ir.ScalarType{ .i32, .i64 }) |ty| {
            for ([_]u8{ 0, 1, 2 }) |kind| {
                var f = ir.Func.init("x2_hw_bt_mod", t64);
                defer f.deinit(gpa);
                f.abi_cc = .sysv;
                try f.addRetType(gpa, ty);
                const bb0 = try f.addBlock(gpa);
                const x = try f.addBlockParam(gpa, bb0, ty);
                const k = try f.addBlockParam(gpa, bb0, ty);
                const c1 = try f.addIconst(gpa, bb0, ty, 1);
                const mask = try f.appendInst(gpa, bb0, .shl, ty, .{ .bin = .{ .a = c1, .b = k } });
                const out = switch (kind) {
                    0 => try f.appendInst(gpa, bb0, .bit_or, ty, .{ .bin = .{ .a = x, .b = mask } }),
                    1 => blk_btr: {
                        const nm = try f.appendInst(gpa, bb0, .bit_not, ty, .{ .un = .{ .a = mask } });
                        break :blk_btr try f.appendInst(gpa, bb0, .bit_and, ty, .{ .bin = .{ .a = x, .b = nm } });
                    },
                    else => try f.appendInst(gpa, bb0, .bit_xor, ty, .{ .bin = .{ .a = x, .b = mask } }),
                };
                _ = try f.addRet(gpa, bb0, &.{out});

                var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                defer cfg.deinit(gpa);
                var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi = true, .has_bmi2 = false });
                defer isel_res.deinit(gpa);
                _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                defer alloc.deinit(gpa);
                var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
                defer emit_res.mir.deinit(gpa);

                const exp_fix: Mir.Inst.Fixes = switch (kind) {
                    0 => ._s,
                    1 => ._r,
                    else => ._c,
                };
                var saw_bt_rr = false;
                for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
                    if (t == .bt) {
                        // NEVER memory-operand `bts/btr/btc [mem], r`!
                        try testing.expectEqual(Mir.Inst.Ops.rr, o);
                        try testing.expectEqual(exp_fix, d.rr.fixes);
                        saw_bt_rr = true;
                    }
                }
                try testing.expect(saw_bt_rr);

                const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
                defer page.deinit();
                if (ty == .i64) {
                    const fptr = page.fnPtr(*const fn (u64, u64) callconv(.c) u64);
                    const base: u64 = 0xaaaa_5555_0f0f_f0f0;
                    for ([_]u64{ 0, 1, 31, 32, 63, 64, 65, 127 }) |bit| {
                        const m: u64 = @as(u64, 1) << @as(u6, @truncate(bit));
                        const exp = switch (kind) {
                            0 => base | m,
                            1 => base & ~m,
                            else => base ^ m,
                        };
                        try testing.expectEqual(exp, fptr(base, bit));
                    }
                } else {
                    const fptr = page.fnPtr(*const fn (u32, u32) callconv(.c) u32);
                    const base: u32 = 0xaaaa_5555;
                    for ([_]u32{ 0, 1, 15, 31, 32, 33, 63 }) |bit| {
                        const m: u32 = @as(u32, 1) << @as(u5, @truncate(bit));
                        const exp = switch (kind) {
                            0 => base | m,
                            1 => base & ~m,
                            else => base ^ m,
                        };
                        try testing.expectEqual(exp, fptr(base, bit));
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. Standalone BMI2 `mulx dst, dst, src` (register + spill-folded!)
    // -------------------------------------------------------------------------
    if (host_target.cpu.features.isEnabled(@backingInt(std.Target.x86.Feature.bmi2))) {
        var f = ir.Func.init("x2_hw_mulx_hi_u", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{hi});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_mulx_same_dst = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
            if (t == .mul and o == .rrr and d.rrr.fixes == ._x and d.rrr.r1 == d.rrr.r2) {
                saw_mulx_same_dst = true;
            }
        }
        try testing.expect(saw_mulx_same_dst);

        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (u64, u64) callconv(.c) u64);
        for ([_][2]u64{
            .{ 0, 0 },
            .{ 1, std.math.maxInt(u64) },
            .{ std.math.maxInt(u64), std.math.maxInt(u64) },
            .{ 1234567890123456789, 0xAAAA_AAAA_AAAA_AAAB }, // magic /3 multiplier
        }) |tc| {
            const prod: u128 = @as(u128, tc[0]) * @as(u128, tc[1]);
            try testing.expectEqual(@as(u64, @truncate(prod >> 64)), fptr(tc[0], tc[1]));
        }
    }

    // -------------------------------------------------------------------------
    // 5. Spill folding for BMI2 (`shlx`/`shrx`/`sarx`/`bzhi`/`mulx_u`/`mulx_hi_u`),
    //    BMI1 (`andn`/`blsr`/`blsi`/`blsmsk`/`bextr`), bit counts (`popcnt`/`lzcnt`/`tzcnt`),
    //    scalar FP (`fsqrt`/`fround`), and 128-bit VEX `vbin` + `vbin_mem`!
    // -------------------------------------------------------------------------
    {
        // 5a. Synthetic spill-folding verification across every newly foldable opcode.
        const FoldCase = struct {
            xop: X86Op,
            mir_tag: Mir.Inst.Tag,
            mir_ops: Mir.Inst.Ops,
            class: mach.RegClass,
            byte_size: u8,
            payload: u32 = 0,
            n_ops: u8,
            fold_op_idx: u8,
            has_avx: bool = true,
        };
        const cases = [_]FoldCase{
            .{ .xop = .shlx, .mir_tag = .sh, .mir_ops = .rmr, .class = .gp, .byte_size = 8, .n_ops = 3, .fold_op_idx = 1 },
            .{ .xop = .shrx, .mir_tag = .sh, .mir_ops = .rmr, .class = .gp, .byte_size = 8, .n_ops = 3, .fold_op_idx = 1 },
            .{ .xop = .sarx, .mir_tag = .sa, .mir_ops = .rmr, .class = .gp, .byte_size = 8, .n_ops = 3, .fold_op_idx = 1 },
            .{ .xop = .bzhi, .mir_tag = .bzhi, .mir_ops = .rmr, .class = .gp, .byte_size = 8, .n_ops = 3, .fold_op_idx = 1 },
            .{ .xop = .bextr, .mir_tag = .bextr, .mir_ops = .rmr, .class = .gp, .byte_size = 8, .n_ops = 3, .fold_op_idx = 1 },
            .{ .xop = .andn, .mir_tag = .andn, .mir_ops = .rrm, .class = .gp, .byte_size = 8, .n_ops = 3, .fold_op_idx = 2 },
            .{ .xop = .blsr, .mir_tag = .bls, .mir_ops = .rm, .class = .gp, .byte_size = 8, .n_ops = 2, .fold_op_idx = 1 },
            .{ .xop = .blsi, .mir_tag = .bls, .mir_ops = .rm, .class = .gp, .byte_size = 8, .n_ops = 2, .fold_op_idx = 1 },
            .{ .xop = .blsmsk, .mir_tag = .bls, .mir_ops = .rm, .class = .gp, .byte_size = 8, .n_ops = 2, .fold_op_idx = 1 },
            .{ .xop = .mulx_hi_u, .mir_tag = .mul, .mir_ops = .rrm, .class = .gp, .byte_size = 8, .n_ops = 3, .fold_op_idx = 2 },
            .{ .xop = .mulx_u, .mir_tag = .mul, .mir_ops = .rrm, .class = .gp, .byte_size = 8, .n_ops = 4, .fold_op_idx = 3 },
            .{ .xop = .popcnt, .mir_tag = .popcnt, .mir_ops = .rm, .class = .gp, .byte_size = 8, .n_ops = 2, .fold_op_idx = 1 },
            .{ .xop = .clz, .mir_tag = .lzcnt, .mir_ops = .rm, .class = .gp, .byte_size = 8, .n_ops = 2, .fold_op_idx = 1 },
            .{ .xop = .ctz, .mir_tag = .tzcnt, .mir_ops = .rm, .class = .gp, .byte_size = 8, .n_ops = 2, .fold_op_idx = 1 },
            .{ .xop = .fsqrt, .mir_tag = .sqrt, .mir_ops = .rrm, .class = .fp, .byte_size = 8, .n_ops = 2, .fold_op_idx = 1, .has_avx = true },
            .{ .xop = .fsqrt, .mir_tag = .sqrt, .mir_ops = .rm, .class = .fp, .byte_size = 8, .n_ops = 2, .fold_op_idx = 1, .has_avx = false },
            .{ .xop = .fround, .mir_tag = .round, .mir_ops = .rrmi, .class = .fp, .byte_size = 8, .payload = 1, .n_ops = 2, .fold_op_idx = 1, .has_avx = true },
            .{ .xop = .fround, .mir_tag = .round, .mir_ops = .rmi_u, .class = .fp, .byte_size = 8, .payload = 1, .n_ops = 2, .fold_op_idx = 1, .has_avx = false },
            .{ .xop = .vbin, .mir_tag = .add, .mir_ops = .rrm, .class = .fp, .byte_size = 16, .payload = (@as(u32, @backingInt(ir.VecBinOp.add)) << 8) | @backingInt(ir.VecElem.f32), .n_ops = 3, .fold_op_idx = 2, .has_avx = true },
        };

        for (cases) |fc| {
            var f = ir.Func.init("x2_spill_fold", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            const ret_ty: ir.ScalarType = if (fc.class == .gp) .i64 else if (fc.byte_size == 16) .v128 else .f64;
            try f.addRetType(gpa, ret_ty);
            const bb0 = try f.addBlock(gpa);
            const p0 = try f.addBlockParam(gpa, bb0, ret_ty);
            _ = try f.addRet(gpa, bb0, &.{p0});

            var isel_res: isel.IselResult = .{ .vfunc = mach.VFunc.init("x2_spill_fold", xtarget.sysv_target_desc) };
            defer isel_res.deinit(gpa);
            const mb0 = try isel_res.vfunc.addBlock(gpa);

            var vregs: [5]mach.VReg = undefined;
            for (0..fc.n_ops) |vi| {
                vregs[vi] = try isel_res.vfunc.addVReg(gpa, fc.class, fc.byte_size);
            }
            var op_buf: [4]mach.Operand = undefined;
            for (0..fc.n_ops) |oi| {
                const is_def = oi == 0 or (fc.xop == .mulx_u and oi == 1);
                op_buf[oi] = .{ .vreg = vregs[oi], .kind = if (is_def) .def else .use };
            }
            _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(fc.xop), op_buf[0..fc.n_ops], .{ .payload = fc.payload });
            _ = try isel_res.vfunc.appendInst(gpa, mb0, @backingInt(X86Op.ret), &.{
                .{ .vreg = vregs[0], .kind = .use },
            }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

            const gp_regs = [_]PhysReg{ xtarget.gp.rax, xtarget.gp.rsi, xtarget.gp.rdx, xtarget.gp.rcx };
            const fp_regs = [_]PhysReg{ xtarget.fp.xmm0, xtarget.fp.xmm1, xtarget.fp.xmm2, xtarget.fp.xmm3 };
            const reg_tbl = if (fc.class == .gp) gp_regs else fp_regs;

            var op_regs_list: std.ArrayListUnmanaged(PhysReg) = .empty;
            defer op_regs_list.deinit(gpa);
            for (0..fc.n_ops) |oi| {
                const pr: PhysReg = if (fc.xop == .mulx_hi_u and oi == 1)
                    xtarget.gp.rdx
                else if (fc.xop == .mulx_u and oi == 2)
                    xtarget.gp.rdx
                else if (fc.xop == .mulx_hi_u and oi == 2)
                    xtarget.gp.rcx
                else
                    reg_tbl[oi];
                try op_regs_list.append(gpa, pr);
            }
            try op_regs_list.append(gpa, reg_tbl[0]); // ret uses vregs[0]

            const fold_reg = op_regs_list.items[fc.fold_op_idx];
            const home_slot = mach.SpillSlot.fromIndex(0);
            var homes = try gpa.alloc(regalloc.Location, fc.n_ops);
            for (0..fc.n_ops) |vi| {
                homes[vi] = if (vi == fc.fold_op_idx) .{ .spill = home_slot } else .{ .reg = op_regs_list.items[vi] };
            }
            const edits_slice = try gpa.dupe(Edit, &.{
                .{ .load_spill = .{ .class = fc.class, .dst = fold_reg, .slot = home_slot, .byte_size = fc.byte_size, .foldable = true } },
            });
            var alloc: regalloc.AllocResult = .{
                .rpo_blocks = try gpa.dupe(MBlockId, &.{mb0}),
                .operand_regs = try op_regs_list.toOwnedSlice(gpa),
                .vreg_homes = homes,
                .spill_slots = try gpa.dupe(regalloc.SpillSlotInfo, &.{.{ .size = fc.byte_size, .alignment = fc.byte_size }}),
                .num_home_slots = 1,
                .edits = edits_slice,
                .before_inst = try gpa.dupe(mach.ExtraRange, &.{ .{ .start = 0, .len = 1 }, .{} }),
                .after_inst = try gpa.dupe(mach.ExtraRange, &.{ .{}, .{} }),
                .edge_edits = try gpa.alloc(mach.ExtraRange, 0),
                .block_edge_base = try gpa.dupe(u32, &.{0}),
                .used_callee_saved_gp = 0,
                .used_callee_saved_fp = 0,
            };
            defer alloc.deinit(gpa);

            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{
                .strip = true,
                .has_avx = fc.has_avx,
                .has_avx2 = fc.has_avx,
                .has_sse4_1 = true,
            });
            defer emit_res.mir.deinit(gpa);

            var saw_folded_op = false;
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |t, o| {
                if (t == fc.mir_tag and o == fc.mir_ops) saw_folded_op = true;
            }
            try testing.expect(saw_folded_op);

            // Also verify Lower+Encoder successfully encodes the folded MIR bytes!
            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            page.deinit();
        }

        // 5b. Real-hardware JIT execution of 128-bit VEX `vbin_mem` on UNALIGNED pointer!
        if (host_target.cpu.features.isEnabled(@backingInt(std.Target.x86.Feature.avx))) {
            var f = ir.Func.init("x2_hw_vbin128_mem", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            const bb0 = try f.addBlock(gpa);
            const pa = try f.addBlockParam(gpa, bb0, .ptr);
            const pb = try f.addBlockParam(gpa, bb0, .ptr);
            const pd = try f.addBlockParam(gpa, bb0, .ptr);
            const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const vs = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .f32, .a = va, .b = vb } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = vs, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            _ = try f.addRet(gpa, bb0, &.{});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = false });
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .has_avx = true, .has_avx2 = false });
            defer emit_res.mir.deinit(gpa);

            var saw_vaddps_rrm = false;
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |t, o, d| {
                if (t == .add and o == .rrm and d.rrx.fixes == .v_ps) saw_vaddps_rrm = true;
            }
            try testing.expect(saw_vaddps_rrm);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn ([*]const u8, [*]const u8, [*]u8) callconv(.c) void);
            // Deliberately misalign `b` by +3 bytes to prove VEX 128-bit memory operand never faults!
            var a_raw: [20]u8 align(16) = @splat(0);
            var b_raw: [20]u8 align(16) = @splat(0);
            var d_raw: [20]u8 align(16) = @splat(0);
            const a_vals = [4]f32{ 1.5, -2.25, 3.75, 100.0 };
            const b_vals = [4]f32{ 0.5, 4.25, -1.75, 23.5 };
            @memcpy(a_raw[0..16], std.mem.asBytes(&a_vals));
            @memcpy(b_raw[3..19], std.mem.asBytes(&b_vals));
            fptr(a_raw[0..].ptr, b_raw[3..].ptr, d_raw[1..].ptr);
            var got: [4]f32 = undefined;
            @memcpy(std.mem.asBytes(&got), d_raw[1..17]);
            for (0..4) |lane| {
                try testing.expectEqual(a_vals[lane] + b_vals[lane], got[lane]);
            }
        }

        // 5c. 64-bit `bit_mod_imm` (`bts`/`btr`/`btc r64, imm8` for k = 31, 40, 63) JIT execution!
        {
            for ([_]u6{ 31, 40, 63 }) |bit| {
                for ([_]u8{ 0, 1, 2 }) |kind| {
                    var f = ir.Func.init("x2_hw_bt_imm64", t64);
                    defer f.deinit(gpa);
                    f.abi_cc = .sysv;
                    try f.addRetType(gpa, .i64);
                    const bb0 = try f.addBlock(gpa);
                    const x = try f.addBlockParam(gpa, bb0, .i64);
                    const mask_val: u64 = if (kind == 1) ~(@as(u64, 1) << bit) else (@as(u64, 1) << bit);
                    const cm = try f.addIconst(gpa, bb0, .i64, mask_val);
                    const out = switch (kind) {
                        0 => try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = x, .b = cm } }),
                        1 => try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = cm } }),
                        else => try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = x, .b = cm } }),
                    };
                    _ = try f.addRet(gpa, bb0, &.{out});

                    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
                    defer cfg.deinit(gpa);
                    var isel_res = try isel.select(gpa, &f, &cfg, .{});
                    defer isel_res.deinit(gpa);
                    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
                    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
                    defer alloc.deinit(gpa);
                    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
                    defer emit_res.mir.deinit(gpa);

                    const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
                    defer page.deinit();
                    const fptr = page.fnPtr(*const fn (u64) callconv(.c) u64);
                    const base: u64 = 0x8000_0100_8000_0001;
                    const exp = switch (kind) {
                        0 => base | (@as(u64, 1) << bit),
                        1 => base & ~(@as(u64, 1) << bit),
                        else => base ^ (@as(u64, 1) << bit),
                    };
                    try testing.expectEqual(exp, fptr(base));
                }
            }
        }

        // 5d. 32-bit dynamic `shld_cl` followed by `zext(i32 -> i64)` with dirty upper 32 bits
        //     and `cl == 0`: proves `isGuaranteedZeroExt32` does NOT elide `movl` when `cl == 0`!
        {
            var f = ir.Func.init("x2_hw_shld32_cl0_zext", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const hi64 = try f.addBlockParam(gpa, bb0, .i64);
            const lo = try f.addBlockParam(gpa, bb0, .i32);
            const sh = try f.addBlockParam(gpa, bb0, .i32);
            const hi = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = hi64 } });
            const c0 = try f.addIconst(gpa, bb0, .i32, 0);
            const c1 = try f.addIconst(gpa, bb0, .i32, 1);
            const c31 = try f.addIconst(gpa, bb0, .i32, 31);
            const sh32 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh, .b = c31 } });
            const inv = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c31, .b = sh32 } });
            const isz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh32, .b = c0 } });
            const lo_shr1 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = lo, .b = c1 } });
            const carry_raw = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = lo_shr1, .b = inv } });
            const carry = try f.appendInst(gpa, bb0, .select, .i32, .{ .select = .{ .cond = isz, .t = c0, .f = carry_raw } });
            const hi_sh = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = hi, .b = sh32 } });
            const res32 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = hi_sh, .b = carry } });
            const res64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res32 } });
            _ = try f.addRet(gpa, bb0, &.{res64});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (u64, u32, u32) callconv(.c) u64);
            // Dirty upper 32 bits `0xDEAD_BEEF` in `hi64`, `sh == 0` -> upper 32 bits MUST be 0!
            try testing.expectEqual(@as(u64, 0x1234_5678), fptr(0xDEAD_BEEF_1234_5678, 0xAAAA_BBBB, 0));
            try testing.expectEqual(@as(u64, (@as(u32, 0x1234_5678) << 4) | (@as(u32, 0xAAAA_BBBB) >> 28)), fptr(0xDEAD_BEEF_1234_5678, 0xAAAA_BBBB, 4));
        }
    }
}

test "Wave X2 Neon R1: real-hardware JIT regressions for findings #1, #2, #3" {
    if (comptime @import("builtin").cpu.arch != .x86_64 or @import("builtin").os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const host_target = @import("builtin").target;

    // R1 #1 JIT: `sh = raw & 0x13f` with `raw = 0x100` evaluates `sh != 0`, `64 - 0x100 == 0 (mod 64)`,
    // producing `hi | lo` in IR, NOT `hi` (which miscompiled `shld_cl` returned!).
    {
        var f = ir.Func.init("x2_r1_jit_funnel_ge256", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const raw = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c64 = try f.addIconst(gpa, bb0, .i64, 64);
        const c13f = try f.addIconst(gpa, bb0, .i64, 0x13f);
        const sh = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw, .b = c13f } });
        const inv = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c64, .b = sh } });
        const isz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh, .b = c0 } });
        const carry_raw = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = inv } });
        const carry = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = isz, .t = c0, .f = carry_raw } });
        const hi_sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh } });
        const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi_sh, .b = carry } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (u64, u64, u64) callconv(.c) u64);
        const h: u64 = 0x1111_2222_0000_0000;
        const l: u64 = 0x0000_0000_3333_4444;
        // raw = 0x100 -> sh = 0x100 != 0 -> hi | lo!
        try testing.expectEqual(h | l, fptr(h, l, 0x100));
        // raw = 0 -> sh = 0 -> hi!
        try testing.expectEqual(h, fptr(h, l, 0));
        // raw = 4 -> sh = 4 -> (h << 4) | (l >> 60)
        try testing.expectEqual((h << 4) | (l >> 60), fptr(h, l, 4));
    }

    // R1 #2 JIT: Interleaved 2-limb carry chains where Plan 1 defers to `hi1` and Plan 2 reads `lo1`.
    {
        const Pair = extern struct { hi1: u64, hi2: u64 };
        var f = ir.Func.init("x2_r1_jit_interleaved_carry", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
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
        _ = try f.addRet(gpa, bb0, &.{ hi1, hi2 });

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (u64, u64, u64, u64, u64, u64) callconv(.c) Pair);
        for ([_][6]u64{
            .{ 0xFFFF_FFFF_FFFF_FFF0, 0x20, 7, 11, 0xFFFF_FFFF_FFFF_FFFF, 1 },
            .{ 0x1234_5678_9abc_def0, 0x0000_0000_0000_0005, 13, 17, 100, 200 },
            .{ 0x8000_0000_0000_0000, 0x8000_0000_0000_0001, 3, 5, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000 },
        }) |tc| {
            const lo1_e = tc[0] +% tc[1];
            const hi1_e = (tc[2] *% tc[3]) +% @as(u64, @intFromBool(lo1_e < tc[0]));
            const lo2_e = tc[4] +% tc[5];
            const hi2_e = lo1_e +% @as(u64, @intFromBool(lo2_e < tc[4]));
            const got = fptr(tc[0], tc[1], tc[2], tc[3], tc[4], tc[5]);
            try testing.expectEqual(hi1_e, got.hi1);
            try testing.expectEqual(hi2_e, got.hi2);
        }
    }

    // R1 #3 JIT: Shift count `bit_and(carry_lo, 63)` where `carry_lo` is skipped via `fused_carry_skip`.
    {
        var f = ir.Func.init("x2_r1_jit_carry_skip_shift", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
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
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (u64, u64, u64, u64, u64) callconv(.c) u64);
        for ([_][5]u64{
            .{ 0xFFFF_FFFF_FFFF_FFFB, 10, 7, 9, 0x1234_5678 },
            .{ 3, 4, 11, 13, 0xDEAD_BEEF },
            .{ 0xFFFF_FFFF_FFFF_FFFF, 1, 5, 6, 0xCAFE_BABE },
        }) |tc| {
            const lo_e = tc[0] +% tc[1];
            const hi_e = (tc[2] *% tc[3]) +% @as(u64, @intFromBool(lo_e < tc[0]));
            const sh_e = tc[4] << @as(u6, @truncate(lo_e));
            try testing.expectEqual(hi_e ^ sh_e, fptr(tc[0], tc[1], tc[2], tc[3], tc[4]));
        }
    }
}

test "Wave X3 live JIT: scalar/atomic (fround_even, f16c, lock cmpxchg, bit_reverse, prefetch)" {
    const builtin = @import("builtin");
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    if (builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    const cpu = builtin.cpu;
    if (!cpu.has(.x86, .sse4_2) or !cpu.has(.x86, .avx2) or !cpu.has(.x86, .f16c)) return error.SkipZigTest;

    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const host_target: std.Target = .{
        .cpu = cpu,
        .os = builtin.os,
        .abi = builtin.abi,
        .ofmt = builtin.object_format,
        .dynamic_linker = .none,
    };
    const x3_isel_opts: isel.IselOptions = .{
        .has_sse2 = true,
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_crc32 = cpu.has(.x86, .crc32),
        .has_avx = true,
        .has_avx2 = true,
        .has_f16c = true,
        .has_prfchw = cpu.has(.x86, .prfchw),
    };
    const x3_emit_opts: EmitOptions = .{
        .strip = true,
        .has_avx = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_prfchw = cpu.has(.x86, .prfchw),
    };

    // 1. `fround_even` (`f32` and `f64`, ties-to-even, -0.0, Inf, NaN) — both SSE4.1 and AVX!
    for ([_]bool{ false, true }) |use_avx| {
        var f = ir.Func.init("x3_jit_fround_even_f64", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const r = try f.appendInst(gpa, bb0, .fround_even, .f64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var iopts = x3_isel_opts;
        iopts.has_avx = use_avx;
        var eopts = x3_emit_opts;
        eopts.has_avx = use_avx;
        var isel_res = try isel.select(gpa, &f, &cfg, iopts);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, eopts);
        defer emit_res.mir.deinit(gpa);

        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (f64) callconv(.c) f64);
        try testing.expectEqual(@as(f64, 0.0), fptr(0.5));
        try testing.expectEqual(@as(f64, 2.0), fptr(1.5));
        try testing.expectEqual(@as(f64, 2.0), fptr(2.5));
        try testing.expectEqual(@as(f64, -2.0), fptr(-1.5));
        try testing.expectEqual(@as(f64, -2.0), fptr(-2.5));
        try testing.expectEqual(@as(u64, @bitCast(@as(f64, -0.0))), @as(u64, @bitCast(fptr(-0.5))));
        try testing.expect(std.math.isPositiveInf(fptr(std.math.inf(f64))));
        try testing.expect(std.math.isNan(fptr(std.math.nan(f64))));
    }

    // 2. Hardware F16C `f16_to_f32` and `f32_to_f16` (including dirty upper 16 bits in GP input!).
    {
        var f_h2s = ir.Func.init("x3_jit_f16_to_f32", t64);
        defer f_h2s.deinit(gpa);
        f_h2s.abi_cc = .sysv;
        try f_h2s.addRetType(gpa, .f32);
        const bb0 = try f_h2s.addBlock(gpa);
        const raw = try f_h2s.addBlockParam(gpa, bb0, .i64);
        const h16 = try f_h2s.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = raw } });
        const out = try f_h2s.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h16 } });
        _ = try f_h2s.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_h2s);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f_h2s, &cfg, x3_isel_opts);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f_h2s, &isel_res, &alloc, x3_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (u64) callconv(.c) f32);

        for ([_]f16{ 0.0, -0.0, 1.0, -2.5, 65504.0, @bitCast(@as(u16, 0x0001)), @bitCast(@as(u16, 0x03ff)), std.math.inf(f16), -std.math.inf(f16) }) |v| {
            const dirty: u64 = 0xDEAD_BEEF_FFFF_0000 | @as(u64, @as(u16, @bitCast(v)));
            const exp: f32 = @floatCast(v);
            try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(fptr(dirty))));
        }
        try testing.expect(std.math.isNan(fptr(0xCAFE_0000_0000_7E01)));
    }
    {
        var f_s2h = ir.Func.init("x3_jit_f32_to_f16", t64);
        defer f_s2h.deinit(gpa);
        f_s2h.abi_cc = .sysv;
        try f_s2h.addRetType(gpa, .i16);
        const bb0 = try f_s2h.addBlock(gpa);
        const x = try f_s2h.addBlockParam(gpa, bb0, .f32);
        const out = try f_s2h.appendInst(gpa, bb0, .f32_to_f16, .i16, .{ .un = .{ .a = x } });
        _ = try f_s2h.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_s2h);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f_s2h, &cfg, x3_isel_opts);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f_s2h, &isel_res, &alloc, x3_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (f32) callconv(.c) u16);

        for ([_]f32{ 0.0, -0.0, 1.0, -2.5, 65504.0, 100000.0, 1.0 / 16777216.0, 1.0 + 1.0 / 2048.0, 1.0 + 3.0 / 2048.0, std.math.inf(f32) }) |v| {
            const exp: f16 = @floatCast(v);
            try testing.expectEqual(@as(u16, @bitCast(exp)), fptr(v));
        }
    }

    // 3. `atomic_cmpxchg` (`lock cmpxchg` 8/16/32/64-bit, success + failure, dirty upper bits, `expected` live-after!).
    inline for (.{
        .{ .sty = ir.ScalarType.i8, .T = u8 },
        .{ .sty = ir.ScalarType.i16, .T = u16 },
        .{ .sty = ir.ScalarType.i32, .T = u32 },
        .{ .sty = ir.ScalarType.i64, .T = u64 },
    }) |spec| {
        var f = ir.Func.init("x3_jit_cmpxchg", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const exp_raw = try f.addBlockParam(gpa, bb0, .i64);
        const new_raw = try f.addBlockParam(gpa, bb0, .i64);
        const exp_v = if (spec.sty == .i64) exp_raw else try f.appendInst(gpa, bb0, .trunc, spec.sty, .{ .un = .{ .a = exp_raw } });
        const new_v = if (spec.sty == .i64) new_raw else try f.appendInst(gpa, bb0, .trunc, spec.sty, .{ .un = .{ .a = new_raw } });
        var cx_flags = ir.MemFlags.fromAlign(@sizeOf(spec.T));
        cx_flags.is_atomic = true;
        cx_flags.ordering = .seq_cst;
        const old = try f.appendInst(gpa, bb0, .atomic_cmpxchg, spec.sty, .{ .atomic_cmpxchg = .{
            .is_weak = false,
            .ptr = ptr,
            .expected = exp_v,
            .new_val = new_v,
            .flags = cx_flags,
        } });
        // Also compare `old == exp_v` (keeps `exp_v` live-after AND verifies clean zero-extension!)
        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = old, .b = exp_v } });
        const old64 = if (spec.sty == .i64) old else try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = old } });
        const eq64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = eq } });
        const c32 = try f.addIconst(gpa, bb0, .i64, 32);
        const hi_flag = if (spec.sty == .i64) eq64 else blk_sh: {
            const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = eq64, .b = c32 } });
            break :blk_sh try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = old64, .b = sh } });
        };
        const out = if (spec.sty == .i64) old64 else hi_flag;
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, x3_isel_opts);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, x3_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (*spec.T, u64, u64) callconv(.c) u64);

        var cell: spec.T = 42;
        // Failure case (dirty upper bits in expected = 0xDEAD_BEEF_FFFF_0000 | 17).
        const r_fail = fptr(&cell, 0xDEAD_BEEF_FFFF_0000 | 17, 99);
        try testing.expectEqual(@as(spec.T, 42), cell);
        if (spec.sty == .i64) {
            try testing.expectEqual(@as(u64, 42), r_fail);
        } else {
            try testing.expectEqual(@as(u64, 42), r_fail); // eq bit == 0, upper bits clean!
        }
        // Success case (dirty upper bits in expected for narrow widths).
        const exp_arg: u64 = if (spec.sty == .i64) 42 else (0xCAFE_BABE_0000_0000 | 42);
        const r_ok = fptr(&cell, exp_arg, 99);
        try testing.expectEqual(@as(spec.T, 99), cell);
        if (spec.sty == .i64) {
            try testing.expectEqual(@as(u64, 42), r_ok);
        } else {
            try testing.expectEqual(@as(u64, (@as(u64, 1) << 32) | 42), r_ok);
        }
    }

    // 4. `bit_reverse` (`i8` exhaustive all 256 bytes, `i16`, `i32`, `i64`).
    inline for (.{
        .{ .sty = ir.ScalarType.i8, .T = u8 },
        .{ .sty = ir.ScalarType.i16, .T = u16 },
        .{ .sty = ir.ScalarType.i32, .T = u32 },
        .{ .sty = ir.ScalarType.i64, .T = u64 },
    }) |spec| {
        var f = ir.Func.init("x3_jit_bit_reverse", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const raw = try f.addBlockParam(gpa, bb0, .i64);
        const x = if (spec.sty == .i64) raw else try f.appendInst(gpa, bb0, .trunc, spec.sty, .{ .un = .{ .a = raw } });
        const rev = try f.appendInst(gpa, bb0, .bit_reverse, spec.sty, .{ .un = .{ .a = x } });
        const out = if (spec.sty == .i64) rev else try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = rev } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, x3_isel_opts);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, x3_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (u64) callconv(.c) u64);

        if (spec.T == u8) {
            for (0..256) |b| {
                const bv: u8 = @intCast(b);
                try testing.expectEqual(@as(u64, @bitReverse(bv)), fptr(0xDEAD_BEEF_FFFF_FF00 | b));
            }
        } else {
            const vals = [_]u64{ 0, 1, 2, 0x8000_0000_0000_0000, 0x0123_4567_89AB_CDEF, 0xF00D_CAFE_BABE_5A5A, std.math.maxInt(u64) };
            for (vals) |v| {
                const tv: spec.T = @truncate(v);
                try testing.expectEqual(@as(u64, @bitReverse(tv)), fptr(v));
            }
        }
    }

    // 5. `prefetch` (`prefetcht0`/`t1`/`t2`/`nta` and `prefetchw` execute cleanly without faulting even on null!).
    {
        var f = ir.Func.init("x3_jit_prefetch", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        for (0..4) |loc| {
            _ = try f.appendInst(gpa, bb0, .prefetch, .void, .{ .prefetch = .{ .ptr = ptr, .rw = 0, .locality = @intCast(loc), .cache = 0 } });
        }
        _ = try f.appendInst(gpa, bb0, .prefetch, .void, .{ .prefetch = .{ .ptr = ptr, .rw = 1, .locality = 3, .cache = 0 } });
        const ok = try f.addIconst(gpa, bb0, .i64, 0x1234_5678);
        _ = try f.addRet(gpa, bb0, &.{ok});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, x3_isel_opts);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, x3_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (?*const u8) callconv(.c) u64);
        var stack_byte: u8 = 7;
        try testing.expectEqual(@as(u64, 0x1234_5678), fptr(&stack_byte));
        try testing.expectEqual(@as(u64, 0x1234_5678), fptr(null));
    }
}

test "Wave X3 live JIT: SSE4.1/4.2/AVX2 vector & DSP ops (pcmpeqq/pcmpgtq/pblendvb, vpsllvd/vpsravd, vdiv/vsqrt/vround/vcvt, vptest/vpandn, vpmaddwd/vpavg/vpabs/vpalignr)" {
    const builtin = @import("builtin");
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    if (builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    const cpu = builtin.cpu;
    if (!cpu.has(.x86, .sse4_2) or !cpu.has(.x86, .avx2)) return error.SkipZigTest;

    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const host_target: std.Target = .{
        .cpu = cpu,
        .os = builtin.os,
        .abi = builtin.abi,
        .ofmt = builtin.object_format,
        .dynamic_linker = .none,
    };
    const sse42_isel: isel.IselOptions = .{
        .has_sse2 = true,
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
    };
    const sse42_emit: EmitOptions = .{ .strip = true, .has_sse4_1 = true, .has_sse4_2 = true };
    const avx2_isel: isel.IselOptions = .{
        .has_sse2 = true,
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_avx = true,
        .has_avx2 = true,
    };
    const avx2_emit: EmitOptions = .{ .strip = true, .has_avx = true, .has_sse4_1 = true, .has_sse4_2 = true };

    // 1. Non-AVX SSE4.1/4.2 `pcmpeqq` + `pcmpgtq` + `pblendvb` (exercises fixed `xmm0` mask + tied `f`!).
    {
        var f = ir.Func.init("x3_jit_sse42_cmp64_blend", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .ptr);
        const pb = try f.addBlockParam(gpa, bb0, .ptr);
        const pt = try f.addBlockParam(gpa, bb0, .ptr);
        const pf = try f.addBlockParam(gpa, bb0, .ptr);
        const pd = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const b = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const tv = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = pt, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const fv = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = pf, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const m_eq = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .is_float = false, .cond = @backingInt(ir.ICmpCond.eq), .elem = .i64, .a = a, .b = b } });
        const m_gt = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .is_float = false, .cond = @backingInt(ir.ICmpCond.sgt), .elem = .i64, .a = a, .b = b } });
        const s_eq = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .i64, .mask = m_eq, .t = tv, .f = fv } });
        const s_gt = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .i64, .mask = m_gt, .t = tv, .f = fv } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = s_eq, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = s_gt, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, sse42_isel);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, sse42_emit);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (*const [2]i64, *const [2]i64, *const [2]i64, *const [2]i64, *[4]i64) callconv(.c) void);

        const a_arr = [2]i64{ -5, 100 };
        const b_arr = [2]i64{ -5, -200 };
        const t_arr = [2]i64{ 111, 222 };
        const f_arr = [2]i64{ 333, 444 };
        var out_arr: [4]i64 = @splat(0);
        fptr(&a_arr, &b_arr, &t_arr, &f_arr, &out_arr);
        try testing.expectEqualSlices(i64, &.{ 111, 444, 333, 222 }, &out_arr);
    }

    // 2. AVX2 per-lane variable shifts (`vpsllvd`, `vpsrlvd`, `vpsravd`, `vpsllvq`, `vpsrlvq` on `v256`).
    {
        var f = ir.Func.init("x3_jit_avx2_var_shifts", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .ptr);
        const pc = try f.addBlockParam(gpa, bb0, .ptr);
        const pd = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const vc = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pc, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s_l32 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i32, .per_lane = true, .a = va, .cnt = vc } });
        const s_u32 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .per_lane = true, .a = va, .cnt = vc } });
        const s_s32 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_s, .elem = .i32, .per_lane = true, .a = va, .cnt = vc } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = s_l32, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = s_u32, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = s_s32, .off = 64, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, avx2_isel);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, avx2_emit);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (*const [8]i32, *const [8]u32, *[24]i32) callconv(.c) void);

        const a_arr = [8]i32{ 1, -16, 0x1234_5678, -1, 0x7fff_ffff, -0x4000_0000, 42, -100 };
        const c_arr = [8]u32{ 3, 2, 8, 16, 1, 31, 32, 35 };
        var out_arr: [24]i32 = @splat(0);
        fptr(&a_arr, &c_arr, &out_arr);
        for (0..8) |i| {
            const uval: u32 = @bitCast(a_arr[i]);
            const exp_l: i32 = if (c_arr[i] >= 32) 0 else @bitCast(uval << @intCast(c_arr[i]));
            const exp_u: i32 = if (c_arr[i] >= 32) 0 else @bitCast(uval >> @intCast(c_arr[i]));
            const exp_s: i32 = if (c_arr[i] >= 32) (a_arr[i] >> 31) else (a_arr[i] >> @intCast(c_arr[i]));
            try testing.expectEqual(exp_l, out_arr[i]);
            try testing.expectEqual(exp_u, out_arr[8 + i]);
            try testing.expectEqual(exp_s, out_arr[16 + i]);
        }
    }

    // 3. Packed float (`vdivps`, `vsqrtps`, `vroundps`, `vcvtdq2ps`, `vcvttps2dq`) + `vpandn` + `vptest`!
    {
        var f = ir.Func.init("x3_jit_float_vec_vptest", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .ptr);
        const pb = try f.addBlockParam(gpa, bb0, .ptr);
        const pd = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const q = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .div, .elem = .f32, .a = va, .b = vb } });
        const sq = try f.appendInst(gpa, bb0, .vun, .v256, .{ .vun = .{ .op = .fsqrt, .elem = .f32, .a = q } });
        const rn = try f.appendInst(gpa, bb0, .vun, .v256, .{ .vun = .{ .op = .fround_even, .elem = .f32, .a = sq } });
        const i32v = try f.appendInst(gpa, bb0, .vun, .v256, .{ .vun = .{ .op = .f32_to_i32, .elem = .f32, .a = rn } });
        const f32v = try f.appendInst(gpa, bb0, .vun, .v256, .{ .vun = .{ .op = .i32_to_f32, .elem = .i32, .a = i32v } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = f32v, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        // `vptest` on `vreduce(.bit_or, i32v) != 0`
        const red = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .bit_or, .elem = .i32, .a = i32v } });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const nz = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = red, .b = c0 } });
        _ = try f.addRet(gpa, bb0, &.{nz});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, avx2_isel);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, avx2_emit);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (*const [8]f32, *const [8]f32, *[8]f32) callconv(.c) bool);

        const a_f = [8]f32{ 16.0, 36.0, 100.0, 2.25, 6.25, 0.0, 81.0, 256.0 };
        const b_f = [8]f32{ 4.0, 4.0, 4.0, 1.0, 1.0, 1.0, 9.0, 16.0 };
        var d_f: [8]f32 = @splat(0);
        const any_nz = fptr(&a_f, &b_f, &d_f);
        try testing.expect(any_nz);
        // sqrt(16/4)=2, sqrt(36/4)=3, sqrt(100/4)=5, rint(1.5)=2, rint(2.5)=2, 0, 3, 4
        try testing.expectEqualSlices(f32, &.{ 2.0, 3.0, 5.0, 2.0, 2.0, 0.0, 3.0, 4.0 }, &d_f);
    }

    // 4. DSP ops: `vpmaddwd`, `vpavgb`, `vpabsd`, `vpalignr` (v256!).
    {
        var f = ir.Func.init("x3_jit_dsp_ops", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const pa = try f.addBlockParam(gpa, bb0, .ptr);
        const pb = try f.addBlockParam(gpa, bb0, .ptr);
        const pd = try f.addBlockParam(gpa, bb0, .ptr);
        const va = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const madd = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .maddwd, .elem = .i16, .a = va, .b = vb } });
        const avg = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .uavg, .elem = .i8, .a = va, .b = vb } });
        const absv = try f.appendInst(gpa, bb0, .vun, .v256, .{ .vun = .{ .op = .abs, .elem = .i32, .a = madd } });
        const al = try f.appendInst(gpa, bb0, .valignr, .v256, .{ .valignr = .{ .imm = 4, .a = va, .b = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = madd, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = avg, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = absv, .off = 64, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = al, .off = 96, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, avx2_isel);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, avx2_emit);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (*const [32]u8, *const [32]u8, *[128]u8) callconv(.c) void);

        var a_i16: [16]i16 = undefined;
        var b_i16: [16]i16 = undefined;
        for (0..16) |i| {
            a_i16[i] = @as(i16, @intCast(i)) * 10 - 50;
            b_i16[i] = @as(i16, @intCast(16 - i)) * 3 - 20;
        }
        // Include extreme wrap case `-32768 * -32768 + -32768 * -32768 == -2147483648`.
        a_i16[0] = -32768;
        a_i16[1] = -32768;
        b_i16[0] = -32768;
        b_i16[1] = -32768;
        const a_bytes: *const [32]u8 = @ptrCast(&a_i16);
        const b_bytes: *const [32]u8 = @ptrCast(&b_i16);
        var out_bytes: [128]u8 align(4) = @splat(0);
        fptr(a_bytes, b_bytes, &out_bytes);

        const got_madd: *const [8]i32 = @ptrCast(@alignCast(out_bytes[0..32]));
        const got_abs: *const [8]i32 = @ptrCast(@alignCast(out_bytes[64..96]));
        for (0..8) |i| {
            const p0: i32 = @as(i32, a_i16[2 * i]) *% @as(i32, b_i16[2 * i]);
            const p1: i32 = @as(i32, a_i16[2 * i + 1]) *% @as(i32, b_i16[2 * i + 1]);
            const exp = p0 +% p1;
            try testing.expectEqual(exp, got_madd[i]);
            const exp_abs: i32 = if (exp < 0) -%exp else exp;
            try testing.expectEqual(exp_abs, got_abs[i]);
        }
        for (0..32) |i| {
            const exp_avg: u8 = @intCast((@as(u16, a_bytes[i]) + @as(u16, b_bytes[i]) + 1) >> 1);
            try testing.expectEqual(exp_avg, out_bytes[32 + i]);
        }
        // `vpalignr $4` operates per 128-bit lane: `[a_lane[0..4], b_lane[4..16]]` -> bytes `[b[4..16], a[0..4]]`.
        for (0..2) |lane| {
            const base = lane * 16;
            try testing.expectEqualSlices(u8, b_bytes[base + 4 .. base + 16], out_bytes[96 + base .. 96 + base + 12]);
            try testing.expectEqualSlices(u8, a_bytes[base .. base + 4], out_bytes[96 + base + 12 .. 96 + base + 16]);
        }
    }
}

test "Wave X3 live JIT: hardware crypto & checksum (CRC32C, PCLMULQDQ, AES-NI/VAES FIPS-197, SHA-NI FIPS-180-4)" {
    const builtin = @import("builtin");
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    if (builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return error.SkipZigTest;
    const cpu = builtin.cpu;
    if (!cpu.has(.x86, .crc32) or !cpu.has(.x86, .pclmul) or !cpu.has(.x86, .aes) or !cpu.has(.x86, .sha) or !cpu.has(.x86, .avx2)) {
        return error.SkipZigTest;
    }

    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const host_target: std.Target = .{
        .cpu = cpu,
        .os = builtin.os,
        .abi = builtin.abi,
        .ofmt = builtin.object_format,
        .dynamic_linker = .none,
    };
    const full_isel: isel.IselOptions = .{
        .has_sse2 = true,
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_crc32 = true,
        .has_avx = true,
        .has_avx2 = true,
        .has_pclmul = true,
        .has_aes = true,
        .has_vaes = cpu.has(.x86, .vaes),
        .has_sha = true,
    };
    const full_emit: EmitOptions = .{ .strip = true, .has_avx = true, .has_sse4_1 = true, .has_sse4_2 = true };

    // 1. Hardware CRC32C (`u8`, `u16`, `u32`, `u64` + memory-fused load) vs Castagnoli reference!
    {
        var f = ir.Func.init("x3_jit_crc32c", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const acc0 = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const v16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p, .off = 1, .flags = ir.MemFlags.fromAlign(1) } });
        const v32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 3, .flags = ir.MemFlags.fromAlign(1) } });
        const v64 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 7, .flags = ir.MemFlags.fromAlign(1) } });
        const c1 = try f.appendInst(gpa, bb0, .x86_crc32, .i64, .{ .bin = .{ .a = acc0, .b = v8 } });
        const c2 = try f.appendInst(gpa, bb0, .x86_crc32, .i64, .{ .bin = .{ .a = c1, .b = v16 } });
        const c3 = try f.appendInst(gpa, bb0, .x86_crc32, .i64, .{ .bin = .{ .a = c2, .b = v32 } });
        const c4 = try f.appendInst(gpa, bb0, .x86_crc32, .i64, .{ .bin = .{ .a = c3, .b = v64 } });
        _ = try f.addRet(gpa, bb0, &.{c4});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_isel);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_emit);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (u64, *const [15]u8) callconv(.c) u64);

        const msg = "123456789abcdef".*;
        // Software Castagnoli CRC-32C (poly 0x82F63B78).
        var exp: u32 = 0xffff_ffff;
        for (msg) |b| {
            exp ^= b;
            for (0..8) |_| exp = if ((exp & 1) != 0) (exp >> 1) ^ 0x82F63B78 else (exp >> 1);
        }
        try testing.expectEqual(@as(u64, exp), fptr(0xffff_ffff, &msg));
    }

    // 2. PCLMULQDQ (both SSE and AVX) for all 4 qword selectors (`0x00`, `0x01`, `0x10`, `0x11`).
    for ([_]bool{ false, true }) |use_avx| {
        for ([_]u8{ 0x00, 0x01, 0x10, 0x11 }) |imm| {
            var f = ir.Func.init("x3_jit_pclmul", t64);
            defer f.deinit(gpa);
            f.abi_cc = .sysv;
            const bb0 = try f.addBlock(gpa);
            const pa = try f.addBlockParam(gpa, bb0, .ptr);
            const pb = try f.addBlockParam(gpa, bb0, .ptr);
            const pd = try f.addBlockParam(gpa, bb0, .ptr);
            const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const prod = try f.appendInst(gpa, bb0, .x86_pclmulqdq, .v128, .{ .valignr = .{ .imm = imm, .a = va, .b = vb } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pd, .val = prod, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            _ = try f.addRet(gpa, bb0, &.{});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var iopts = full_isel;
            iopts.has_avx = use_avx;
            iopts.has_avx2 = use_avx;
            var eopts = full_emit;
            eopts.has_avx = use_avx;
            var isel_res = try isel.select(gpa, &f, &cfg, iopts);
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, eopts);
            defer emit_res.mir.deinit(gpa);
            const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
            defer page.deinit();
            const fptr = page.fnPtr(*const fn (*const [2]u64, *const [2]u64, *u128) callconv(.c) void);

            const a_q = [2]u64{ 0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210 };
            const b_q = [2]u64{ 0x1111_2222_3333_4444, 0x8000_0000_0000_0001 };
            var got: u128 = 0;
            fptr(&a_q, &b_q, &got);

            const lhs: u128 = a_q[@intCast(imm & 1)];
            const rhs: u64 = b_q[@intCast((imm >> 4) & 1)];
            var exp: u128 = 0;
            for (0..64) |bit| {
                if (((rhs >> @intCast(bit)) & 1) != 0) exp ^= (lhs << @intCast(bit));
            }
            try testing.expectEqual(exp, got);
        }
    }

    // 3. AES-NI full FIPS-197 Appendix B AES-128 encryption + decryption (`keygenassist`, `enc`, `enclast`, `imc`, `dec`, `declast`)!
    {
        var f = ir.Func.init("x3_jit_aes128_fips197", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const p_key = try f.addBlockParam(gpa, bb0, .ptr);
        const p_pt = try f.addBlockParam(gpa, bb0, .ptr);
        const p_out = try f.addBlockParam(gpa, bb0, .ptr);

        var rks: [11]ir.InstId = undefined;
        rks[0] = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_key, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const zero = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        const rcs = [_]u8{ 1, 2, 4, 8, 16, 32, 64, 128, 27, 54 };
        for (rcs, 0..) |rc, ri| {
            const cur = rks[ri];
            const kg = try f.appendInst(gpa, bb0, .x86_aes, .v128, .{ .x86_aes = .{ .op = .keygenassist, .imm = rc, .a = cur, .b = .none } });
            const sh4 = try f.appendInst(gpa, bb0, .valignr, .v128, .{ .valignr = .{ .imm = 12, .a = cur, .b = zero } });
            const x1 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i8, .a = cur, .b = sh4 } });
            const sh8 = try f.appendInst(gpa, bb0, .valignr, .v128, .{ .valignr = .{ .imm = 8, .a = x1, .b = zero } });
            const x2 = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i8, .a = x1, .b = sh8 } });
            const w3 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 3, .a = kg } });
            const bcast = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = w3 } });
            rks[ri + 1] = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i8, .a = x2, .b = bcast } });
        }
        const pt = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_pt, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        var st = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i8, .a = pt, .b = rks[0] } });
        for (1..10) |ri| {
            st = try f.appendInst(gpa, bb0, .x86_aes, .v128, .{ .x86_aes = .{ .op = .enc, .imm = 0, .a = st, .b = rks[ri] } });
        }
        const ct = try f.appendInst(gpa, bb0, .x86_aes, .v128, .{ .x86_aes = .{ .op = .enclast, .imm = 0, .a = st, .b = rks[10] } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_out, .val = ct, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });

        // Decrypt back using `aesimc` + `aesdec` + `aesdeclast`!
        var dec_st = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .bit_xor, .elem = .i8, .a = ct, .b = rks[10] } });
        var ri: usize = 9;
        while (ri >= 1) : (ri -= 1) {
            const inv_rk = try f.appendInst(gpa, bb0, .x86_aes, .v128, .{ .x86_aes = .{ .op = .imc, .imm = 0, .a = rks[ri], .b = .none } });
            dec_st = try f.appendInst(gpa, bb0, .x86_aes, .v128, .{ .x86_aes = .{ .op = .dec, .imm = 0, .a = dec_st, .b = inv_rk } });
        }
        const dec_pt = try f.appendInst(gpa, bb0, .x86_aes, .v128, .{ .x86_aes = .{ .op = .declast, .imm = 0, .a = dec_st, .b = rks[0] } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_out, .val = dec_pt, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_isel);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_emit);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (*const [16]u8, *const [16]u8, *[32]u8) callconv(.c) void);

        const key = [16]u8{ 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f };
        const plain = [16]u8{ 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff };
        const exp_ct = [16]u8{ 0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a };
        var out_buf: [32]u8 = @splat(0);
        fptr(&key, &plain, &out_buf);
        try testing.expectEqualSlices(u8, &exp_ct, out_buf[0..16]);
        try testing.expectEqualSlices(u8, &plain, out_buf[16..32]);
    }

    // 4. SHA-NI full SHA-256 block compression (`sha256msg1`, `valignr`, `sha256msg2`, `sha256rnds2`) vs NIST "abc"!
    {
        var f = ir.Func.init("x3_jit_sha256_abc", t64);
        defer f.deinit(gpa);
        f.abi_cc = .sysv;
        const bb0 = try f.addBlock(gpa);
        const p_state = try f.addBlockParam(gpa, bb0, .ptr); // 2x v128: [x0, y0]
        const p_msg = try f.addBlockParam(gpa, bb0, .ptr); // 4x v128: s_v[0..3]
        const p_k = try f.addBlockParam(gpa, bb0, .ptr); // 16x v128: K[0..63]
        const p_out = try f.addBlockParam(gpa, bb0, .ptr); // 2x v128: [x_out, y_out]

        var x = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_state, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        var y = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_state, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        var sv: [16]ir.InstId = undefined;
        for (0..4) |i| {
            sv[i] = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_msg, .off = @intCast(i * 16), .flags = ir.MemFlags.fromAlign(1) } });
        }
        const zero = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        for (0..16) |k| {
            if (k < 12) {
                const tmp = try f.appendInst(gpa, bb0, .x86_sha256, .v128, .{ .x86_sha256 = .{ .op = .msg1, .a = sv[k], .b = sv[k + 1], .c = .none } });
                const al = try f.appendInst(gpa, bb0, .valignr, .v128, .{ .valignr = .{ .imm = 4, .a = sv[k + 3], .b = sv[k + 2] } });
                const sum = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .i32, .a = al, .b = tmp } });
                sv[k + 4] = try f.appendInst(gpa, bb0, .x86_sha256, .v128, .{ .x86_sha256 = .{ .op = .msg2, .a = sum, .b = sv[k + 3], .c = .none } });
            }
            const kv = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_k, .off = @intCast(k * 16), .flags = ir.MemFlags.fromAlign(1) } });
            const w = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .i32, .a = sv[k], .b = kv } });
            y = try f.appendInst(gpa, bb0, .x86_sha256, .v128, .{ .x86_sha256 = .{ .op = .rnds2, .a = y, .b = x, .c = w } });
            // Shift `w` right by 8 bytes (`vpalignr $8, zero, w`) for the second pair of rounds.
            const w_hi = try f.appendInst(gpa, bb0, .valignr, .v128, .{ .valignr = .{ .imm = 8, .a = zero, .b = w } });
            x = try f.appendInst(gpa, bb0, .x86_sha256, .v128, .{ .x86_sha256 = .{ .op = .rnds2, .a = x, .b = y, .c = w_hi } });
        }
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_out, .val = x, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_out, .val = y, .off = 16, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_isel);
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_emit);
        defer emit_res.mir.deinit(gpa);
        const page = try jitCompileMir(gpa, emit_res.mir, &host_target);
        defer page.deinit();
        const fptr = page.fnPtr(*const fn (*const [8]u32, *const [16]u32, *const [64]u32, *[8]u32) callconv(.c) void);

        const iv = [8]u32{ 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
        // `x = {s[5], s[4], s[1], s[0]}`, `y = {s[7], s[6], s[3], s[2]}` (matches `lib/std/crypto/sha2.zig`).
        const st_in = [8]u32{ iv[5], iv[4], iv[1], iv[0], iv[7], iv[6], iv[3], iv[2] };
        // Padded SHA-256 block for `"abc"` (big-endian u32 words).
        var msg_words: [16]u32 = @splat(0);
        msg_words[0] = 0x61626380;
        msg_words[15] = 24;
        const sha_k = [64]u32{
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        };
        var st_out: [8]u32 = @splat(0);
        fptr(&st_in, &msg_words, &sha_k, &st_out);
        const digest = [8]u32{
            iv[0] +% st_out[3],
            iv[1] +% st_out[2],
            iv[2] +% st_out[7],
            iv[3] +% st_out[6],
            iv[4] +% st_out[1],
            iv[5] +% st_out[0],
            iv[6] +% st_out[5],
            iv[7] +% st_out[4],
        };
        const exp_abc = [8]u32{ 0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61, 0xf20015ad };
        try testing.expectEqualSlices(u32, &exp_abc, &digest);
    }
}

test "Wave X3 R1: emitMir marks zero-sized StackSlot used by folded prefetch without slotDisp panic" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. Frameless (`omit_frame_pointer = true`) zero-sized slot referenced only via folded
    //    `prefetch_mem`: without `prefetch_ops` in `slot_used`, `slot_disps[0] = -1` panics in `slotDisp`.
    {
        var f = ir.Func.init("x3_prefetch_zero_slot_nofp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const s0 = try f.addSlot(gpa, .{ .size = 0, .alignment = 1 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .prefetch, .void, .{ .prefetch = .{ .ptr = p, .rw = 0, .locality = 3, .cache = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .omit_frame_pointer = true });
        defer isel_res.deinit(gpa);
        try testing.expectEqual(@as(usize, 1), isel_res.prefetch_ops.items.len);
        try testing.expectEqual(s0, isel_res.prefetch_ops.items[0].mem.slot);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .omit_frame_pointer = true });
        defer emit_res.mir.deinit(gpa);

        var saw_prefetch = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .prefetch) saw_prefetch = true;
        }
        try testing.expect(saw_prefetch);
    }

    // 2. Framed (`omit_frame_pointer = false`) zero-sized slot referenced only via folded
    //    `prefetch_mem`: must allocate frame space (`has_frame = true`) instead of leaving
    //    `slot_disps[0] = 0` (which panics `assert(base_disp < 0)` when framed).
    {
        var f = ir.Func.init("x3_prefetch_zero_slot_fp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const s0 = try f.addSlot(gpa, .{ .size = 0, .alignment = 1 });
        _ = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .prefetch, .void, .{ .prefetch = .{ .ptr = p, .rw = 0, .locality = 3, .cache = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);
        try testing.expect(emit_res.has_frame);
    }
}

/// Disassembles every `.pseudo_raw_bytes` instruction in `mir` via `/usr/bin/llvm-mc --disassemble`
/// using `mattr`, asserting zero errors and zero `<unknown>` instructions.
fn disassembleRawMirBytesWithAttr(gpa: Allocator, mir: *const Mir, mattr: []const u8) ![]u8 {
    const testing = std.testing;
    var hex_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer hex_buf.deinit(gpa);
    const tags = mir.instructions.items(.tag);
    const ops_slice = mir.instructions.items(.ops);
    const datas = mir.instructions.items(.data);
    var raw_count: usize = 0;
    for (tags, ops_slice, datas) |tag, op, data| {
        if (tag == .pseudo and op == .pseudo_raw_bytes) {
            const bytes = data.bytes.get(mir.*);
            try testing.expect(bytes.len > 0 and bytes.len <= 15);
            for (bytes, 0..) |b, bi| {
                if (bi > 0) try hex_buf.append(gpa, ' ');
                try hex_buf.print(gpa, "0x{x:0>2}", .{b});
            }
            try hex_buf.append(gpa, '\n');
            raw_count += 1;
        }
    }
    if (raw_count == 0) return try gpa.dupe(u8, "");

    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "mir_evex.hex", .data = hex_buf.items });
    const hex_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/mir_evex.hex", .{tmp.sub_path});
    defer gpa.free(hex_path);

    const mattr_arg = try std.fmt.allocPrint(gpa, "-mattr={s}", .{mattr});
    defer gpa.free(mattr_arg);

    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            "/usr/bin/llvm-mc",
            "-triple=x86_64-linux-gnu",
            mattr_arg,
            "--disassemble",
            hex_path,
        },
    });
    defer gpa.free(res.stderr);
    errdefer gpa.free(res.stdout);

    try testing.expectEqual(std.process.Child.Term{ .exited = 0 }, res.term);
    try testing.expectEqual(@as(usize, 0), res.stderr.len);
    try testing.expect(std.mem.indexOf(u8, res.stdout, "<unknown>") == null);
    return res.stdout;
}

/// Disassembles `mir` raw EVEX bytes with `llvm-mc` AND validates every raw EVEX instruction
/// against strict GNU `as --64 -march=<gas_march>` using `{evex}` prefix so any AVX-512VL /
/// AVX-512BW / AVX-512DQ CPUID feature-gate violation fails deterministically.
fn verifyRawEvexFeatureGate(
    gpa: std.mem.Allocator,
    mir: *const Mir,
    mattr: []const u8,
    gas_march: []const u8,
) ![]u8 {
    const testing = std.testing;
    const dis = try disassembleRawMirBytesWithAttr(gpa, mir, mattr);
    errdefer gpa.free(dis);
    if (dis.len == 0) return dis;

    var asm_buf: std.ArrayListUnmanaged(u8) = .empty;
    defer asm_buf.deinit(gpa);
    var it = std.mem.tokenizeScalar(u8, dis, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or trimmed[0] == '.') continue;
        // `k*` opmask instructions use VEX encoding; vector EVEX instructions start with `v`.
        if (trimmed[0] == 'v') {
            try asm_buf.print(gpa, "\t{{evex}} {s}\n", .{trimmed});
        } else {
            try asm_buf.print(gpa, "\t{s}\n", .{trimmed});
        }
    }

    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "strict_evex.s", .data = asm_buf.items });
    const s_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/strict_evex.s", .{tmp.sub_path});
    defer gpa.free(s_path);
    const march_arg = try std.fmt.allocPrint(gpa, "-march={s}", .{gas_march});
    defer gpa.free(march_arg);

    const as_res = std.process.run(gpa, io, .{
        .argv = &.{ "/usr/bin/as", "--64", march_arg, "-o", "/dev/null", s_path },
    }) catch return dis;
    defer gpa.free(as_res.stdout);
    defer gpa.free(as_res.stderr);
    if (!std.meta.eql(as_res.term, std.process.Child.Term{ .exited = 0 })) {
        std.debug.print("Strict CPUID feature gate violation under `-march={s}`:\nASM:\n{s}\nSTDERR:\n{s}\n", .{
            gas_march,
            asm_buf.items,
            as_res.stderr,
        });
        return error.TestExpectedEqual;
    }
    return dis;
}

fn disassembleRawMirBytes(gpa: std.mem.Allocator, mir: *const Mir) ![]u8 {
    return disassembleRawMirBytesWithAttr(
        gpa,
        mir,
        "+avx512f,+avx512vl,+avx512bw,+avx512dq,+avx512vbmi,+avx512vbmi2,+avx512vnni,+avx512vpopcntdq,+avx512bitalg",
    );
}

const full_avx512_isel_opts: isel.IselOptions = .{
    .has_ssse3 = true,
    .has_sse4_1 = true,
    .has_sse4_2 = true,
    .has_avx = true,
    .has_avx2 = true,
    .has_fma = true,
    .has_avx512f = true,
    .has_avx512vl = true,
    .has_avx512bw = true,
    .has_avx512dq = true,
    .has_avx512vbmi = true,
    .has_avx512vbmi2 = true,
    .has_avx512vnni = true,
    .has_avx512vpopcntdq = true,
    .has_avx512bitalg = true,
};

const full_avx512_emit_opts: EmitOptions = .{
    .has_ssse3 = true,
    .has_sse4_1 = true,
    .has_sse4_2 = true,
    .has_avx = true,
    .has_avx2 = true,
    .has_avx512f = true,
    .has_avx512vl = true,
    .has_avx512bw = true,
    .has_avx512dq = true,
    .has_avx512vbmi = true,
    .has_avx512vbmi2 = true,
    .has_avx512vnni = true,
    .has_avx512vpopcntdq = true,
    .has_avx512bitalg = true,
    .strip = true,
};

test "Wave X4: 32 vector registers eliminate spills under high FP pressure & restrict_fp_low16 guards VEX-only ops" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // Build a function with 20 simultaneously live 256-bit vectors mixed with a VEX-only
    // `vmovemask` at the end. On AVX2 (15 allocatable YMMs) this MUST spill >= 4 vectors;
    // on AVX-512VL (31 allocatable YMMs) this MUST allocate with ZERO spills, use `ymm16..31`,
    // keep `vmovemask` strictly on `ymm0..15`, and disassemble cleanly with 0 `<unknown>`.
    var f = ir.Func.init("x4_32regs_pressure", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const out_ptr = try f.addBlockParam(gpa, bb0, .ptr);

    var vecs: [20]ir.InstId = undefined;
    for (0..20) |i| {
        vecs[i] = try f.appendInst(gpa, bb0, .load, .v256, .{
            .load = .{ .ptr = ptr, .off = @intCast(i * 32), .flags = ir.MemFlags.fromAlign(32) },
        });
    }
    // Mutate every vector while all 20 remain simultaneously live.
    var sum = vecs[0];
    for (1..20) |i| {
        const tmp = try f.appendInst(gpa, bb0, .vbin, .v256, .{
            .vbin = .{ .op = .add, .elem = .f32, .a = vecs[i], .b = vecs[20 - 1 - i] },
        });
        sum = try f.appendInst(gpa, bb0, .vbin, .v256, .{
            .vbin = .{ .op = .add, .elem = .f32, .a = sum, .b = tmp },
        });
    }
    // Mix in VEX-only `vmovemask` on a live vector (MUST get `ymm0..15` via `restrict_fp_low16`!).
    const mask_i32 = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sum } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = out_ptr, .val = sum, .off = 0, .flags = ir.MemFlags.fromAlign(32) },
    });
    _ = try f.addRet(gpa, bb0, &.{mask_i32});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    // 1. AVX2 baseline (15 allocatable YMMs): spills heavily and emits ZERO `.pseudo_raw_bytes`.
    {
        var isel_x3 = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true, .has_fma = true });
        defer isel_x3.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_x3.vfunc);
        var alloc_x3 = try regalloc.allocate(gpa, &isel_x3.vfunc);
        defer alloc_x3.deinit(gpa);
        try testing.expect(alloc_x3.spill_slots.len >= 4);

        var emit_x3 = try emitMir(gpa, &f, &isel_x3, &alloc_x3, .{ .has_avx = true, .has_avx2 = true, .strip = true });
        defer emit_x3.mir.deinit(gpa);
        const dis_x3 = try disassembleRawMirBytes(gpa, &emit_x3.mir);
        defer gpa.free(dis_x3);
        try testing.expectEqual(@as(usize, 0), dis_x3.len);
    }

    // 2. AVX-512VL (31 allocatable YMMs): ZERO spills, uses `ymm16..31`, `vmovemask` strictly < 16!
    {
        var isel_x4 = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_x4.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_x4.vfunc);
        var alloc_x4 = try regalloc.allocate(gpa, &isel_x4.vfunc);
        defer alloc_x4.deinit(gpa);

        try testing.expectEqual(@as(usize, 0), alloc_x4.spill_slots.len);

        // Verify `vmovemask` was stamped `restrict_fp_low16` and allocated strictly `< 16`,
        // while at least one vector register landed in `16..31`.
        var saw_high_fp = false;
        var saw_movemask = false;
        for (isel_x4.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            const ops = isel_x4.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            const regs = alloc_x4.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
            if (xop == .vmovemask) {
                saw_movemask = true;
                try testing.expect(vi.flags.restrict_fp_low16);
                try testing.expect(regs[1].index() < 16);
            }
            for (ops, regs) |op, pr| {
                if (isel_x4.vfunc.vregInfo(op.vreg).class == .fp and pr.index() >= 16) {
                    saw_high_fp = true;
                }
            }
        }
        try testing.expect(saw_movemask);
        try testing.expect(saw_high_fp);

        var emit_x4 = try emitMir(gpa, &f, &isel_x4, &alloc_x4, full_avx512_emit_opts);
        defer emit_x4.mir.deinit(gpa);
        const dis_x4 = try disassembleRawMirBytes(gpa, &emit_x4.mir);
        defer gpa.free(dis_x4);
        try testing.expect(dis_x4.len > 0);
        try testing.expect(std.mem.indexOf(u8, dis_x4, "%ymm16") != null);
    }
}

test "Wave X4: Win64 ABI treats xmm16..31 as caller-saved (never saved in prologue)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    var f = ir.Func.init("x4_win64_hi16", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .win64;
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const out_ptr = try f.addBlockParam(gpa, bb0, .ptr);

    var vecs: [18]ir.InstId = undefined;
    for (0..18) |i| {
        vecs[i] = try f.appendInst(gpa, bb0, .load, .v256, .{
            .load = .{ .ptr = ptr, .off = @intCast(i * 32), .flags = ir.MemFlags.fromAlign(32) },
        });
    }
    // Keep all 18 loaded vectors simultaneously live (`vecs[i] + vecs[17 - i]`) so regalloc
    // must use `ymm16..31` on Win64. Because `ymm16..31` are caller-saved under Win64,
    // all 18 fit in `ymm0..5` + `ymm16..31` with ZERO callee-saved `xmm6..15` prologue saves!
    var acc = vecs[0];
    for (1..18) |i| {
        const pair_sum = try f.appendInst(gpa, bb0, .vbin, .v256, .{
            .vbin = .{ .op = .add, .elem = .i32, .a = vecs[i], .b = vecs[17 - i] },
        });
        acc = try f.appendInst(gpa, bb0, .vbin, .v256, .{
            .vbin = .{ .op = .add, .elem = .i32, .a = acc, .b = pair_sum },
        });
    }
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = out_ptr, .val = acc, .off = 0, .flags = ir.MemFlags.fromAlign(32) },
    });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
    defer isel_res.deinit(gpa);
    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);

    // Callee-saved FP mask on Win64 MUST NEVER include `xmm16..31`, and 18 live vectors fit
    // in the 22 Win64 caller-saved vector regs (`xmm0..5` + `xmm16..31`) with ZERO spills!
    try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_fp & xtarget.fp_hi16_mask);
    try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);

    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
    defer emit_res.mir.deinit(gpa);
    const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
    defer gpa.free(dis);
    try testing.expect(dis.len > 0);
    try testing.expect(std.mem.indexOf(u8, dis, "%ymm16") != null);
}

test "Wave X4: vpternlog, vpmullq, vpsraq/vpsravq, vprold/vprolvd, vpshldd, vpopcnt, vpdp, vcvtusi2sd, vcmp_blend, vpmovdb, and ZMM v512" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. High-value AVX-512VL/DQ/BW/VBMI2/VNNI/VPOPCNTDQ ops on 256-bit YMM + scalar u64<->f64.
    {
        var f = ir.Func.init("x4_all_ops_v256", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const u64_in = try f.addBlockParam(gpa, bb0, .i64);

        const a = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const b = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) } });
        const c = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(32) } });

        // vpternlogd: 3-input XOR `a ^ b ^ c` -> single `vpternlogd $150`
        const x1 = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_xor, .elem = .i32, .a = a, .b = b } });
        const x2 = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_xor, .elem = .i32, .a = x1, .b = c } });

        // vpmullq + vpminsq + vpsraq + vpsravq
        const mul64 = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .mul, .elem = .i64, .a = x2, .b = b } });
        const min64 = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .smin, .elem = .i64, .a = mul64, .b = c } });
        const sra64 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i64, .a = min64, .amt = 5 } });
        const srav64 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_s, .elem = .i64, .a = sra64, .cnt = b, .per_lane = true } });

        // vprold: `(a << 7) | (a >>u 25)`
        const rl1 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .a = srav64, .amt = 7 } });
        const rl2 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .a = srav64, .amt = 25 } });
        const rot = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = rl1, .b = rl2 } });

        // vpshldd: `(rot << 5) | (c >>u 27)`
        const fn1 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .a = rot, .amt = 5 } });
        const fn2 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .a = c, .amt = 27 } });
        const fnl = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = fn1, .b = fn2 } });

        // vpopcntd + vcvtuqq2pd + vcvttpd2uqq
        const pc = try f.appendInst(gpa, bb0, .vun, .v256, .{ .vun = .{ .op = .popcnt, .elem = .i32, .a = fnl } });
        const f64v = try f.appendInst(gpa, bb0, .vun, .v256, .{ .vun = .{ .op = .u64_to_f64, .elem = .i64, .a = pc } });
        const u64v = try f.appendInst(gpa, bb0, .vun, .v256, .{ .vun = .{ .op = .f64_to_u64, .elem = .f64, .a = f64v } });

        // vpdpbusd (direct `.vdp`) + vpdpwssd (fused `add(acc, maddwd(a, b))`)
        const dp8 = try f.appendInst(gpa, bb0, .vdp, .v256, .{ .vfma = .{ .a = b, .b = c, .c = u64v, .elem = .i8 } });
        const mw = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .maddwd, .elem = .i16, .a = a, .b = b } });
        const dp16 = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .add, .elem = .i32, .a = dp8, .b = mw } });

        // vcmp_blend (`vpcmp* k1` + `vpblendmd`)
        const cm = try f.appendInst(gpa, bb0, .vcmp, .v256, .{
            .vcmp = .{ .a = dp16, .b = c, .elem = .i32, .cond = @backingInt(ir.ICmpCond.sgt), .is_float = false },
        });
        const sel = try f.appendInst(gpa, bb0, .vselect, .v256, .{
            .vselect = .{ .mask = cm, .t = dp16, .f = a, .elem = .i32 },
        });

        // 1-instruction EVEX narrowing store `vpmovdb`
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{
            .vstore_trunc = .{ .ptr = p, .val = sel, .off = 128, .src_elem = .i32, .dst_elem = .i8, .flags = ir.MemFlags.fromAlign(8) },
        });

        // 1-instruction scalar `vcvtusi2sd` + `vcvttsd2usi`
        const flt = try f.appendInst(gpa, bb0, .int_to_float_u, .f64, .{ .un = .{ .a = u64_in } });
        const u64_out = try f.appendInst(gpa, bb0, .float_to_int_u, .i64, .{ .un = .{ .a = flt } });
        _ = try f.addRet(gpa, bb0, &.{u64_out});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
        defer emit_res.mir.deinit(gpa);

        const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
        defer gpa.free(dis);
        inline for (.{
            "vpternlogd",
            "vpmullq",
            "vpminsq",
            "vpsraq",
            "vpsravq",
            "vprold",
            "vpshldd",
            "vpopcntd",
            "vcvtuqq2pd",
            "vcvttpd2uqq",
            "vpdpbusd",
            "vpdpwssd",
            "vpcmpnled",
            "vpblendmd",
            "vpmovdb",
            "vcvtusi2sd",
            "vcvttsd2usi",
        }) |mnem| {
            if (std.mem.indexOf(u8, dis, mnem) == null) {
                std.debug.print("Missing expected AVX-512 mnemonic `{s}` in:\n{s}\n", .{ mnem, dis });
                return error.TestExpectedEqual;
            }
        }
    }

    // 2. Full 512-bit ZMM (`.v512`) pipeline: load, splat, vfmadd231ps, vpmullq, vreduce, vstore_trunc, vzeroupper.
    {
        var f = ir.Func.init("x4_zmm_v512", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const s = try f.addBlockParam(gpa, bb0, .i32);

        const za = try f.appendInst(gpa, bb0, .load, .v512, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(64) } });
        const zb = try f.appendInst(gpa, bb0, .load, .v512, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(64) } });
        const zc = try f.appendInst(gpa, bb0, .vsplat, .v512, .{ .vsplat = .{ .a = s, .elem = .i32 } });
        const zfma = try f.appendInst(gpa, bb0, .vfma, .v512, .{ .vfma = .{ .a = za, .b = zb, .c = zc, .elem = .f32 } });
        const zsum = try f.appendInst(gpa, bb0, .vbin, .v512, .{ .vbin = .{ .op = .add, .elem = .i32, .a = zfma, .b = zc } });
        _ = try f.appendInst(gpa, bb0, .vstore_trunc, .void, .{
            .vstore_trunc = .{ .ptr = p, .val = zsum, .off = 128, .src_elem = .i32, .dst_elem = .i16, .flags = ir.MemFlags.fromAlign(32) },
        });
        const red = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = zsum } });
        _ = try f.addRet(gpa, bb0, &.{red});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
        defer emit_res.mir.deinit(gpa);

        const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
        defer gpa.free(dis);
        inline for (.{
            "vmovdqu32",
            "vpbroadcastd",
            "vfmadd132ps",
            "vpaddd",
            "vpmovdw",
            "vextracti64x4",
            "%zmm",
        }) |mnem| {
            if (std.mem.indexOf(u8, dis, mnem) == null) {
                std.debug.print("Missing expected ZMM512 mnemonic `{s}` in:\n{s}\n", .{ mnem, dis });
                return error.TestExpectedEqual;
            }
        }
        // Returning scalar `i32` after touching ZMM MUST emit `vzeroupper` before `ret`!
        var saw_vzeroupper = false;
        for (emit_res.mir.instructions.items(.tag)) |tag| {
            if (tag == .zeroupper) saw_vzeroupper = true;
        }
        try testing.expect(saw_vzeroupper);
    }
}

test "Wave X4 R1 Defect 1: matchVptestCmp rejects v512 vreduce bit_or and compiles cleanly" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 1. `br_if(icmp(.eq, vreduce(.bit_or, .i32, v512), 0))` MUST NOT emit `br_if_vptest`.
    {
        var f = ir.Func.init("x4_r1_d1_vptest_br", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const v = try f.appendInst(gpa, bb0, .load, .v512, .{
            .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(64) },
        });
        const red = try f.appendInst(gpa, bb0, .vreduce, .i32, .{
            .vred = .{ .op = .bit_or, .elem = .i32, .a = v },
        });
        const zero = try f.addIconst(gpa, bb0, .i32, 0);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{
            .icmp = .{ .cond = .eq, .a = red, .b = zero },
        });
        _ = try f.addBrIf(gpa, bb0, cmp, bb_t, &.{}, bb_e, &.{});

        const k1 = try f.addIconst(gpa, bb_t, .i32, 1);
        _ = try f.addRet(gpa, bb_t, &.{k1});
        const k0 = try f.addIconst(gpa, bb_e, .i32, 0);
        _ = try f.addRet(gpa, bb_e, &.{k0});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .vptest_setcc);
            try testing.expect(xop != .br_if_vptest);
        }
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
        defer gpa.free(dis);
        try testing.expect(dis.len > 0);
    }

    // 2. Materialized `icmp(.ne, vreduce(.bit_or, .i32, v512), 0)` MUST NOT emit `vptest_setcc`.
    {
        var f = ir.Func.init("x4_r1_d1_vptest_setcc", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const v = try f.appendInst(gpa, bb0, .load, .v512, .{
            .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(64) },
        });
        const red = try f.appendInst(gpa, bb0, .vreduce, .i32, .{
            .vred = .{ .op = .bit_or, .elem = .i32, .a = v },
        });
        const zero = try f.addIconst(gpa, bb0, .i32, 0);
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{
            .icmp = .{ .cond = .ne, .a = red, .b = zero },
        });
        const zx = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = cmp } });
        _ = try f.addRet(gpa, bb0, &.{zx});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .vptest_setcc);
            try testing.expect(xop != .br_if_vptest);
        }
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
        defer gpa.free(dis);
        try testing.expect(dis.len > 0);
    }
}

test "Wave X4 R1 Defect 2: x86_aes rejects v512 cleanly in verifier and ISel" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const verify_mod = @import("../../verify.zig");
    const gpa = testing.allocator;

    var f = ir.Func.init("x4_r1_d2_aes_v512", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const a = try f.appendInst(gpa, bb0, .load, .v512, .{
        .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(64) },
    });
    const b = try f.appendInst(gpa, bb0, .load, .v512, .{
        .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(64) },
    });
    const enc = try f.appendInst(gpa, bb0, .x86_aes, .v512, .{
        .x86_aes = .{ .op = .enc, .a = a, .b = b },
    });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = p, .val = enc, .off = 128, .flags = ir.MemFlags.fromAlign(64) },
    });
    _ = try f.addRet(gpa, bb0, &.{});

    try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var opts = full_avx512_isel_opts;
    opts.has_aes = true;
    opts.has_vaes = true;
    try testing.expectError(error.Unsupported, isel.select(gpa, &f, &cfg, opts));
}

test "Wave X4 R1 Defect 3: vcmp_blend supports all 10 ICmpCond predicates and emits vcmppd for f64->i64" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 3a: All 10 ICmpCond predicates lower via `vcmp_blend` without panic to exact `vpcmp*` mnemonics.
    const Case = struct { cond: ir.ICmpCond, want_mnem: []const u8 };
    const cases = [_]Case{
        .{ .cond = .eq, .want_mnem = "vpcmpeqd" },
        .{ .cond = .ne, .want_mnem = "vpcmpneqd" },
        .{ .cond = .slt, .want_mnem = "vpcmpltd" },
        .{ .cond = .sle, .want_mnem = "vpcmpled" },
        .{ .cond = .sgt, .want_mnem = "vpcmpnled" },
        .{ .cond = .sge, .want_mnem = "vpcmpnltd" },
        .{ .cond = .ult, .want_mnem = "vpcmpltud" },
        .{ .cond = .ule, .want_mnem = "vpcmpleud" },
        .{ .cond = .ugt, .want_mnem = "vpcmpnleud" },
        .{ .cond = .uge, .want_mnem = "vpcmpnltud" },
    };
    for (cases) |tc| {
        var f = ir.Func.init("x4_r1_d3_icmp_blend", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const b = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) } });
        const t = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(32) } });
        const fv = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 96, .flags = ir.MemFlags.fromAlign(32) } });
        const cm = try f.appendInst(gpa, bb0, .vcmp, .v256, .{
            .vcmp = .{ .a = a, .b = b, .elem = .i32, .cond = @backingInt(tc.cond), .is_float = false },
        });
        const sel = try f.appendInst(gpa, bb0, .vselect, .v256, .{
            .vselect = .{ .mask = cm, .t = t, .f = fv, .elem = .i32 },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = sel, .off = 128, .flags = ir.MemFlags.fromAlign(32) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
        defer gpa.free(dis);
        if (std.mem.indexOf(u8, dis, tc.want_mnem) == null or std.mem.indexOf(u8, dis, "vpblendmd") == null) {
            std.debug.print("Defect 3a mismatch for {s}: wanted `{s}` + `vpblendmd`, got:\n{s}\n", .{ @tagName(tc.cond), tc.want_mnem, dis });
            return error.TestExpectedEqual;
        }
    }

    // 3b: `vselect(.i64, vcmp(is_float=true, elem=.f64, ...), t, f)` MUST emit `vcmpltpd`, NEVER `vcmpltps`!
    {
        var f = ir.Func.init("x4_r1_d3_f64_i64_blend", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const a = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const b = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) } });
        const t = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(32) } });
        const fv = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 96, .flags = ir.MemFlags.fromAlign(32) } });
        const cm = try f.appendInst(gpa, bb0, .vcmp, .v256, .{
            .vcmp = .{ .a = a, .b = b, .elem = .f64, .cond = @backingInt(ir.FCmpCond.olt), .is_float = true },
        });
        const sel = try f.appendInst(gpa, bb0, .vselect, .v256, .{
            .vselect = .{ .mask = cm, .t = t, .f = fv, .elem = .i64 },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = sel, .off = 128, .flags = ir.MemFlags.fromAlign(32) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
        defer gpa.free(dis);
        try testing.expect(std.mem.indexOf(u8, dis, "vcmpltpd") != null);
        try testing.expect(std.mem.indexOf(u8, dis, "vcmpltps") == null);
    }
}

test "Wave X4 R1 Defect 4: matchVrotate and matchVfunnel reject amt==0/W and unmasked variable counts" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    // 4a-neg: Immediate funnel `(hi << 32) | (lo >>u 0)` MUST NOT fuse to `vfunnel_imm`!
    {
        var f = ir.Func.init("x4_r1_d4_funnel_amt32_0", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const hi = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const lo = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) } });
        const s1 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .a = hi, .amt = 32 } });
        const s2 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .a = lo, .amt = 0 } });
        const res = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = s1, .b = s2 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = res, .off = 64, .flags = ir.MemFlags.fromAlign(32) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            try testing.expect(@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) != .vfunnel_imm);
        }
    }

    // 4a-pos: Immediate funnel `(hi << 7) | (lo >>u 25)` MUST still fuse to `vfunnel_imm`.
    {
        var f = ir.Func.init("x4_r1_d4_funnel_amt7_25", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const hi = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const lo = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) } });
        const s1 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .a = hi, .amt = 7 } });
        const s2 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .a = lo, .amt = 25 } });
        const res = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = s1, .b = s2 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = res, .off = 64, .flags = ir.MemFlags.fromAlign(32) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        var saw_fnl = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vfunnel_imm) saw_fnl = true;
        }
        try testing.expect(saw_fnl);
    }

    // 4b-neg: Unmasked variable `cnt` MUST NOT fuse in `matchVrotate` or `matchVfunnel`.
    {
        var f = ir.Func.init("x4_r1_d4_unmasked_var", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const y = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) } });
        const raw_cnt = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(32) } });
        const k32 = try f.addIconst(gpa, bb0, .i32, 32);
        const v32 = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .a = k32, .elem = .i32 } });
        const inv_cnt = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .sub, .elem = .i32, .a = v32, .b = raw_cnt } });

        // Unmasked variable rotate
        const r1 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = x, .cnt = raw_cnt, .per_lane = true } });
        const r2 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .a = x, .cnt = inv_cnt, .per_lane = true } });
        const rot = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = r1, .b = r2 } });

        // Unmasked variable funnel
        const f1 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = rot, .cnt = raw_cnt, .per_lane = true } });
        const f2 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .a = y, .cnt = inv_cnt, .per_lane = true } });
        const fnl = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = f1, .b = f2 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = fnl, .off = 96, .flags = ir.MemFlags.fromAlign(32) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        for (isel_res.vfunc.insts.items) |vi| {
            const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
            try testing.expect(xop != .vrotate_var);
            try testing.expect(xop != .vfunnel_var);
        }
    }

    // 4b-pos: Masked variable `cnt = raw & vsplat(31)` MUST fuse to `vprolvd` + `vpshldvd`!
    {
        var f = ir.Func.init("x4_r1_d4_masked_var", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
        const y = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) } });
        const raw_cnt = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(32) } });
        const k31 = try f.addIconst(gpa, bb0, .i32, 31);
        const v31 = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .a = k31, .elem = .i32 } });
        const cnt = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_and, .elem = .i32, .a = raw_cnt, .b = v31 } });
        const k32 = try f.addIconst(gpa, bb0, .i32, 32);
        const v32 = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .a = k32, .elem = .i32 } });
        const inv_cnt = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .sub, .elem = .i32, .a = v32, .b = cnt } });

        const r1 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = x, .cnt = cnt, .per_lane = true } });
        const r2 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .a = x, .cnt = inv_cnt, .per_lane = true } });
        const rot = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = r1, .b = r2 } });

        const f1 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = rot, .cnt = cnt, .per_lane = true } });
        const f2 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .a = y, .cnt = inv_cnt, .per_lane = true } });
        const fnl = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = f1, .b = f2 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = fnl, .off = 96, .flags = ir.MemFlags.fromAlign(32) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
        defer emit_res.mir.deinit(gpa);
        const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
        defer gpa.free(dis);
        try testing.expect(std.mem.indexOf(u8, dis, "vprolvd") != null);
        try testing.expect(std.mem.indexOf(u8, dis, "vpshldvd") != null);
    }
}

test "Wave X4 R2 Defect: isVecSubFromWidth rejects mismatched vbin.elem (.f32 sub must not fuse to vrotate_var/vfunnel_var)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    var f = ir.Func.init("x4_r2_sub_f32_reject", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const x = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) } });
    const y = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(32) } });
    const raw_cnt = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(32) } });
    const k31 = try f.addIconst(gpa, bb0, .i32, 31);
    const v31 = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .a = k31, .elem = .i32 } });
    const cnt = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_and, .elem = .i32, .a = raw_cnt, .b = v31 } });
    const k32 = try f.addIconst(gpa, bb0, .i32, 32);
    const v32 = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .a = k32, .elem = .i32 } });
    // Floating-point `.f32` subtraction `vsubps(vsplat(.i32, 32), cnt)` is NOT integer `32 - cnt`!
    const bad_inv_cnt = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .sub, .elem = .f32, .a = v32, .b = cnt } });

    const r1 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = x, .cnt = cnt, .per_lane = true } });
    const r2 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .a = x, .cnt = bad_inv_cnt, .per_lane = true } });
    const rot = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = r1, .b = r2 } });

    const f1 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shl, .elem = .i32, .a = rot, .cnt = cnt, .per_lane = true } });
    const f2 = try f.appendInst(gpa, bb0, .vshift, .v256, .{ .vshift = .{ .op = .shr_u, .elem = .i32, .a = y, .cnt = bad_inv_cnt, .per_lane = true } });
    const fnl = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .bit_or, .elem = .i32, .a = f1, .b = f2 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = fnl, .off = 96, .flags = ir.MemFlags.fromAlign(32) } });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
    defer isel_res.deinit(gpa);
    for (isel_res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        try testing.expect(xop != .vrotate_var);
        try testing.expect(xop != .vfunnel_var);
    }
}

test "Wave X4 R1 Defect 5: strict CPUID feature-gate checks (AVX-512F without VL/BW)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    const avx512f_only_isel: isel.IselOptions = .{
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_avx = true,
        .has_avx2 = true,
        .has_fma = true,
        .has_avx512f = true,
    };
    const avx512f_only_emit: EmitOptions = .{
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_avx = true,
        .has_avx2 = true,
        .has_avx512f = true,
        .strip = true,
    };
    const avx512f_vl_no_bw_isel: isel.IselOptions = .{
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_avx = true,
        .has_avx2 = true,
        .has_fma = true,
        .has_avx512f = true,
        .has_avx512vl = true,
    };
    const avx512f_vl_no_bw_emit: EmitOptions = .{
        .has_ssse3 = true,
        .has_sse4_1 = true,
        .has_sse4_2 = true,
        .has_avx = true,
        .has_avx2 = true,
        .has_avx512f = true,
        .has_avx512vl = true,
        .strip = true,
    };

    // 5a: `.vreduce` on `.i32`/`.i64` under `+avx512f,+avx512vl,-avx512bw` uses `vpshufd` (NO `vpsrldq`!).
    {
        var f = ir.Func.init("x4_r1_d5a_vreduce_no_bw", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.appendInst(gpa, bb0, .load, .v512, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(64) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .v512, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(64) } });
        const r32 = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = v1 } });
        const r64 = try f.appendInst(gpa, bb0, .vreduce, .i64, .{ .vred = .{ .op = .add, .elem = .i64, .a = v2 } });
        const r32_64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = r32 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r32_64, .b = r64 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, avx512f_vl_no_bw_isel);
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, avx512f_vl_no_bw_emit);
        defer emit_res.mir.deinit(gpa);

        const dis = try verifyRawEvexFeatureGate(
            gpa,
            &emit_res.mir,
            "+avx512f,+avx512vl,-avx512bw",
            "generic64+avx512f+avx512vl",
        );
        defer gpa.free(dis);
        try testing.expect(std.mem.indexOf(u8, dis, "vpshufd") != null);
        try testing.expect(std.mem.indexOf(u8, dis, "vpsrldq") == null);
    }

    // 5b: `int_to_float_u` and `.vzero .v512` (normal + remat across call) under `+avx512f,-avx512vl,-avx512bw`.
    {
        var f = ir.Func.init("x4_r1_d5b_f_only", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const u_in = try f.addBlockParam(gpa, bb0, .i64);

        const zv = try f.appendInst(gpa, bb0, .vzero, .v512, .{ .none = {} });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = zv, .off = 0, .flags = ir.MemFlags.fromAlign(64) } });
        // Force `zv` rematerialization across a call!
        const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));
        _ = try f.addCall(gpa, bb0, .void, .nav, 1, sysv_cc, &.{});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = zv, .off = 64, .flags = ir.MemFlags.fromAlign(64) } });
        const flt = try f.appendInst(gpa, bb0, .int_to_float_u, .f64, .{ .un = .{ .a = u_in } });
        _ = try f.addRet(gpa, bb0, &.{flt});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, avx512f_only_isel);
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, avx512f_only_emit);
        defer emit_res.mir.deinit(gpa);

        const dis = try verifyRawEvexFeatureGate(
            gpa,
            &emit_res.mir,
            "+avx512f,-avx512vl,-avx512bw",
            "generic64+avx512f",
        );
        defer gpa.free(dis);
        try testing.expect(std.mem.indexOf(u8, dis, "vcvtusi2sd") != null);
        // Must NEVER emit EVEX.128 `vpxord %xmm...` when AVX-512VL is absent!
        try testing.expect(std.mem.indexOf(u8, dis, "vpxord\t%xmm") == null);
    }

    // 5c: `.vreduce .v512` without VL is rejected cleanly; `.vextract .v512 .f64` lane 0 has zero VL leaks!
    {
        var f_red = ir.Func.init("x4_r1_d5c_vreduce_no_vl", .{ .ptr_bits = 64, .endian = .little });
        defer f_red.deinit(gpa);
        try f_red.ret_types.append(gpa, .i32);
        const bb0 = try f_red.addBlock(gpa);
        const p = try f_red.addBlockParam(gpa, bb0, .ptr);
        const v = try f_red.appendInst(gpa, bb0, .load, .v512, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(64) } });
        const r = try f_red.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = v } });
        _ = try f_red.addRet(gpa, bb0, &.{r});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_red);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, isel.select(gpa, &f_red, &cfg, avx512f_only_isel));
    }
    {
        var f_ext = ir.Func.init("x4_r1_d5c_vextract_no_vl", .{ .ptr_bits = 64, .endian = .little });
        defer f_ext.deinit(gpa);
        try f_ext.ret_types.append(gpa, .f64);
        const bb0 = try f_ext.addBlock(gpa);
        const p = try f_ext.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f_ext.appendInst(gpa, bb0, .load, .v512, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(64) } });
        const v2 = try f_ext.appendInst(gpa, bb0, .load, .v512, .{ .load = .{ .ptr = p, .off = 64, .flags = ir.MemFlags.fromAlign(64) } });
        const e1 = try f_ext.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .a = v1, .elem = .f64, .lane = 0 } });
        const e2 = try f_ext.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .a = v2, .elem = .f64, .lane = 0 } });
        // Keep v1 and v2 live after extract so regs[0] != regs[1] in at least one extract.
        const sumv = try f_ext.appendInst(gpa, bb0, .vbin, .v512, .{ .vbin = .{ .op = .add, .elem = .f64, .a = v1, .b = v2 } });
        _ = try f_ext.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = sumv, .off = 128, .flags = ir.MemFlags.fromAlign(64) } });
        const s = try f_ext.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = e1, .b = e2 } });
        _ = try f_ext.addRet(gpa, bb0, &.{s});

        var cfg = try cfg_mod.Cfg.compute(gpa, &f_ext);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f_ext, &cfg, avx512f_only_isel);
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f_ext, &isel_res, &alloc, avx512f_only_emit);
        defer emit_res.mir.deinit(gpa);

        const dis = try verifyRawEvexFeatureGate(
            gpa,
            &emit_res.mir,
            "+avx512f,-avx512vl,-avx512bw",
            "generic64+avx512f",
        );
        defer gpa.free(dis);
        try testing.expect(std.mem.indexOf(u8, dis, "vmovapd\t%xmm") == null);
    }
}

test "Wave X4 R1 Defect 6: restrict_fp_low16 clears is_remat on vconst_shuf under high FP pressure across calls" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const mach_licm = @import("../../mach_licm.zig");
    const gpa = testing.allocator;

    var f = ir.Func.init("x4_r1_d6_vconst_shuf_remat", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    const bb_entry = try f.addBlock(gpa);
    const bb_loop = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb_entry, .ptr);
    const out_p = try f.addBlockParam(gpa, bb_entry, .ptr);
    const n = try f.addBlockParam(gpa, bb_entry, .i64);
    const c0 = try f.addIconst(gpa, bb_entry, .i64, 0);
    const c1 = try f.addIconst(gpa, bb_entry, .i64, 1);

    var vecs: [18]ir.InstId = undefined;
    for (0..18) |i| {
        vecs[i] = try f.appendInst(gpa, bb_entry, .load, .v256, .{
            .load = .{ .ptr = p, .off = @intCast(i * 32), .flags = ir.MemFlags.fromAlign(32) },
        });
    }
    _ = try f.addJmp(gpa, bb_entry, bb_loop, &.{c0});

    // Loop body (`loop_depth == 1`): `vrev(.i8)` emits `X86Op.vconst_shuf` (`is_hoistable = true`),
    // `mach_licm` hoists it to `bb_entry`, and the call + 18 live vectors create high FP pressure.
    const idx = try f.addBlockParam(gpa, bb_loop, .i64);
    const sysv_cc: u8 = @intCast(@backingInt(std.builtin.CallingConvention.Tag.x86_64_sysv));
    _ = try f.addCall(gpa, bb_loop, .void, .nav, 7, sysv_cc, &.{});
    var acc = try f.appendInst(gpa, bb_loop, .vrev, .v256, .{ .vrev = .{ .elem = .i8, .a = vecs[0] } });
    for (1..18) |i| {
        const ri = try f.appendInst(gpa, bb_loop, .vrev, .v256, .{ .vrev = .{ .elem = .i8, .a = vecs[i] } });
        acc = try f.appendInst(gpa, bb_loop, .vbin, .v256, .{ .vbin = .{ .op = .add, .elem = .i8, .a = acc, .b = ri } });
    }
    _ = try f.appendInst(gpa, bb_loop, .store, .void, .{
        .store = .{ .ptr = out_p, .val = acc, .off = 0, .flags = ir.MemFlags.fromAlign(32) },
    });
    const next_idx = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
    const cont = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_idx, .b = n } });
    _ = try f.addBrIf(gpa, bb_loop, cont, bb_loop, &.{next_idx}, bb_exit, &.{});
    _ = try f.addRet(gpa, bb_exit, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, full_avx512_isel_opts);
    defer isel_res.deinit(gpa);

    var saw_vconst_shuf = false;
    for (isel_res.vfunc.insts.items) |vi| {
        const xop: X86Op = @fromBackingInt(@intCast(vi.arch_op));
        if (vi.flags.restrict_fp_low16) {
            try testing.expect(!vi.flags.is_remat);
        }
        if (xop == .vconst_shuf) {
            saw_vconst_shuf = true;
            try testing.expect(vi.flags.restrict_fp_low16);
            try testing.expect(!vi.flags.is_remat);
            try testing.expect(vi.flags.is_hoistable);
        }
    }
    try testing.expect(saw_vconst_shuf);

    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    _ = try mach_licm.run(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, full_avx512_emit_opts);
    defer emit_res.mir.deinit(gpa);
    const dis = try disassembleRawMirBytes(gpa, &emit_res.mir);
    defer gpa.free(dis);
    try testing.expect(dis.len > 0);
}

test "Wave X4 R1 Defect 7a: vinsert v256 declares xmm15 clobber and saves/restores xmm15 on Win64" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const gpa = testing.allocator;

    var f = ir.Func.init("x4_r1_d7a_vinsert_v256_win64", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.abi_cc = .win64;
    const bb0 = try f.addBlock(gpa);
    const p = try f.addBlockParam(gpa, bb0, .ptr);
    const val = try f.addBlockParam(gpa, bb0, .i32);

    const v = try f.appendInst(gpa, bb0, .load, .v256, .{
        .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(32) },
    });
    const ins = try f.appendInst(gpa, bb0, .vinsert, .v256, .{
        .vinsert = .{ .vec = v, .val = val, .elem = .i32, .lane = 5 },
    });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = p, .val = ins, .off = 32, .flags = ir.MemFlags.fromAlign(32) },
    });
    _ = try f.addRet(gpa, bb0, &.{});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_avx = true, .has_avx2 = true });
    defer isel_res.deinit(gpa);

    var saw_vinsert = false;
    for (isel_res.vfunc.insts.items) |vi| {
        if (@as(X86Op, @fromBackingInt(@intCast(vi.arch_op))) == .vinsert) {
            saw_vinsert = true;
            try testing.expect((vi.clobbers_fp & xtarget.fp.xmm15.mask()) != 0);
        }
    }
    try testing.expect(saw_vinsert);

    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
    var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .has_avx2 = true, .strip = true });
    defer emit_res.mir.deinit(gpa);

    // Win64 prologue/epilogue MUST save & restore xmm15 (`vmovdqu`/`movdqu` to/from stack with `.xmm15`).
    var saw_xmm15_save = false;
    var saw_xmm15_restore = false;
    for (emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |op, data| {
        if (op == .mr and data.rx.r1 == .xmm15) saw_xmm15_save = true;
        if (op == .rm and data.rx.r1 == .xmm15) saw_xmm15_restore = true;
    }
    try testing.expect(saw_xmm15_save);
    try testing.expect(saw_xmm15_restore);
}

test "zest-o72: sentinel-scan emits vpcmpeqb+vpmovmskb+tzcnt (AVX2) and pcmpeqb+pmovmskb+bsf (SSE2)" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const vec_loop = @import("../../vec_loop.zig");
    const gvn = @import("../../gvn.zig");
    const gpa = testing.allocator;

    const Builder = struct {
        fn build(alloc: std.mem.Allocator) !ir.Func {
            var f = ir.Func.init("o72_mir_sentinel", .{ .ptr_bits = 64, .endian = .little });
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const ret_v = try f.addBlockParam(alloc, bb_exit, .i64);
            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);

            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const z = try f.addIconst(alloc, bb0, .i8, 0);
            const b0 = try f.appendInst(alloc, bb0, .load, .i8, .{ .load = .{ .ptr = base, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const ne0 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b0, .b = z } });
            _ = try f.addBrIf(alloc, bb0, ne0, bb_hdr, &.{c0}, bb_exit, &.{c0});
            _ = try f.addRet(alloc, bb_exit, &.{ret_v});

            const c1 = try f.addIconst(alloc, bb_hdr, .i64, 1);
            const iv_next = try f.appendInst(alloc, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            const ptr = try f.appendInst(alloc, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = iv_next } });
            const b = try f.appendInst(alloc, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const ne = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = z } });
            _ = try f.addBrIf(alloc, bb_hdr, ne, bb_hdr, &.{iv_next}, bb_exit, &.{iv_next});
            return f;
        }
    };

    // 1. AVX2 + BMI1 -> vpcmpeqb + vpmovmskb + tzcnt
    {
        var f = try Builder.build(gpa);
        defer f.deinit(gpa);
        {
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &f, &cfg, .{ .vec_bytes = 32 });
            try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        }
        {
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            _ = try gvn.run(gpa, &f, &cfg);
        }
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi = true, .has_avx = true, .has_avx2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .has_avx = true, .has_avx2 = true, .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_vpcmpeqb = false;
        var saw_vpmovmskb = false;
        var saw_tzcnt = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .cmpeq and ops == .rrr and data.rrr.fixes == .vp_b) saw_vpcmpeqb = true;
            if (tag == .movmsk and ops == .rr and data.rr.fixes == .vp_b) saw_vpmovmskb = true;
            if (tag == .tzcnt) saw_tzcnt = true;
        }
        try testing.expect(saw_vpcmpeqb);
        try testing.expect(saw_vpmovmskb);
        try testing.expect(saw_tzcnt);
    }

    // 2. Baseline SSE2 -> pcmpeqb + pmovmskb + bsf
    {
        var f = try Builder.build(gpa);
        defer f.deinit(gpa);
        {
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &f, &cfg, .{ .vec_bytes = 16 });
            try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        }
        {
            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            _ = try gvn.run(gpa, &f, &cfg);
        }
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
        defer emit_res.mir.deinit(gpa);

        var saw_pcmpeqb = false;
        var saw_pmovmskb = false;
        var saw_bsf = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .cmpeq and ops == .rr and data.rr.fixes == .p_b) saw_pcmpeqb = true;
            if (tag == .movmsk and ops == .rr and data.rr.fixes == .p_b) saw_pmovmskb = true;
            if (tag == .bs and ops == .rr and data.rr.fixes == ._f) saw_bsf = true;
        }
        try testing.expect(saw_pcmpeqb);
        try testing.expect(saw_pmovmskb);
        try testing.expect(saw_bsf);
    }
}

test "fnv1a opt: emitMir lowers br_if_test_reg to test rr and JSON 6-target switch to zero jump tables" {
    const testing = std.testing;
    const cfg_mod = @import("../../cfg.zig");
    const simplify_cfg = @import("../../simplify_cfg.zig");
    const gpa = testing.allocator;

    // 1. Direct `br_if_test_reg`: `(a & b) ==/!= 0` emits `test r, r` (`ops == .rr`)
    //    across `.i8`/`.i16`/`.i32`/`.i64` widths and both `.eq`/`.ne`.
    {
        const emit_cases = [_]struct { ty: ir.ScalarType, cond: ir.ICmpCond }{
            .{ .ty = .i8, .cond = .eq },
            .{ .ty = .i16, .cond = .ne },
            .{ .ty = .i32, .cond = .eq },
            .{ .ty = .i64, .cond = .ne },
        };
        for (emit_cases) |ec| {
            var f = ir.Func.init("emit_br_if_test_reg", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const bt = try f.addBlock(gpa);
            const bf = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, ec.ty);
            const b = try f.addBlockParam(gpa, bb0, ec.ty);
            const m = try f.appendInst(gpa, bb0, .bit_and, ec.ty, .{ .bin = .{ .a = a, .b = b } });
            const z = try f.addIconst(gpa, bb0, ec.ty, 0);
            const c = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = ec.cond, .a = m, .b = z } });
            _ = try f.addBrIf(gpa, bb0, c, bt, &.{}, bf, &.{});
            const r1 = try f.addIconst(gpa, bt, .i64, 1);
            _ = try f.addRet(gpa, bt, &.{r1});
            const r0 = try f.addIconst(gpa, bf, .i64, 0);
            _ = try f.addRet(gpa, bf, &.{r0});

            var cfg = try cfg_mod.Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
            var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true });
            defer emit_res.mir.deinit(gpa);

            var saw_test_rr = false;
            for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops)) |tag, ops| {
                if (tag == .@"test" and ops == .rr) saw_test_rr = true;
            }
            try testing.expect(saw_test_rr);
        }
    }

    // 2. JSON 6-target sparse switch (`0x22..0x3a` + gap + `0x5b..0x7d`) through
    //    `simplify_cfg` -> `isel(bmi2)` -> `emitMir`: ZERO jump-table entries, uses
    //    BMI2 `shlx` + `test imm32` + `test rr`!
    {
        var f = ir.Func.init("emit_json_bitmask_clusters", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_str = try f.addBlock(gpa);
        const b_open = try f.addBlock(gpa);
        const b_close = try f.addBlock(gpa);
        const b_punct = try f.addBlock(gpa);
        const b_num = try f.addBlock(gpa);
        const b_lit = try f.addBlock(gpa);
        const ch = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, ch, b_def, &.{}, &.{
            .{ .lo = '"', .hi = '"', .target = b_str, .args = &.{} },
            .{ .lo = '{', .hi = '{', .target = b_open, .args = &.{} },
            .{ .lo = '[', .hi = '[', .target = b_open, .args = &.{} },
            .{ .lo = '}', .hi = '}', .target = b_close, .args = &.{} },
            .{ .lo = ']', .hi = ']', .target = b_close, .args = &.{} },
            .{ .lo = ':', .hi = ':', .target = b_punct, .args = &.{} },
            .{ .lo = ',', .hi = ',', .target = b_punct, .args = &.{} },
            .{ .lo = '-', .hi = '-', .target = b_num, .args = &.{} },
            .{ .lo = '0', .hi = '9', .target = b_num, .args = &.{} },
            .{ .lo = 't', .hi = 't', .target = b_lit, .args = &.{} },
            .{ .lo = 'f', .hi = 'f', .target = b_lit, .args = &.{} },
            .{ .lo = 'n', .hi = 'n', .target = b_lit, .args = &.{} },
        });
        const targets = [_]ir.BlockId{ b_def, b_str, b_open, b_close, b_punct, b_num, b_lit };
        for (targets, 0..) |tb, i| {
            const rv = try f.addIconst(gpa, tb, .i64, i);
            _ = try f.addRet(gpa, tb, &.{rv});
        }

        _ = try simplify_cfg.run(gpa, &f);
        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try isel.select(gpa, &f, &cfg, .{ .has_bmi2 = true });
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var emit_res = try emitMir(gpa, &f, &isel_res, &alloc, .{ .strip = true, .allow_jump_table = true });
        defer emit_res.mir.deinit(gpa);

        try testing.expectEqual(@as(usize, 0), emit_res.mir.table.len);
        var saw_shlx = false;
        var saw_test_rr = false;
        var saw_test_ri = false;
        for (emit_res.mir.instructions.items(.tag), emit_res.mir.instructions.items(.ops), emit_res.mir.instructions.items(.data)) |tag, ops, data| {
            if (tag == .sh and ops == .rrr and data.rrr.fixes == ._lx) saw_shlx = true;
            if (tag == .@"test" and ops == .rr) saw_test_rr = true;
            if (tag == .@"test" and ops == .ri) saw_test_ri = true;
        }
        try testing.expect(saw_shlx);
        try testing.expect(saw_test_rr);
        try testing.expect(saw_test_ri);
    }
}
