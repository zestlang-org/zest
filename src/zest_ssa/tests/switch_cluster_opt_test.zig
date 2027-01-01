//! Unit tests for target-independent sparse `br_table` clustering, multi-target
//! 64-bit bitmask dispatch, multi-block loop backedge step preservation in GVN,
//! and affinity `group_reg` preservation in greedy regalloc.

const std = @import("std");
const testing = std.testing;

const ir = @import("../ir.zig");
const cfg_mod = @import("../cfg.zig");
const verify_mod = @import("../verify.zig");
const eval_mod = @import("../eval.zig");
const simplify_cfg = @import("../simplify_cfg.zig");
const gvn = @import("../gvn.zig");
const func_cache = @import("../func_cache.zig");
const mach = @import("../mach.zig");
const regalloc = @import("../regalloc.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const BlockId = ir.BlockId;
const evalSsaFunc = helpers.evalSsaFunc;

test "switch cluster + multi-target bitmask: sparse 6-target JSON switch splits into 2 bitmask clusters" {
    const gpa = testing.allocator;

    var f = Func.init("json_6target_switch", .{ .ptr_bits = 64, .endian = .little });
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
    const b_join = try f.addBlock(gpa);

    const c = try f.addBlockParam(gpa, bb0, .i8);
    const acc = try f.addBlockParam(gpa, bb0, .i64);
    const p_join = try f.addBlockParam(gpa, b_join, .i64);

    const k1 = try f.addIconst(gpa, bb0, .i64, 1);
    const k2 = try f.addIconst(gpa, bb0, .i64, 2);
    const k3 = try f.addIconst(gpa, bb0, .i64, 3);
    const k4 = try f.addIconst(gpa, bb0, .i64, 4);
    const k5 = try f.addIconst(gpa, bb0, .i64, 5);
    const k6 = try f.addIconst(gpa, bb0, .i64, 6);
    const k0 = try f.addIconst(gpa, bb0, .i64, 99);

    // Block params on switch targets verify edge args survive cluster split & bitmask lowering.
    const p_str = try f.addBlockParam(gpa, b_str, .i64);
    const p_def = try f.addBlockParam(gpa, b_def, .i64);

    _ = try f.addBrTable(gpa, bb0, c, b_def, &.{k0}, &.{
        .{ .lo = '"', .hi = '"', .target = b_str, .args = &.{k1} },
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

    const d_sum = try f.appendInst(gpa, b_def, .add, .i64, .{ .bin = .{ .a = acc, .b = p_def } });
    _ = try f.addJmp(gpa, b_def, b_join, &.{d_sum});
    const s_sum = try f.appendInst(gpa, b_str, .add, .i64, .{ .bin = .{ .a = acc, .b = p_str } });
    _ = try f.addJmp(gpa, b_str, b_join, &.{s_sum});
    const o_sum = try f.appendInst(gpa, b_open, .add, .i64, .{ .bin = .{ .a = acc, .b = k2 } });
    _ = try f.addJmp(gpa, b_open, b_join, &.{o_sum});
    const cl_sum = try f.appendInst(gpa, b_close, .add, .i64, .{ .bin = .{ .a = acc, .b = k3 } });
    _ = try f.addJmp(gpa, b_close, b_join, &.{cl_sum});
    const pu_sum = try f.appendInst(gpa, b_punct, .add, .i64, .{ .bin = .{ .a = acc, .b = k4 } });
    _ = try f.addJmp(gpa, b_punct, b_join, &.{pu_sum});
    const nu_sum = try f.appendInst(gpa, b_num, .add, .i64, .{ .bin = .{ .a = acc, .b = k5 } });
    _ = try f.addJmp(gpa, b_num, b_join, &.{nu_sum});
    const li_sum = try f.appendInst(gpa, b_lit, .add, .i64, .{ .bin = .{ .a = acc, .b = k6 } });
    _ = try f.addJmp(gpa, b_lit, b_join, &.{li_sum});

    _ = try f.addRet(gpa, b_join, &.{p_join});

    var expected: [256]u64 = undefined;
    for (0..256) |b| {
        expected[b] = evalSsaFunc(&f, &.{ b, 1000 }).ok;
    }

    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);

    var br_table_count: usize = 0;
    var shl_count: usize = 0;
    for (f.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .br_table) br_table_count += 1;
            if (inst.op == .shl) shl_count += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), br_table_count);
    try testing.expectEqual(@as(usize, 2), shl_count);

    for (0..256) |b| {
        try testing.expectEqual(expected[b], evalSsaFunc(&f, &.{ b, 1000 }).ok);
    }
}

test "switch bitmask edge cases: span==63, u64 wraparound near maxInt, all_covered elision, self-loop, and negative guards" {
    const gpa = testing.allocator;

    // 1. Exact span == 63 near maxInt(u64) on `.i64`:
    //    Must NOT overflow `1 << 64` or wrap incorrectly on `0`, `base - 1`, `maxInt(u64)`.
    {
        const base: u64 = std.math.maxInt(u64) - 63;
        var f = Func.init("u64_span63_bitmask", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b1 = try f.addBlock(gpa);
        const b2 = try f.addBlock(gpa);
        const b3 = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrTable(gpa, bb0, x, b_def, &.{}, &.{
            .{ .lo = base, .hi = base, .target = b1, .args = &.{} },
            .{ .lo = base + 31, .hi = base + 31, .target = b1, .args = &.{} },
            .{ .lo = base + 32, .hi = base + 32, .target = b2, .args = &.{} },
            .{ .lo = base + 63, .hi = base + 63, .target = b2, .args = &.{} },
            .{ .lo = base + 10, .hi = base + 12, .target = b3, .args = &.{} },
        });
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b1, .i64, 1);
        _ = try f.addRet(gpa, b1, &.{r1});
        const r2 = try f.addIconst(gpa, b2, .i64, 2);
        _ = try f.addRet(gpa, b2, &.{r2});
        const r3 = try f.addIconst(gpa, b3, .i64, 3);
        _ = try f.addRet(gpa, b3, &.{r3});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                try testing.expect(f.instConst(tid).op != .br_table);
            }
        }

        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{base - 1}).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{base}).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{base + 1}).ok);
        try testing.expectEqual(@as(u64, 3), evalSsaFunc(&f, &.{base + 10}).ok);
        try testing.expectEqual(@as(u64, 3), evalSsaFunc(&f, &.{base + 12}).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{base + 31}).ok);
        try testing.expectEqual(@as(u64, 2), evalSsaFunc(&f, &.{base + 32}).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{base + 62}).ok);
        try testing.expectEqual(@as(u64, 2), evalSsaFunc(&f, &.{std.math.maxInt(u64)}).ok);
    }

    // 2. All-covered 2-target cluster (`min_lo == 0`, 0..3 fully partitioned into 4 alternating cases):
    //    only 2 `br_if`s total (1 range guard + 1 bitmask test; 2nd target is direct else-branch).
    {
        var f = Func.init("all_covered_bitmask", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b_even = try f.addBlock(gpa);
        const b_odd = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addBrTable(gpa, bb0, x, b_def, &.{}, &.{
            .{ .lo = 0, .hi = 0, .target = b_even, .args = &.{} },
            .{ .lo = 1, .hi = 1, .target = b_odd, .args = &.{} },
            .{ .lo = 2, .hi = 2, .target = b_even, .args = &.{} },
            .{ .lo = 3, .hi = 3, .target = b_odd, .args = &.{} },
        });
        const rd = try f.addIconst(gpa, b_def, .i64, 9);
        _ = try f.addRet(gpa, b_def, &.{rd});
        const re = try f.addIconst(gpa, b_even, .i64, 2);
        _ = try f.addRet(gpa, b_even, &.{re});
        const ro = try f.addIconst(gpa, b_odd, .i64, 1);
        _ = try f.addRet(gpa, b_odd, &.{ro});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_cnt: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                const op = f.instConst(tid).op;
                try testing.expect(op != .br_table);
                if (op == .br_if) br_if_cnt += 1;
            }
        }
        try testing.expectEqual(@as(usize, 2), br_if_cnt);

        try testing.expectEqual(@as(u64, 2), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{1}).ok);
        try testing.expectEqual(@as(u64, 2), evalSsaFunc(&f, &.{2}).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{3}).ok);
        try testing.expectEqual(@as(u64, 9), evalSsaFunc(&f, &.{4}).ok);
        try testing.expectEqual(@as(u64, 9), evalSsaFunc(&f, &.{0xffff_ffff}).ok);
    }

    // 3. Negative guard: dense 6-target switch `0..5` MUST remain a single `br_table`!
    {
        var f = Func.init("dense_6target_keep", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        var arms: [6]BlockId = undefined;
        var cases: [6]Func.SwitchCaseInput = undefined;
        for (0..6) |i| {
            arms[i] = try f.addBlock(gpa);
            cases[i] = .{ .lo = i, .hi = i, .target = arms[i], .args = &.{} };
        }
        const x = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, x, b_def, &.{}, &cases);
        const rd = try f.addIconst(gpa, b_def, .i64, 99);
        _ = try f.addRet(gpa, b_def, &.{rd});
        for (0..6) |i| {
            const rv = try f.addIconst(gpa, arms[i], .i64, i + 10);
            _ = try f.addRet(gpa, arms[i], &.{rv});
        }

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_table_cnt: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_table) br_table_cnt += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_table_cnt);
    }

    // 4. Negative guard: tiny 2-case switch `0 => B1, 1 => B2` MUST remain a `br_table`.
    {
        var f = Func.init("tiny_2case_keep", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b1 = try f.addBlock(gpa);
        const b2 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, x, b_def, &.{}, &.{
            .{ .lo = 0, .hi = 0, .target = b1, .args = &.{} },
            .{ .lo = 1, .hi = 1, .target = b2, .args = &.{} },
        });
        const r0 = try f.addIconst(gpa, b_def, .i64, 0);
        _ = try f.addRet(gpa, b_def, &.{r0});
        const r1 = try f.addIconst(gpa, b1, .i64, 1);
        _ = try f.addRet(gpa, b1, &.{r1});
        const r2 = try f.addIconst(gpa, b2, .i64, 2);
        _ = try f.addRet(gpa, b2, &.{r2});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_table_cnt: usize = 0;
        for (f.blocks.items) |*blk| {
            if (blk.terminator()) |tid| {
                if (f.instConst(tid).op == .br_table) br_table_cnt += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_table_cnt);
    }

    // 5. Self-looping `br_table` targeting its own block header with mutated block params.
    {
        var f = Func.init("self_loop_bitmask_switch", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const b_loop = try f.addBlock(gpa);
        const b_exit = try f.addBlock(gpa);

        const init_s = try f.addBlockParam(gpa, bb0, .i8);
        const z64 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, b_loop, &.{ init_s, z64 });

        const state = try f.addBlockParam(gpa, b_loop, .i8);
        const steps = try f.addBlockParam(gpa, b_loop, .i64);
        const one8 = try f.addIconst(gpa, b_loop, .i8, 1);
        const two8 = try f.addIconst(gpa, b_loop, .i8, 2);
        const one64 = try f.addIconst(gpa, b_loop, .i64, 1);
        const s_plus1 = try f.appendInst(gpa, b_loop, .add, .i8, .{ .bin = .{ .a = state, .b = one8 } });
        const s_plus2 = try f.appendInst(gpa, b_loop, .add, .i8, .{ .bin = .{ .a = state, .b = two8 } });
        const next_steps = try f.appendInst(gpa, b_loop, .add, .i64, .{ .bin = .{ .a = steps, .b = one64 } });

        _ = try f.addBrTable(gpa, b_loop, state, b_exit, &.{steps}, &.{
            .{ .lo = 1, .hi = 1, .target = b_loop, .args = &.{ s_plus1, next_steps } },
            .{ .lo = 3, .hi = 3, .target = b_loop, .args = &.{ s_plus1, next_steps } },
            .{ .lo = 2, .hi = 2, .target = b_loop, .args = &.{ s_plus2, next_steps } },
            .{ .lo = 4, .hi = 4, .target = b_loop, .args = &.{ s_plus2, next_steps } },
        });

        const res = try f.addBlockParam(gpa, b_exit, .i64);
        _ = try f.addRet(gpa, b_exit, &.{res});

        var want: [8]u64 = undefined;
        for (0..8) |s| want[s] = evalSsaFunc(&f, &.{s}).ok;

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        for (0..8) |s| {
            try testing.expectEqual(want[s], evalSsaFunc(&f, &.{s}).ok);
        }
    }
}

test "multi-block loop backedge step: GVN preserves add(next, 1) and cache version >= 69" {
    const gpa = testing.allocator;

    var f = Func.init("multiblock_backedge_step", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_hot = try f.addBlock(gpa);
    const bb_esc = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const base = try f.addBlockParam(gpa, bb0, .ptr);
    const len = try f.addBlockParam(gpa, bb0, .i64);
    const z64 = try f.addIconst(gpa, bb0, .i64, 0);
    const one64 = try f.addIconst(gpa, bb0, .i64, 1);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ z64, z64 });

    const pos = try f.addBlockParam(gpa, bb_hdr, .i64);
    const hash = try f.addBlockParam(gpa, bb_hdr, .i64);
    const p1 = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = pos } });
    const ch = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = pos, .b = one64 } });
    const c_bs = try f.addIconst(gpa, bb_hdr, .i8, 92);
    const is_esc = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c_bs } });
    _ = try f.addBrIf(gpa, bb_hdr, is_esc, bb_esc, &.{}, bb_hot, &.{});

    const ch_z = try f.appendInst(gpa, bb_hot, .zext, .i64, .{ .un = .{ .a = ch } });
    const h1 = try f.appendInst(gpa, bb_hot, .bit_xor, .i64, .{ .bin = .{ .a = hash, .b = ch_z } });
    const cmp1 = try f.appendInst(gpa, bb_hot, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next, .b = len } });
    _ = try f.addBrIf(gpa, bb_hot, cmp1, bb_hdr, &.{ next, h1 }, bb_exit, &.{h1});

    const p2 = try f.appendInst(gpa, bb_esc, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = next } });
    const ch2 = try f.appendInst(gpa, bb_esc, .load, .i8, .{ .load = .{ .ptr = p2, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const next2 = try f.appendInst(gpa, bb_esc, .add, .i64, .{ .bin = .{ .a = next, .b = one64 } });
    const ch2_z = try f.appendInst(gpa, bb_esc, .zext, .i64, .{ .un = .{ .a = ch2 } });
    const h2 = try f.appendInst(gpa, bb_esc, .bit_xor, .i64, .{ .bin = .{ .a = hash, .b = ch2_z } });
    const cmp2 = try f.appendInst(gpa, bb_esc, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next2, .b = len } });
    _ = try f.addBrIf(gpa, bb_esc, cmp2, bb_hdr, &.{ next2, h2 }, bb_exit, &.{h2});

    const ret_v = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{ret_v});

    var cfg = try cfg_mod.Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    // GVN MUST preserve `next2 = add(next, 1)` rather than folding to `add(pos, 2)`.
    const next2_inst = f.instConst(next2);
    try testing.expectEqual(ir.Opcode.add, next2_inst.op);
    try testing.expectEqual(next, next2_inst.data.bin.a);

    // `CACHE_FORMAT_VERSION` must be bumped to >= 69.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 69);
}

test "regalloc greedy: local conflict in one sibling inner loop does not poison group_reg for sibling inner loop" {
    const gpa = testing.allocator;

    // Minimal 4-register GP target (`r0..r3`) with outer loop `bb_outer(h_out)` feeding
    // two disjoint inner loops `bb_inner1(h1)` (where `r0` is clobbered!) and `bb_inner2(h2)`
    // (where `r0` is free!). `h_out` gets `r0` (fixed return hint). `h1` must fall back
    // off `r0`, and MUST NOT overwrite `group_reg[hash]`, so `h2` still coalesces to `r0`!
    const target: mach.TargetDesc = .{
        .gp_allocatable = 0b01111, // r0..r3
        .gp_caller_saved = 0b01111,
        .gp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(4),
        .fp_allocatable = 0b1,
        .fp_caller_saved = 0b1,
        .fp_callee_saved = 0,
        .scratch_fp = mach.PhysReg.fromIndex(5),
    };
    var vf = mach.VFunc.init("group_reg_preserve", target);
    defer vf.deinit(gpa);

    const mb0 = try vf.addBlock(gpa);
    const mb_outer = try vf.addBlock(gpa);
    vf.blocks.items[mb_outer.index()].loop_depth = 1;
    const mb_inner1 = try vf.addBlock(gpa);
    vf.blocks.items[mb_inner1.index()].loop_depth = 2;
    const mb_inner2 = try vf.addBlock(gpa);
    vf.blocks.items[mb_inner2.index()].loop_depth = 2;
    const mb_exit = try vf.addBlock(gpa);

    const r0 = mach.PhysReg.fromIndex(0);
    const v_seed = try vf.addVReg(gpa, .gp, 8);
    const v_cond = try vf.addVReg(gpa, .gp, 8);
    const v_h_out = try vf.addBlockParam(gpa, mb_outer, .gp, 8);
    const v_h1 = try vf.addBlockParam(gpa, mb_inner1, .gp, 8);
    const v_h1_next = try vf.addVReg(gpa, .gp, 8);
    const v_h2 = try vf.addBlockParam(gpa, mb_inner2, .gp, 8);
    const v_h2_next = try vf.addVReg(gpa, .gp, 8);

    // mb0: def seed + cond -> mb_outer(seed)
    _ = try vf.appendInst(gpa, mb0, 1, &.{.{ .vreg = v_seed, .kind = .def }}, .{});
    _ = try vf.appendInst(gpa, mb0, 1, &.{.{ .vreg = v_cond, .kind = .def }}, .{});
    _ = try vf.appendInst(gpa, mb0, 2, &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, mb0, mb_outer, &.{v_seed});

    // mb_outer(h_out): branch to mb_inner1(h_out), mb_inner2(h_out), or mb_exit()
    _ = try vf.appendInst(gpa, mb_outer, 3, &.{.{ .vreg = v_cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, mb_outer, mb_inner1, &.{v_h_out});
    try vf.addEdge(gpa, mb_outer, mb_inner2, &.{v_h_out});
    try vf.addEdge(gpa, mb_outer, mb_exit, &.{});

    // mb_inner1(h1): `v_clob` is forced to `r0` with higher weight (extra uses) so it
    // claims `r0` in `mb_inner1` before the hash group allocates, forcing `h1` onto `r1`.
    // Because `h1` has longer span than `h2`, `h1` pops after `h_out` and BEFORE `h2`.
    const v_clob = try vf.addVReg(gpa, .gp, 8);
    const v_h1_mid = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, mb_inner1, 4, &.{
        .{ .vreg = v_clob, .kind = .def, .constraint = .{ .fixed = r0 } },
    }, .{});
    _ = try vf.appendInst(gpa, mb_inner1, 4, &.{
        .{ .vreg = v_h1_mid, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_h1, .kind = .use },
        .{ .vreg = v_clob, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, mb_inner1, 4, &.{
        .{ .vreg = v_h1_next, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_h1_mid, .kind = .use },
        .{ .vreg = v_clob, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, mb_inner1, 3, &.{
        .{ .vreg = v_cond, .kind = .use },
        .{ .vreg = v_clob, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, mb_inner1, mb_inner1, &.{v_h1_next});
    try vf.addEdge(gpa, mb_inner1, mb_outer, &.{v_h1_next});

    // mb_inner2(h2): `r0` is completely free! `h2`'s direct coalesce partner is `h2_next`
    // (unallocated when `h2` pops), so `h2` relies on `group_reg[root]` to inherit `r0`.
    const v_h2_mid = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, mb_inner2, 4, &.{
        .{ .vreg = v_h2_mid, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_h2, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, mb_inner2, 4, &.{
        .{ .vreg = v_h2_next, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_h2_mid, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, mb_inner2, 3, &.{.{ .vreg = v_cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, mb_inner2, mb_inner2, &.{v_h2_next});
    try vf.addEdge(gpa, mb_inner2, mb_outer, &.{v_h2_next});

    // mb_exit: fixed return in r0!
    _ = try vf.appendInst(gpa, mb_exit, 5, &.{
        .{ .vreg = v_h_out, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true } });

    _ = try mach.splitCriticalEdges(gpa, &vf);
    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    try testing.expectEqual(regalloc.Location{ .reg = r0 }, alloc.vreg_homes[v_h_out.index()]);
    try testing.expect(alloc.vreg_homes[v_h1.index()].reg != r0);
    // `h2` MUST still inherit `group_reg = r0` from `h_out` rather than `h1`'s fallback reg!
    try testing.expectEqual(regalloc.Location{ .reg = r0 }, alloc.vreg_homes[v_h2.index()]);
}

test "R1 Defect 1: splitSparseBrTableClusters and foldMultiTargetBrTableToBitmask clone ExtraRange (no aliasing)" {
    const gpa = testing.allocator;

    // 1. Sparse switch with non-uniform `default = b_def(x)` (guarded by `flag` -> `b_def(y)`
    //    so `eliminateUniformBlockParams` preserves `p_def`):
    //    `0 => b1`, gap `1..99`, `100, 104 => b2`, `102, 106 => b3`, `_ => b_def(x)`.
    //    After `splitSparseBrTableClusters`: `b_sw` branches `x <=u 0` to `bb_lo` (where
    //    `propagateDominatedEqualities` proves `x == 0`!) vs `bb_hi` (`100..106`).
    //    If `bb_lo` and `bb_hi` alias the same `def_args` `ExtraRange`, rewriting `x -> 0`
    //    in `bb_lo` silently corrupts `bb_hi`'s `def_args` so `x = 101` returns `0`!
    {
        var f = Func.init("r1_def_args_alias_split", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const b_sw = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b1 = try f.addBlock(gpa);
        const b2 = try f.addBlock(gpa);
        const b3 = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const p_def = try f.addBlockParam(gpa, b_def, .i64);

        _ = try f.addBrIf(gpa, bb0, flag, b_def, &.{y}, b_sw, &.{});
        _ = try f.addBrTable(gpa, b_sw, x, b_def, &.{x}, &.{
            .{ .lo = 0, .hi = 0, .target = b1, .args = &.{} },
            .{ .lo = 100, .hi = 100, .target = b2, .args = &.{} },
            .{ .lo = 102, .hi = 102, .target = b3, .args = &.{} },
            .{ .lo = 104, .hi = 104, .target = b2, .args = &.{} },
            .{ .lo = 106, .hi = 106, .target = b3, .args = &.{} },
        });

        _ = try f.addRet(gpa, b_def, &.{p_def});
        const r1 = try f.addIconst(gpa, b1, .i64, 1001);
        _ = try f.addRet(gpa, b1, &.{r1});
        const r2 = try f.addIconst(gpa, b2, .i64, 1002);
        _ = try f.addRet(gpa, b2, &.{r2});
        const r3 = try f.addIconst(gpa, b3, .i64, 1003);
        _ = try f.addRet(gpa, b3, &.{r3});

        const probe_inputs = [_]u64{ 0, 1, 99, 100, 101, 102, 103, 104, 105, 106, 107, 200 };
        var expected: [probe_inputs.len]u64 = undefined;
        for (probe_inputs, 0..) |inp, i| {
            expected[i] = evalSsaFunc(&f, &.{ inp, 777, 0 }).ok;
        }

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        // Verify every live terminator's non-empty ExtraRange is pairwise disjoint!
        var split_ranges: [32]ir.ExtraRange = undefined;
        var n_split_ranges: usize = 0;
        for (f.blocks.items) |*blk| {
            const tid = blk.terminator() orelse continue;
            const term = f.instConst(tid);
            switch (term.op) {
                .br_if => {
                    const br = f.getBrIf(term.data.br_if.payload);
                    if (br.then_args.len > 0) {
                        split_ranges[n_split_ranges] = br.then_args;
                        n_split_ranges += 1;
                    }
                    if (br.else_args.len > 0) {
                        split_ranges[n_split_ranges] = br.else_args;
                        n_split_ranges += 1;
                    }
                },
                .br_table => {
                    const view = f.getBrTable(term.data.br_table.payload);
                    if (view.default_args.len > 0) {
                        split_ranges[n_split_ranges] = view.default_args;
                        n_split_ranges += 1;
                    }
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(&f, @intCast(ci));
                        if (c.args.len > 0) {
                            split_ranges[n_split_ranges] = c.args;
                            n_split_ranges += 1;
                        }
                    }
                },
                else => {},
            }
        }
        try testing.expect(n_split_ranges >= 3);
        for (0..n_split_ranges) |i| {
            for (i + 1..n_split_ranges) |j| {
                const a = split_ranges[i];
                const b = split_ranges[j];
                try testing.expect((a.start + a.len <= b.start) or (b.start + b.len <= a.start));
            }
        }

        var cfg = try cfg_mod.Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        for (probe_inputs, 0..) |inp, i| {
            try testing.expectEqual(expected[i], evalSsaFunc(&f, &.{ inp, 777, 0 }).ok);
        }
        try testing.expectEqual(@as(u64, 777), evalSsaFunc(&f, &.{ 101, 777, 1 }).ok);
    }

    // 2. Direct `!all_covered` `foldMultiTargetBrTableToBitmask` with non-uniform `def_args`:
    //    both the range-guard `br_if` and the final mask-test `br_if` target `b_def(x)` and
    //    MUST own strictly disjoint `ExtraRange` spans in `f.extra`.
    {
        var f = Func.init("r1_def_args_alias_bitmask", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const b_sw = try f.addBlock(gpa);
        const b_def = try f.addBlock(gpa);
        const b1 = try f.addBlock(gpa);
        const b2 = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const p_def = try f.addBlockParam(gpa, b_def, .i64);

        _ = try f.addBrIf(gpa, bb0, flag, b_def, &.{y}, b_sw, &.{});
        _ = try f.addBrTable(gpa, b_sw, x, b_def, &.{x}, &.{
            .{ .lo = 10, .hi = 10, .target = b1, .args = &.{} },
            .{ .lo = 12, .hi = 12, .target = b2, .args = &.{} },
            .{ .lo = 14, .hi = 14, .target = b1, .args = &.{} },
            .{ .lo = 16, .hi = 16, .target = b2, .args = &.{} },
        });
        _ = try f.addRet(gpa, b_def, &.{p_def});
        const r1 = try f.addIconst(gpa, b1, .i64, 111);
        _ = try f.addRet(gpa, b1, &.{r1});
        const r2 = try f.addIconst(gpa, b2, .i64, 222);
        _ = try f.addRet(gpa, b2, &.{r2});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        // Collect every non-empty ExtraRange across all live `br_if` terminators and verify
        // pairwise disjointness (`r_a.start + r_a.len <= r_b.start` or vice versa).
        var ranges: [16]ir.ExtraRange = undefined;
        var n_ranges: usize = 0;
        for (f.blocks.items) |*blk| {
            const tid = blk.terminator() orelse continue;
            const term = f.instConst(tid);
            if (term.op != .br_if) continue;
            const br = f.getBrIf(term.data.br_if.payload);
            if (br.then_args.len > 0) {
                ranges[n_ranges] = br.then_args;
                n_ranges += 1;
            }
            if (br.else_args.len > 0) {
                ranges[n_ranges] = br.else_args;
                n_ranges += 1;
            }
        }
        // Entry `b_def(y)` + range-guard `b_def(x)` + final mask-test `b_def(x)` => >= 3 ranges.
        try testing.expect(n_ranges >= 3);
        for (0..n_ranges) |i| {
            for (i + 1..n_ranges) |j| {
                const a = ranges[i];
                const b = ranges[j];
                const disjoint = (a.start + a.len <= b.start) or (b.start + b.len <= a.start);
                try testing.expect(disjoint);
            }
        }

        try testing.expectEqual(@as(u64, 9), evalSsaFunc(&f, &.{ 9, 777, 0 }).ok);
        try testing.expectEqual(@as(u64, 111), evalSsaFunc(&f, &.{ 10, 777, 0 }).ok);
        try testing.expectEqual(@as(u64, 11), evalSsaFunc(&f, &.{ 11, 777, 0 }).ok);
        try testing.expectEqual(@as(u64, 222), evalSsaFunc(&f, &.{ 12, 777, 0 }).ok);
        try testing.expectEqual(@as(u64, 13), evalSsaFunc(&f, &.{ 13, 777, 0 }).ok);
        try testing.expectEqual(@as(u64, 17), evalSsaFunc(&f, &.{ 17, 777, 0 }).ok);
        try testing.expectEqual(@as(u64, 777), evalSsaFunc(&f, &.{ 10, 777, 1 }).ok);
    }
}
