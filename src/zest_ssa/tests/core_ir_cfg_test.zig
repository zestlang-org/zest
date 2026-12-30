//! Core IR, CFG, verifier, printer, mem2reg, simplify_cfg, GVN, LICM, func_cache, and GPU middle-end tests.

const std = @import("std");
const testing = std.testing;

const ir = @import("../ir.zig");
const cfg_mod = @import("../cfg.zig");
const verify_mod = @import("../verify.zig");
const print_mod = @import("../print.zig");
const mem2reg = @import("../mem2reg.zig");
const simplify_cfg = @import("../simplify_cfg.zig");
const gvn = @import("../gvn.zig");
const licm = @import("../licm.zig");
const schedule = @import("../schedule.zig");
const func_cache = @import("../func_cache.zig");
const eval_mod = @import("../eval.zig");
const a64_isel = @import("../arch/aarch64/isel.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const TargetConfig = ir.TargetConfig;
const MemFlags = ir.MemFlags;
const evalSsaFunc = helpers.evalSsaFunc;
const evalVecSsa = helpers.evalVecSsa;
const defaultTestCacheConfig = helpers.defaultTestCacheConfig;
const buildCacheTestFunc = helpers.buildCacheTestFunc;

test "M1: TargetConfig, ScalarType, ICmpCond/FCmpCond, and MemFlags" {
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const t32: TargetConfig = .{ .ptr_bits = 32, .endian = .big };

    try testing.expectEqual(@as(u32, 8), t64.ptrBytes());
    try testing.expectEqual(ir.ScalarType.i64, t64.ptrIntType());
    try testing.expectEqual(@as(u32, 4), t32.ptrBytes());
    try testing.expectEqual(ir.ScalarType.i32, t32.ptrIntType());

    try testing.expectEqual(@as(u16, 64), ir.ScalarType.ptr.bitSize(t64));
    try testing.expectEqual(@as(u16, 32), ir.ScalarType.ptr.bitSize(t32));
    try testing.expectEqual(@as(u32, 16), ir.ScalarType.i128.byteSize(t64));
    try testing.expectEqual(@as(u32, 32), ir.ScalarType.v256.byteSize(t64));

    for (std.meta.tags(ir.ICmpCond)) |c| {
        try testing.expectEqual(c, c.invert().invert());
        try testing.expectEqual(c, c.swap().swap());
    }
    for (std.meta.tags(ir.FCmpCond)) |c| {
        try testing.expectEqual(c, c.invert().invert());
        try testing.expectEqual(c, c.swap().swap());
    }

    const mf = MemFlags.fromAlign(16);
    try testing.expectEqual(@as(u32, 16), mf.alignment());
    try testing.expect(!mf.is_volatile);
}

test "M1: sum_loop IR construction, verification, CFG/DomTree/LoopInfo, and printer" {
    const gpa = testing.allocator;
    var f = Func.init("sum_loop", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const ss0 = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });

    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb2 = try f.addBlock(gpa);
    const bb3 = try f.addBlock(gpa);

    // bb0(v0: ptr, v1: i64):
    const p_base = try f.addBlockParam(gpa, bb0, .ptr);
    const p_len = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c8 = try f.addIconst(gpa, bb0, .i64, 8);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const saddr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss0, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = saddr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.addJmp(gpa, bb0, bb1, &.{ c0, c0 });

    // bb1(idx: i64, acc: i64):
    const idx = try f.addBlockParam(gpa, bb1, .i64);
    const acc = try f.addBlockParam(gpa, bb1, .i64);
    const cmp = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx, .b = p_len } });
    _ = try f.addBrIf(gpa, bb1, cmp, bb2, &.{}, bb3, &.{acc});

    // bb2:
    const byte_off = try f.appendInst(gpa, bb2, .mul, .i64, .{ .bin = .{ .a = idx, .b = c8 } });
    const elem_ptr = try f.appendInst(gpa, bb2, .ptr_add, .ptr, .{ .bin = .{ .a = p_base, .b = byte_off } });
    const elem = try f.appendInst(gpa, bb2, .load, .i64, .{ .load = .{ .ptr = elem_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const next_acc = try f.appendInst(gpa, bb2, .add, .i64, .{ .bin = .{ .a = acc, .b = elem } });
    const next_idx = try f.appendInst(gpa, bb2, .add, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
    _ = try f.addJmp(gpa, bb2, bb1, &.{ next_idx, next_acc });

    // bb3(result: i64):
    const result = try f.addBlockParam(gpa, bb3, .i64);
    _ = try f.addRet(gpa, bb3, &.{result});

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    try testing.expect(!cfg.is_irreducible);
    try testing.expectEqual(@as(usize, 4), cfg.rpo.len);
    try testing.expectEqual(bb0, cfg.rpo[0]);
    try testing.expectEqual(bb1, cfg.rpo[1]);

    // Dominators: bb0 -> bb1 -> {bb2, bb3}
    try testing.expectEqual(ir.BlockId.none, cfg.idom[bb0.index()]);
    try testing.expectEqual(bb0, cfg.idom[bb1.index()]);
    try testing.expectEqual(bb1, cfg.idom[bb2.index()]);
    try testing.expectEqual(bb1, cfg.idom[bb3.index()]);
    try testing.expect(cfg.dominates(bb0, bb2));
    try testing.expect(cfg.strictlyDominates(bb1, bb3));
    try testing.expect(!cfg.dominates(bb2, bb3));
    try testing.expect(!cfg.dominates(bb3, bb2));

    // LoopInfo: single natural loop {bb1, bb2} with header bb1, latch bb2
    try testing.expectEqual(@as(usize, 1), cfg.loops.len);
    try testing.expectEqual(bb1, cfg.loops[0].header);
    try testing.expectEqual(cfg_mod.LoopId.none, cfg.loops[0].parent);
    try testing.expectEqual(@as(u32, 1), cfg.loops[0].depth);
    try testing.expectEqual(@as(u32, 0), cfg.loop_depth[bb0.index()]);
    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb1.index()]);
    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb2.index()]);
    try testing.expectEqual(@as(u32, 0), cfg.loop_depth[bb3.index()]);
    try testing.expectEqual(@as(usize, 2), cfg.loopBlocks(cfg_mod.LoopId.fromIndex(0)).len);
    try testing.expectEqual(@as(usize, 1), cfg.loopLatches(cfg_mod.LoopId.fromIndex(0)).len);

    // Printer smoke check
    var out = std.Io.Writer.Allocating.init(gpa);
    defer out.deinit();
    try print_mod.writeFunc(&out.writer, &f, &cfg);
    const text = out.written();
    try testing.expect(std.mem.indexOf(u8, text, "fn @sum_loop") != null);
    try testing.expect(std.mem.indexOf(u8, text, "loop_depth=1") != null);
    try testing.expect(std.mem.indexOf(u8, text, "ss0: size=16 align=8") != null);
}

test "M1: nested loops, multi-latch header, diamond, br_table, and unreachable block" {
    const gpa = testing.allocator;
    var f = Func.init("nested_and_switch", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);

    const bb0 = try f.addBlock(gpa); // entry
    const bb1 = try f.addBlock(gpa); // outer header (2 latches: bb4, bb5)
    const bb2 = try f.addBlock(gpa); // inner header
    const bb3 = try f.addBlock(gpa); // inner body
    const bb4 = try f.addBlock(gpa); // outer latch A
    const bb5 = try f.addBlock(gpa); // outer latch B
    const bb6 = try f.addBlock(gpa); // exit
    const bb7 = try f.addBlock(gpa); // unreachable block

    const x = try f.addBlockParam(gpa, bb0, .i32);
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    _ = try f.addJmp(gpa, bb0, bb1, &.{x});

    // bb1 (outer header)
    const oi = try f.addBlockParam(gpa, bb1, .i32);
    const ocmp = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = oi, .b = c0 } });
    _ = try f.addBrIf(gpa, bb1, ocmp, bb2, &.{oi}, bb6, &.{oi});

    // bb2 (inner header)
    const ii = try f.addBlockParam(gpa, bb2, .i32);
    const icmp = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = ii, .b = c0 } });
    _ = try f.addBrIf(gpa, bb2, icmp, bb3, &.{}, bb4, &.{});

    // bb3 (inner body) -> br_table to bb2 (inner latch), bb4, or bb5 (second outer latch)
    const ii_next = try f.appendInst(gpa, bb3, .sub, .i32, .{ .bin = .{ .a = ii, .b = c1 } });
    _ = try f.addBrTable(gpa, bb3, ii_next, bb2, &.{ii_next}, &.{
        .{ .lo = 0, .hi = 0, .target = bb4, .args = &.{} },
        .{ .lo = 1, .hi = 3, .target = bb5, .args = &.{} },
    });

    // bb4 -> bb1 (latch A)
    const oi_a = try f.appendInst(gpa, bb4, .sub, .i32, .{ .bin = .{ .a = oi, .b = c1 } });
    _ = try f.addJmp(gpa, bb4, bb1, &.{oi_a});

    // bb5 -> bb1 (latch B)
    const oi_b = try f.appendInst(gpa, bb5, .sub, .i32, .{ .bin = .{ .a = oi, .b = c1 } });
    _ = try f.addJmp(gpa, bb5, bb1, &.{oi_b});

    // bb6 (exit)
    const out_v = try f.addBlockParam(gpa, bb6, .i32);
    _ = try f.addRet(gpa, bb6, &.{out_v});

    // bb7 (unreachable)
    _ = try f.appendInst(gpa, bb7, .trap, .void, .{ .none = {} });

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    try testing.expect(!cfg.is_irreducible);
    try testing.expect(!cfg.isReachable(bb7));
    try testing.expectEqual(@as(usize, 7), cfg.rpo.len);
    try testing.expectEqual(@as(usize, 2), cfg.loops.len);

    // Outer loop (bb1) encloses inner loop (bb2)
    try testing.expectEqual(bb1, cfg.loops[0].header);
    try testing.expectEqual(@as(u32, 1), cfg.loops[0].depth);
    try testing.expectEqual(@as(usize, 2), cfg.loopLatches(cfg_mod.LoopId.fromIndex(0)).len);
    try testing.expectEqual(bb2, cfg.loops[1].header);
    try testing.expectEqual(cfg_mod.LoopId.fromIndex(0), cfg.loops[1].parent);
    try testing.expectEqual(@as(u32, 2), cfg.loops[1].depth);

    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb1.index()]);
    try testing.expectEqual(@as(u32, 2), cfg.loop_depth[bb2.index()]);
    try testing.expectEqual(@as(u32, 2), cfg.loop_depth[bb3.index()]);
    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb4.index()]);
    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb5.index()]);
    try testing.expectEqual(@as(u32, 0), cfg.loop_depth[bb6.index()]);
}

test "M1: irreducible 2-entry loop detected accurately" {
    const gpa = testing.allocator;
    var f = Func.init("irreducible", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb2 = try f.addBlock(gpa);
    const bb3 = try f.addBlock(gpa);

    const cond = try f.addBlockParam(gpa, bb0, .i1);
    _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
    _ = try f.addJmp(gpa, bb1, bb2, &.{});
    _ = try f.addBrIf(gpa, bb2, cond, bb1, &.{}, bb3, &.{});
    _ = try f.addRet(gpa, bb3, &.{});

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    try testing.expect(cfg.is_irreducible);
    try testing.expectEqual(bb0, cfg.idom[bb1.index()]);
    try testing.expectEqual(bb0, cfg.idom[bb2.index()]);
    try testing.expectEqual(bb2, cfg.idom[bb3.index()]);
    try testing.expectEqual(@as(usize, 0), cfg.loops.len);
}

test "M1: verifier rejects malformed IR (all negative invariants)" {
    const gpa = testing.allocator;

    // 1. Empty function
    {
        var f = Func.init("empty", .{});
        defer f.deinit(gpa);
        try testing.expectError(error.EmptyFunction, verify_mod.verify(gpa, &f));
    }

    // 2. Entry block with predecessor
    {
        var f = Func.init("entry_pred", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addJmp(gpa, bb0, bb0, &.{});
        try testing.expectError(error.EntryBlockHasPredecessor, verify_mod.verify(gpa, &f));
    }

    // 3. Missing terminator
    {
        var f = Func.init("no_term", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addIconst(gpa, bb0, .i64, 1);
        try testing.expectError(error.MissingTerminator, verify_mod.verify(gpa, &f));
    }

    // 4. Mid-block terminator
    {
        var f = Func.init("mid_term", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.MidBlockTerminator, verify_mod.verify(gpa, &f));
    }

    // 5. Block arg count mismatch
    {
        var f = Func.init("arg_count", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addBlockParam(gpa, bb1, .i64);
        _ = try f.addJmp(gpa, bb0, bb1, &.{});
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.BlockArgCountMismatch, verify_mod.verify(gpa, &f));
    }

    // 6. Block arg type mismatch
    {
        var f = Func.init("arg_type", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const c = try f.addIconst(gpa, bb0, .i32, 7);
        _ = try f.addBlockParam(gpa, bb1, .i64);
        _ = try f.addJmp(gpa, bb0, bb1, &.{c});
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.BlockArgTypeMismatch, verify_mod.verify(gpa, &f));
    }

    // 7. Non-dominating cross-block use (sibling branch)
    {
        var f = Func.init("non_dom", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
        const v_only_in_bb1 = try f.addIconst(gpa, bb1, .i64, 42);
        _ = try f.addRet(gpa, bb1, &.{v_only_in_bb1});
        _ = try f.addRet(gpa, bb2, &.{v_only_in_bb1}); // illegal: bb1 does not dominate bb2!
        try testing.expectError(error.UseDoesNotDominate, verify_mod.verify(gpa, &f));
    }

    // 8. Same-block use-before-def
    {
        var f = Func.init("use_before_def", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = c1, .b = c1 } });
        // Swap order in bb0 so `sum` precedes `c1`!
        f.blocks.items[0].insts.items[0] = sum;
        f.blocks.items[0].insts.items[1] = c1;
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.UseDoesNotDominate, verify_mod.verify(gpa, &f));
    }

    // 9. Target-aware type mismatch: ptr_add with i64 offset on 32-bit target
    {
        var f = Func.init("ptr_add_32", .{ .ptr_bits = 32, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const off64 = try f.addIconst(gpa, bb0, .i64, 4);
        _ = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off64 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }

    // 10. Invalid zext (narrowing), invalid SlotId, invalid switch range, ret arity mismatch
    {
        var f = Func.init("bad_zext", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = a } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_slot", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ir.SlotId.fromIndex(0), .off = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidSlotRef, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_switch", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{
            .{ .lo = 5, .hi = 2, .target = bb1, .args = &.{} },
        });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidSwitchCaseRange, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_ret", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.RetArityMismatch, verify_mod.verify(gpa, &f));
    }
}

test "M1: adversarial review regressions (unreachable verify, br_table bounds/overlap, bitcast/atomic/target, print)" {
    const gpa = testing.allocator;

    // Finding 1a: unreachable block jumping to entry block bb0 must fail EntryBlockHasPredecessor.
    {
        var f = Func.init("unreach_entry_pred", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        _ = try f.addJmp(gpa, bb1, bb0, &.{});
        try testing.expectError(error.EntryBlockHasPredecessor, verify_mod.verify(gpa, &f));
    }

    // Finding 1b: unreachable block with invalid operand ref / bad slot / bad types must fail verify.
    {
        var f = Func.init("unreach_bad_op", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        _ = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = .none, .b = .none } });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidInstRef, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("unreach_bad_slot", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        _ = try f.appendInst(gpa, bb1, .stack_addr, .ptr, .{
            .slot_off = .{ .slot = ir.SlotId.fromIndex(99), .off = 0 },
        });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidSlotRef, verify_mod.verify(gpa, &f));
    }

    // Finding 2 & 3: negative load/store offset prints `[v0-8]`, 0-case br_table has no leading comma,
    // and printer safely formats `.none` IDs without panicking.
    {
        var f = Func.init("print_edges", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const k = try f.addBlockParam(gpa, bb0, .i32);
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = -8, .flags = MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = p, .val = v, .off = -16, .flags = MemFlags.fromAlign(8) },
        });
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{});
        _ = try f.addRet(gpa, bb1, &.{});
        try verify_mod.verify(gpa, &f);

        var out = std.Io.Writer.Allocating.init(gpa);
        defer out.deinit();
        try print_mod.writeFunc(&out.writer, &f, null);
        const text = out.written();
        try testing.expect(std.mem.indexOf(u8, text, "[v0-8]") != null);
        try testing.expect(std.mem.indexOf(u8, text, "[v0-16]") != null);
        try testing.expect(std.mem.indexOf(u8, text, "+-") == null);
        try testing.expect(std.mem.indexOf(u8, text, "[_=>bb1()]") != null);
    }
    {
        var f = Func.init("print_none_safe", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = .none, .b = .none } });
        _ = try f.addRet(gpa, bb0, &.{});
        var out = std.Io.Writer.Allocating.init(gpa);
        defer out.deinit();
        try print_mod.writeFunc(&out.writer, &f, null);
        try testing.expect(std.mem.indexOf(u8, out.written(), "v_none") != null);
    }

    // Finding 4: br_table out-of-range for i8, i128 discriminant, and overlapping cases.
    {
        var f = Func.init("switch_oob", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{
            .{ .lo = 0, .hi = 300, .target = bb1, .args = &.{} },
        });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidSwitchCaseRange, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("switch_i128", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i128);
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{});
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("switch_overlap", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{
            .{ .lo = 0, .hi = 5, .target = bb1, .args = &.{} },
            .{ .lo = 3, .hi = 8, .target = bb1, .args = &.{} },
        });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidSwitchCaseRange, verify_mod.verify(gpa, &f));
    }

    // Finding 5: bitcast ptr, same-type float_cast, invalid atomics, invalid slot alignment.
    {
        var f = Func.init("bitcast_ptr", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .bitcast, .i64, .{ .un = .{ .a = p } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("same_float_cast", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        _ = try f.appendInst(gpa, bb0, .float_cast, .f64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("unaligned_atomic", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = .{ .is_atomic = true, .align_log2 = 0 } },
        });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("atomic_memcpy", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{ .is_atomic = true } },
        });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_slot_align", .{});
        defer f.deinit(gpa);
        try f.slots.append(gpa, .{ .size = 8, .alignment = 3 });
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidSlotRef, verify_mod.verify(gpa, &f));
    }

    // Finding 6: invalid TargetConfig.ptr_bits must return VerifyError (not panic).
    {
        var f: Func = .{
            .name = "bad_target",
            .target = .{ .ptr_bits = 16, .endian = .little },
        };
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidTargetConfig, verify_mod.verify(gpa, &f));
    }

    // Self-loop + duplicate outgoing edge `br_if c, bb1(x), bb1(y)`
    {
        var f = Func.init("self_loop_dup_edge", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addIconst(gpa, bb0, .i64, 1);
        const b = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{a}, bb1, &.{b});
        const v = try f.addBlockParam(gpa, bb1, .i64);
        _ = try f.addBrIf(gpa, bb1, cond, bb1, &.{v}, bb2, &.{v});
        const out_v = try f.addBlockParam(gpa, bb2, .i64);
        _ = try f.addRet(gpa, bb2, &.{out_v});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expect(!cfg.is_irreducible);
        try testing.expectEqual(@as(usize, 1), cfg.loops.len);
        try testing.expectEqual(bb1, cfg.loops[0].header);
        try testing.expectEqual(@as(usize, 1), cfg.loopBlocks(cfg_mod.LoopId.fromIndex(0)).len);
        try testing.expectEqual(@as(usize, 1), cfg.loopLatches(cfg_mod.LoopId.fromIndex(0)).len);
        try testing.expectEqual(@as(usize, 2), cfg.preds(bb1).len); // bb0 (deduped) and bb1
    }

    // M2 Neon Finding 5: iconst imm64 must fit in inst.ty bit width.
    {
        var f = Func.init("unmasked_i8_iconst", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addIconst(gpa, bb0, .i8, @as(u64, @bitCast(@as(i64, -1))));
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("unmasked_i1_iconst", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addIconst(gpa, bb0, .i1, 2);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
    }
}

// ============================================================================
// M3: Target-Independent Machine Layer (`mach.zig`) & Linear-Scan RA (`regalloc.zig`)
// ============================================================================

test "M5: mem2reg loop promotion, byte-slice SROA, cross-var swap, trivial-phi elim, and uninit undef" {
    const gpa = testing.allocator;

    // 1. Classic scalar loop (`i`, `acc`, and loop-invariant `step` in StackSlots!)
    //    `i` and `acc` become 2 loop-header block params; `step` gets trivial-phi eliminated!
    {
        var f = Func.init("m5_loop_promote", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s_i = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const s_acc = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const s_step = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const p_i = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_i, .off = 0 } });
        const p_acc = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_acc, .off = 0 } });
        const p_step = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_step, .off = 0 } });
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const step_c = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_i, .val = zero, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_acc, .val = zero, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_step, .val = step_c, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const cur_i = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_i, .off = 0, .flags = .{} } });
        const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = cur_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_body, &.{}, bb_exit, &.{});

        const cur_acc = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = p_acc, .off = 0, .flags = .{} } });
        const cur_step = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = p_step, .off = 0, .flags = .{} } });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = cur_acc, .b = cur_step } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = cur_i, .b = one } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = p_acc, .val = next_acc, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = p_i, .val = next_i, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{});

        const final_acc = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = p_acc, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_exit, &.{final_acc});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 3), st.slots_promoted);
        try testing.expectEqual(@as(u32, 3), st.vars_created);
        try testing.expectEqual(@as(u32, 4), st.loads_eliminated);
        try testing.expectEqual(@as(u32, 5), st.stores_eliminated);
        // Only `i` and `acc` need block params on `bb_hdr`; loop-invariant `step` must NOT get one!
        try testing.expectEqual(@as(u32, 2), st.block_params_added);
        try testing.expectEqual(@as(usize, 2), f.blockConst(bb_hdr).params.items.len);
        // All 3 stack slots reclaimed to size 0!
        for (f.slots.items) |slot| try testing.expectEqual(@as(u32, 0), slot.size);
    }

    // 2. Multi-field byte-slice SROA (16B slice/struct slot: field0 at +0: ptr, field1 at +8: i64 via ptr_add + load.off)
    {
        var f = Func.init("m5_byte_slice_sroa", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s_pair = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const bb_j = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p_in = try f.addBlockParam(gpa, bb0, .ptr);
        const a_in = try f.addBlockParam(gpa, bb0, .i64);
        const b_in = try f.addBlockParam(gpa, bb0, .i64);

        const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_pair, .off = 0 } });
        const off8 = try f.addIconst(gpa, bb0, .i64, 8);
        const f1_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = p_in, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

        _ = try f.appendInst(gpa, bb_t, .store, .void, .{ .store = .{ .ptr = f1_ptr, .val = a_in, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_t, bb_j, &.{});

        _ = try f.appendInst(gpa, bb_f, .store, .void, .{ .store = .{ .ptr = base, .val = b_in, .off = 8, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_f, bb_j, &.{});

        const ld_ptr = try f.appendInst(gpa, bb_j, .load, .ptr, .{ .load = .{ .ptr = base, .off = 0, .flags = .{} } });
        const ld_len = try f.appendInst(gpa, bb_j, .load, .i64, .{ .load = .{ .ptr = f1_ptr, .off = 0, .flags = .{} } });
        const p_int = try f.appendInst(gpa, bb_j, .ptr_to_int, .i64, .{ .un = .{ .a = ld_ptr } });
        const sum = try f.appendInst(gpa, bb_j, .add, .i64, .{ .bin = .{ .a = p_int, .b = ld_len } });
        _ = try f.addRet(gpa, bb_j, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 1), st.slots_promoted);
        try testing.expectEqual(@as(u32, 2), st.vars_created);
        // Only field1 (+8) differs between bb_t and bb_f -> exactly 1 block param on bb_j!
        try testing.expectEqual(@as(u32, 1), st.block_params_added);
        try testing.expectEqual(@as(u32, 0), f.slots.items[0].size);
    }

    // 3. Mutually-recursive cross-variable swap in a self-loop (`a, b = b, a`) + unreachable pred!
    {
        var f = Func.init("m5_cross_var_swap_and_unreach", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const sa = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const sb = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa); // unreachable pred targeting bb_loop!

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const pa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sa, .off = 0 } });
        const pb = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sb, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pa, .val = x, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pb, .val = y, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{});

        const la = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = pa, .off = 0, .flags = .{} } });
        const lb = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = pb, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = pa, .val = lb, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = pb, .val = la, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{}, bb_exit, &.{});

        const out_a = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = pa, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_exit, &.{out_a});

        // Unreachable block jumping into `bb_loop` must also receive updated edge args!
        _ = try f.addJmp(gpa, bb_dead, bb_loop, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 2), st.slots_promoted);
        try testing.expectEqual(@as(u32, 2), st.block_params_added);
        try testing.expectEqual(@as(usize, 2), f.blockConst(bb_loop).params.items.len);
    }

    // 4. Uninitialized read before store emits entry `undef` and verifies cleanly.
    {
        var f = Func.init("m5_uninit_read", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.slots_promoted);
        try testing.expectEqual(@as(u32, 1), st.loads_eliminated);
    }
}

test "M5: mem2reg escape & alias safety (volatile, atomic, addr-stored, partial overlap, type pun)" {
    const gpa = testing.allocator;

    // 1. Volatile access must NOT be promoted.
    {
        var f = Func.init("m5_volatile_no_promote", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const s = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        const c = try f.addIconst(gpa, bb0, .i64, 42);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 0, .flags = .{ .is_volatile = true } } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.slots_promoted);
        try testing.expectEqual(@as(u32, 8), f.slots.items[0].size);
    }

    // 2. Storing slot address into an external pointer genuinely escapes that slot!
    {
        var f = Func.init("m5_store_addr_escapes", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const s_inner = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const ext_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const p_inner = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_inner, .off = 0 } });
        const c = try f.addIconst(gpa, bb0, .i64, 7);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_inner, .val = c, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ext_ptr, .val = p_inner, .off = 0, .flags = .{} } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_inner, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // `s_inner` escaped through `ext_ptr` and MUST NOT be promoted!
        try testing.expectEqual(@as(u32, 0), st.slots_promoted);
        try testing.expectEqual(@as(u32, 8), f.slots.items[0].size);
    }

    // 3. Partial byte-slice overlap (u32 at +0, u8 at +1) must NOT promote!
    {
        var f = Func.init("m5_partial_overlap", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const s = try f.addSlot(gpa, .{ .size = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        const c = try f.addIconst(gpa, bb0, .i32, 0x1234);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 0, .flags = .{} } });
        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{b1});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.slots_promoted);
        try testing.expectEqual(@as(u32, 4), f.slots.items[0].size);
    }

    // 4. Mismatched ScalarType at same offset (store i64, load f64) must NOT promote!
    {
        var f = Func.init("m5_type_pun", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const s = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        const c = try f.addIconst(gpa, bb0, .i64, 0x3ff0_0000_0000_0000);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 0, .flags = .{} } });
        const v = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.slots_promoted);
        try testing.expectEqual(@as(u32, 8), f.slots.items[0].size);
    }

    // 5. M5 Neon Finding 2: deep 3000-block single-predecessor chain must not overflow stack!
    {
        var f = Func.init("m5_deep_chain", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const s = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = x, .off = 0, .flags = .{} } });

        var prev = bb0;
        for (0..3000) |_| {
            const next = try f.addBlock(gpa);
            _ = try f.addJmp(gpa, prev, next, &.{});
            prev = next;
        }
        const loaded = try f.appendInst(gpa, prev, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, prev, &.{loaded});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.slots_promoted);
        try testing.expectEqual(@as(u32, 0), st.block_params_added);
        try testing.expectEqual(@as(u32, 0), f.slots.items[0].size);
    }
}

// ============================================================================
// M6: Target-Independent SimplifyCFG + Jump Threading + DomTree GVN/InstCombine
// ============================================================================

test "M6: simplify_cfg (unreach fold vs trap preserve, bounce forwarding, block merge, jump threading)" {
    const gpa = testing.allocator;

    // 1. Pure `.unreach` arm MUST fold to unconditional jmp, while `.trap` MUST be preserved!
    {
        var f = Func.init("m6_unreach_vs_trap", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_unreach = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_trap = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);

        const c1 = try f.addBlockParam(gpa, bb0, .i1);
        const c2 = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, c1, bb_unreach, &.{}, bb_mid, &.{});
        _ = try f.appendInst(gpa, bb_unreach, .unreach, .void, .{ .none = {} });
        _ = try f.addBrIf(gpa, bb_mid, c2, bb_trap, &.{}, bb_ok, &.{});
        _ = try f.appendInst(gpa, bb_trap, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, bb_ok, &.{x});

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.unreach_folded);
        // bb0 merged with bb_mid, bb_unreach compacted away; bb_trap & bb_ok remain!
        try testing.expectEqual(@as(usize, 3), f.blocks.items.len);
        // Ensure `.trap` survived!
        var saw_trap = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .trap) saw_trap = true;
            }
        }
        try testing.expect(saw_trap);
    }

    // 2. Jump threading (`found_existing: i1` block param specialized along constant edges!)
    {
        var f = Func.init("m6_jump_threading", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_dispatch = try f.addBlock(gpa);
        const bb_found = try f.addBlock(gpa);
        const bb_missing = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const v_in = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});

        const t1 = try f.addIconst(gpa, bb_a, .i1, 1);
        const k10 = try f.addIconst(gpa, bb_a, .i64, 10);
        const va = try f.appendInst(gpa, bb_a, .add, .i64, .{ .bin = .{ .a = v_in, .b = k10 } });
        _ = try f.addJmp(gpa, bb_a, bb_dispatch, &.{ t1, va });

        const f0 = try f.addIconst(gpa, bb_b, .i1, 0);
        const k20 = try f.addIconst(gpa, bb_b, .i64, 20);
        const vb = try f.appendInst(gpa, bb_b, .add, .i64, .{ .bin = .{ .a = v_in, .b = k20 } });
        _ = try f.addJmp(gpa, bb_b, bb_dispatch, &.{ f0, vb });

        const p_found = try f.addBlockParam(gpa, bb_dispatch, .i1);
        const p_val = try f.addBlockParam(gpa, bb_dispatch, .i64);
        _ = try f.addBrIf(gpa, bb_dispatch, p_found, bb_found, &.{p_val}, bb_missing, &.{p_val});

        const fp = try f.addBlockParam(gpa, bb_found, .i64);
        const k1 = try f.addIconst(gpa, bb_found, .i64, 1);
        const rf = try f.appendInst(gpa, bb_found, .add, .i64, .{ .bin = .{ .a = fp, .b = k1 } });
        _ = try f.addRet(gpa, bb_found, &.{rf});

        const mp = try f.addBlockParam(gpa, bb_missing, .i64);
        const k2 = try f.addIconst(gpa, bb_missing, .i64, 2);
        const rm = try f.appendInst(gpa, bb_missing, .sub, .i64, .{ .bin = .{ .a = mp, .b = k2 } });
        _ = try f.addRet(gpa, bb_missing, &.{rm});

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        // Both bb_a and bb_b threaded straight through bb_dispatch, then merged with bb_found/bb_missing!
        try testing.expect(st.jumps_threaded >= 2);
        try testing.expectEqual(@as(usize, 3), f.blocks.items.len); // bb0, bb_a+bb_found, bb_b+bb_missing!
    }
}

test "M6: gvn (domtree CSE, constant fold, mul->shl, rem_u->and, rotate recognition, pure DCE)" {
    const gpa = testing.allocator;

    var f = Func.init("m6_gvn_instcombine", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const x = try f.addBlockParam(gpa, bb0, .i64);

    // 1. Constant folding: (3 + 5) * 2 = 16
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);
    const c5 = try f.addIconst(gpa, bb0, .i64, 5);
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    const sum35 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = c3, .b = c5 } });
    const prod16 = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = sum35, .b = c2 } });

    // 2. Strength reduction: `mul x, 8` -> `shl x, 3`; `rem_u x, 16` -> `bit_and x, 15`
    const c8 = try f.addIconst(gpa, bb0, .i64, 8);
    const m8 = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = x, .b = c8 } });
    const r16 = try f.appendInst(gpa, bb0, .rem_u, .i64, .{ .bin = .{ .a = m8, .b = prod16 } });

    // 3. Rotate recognition: `(x << 13) | (x >> 51)` -> `rotl(x, 13)`
    const k13 = try f.addIconst(gpa, bb0, .i64, 13);
    const k51 = try f.addIconst(gpa, bb0, .i64, 51);
    const sl = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x, .b = k13 } });
    const sr = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = k51 } });
    const rot = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = sl, .b = sr } });

    // 4. Dead pure computation (must be DCE'd!)
    const dead_sub = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = x, .b = c5 } });
    _ = dead_sub;

    _ = try f.addJmp(gpa, bb0, bb1, &.{});

    // 5. Dominating GVN CSE across blocks: duplicate `mul x, 8` (commutative `8 * x`) in bb1!
    const c8_dup = try f.addIconst(gpa, bb1, .i64, 8);
    const m8_dup = try f.appendInst(gpa, bb1, .mul, .i64, .{ .bin = .{ .a = c8_dup, .b = x } });
    const s1 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = r16, .b = rot } });
    const s2 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = s1, .b = m8_dup } });
    _ = try f.addRet(gpa, bb1, &.{s2});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const st = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expect(st.consts_folded >= 2);
    try testing.expect(st.insts_simplified >= 3);
    try testing.expect(st.gvn_hits >= 1);
    try testing.expect(st.dce_removed >= 3);

    // Verify zero `.mul` and zero `.rem_u` remain, and `.rotl` was synthesized!
    var saw_mul = false;
    var saw_rem = false;
    var saw_rotl = false;
    for (f.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .mul) saw_mul = true;
            if (op == .rem_u) saw_rem = true;
            if (op == .rotl) saw_rotl = true;
        }
    }
    try testing.expect(!saw_mul);
    try testing.expect(!saw_rem);
    try testing.expect(saw_rotl);
}

test "M6 Neon regression: tryFoldRotate u64 overflow & x86_64 isel rejects i1 shifts/rotates & mergeLinearBlocks cycle guard" {
    const gpa = testing.allocator;

    // 1. Finding #1: `(x << 13) | (x >> (maxInt(u64) - 12))` must NOT overflow u64 addition in `tryFoldRotate`.
    {
        var f = Func.init("m6_neon_rot_overflow", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k13 = try f.addIconst(gpa, bb0, .i64, 13);
        // 13 + (maxInt(u64) - 12) wraps u64!
        const khuge = try f.addIconst(gpa, bb0, .i64, std.math.maxInt(u64) - 12);
        const sl = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x, .b = k13 } });
        const sr = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = khuge } });
        const res = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = sl, .b = sr } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        for (f.blocks.items[0].insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .rotl);
        }
    }

    // 2. Finding #3: unreachable cyclic block-param chain must not hang `simplify_cfg`.
    {
        var f = Func.init("m6_neon_unreach_cycle", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addRet(gpa, bb0, &.{c0});

        const pa = try f.addBlockParam(gpa, bb_a, .i64);
        const pb = try f.addBlockParam(gpa, bb_b, .i64);
        _ = try f.addJmp(gpa, bb_a, bb_b, &.{pa});
        _ = try f.addJmp(gpa, bb_b, bb_a, &.{pb});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 1), f.blocks.items.len);
    }
}

test "M7: IR/verify/print/gvn/mem2reg for uav, arg_addr, call_arg_addr, call_ret2, vzero/vbin/vreduce" {
    const gpa = testing.allocator;

    var f = Func.init("m7_new_ops", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    f.call_stack_bytes = 24;
    f.call_stack_align = 16;

    const uav_id = try f.addUav(gpa, 123, 456);
    const bb0 = try f.addBlock(gpa);

    const uav_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav_id } });
    const arg_p = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
    const carg_p = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 0 });

    const c_in = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = arg_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = carg_p, .val = c_in, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // 2-reg slice-returning call with fused `.call_ret2`.
    const call_id = try f.addCall(gpa, bb0, .ptr, .nav, 77, 0, &.{uav_ptr});
    const call_len = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = call_id } });

    // Vector slot promoted by mem2reg + vzero + vbin + vreduce.
    const vslot = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
    const vptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = vslot, .off = 0 } });
    const vz = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = vptr, .val = vz, .off = 0, .flags = MemFlags.fromAlign(32) } });
    const vld = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = vptr, .off = 0, .flags = MemFlags.fromAlign(32) } });
    const vsum = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .add, .elem = .i64, .a = vld, .b = vz } });
    const vred = try f.appendInst(gpa, bb0, .vreduce, .i64, .{ .vred = .{ .op = .add, .elem = .i64, .a = vsum } });

    const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = call_len, .b = vred } });
    _ = try f.addRet(gpa, bb0, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const m2r = try mem2reg.run(gpa, &f, &cfg);
    try testing.expectEqual(@as(u32, 1), m2r.slots_promoted);
    _ = try gvn.run(gpa, &f, &cfg);
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try print_mod.writeFunc(&aw.writer, &f, null);
    const printed = aw.written();
    try testing.expect(std.mem.indexOf(u8, printed, "uav#0") != null);
    try testing.expect(std.mem.indexOf(u8, printed, "arg_addr +0") != null);
    try testing.expect(std.mem.indexOf(u8, printed, "call_ret2") != null);
    try testing.expect(std.mem.indexOf(u8, printed, "vreduce add.i64") != null);
}

test "M8: BasicAA + nocapture local load forwarding, dead store elimination, and alias safety" {
    const gpa = testing.allocator;

    var f = Func.init("m8_local_mem_opt", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const s_local = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
    const s_cap = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    const bb0 = try f.addBlock(gpa);
    const ext_ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const v_a = try f.addBlockParam(gpa, bb0, .i64);
    const v_b = try f.addBlockParam(gpa, bb0, .i64);

    const p_local0 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_local, .off = 0 } });
    const p_local8 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_local, .off = 8 } });
    const p_cap = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_cap, .off = 0 } });

    // Pass `p_local0` to a `nocapture` call (does NOT capture `s_local`), and `p_cap` to a capturing call!
    const c_nc = try f.addCall(gpa, bb0, .void, .nav, 10, 0, &.{p_local0});
    f.instPtr(c_nc).data.call.nocapture_mask = 1;
    _ = try f.addCall(gpa, bb0, .void, .nav, 11, 0, &.{p_cap});

    // Dead store to `s_local[0]` immediately overwritten by another store to `s_local[0]`!
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_local0, .val = v_a, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_local0, .val = v_b, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // Store to `ext_ptr` (cannot alias non-captured `s_local`, MAY alias captured `s_cap`!)
    // and store to `s_local[8]` (disjoint offset from `s_local[0]`).
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_cap, .val = v_a, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ext_ptr, .val = v_a, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_local8, .val = v_a, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // Unrelated call (does NOT receive `s_local`): `s_local[0]` MUST survive and forward `v_b`!
    _ = try f.addCall(gpa, bb0, .void, .nav, 12, 0, &.{ext_ptr});

    // Load `s_local[0]` -> MUST forward `v_b`!
    const ld_local = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_local0, .off = 0, .flags = MemFlags.fromAlign(8) } });
    // Load `s_cap[0]` -> MUST NOT forward (captured + `ext_ptr` store + call)!
    const ld_cap = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_cap, .off = 0, .flags = MemFlags.fromAlign(8) } });

    const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld_local, .b = ld_cap } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const stats = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expectEqual(@as(u32, 1), stats.dead_stores_removed);
    try testing.expectEqual(@as(u32, 1), stats.loads_forwarded);
    // `sum.a` must now be `v_b`, while `sum.b` must remain `ld_cap`!
    try testing.expectEqual(v_b, f.instConst(sum).data.bin.a);
    try testing.expectEqual(ld_cap, f.instConst(sum).data.bin.b);
}

test "M8: LICM hoists non-zero fconst, pure ops, and alias-free slot loads; blocks trapping header load" {
    const gpa = testing.allocator;

    // 1. Positive LICM test: `br_if` preheader creation + fconst + pure op + non-captured slot load across heap store.
    {
        var f = Func.init("m8_licm_hoist", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const s_map = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const heap_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const init_v = try f.addBlockParam(gpa, bb0, .f64);

        const map_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_map, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = map_ptr, .val = init_v, .off = 0, .flags = MemFlags.fromAlign(8) } });
        // Pass `map_ptr` to a `nocapture` setup call before the loop!
        const setup_call = try f.addCall(gpa, bb0, .void, .nav, 20, 0, &.{map_ptr});
        f.instPtr(setup_call).data.call.nocapture_mask = 1;

        const c0 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        const gt0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, gt0, bb_hdr, &.{ c0, init_v }, bb_exit, &.{init_v});

        const i_p = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc_p = try f.addBlockParam(gpa, bb_hdr, .f64);

        // Inside loop: heap store (does NOT alias non-captured `s_map`), non-zero fconst, invariant slot load, fadd!
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = heap_ptr, .val = i_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const k_half = try f.appendInst(gpa, bb_hdr, .fconst, .f64, .{ .imm64 = @bitCast(@as(f64, 0.5)) });
        const ld_map = try f.appendInst(gpa, bb_hdr, .load, .f64, .{ .load = .{ .ptr = map_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const inv_sum = try f.appendInst(gpa, bb_hdr, .fadd, .f64, .{ .bin = .{ .a = ld_map, .b = k_half } });
        const acc_next = try f.appendInst(gpa, bb_hdr, .fadd, .f64, .{ .bin = .{ .a = acc_p, .b = inv_sum } });
        const c1 = try f.appendInst(gpa, bb_hdr, .iconst, .i64, .{ .imm64 = 1 });
        const i_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = i_p, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = i_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{ i_next, acc_next }, bb_exit, &.{acc_next});

        const out_p = try f.addBlockParam(gpa, bb_exit, .f64);
        _ = try f.addRet(gpa, bb_exit, &.{out_p});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 1), stats.preheaders_created);
        try testing.expectEqual(@as(u32, 1), stats.loads_hoisted);
        try testing.expect(stats.insts_hoisted >= 3); // k_half, ld_map, inv_sum!
        try testing.expect(f.instConst(k_half).block != bb_hdr);
        try testing.expect(f.instConst(ld_map).block != bb_hdr);
        try testing.expect(f.instConst(inv_sum).block != bb_hdr);
    }

    // 2. Negative LICM test: non-StackSlot load AFTER a potentially-trapping `div_u` in header MUST NOT hoist!
    {
        var f = Func.init("m8_licm_trap_guard", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const denom = try f.addBlockParam(gpa, bb0, .i64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i_p = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc_p = try f.addBlockParam(gpa, bb_hdr, .i64);
        const q = try f.appendInst(gpa, bb_hdr, .div_u, .i64, .{ .bin = .{ .a = i_p, .b = denom } });
        const ld_p = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const s1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc_p, .b = q } });
        const acc_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = s1, .b = ld_p } });
        const c1 = try f.appendInst(gpa, bb_hdr, .iconst, .i64, .{ .imm64 = 1 });
        const i_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = i_p, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = i_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{ i_next, acc_next }, bb_exit, &.{acc_next});

        const out_p = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out_p});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), stats.loads_hoisted);
        try testing.expectEqual(bb_hdr, f.instConst(ld_p).block);
    }
}

test "M8: SSA-sound Loop Unswitching clones loop, specializes br_if, and simplifies cleanly" {
    const gpa = testing.allocator;

    var f = Func.init("m8_loop_unswitch", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_then = try f.addBlock(gpa);
    const bb_else = try f.addBlock(gpa);
    const bb_latch = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const n = try f.addBlockParam(gpa, bb0, .i64);
    const flag = try f.addBlockParam(gpa, bb0, .i1);
    const c0 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

    const i_p = try f.addBlockParam(gpa, bb_hdr, .i64);
    const acc_p = try f.addBlockParam(gpa, bb_hdr, .i64);
    _ = try f.addBrIf(gpa, bb_hdr, flag, bb_then, &.{}, bb_else, &.{});

    const k3 = try f.appendInst(gpa, bb_then, .iconst, .i64, .{ .imm64 = 3 });
    const a_t = try f.appendInst(gpa, bb_then, .add, .i64, .{ .bin = .{ .a = acc_p, .b = k3 } });
    _ = try f.addJmp(gpa, bb_then, bb_latch, &.{a_t});

    const k7 = try f.appendInst(gpa, bb_else, .iconst, .i64, .{ .imm64 = 7 });
    const a_e = try f.appendInst(gpa, bb_else, .add, .i64, .{ .bin = .{ .a = acc_p, .b = k7 } });
    _ = try f.addJmp(gpa, bb_else, bb_latch, &.{a_e});

    const acc_next = try f.addBlockParam(gpa, bb_latch, .i64);
    const k1 = try f.appendInst(gpa, bb_latch, .iconst, .i64, .{ .imm64 = 1 });
    const i_next = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = i_p, .b = k1 } });
    const cond = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = i_next, .b = n } });
    _ = try f.addBrIf(gpa, bb_latch, cond, bb_hdr, &.{ i_next, acc_next }, bb_exit, &.{acc_next});

    const out_p = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out_p});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const stats = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expectEqual(@as(u32, 1), stats.loops_unswitched);

    // Post-unswitch simplify_cfg + gvn should collapse the invariant branches inside BOTH loops!
    const scfg = try simplify_cfg.run(gpa, &f);
    try testing.expect(scfg.branches_folded >= 2);
    cfg.deinit(gpa);
    cfg = try Cfg.compute(gpa, &f);
    _ = try gvn.run(gpa, &f, &cfg);
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);

    // Entry block `bb0` should now branch on `flag`, and there should be 2 specialized loops!
    cfg.deinit(gpa);
    cfg = try Cfg.compute(gpa, &f);
    try testing.expectEqual(@as(usize, 2), cfg.loops.len);
}

test "M8 Neon regressions: atomic/volatile load barrier, 32-bit negative ptr_add, icmp capture, escaped/arg_area slots" {
    const gpa = testing.allocator;

    // 1. [Critical] Atomic/volatile load must invalidate load-forwarding entries in runLocalMemOpt!
    {
        var f = Func.init("m8_neon_atomic_load_barrier", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const data_p = try f.addBlockParam(gpa, bb0, .ptr);
        const flag_p = try f.addBlockParam(gpa, bb0, .ptr);

        const pre = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = data_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = flag_p, .off = 0, .flags = .{ .align_log2 = 2, .is_atomic = true } } });
        const post = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = data_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = pre, .b = post } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), stats.loads_forwarded);
        try testing.expectEqual(post, f.instConst(sum).data.bin.b);
    }

    // 2. [High] 32-bit target negative `ptr_add` offset (`0xffff_fffc` == -4) must alias `slot + 4`!
    {
        var f = Func.init("m8_neon_ptr32_neg_offset", .{ .ptr_bits = 32, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const s0 = try f.addSlot(gpa, .{ .size = 16, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const v1 = try f.addBlockParam(gpa, bb0, .i32);
        const v2 = try f.addBlockParam(gpa, bb0, .i32);

        const p8 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 8 } });
        const neg4 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 0xffff_fffc });
        const p4_via_sub = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p8, .b = neg4 } });
        const p4_direct = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 4 } });

        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p4_direct, .val = v1, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p4_via_sub, .val = v2, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p4_direct, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{ld});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);
        try testing.expect(aa.mayAlias(p4_via_sub, 0, 4, p4_direct, 0, 4));
        try testing.expect(aa.sameExactLoc(p4_via_sub, 0, p4_direct, 0));

        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        const ret_id = f.blockConst(bb0).terminator().?;
        // Must return `v2` (from `p4_via_sub`), NEVER stale `v1`!
        try testing.expectEqual(v2, f.extraInsts(f.instConst(ret_id).data.ret.vals)[0]);
    }

    // 3. [High] Non-null pointer `icmp` must mark stack slot captured (null check does not)!
    {
        var f = Func.init("m8_neon_icmp_capture", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s_cmp = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const s_null = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const guess = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.addBlockParam(gpa, bb0, .i64);
        const v2 = try f.addBlockParam(gpa, bb0, .i64);

        const p_cmp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_cmp, .off = 0 } });
        const p_null = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_null, .off = 0 } });
        const zero_p = try f.appendInst(gpa, bb0, .iconst, .ptr, .{ .imm64 = 0 });

        _ = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_cmp, .b = guess } });
        _ = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p_null, .b = zero_p } });

        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_cmp, .val = v1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = guess, .val = v2, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_cmp, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{ld});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);
        try testing.expect(aa.slot_captured[s_cmp.index()]);
        try testing.expect(!aa.slot_captured[s_null.index()]);
        try testing.expect(aa.mayAlias(p_cmp, 0, 8, guess, 0, 8));

        const stats = try licm.run(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), stats.loads_forwarded);
    }

    // 4. [Medium] `StackSlot.escaped` and `StackSlot.is_arg_area` must be treated as captured!
    {
        var f = Func.init("m8_neon_slot_flags", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s_esc = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .escaped = true });
        const s_arg = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .is_arg_area = true });
        const bb0 = try f.addBlock(gpa);
        const unk = try f.addBlockParam(gpa, bb0, .ptr);

        const p_esc = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_esc, .off = 0 } });
        const p_arg = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_arg, .off = 0 } });
        const p_area = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const v_esc = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_esc, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_arg = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_arg, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v_esc, .b = v_arg } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);

        try testing.expect(aa.slot_captured[s_esc.index()]);
        try testing.expect(aa.slot_captured[s_arg.index()]);
        try testing.expect(aa.mayAlias(p_esc, 0, 8, unk, 0, 8));
        try testing.expect(aa.mayAlias(p_arg, 0, 8, p_area, 0, 8));
    }
}

test "licm: same-size ptr/i64 and little-endian sub-word i64->i32 store-to-load forwarding" {
    const gpa = testing.allocator;
    var f = Func.init("local_subword_fwd", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    const ss = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
    const bb0 = try f.addBlock(gpa);
    const p_val = try f.addBlockParam(gpa, bb0, .i64);
    const packed_val = try f.addBlockParam(gpa, bb0, .i64);

    const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = p_val, .off = 0, .flags = .{} } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = packed_val, .off = 8, .flags = .{} } });

    // Load back as `ptr` (same size 8B at +0) and as two `i32`s at +8 and +12!
    const lp = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = base, .off = 0, .flags = .{} } });
    const lo32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = base, .off = 8, .flags = .{} } });
    const hi32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = base, .off = 12, .flags = .{} } });

    const pi = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = lp } });
    const lo64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = lo32 } });
    const hi64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = hi32 } });
    const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = pi, .b = lo64 } });
    const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = hi64 } });
    _ = try f.addRet(gpa, bb0, &.{s2});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expectEqual(@as(u32, 3), st.loads_forwarded);
}

test "Neon F3: mem2reg does not inflate slots_promoted on unreachable-block-only unused slot" {
    const gpa = testing.allocator;
    var f = Func.init("neon_f3_unreach_slot", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    const ss_unreach = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    const bb0 = try f.addBlock(gpa);
    const bb_dead = try f.addBlock(gpa);

    const c = try f.addIconst(gpa, bb0, .i64, 42);
    _ = try f.addRet(gpa, bb0, &.{c});

    // Unreachable block holding a `stack_addr` to `ss_unreach` (0 reachable accesses).
    const p = try f.appendInst(gpa, bb_dead, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss_unreach, .off = 0 } });
    _ = try f.appendInst(gpa, bb_dead, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 0, .flags = .{} } });
    _ = try f.appendInst(gpa, bb_dead, .unreach, .void, .{ .none = {} });

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try mem2reg.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Slot was NOT reclaimed (still referenced in dead block) so `slots_promoted` must be 0 (not 4!).
    try testing.expectEqual(@as(u32, 0), st.slots_promoted);
}

test "Neon F4: licm subword_le forwarding skips i128 stores" {
    const gpa = testing.allocator;
    var f = Func.init("neon_f4_no_i128_subword", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    const ss = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
    const bb0 = try f.addBlock(gpa);
    const big = try f.addBlockParam(gpa, bb0, .i128);
    const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = big, .off = 0, .flags = .{} } });
    const hi = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = .{} } });
    _ = try f.addRet(gpa, bb0, &.{hi});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Must NOT forward `.i128` via `.shr_u .i128` + `.trunc .i128`!
    try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
}

test "licm: DomTree load forwarding across read-only diamond (and negative on aliasing store in branch)" {
    const gpa = testing.allocator;

    // 1. Positive: load [p] in bb0, read-only diamond {bb1, bb2} -> bb3, reload [p] in bb3 MUST forward!
    // 2. Negative: store [q] in bb1 (may alias p) -> reload [p] in bb3 MUST NOT forward!
    inline for (.{ false, true }) |has_store_in_branch| {
        var f = Func.init("dom_diamond_load_fwd", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        if (has_store_in_branch) {
            const c99 = try f.addIconst(gpa, bb1, .i64, 99);
            _ = try f.appendInst(gpa, bb1, .store, .void, .{ .store = .{ .ptr = q, .val = c99, .off = 0, .flags = .{} } });
        }
        _ = try f.addJmp(gpa, bb1, bb3, &.{});
        _ = try f.addJmp(gpa, bb2, bb3, &.{});

        const v2 = try f.appendInst(gpa, bb3, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        const sum = try f.appendInst(gpa, bb3, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb3, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        if (has_store_in_branch) {
            try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
        } else {
            try testing.expectEqual(@as(u32, 1), st.loads_forwarded);
        }
    }

    // 3. Negative: `call` in diamond branch or loop header MUST NOT forward!
    {
        var f = Func.init("dom_diamond_call_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
        _ = try f.addCall(gpa, bb1, .void, .nav, 99, 0, &.{p});
        _ = try f.addJmp(gpa, bb1, bb3, &.{});
        _ = try f.addJmp(gpa, bb2, bb3, &.{});
        const v2 = try f.appendInst(gpa, bb3, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        const sum = try f.appendInst(gpa, bb3, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb3, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }
}

test "func_cache: Nav normalization produces identical key across shifted InternPool IDs" {
    const gpa = testing.allocator;
    const cfg = defaultTestCacheConfig();

    // Two compilations with completely different raw Nav.Index IDs (100, 200 vs 9001, 7777)
    // and different UAV InternPool IDs must hash identically.
    var f1 = try buildCacheTestFunc(gpa, 100, 200, 42, 16, 0, 0b10);
    defer f1.deinit(gpa);
    var f2 = try buildCacheTestFunc(gpa, 9001, 7777, 42, 16, 0, 0b10);
    defer f2.deinit(gpa);
    f2.uavs.items[0] = .{ .val = 88888, .orig_ty = 99999 };
    f2.name = "different_generic_monomorph_name";

    var k1 = try func_cache.computeKey(gpa, &f1, cfg);
    defer k1.deinit(gpa);
    var k2 = try func_cache.computeKey(gpa, &f2, cfg);
    defer k2.deinit(gpa);

    try testing.expectEqualSlices(u8, &k1.digest, &k2.digest);
    try testing.expectEqualSlices(u32, &.{ 100, 200 }, k1.nav_table.raw_navs.items);
    try testing.expectEqualSlices(u32, &.{ 9001, 7777 }, k2.nav_table.raw_navs.items);

    // Changing the equivalence relation (nav_a == nav_b vs nav_a != nav_b) MUST invalidate the key.
    var f_same = try buildCacheTestFunc(gpa, 100, 100, 42, 16, 0, 0b10);
    defer f_same.deinit(gpa);
    var k_same = try func_cache.computeKey(gpa, &f_same, cfg);
    defer k_same.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k1.digest, &k_same.digest));
}

test "func_cache: key invalidates on IR body, optimize_mode, CPU features, slot layout, and callee signature" {
    const gpa = testing.allocator;
    const base_cfg = defaultTestCacheConfig();

    var f_base = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 0);
    defer f_base.deinit(gpa);
    var k_base = try func_cache.computeKey(gpa, &f_base, base_cfg);
    defer k_base.deinit(gpa);

    // 1. IR body change (constant 42 -> 43)
    var f_body = try buildCacheTestFunc(gpa, 10, 20, 43, 16, 0, 0);
    defer f_body.deinit(gpa);
    var k_body = try func_cache.computeKey(gpa, &f_body, base_cfg);
    defer k_body.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_body.digest));

    // 2. optimize_mode change (.release_fast -> .release_safe)
    var cfg_safe = base_cfg;
    cfg_safe.optimize_mode = .safe;
    var k_safe = try func_cache.computeKey(gpa, &f_base, cfg_safe);
    defer k_safe.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_safe.digest));

    // 3. Target CPU feature change
    var cfg_cpu = base_cfg;
    cfg_cpu.cpu_features.ints[0] ^= 1;
    var k_cpu = try func_cache.computeKey(gpa, &f_base, cfg_cpu);
    defer k_cpu.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_cpu.digest));

    // 4. Struct / stack slot layout change (16B -> 24B)
    var f_slot = try buildCacheTestFunc(gpa, 10, 20, 42, 24, 0, 0);
    defer f_slot.deinit(gpa);
    var k_slot = try func_cache.computeKey(gpa, &f_slot, base_cfg);
    defer k_slot.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_slot.digest));

    // 5. Callee calling convention change (0 -> 1)
    var f_cc = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 1, 0);
    defer f_cc.deinit(gpa);
    var k_cc = try func_cache.computeKey(gpa, &f_cc, base_cfg);
    defer k_cc.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_cc.digest));

    // 6. Callee nocapture mask change (0 -> 1)
    var f_nc = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 1);
    defer f_nc.deinit(gpa);
    var k_nc = try func_cache.computeKey(gpa, &f_nc, base_cfg);
    defer k_nc.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_nc.digest));

    // 7. zest_verified toggle
    var f_zv = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 0);
    defer f_zv.deinit(gpa);
    f_zv.zest_verified = true;
    var k_zv = try func_cache.computeKey(gpa, &f_zv, base_cfg);
    defer k_zv.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_zv.digest));

    // 8. compiler_version change (Finding 1)
    var cfg_ver = base_cfg;
    cfg_ver.compiler_version = "0.17.0-zest-test-v2";
    var k_ver = try func_cache.computeKey(gpa, &f_base, cfg_ver);
    defer k_ver.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_ver.digest));

    // 9. mir_schema_hash change (Finding 1)
    var cfg_schema = base_cfg;
    cfg_schema.mir_schema_hash[0] ^= 0x01;
    var k_schema = try func_cache.computeKey(gpa, &f_base, cfg_schema);
    defer k_schema.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_schema.digest));

    // 10. All vec_cfg feature-gate fields invalidate func_cache key.
    inline for (.{ "has_int_minmax", "has_load_ext", "has_fma", "has_vselect", "has_vshift" }) |field_name| {
        var cfg_vec = base_cfg;
        @field(cfg_vec.vec_cfg, field_name) = !@field(cfg_vec.vec_cfg, field_name);
        var k_vec = try func_cache.computeKey(gpa, &f_base, cfg_vec);
        defer k_vec.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_vec.digest));
    }

    // 11. param_slice_len metadata change
    var f_sl = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 0);
    defer f_sl.deinit(gpa);
    f_sl.param_slice_len[0] = 1;
    var k_sl = try func_cache.computeKey(gpa, &f_sl, base_cfg);
    defer k_sl.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_sl.digest));
}

test "func_cache: disk round-trip and corrupt/truncated file recovery" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var f = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 0);
    defer f.deinit(gpa);
    var key = try func_cache.computeKey(gpa, &f, defaultTestCacheConfig());
    defer key.deinit(gpa);

    // Cold cache must return null.
    const miss = try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1);
    try testing.expect(miss == null);

    var tags = [_]u8{ 1, 2, 3, 4 };
    var ops = [_]u8{ 10, 20, 30, 40 };
    var data = [_][func_cache.INST_DATA_WIRE_SIZE]u8{
        .{ 1, 2, 3, 4, 5, 6, 7, 8 },
        .{ 9, 10, 11, 12, 13, 14, 15, 16 },
        .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        .{ 255, 0, 1, 0, 2, 0, 3, 0 },
    };
    var extra = [_]u32{ 0x1111, 0, 0x2222, 0, 0x3333, 0, 0x4444, 0 };
    var table = [_]u32{ 0, 2, 3 };
    var patches = [_]func_cache.SymPatch{
        .{ .kind = .inst_nav, .site_index = 2, .sym_index = 1 },
        .{ .kind = .extra_mem_nav, .site_index = 0, .sym_index = 0 },
        .{ .kind = .extra_mem_uav, .site_index = 4, .sym_index = 0 },
    };
    const orig_blob: func_cache.CachedMirBlob = .{
        .total_stack_bytes = 64,
        .tags = &tags,
        .ops = &ops,
        .data = &data,
        .extra = &extra,
        .table = &table,
        .patches = &patches,
    };

    try func_cache.saveToDir(gpa, io, tmp.dir, &key.digest, &orig_blob);

    // Warm hit must produce byte-identical data.
    var hit = (try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) orelse
        return error.TestExpectedCacheHit;
    defer hit.deinit(gpa);

    try testing.expectEqual(@as(u32, 64), hit.total_stack_bytes);
    try testing.expectEqualSlices(u8, &tags, hit.tags);
    try testing.expectEqualSlices(u8, &ops, hit.ops);
    for (data, hit.data) |exp_d, got_d| {
        try testing.expectEqualSlices(u8, &exp_d, &got_d);
    }
    try testing.expectEqualSlices(u32, &extra, hit.extra);
    try testing.expectEqualSlices(u32, &table, hit.table);
    try testing.expectEqual(patches.len, hit.patches.len);
    for (patches, hit.patches) |exp_p, got_p| {
        try testing.expectEqual(exp_p, got_p);
    }

    // Out-of-bounds max_nav_count must reject cleanly as miss (0 leaks).
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 1, 1)) == null);

    // Corrupt file: bit-flip in payload must be caught by BLAKE3 checksum -> clean miss.
    var rel_buf: [96]u8 = undefined;
    const rel_path = func_cache.formatCacheRelPath(&key.digest, &rel_buf);
    const raw = try tmp.dir.readFileAlloc(io, rel_path, gpa, .limited(1024 * 1024));
    defer gpa.free(raw);

    const flipped = try gpa.dupe(u8, raw);
    defer gpa.free(flipped);
    flipped[func_cache.HEADER_SIZE] ^= 0x01;
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = flipped });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Truncated file -> clean miss.
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = raw[0 .. func_cache.HEADER_SIZE - 5] });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Bad magic -> clean miss.
    const bad_magic = try gpa.dupe(u8, raw);
    defer gpa.free(bad_magic);
    bad_magic[0] = 'X';
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = bad_magic });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Header tamper: bit-flip in total_stack_bytes (bytes[12..16]) must be rejected by BLAKE3 (Finding 4).
    const bad_stack = try gpa.dupe(u8, raw);
    defer gpa.free(bad_stack);
    bad_stack[12] ^= 0x01;
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = bad_stack });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Header tamper: length-preserving count swap (inst_count - 2 = -20B, extra_count + 5 = +20B)
    // must be rejected by BLAKE3 (Finding 4).
    const bad_counts = try gpa.dupe(u8, raw);
    defer gpa.free(bad_counts);
    std.mem.writeInt(u32, bad_counts[16..20], @intCast(tags.len - 2), .little);
    std.mem.writeInt(u32, bad_counts[20..24], @intCast(extra.len + 5), .little);
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = bad_counts });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Overwriting corrupt file via saveToDir recovers cleanly.
    try func_cache.saveToDir(gpa, io, tmp.dir, &key.digest, &orig_blob);
    var recovered = (try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) orelse
        return error.TestExpectedCacheHit;
    defer recovered.deinit(gpa);
    try testing.expectEqual(@as(u32, 64), recovered.total_stack_bytes);
}

test "func_cache: shouldDiskCache skips tiny loop-free functions and keeps loops or complex functions" {
    const gpa = testing.allocator;

    // 1. Tiny loop-free function below threshold -> false.
    {
        var f = Func.init("tiny_getter", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 1 });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = c1 } });
        _ = try f.addRet(gpa, bb0, &.{sum});
        try testing.expect(f.insts.items.len < func_cache.MIN_DISK_CACHE_INSTS);
        try testing.expect(!func_cache.shouldDiskCache(&f));
    }

    // 2. Boundary: MIN_DISK_CACHE_INSTS - 1 loop-free -> false; MIN_DISK_CACHE_INSTS -> true.
    {
        var f = Func.init("boundary_below", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        var cur = try f.addBlockParam(gpa, bb0, .i64);
        const one = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 1 });
        // Already have 2 insts (param + iconst); need MIN_DISK_CACHE_INSTS - 1 total including ret.
        while (f.insts.items.len + 1 < func_cache.MIN_DISK_CACHE_INSTS - 1) {
            cur = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = cur, .b = one } });
        }
        _ = try f.addRet(gpa, bb0, &.{cur});
        try testing.expectEqual(func_cache.MIN_DISK_CACHE_INSTS - 1, f.insts.items.len);
        try testing.expect(!func_cache.shouldDiskCache(&f));
    }
    {
        var f = Func.init("boundary_at", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        var cur = try f.addBlockParam(gpa, bb0, .i64);
        const one = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 1 });
        while (f.insts.items.len + 1 < func_cache.MIN_DISK_CACHE_INSTS) {
            cur = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = cur, .b = one } });
        }
        _ = try f.addRet(gpa, bb0, &.{cur});
        try testing.expectEqual(func_cache.MIN_DISK_CACHE_INSTS, f.insts.items.len);
        try testing.expect(func_cache.shouldDiskCache(&f));
    }

    // 3. Forward-only diamond below threshold -> still loop-free -> false.
    {
        var f = Func.init("tiny_diamond", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
        const c1 = try f.appendInst(gpa, bb1, .iconst, .i64, .{ .imm64 = 10 });
        _ = try f.addJmp(gpa, bb1, bb3, &.{c1});
        const c2 = try f.appendInst(gpa, bb2, .iconst, .i64, .{ .imm64 = 20 });
        _ = try f.addJmp(gpa, bb2, bb3, &.{c2});
        const merged = try f.addBlockParam(gpa, bb3, .i64);
        _ = try f.addRet(gpa, bb3, &.{merged});
        try testing.expect(f.insts.items.len < func_cache.MIN_DISK_CACHE_INSTS);
        try testing.expect(!func_cache.shouldDiskCache(&f));
    }

    // 4. Tiny function with a `jmp` loop backedge -> true.
    {
        var f = Func.init("tiny_jmp_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addJmp(gpa, bb0, bb1, &.{});
        _ = try f.addJmp(gpa, bb1, bb1, &.{});
        try testing.expect(f.insts.items.len < func_cache.MIN_DISK_CACHE_INSTS);
        try testing.expect(func_cache.shouldDiskCache(&f));
    }

    // 5. Tiny function with a `br_if` loop backedge -> true.
    {
        var f = Func.init("tiny_brif_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addJmp(gpa, bb0, bb1, &.{n});
        const iv = try f.addBlockParam(gpa, bb1, .i64);
        const zero = try f.appendInst(gpa, bb1, .iconst, .i64, .{ .imm64 = 0 });
        const one = try f.appendInst(gpa, bb1, .iconst, .i64, .{ .imm64 = 1 });
        const next = try f.appendInst(gpa, bb1, .sub, .i64, .{ .bin = .{ .a = iv, .b = one } });
        const keep = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = next, .b = zero } });
        _ = try f.addBrIf(gpa, bb1, keep, bb1, &.{next}, bb2, &.{});
        _ = try f.addRet(gpa, bb2, &.{zero});
        try testing.expect(f.insts.items.len < func_cache.MIN_DISK_CACHE_INSTS);
        try testing.expect(func_cache.shouldDiskCache(&f));
    }

    // 6. Tiny function with a `br_table` loop backedge -> true.
    {
        var f = Func.init("tiny_brtable_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addJmp(gpa, bb0, bb1, &.{n});
        const state = try f.addBlockParam(gpa, bb1, .i64);
        const zero = try f.appendInst(gpa, bb1, .iconst, .i64, .{ .imm64 = 0 });
        const cases = [_]Func.SwitchCaseInput{
            .{ .lo = 1, .hi = 1, .target = bb1, .args = &.{zero} },
        };
        _ = try f.addBrTable(gpa, bb1, state, bb2, &.{}, &cases);
        _ = try f.addRet(gpa, bb2, &.{zero});
        try testing.expect(f.insts.items.len < func_cache.MIN_DISK_CACHE_INSTS);
        try testing.expect(func_cache.shouldDiskCache(&f));
    }
}

test "func_cache: stateless saveToDir across buckets/tmpDirs and exact-size loadFromDir edge cases" {
    const gpa = testing.allocator;
    const io = testing.io;

    var tags1 = [_]u8{ 7, 8 };
    var ops1 = [_]u8{ 11, 22 };
    var data1 = [_][func_cache.INST_DATA_WIRE_SIZE]u8{
        .{ 1, 2, 3, 4, 5, 6, 7, 8 },
        .{ 8, 7, 6, 5, 4, 3, 2, 1 },
    };
    const blob1: func_cache.CachedMirBlob = .{
        .total_stack_bytes = 32,
        .tags = &tags1,
        .ops = &ops1,
        .data = &data1,
        .extra = &.{},
        .table = &.{},
        .patches = &.{},
    };

    var tags2 = [_]u8{ 9, 10, 11 };
    var ops2 = [_]u8{ 33, 44, 55 };
    var data2 = [_][func_cache.INST_DATA_WIRE_SIZE]u8{
        .{ 10, 20, 30, 40, 50, 60, 70, 80 },
        .{ 11, 21, 31, 41, 51, 61, 71, 81 },
        .{ 12, 22, 32, 42, 52, 62, 72, 82 },
    };
    const blob2: func_cache.CachedMirBlob = .{
        .total_stack_bytes = 96,
        .tags = &tags2,
        .ops = &ops2,
        .data = &data2,
        .extra = &.{},
        .table = &.{},
        .patches = &.{},
    };

    // Two distinct digests sharing bucket byte 0xab.
    var digest_a: [32]u8 = @splat(0);
    digest_a[0] = 0xab;
    digest_a[31] = 0x01;
    var digest_b: [32]u8 = @splat(0);
    digest_b[0] = 0xab;
    digest_b[31] = 0x02;

    // 1. Fresh tmpDir 1: first save hits FileNotFound -> createDirPath -> retry succeeds;
    //    second save into the same bucket takes the fast path without createDirPath.
    var tmp1 = testing.tmpDir(.{});
    defer tmp1.cleanup();
    try func_cache.saveToDir(gpa, io, tmp1.dir, &digest_a, &blob1);
    try func_cache.saveToDir(gpa, io, tmp1.dir, &digest_b, &blob2);

    var hit_a = (try func_cache.loadFromDir(gpa, io, tmp1.dir, &digest_a, 0, 0)) orelse
        return error.TestExpectedCacheHit;
    defer hit_a.deinit(gpa);
    try testing.expectEqual(@as(u32, 32), hit_a.total_stack_bytes);
    try testing.expectEqualSlices(u8, &tags1, hit_a.tags);

    var hit_b = (try func_cache.loadFromDir(gpa, io, tmp1.dir, &digest_b, 0, 0)) orelse
        return error.TestExpectedCacheHit;
    defer hit_b.deinit(gpa);
    try testing.expectEqual(@as(u32, 96), hit_b.total_stack_bytes);
    try testing.expectEqualSlices(u8, &tags2, hit_b.tags);

    // 2. Distinct fresh tmpDir 2 using the SAME bucket 0xab must also create the bucket
    //    and succeed (verifies zero stale global bucket state).
    var tmp2 = testing.tmpDir(.{});
    defer tmp2.cleanup();
    try func_cache.saveToDir(gpa, io, tmp2.dir, &digest_a, &blob1);
    var hit_tmp2 = (try func_cache.loadFromDir(gpa, io, tmp2.dir, &digest_a, 0, 0)) orelse
        return error.TestExpectedCacheHit;
    defer hit_tmp2.deinit(gpa);
    try testing.expectEqual(@as(u32, 32), hit_tmp2.total_stack_bytes);

    // 3. Deleting the bucket dir under tmp1 and saving again must recover via FileNotFound.
    try tmp1.dir.deleteTree(io, func_cache.CACHE_SUBDIR);
    try func_cache.saveToDir(gpa, io, tmp1.dir, &digest_a, &blob1);
    var hit_recreated = (try func_cache.loadFromDir(gpa, io, tmp1.dir, &digest_a, 0, 0)) orelse
        return error.TestExpectedCacheHit;
    defer hit_recreated.deinit(gpa);
    try testing.expectEqual(@as(u32, 32), hit_recreated.total_stack_bytes);

    // 4. loadFromDir edge cases: empty file, directory at path, oversized sparse file.
    var rel_buf: [96]u8 = undefined;
    const rel_a = func_cache.formatCacheRelPath(&digest_a, &rel_buf);

    // Empty file (< HEADER_SIZE) -> clean miss.
    try tmp1.dir.writeFile(io, .{ .sub_path = rel_a, .data = "" });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp1.dir, &digest_a, 0, 0)) == null);

    // Oversized file (> MAX_CACHE_FILE_BYTES) -> rejected cleanly BEFORE allocation.
    {
        var f = try tmp1.dir.createFile(io, rel_a, .{ .truncate = true });
        defer f.close(io);
        try f.setLength(io, func_cache.MAX_CACHE_FILE_BYTES + 1);
    }
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp1.dir, &digest_a, 0, 0)) == null);

    // Directory at cache file path -> clean miss (no error).
    try tmp1.dir.deleteFile(io, rel_a);
    try tmp1.dir.createDirPath(io, rel_a);
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp1.dir, &digest_a, 0, 0)) == null);
}

test "licm: P4 promoteLoopMemory, br_table promotion, and per-loop reducibility" {
    const gpa = testing.allocator;

    // 1. Full scalar promotion: uncaptured stack slot loaded & stored unconditionally in a loop
    //    with a shared exit block. Must hoist initial load to preheader, remove both load & store
    //    from the loop body, sink the store to the loop exit edge, and preserve exact semantics.
    {
        var f = Func.init("p4_promote_mem_slot", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const enter_cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, enter_cond, bb_pre, &.{}, bb_exit, &.{});

        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{});

        const v_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v_ld, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = addr, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const loop_cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, loop_cond, bb_hdr, &.{}, bb_exit, &.{});

        const res = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `bb_hdr` must have 0 loads and 0 stores after full scalar promotion!
        var hdr_loads: usize = 0;
        var hdr_stores: usize = 0;
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .load) hdr_loads += 1;
            if (op == .store) hdr_stores += 1;
        }
        try testing.expectEqual(@as(usize, 0), hdr_loads);
        try testing.expectEqual(@as(usize, 0), hdr_stores);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 7), evalSsaFunc(&f, &.{7}).ok);
    }

    // 2. `br_table` backedge loop (Tokenizer.next identifier pattern):
    //    `load [self + 16]`, `add 1`, `store [self + 16]`, `load [buf + v1]`, `br_table` back to `hdr`.
    //    Even when `[buf + v1]` may alias `[self + 16]`, header load promotion MUST eliminate the
    //    reload of `[self + 16]` in `hdr` while keeping the store for alias soundness!
    {
        var f = Func.init("p4_br_table_header_load_promote", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const self_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const buf_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const v_idx = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = self_ptr, .off = 16, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v_idx, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = self_ptr, .val = v_next, .off = 16, .flags = MemFlags.fromAlign(8) } });
        const ch_ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = buf_ptr, .b = v_next } });
        const ch = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ch_ptr, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addBrTable(gpa, bb_hdr, ch, bb_exit, &.{}, &.{
            .{ .lo = 'a', .hi = 'z', .target = bb_hdr, .args = &.{} },
            .{ .lo = 'A', .hi = 'Z', .target = bb_hdr, .args = &.{} },
        });

        const final_idx = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = self_ptr, .off = 16, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_exit, &.{final_idx});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `bb_hdr` must have ONLY 1 load (the byte load `ch`), NOT the reload of `[self + 16]`!
        var hdr_i64_loads: usize = 0;
        var hdr_stores: usize = 0;
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load and inst.ty == .i64) hdr_i64_loads += 1;
            if (inst.op == .store) hdr_stores += 1;
        }
        try testing.expectEqual(@as(usize, 0), hdr_i64_loads);
        try testing.expectEqual(@as(usize, 1), hdr_stores);
    }

    // 3. Per-loop reducibility: a function containing BOTH an irreducible cycle (`bb_irr1 <-> bb_irr2`)
    //    AND a separate reducible single-entry natural loop (`bb_loop`) must STILL hoist invariant
    //    loads out of `bb_loop`!
    {
        var f = Func.init("p4_irreducible_sibling_licm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_irr1 = try f.addBlock(gpa);
        const bb_irr2 = try f.addBlock(gpa);
        const bb_pre = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const mode = try f.addBlockParam(gpa, bb0, .i64);
        const self_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addBrTable(gpa, bb0, mode, bb_pre, &.{}, &.{
            .{ .lo = 1, .hi = 1, .target = bb_irr1, .args = &.{} },
            .{ .lo = 2, .hi = 2, .target = bb_irr2, .args = &.{} },
        });

        // Irreducible cycle: bb_irr1 <-> bb_irr2, both entered from bb0.
        const cond1 = try f.appendInst(gpa, bb_irr1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_irr1, cond1, bb_exit, &.{c0}, bb_irr2, &.{});
        const cond2 = try f.appendInst(gpa, bb_irr2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_irr2, cond2, bb_exit, &.{c1}, bb_irr1, &.{});

        // Reducible single-entry loop: loads `[self_ptr + 0]` (invariant!) while storing `[self_ptr + 16]`.
        _ = try f.addJmp(gpa, bb_pre, bb_loop, &.{c0});
        const p_i = try f.addBlockParam(gpa, bb_loop, .i64);
        const inv_val = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = self_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const i_next = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = self_ptr, .val = i_next, .off = 16, .flags = MemFlags.fromAlign(8) } });
        const lcond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_loop, lcond, bb_loop, &.{i_next}, bb_exit, &.{inv_val});

        const ret_val = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ret_val});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expect(cfg.is_irreducible);

        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(stats.loads_hoisted >= 1);
        // `inv_val` must have been hoisted out of `bb_loop` into `bb_pre`!
        try testing.expectEqual(bb_pre, f.instConst(inv_val).block);
    }

    // 4. Negative safety: DO NOT sink store when an exit edge is NOT dominated by a store!
    {
        var f = Func.init("p4_no_speculative_exit_store", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_store = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        // Exit directly from `bb_hdr` BEFORE any store!
        const v_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_ld, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_store, &.{}, bb_exit, &.{});

        const v_next = try f.appendInst(gpa, bb_store, .add, .i64, .{ .bin = .{ .a = v_ld, .b = c1 } });
        _ = try f.appendInst(gpa, bb_store, .store, .void, .{ .store = .{ .ptr = addr, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_store, bb_hdr, &.{});

        const res = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Store must NOT be sunk onto `bb_hdr -> bb_exit` (which didn't store); `bb_store` still stores!
        var store_count_in_bb_store: usize = 0;
        for (f.blockConst(bb_store).insts.items) |iid| {
            if (f.instConst(iid).op == .store) store_count_in_bb_store += 1;
        }
        try testing.expectEqual(@as(usize, 1), store_count_in_bb_store);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 5), evalSsaFunc(&f, &.{5}).ok);
    }
}

test "licm: P4 Neon R1 findings (nested loop store sink, trap-load guards, min align, unreachable pred)" {
    const gpa = testing.allocator;

    // Finding 1: Nested outer loop L0 + inner loop L1 where L1 sinks a store onto a split
    // exit edge targeting L0.header! Must NOT continue to L0 with stale Cfg.
    {
        var f = Func.init("p4_r1_nested_store_sink", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot0 = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const slot1 = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_l0 = try f.addBlock(gpa);
        const bb_l1_pre = try f.addBlock(gpa);
        const bb_l1 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const a0 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot0, .off = 0 } });
        const a1 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot1, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = a0, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = a1, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_l0, &.{});

        // Outer loop L0: loads & stores slot0, then enters inner loop L1 or exits.
        const v0 = try f.appendInst(gpa, bb_l0, .load, .i64, .{ .load = .{ .ptr = a0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v0_next = try f.appendInst(gpa, bb_l0, .add, .i64, .{ .bin = .{ .a = v0, .b = c1 } });
        _ = try f.appendInst(gpa, bb_l0, .store, .void, .{ .store = .{ .ptr = a0, .val = v0_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const l0_cond = try f.appendInst(gpa, bb_l0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v0_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_l0, l0_cond, bb_l1_pre, &.{}, bb_exit, &.{});

        _ = try f.addJmp(gpa, bb_l1_pre, bb_l1, &.{});

        // Inner loop L1: loads & stores slot1, exits directly back to L0.header (`bb_l0`)!
        const v1 = try f.appendInst(gpa, bb_l1, .load, .i64, .{ .load = .{ .ptr = a1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v1_next = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = v1, .b = c1 } });
        _ = try f.appendInst(gpa, bb_l1, .store, .void, .{ .store = .{ .ptr = a1, .val = v1_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const l1_cond = try f.appendInst(gpa, bb_l1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v1_next, .b = v0_next } });
        _ = try f.addBrIf(gpa, bb_l1, l1_cond, bb_l1, &.{}, bb_l0, &.{});

        const r0 = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = a0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const r1 = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = a1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
        _ = try f.addRet(gpa, bb_exit, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 7), evalSsaFunc(&f, &.{4}).ok);
    }

    // Finding 4a: Non-slot (Core Zest `mut_noalias` param) store before a potentially-faulting
    // load of another pointer must NOT sink the store past the potentially-faulting load!
    {
        var f = Func.init("p4_r1_no_sink_past_fault_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        f.param_mut_noalias_mask = 1 << 0; // param 0 (`p_out`) is noalias with param 1 (`p_in`)
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_out = try f.addBlockParam(gpa, bb0, .ptr);
        const p_in = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const v = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_out, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = p_out, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        // Potentially-faulting load from `p_in` (not proven dereferenceable)!
        const other_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_in, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = other_ld, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{}, bb_exit, &.{v_next});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Store to `p_out` MUST remain in `bb_hdr` (cannot sink past potentially-faulting `other_ld`)!
        var hdr_stores: usize = 0;
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            if (f.instConst(iid).op == .store) hdr_stores += 1;
        }
        try testing.expectEqual(@as(usize, 1), hdr_stores);
    }

    // Finding 4b: A candidate load in `hdr` AFTER an unproven-dereferenceable load must NOT be
    // hoisted into `pre_bb` (would speculate a load before a potentially-faulting load)!
    {
        var f = Func.init("p4_r1_no_hoist_past_fault_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_guard = try f.addBlockParam(gpa, bb0, .ptr);
        const p_acc = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        // Potentially-faulting load FIRST in `bb_hdr`!
        const g_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_guard, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_acc, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = p_acc, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = g_ld, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{}, bb_exit, &.{v_next});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), stats.loads_promoted);
    }

    // Finding 4c: Mixed-alignment stores to the promoted slot must sink with minimum `align_log2`!
    {
        var f = Func.init("p4_r1_min_align_sunk_store", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 1 });
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const v_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const v1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v_ld, .b = c1 } });
        // First store has align 8, second store has align 1 -> sunk store MUST use align 1!
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = addr, .val = v1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v1, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = addr, .val = v2, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v2, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{}, bb_exit, &.{});

        const res = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(stats.stores_sunk > 0);
        // Every remaining store outside `bb0` must have `align_log2 == 0` (1-byte alignment)!
        for (f.blocks.items, 0..) |*blk, bi| {
            if (bi == bb0.index()) continue;
            for (blk.insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op == .store) {
                    try testing.expectEqual(@as(u4, 0), inst.data.store.flags.align_log2);
                }
            }
        }
    }

    // Finding 4d: Unreachable predecessor block targeting `loop.header` must skip `promoteLoopMemory`
    // cleanly instead of leaving `BlockArgCountMismatch` in `verify`!
    {
        var f = Func.init("p4_r1_unreachable_pred_to_hdr", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        // Unreachable block `bb_dead` jumps directly to `bb_hdr`!
        _ = try f.addJmp(gpa, bb_dead, bb_hdr, &.{});

        const v_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v_ld, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = addr, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{}, bb_exit, &.{});

        const res = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
    }
}

test "GPU middle-end: LICM must not unswitch gpu_barrier loops; GVN preserves addr_space in bswap-load fold" {
    const gpa = testing.allocator;
    const gpu_t: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Finding 11: Loop with invariant `local_id_x < 32` branch AND `gpu_barrier(.workgroup)`
    // must NOT be unswitched (barrier count must stay 1, no duplicated loop).
    {
        var f = Func.init("no_unswitch_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
        const c4 = try f.addIconst(gpa, bb_entry, .i32, 4);
        const c32 = try f.addIconst(gpa, bb_entry, .i32, 32);
        const inv_cond = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{c0});

        const i = try f.addBlockParam(gpa, bb_hdr, .i32);
        _ = try f.addBrIf(gpa, bb_hdr, inv_cond, bb_then, &.{}, bb_latch, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_then, bb_latch, &.{});
        const next_i = try f.appendInst(gpa, bb_latch, .add, .i32, .{ .bin = .{ .a = i, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{next_i}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loops_unswitched);
        var barrier_count: usize = 0;
        for (cfg.rpo) |bb| {
            for (f.blockConst(bb).insts.items) |iid| {
                if (f.instConst(iid).op == .gpu_barrier) barrier_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), barrier_count);
    }

    // Finding 12: `tryFoldBswapLoad` skips `.shared`, skips mixed address spaces, and preserves `.global`.
    const makeBeLoad = struct {
        fn build(alloc: std.mem.Allocator, f0: ir.AddrSpace, f1: ir.AddrSpace) !Func {
            var f = Func.init("bswap_as", gpu_t);
            errdefer f.deinit(alloc);
            const bb = try f.addBlock(alloc);
            const p = try f.addBlockParam(alloc, bb, .ptr);
            const sh8 = try f.addIconst(alloc, bb, .i32, 8);
            const sh16 = try f.addIconst(alloc, bb, .i32, 16);
            const sh24 = try f.addIconst(alloc, bb, .i32, 24);
            var fl0 = MemFlags.fromAlign(1);
            fl0.addr_space = f0;
            var fl1 = MemFlags.fromAlign(1);
            fl1.addr_space = f1;
            const b0 = try f.appendInst(alloc, bb, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = fl0 } });
            const b1 = try f.appendInst(alloc, bb, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = fl1 } });
            const b2 = try f.appendInst(alloc, bb, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = fl1 } });
            const b3 = try f.appendInst(alloc, bb, .load, .i8, .{ .load = .{ .ptr = p, .off = 3, .flags = fl1 } });
            const z0 = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = b0 } });
            const z1 = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = b1 } });
            const z2 = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = b2 } });
            const z3 = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = b3 } });
            const s0 = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = z0, .b = sh24 } });
            const s1 = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = z1, .b = sh16 } });
            const s2 = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = z2, .b = sh8 } });
            const o01 = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = s0, .b = s1 } });
            const o23 = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = s2, .b = z3 } });
            const all = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = o23 } });
            try f.addRetType(alloc, .i32);
            _ = try f.addRet(alloc, bb, &.{all});
            return f;
        }
    }.build;

    for ([_]struct { a: ir.AddrSpace, b: ir.AddrSpace, expect_fold: bool }{
        .{ .a = .shared, .b = .shared, .expect_fold = false },
        .{ .a = .global, .b = .generic, .expect_fold = false },
        .{ .a = .global, .b = .global, .expect_fold = true },
    }) |tc| {
        var f = try makeBeLoad(gpa, tc.a, tc.b);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var folded_as: ?ir.AddrSpace = null;
        for (f.blockConst(ir.BlockId.fromIndex(0)).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load and inst.ty == .i32) {
                folded_as = inst.data.load.flags.addr_space;
            }
        }
        if (tc.expect_fold) {
            try testing.expectEqual(@as(?ir.AddrSpace, .global), folded_as);
        } else {
            try testing.expectEqual(@as(?ir.AddrSpace, null), folded_as);
        }
    }
}

test "vshift_imm: verify, eval, GVN, and func_cache key" {
    const gpa = testing.allocator;

    // 1. Valid v256 + v128 shifts across i16/i32/i64 and shl/shr_u/shr_s, plus amt == 0.
    {
        var f = Func.init("vshift_imm_eval_gvn", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const v256_in = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s_shl = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 3, .a = v256_in } });
        const s_shl_dup = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 3, .a = v256_in } });
        const s_shru = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 17, .a = s_shl } });
        const s_shrs = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_s, .elem = .i16, .amt = 4, .a = s_shru } });
        const s_64 = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i64, .amt = 1, .a = s_shrs } });
        const s_zero = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 0, .a = s_64 } });
        const x0 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 0, .a = s_zero } });
        const x1 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 0, .a = s_shl_dup } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = x0, .b = x1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        var mem: [32]u8 = @splat(0);
        std.mem.writeInt(u32, mem[0..4], 0x8000_0001, .little);
        std.mem.writeInt(u32, mem[4..8], 0x1234_5678, .little);

        const before = evalVecSsa(&f, &mem, &.{0});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const gvn_res = try gvn.run(gpa, &f, &cfg);
        try testing.expect(gvn_res.gvn_hits >= 1);
        try verify_mod.verify(gpa, &f);
        const after = evalVecSsa(&f, &mem, &.{0});
        try testing.expectEqual(before, after);
    }

    // 1b. Explicit .v128 eval + verify + negative GVN non-aliasing (different op, elem, or amt).
    {
        var f = Func.init("vshift_imm_v128_gvn_distinct", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);

        const v128_in = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const s_shl = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 3, .a = v128_in } });
        const s_diff_op = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .i32, .amt = 3, .a = v128_in } });
        const s_diff_elem = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i16, .amt = 3, .a = v128_in } });
        const s_diff_amt = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 4, .a = v128_in } });

        const x0 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 0, .a = s_shl } });
        const x1 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 0, .a = s_diff_op } });
        const x2 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 0, .a = s_diff_elem } });
        const x3 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 0, .a = s_diff_amt } });
        const t0 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = x0, .b = x1 } });
        const t1 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = x2, .b = x3 } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = t0, .b = t1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        var mem: [16]u8 = @splat(0);
        std.mem.writeInt(u32, mem[0..4], 0x1234_5678, .little);
        const expected: u32 = (@as(u32, 0x1234_5678) << 3) ^
            (@as(u32, 0x1234_5678) >> 3) ^
            ((@as(u32, 0x5678 << 3) & 0xffff) | (@as(u32, 0x1234 << 3) << 16)) ^
            (@as(u32, 0x1234_5678) << 4);
        try testing.expectEqual(@as(u64, expected), evalVecSsa(&f, &mem, &.{0}));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const gvn_res = try gvn.run(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), gvn_res.gvn_hits);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, expected), evalVecSsa(&f, &mem, &.{0}));
    }

    // 1c. func_cache.computeKey distinguishes op, elem, and amt.
    {
        const cfg_base = defaultTestCacheConfig();
        const makeFunc = struct {
            fn build(alloc: std.mem.Allocator, op: ir.VecShiftOp, elem: ir.VecElem, amt: u8) !Func {
                var f = Func.init("vshift_cache_key", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .v128);
                const bb0 = try f.addBlock(alloc);
                const v = try f.addBlockParam(alloc, bb0, .v128);
                const s = try f.appendInst(alloc, bb0, .vshift_imm, .v128, .{
                    .vshift_imm = .{ .op = op, .elem = elem, .amt = amt, .a = v },
                });
                _ = try f.addRet(alloc, bb0, &.{s});
                return f;
            }
        }.build;

        var f_base = try makeFunc(gpa, .shl, .i32, 3);
        defer f_base.deinit(gpa);
        var f_op = try makeFunc(gpa, .shr_u, .i32, 3);
        defer f_op.deinit(gpa);
        var f_elem = try makeFunc(gpa, .shl, .i16, 3);
        defer f_elem.deinit(gpa);
        var f_amt = try makeFunc(gpa, .shl, .i32, 4);
        defer f_amt.deinit(gpa);

        var k_base = try func_cache.computeKey(gpa, &f_base, cfg_base);
        defer k_base.deinit(gpa);
        var k_op = try func_cache.computeKey(gpa, &f_op, cfg_base);
        defer k_op.deinit(gpa);
        var k_elem = try func_cache.computeKey(gpa, &f_elem, cfg_base);
        defer k_elem.deinit(gpa);
        var k_amt = try func_cache.computeKey(gpa, &f_amt, cfg_base);
        defer k_amt.deinit(gpa);

        try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_op.digest));
        try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_elem.digest));
        try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_amt.digest));

        // 1d. AArch64 isel selects .vshift_imm into native NEON `A64Op.vshift_imm`.
        var a64_cfg = try Cfg.compute(gpa, &f_base);
        defer a64_cfg.deinit(gpa);
        var a64_res = try a64_isel.select(gpa, &f_base, &a64_cfg, .{});
        defer a64_res.deinit(gpa);
        var saw_vshift_imm = false;
        for (a64_res.vfunc.insts.items) |vi| {
            if (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op)) == .vshift_imm) saw_vshift_imm = true;
        }
        try testing.expect(saw_vshift_imm);
    }

    // 2. Verify rejects invalid element types, out-of-range shift amounts, and type mismatches.
    {
        var f = Func.init("vshift_imm_bad_amt", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const bad = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 32, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{bad});
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
    }
    {
        // `.i8` is valid in IR (supported on NEON `SHL`/`USHR`/`SSHR .16b`), while `amt >= 8` is invalid.
        var f = Func.init("vshift_imm_elem_i8", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const ok = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i8, .amt = 1, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{ok});
        try verify_mod.verify(gpa, &f);

        var f_oob = Func.init("vshift_imm_bad_amt_i8", .{});
        defer f_oob.deinit(gpa);
        const bb_oob = try f_oob.addBlock(gpa);
        const v_oob = try f_oob.addBlockParam(gpa, bb_oob, .v128);
        const bad = try f_oob.appendInst(gpa, bb_oob, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shl, .elem = .i8, .amt = 8, .a = v_oob } });
        _ = try f_oob.addRet(gpa, bb_oob, &.{bad});
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f_oob));
    }
    {
        var f = Func.init("vshift_imm_bad_elem_f32", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const bad = try f.appendInst(gpa, bb0, .vshift_imm, .v128, .{ .vshift_imm = .{ .op = .shr_u, .elem = .f32, .amt = 1, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{bad});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("vshift_imm_bad_ty", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const v = try f.addBlockParam(gpa, bb0, .v128);
        const bad = try f.appendInst(gpa, bb0, .vshift_imm, .v256, .{ .vshift_imm = .{ .op = .shl, .elem = .i32, .amt = 1, .a = v } });
        _ = try f.addRet(gpa, bb0, &.{bad});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
}

test "func_cache: use_rethunk differentiates cache key" {
    const gpa = testing.allocator;
    var f = Func.init("rethunk_cache_key", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const c = try f.addIconst(gpa, bb0, .i64, 7);
    _ = try f.addRet(gpa, bb0, &.{c});

    var cfg_off = defaultTestCacheConfig();
    cfg_off.use_rethunk = false;
    var key_off = try func_cache.computeKey(gpa, &f, cfg_off);
    defer key_off.deinit(gpa);

    var cfg_on = defaultTestCacheConfig();
    cfg_on.use_rethunk = true;
    var key_on = try func_cache.computeKey(gpa, &f, cfg_on);
    defer key_on.deinit(gpa);

    try testing.expect(!std.mem.eql(u8, &key_off.digest, &key_on.digest));
}

test "align(8192) stack local preserves 8192-byte alignment" {
    const H = struct {
        noinline fn checkAlign() usize {
            var buf: [64]u8 align(8192) = undefined;
            buf[0] = 0x5a;
            std.mem.doNotOptimizeAway(&buf);
            return @intFromPtr(&buf);
        }
    };
    const addr = H.checkAlign();
    try testing.expectEqual(@as(usize, 0), addr % 8192);
}

test "func_cache: use_ibt and use_sysv_auto_regs differentiate cache key" {
    const gpa = testing.allocator;
    var f = Func.init("ibt_cache_key", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const c = try f.addIconst(gpa, bb0, .i64, 7);
    _ = try f.addRet(gpa, bb0, &.{c});

    const cfg_base = defaultTestCacheConfig();
    var key_base = try func_cache.computeKey(gpa, &f, cfg_base);
    defer key_base.deinit(gpa);

    var cfg_ibt = cfg_base;
    cfg_ibt.use_ibt = true;
    var key_ibt = try func_cache.computeKey(gpa, &f, cfg_ibt);
    defer key_ibt.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &key_base.digest, &key_ibt.digest));

    var cfg_sysv = cfg_base;
    cfg_sysv.isel_opts.use_sysv_auto_regs = true;
    var key_sysv = try func_cache.computeKey(gpa, &f, cfg_sysv);
    defer key_sysv.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &key_base.digest, &key_sysv.digest));
    try testing.expect(!std.mem.eql(u8, &key_ibt.digest, &key_sysv.digest));
}

test "func_cache: has_sse2 differentiates cache key" {
    const gpa = testing.allocator;
    var f = Func.init("sse2_cache_key", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const c = try f.addIconst(gpa, bb0, .i64, 9);
    _ = try f.addRet(gpa, bb0, &.{c});

    const cfg_on = defaultTestCacheConfig();
    var key_on = try func_cache.computeKey(gpa, &f, cfg_on);
    defer key_on.deinit(gpa);

    var cfg_off = cfg_on;
    cfg_off.isel_opts.has_sse2 = false;
    var key_off = try func_cache.computeKey(gpa, &f, cfg_off);
    defer key_off.deinit(gpa);

    try testing.expect(!std.mem.eql(u8, &key_on.digest, &key_off.digest));
}

test "f16_to_f32: verify type rejections, eval edge cases, licm header rotation, and func_cache key/version" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. func_cache version bump & distinct opcode key vs float_cast/ptr_to_int.
    try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 23);
    {
        var f_h = Func.init("fc_f16_to_f32", t64);
        defer f_h.deinit(gpa);
        try f_h.addRetType(gpa, .f32);
        const b = try f_h.addBlock(gpa);
        const p = try f_h.addBlockParam(gpa, b, .i32);
        const r = try f_h.appendInst(gpa, b, .f16_to_f32, .f32, .{ .un = .{ .a = p } });
        _ = try f_h.addRet(gpa, b, &.{r});

        var f_fc = Func.init("fc_f16_to_f32", t64);
        defer f_fc.deinit(gpa);
        try f_fc.addRetType(gpa, .f32);
        const b2 = try f_fc.addBlock(gpa);
        const p2 = try f_fc.addBlockParam(gpa, b2, .i32);
        const r2 = try f_fc.appendInst(gpa, b2, .int_to_float_u, .f32, .{ .un = .{ .a = p2 } });
        _ = try f_fc.addRet(gpa, b2, &.{r2});

        const cfg = defaultTestCacheConfig();
        var k_h = try func_cache.computeKey(gpa, &f_h, cfg);
        defer k_h.deinit(gpa);
        var k_fc = try func_cache.computeKey(gpa, &f_fc, cfg);
        defer k_fc.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_h.digest, &k_fc.digest));
    }

    // 2. verify.zig rejects invalid operand/result types.
    {
        var f_bad = Func.init("bad_f16_ret", t64);
        defer f_bad.deinit(gpa);
        try f_bad.addRetType(gpa, .f64);
        const b = try f_bad.addBlock(gpa);
        const p = try f_bad.addBlockParam(gpa, b, .i16);
        const r = try f_bad.appendInst(gpa, b, .f16_to_f32, .f64, .{ .un = .{ .a = p } });
        _ = try f_bad.addRet(gpa, b, &.{r});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f_bad));

        var f_bad2 = Func.init("bad_f16_arg", t64);
        defer f_bad2.deinit(gpa);
        try f_bad2.addRetType(gpa, .f32);
        const b2 = try f_bad2.addBlock(gpa);
        const p2 = try f_bad2.addBlockParam(gpa, b2, .i8);
        const r2 = try f_bad2.appendInst(gpa, b2, .f16_to_f32, .f32, .{ .un = .{ .a = p2 } });
        _ = try f_bad2.addRet(gpa, b2, &.{r2});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f_bad2));
    }

    // 3. eval.zig handles dirty upper 16 bits, subnormals, -0.0, +Inf/-Inf, and NaN.
    {
        var f_ev = Func.init("ev_f16_to_f32", t64);
        defer f_ev.deinit(gpa);
        try f_ev.addRetType(gpa, .f32);
        const b = try f_ev.addBlock(gpa);
        const p = try f_ev.addBlockParam(gpa, b, .i32);
        const r = try f_ev.appendInst(gpa, b, .f16_to_f32, .f32, .{ .un = .{ .a = p } });
        _ = try f_ev.addRet(gpa, b, &.{r});
        try verify_mod.verify(gpa, &f_ev);

        const cases = [_]u32{
            0xdead_0000, // +0.0 with dirty upper 16 bits
            0xbeef_8000, // -0.0 with dirty upper 16 bits
            0xffff_0001, // smallest positive subnormal
            0x1234_8001, // smallest negative subnormal
            0xabcd_03ff, // largest positive subnormal
            0x4321_3c00, // +1.0
            0x5555_7c00, // +Inf
            0xaaaa_fc00, // -Inf
        };
        for (cases) |raw| {
            const expected: u32 = @bitCast(@as(f32, @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw)))))));
            const ev = evalSsaFunc(&f_ev, &.{raw});
            try testing.expect(ev == .ok);
            try testing.expectEqual(expected, @as(u32, @truncate(ev.ok)));
        }
        const ev_nan = evalSsaFunc(&f_ev, &.{0x0000_7e00});
        try testing.expect(ev_nan == .ok);
        try testing.expect(std.math.isNan(@as(f32, @bitCast(@as(u32, @truncate(ev_nan.ok))))));
    }

    // 4. licm.run loop rotation with `.f16_to_f32` in loop header preserves semantics (Neon R1 #2).
    {
        var f_rot = Func.init("licm_rotate_f16_to_f32", t64);
        defer f_rot.deinit(gpa);
        try f_rot.addRetType(gpa, .f32);
        const bb_entry = try f_rot.addBlock(gpa);
        const bb_hdr = try f_rot.addBlock(gpa);
        const bb_body = try f_rot.addBlock(gpa);
        const bb_exit = try f_rot.addBlock(gpa);

        const p_n = try f_rot.addBlockParam(gpa, bb_entry, .i32);
        const p_bits = try f_rot.addBlockParam(gpa, bb_entry, .i32);
        const c0 = try f_rot.addIconst(gpa, bb_entry, .i32, 0);
        const c1 = try f_rot.addIconst(gpa, bb_entry, .i32, 1);
        const c0_f = try f_rot.addFconst(gpa, bb_entry, .f32, 0);
        _ = try f_rot.addJmp(gpa, bb_entry, bb_hdr, &.{ c0, c0_f });

        // Header contains a loop-variant `.f16_to_f32` directly alongside the loop exit compare
        // so `licm.rotateLoops` MUST clone `.f16_to_f32` via `cloneHeaderInto`.
        const i_hdr = try f_rot.addBlockParam(gpa, bb_hdr, .i32);
        const acc_hdr = try f_rot.addBlockParam(gpa, bb_hdr, .f32);
        const bits = try f_rot.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = i_hdr, .b = p_bits } });
        const h_val = try f_rot.appendInst(gpa, bb_hdr, .f16_to_f32, .f32, .{ .un = .{ .a = bits } });
        const cond = try f_rot.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_hdr, .b = p_n } });
        _ = try f_rot.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc_hdr});

        const acc_next = try f_rot.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = acc_hdr, .b = h_val } });
        const i_next = try f_rot.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = i_hdr, .b = c1 } });
        _ = try f_rot.addJmp(gpa, bb_body, bb_hdr, &.{ i_next, acc_next });

        const acc_out = try f_rot.addBlockParam(gpa, bb_exit, .f32);
        _ = try f_rot.addRet(gpa, bb_exit, &.{acc_out});
        try verify_mod.verify(gpa, &f_rot);

        const ev_before = evalSsaFunc(&f_rot, &.{ 4, 0x3c00 });
        var cfg_rot = try Cfg.compute(gpa, &f_rot);
        defer cfg_rot.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f_rot, &cfg_rot);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f_rot);
        try verify_mod.verify(gpa, &f_rot);
        const ev_after = evalSsaFunc(&f_rot, &.{ 4, 0x3c00 });

        // 0x3c00 + 0x3c01 + 0x3c02 + 0x3c03 = 4.0 + (0+1+2+3)/1024 = 4.005859375 (exact in f32).
        const expected_sum: f32 = 4.005859375;
        try testing.expect(ev_before == .ok and ev_after == .ok);
        try testing.expectEqual(@as(u32, @bitCast(expected_sum)), @as(u32, @truncate(ev_before.ok)));
        try testing.expect(ev_before.eql(ev_after));
    }
}

test "func_cache: retpoline indirect thunk flags differentiate cache key" {
    const gpa = testing.allocator;
    var f = Func.init("retpoline_cache_key", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const c = try f.addIconst(gpa, bb0, .i64, 11);
    _ = try f.addRet(gpa, bb0, &.{c});

    const cfg_base = defaultTestCacheConfig();
    var key_base = try func_cache.computeKey(gpa, &f, cfg_base);
    defer key_base.deinit(gpa);

    var cfg_calls = cfg_base;
    cfg_calls.use_retpoline_calls = true;
    var key_calls = try func_cache.computeKey(gpa, &f, cfg_calls);
    defer key_calls.deinit(gpa);

    var cfg_branches = cfg_base;
    cfg_branches.use_retpoline_branches = true;
    var key_branches = try func_cache.computeKey(gpa, &f, cfg_branches);
    defer key_branches.deinit(gpa);

    try testing.expect(!std.mem.eql(u8, &key_base.digest, &key_calls.digest));
    try testing.expect(!std.mem.eql(u8, &key_base.digest, &key_branches.digest));
    try testing.expect(!std.mem.eql(u8, &key_calls.digest, &key_branches.digest));
}

test "gpu_pack_f16x2: verify, non-commutative GVN, func_cache v23, eval trap, and LICM loop-header rotation" {
    const gpa = testing.allocator;
    const gpu_target: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Verify + GVN non-commutativity (`pack(a, b) == pack(a, b)` but `pack(a, b) != pack(b, a)`).
    {
        var f = Func.init("pack_f16x2_gvn", gpu_target);
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f32);
        const b = try f.addBlockParam(gpa, bb0, .f32);
        const p_ab1 = try f.appendInst(gpa, bb0, .gpu_pack_f16x2, .i32, .{ .bin = .{ .a = a, .b = b } });
        const p_ab2 = try f.appendInst(gpa, bb0, .gpu_pack_f16x2, .i32, .{ .bin = .{ .a = a, .b = b } });
        const p_ba = try f.appendInst(gpa, bb0, .gpu_pack_f16x2, .i32, .{ .bin = .{ .a = b, .b = a } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = p_ab1, .b = p_ab2 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = p_ba } });
        _ = try f.addRet(gpa, bb0, &.{s2});
        try verify_mod.verify(gpa, &f);

        // Eval must trap cleanly on GPU-only opcode.
        const ev = eval_mod.evalSsaFunc(&f, &.{ 0x3f80_0000, 0x4000_0000 });
        try testing.expect(ev == .trapped);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Exactly 2 gpu_pack_f16x2 ops must remain (`pack(a, b)` deduped, `pack(b, a)` preserved!).
        var pack_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .gpu_pack_f16x2) pack_count += 1;
        }
        try testing.expectEqual(@as(usize, 2), pack_count);
    }

    // 2. func_cache v23 hash sensitivity to operand order of `.gpu_pack_f16x2`.
    {
        try testing.expect(func_cache.CACHE_FORMAT_VERSION >= 23);
        const cache_cfg = defaultTestCacheConfig();
        var f1 = Func.init("pack_hash", gpu_target);
        defer f1.deinit(gpa);
        try f1.ret_types.append(gpa, .i32);
        const b1 = try f1.addBlock(gpa);
        const a1 = try f1.addBlockParam(gpa, b1, .f32);
        const c1 = try f1.addBlockParam(gpa, b1, .f32);
        const p1 = try f1.appendInst(gpa, b1, .gpu_pack_f16x2, .i32, .{ .bin = .{ .a = a1, .b = c1 } });
        _ = try f1.addRet(gpa, b1, &.{p1});

        var f2 = Func.init("pack_hash", gpu_target);
        defer f2.deinit(gpa);
        try f2.ret_types.append(gpa, .i32);
        const b2 = try f2.addBlock(gpa);
        const a2 = try f2.addBlockParam(gpa, b2, .f32);
        const c2 = try f2.addBlockParam(gpa, b2, .f32);
        const p2 = try f2.appendInst(gpa, b2, .gpu_pack_f16x2, .i32, .{ .bin = .{ .a = c2, .b = a2 } });
        _ = try f2.addRet(gpa, b2, &.{p2});

        var k1 = try func_cache.computeKey(gpa, &f1, cache_cfg);
        defer k1.deinit(gpa);
        var k2 = try func_cache.computeKey(gpa, &f2, cache_cfg);
        defer k2.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k1.digest, &k2.digest));
    }

    // 3. LICM loop-header rotation with `.gpu_pack_f16x2` inside the header (regression for
    //    `licm.zig` header-duplication switch missing `.gpu_pack_f16x2`).
    {
        var f = Func.init("pack_f16x2_licm_rotate", gpu_target);
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb_entry, .i32);
        const a = try f.addBlockParam(gpa, bb_entry, .f32);
        const b = try f.addBlockParam(gpa, bb_entry, .f32);
        const z = try f.addIconst(gpa, bb_entry, .i32, 0);
        const one = try f.addIconst(gpa, bb_entry, .i32, 1);
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ z, z });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i32);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const iv_f = try f.appendInst(gpa, bb_hdr, .int_to_float_s, .f32, .{ .un = .{ .a = iv } });
        const lo = try f.appendInst(gpa, bb_hdr, .fadd, .f32, .{ .bin = .{ .a = a, .b = iv_f } });
        const packed_v = try f.appendInst(gpa, bb_hdr, .gpu_pack_f16x2, .i32, .{ .bin = .{ .a = lo, .b = b } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = packed_v } });
        const next_iv = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = one } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
    }
}

test "Phase 3: exhaustive Opcode.traits, Inst.memEffect, and latent opcode-drift fixes" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Exhaustive traits & memEffect sanity across key opcodes.
    {
        // `.tls_addr` is a call-like barrier (`_tlv_get_addr` clobbers regs & initializes TLV),
        // never dead-removable, and never pure.
        const tls_t = ir.Opcode.tls_addr.traits();
        try testing.expectEqual(ir.MemEffect.barrier, tls_t.mem_effect);
        try testing.expect(ir.Opcode.tls_addr.hasSideEffects());
        try testing.expect(!ir.Opcode.tls_addr.isPure());

        // `.vload_ext` is a `.read` at opcode level, escalating to `.barrier` when volatile/atomic.
        try testing.expectEqual(ir.MemEffect.read, ir.Opcode.vload_ext.traits().mem_effect);
        var f = Func.init("traits_mem_effect", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vld_plain = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = MemFlags.fromAlign(4),
            .ptr = p,
            .off = 0,
        } });
        const vld_vol = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = .{ .is_volatile = true, .align_log2 = 2 },
            .ptr = p,
            .off = 0,
        } });
        const tls = try f.appendInst(gpa, bb0, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectEqual(ir.MemEffect.read, f.instConst(vld_plain).memEffect());
        try testing.expectEqual(ir.MemEffect.barrier, f.instConst(vld_vol).memEffect());
        try testing.expectEqual(ir.MemEffect.barrier, f.instConst(tls).memEffect());
        try testing.expect(!f.instConst(tls).isDeadRemovable());
        try testing.expect(f.instConst(vld_plain).isDeadRemovable());
        try testing.expect(!f.instConst(vld_vol).isDeadRemovable());

        // Pure vector ops have `mem_effect = .none, may_trap = false`.
        for ([_]ir.Opcode{ .vinsert, .vextract, .vfma, .vcmp, .vselect }) |op| {
            const tr = op.traits();
            try testing.expectEqual(ir.MemEffect.none, tr.mem_effect);
            try testing.expect(!tr.may_trap);
            try testing.expect(!tr.is_terminator);
        }
    }

    // 2. Latent bug #1 (`.tls_addr` as LICM hard barrier): cross-block load forwarding MUST NOT
    //    forward a mutable load across an intervening block containing `.tls_addr`.
    {
        var f = Func.init("p3_tls_addr_barrier", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const ld0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        const tls = try f.appendInst(gpa, bb1, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 1 } });
        const tls_i = try f.appendInst(gpa, bb1, .ptr_to_int, .i64, .{ .un = .{ .a = tls } });
        _ = try f.addJmp(gpa, bb1, bb_join, &.{tls_i});

        _ = try f.addJmp(gpa, bb2, bb_join, &.{ld0});

        const jv = try f.addBlockParam(gpa, bb_join, .i64);
        const ld1 = try f.appendInst(gpa, bb_join, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = jv, .b = ld1 } });
        _ = try f.addRet(gpa, bb_join, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }

    // 3. Latent bug #2 (`.vload_ext` scheduling): a non-volatile `.vload_ext` MUST be treated
    //    as `.load` (not `.barrier`), allowing an independent higher-latency `.load` + `.fdiv`
    //    chain after it to hoist ahead of `.vload_ext`.
    {
        var f = Func.init("p3_vload_ext_sched", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);

        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);
        const denom = try f.addBlockParam(gpa, bb0, .f64);

        // First: non-volatile `.vload_ext` with short 2-step chain.
        const vld = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = MemFlags.fromAlign(4),
            .ptr = p1,
            .off = 0,
        } });
        const lane0 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 0, .a = vld } });
        const lane_f = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = lane0 } });

        // Second: independent `.load` -> `.fdiv` (critical path height = 4 + 14 + 3 = 21 > vld's 1 + 1 + 3 + 3 = 8).
        // If `vload_ext` were erroneously a `.barrier`, `ld_f` would serialize AFTER `vld`!
        const ld_f = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = p2, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const quot = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = ld_f, .b = denom } });
        const sum = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = quot, .b = lane_f } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        const st = try schedule.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.blocks_scheduled >= 1);

        var vld_pos: usize = 0;
        var ldf_pos: usize = 0;
        for (f.blockConst(bb0).insts.items, 0..) |iid, idx| {
            if (iid == vld) vld_pos = idx;
            if (iid == ld_f) ldf_pos = idx;
        }
        try testing.expect(ldf_pos < vld_pos);
    }

    // 4. Latent bug #3 (pure vector ops `.vinsert`, `.vextract`, `.vfma`, `.vcmp`, `.vselect`):
    //    `sinkPureInsts` MUST sink them into the dominated arm where they are solely used,
    //    and `rotateLoops` MUST rotate a loop header containing them!
    {
        var f = Func.init("p3_sink_pure_vec", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const bb_arm = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const va = try f.addBlockParam(gpa, bb0, .v128);
        const vb = try f.addBlockParam(gpa, bb0, .v128);
        const vc = try f.addBlockParam(gpa, bb0, .v128);
        const sc = try f.addBlockParam(gpa, bb0, .f32);
        const c0 = try f.addFconst(gpa, bb0, .f32, 0);

        const vi = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .elem = .f32, .lane = 0, .vec = va, .val = sc } });
        const vf = try f.appendInst(gpa, bb0, .vfma, .v128, .{ .vfma = .{ .elem = .f32, .a = vi, .b = vb, .c = vc } });
        const vm = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .f32, .is_float = true, .cond = @backingInt(ir.FCmpCond.olt), .a = va, .b = vc } });
        const vs = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .f32, .mask = vm, .t = vf, .f = vc } });
        const vx = try f.appendInst(gpa, bb0, .vextract, .f32, .{ .vextract = .{ .elem = .f32, .lane = 0, .a = vs } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_arm, &.{}, bb_exit, &.{c0});

        _ = try f.addJmp(gpa, bb_arm, bb_exit, &.{vx});

        const res = try f.addBlockParam(gpa, bb_exit, .f32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const sunk = try licm.sinkPureInsts(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 5), sunk);
        for ([_]ir.InstId{ vi, vf, vm, vs, vx }) |id| {
            try testing.expectEqual(bb_arm, f.instConst(id).block);
        }
    }

    {
        var f = Func.init("p3_rotate_vec_header", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const va = try f.addBlockParam(gpa, bb0, .v128);
        const vb = try f.addBlockParam(gpa, bb0, .v128);
        const vc = try f.addBlockParam(gpa, bb0, .v128);
        const sc = try f.addBlockParam(gpa, bb0, .f32);
        const z = try f.addIconst(gpa, bb0, .i64, 0);
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const fz = try f.addFconst(gpa, bb0, .f32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ z, fz });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .f32);
        const vi = try f.appendInst(gpa, bb_hdr, .vinsert, .v128, .{ .vinsert = .{ .elem = .f32, .lane = 0, .vec = va, .val = sc } });
        const vf = try f.appendInst(gpa, bb_hdr, .vfma, .v128, .{ .vfma = .{ .elem = .f32, .a = vi, .b = vb, .c = vc } });
        const vm = try f.appendInst(gpa, bb_hdr, .vcmp, .v128, .{ .vcmp = .{ .elem = .f32, .is_float = true, .cond = @backingInt(ir.FCmpCond.olt), .a = vf, .b = vc } });
        const vs = try f.appendInst(gpa, bb_hdr, .vselect, .v128, .{ .vselect = .{ .elem = .f32, .mask = vm, .t = vf, .f = vc } });
        const vx = try f.appendInst(gpa, bb_hdr, .vextract, .f32, .{ .vextract = .{ .elem = .f32, .lane = 0, .a = vs } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const next_acc = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = acc, .b = vx } });
        const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = one } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

        const res = try f.addBlockParam(gpa, bb_exit, .f32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
    }

    // 5. Part 3: unified `Func.remapOperands` remaps scalar, vector, memory, call, and terminator operands.
    {
        var f = Func.init("p3_remap_operands", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f32);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .f32);
        const a1 = try f.addBlockParam(gpa, bb0, .f32);
        const v0 = try f.addBlockParam(gpa, bb0, .v128);
        const v1 = try f.addBlockParam(gpa, bb0, .v128);

        const ins = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .elem = .f32, .lane = 0, .vec = v0, .val = a0 } });
        const ext = try f.appendInst(gpa, bb0, .vextract, .f32, .{ .vextract = .{ .elem = .f32, .lane = 0, .a = ins } });
        const ret_id = try f.addRet(gpa, bb0, &.{ext});

        const Ctx = struct {
            old_a: ir.InstId,
            new_a: ir.InstId,
            old_v: ir.InstId,
            new_v: ir.InstId,
            fn map(c: @This(), id: ir.InstId) ir.InstId {
                if (id == c.old_a) return c.new_a;
                if (id == c.old_v) return c.new_v;
                return id;
            }
        };
        const ctx: Ctx = .{ .old_a = a0, .new_a = a1, .old_v = v0, .new_v = v1 };
        f.remapOperands(f.instPtr(ins), ctx, Ctx.map);
        f.remapOperands(f.instPtr(ret_id), ctx, Ctx.map);
        try testing.expectEqual(v1, f.instConst(ins).data.vinsert.vec);
        try testing.expectEqual(a1, f.instConst(ins).data.vinsert.val);
        try verify_mod.verify(gpa, &f);
    }
}

test "Phase 3 R1: tls_addr barrier blocks LICM hoisting, promotion, unswitching, and GVN forwarding/widening" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. LICM `hoistLoopInvariants`: `.tls_addr` in loop body MUST prevent hoisting a mutable
    //    header load out of the loop.
    {
        var f = Func.init("p3_r1_licm_hoist_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb_pre, .ptr);
        const n = try f.addBlockParam(gpa, bb_pre, .i64);
        const c0 = try f.addIconst(gpa, bb_pre, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_pre, .i64, 1);
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) },
        });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const tls = try f.appendInst(gpa, bb_body, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 1 } });
        const tls_i = try f.appendInst(gpa, bb_body, .ptr_to_int, .i64, .{ .un = .{ .a = tls } });
        const step = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = ld, .b = tls_i } });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = step } });
        const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_hoisted);
    }

    // 2. LICM `isLocationDereferencedBeforePreheader`: `.tls_addr` in preheader after an earlier
    //    load of `p` MUST break dereferenceability so a conditional in-loop load is not hoisted.
    {
        var f = Func.init("p3_r1_licm_preheader_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb_pre, .ptr);
        const n = try f.addBlockParam(gpa, bb_pre, .i64);
        const c0 = try f.addIconst(gpa, bb_pre, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_pre, .i64, 1);
        const ld_pre = try f.appendInst(gpa, bb_pre, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) },
        });
        const tls = try f.appendInst(gpa, bb_pre, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 2 } });
        const tls_i = try f.appendInst(gpa, bb_pre, .ptr_to_int, .i64, .{ .un = .{ .a = tls } });
        const acc0 = try f.appendInst(gpa, bb_pre, .add, .i64, .{ .bin = .{ .a = ld_pre, .b = tls_i } });
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{ c0, acc0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const ld_body = try f.appendInst(gpa, bb_body, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) },
        });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = ld_body } });
        const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_hoisted);
    }

    // 3. LICM `promoteLoopCarriedLoads`: `.tls_addr` in loop body MUST block scalar promotion
    //    of a loop-carried `[p + 0]` load/store accumulator.
    {
        var f = Func.init("p3_r1_licm_promote_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb_pre, .ptr);
        const n = try f.addBlockParam(gpa, bb_pre, .i64);
        const c0 = try f.addIconst(gpa, bb_pre, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_pre, .i64, 1);
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cur = try f.appendInst(gpa, bb_hdr, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) },
        });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const tls = try f.appendInst(gpa, bb_body, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 3 } });
        const tls_i = try f.appendInst(gpa, bb_body, .ptr_to_int, .i64, .{ .un = .{ .a = tls } });
        const next_val = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = cur, .b = c1 } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{
            .store = .{ .ptr = p, .val = next_val, .off = 0, .flags = MemFlags.fromAlign(8) },
        });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = tls_i } });
        const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_promoted);
    }

    // 4. `loop_transform.runLoopUnswitch`: `.tls_addr` in loop body MUST block unswitching.
    {
        var f = Func.init("p3_r1_unswitch_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const inv_cond = try f.addBlockParam(gpa, bb_pre, .i1);
        const n = try f.addBlockParam(gpa, bb_pre, .i64);
        const c0 = try f.addIconst(gpa, bb_pre, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_pre, .i64, 1);
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        _ = try f.addBrIf(gpa, bb_hdr, inv_cond, bb_then, &.{}, bb_latch, &.{acc});

        const tls = try f.appendInst(gpa, bb_then, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 4 } });
        const tls_i = try f.appendInst(gpa, bb_then, .ptr_to_int, .i64, .{ .un = .{ .a = tls } });
        const acc_t = try f.appendInst(gpa, bb_then, .add, .i64, .{ .bin = .{ .a = acc, .b = tls_i } });
        _ = try f.addJmp(gpa, bb_then, bb_latch, &.{acc_t});

        const acc_l = try f.addBlockParam(gpa, bb_latch, .i64);
        const next_iv = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{ next_iv, acc_l }, bb_exit, &.{acc_l});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loops_unswitched);
    }

    // 5. GVN local store-to-load forwarding: `.tls_addr` MUST flush `recent_mem` so a load
    //    after `.tls_addr` is NEVER forwarded from an earlier store.
    {
        var f = Func.init("p3_r1_gvn_fwd_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i64);

        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = p, .val = val, .off = 0, .flags = MemFlags.fromAlign(8) },
        });
        const tls = try f.appendInst(gpa, bb0, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 5 } });
        const tls_i = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = tls } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) },
        });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld, .b = tls_i } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var load_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .load) load_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), load_count);
    }

    // 6. GVN `tryFoldBswapLoad32`: `.tls_addr` between consecutive byte loads MUST block
    //    widening into a 32-bit load + `bswap`.
    {
        var f = Func.init("p3_r1_gvn_bswap_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const sh8 = try f.addIconst(gpa, bb0, .i32, 8);
        const sh16 = try f.addIconst(gpa, bb0, .i32, 16);
        const sh24 = try f.addIconst(gpa, bb0, .i32, 24);

        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = MemFlags.fromAlign(1) } });
        const tls = try f.appendInst(gpa, bb0, .tls_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = 6 } });
        const tls_i = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = tls } });
        const tls32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = tls_i } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = MemFlags.fromAlign(1) } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 3, .flags = MemFlags.fromAlign(1) } });

        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });
        const s0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = sh24 } });
        const s1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = sh16 } });
        const s2 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = sh8 } });
        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = s0, .b = s1 } });
        const o23 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = s2, .b = z3 } });
        const be32 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = o23 } });
        const out = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = be32, .b = tls32 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            try testing.expect(inst.op != .bswap);
            try testing.expect(!(inst.op == .load and inst.ty == .i32));
        }
    }
}

