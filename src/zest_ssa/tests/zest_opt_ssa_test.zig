//! SSA middle-end optimization pass tests (vec_loop, SLP, LICM/GVN/CFG waves, HashMap & ReleaseSafe regressions).

const std = @import("std");
const testing = std.testing;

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
const mach = @import("../mach.zig");
const regalloc = @import("../regalloc.zig");
const func_cache = @import("../func_cache.zig");
const a64_isel = @import("../arch/aarch64/isel.zig");
const helpers = @import("helpers.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const TargetConfig = ir.TargetConfig;
const MemFlags = ir.MemFlags;
const EvalResult = helpers.EvalResult;
const evalSsaFunc = helpers.evalSsaFunc;
const writeScalarMem = helpers.writeScalarMem;
const evalVecSsa = helpers.evalVecSsa;
const defaultTestCacheConfig = helpers.defaultTestCacheConfig;

test "HashMap push: GVN folds redundant bit_and after shr_u and trunc(shr_u) (preserving narrower mask and shr_s)" {
    const gpa = testing.allocator;

    // Case 1: trunc(i8, shr_u(x: i64, 57)) & 127 -> trunc(i8, shr_u(x, 57)) (top 7 bits already zero-extended!)
    {
        var f = Func.init("gvn_shr_u_trunc_mask", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c57 = try f.addIconst(gpa, bb0, .i64, 57);
        const sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = c57 } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = sh } });
        const c127 = try f.addIconst(gpa, bb0, .i8, 127);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = tr, .b = c127 } });
        _ = try f.addRet(gpa, bb0, &.{masked});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(stats.insts_simplified >= 1);
        for (f.blockConst(bb0).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .bit_and);
        }
    }

    // Case 2: narrower mask (63) must NOT be folded away!
    {
        var f = Func.init("gvn_shr_u_narrow_mask", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c57 = try f.addIconst(gpa, bb0, .i64, 57);
        const sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = c57 } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = sh } });
        const c63 = try f.addIconst(gpa, bb0, .i8, 63);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = tr, .b = c63 } });
        _ = try f.addRet(gpa, bb0, &.{masked});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var has_and = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .bit_and) has_and = true;
        }
        try testing.expect(has_and);
    }

    // Case 3: signed `shr_s` sign-extends top bits -> mask 127 must NOT be folded away!
    {
        var f = Func.init("gvn_shr_s_mask_kept", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c57 = try f.addIconst(gpa, bb0, .i64, 57);
        const sh = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = x, .b = c57 } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = sh } });
        const c127 = try f.addIconst(gpa, bb0, .i8, 127);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = tr, .b = c127 } });
        _ = try f.addRet(gpa, bb0, &.{masked});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var has_and = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .bit_and) has_and = true;
        }
        try testing.expect(has_and);
    }
}

test "HashMap Push: LCSSA-on-demand loop unswitching when loop header param escapes to single exit" {
    const gpa = testing.allocator;
    var f = Func.init("lcssa_unswitch", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(n, cond): jmp bb_hdr(0, 0)
    // bb_hdr(acc, i): if i < n goto bb_body else goto bb_exit
    // bb_body: if cond goto bb_t else bb_f
    // bb_t: jmp bb_latch(acc + 1)
    // bb_f: jmp bb_latch(acc + 2)
    // bb_latch(next_acc): jmp bb_hdr(next_acc, i + 1)
    // bb_exit: ret acc   <-- `acc` defined inside loop escapes directly to bb_exit!
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_t = try f.addBlock(gpa);
    const bb_f = try f.addBlock(gpa);
    const bb_latch = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const n = try f.addBlockParam(gpa, bb0, .i64);
    const cond = try f.addBlockParam(gpa, bb0, .i1);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

    const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
    const i = try f.addBlockParam(gpa, bb_hdr, .i64);
    const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_body, &.{}, bb_exit, &.{});

    _ = try f.addBrIf(gpa, bb_body, cond, bb_t, &.{}, bb_f, &.{});

    const acc_t = try f.appendInst(gpa, bb_t, .add, .i64, .{ .bin = .{ .a = acc, .b = c1 } });
    _ = try f.addJmp(gpa, bb_t, bb_latch, &.{acc_t});

    const acc_f = try f.appendInst(gpa, bb_f, .add, .i64, .{ .bin = .{ .a = acc, .b = c2 } });
    _ = try f.addJmp(gpa, bb_f, bb_latch, &.{acc_f});

    const next_acc = try f.addBlockParam(gpa, bb_latch, .i64);
    const next_i = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
    _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{ next_acc, next_i });

    // Direct use of loop-defined `acc` in post-exit block!
    const final_val = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = acc, .b = c1 } });
    _ = try f.addRet(gpa, bb_exit, &.{final_val});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expectEqual(@as(u32, 1), st.loops_unswitched);
    // bb_exit should now have 1 LCSSA block param receiving `acc` from both loops.
    try testing.expectEqual(@as(usize, 1), f.blockConst(bb_exit).params.items.len);
}

test "HashMap Push: pure instruction sinking across diamond to LCA use block" {
    const gpa = testing.allocator;
    var f = Func.init("sink_pure_diamond", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(x, y, cond):
    //   c7 = iconst 7
    //   m = mul x, c7          <-- only used in bb_merge (via a)!
    //   a = add m, y           <-- only used in bb_merge!
    //   br_if cond, bb_cold(), bb_merge()
    // bb_cold: jmp bb_merge()
    // bb_merge: ret a
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_merge = try f.addBlock(gpa);

    const x = try f.addBlockParam(gpa, bb0, .i64);
    const y = try f.addBlockParam(gpa, bb0, .i64);
    const cond = try f.addBlockParam(gpa, bb0, .i1);
    const c7 = try f.addIconst(gpa, bb0, .i64, 7);
    const m = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = x, .b = c7 } });
    const a = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = m, .b = y } });
    _ = try f.addBrIf(gpa, bb0, cond, bb_cold, &.{}, bb_merge, &.{});
    _ = try f.addJmp(gpa, bb_cold, bb_merge, &.{});
    _ = try f.addRet(gpa, bb_merge, &.{a});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const sunk = try licm.sinkPureInsts(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expect(sunk >= 2);
    try testing.expectEqual(bb_merge, f.instConst(a).block);
    try testing.expectEqual(bb_merge, f.instConst(m).block);
}

test "HashMap Push: redundant ptr_add(inv_base, idx_param) loop param elimination" {
    const gpa = testing.allocator;
    var f = Func.init("elim_derived_ptr_param", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(base, idx0, n):
    //   p0 = ptr_add base, idx0
    //   jmp bb_hdr(p0, idx0)
    // bb_hdr(p, idx):
    //   v = load [p]
    //   c = icmp ult idx, n
    //   br_if c, bb_body(), bb_exit()
    // bb_body:
    //   next_idx = add idx, 1
    //   next_p = ptr_add base, next_idx
    //   jmp bb_hdr(next_p, next_idx)
    // bb_exit: ret idx
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const base = try f.addBlockParam(gpa, bb0, .ptr);
    const idx0 = try f.addBlockParam(gpa, bb0, .i64);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = idx0 } });
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ p0, idx0 });

    const p = try f.addBlockParam(gpa, bb_hdr, .ptr);
    const idx = try f.addBlockParam(gpa, bb_hdr, .i64);
    const ld = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
    const zld = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = ld } });
    const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_body, &.{}, bb_exit, &.{zld});

    const next_idx = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
    const next_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = next_idx } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_p, next_idx });

    const out = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const gvn_st = try gvn.run(gpa, &f, &cfg);
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(gvn_st.insts_simplified >= 1);
    // The redundant pointer param `p` should be gone, leaving only `idx` on bb_hdr!
    try testing.expectEqual(@as(usize, 1), f.blockConst(bb_hdr).params.items.len);
}

test "HashMap Push: multi-param br_if(param) diamond jump threading" {
    const gpa = testing.allocator;
    var f = Func.init("diamond_param_thread", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(cond, kp1, vp1, kp2, vp2, key):
    //   br_if cond, bb_hit(), bb_miss()
    // bb_hit:  jmp bb_disp(1, kp1, vp1)
    // bb_miss: jmp bb_disp(0, kp2, vp2)
    // bb_disp(found, kp, vp): br_if found, bb_done(), bb_write()
    // bb_write: store [kp], key; jmp bb_done()
    // bb_done:  v = load [vp]; ret v
    const bb0 = try f.addBlock(gpa);
    const bb_hit = try f.addBlock(gpa);
    const bb_miss = try f.addBlock(gpa);
    const bb_disp = try f.addBlock(gpa);
    const bb_write = try f.addBlock(gpa);
    const bb_done = try f.addBlock(gpa);

    const cond = try f.addBlockParam(gpa, bb0, .i1);
    const kp1 = try f.addBlockParam(gpa, bb0, .ptr);
    const vp1 = try f.addBlockParam(gpa, bb0, .ptr);
    const kp2 = try f.addBlockParam(gpa, bb0, .ptr);
    const vp2 = try f.addBlockParam(gpa, bb0, .ptr);
    const key = try f.addBlockParam(gpa, bb0, .i64);
    const c1 = try f.addIconst(gpa, bb0, .i1, 1);
    const c0 = try f.addIconst(gpa, bb0, .i1, 0);
    _ = try f.addBrIf(gpa, bb0, cond, bb_hit, &.{}, bb_miss, &.{});

    _ = try f.addJmp(gpa, bb_hit, bb_disp, &.{ c1, kp1, vp1 });
    _ = try f.addJmp(gpa, bb_miss, bb_disp, &.{ c0, kp2, vp2 });

    const found = try f.addBlockParam(gpa, bb_disp, .i1);
    const kp = try f.addBlockParam(gpa, bb_disp, .ptr);
    const vp = try f.addBlockParam(gpa, bb_disp, .ptr);
    _ = try f.addBrIf(gpa, bb_disp, found, bb_done, &.{}, bb_write, &.{});

    _ = try f.appendInst(gpa, bb_write, .store, .void, .{ .store = .{ .ptr = kp, .val = key, .off = 0, .flags = .{} } });
    _ = try f.addJmp(gpa, bb_write, bb_done, &.{});

    const v = try f.appendInst(gpa, bb_done, .load, .i64, .{ .load = .{ .ptr = vp, .off = 0, .flags = .{} } });
    _ = try f.addRet(gpa, bb_done, &.{v});

    try verify_mod.verify(gpa, &f);
    const st = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(st.jumps_threaded >= 2);
    // bb_disp, bb_hit, and bb_miss should all be bypassed/merged/compacted -> only 3 blocks remain!
    try testing.expectEqual(@as(usize, 3), f.blocks.items.len);
}

test "Stage3 regression: threadDiamondConstantParamBlocks with empty-jump successor must not crash forwardEmptyJumpBlocks" {
    const gpa = testing.allocator;
    var f = Func.init("diamond_empty_jmp_succ", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(cond, x1, x2):
    //   br_if cond, bb_a(), bb_b()
    // bb_a: jmp bb_disp(1, x1)
    // bb_b: jmp bb_disp(0, x2)
    // bb_disp(flag, val): br_if flag, bb_empty_then(), bb_else()
    // bb_empty_then: jmp bb_out(val)   <-- empty jump block using `val`!
    // bb_else:       v2 = add val, 1; jmp bb_out(v2)
    // bb_out(res):   ret res
    const bb0 = try f.addBlock(gpa);
    const bb_a = try f.addBlock(gpa);
    const bb_b = try f.addBlock(gpa);
    const bb_disp = try f.addBlock(gpa);
    const bb_empty_then = try f.addBlock(gpa);
    const bb_else = try f.addBlock(gpa);
    const bb_out = try f.addBlock(gpa);

    const cond = try f.addBlockParam(gpa, bb0, .i1);
    const x1 = try f.addBlockParam(gpa, bb0, .i64);
    const x2 = try f.addBlockParam(gpa, bb0, .i64);
    const c1_i1 = try f.addIconst(gpa, bb0, .i1, 1);
    const c0_i1 = try f.addIconst(gpa, bb0, .i1, 0);
    const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
    _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});

    _ = try f.addJmp(gpa, bb_a, bb_disp, &.{ c1_i1, x1 });
    _ = try f.addJmp(gpa, bb_b, bb_disp, &.{ c0_i1, x2 });

    const flag = try f.addBlockParam(gpa, bb_disp, .i1);
    const val = try f.addBlockParam(gpa, bb_disp, .i64);
    _ = try f.addBrIf(gpa, bb_disp, flag, bb_empty_then, &.{}, bb_else, &.{});

    _ = try f.addJmp(gpa, bb_empty_then, bb_out, &.{val});

    const v2 = try f.appendInst(gpa, bb_else, .add, .i64, .{ .bin = .{ .a = val, .b = c1_64 } });
    _ = try f.addJmp(gpa, bb_else, bb_out, &.{v2});

    const res = try f.addBlockParam(gpa, bb_out, .i64);
    _ = try f.addRet(gpa, bb_out, &.{res});

    try verify_mod.verify(gpa, &f);
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
}

test "simplify_cfg: single-predecessor br_if block param elimination unlocks range check fold" {
    const gpa = testing.allocator;
    var f = Func.init("single_pred_param_range", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_ok = try f.addBlock(gpa);
    const bb_panic = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);

    const i = try f.addBlockParam(gpa, bb0, .i64);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const one = try f.addIconst(gpa, bb0, .i64, 1);
    const next = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = i, .b = one } });
    const cmp1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next, .b = n } });
    _ = try f.addBrIf(gpa, bb0, cmp1, bb_ok, &.{next}, bb_panic, &.{});

    // bb_ok has ONLY 1 incoming edge (from bb0's br_if) passing `next` into `p_next`.
    // Eliminating single-pred param `p_next` exposes `next <u n` so `cmp2` folds to true!
    const p_next = try f.addBlockParam(gpa, bb_ok, .i64);
    const cmp2 = try f.appendInst(gpa, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_next, .b = n } });
    _ = try f.addBrIf(gpa, bb_ok, cmp2, bb_ret, &.{p_next}, bb_panic, &.{});

    _ = try f.appendInst(gpa, bb_panic, .trap, .void, .{ .none = {} });

    const r = try f.addBlockParam(gpa, bb_ret, .i64);
    _ = try f.addRet(gpa, bb_ret, &.{r});

    try verify_mod.verify(gpa, &f);
    const scfg = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(scfg.params_removed >= 1);
    try testing.expectEqual(@as(usize, 0), f.blockConst(bb_ok).params.items.len);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const rst = try range.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Either `simplify_cfg`'s dominated-branch folding or `range.run` folds the redundant `cmp2` check!
    try testing.expect(scfg.branches_folded >= 1 or rst.icmps_folded >= 1);
    var br_if_count: usize = 0;
    for (f.blocks.items) |*blk| {
        if (blk.terminator()) |tid| {
            if (f.instConst(tid).op == .br_if) br_if_count += 1;
        }
    }
    try testing.expectEqual(@as(usize, 1), br_if_count);
}

test "mem2reg: multi-round fixpoint promotes pointee slot after pointer-to-slot local is promoted" {
    const gpa = testing.allocator;
    var f = Func.init("mem2reg_nested_self_ptr", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    // Models inlined `self: *Kalman` where ss0 is the struct and ss1 holds `*ss0`.
    const ss_obj = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    const ss_ptr = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });

    const bb0 = try f.addBlock(gpa);
    const x = try f.addBlockParam(gpa, bb0, .i64);
    const p_obj = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss_obj, .off = 0 } });
    const p_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss_ptr, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_obj, .val = x, .off = 0, .flags = .{} } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_ptr, .val = p_obj, .off = 0, .flags = .{} } });
    const loaded_ptr = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = p_ptr, .off = 0, .flags = .{} } });
    const loaded_val = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = loaded_ptr, .off = 0, .flags = .{} } });
    _ = try f.addRet(gpa, bb0, &.{loaded_val});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try mem2reg.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Both ss_ptr AND ss_obj must be promoted!
    try testing.expectEqual(@as(u32, 2), st.slots_promoted);
}

// ============================================================================
// Exhaustive & Boundary Soundness Verifier for `range.zig` (Layer 2)
// ============================================================================

test "vec_loop: integer reduction auto-vectorization (i8..i64, add/xor/or/and, v128+v256) bit-exact" {
    const gpa = testing.allocator;

    const specs = [_]struct { ty: ir.ScalarType, shift: u64, op: ir.Opcode }{
        .{ .ty = .i64, .shift = 3, .op = .add },
        .{ .ty = .i32, .shift = 2, .op = .add },
        .{ .ty = .i16, .shift = 1, .op = .add },
        .{ .ty = .i8, .shift = 0, .op = .add },
        .{ .ty = .i64, .shift = 3, .op = .bit_xor },
        .{ .ty = .i32, .shift = 2, .op = .bit_or },
        .{ .ty = .i64, .shift = 3, .op = .bit_and },
    };

    const cfgs = [_]vec_loop.VecConfig{
        .{ .vec_bytes = 32, .unroll_factor = 4, .has_int_mul_i16 = true, .has_int_mul_i32 = true, .has_float_vec = true },
        .{ .vec_bytes = 16, .unroll_factor = 2, .has_int_mul_i16 = true, .has_int_mul_i32 = false, .has_float_vec = true },
    };

    var mem_buf: [1024]u8 = undefined;
    for (&mem_buf, 0..) |*b, idx| {
        b.* = @truncate(idx *% 73 +% 19);
    }

    for (specs) |sp| {
        for (cfgs) |vc| {
            const buildRed = struct {
                fn build(alloc: std.mem.Allocator, ty: ir.ScalarType, shift: u64, op: ir.Opcode) !Func {
                    var f = Func.init("vec_red_test", .{ .ptr_bits = 64, .endian = .little });
                    try f.addRetType(alloc, ty);
                    const bb0 = try f.addBlock(alloc);
                    const bb_hdr = try f.addBlock(alloc);
                    const bb_body = try f.addBlock(alloc);
                    const bb_exit = try f.addBlock(alloc);

                    const base = try f.addBlockParam(alloc, bb0, .ptr);
                    const start = try f.addBlockParam(alloc, bb0, .i64);
                    const limit = try f.addBlockParam(alloc, bb0, .i64);
                    const init_acc = try f.addBlockParam(alloc, bb0, ty);
                    const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                    const csh = if (shift > 0) try f.addIconst(alloc, bb0, .i64, shift) else ir.InstId.none;
                    _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ start, init_acc });

                    const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                    const acc = try f.addBlockParam(alloc, bb_hdr, ty);
                    const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = limit } });
                    _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                    const off = if (shift > 0)
                        try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh } })
                    else
                        iv;
                    const ptr = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
                    const ld = try f.appendInst(alloc, bb_body, .load, ty, .{ .load = .{ .ptr = ptr, .off = 0, .flags = MemFlags.fromAlign(1) } });
                    const acc_next = try f.appendInst(alloc, bb_body, op, ty, .{ .bin = .{ .a = acc, .b = ld } });
                    const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                    _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_next, acc_next });

                    _ = try f.addRet(alloc, bb_exit, &.{acc});
                    return f;
                }
            };

            var orig = try buildRed.build(gpa, sp.ty, sp.shift, sp.op);
            defer orig.deinit(gpa);
            var opt = try buildRed.build(gpa, sp.ty, sp.shift, sp.op);
            defer opt.deinit(gpa);

            try verify_mod.verify(gpa, &opt);
            var c = try Cfg.compute(gpa, &opt);
            defer c.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &c, vc);
            try verify_mod.verify(gpa, &opt);
            try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
            try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);

            const starts = [_]u64{ 0, 1, 3, 7 };
            const inits = [_]u64{ 0, 0x5a, 0xdeadbeef_cafebabe };
            const mask: u64 = switch (sp.ty) {
                .i8 => 0xff,
                .i16 => 0xffff,
                .i32 => 0xffff_ffff,
                .i64 => 0xffff_ffff_ffff_ffff,
                else => unreachable,
            };
            for (starts) |s_idx| {
                for (inits) |raw_init| {
                    const init_v = raw_init & mask;
                    var len: u64 = 0;
                    while (len <= 67) : (len += 1) {
                        const lim = s_idx + len;
                        const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, s_idx, lim, init_v });
                        const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, s_idx, lim, init_v });
                        try testing.expectEqual(r_orig, r_opt);
                    }
                }
            }
            // Also test start > limit (0-trip inverted range)
            try testing.expectEqual(
                evalVecSsa(&orig, &mem_buf, &.{ 0, 10, 3, 42 & mask }),
                evalVecSsa(&opt, &mem_buf, &.{ 0, 10, 3, 42 & mask }),
            );
        }
    }
}

test "vec_loop: elementwise f64 AXPY & integer map with runtime overlap/alias safety" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
    };

    // dst[i] = a[i] +% b[i] (u32) — test disjoint, in-place (dst==a), and ALL overlapping offsets!
    const buildAddMap = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("vec_add_map", .{ .ptr_bits = 64, .endian = .little });
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const dst_p = try f.addBlockParam(alloc, bb0, .ptr);
            const a_p = try f.addBlockParam(alloc, bb0, .ptr);
            const b_p = try f.addBlockParam(alloc, bb0, .ptr);
            const lim = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
            const ap = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_p, .b = off } });
            const bp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_p, .b = off } });
            const dp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
            const va = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = ap, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const vb = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = bp, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const sum = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = va, .b = vb } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = sum, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }
    };

    var orig = try buildAddMap.build(gpa);
    defer orig.deinit(gpa);
    var opt = try buildAddMap.build(gpa);
    defer opt.deinit(gpa);

    var c = try Cfg.compute(gpa, &opt);
    defer c.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &c, vc);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
    try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

    var mem_a: [1024]u8 = undefined;
    var mem_b: [1024]u8 = undefined;
    // Test disjoint, in-place (dst==a), and overlapping offsets (-16..+16 bytes)
    const dst_offs = [_]u64{ 512, 64, 60, 68, 66, 72, 96 };
    for (dst_offs) |doff| {
        var len: u64 = 0;
        while (len <= 35) : (len += 1) {
            for (&mem_a, 0..) |*x, i| x.* = @truncate(i *% 31 +% 7);
            mem_b = mem_a;
            _ = evalVecSsa(&orig, &mem_a, &.{ doff, 64, 256, len });
            _ = evalVecSsa(&opt, &mem_b, &.{ doff, 64, 256, len });
            try testing.expectEqualSlices(u8, &mem_a, &mem_b);
        }
    }
}

test "vec_loop negative: float reduction and volatile load must NOT vectorize" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
    };

    // 1. Float reduction (fadd is NOT associative in IEEE-754) -> MUST NOT vectorize!
    {
        var f = Func.init("vec_neg_fadd_red", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const f0 = try f.appendInst(gpa, bb0, .fconst, .f64, .{ .imm64 = 0 });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, f0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .f64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const acc_next = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = acc, .b = ld } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });
        _ = try f.addRet(gpa, bb_exit, &.{acc});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &c, vc);
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }

    // 2. Volatile load -> MUST NOT vectorize!
    {
        var f = Func.init("vec_neg_volatile", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = .{ .is_volatile = true, .align_log2 = 3 } } });
        const acc_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = ld } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });
        _ = try f.addRet(gpa, bb_exit, &.{acc});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &c, vc);
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }

    // 3. Neon F3 regression: dead non-volatile `.load` in loop body MUST NOT be dropped
    //    by vectorizing the loop around only the live store/reduction!
    {
        var f = Func.init("vec_neg_dead_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const src_p = try f.addBlockParam(gpa, bb0, .ptr);
        const bad_p = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        const bp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = bad_p, .b = off } });
        // Dead side-effecting load (e.g. after `x ^ x -> 0` in GVN)
        _ = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = bp, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const sp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src_p, .b = off } });
        const dp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
        const sv = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = sv, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &c, vc);
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }
}

test "zest-2m3.3: simplify_cfg threads const param to 0-succ panic sink even when param escapes to hot continuation" {
    const gpa = testing.allocator;

    // Positive: `bb0 -> br_if(is_null, bb_cap(0), bb_nonnull)`,
    // `bb_nonnull -> jmp bb_cap(loaded_cap)`,
    // `bb_cap(c) -> br_if(c < 1, bb_panic(), bb_use())`,
    // `bb_use -> ret (c - 1)` (so `c` escapes `bb_cap`, but `bb_panic` is 0-succ and doesn't use `c`!).
    {
        var f = Func.init("thread_panic_sink_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_cap = try f.addBlock(gpa);
        const bb_panic = try f.addBlock(gpa);
        const bb_use = try f.addBlock(gpa);

        const is_null = try f.addBlockParam(gpa, bb0, .i1);
        const loaded_cap = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.addBrIf(gpa, bb0, is_null, bb_cap, &.{c0}, bb_nonnull, &.{});

        _ = try f.addJmp(gpa, bb_nonnull, bb_cap, &.{loaded_cap});

        const c_param = try f.addBlockParam(gpa, bb_cap, .i32);
        const mask = try f.appendInst(gpa, bb_cap, .sub, .i32, .{ .bin = .{ .a = c_param, .b = c1 } });
        const lt1 = try f.appendInst(gpa, bb_cap, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = c_param, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_cap, lt1, bb_panic, &.{}, bb_use, &.{});

        _ = try f.appendInst(gpa, bb_panic, .trap, .void, .{ .none = {} });

        _ = try f.addRet(gpa, bb_use, &.{mask});

        try verify_mod.verify(gpa, &f);
        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.jumps_threaded >= 1);
    }

    // Negative: if 0-succ target `bb_ret` DOES use `c_param` directly (not passed as a block param),
    // threading `bb0 -> bb_ret` would violate SSA dominance and MUST NOT happen!
    {
        var f = Func.init("thread_panic_sink_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_cap = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_use = try f.addBlock(gpa);

        const is_null = try f.addBlockParam(gpa, bb0, .i1);
        const loaded_cap = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.addBrIf(gpa, bb0, is_null, bb_cap, &.{c0}, bb_nonnull, &.{});

        _ = try f.addJmp(gpa, bb_nonnull, bb_cap, &.{loaded_cap});

        const c_param = try f.addBlockParam(gpa, bb_cap, .i32);
        const lt1 = try f.appendInst(gpa, bb_cap, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = c_param, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_cap, lt1, bb_ret, &.{}, bb_use, &.{});

        // `bb_ret` directly references `c_param` (not via block param) -> threading would break dominance!
        _ = try f.addRet(gpa, bb_ret, &.{c_param});

        const mask = try f.appendInst(gpa, bb_use, .sub, .i32, .{ .bin = .{ .a = c_param, .b = c1 } });
        _ = try f.addRet(gpa, bb_use, &.{mask});

        try verify_mod.verify(gpa, &f);
        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.jumps_threaded);
    }
}

test "zest-2m3.3: licm alias-aware DomTree load forwarding across disjoint field stores & read-only loops" {
    const gpa = testing.allocator;

    // 1. Positive: disjoint struct-field store `[p+8]` must NOT block forwarding `[p+0]`!
    {
        var f = Func.init("dom_fwd_disjoint_field", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        _ = try f.appendInst(gpa, bb1, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 8, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb1, bb3, &.{});
        _ = try f.addJmp(gpa, bb2, bb3, &.{});

        const v2 = try f.appendInst(gpa, bb3, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb3, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb3, &.{sum});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try licm.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.loads_forwarded);
    }

    // 2. Positive: read-only inner loop between dom load and exit load MUST forward!
    {
        var f = Func.init("dom_fwd_ro_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_lp = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_lp, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_lp, .i64);
        const iv_n = try f.appendInst(gpa, bb_lp, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_lp, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = lim } });
        _ = try f.addBrIf(gpa, bb_lp, cont, bb_lp, &.{iv_n}, bb_exit, &.{});

        const v2 = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb_exit, &.{sum});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try licm.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.loads_forwarded);
    }

    // 3. Negative: load inside loop followed by aliasing store in the SAME loop block MUST NOT forward!
    {
        var f = Func.init("dom_fwd_loop_self_clobber", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_lp = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c99 = try f.addIconst(gpa, bb0, .i64, 99);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_lp, &.{ c0, v1 });

        const iv = try f.addBlockParam(gpa, bb_lp, .i64);
        const acc = try f.addBlockParam(gpa, bb_lp, .i64);
        const v2 = try f.appendInst(gpa, bb_lp, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb_lp, .store, .void, .{ .store = .{ .ptr = p, .val = c99, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const acc_n = try f.appendInst(gpa, bb_lp, .add, .i64, .{ .bin = .{ .a = acc, .b = v2 } });
        const iv_n = try f.appendInst(gpa, bb_lp, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_lp, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = lim } });
        _ = try f.addBrIf(gpa, bb_lp, cont, bb_lp, &.{ iv_n, acc_n }, bb_exit, &.{acc_n});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try licm.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        // `v2` MUST NOT be naively forwarded to `v1` across the backedge store `store [p], c99`:
        // it is promoted to a 3rd loop-header block param receiving `v1` on entry and `c99` on backedge!
        try testing.expectEqual(@as(u32, 1), st.loads_promoted);
        try testing.expectEqual(@as(usize, 3), f.blockConst(bb_lp).params.items.len);
        const lp_phi = f.blockConst(bb_lp).params.items[2];
        try testing.expectEqual(lp_phi, f.instConst(acc_n).data.bin.b);
        const br_lp = f.getBrIf(f.instConst(f.blockConst(bb_lp).terminator().?).data.br_if.payload);
        try testing.expectEqual(c99, f.extraInsts(br_lp.then_args)[2]);
    }

    // 4. Negative: overlapping field store `[p+4] i32` vs `[p+0] i64` MUST NOT forward!
    {
        var f = Func.init("dom_fwd_overlap_field", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        _ = try f.appendInst(gpa, bb1, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 4, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb1, bb3, &.{});
        _ = try f.addJmp(gpa, bb2, bb3, &.{});

        const v2 = try f.appendInst(gpa, bb3, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb3, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb3, &.{sum});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try licm.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }
}

test "zest-2m3.5: schedule hoists high-latency fdiv chain ahead of independent work while preserving memory order" {
    const gpa = testing.allocator;

    var f = Func.init("sched_fdiv_kalman", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .f64);

    const bb0 = try f.addBlock(gpa);
    const i = try f.addBlockParam(gpa, bb0, .i64);
    const err_cov = try f.addBlockParam(gpa, bb0, .f64);
    const q = try f.addBlockParam(gpa, bb0, .f64);
    const r = try f.addBlockParam(gpa, bb0, .f64);
    const half = try f.addBlockParam(gpa, bb0, .f64);
    const base = try f.addBlockParam(gpa, bb0, .f64);

    // Independent low-latency chain placed BEFORE the critical fdiv chain!
    const c15 = try f.addIconst(gpa, bb0, .i64, 15);
    const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = i, .b = c15 } });
    const z_i = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = masked } });
    const z_s = try f.appendInst(gpa, bb0, .fmul, .f64, .{ .bin = .{ .a = z_i, .b = half } });
    const z = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = base, .b = z_s } });

    // Critical high-latency fdiv chain!
    const pred = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = err_cov, .b = q } });
    const denom = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = pred, .b = r } });
    const k = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = pred, .b = denom } });
    const res = try f.appendInst(gpa, bb0, .fmul, .f64, .{ .bin = .{ .a = k, .b = z } });
    _ = try f.addRet(gpa, bb0, &.{res});

    const st = try schedule.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(st.blocks_scheduled >= 1);

    // Verify `k` (fdiv) is now scheduled BEFORE `z` (the end of the independent chain)!
    const insts = f.blockConst(bb0).insts.items;
    var k_pos: usize = 0;
    var z_pos: usize = 0;
    for (insts, 0..) |iid, idx| {
        if (iid == k) k_pos = idx;
        if (iid == z) z_pos = idx;
    }
    try testing.expect(k_pos < z_pos);
}

test "zest-2m3.5: simplify_cfg if-converts pure diamond and binary-search triangle to select (and rejects trapping arm)" {
    const gpa = testing.allocator;

    // 1. Pure diamond: `if (c) (x - 12) else 0` -> single block with `select`!
    {
        var f = Func.init("ifconv_diamond", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const bb_j = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c12 = try f.addIconst(gpa, bb0, .i64, 12);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = x, .b = c12 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

        const sub_v = try f.appendInst(gpa, bb_t, .sub, .i64, .{ .bin = .{ .a = x, .b = c12 } });
        _ = try f.addJmp(gpa, bb_t, bb_j, &.{sub_v});

        const z0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addJmp(gpa, bb_f, bb_j, &.{z0});

        const res = try f.addBlockParam(gpa, bb_j, .i64);
        _ = try f.addRet(gpa, bb_j, &.{res});

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.changedAny());
        var has_select = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .select) has_select = true;
        }
        try testing.expect(has_select);
    }

    // 2. Binary-search pure triangle (like sort.block.findFirstForward):
    //    `bb0: br_if cond, bb_arm(), bb_join(base)`
    //    `bb_arm: adj = base + step; jmp bb_join(adj)`
    {
        var f = Func.init("ifconv_triangle", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_arm = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const base = try f.addBlockParam(gpa, bb0, .i64);
        const step = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_arm, &.{}, bb_join, &.{base});

        const adj = try f.appendInst(gpa, bb_arm, .add, .i64, .{ .bin = .{ .a = base, .b = step } });
        _ = try f.addJmp(gpa, bb_arm, bb_join, &.{adj});

        const out = try f.addBlockParam(gpa, bb_join, .i64);
        _ = try f.addRet(gpa, bb_join, &.{out});

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.changedAny());
        var has_select = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .select) has_select = true;
        }
        try testing.expect(has_select);
    }

    // 3. Negative: arm contains trapping `udiv` -> MUST NOT if-convert!
    {
        var f = Func.init("ifconv_neg_udiv", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_arm = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_arm, &.{}, bb_join, &.{z0});

        const q = try f.appendInst(gpa, bb_arm, .div_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addJmp(gpa, bb_arm, bb_join, &.{q});

        const out = try f.addBlockParam(gpa, bb_join, .i64);
        _ = try f.addRet(gpa, bb_join, &.{out});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        for (f.blockConst(bb0).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .select);
        }
    }
}

test "zest-2m3.7: LICM dominating-deref load hoisting & loop-carried header load promotion (with safety negatives)" {
    const gpa = testing.allocator;

    // 1. Positive: `load [v0]` in loop body (non-header) where `pre_bb` already dereferenced `[v0]`
    //    with no intervening call -> MUST hoist `load [v0]` out of loop!
    //    Also `load [v0 + 16]` in header with exact-loc `store [v0 + 16], v_next` in latch ->
    //    MUST promote header load to a loop-carried block param (zero `load [v0 + 16]` inside loop)!
    {
        var f = Func.init("licm_skipws_promote", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const self_p = try f.addBlockParam(gpa, bb0, .ptr);
        const other_p = try f.addBlockParam(gpa, bb0, .ptr);
        const c8 = try f.addIconst(gpa, bb0, .i64, 8);
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const len_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = self_p, .b = c8 } });
        const pos_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = self_p, .b = c16 } });
        // Preheader dereferences `[self_p]` before a may-alias store `[other_p]` (which blocks
        // DomTree load-fwd, while `[self_p]` stays proven mapped for LICM hoisting!).
        const pre_bits = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = self_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = pre_bits;
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = other_p, .off = 0, .val = c1, .flags = MemFlags.fromAlign(8) } });
        const len = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = len_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const c32 = try f.addIconst(gpa, bb0, .i8, 32);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const pos = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = pos_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = pos, .b = len } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{pos});

        // Body loads `[self_p]` (non-header!), reads byte, increments & stores `[pos_p]`.
        const data_ptr = try f.appendInst(gpa, bb_body, .load, .ptr, .{ .load = .{ .ptr = self_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const elem_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = data_ptr, .b = pos } });
        const ch = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = elem_p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const next_pos = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = pos, .b = c1 } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = pos_p, .off = 0, .val = next_pos, .flags = MemFlags.fromAlign(8) } });
        const is_sp = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c32 } });
        _ = try f.addBrIf(gpa, bb_body, is_sp, bb_hdr, &.{}, bb_exit, &.{next_pos});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(st.loads_hoisted >= 1);
        // `data_ptr` must have been hoisted out of `bb_body` into `bb0`!
        try testing.expectEqual(bb0, f.instConst(data_ptr).block);
        // `bb_hdr` must now carry `pos` as a block param, with ZERO `load` instructions left in `bb_hdr`!
        try testing.expect(f.blockConst(bb_hdr).params.items.len >= 1);
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .load);
        }
    }

    // 2. Negative: intervening `call` between preheader deref and loop MUST prevent hoisting
    //    non-header `load [self_p]` (call could have freed `self_p`)!
    {
        var f = Func.init("licm_neg_call_before_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const self_p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = self_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const call_args = try f.addInstList(gpa, &.{self_p});
        _ = try f.appendInst(gpa, bb0, .call, .void, .{ .call = .{ .sym_kind = .nav, .sym_id = 7, .args = call_args, .cc = 0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const v = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = self_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // `v` MUST stay inside `bb_body`!
        try testing.expectEqual(bb_body, f.instConst(v).block);
    }

    // 3. Negative: aliasing store to unknown pointer inside loop MUST prevent loop header load promotion!
    {
        var f = Func.init("licm_neg_alias_promote", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const v = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{v});

        const nv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = v, .b = c1 } });
        // Store to `p2` (may alias `p1`!)
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = p2, .off = 0, .val = nv, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // Header load MUST remain in `bb_hdr` (no promotion)!
        try testing.expectEqual(@as(usize, 0), f.blockConst(bb_hdr).params.items.len);
        try testing.expectEqual(bb_hdr, f.instConst(v).block);
    }

    // 4. Neon zest-2m3.7 Finding 1 regression: atomic release store or volatile load in `pre_bb`
    //    MUST stop `isLocationDereferencedBeforePreheader` from hoisting a non-header loop load!
    {
        var f = Func.init("neon_licm_atomic_release_before_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const node_p = try f.addBlockParam(gpa, bb0, .ptr);
        const lock_p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = node_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        var aflags = MemFlags.fromAlign(8);
        aflags.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = lock_p, .off = 0, .val = c0, .flags = aflags } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const v = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = node_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // `v` MUST NOT be hoisted across the atomic release store!
        try testing.expectEqual(bb_body, f.instConst(v).block);
    }
}

test "zest-ico: LICM fault-safe pure multi-block diamond hoisting (positives & negatives)" {
    const gpa = testing.allocator;

    // 1a. Positive (triangle): loop-header null-guarded load diamond (`if (p == null) 0 else load [p - 8]`)
    //     in a read-only loop -> MUST hoist diamond out of loop to preheader and pass `verify`!
    {
        var f = Func.init("licm_diamond_triangle_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const c0_in = try f.addIconst(gpa, bb_hdr, .i32, 0);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_in}, bb_nonnull, &.{});

        const c_neg8 = try f.addIconst(gpa, bb_nonnull, .i64, @bitCast(@as(i64, -8)));
        const hdr_p = try f.appendInst(gpa, bb_nonnull, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c_neg8 } });
        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = hdr_p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(st.diamonds_hoisted >= 1);
        // `bb_nonnull` and `cap_val` must now be OUTSIDE the loop!
        try testing.expect(cfg.block_loop[bb_nonnull.index()] == .none);
        try testing.expect(cfg.block_loop[f.instConst(cap_val).block.index()] == .none);
        // `cap_64 = zext cap_val` should also have been hoisted out of the loop!
        try testing.expect(cfg.block_loop[f.instConst(cap_64).block.index()] == .none);
    }

    // 1b. Positive (full diamond): both `arm_a` and `arm_b` non-empty in `loop.header`.
    {
        var f = Func.init("licm_diamond_full_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        _ = try f.addBrIf(gpa, bb_hdr, flag, bb_t, &.{}, bb_e, &.{});

        const v_t = try f.appendInst(gpa, bb_t, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_t, bb_join, &.{v_t});

        const c42 = try f.addIconst(gpa, bb_e, .i64, 42);
        const v_e = try f.appendInst(gpa, bb_e, .add, .i64, .{ .bin = .{ .a = n, .b = c42 } });
        _ = try f.addJmp(gpa, bb_e, bb_join, &.{v_e});

        const dval = try f.addBlockParam(gpa, bb_join, .i64);
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = dval } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(st.diamonds_hoisted >= 1);
        try testing.expect(cfg.block_loop[bb_t.index()] == .none);
        try testing.expect(cfg.block_loop[bb_e.index()] == .none);
        try testing.expect(cfg.block_loop[f.instConst(dval).block.index()] == .none);
    }

    // 2. Negative (aliasing): same null-guarded load diamond when loop body stores to aliasing pointer -> MUST NOT hoist!
    {
        var f = Func.init("licm_diamond_neg_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        // Aliasing store to `q` inside loop!
        const next_cap = try f.appendInst(gpa, bb_join, .trunc, .i32, .{ .un = .{ .a = i } });
        _ = try f.appendInst(gpa, bb_join, .store, .void, .{ .store = .{ .ptr = q, .off = 0, .val = next_cap, .flags = MemFlags.fromAlign(4) } });
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        try testing.expect(cfg.block_loop[bb_nonnull.index()] != .none);
    }

    // 3. Negative (0-trip fault safety): null-guarded load diamond AFTER a conditional loop exit
    //    (`i < n`) when `p` is NOT proven dereferenceable before preheader -> MUST NOT hoist!
    //    (On `n == 0` with an unmapped non-null `p`, hoisting would segfault!)
    {
        var f = Func.init("licm_diamond_neg_zero_trip_fault", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond_i = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond_i, bb_body, &.{}, bb_exit, &.{acc});

        const is_null = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_body, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_join, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        // `cap_ld` must stay inside a loop block (not hoisted to preheader!).
        try testing.expect(cfg.block_loop[f.instConst(cap_ld).block.index()] != .none);
    }

    // 4a. Negative (volatile load): diamond with volatile load in loop header -> MUST NOT hoist!
    {
        var f = Func.init("licm_diamond_neg_volatile", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        var vflags = MemFlags.fromAlign(4);
        vflags.is_volatile = true;
        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = vflags } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        try testing.expect(cfg.block_loop[bb_nonnull.index()] != .none);
    }

    // 4b. Negative (atomic load): diamond with atomic load in loop header -> MUST NOT hoist!
    {
        var f = Func.init("licm_diamond_neg_atomic", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        var aflags = MemFlags.fromAlign(4);
        aflags.is_atomic = true;
        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = aflags } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        try testing.expect(cfg.block_loop[bb_nonnull.index()] != .none);
    }

    // 4c. Negative (trapping division): diamond with `div_u` -> MUST NOT hoist!
    {
        var f = Func.init("licm_diamond_neg_div", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const num = try f.addBlockParam(gpa, bb0, .i64);
        const den = try f.addBlockParam(gpa, bb0, .i64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_zero = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = den, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_hdr, is_zero, bb_join, &.{c0}, bb_nz, &.{});

        const qv = try f.appendInst(gpa, bb_nz, .div_u, .i64, .{ .bin = .{ .a = num, .b = den } });
        _ = try f.addJmp(gpa, bb_nz, bb_join, &.{qv});

        const dval = try f.addBlockParam(gpa, bb_join, .i64);
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = dval } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        try testing.expect(cfg.block_loop[bb_nz.index()] != .none);
    }

    // 5. Neon Round 1 Finding 1 regression: unreachable block jumping to `join_bb(arg)` MUST
    //    prevent `hoistPureDiamonds` from clearing `join_bb.params` and breaking `verify.verify`!
    {
        var f = Func.init("neon_diamond_unreachable_pred", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        // Unreachable block targeting `bb_join` with 1 arg: `verify.verify` validates all blocks!
        _ = try f.addJmp(gpa, bb_dead, bb_join, &.{c0_32});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
    }

    // 6. Neon Round 1 Finding 2 regression: `float_to_int_s` (and non-slot `.load`) in `loop_hdr`
    //    MUST stop `isLocationDereferencedBeforePreheader` (and `runLicm`) from treating a later
    //    `load [p]` in `loop_hdr` as a safe dominating dereference!
    {
        var f = Func.init("neon_diamond_hdr_f2i_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const fv = try f.addBlockParam(gpa, bb0, .f64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        // Potentially-trapping `float_to_int_s` before `load [p]` in `bb_hdr`:
        const fi = try f.appendInst(gpa, bb_hdr, .float_to_int_s, .i64, .{ .un = .{ .a = fv } });
        const hdr_ld = try f.appendInst(gpa, bb_hdr, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const hdr_sum = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = hdr_ld } });
        const acc_hdr = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = fi } });
        const acc_hdr2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc_hdr, .b = hdr_sum } });
        const cond_i = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond_i, bb_body, &.{}, bb_exit, &.{acc_hdr2});

        const is_null = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_body, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc_hdr2, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_join, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        // `hdr_ld` must also NOT be hoisted ahead of `float_to_int_s`!
        try testing.expectEqual(bb_hdr, f.instConst(hdr_ld).block);
    }

    // 6b. Neon Round 1 Finding 2 regression: non-slot `load [q]` in `loop_hdr` MUST also stop
    //     `isLocationDereferencedBeforePreheader` from trusting a later `load [p]` in `loop_hdr`!
    {
        var f = Func.init("neon_diamond_hdr_load_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        // Loop-variant pointer `q + i`: non-slot load that may fault before `load [p]`!
        const qi = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = q, .b = i } });
        const q_ld = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = qi, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const q_64 = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = q_ld } });
        // Saturate `runLicm`'s 12-inst budget so `p_ld` remains in `bb_hdr` after `q_ld`
        // when `hoistPureDiamonds` inspects `isLocationDereferencedBeforePreheader` step 1!
        var mix = q_64;
        for (0..12) |k| {
            const ck = try f.addIconst(gpa, bb_hdr, .i64, @intCast(k + 3));
            const inv_op = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = n, .b = ck } });
            mix = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = mix, .b = inv_op } });
        }
        const p_ld = try f.appendInst(gpa, bb_hdr, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const p_64 = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = p_ld } });
        const acc_hdr = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = mix } });
        const acc_hdr2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc_hdr, .b = p_64 } });
        const cond_i = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond_i, bb_body, &.{}, bb_exit, &.{acc_hdr2});

        const is_null = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_body, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc_hdr2, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_join, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `p_ld` remained in `bb_hdr` after non-slot `q_ld`, so `isLocationDereferencedBeforePreheader`
        // MUST break at `q_ld` and refuse to hoist `bb_body`'s diamond!
        try testing.expectEqual(bb_hdr, f.instConst(p_ld).block);
        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
    }
}

// ============================================================================
// Regalloc v2 (`zest-2m3.6`): Intra-Block Call Splitting, Foldable Reload Flag,
// Affinity Bundle Coalescing, and Bounded Eviction
// ============================================================================

test "zest-3p1: zest_verified noalias LICM & store-to-load invariance" {
    const gpa = testing.allocator;

    const buildLoop = struct {
        fn build(alloc: std.mem.Allocator, zest_verified: bool) !Func {
            var f = Func.init("zest_noalias_licm", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const dst_p = try f.addBlockParam(alloc, bb0, .ptr); // param 0: mut_noalias
            const src_p = try f.addBlockParam(alloc, bb0, .ptr); // param 1: const_ro
            const n = try f.addBlockParam(alloc, bb0, .i64); // param 2
            if (zest_verified) {
                f.zest_verified = true;
                f.param_mut_noalias_mask = @as(u64, 1) << 0;
                f.param_const_ro_mask = @as(u64, 1) << 1;
            }

            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            // Loop-invariant load in header prefix (fault-safe to hoist if alias-safe).
            const k = try f.appendInst(alloc, bb_hdr, .load, .i32, .{ .load = .{ .ptr = src_p, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
            const dp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = k, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }
    };

    // Plain Zig (`zest_verified = false`): `dst` and `src` may alias, so `load [src]` MUST NOT hoist.
    {
        var f = try buildLoop.build(gpa, false);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_hoisted);
    }

    // Core Zest (`zest_verified = true`): `dst` (mut_noalias) and `src` (const_ro) are disjoint -> hoists!
    {
        var f = try buildLoop.build(gpa, true);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.loads_hoisted >= 1);
    }
}

test "zest-3p1: zest_verified const_ro load forwarding & LICM across calls" {
    const gpa = testing.allocator;

    // 1. Straight-line cross-call load forwarding: `a = load [cfg]; call bar(); b = load [cfg]; return a + b`.
    const buildCrossCallFwd = struct {
        fn build(alloc: std.mem.Allocator, zest_verified: bool) !Func {
            var f = Func.init("zest_const_ro_call_fwd", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i32);
            const bb0 = try f.addBlock(alloc);
            const cfg_p = try f.addBlockParam(alloc, bb0, .ptr);
            if (zest_verified) {
                f.zest_verified = true;
                f.param_const_ro_mask = @as(u64, 1) << 0;
            }
            const a = try f.appendInst(alloc, bb0, .load, .i32, .{ .load = .{ .ptr = cfg_p, .off = 0, .flags = MemFlags.fromAlign(4) } });
            _ = try f.addCall(alloc, bb0, .void, .nav, 42, 0, &.{});
            const b = try f.appendInst(alloc, bb0, .load, .i32, .{ .load = .{ .ptr = cfg_p, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const sum = try f.appendInst(alloc, bb0, .add, .i32, .{ .bin = .{ .a = a, .b = b } });
            _ = try f.addRet(alloc, bb0, &.{sum});
            return f;
        }
    };

    {
        var f = try buildCrossCallFwd.build(gpa, false);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }
    {
        var f = try buildCrossCallFwd.build(gpa, true);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.loads_forwarded >= 1);
    }

    // 2. Loop-invariant `const_ro` load hoisting across a call in the loop body.
    const buildCrossCallLicm = struct {
        fn build(alloc: std.mem.Allocator, zest_verified: bool) !Func {
            var f = Func.init("zest_const_ro_call_licm", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const cfg_p = try f.addBlockParam(alloc, bb0, .ptr);
            const n = try f.addBlockParam(alloc, bb0, .i64);
            if (zest_verified) {
                f.zest_verified = true;
                f.param_const_ro_mask = @as(u64, 1) << 0;
            }
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, c0 });

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_hdr, .i64);
            const scale = try f.appendInst(alloc, bb_hdr, .load, .i64, .{ .load = .{ .ptr = cfg_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

            _ = try f.addCall(alloc, bb_body, .void, .nav, 99, 0, &.{});
            const next_acc = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = scale } });
            const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

            const out = try f.addBlockParam(alloc, bb_exit, .i64);
            _ = try f.addRet(alloc, bb_exit, &.{out});
            return f;
        }
    };

    {
        var f = try buildCrossCallLicm.build(gpa, false);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_hoisted);
    }
    {
        var f = try buildCrossCallLicm.build(gpa, true);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.loads_hoisted >= 1);
    }
}

test "zest-3p1: per-call nocapture on local stack slot invalidates own call but not unrelated call" {
    const gpa = testing.allocator;

    var f = Func.init("zest_nocapture_slot_per_call", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.zest_verified = true;
    try f.addRetType(gpa, .i64);

    const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    const bb0 = try f.addBlock(gpa);
    const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    const c10 = try f.addIconst(gpa, bb0, .i64, 10);
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = c10, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // `foo(&x)` with `nocapture_mask = 1`: does NOT capture `x`, but MAY mutate `x`!
    const call_foo = try f.addCall(gpa, bb0, .void, .nav, 10, 0, &.{sp});
    f.instPtr(call_foo).data.call.nocapture_mask = 1;

    // `v1 = load [sp]`: MUST NOT forward `c10` across `foo(&x)`!
    const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // `bar()` does NOT take `sp`, and `slot` was NOT captured -> MUST NOT clobber `v1`!
    _ = try f.addCall(gpa, bb0, .void, .nav, 20, 0, &.{});

    // `v2 = load [sp]`: MUST forward `v1` across `bar()`!
    const v2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    // Exactly 1 load forwarded (`v2 -> v1`), while `v1` MUST remain live (not replaced by `c10`)!
    try testing.expectEqual(@as(u32, 1), st.loads_forwarded);
    try testing.expectEqual(bb0, f.instConst(v1).block);
    try testing.expectEqual(ir.BlockId.none, f.instConst(v2).block);
    try testing.expectEqual(v1, f.instConst(sum).data.bin.a);
    try testing.expectEqual(v1, f.instConst(sum).data.bin.b);
}

test "zest-3p1: vec_loop elides runtime overlap guard for zest_verified disjoint params" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
    };

    const buildAddMap = struct {
        fn build(alloc: std.mem.Allocator, zest_verified: bool) !Func {
            var f = Func.init("zest_vec_add_map", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const dst_p = try f.addBlockParam(alloc, bb0, .ptr); // 0: mut_noalias
            const a_p = try f.addBlockParam(alloc, bb0, .ptr); // 1: const_ro
            const b_p = try f.addBlockParam(alloc, bb0, .ptr); // 2: const_ro
            const lim = try f.addBlockParam(alloc, bb0, .i64); // 3
            if (zest_verified) {
                f.zest_verified = true;
                f.param_mut_noalias_mask = @as(u64, 1) << 0;
                f.param_const_ro_mask = (@as(u64, 1) << 1) | (@as(u64, 1) << 2);
            }
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
            const ap = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_p, .b = off } });
            const bp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_p, .b = off } });
            const dp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
            const va = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = ap, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const vb = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = bp, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const sum = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = va, .b = vb } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = sum, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }

        fn countPtrToInt(func: *const Func) u32 {
            var n: u32 = 0;
            for (func.blocks.items) |*blk| {
                for (blk.insts.items) |iid| {
                    if (func.instConst(iid).op == .ptr_to_int) n += 1;
                }
            }
            return n;
        }
    };

    // Plain Zig (`zest_verified = false`): MUST emit runtime overlap checks (`ptr_to_int` for dst, a, b).
    {
        var f = try buildAddMap.build(gpa, false);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        try testing.expect(buildAddMap.countPtrToInt(&f) >= 3);
    }

    // Core Zest (`zest_verified = true`): ZERO runtime overlap checks, bit-exact results!
    {
        var orig = try buildAddMap.build(gpa, true);
        defer orig.deinit(gpa);
        var opt = try buildAddMap.build(gpa, true);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        try testing.expectEqual(@as(u32, 0), buildAddMap.countPtrToInt(&opt));

        var mem_a: [1024]u8 = undefined;
        var mem_b: [1024]u8 = undefined;
        var len: u64 = 0;
        while (len <= 35) : (len += 1) {
            for (&mem_a, 0..) |*x, i| x.* = @truncate(i *% 19 +% 3);
            mem_b = mem_a;
            _ = evalVecSsa(&orig, &mem_a, &.{ 512, 64, 256, len });
            _ = evalVecSsa(&opt, &mem_b, &.{ 512, 64, 256, len });
            try testing.expectEqualSlices(u8, &mem_a, &mem_b);
        }
    }
}

test "zest-3p1: DSE eliminates dead trailing store to uncaptured local slot before ret" {
    const gpa = testing.allocator;

    // 1. Uncaptured local slot store right before `ret` -> eliminated!
    {
        var f = Func.init("zest_dse_before_ret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c42 = try f.addIconst(gpa, bb0, .i64, 42);
        const st_id = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = c42, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{c42});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.dead_stores_removed);
        try testing.expectEqual(ir.BlockId.none, f.instConst(st_id).block);
    }

    // 2. Negative: `is_arg_area` slot or volatile store MUST NOT be eliminated before `ret`!
    {
        var f = Func.init("zest_dse_before_ret_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;

        const s_arg = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .is_arg_area = true });
        const s_vol = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p_arg = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_arg, .off = 0 } });
        const p_vol = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_vol, .off = 0 } });
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        var vflags = MemFlags.fromAlign(8);
        vflags.is_volatile = true;
        const st1 = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_arg, .val = c7, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const st2 = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_vol, .val = c7, .off = 0, .flags = vflags } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.dead_stores_removed);
        try testing.expectEqual(bb0, f.instConst(st1).block);
        try testing.expectEqual(bb0, f.instConst(st2).block);
    }
}

test "zest-3p1 negative safety: const_ro alias, atomic/volatile barriers, self-store, plain Zig" {
    const gpa = testing.allocator;

    // 1. Two `const_ro` params `a` & `b` CAN alias each other; `mut_noalias` `dst` CAN alias itself
    //    at unknown offsets (`dst[i]` vs `dst[j]`); non-`const_ro` param `raw` MAY be clobbered by
    //    an unknown store; atomic/volatile loads on `const_ro` MUST NOT be forwarded or hoisted.
    {
        var f = Func.init("zest_neg_aa", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const a_p = try f.addBlockParam(gpa, bb0, .ptr); // 0: const_ro
        const b_p = try f.addBlockParam(gpa, bb0, .ptr); // 1: const_ro
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr); // 2: mut_noalias
        const raw_p = try f.addBlockParam(gpa, bb0, .ptr); // 3: unmarked (e.g. *const AtomicBox)
        const idx = try f.addBlockParam(gpa, bb0, .i64); // 4
        f.param_const_ro_mask = (@as(u64, 1) << 0) | (@as(u64, 1) << 1);
        f.param_mut_noalias_mask = @as(u64, 1) << 2;

        const unk = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = raw_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const dst_i = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = idx } });
        const dst_j = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = idx } });
        var aflags = MemFlags.fromAlign(4);
        aflags.is_atomic = true;
        const ld1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = a_p, .off = 0, .flags = aflags } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 1, 0, &.{});
        const ld2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = a_p, .off = 0, .flags = aflags } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);

        // Two const_ro params MAY alias each other!
        try testing.expect(aa.mayAlias(a_p, 0, 4, b_p, 0, 4));
        // const_ro vs unknown ptr MAY alias symmetrically!
        try testing.expect(aa.mayAlias(a_p, 0, 4, unk, 0, 4));
        // Unmarked param (`*const AtomicBox`) MUST be clobbered by unknown store!
        try testing.expect(aa.mayStoreClobber(unk, 0, 4, raw_p, 0, 4, MemFlags.fromAlign(4)));
        // Atomic load on `const_ro` MUST NOT be treated as store/call-clobber-free!
        try testing.expect(aa.mayStoreClobber(dst_p, 0, 4, a_p, 0, 4, aflags));
        // `mut_noalias` vs itself at unknown offset MAY alias!
        try testing.expect(aa.mayAlias(dst_i, 0, 4, dst_j, 0, 4));
        // `mut_noalias` vs distinct `const_ro` or `raw_p` is strictly disjoint!
        try testing.expect(!aa.mayAlias(dst_p, 0, 4, a_p, 0, 4));
        try testing.expect(!aa.mayAlias(dst_p, 0, 4, raw_p, 0, 4));

        // Atomic loads on `const_ro` across call MUST NOT forward!
        const st = try licm.run(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }

    // 2. Same-base shifted `vec_loop` (`dst[i] = dst[i + 1] + 1`) MUST KEEP runtime overlap check
    //    even when `dst` is `mut_noalias` in a `zest_verified` function!
    {
        var f = Func.init("zest_vec_self_shift", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        f.param_mut_noalias_mask = @as(u64, 1) << 0;
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        const dp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
        const v_next = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = dp, .off = 4, .flags = MemFlags.fromAlign(4) } });
        const v_inc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = v_next, .b = c1_32 } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = v_inc, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const vc: vec_loop.VecConfig = .{ .vec_bytes = 16, .unroll_factor = 1, .has_int_mul_i16 = true, .has_int_mul_i32 = true, .has_float_vec = true };
        const st = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        var p2i: u32 = 0;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .ptr_to_int) p2i += 1;
            }
        }
        try testing.expect(p2i >= 2);
    }

    // 3. Verifier rejects overlapping or non-zest-verified masks!
    {
        var f = Func.init("zest_bad_meta", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addRet(gpa, bb0, &.{});

        f.zest_verified = false;
        f.param_const_ro_mask = 1;
        try testing.expectError(error.InvalidZestMetadata, verify_mod.verify(gpa, &f));

        f.zest_verified = true;
        f.param_mut_noalias_mask = 1;
        try testing.expectError(error.InvalidZestMetadata, verify_mod.verify(gpa, &f));

        // Non-zero `align_log2` with zero `bytes` is malformed `param_deref` metadata!
        f.param_mut_noalias_mask = 0;
        f.param_const_ro_mask = 0;
        f.param_deref[0] = .{ .bytes = 0, .align_log2 = 3 };
        try testing.expectError(error.InvalidZestMetadata, verify_mod.verify(gpa, &f));
    }

    // 3b. `AliasCtx.mayCallClobber` MUST fail closed (`true`) when a call argument has an
    //     `InstId` beyond `aa.origins.len` (e.g. a newly appended inst after `AliasCtx.compute`).
    {
        var f = Func.init("zest_may_call_clobber_oob_arg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);

        // Append a new pointer inst & call AFTER `AliasCtx.compute` so `new_arg.index() >= aa.origins.len`.
        const new_arg = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const call_id = try f.addCall(gpa, bb0, .void, .nav, 77, 0, &.{new_arg});
        try testing.expect(new_arg.index() >= aa.origins.len);
        try testing.expect(aa.mayCallClobber(&f, f.instConst(call_id), sp, 0, 8, MemFlags.fromAlign(8)));
    }

    // 4. `param_deref` fault-safe hoisting from 0-trip loop body:
    //    in-bounds aligned load on `*const Config` hoists across a call;
    //    out-of-bounds offset, over-aligned load, or slice (`param_deref = 0`) MUST NOT hoist!
    {
        const runBodyHoist = struct {
            fn go(alloc: std.mem.Allocator, deref: ir.ParamDerefInfo, load_off: i32, load_align: u32) !u32 {
                var f = Func.init("zest_param_deref_body", .{ .ptr_bits = 64, .endian = .little });
                defer f.deinit(alloc);
                f.zest_verified = true;
                f.param_const_ro_mask = 1;
                f.param_deref[0] = deref;
                try f.addRetType(alloc, .i64);

                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const cfg_p = try f.addBlockParam(alloc, bb0, .ptr);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, c0 });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i64);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

                const v = try f.appendInst(alloc, bb_body, .load, .i64, .{
                    .load = .{ .ptr = cfg_p, .off = load_off, .flags = MemFlags.fromAlign(load_align) },
                });
                _ = try f.addCall(alloc, bb_body, .void, .nav, 7, 0, &.{});
                const next_acc = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

                const out = try f.addBlockParam(alloc, bb_exit, .i64);
                _ = try f.addRet(alloc, bb_exit, &.{out});

                try verify_mod.verify(alloc, &f);
                var cfg = try Cfg.compute(alloc, &f);
                defer cfg.deinit(alloc);
                const st = try licm.run(alloc, &f, &cfg);
                try verify_mod.verify(alloc, &f);
                return st.loads_hoisted;
            }
        };

        // Valid `*const Config` (24B, align 8), load at +8 align 8 -> hoists!
        try testing.expectEqual(@as(u32, 1), try runBodyHoist.go(gpa, .{ .bytes = 24, .align_log2 = 3 }, 8, 8));
        // Slice (`bytes = 0`): 0-trip loop might have dangling ptr -> MUST NOT hoist!
        try testing.expectEqual(@as(u32, 0), try runBodyHoist.go(gpa, .{}, 0, 8));
        // Out-of-bounds offset (+20 + 8 = 28 > 24) -> MUST NOT hoist!
        try testing.expectEqual(@as(u32, 0), try runBodyHoist.go(gpa, .{ .bytes = 24, .align_log2 = 3 }, 20, 4));
        // Over-aligned load (align 16 > ptr align 8) -> MUST NOT hoist!
        try testing.expectEqual(@as(u32, 0), try runBodyHoist.go(gpa, .{ .bytes = 24, .align_log2 = 3 }, 0, 16));
    }
}

test "zest-ok9: LICM treats .uav sym_addr as read-only even without zest_verified" {
    const gpa = testing.allocator;
    var f = Func.init("uav_ro_hoist", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);

    const uav_id = try f.addUav(gpa, 42, 99);
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0_32 });

    const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
    const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
    // Load from UAV in header (guaranteed to execute) despite a store + call in body!
    const uav_p = try f.appendInst(gpa, bb_hdr, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav_id } });
    const k = try f.appendInst(gpa, bb_hdr, .load, .i32, .{
        .load = .{ .ptr = uav_p, .off = 0, .flags = MemFlags.fromAlign(4) },
    });
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

    const next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = k } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{
        .store = .{ .ptr = dst, .val = next_acc, .off = 0, .flags = MemFlags.fromAlign(4) },
    });
    _ = try f.addCall(gpa, bb_body, .void, .nav, 7, 0, &.{});
    const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

    const out = try f.addBlockParam(gpa, bb_exit, .i32);
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expectEqual(@as(u32, 1), st.loads_hoisted);
}

test "zest-ok9: GVN folds exact IEEE-754 fmul(x, 2.0) to fadd(x, x) for f32 and f64" {
    const gpa = testing.allocator;
    inline for (.{ ir.ScalarType.f32, ir.ScalarType.f64 }) |fty| {
        var f = Func.init("fmul_two", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, fty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, fty);
        const two_bits: u64 = if (fty == .f32) @as(u32, @bitCast(@as(f32, 2.0))) else @bitCast(@as(f64, 2.0));
        const c2 = try f.addFconst(gpa, bb0, fty, two_bits);
        const m = try f.appendInst(gpa, bb0, .fmul, fty, .{ .bin = .{ .a = c2, .b = x } });
        _ = try f.addRet(gpa, bb0, &.{m});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(st.insts_simplified >= 1);
        var saw_fadd = false;
        var saw_fmul = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .fadd and inst.data.bin.a == x and inst.data.bin.b == x) saw_fadd = true;
            if (inst.op == .fmul) saw_fmul = true;
        }
        try testing.expect(saw_fadd);
        try testing.expect(!saw_fmul);
    }
}

test "zest-ok9: vec_loop SLP lane-parallel 4-way f64 dot product is 100% IEEE-754 bit-exact on v256 and v128" {
    const gpa = testing.allocator;

    const buildDot4 = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("dot4_f64", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .f64);

            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const a_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const b_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const n = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const c3 = try f.addIconst(alloc, bb0, .i64, 3);
            const c4 = try f.addIconst(alloc, bb0, .i64, 4);
            const csh3 = try f.addIconst(alloc, bb0, .i64, 3);
            const f0 = try f.addFconst(alloc, bb0, .f64, 0);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, f0, f0, f0, f0 });

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const s0 = try f.addBlockParam(alloc, bb_hdr, .f64);
            const s1 = try f.addBlockParam(alloc, bb_hdr, .f64);
            const s2 = try f.addBlockParam(alloc, bb_hdr, .f64);
            const s3 = try f.addBlockParam(alloc, bb_hdr, .f64);
            const iv_p4 = try f.appendInst(alloc, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c4 } });
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv_p4, .b = n } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{ s0, s1, s2, s3 });

            // Lane 0: a[i] * b[i]
            const sh0 = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh3 } });
            const pa0 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh0 } });
            const pb0 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh0 } });
            const la0 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const lb0 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const m0 = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la0, .b = lb0 } });
            const ns0 = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = m0 } });

            // Lane 1: a[i + 1] * b[i + 1]
            const idx1 = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            const sh1 = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = idx1, .b = csh3 } });
            const pa1 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1 } });
            const pb1 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh1 } });
            const la1 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const lb1 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const m1 = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la1, .b = lb1 } });
            const ns1 = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = m1 } });

            // Lane 2: a[i + 2] * b[i + 2]
            const idx2 = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
            const sh2 = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = idx2, .b = csh3 } });
            const pa2 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh2 } });
            const pb2 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh2 } });
            const la2 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa2, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const lb2 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb2, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const m2 = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la2, .b = lb2 } });
            const ns2 = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = s2, .b = m2 } });

            // Lane 3: a[i + 3] * b[i + 3]
            const idx3 = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
            const sh3 = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = idx3, .b = csh3 } });
            const pa3 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh3 } });
            const pb3 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh3 } });
            const la3 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa3, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const lb3 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb3, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const m3 = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la3, .b = lb3 } });
            const ns3 = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = s3, .b = m3 } });

            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_p4, ns0, ns1, ns2, ns3 });

            const es0 = try f.addBlockParam(alloc, bb_exit, .f64);
            const es1 = try f.addBlockParam(alloc, bb_exit, .f64);
            const es2 = try f.addBlockParam(alloc, bb_exit, .f64);
            const es3 = try f.addBlockParam(alloc, bb_exit, .f64);
            const s01 = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es0, .b = es1 } });
            const s23 = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es2, .b = es3 } });
            const sum = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = s01, .b = s23 } });
            _ = try f.addRet(alloc, bb_exit, &.{sum});
            return f;
        }
    };

    var mem: [2048]u8 = @splat(0);
    for (0..64) |idx| {
        const av: f64 = @as(f64, @floatFromInt(@as(i32, @intCast(idx % 29)) - 14)) * 0.137;
        const bv: f64 = @as(f64, @floatFromInt(@as(i32, @intCast((idx * 7 + 3) % 31)) - 15)) * 0.271;
        writeScalarMem(&mem, idx * 8, .f64, @bitCast(av));
        writeScalarMem(&mem, 512 + idx * 8, .f64, @bitCast(bv));
    }

    for ([_]u8{ 16, 32 }) |vb| {
        var orig = try buildDot4.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildDot4.build(gpa);
        defer opt.deinit(gpa);

        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, .{
            .vec_bytes = vb,
            .unroll_factor = 4,
            .has_float_vec = true,
        });
        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);

        for ([_]u64{ 0, 1, 3, 4, 7, 8, 12, 15, 32, 64 }) |n_val| {
            const want = evalVecSsa(&orig, &mem, &.{ 0, 512, n_val });
            const got = evalVecSsa(&opt, &mem, &.{ 0, 512, n_val });
            try testing.expectEqual(want, got);
        }
    }
}

test "zest-ok9: vec_loop supports int smin/smax/umin/umax reductions, widened loads, vfma, and branchless vselect" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 2,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
    };

    // 1. Integer `smin` reduction over `i32` array with negative values.
    {
        const buildSmin = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("smin_i32", .{});
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i32);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const ptr = try f.addBlockParam(alloc, bb0, .ptr);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const init_acc = try f.addBlockParam(alloc, bb0, .i32);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, init_acc });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i32);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
                const ep = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = ptr, .b = off } });
                const v = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = ep, .off = 0, .flags = MemFlags.fromAlign(4) } });
                const lt = try f.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = v, .b = acc } });
                const next_acc = try f.appendInst(alloc, bb_body, .select, .i32, .{ .select = .{ .cond = lt, .t = v, .f = acc } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

                const out = try f.addBlockParam(alloc, bb_exit, .i32);
                _ = try f.addRet(alloc, bb_exit, &.{out});
                return f;
            }
        };
        var orig = try buildSmin.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildSmin.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);

        var mem: [512]u8 = @splat(0);
        for (0..40) |i| {
            const val: i32 = @as(i32, @intCast((i * 19) % 50)) - 25;
            writeScalarMem(&mem, i * 4, .i32, @as(u32, @bitCast(val)));
        }
        for ([_]u64{ 0, 1, 7, 8, 15, 16, 33, 40 }) |n_val| {
            const want = evalVecSsa(&orig, &mem, &.{ 0, n_val, 100 });
            const got = evalVecSsa(&opt, &mem, &.{ 0, n_val, 100 });
            try testing.expectEqual(want, got);
        }
    }

    // 2. Widened load reduction: `sum += @as(i32, @intCast(bytes[i]))` (zext u8 -> i32).
    {
        const buildWiden = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("widen_u8_sum", .{});
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i32);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const ptr = try f.addBlockParam(alloc, bb0, .ptr);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c0_32 = try f.addIconst(alloc, bb0, .i32, 0);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, c0_32 });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i32);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

                const ep = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = ptr, .b = iv } });
                const b8 = try f.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = ep, .off = 0, .flags = MemFlags.fromAlign(1) } });
                const w32 = try f.appendInst(alloc, bb_body, .zext, .i32, .{ .un = .{ .a = b8 } });
                const next_acc = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = w32 } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

                const out = try f.addBlockParam(alloc, bb_exit, .i32);
                _ = try f.addRet(alloc, bb_exit, &.{out});
                return f;
            }
        };
        var orig = try buildWiden.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildWiden.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);

        var mem: [256]u8 = undefined;
        for (&mem, 0..) |*b, i| b.* = @truncate((i * 37 + 13) & 0xff);
        for ([_]u64{ 0, 1, 7, 8, 15, 16, 33, 64 }) |n_val| {
            const want = evalVecSsa(&orig, &mem, &.{ 0, n_val });
            const got = evalVecSsa(&opt, &mem, &.{ 0, n_val });
            try testing.expectEqual(want, got);
        }
    }

    // 3. FMA + branchless select in f64 map loop: `dst[i] = if (a[i] > 0.0) fma(a[i], k, b[i]) else b[i]`.
    {
        const buildFmaSel = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("fma_select_f64", .{});
                errdefer f.deinit(alloc);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const dst = try f.addBlockParam(alloc, bb0, .ptr);
                const a_ptr = try f.addBlockParam(alloc, bb0, .ptr);
                const b_ptr = try f.addBlockParam(alloc, bb0, .ptr);
                const k = try f.addBlockParam(alloc, bb0, .f64);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                const f0 = try f.addFconst(alloc, bb0, .f64, 0);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
                const pa = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = off } });
                const pb = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = off } });
                const pd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off } });
                const va = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(8) } });
                const vb = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb, .off = 0, .flags = MemFlags.fromAlign(8) } });
                const fma_v = try f.appendInst(alloc, bb_body, .fma, .f64, .{ .fma = .{ .a = va, .b = k, .c = vb } });
                const gt0 = try f.appendInst(alloc, bb_body, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = va, .b = f0 } });
                const sel = try f.appendInst(alloc, bb_body, .select, .f64, .{ .select = .{ .cond = gt0, .t = fma_v, .f = vb } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = sel, .off = 0, .flags = MemFlags.fromAlign(8) } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{next_iv});

                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };
        var orig = try buildFmaSel.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFmaSel.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var mem1: [1024]u8 = @splat(0);
        var mem2: [1024]u8 = @splat(0);
        for (0..25) |i| {
            const av: f64 = @as(f64, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.75;
            const bv: f64 = @as(f64, @floatFromInt(i)) * 0.25;
            writeScalarMem(&mem1, 256 + i * 8, .f64, @bitCast(av));
            writeScalarMem(&mem1, 512 + i * 8, .f64, @bitCast(bv));
        }
        mem2 = mem1;
        const k_bits: u64 = @bitCast(@as(f64, 1.5));
        _ = evalVecSsa(&orig, &mem1, &.{ 0, 256, 512, k_bits, 25 });
        _ = evalVecSsa(&opt, &mem2, &.{ 0, 256, 512, k_bits, 25 });
        try testing.expectEqualSlices(u8, mem1[0 .. 25 * 8], mem2[0 .. 25 * 8]);
    }
}

test "zest-ok9: range eliminates stride-K ReleaseSafe bounds checks when no_ovf(i + K) && i + K <= min(len_a, len_b)" {
    const gpa = testing.allocator;
    var f = Func.init("stride4_bce", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_cmp = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_trap = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const i = try f.addBlockParam(gpa, bb0, .i64);
    const len_a = try f.addBlockParam(gpa, bb0, .i64);
    const len_b = try f.addBlockParam(gpa, bb0, .i64);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);
    const c4 = try f.addIconst(gpa, bb0, .i64, 4);

    // n = @min(len_a, len_b)
    const lt_ab = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = len_a, .b = len_b } });
    const n = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = lt_ab, .t = len_a, .f = len_b } });

    // Overflow guard: `s = i + 4; if (s < i) trap`
    const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = i, .b = c4 } });
    const ovf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = i } });
    _ = try f.addBrIf(gpa, bb0, ovf, bb_trap, &.{}, bb_cmp, &.{});

    // Loop bound: `if (s <= n) goto body else exit`
    const in_bound = try f.appendInst(gpa, bb_cmp, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = s, .b = n } });
    _ = try f.addBrIf(gpa, bb_cmp, in_bound, bb_body, &.{}, bb_exit, &.{c1});

    // Inside body: check `i < len_a`, `i + 1 < len_b`, `i + 3 < len_a` (all MUST fold to true = 1!).
    const chk0 = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = len_a } });
    const ip1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
    const chk1 = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ip1, .b = len_b } });
    const ip3 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c3 } });
    const chk3 = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ip3, .b = len_a } });
    const all01 = try f.appendInst(gpa, bb_body, .bit_and, .i1, .{ .bin = .{ .a = chk0, .b = chk1 } });
    const all = try f.appendInst(gpa, bb_body, .bit_and, .i1, .{ .bin = .{ .a = all01, .b = chk3 } });
    const ext = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = all } });
    _ = try f.addJmp(gpa, bb_body, bb_exit, &.{ext});

    _ = try f.appendInst(gpa, bb_trap, .trap, .void, .{ .none = {} });
    const out = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try range.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expect(st.icmps_folded >= 3);
    try testing.expectEqual(ir.Opcode.iconst, f.instConst(chk0).op);
    try testing.expectEqual(@as(u64, 1), f.instConst(chk0).data.imm64);
    try testing.expectEqual(ir.Opcode.iconst, f.instConst(chk1).op);
    try testing.expectEqual(@as(u64, 1), f.instConst(chk1).data.imm64);
    try testing.expectEqual(ir.Opcode.iconst, f.instConst(chk3).op);
    try testing.expectEqual(@as(u64, 1), f.instConst(chk3).data.imm64);
}

test "zest-ok9 Neon #1: SLP skips loop when header br_if passes non-param header inst as exit arg" {
    const gpa = testing.allocator;
    var f = Func.init("slp_hdr_nonparam_exit_arg", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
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
    const iv_p2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv_p2, .b = n } });
    // Pass non-param header instruction `iv_p2` directly as an exit block argument!
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{ iv_p2, s0, s1 });

    const sh0 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh3 } });
    const pa0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh0 } });
    const la0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa0, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const ns0 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = la0 } });

    const idx1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
    const sh1 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = idx1, .b = csh3 } });
    const pa1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1 } });
    const la1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa1, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const ns1 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = la1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_p2, ns0, ns1 });

    const e_ivp2 = try f.addBlockParam(gpa, bb_exit, .i64);
    const es0 = try f.addBlockParam(gpa, bb_exit, .f64);
    const es1 = try f.addBlockParam(gpa, bb_exit, .f64);
    const fsum = try f.appendInst(gpa, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es0, .b = es1 } });
    const fbits = try f.appendInst(gpa, bb_exit, .bitcast, .i64, .{ .un = .{ .a = fsum } });
    const out = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = e_ivp2, .b = fbits } });
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try vec_loop.run(gpa, &f, &cfg, .{ .vec_bytes = 16, .has_float_vec = true });
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
}

test "zest-ok9 Neon #2a: back-to-back SLP loops where L2 is processed before L1 exiting into L2.header" {
    const gpa = testing.allocator;

    const buildTwoSlp = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("two_slp_l1_to_l2", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .f64);

            const bb0 = try f.addBlock(alloc);
            const bb_l2_hdr = try f.addBlock(alloc);
            const bb_l2_body = try f.addBlock(alloc);
            const bb_mid = try f.addBlock(alloc);
            const bb_l1_hdr = try f.addBlock(alloc);
            const bb_l1_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const a_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const n = try f.addBlockParam(alloc, bb0, .i64);
            const go_l1 = try f.addBlockParam(alloc, bb0, .i1);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const csh3 = try f.addIconst(alloc, bb0, .i64, 3);
            const f0 = try f.addFconst(alloc, bb0, .f64, 0);
            // Outer mutual cycle: bb0 -> L2 / L1; L2 -> bb_mid -> (L1 | bb_exit); L1 -> L2.
            // Because DFS visits L2 -> bb_mid -> L1 -> (gray L2), L1 finishes before L2,
            // so RPO(L2) < RPO(L1): vec_loop processes L2 BEFORE L1 while L1 exits into L2.header!
            _ = try f.addBrIf(alloc, bb0, go_l1, bb_l2_hdr, &.{ c0, f0, f0 }, bb_l1_hdr, &.{ c0, f0, f0 });

            // L2: 2-lane f64 SLP sum -> bb_mid (unique pred so bb_mid uses a2_0, a2_1 directly!)
            const iv2 = try f.addBlockParam(alloc, bb_l2_hdr, .i64);
            const a2_0 = try f.addBlockParam(alloc, bb_l2_hdr, .f64);
            const a2_1 = try f.addBlockParam(alloc, bb_l2_hdr, .f64);
            const iv2_p2 = try f.appendInst(alloc, bb_l2_hdr, .add, .i64, .{ .bin = .{ .a = iv2, .b = c2 } });
            const cond2 = try f.appendInst(alloc, bb_l2_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv2_p2, .b = n } });
            _ = try f.addBrIf(alloc, bb_l2_hdr, cond2, bb_l2_body, &.{}, bb_mid, &.{});

            const sh2_0 = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = iv2, .b = csh3 } });
            const p2_0 = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh2_0 } });
            const l2_0 = try f.appendInst(alloc, bb_l2_body, .load, .f64, .{ .load = .{ .ptr = p2_0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const na2_0 = try f.appendInst(alloc, bb_l2_body, .fadd, .f64, .{ .bin = .{ .a = a2_0, .b = l2_0 } });
            const idx2_1 = try f.appendInst(alloc, bb_l2_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1 } });
            const sh2_1 = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = idx2_1, .b = csh3 } });
            const p2_1 = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh2_1 } });
            const l2_1 = try f.appendInst(alloc, bb_l2_body, .load, .f64, .{ .load = .{ .ptr = p2_1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const na2_1 = try f.appendInst(alloc, bb_l2_body, .fadd, .f64, .{ .bin = .{ .a = a2_1, .b = l2_1 } });
            _ = try f.addJmp(alloc, bb_l2_body, bb_l2_hdr, &.{ iv2_p2, na2_0, na2_1 });

            // bb_mid: uses L2's header params directly (rewritten to L2_unpack_bb by L2),
            // and branches either to bb_exit (when go_l1 == 1, terminating after L1->L2) or L1 (only when a2_0 < 0, never taken at runtime).
            const sum2 = try f.appendInst(alloc, bb_mid, .fadd, .f64, .{ .bin = .{ .a = a2_0, .b = a2_1 } });
            const is_neg = try f.appendInst(alloc, bb_mid, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = sum2, .b = f0 } });
            _ = try f.addBrIf(alloc, bb_mid, is_neg, bb_l1_hdr, &.{ c0, a2_0, a2_1 }, bb_exit, &.{sum2});

            // L1: 2-lane f64 SLP sum exiting directly into `bb_l2_hdr`!
            const iv1 = try f.addBlockParam(alloc, bb_l1_hdr, .i64);
            const a1_0 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const a1_1 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const iv1_p2 = try f.appendInst(alloc, bb_l1_hdr, .add, .i64, .{ .bin = .{ .a = iv1, .b = c2 } });
            const cond1 = try f.appendInst(alloc, bb_l1_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv1_p2, .b = n } });
            _ = try f.addBrIf(alloc, bb_l1_hdr, cond1, bb_l1_body, &.{}, bb_l2_hdr, &.{ c0, a1_0, a1_1 });

            const sh1_0 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = csh3 } });
            const p1_0 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1_0 } });
            const l1_0 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const na1_0 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = a1_0, .b = l1_0 } });
            const idx1_1 = try f.appendInst(alloc, bb_l1_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c1 } });
            const sh1_1 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = idx1_1, .b = csh3 } });
            const p1_1 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1_1 } });
            const l1_1 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const na1_1 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = a1_1, .b = l1_1 } });
            _ = try f.addJmp(alloc, bb_l1_body, bb_l1_hdr, &.{ iv1_p2, na1_0, na1_1 });

            const res = try f.addBlockParam(alloc, bb_exit, .f64);
            _ = try f.addRet(alloc, bb_exit, &.{res});
            return f;
        }
    };

    var orig = try buildTwoSlp.build(gpa);
    defer orig.deinit(gpa);
    var opt = try buildTwoSlp.build(gpa);
    defer opt.deinit(gpa);

    var cfg = try Cfg.compute(gpa, &opt);
    defer cfg.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &cfg, .{ .vec_bytes = 16, .has_float_vec = true });
    _ = try simplify_cfg.run(gpa, &opt);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 2), st.slp_vectorized);

    var mem: [256]u8 = @splat(0);
    for (0..16) |idx| {
        const v: f64 = @as(f64, @floatFromInt(idx + 1)) * 0.5;
        writeScalarMem(&mem, idx * 8, .f64, @bitCast(v));
    }
    for ([_]u64{ 0, 1 }) |skip| {
        const want = evalVecSsa(&orig, &mem, &.{ 0, 10, skip });
        const got = evalVecSsa(&opt, &mem, &.{ 0, 10, skip });
        try testing.expectEqual(want, got);
    }
}

test "zest-ok9 Neon #2b: SLP L1 header param used directly as L2 limit_id and invariant broadcast" {
    const gpa = testing.allocator;

    const buildChained = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("slp_l1_feeds_l2_direct", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .f64);

            const bb0 = try f.addBlock(alloc);
            const bb_l1_hdr = try f.addBlock(alloc);
            const bb_l1_body = try f.addBlock(alloc);
            const bb_mid = try f.addBlock(alloc);
            const bb_l2_hdr = try f.addBlock(alloc);
            const bb_l2_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const a_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const dst_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const n = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const csh3 = try f.addIconst(alloc, bb0, .i64, 3);
            const f0 = try f.addFconst(alloc, bb0, .f64, 0);
            _ = try f.addJmp(alloc, bb0, bb_l1_hdr, &.{ c0, f0, f0 });

            // L1: 2-lane f64 SLP sum. `bb_mid` has `bb_l1_hdr` as sole pred and uses `iv1` & `s0` directly!
            const iv1 = try f.addBlockParam(alloc, bb_l1_hdr, .i64);
            const s0 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const s1 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const iv1_p2 = try f.appendInst(alloc, bb_l1_hdr, .add, .i64, .{ .bin = .{ .a = iv1, .b = c2 } });
            const cond1 = try f.appendInst(alloc, bb_l1_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv1_p2, .b = n } });
            _ = try f.addBrIf(alloc, bb_l1_hdr, cond1, bb_l1_body, &.{}, bb_mid, &.{});

            const sh1_0 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = csh3 } });
            const p1_0 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1_0 } });
            const l1_0 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const ns0 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = l1_0 } });
            const idx1_1 = try f.appendInst(alloc, bb_l1_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c1 } });
            const sh1_1 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = idx1_1, .b = csh3 } });
            const p1_1 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1_1 } });
            const l1_1 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const ns1 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = l1_1 } });
            _ = try f.addJmp(alloc, bb_l1_body, bb_l1_hdr, &.{ iv1_p2, ns0, ns1 });

            // Mid block jumps straight to L2 where `limit_id == iv1` and broadcast operand == `s0`!
            _ = try f.addJmp(alloc, bb_mid, bb_l2_hdr, &.{c0});

            const iv2 = try f.addBlockParam(alloc, bb_l2_hdr, .i64);
            const cond2 = try f.appendInst(alloc, bb_l2_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv2, .b = iv1 } });
            _ = try f.addBrIf(alloc, bb_l2_hdr, cond2, bb_l2_body, &.{}, bb_exit, &.{});

            const sh2 = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = iv2, .b = csh3 } });
            const pd2 = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_ptr, .b = sh2 } });
            _ = try f.appendInst(alloc, bb_l2_body, .store, .void, .{ .store = .{ .ptr = pd2, .val = s0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const iv2_next = try f.appendInst(alloc, bb_l2_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1 } });
            _ = try f.addJmp(alloc, bb_l2_body, bb_l2_hdr, &.{iv2_next});

            const ret_v = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = s0, .b = s1 } });
            _ = try f.addRet(alloc, bb_exit, &.{ret_v});
            return f;
        }
    };

    var orig = try buildChained.build(gpa);
    defer orig.deinit(gpa);
    var opt = try buildChained.build(gpa);
    defer opt.deinit(gpa);

    var cfg = try Cfg.compute(gpa, &opt);
    defer cfg.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &cfg, .{ .vec_bytes = 16, .has_float_vec = true });
    _ = try simplify_cfg.run(gpa, &opt);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 2), st.loops_vectorized);

    var mem1: [512]u8 = @splat(0);
    var mem2: [512]u8 = @splat(0);
    for (0..12) |idx| {
        const v: f64 = @as(f64, @floatFromInt(idx + 1)) * 0.25;
        writeScalarMem(&mem1, idx * 8, .f64, @bitCast(v));
    }
    mem2 = mem1;
    const want = evalVecSsa(&orig, &mem1, &.{ 0, 256, 10 });
    const got = evalVecSsa(&opt, &mem2, &.{ 0, 256, 10 });
    try testing.expectEqual(want, got);
    try testing.expectEqualSlices(u8, mem1[256 .. 256 + 10 * 8], mem2[256 .. 256 + 10 * 8]);
}

test "zest-ok9 Neon #3: LICM treats .vload_ext as potentially faulting in diamond hoisting guard" {
    const gpa = testing.allocator;
    var f = Func.init("licm_vload_ext_fault_guard", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_then = try f.addBlock(gpa);
    const bb_else = try f.addBlock(gpa);
    const bb_join = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const p_vec = try f.addBlockParam(gpa, bb0, .ptr);
    const p_inv = try f.addBlockParam(gpa, bb0, .ptr);
    const cond_inv = try f.addBlockParam(gpa, bb0, .i1);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

    const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
    const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
    // Potentially-faulting `.vload_ext` precedes the diamond in `bb_hdr` -> diamond MUST NOT hoist before it!
    const vl = try f.appendInst(gpa, bb_hdr, .vload_ext, .v128, .{
        .vload_ext = .{ .src_elem = .i8, .dst_elem = .i32, .signed = false, .flags = MemFlags.fromAlign(1), .ptr = p_vec, .off = 0 },
    });
    const vl_red = try f.appendInst(gpa, bb_hdr, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = vl } });
    const vl_ext = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = vl_red } });
    _ = try f.addBrIf(gpa, bb_hdr, cond_inv, bb_then, &.{}, bb_else, &.{});

    const ld_inv = try f.appendInst(gpa, bb_then, .load, .i64, .{ .load = .{ .ptr = p_inv, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.addJmp(gpa, bb_then, bb_join, &.{ld_inv});
    _ = try f.addJmp(gpa, bb_else, bb_join, &.{c0});

    const jv = try f.addBlockParam(gpa, bb_join, .i64);
    const loop_cond = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
    _ = try f.addBrIf(gpa, bb_join, loop_cond, bb_body, &.{}, bb_exit, &.{acc});

    const acc1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = jv } });
    const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc1, .b = vl_ext } });
    const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

    const out = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Diamond contains a load from `p_inv` after a potentially-faulting `.vload_ext` in `bb_hdr`:
    // hoisting it above `bb_hdr` would fault before `p_vec`!
    try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
}

test "zest-ahp: vmovemask and vshufb verify, GVN, interpret, and invalidate func_cache on ISA flags" {
    const gpa = testing.allocator;

    // 1. Build a function using v256 vshufb + vmovemask and verify + interpret it.
    var f = Func.init("avx2_shufb_movemask", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const v_data = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const v_ctrl = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = ptr, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
    const sh1 = try f.appendInst(gpa, bb0, .vshufb, .v256, .{ .bin = .{ .a = v_data, .b = v_ctrl } });
    const sh2 = try f.appendInst(gpa, bb0, .vshufb, .v256, .{ .bin = .{ .a = v_data, .b = v_ctrl } });
    const mm1 = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh1 } });
    const mm2 = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh2 } });
    const out = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = mm1, .b = mm2 } });
    _ = try f.addRet(gpa, bb0, &.{out});

    try verify_mod.verify(gpa, &f);

    // Prepare 64B memory: lane 0 has 0x80 at index 3, lane 1 has 0x80 at index 5;
    // control picks index 3 at pos 0, 0x80 (zero) at pos 1, index 5 at pos 16+2 = 18.
    var mem: [64]u8 = @splat(0);
    mem[3] = 0x80;
    mem[16 + 5] = 0x80;
    mem[32 + 0] = 3; // lane 0 pos 0 -> 0x80 (bit 0)
    mem[32 + 1] = 0x83; // high bit set -> 0 (not bit 1!)
    mem[32 + 16 + 2] = 5; // lane 1 pos 2 (global byte 18) -> 0x80 (bit 18)
    const expected_mask: u64 = (@as(u64, 1) << 0) | (@as(u64, 1) << 18);

    const before = evalVecSsa(&f, &mem, &.{0});
    try testing.expectEqual(expected_mask, before);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    const after = evalVecSsa(&f, &mem, &.{0});
    try testing.expectEqual(expected_mask, after);

    // 2. func_cache key must invalidate when has_ssse3 / has_bmi / has_bmi2 / has_avx2 change.
    const cfg_base = defaultTestCacheConfig();
    var k_base = try func_cache.computeKey(gpa, &f, cfg_base);
    defer k_base.deinit(gpa);

    var cfg_no_ssse3 = cfg_base;
    cfg_no_ssse3.isel_opts.has_ssse3 = false;
    var k_no_ssse3 = try func_cache.computeKey(gpa, &f, cfg_no_ssse3);
    defer k_no_ssse3.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_no_ssse3.digest));

    var cfg_no_bmi2 = cfg_base;
    cfg_no_bmi2.isel_opts.has_bmi2 = false;
    var k_no_bmi2 = try func_cache.computeKey(gpa, &f, cfg_no_bmi2);
    defer k_no_bmi2.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_no_bmi2.digest));
}

test "zest-306: GVN DCE eliminates dead non-volatile non-atomic loads & preserves volatile/atomic loads" {
    const gpa = testing.allocator;
    var f = Func.init("dead_stack_load", .{});
    defer f.deinit(gpa);

    try f.ret_types.append(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const p_ext = try f.addBlockParam(gpa, bb0, .ptr);

    const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
    const saddr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    const c42 = try f.addIconst(gpa, bb0, .i64, 42);
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = saddr, .val = c42, .off = 0, .flags = .{ .align_log2 = 3 } },
    });

    // 1. Dead non-volatile in-bounds stack loads (direct & via ptr_add(stack_addr, iconst)) -> MUST be removed.
    const dead_ok = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr, .off = 15, .flags = .{ .align_log2 = 0 } },
    });
    const c5 = try f.addIconst(gpa, bb0, .i64, 5);
    const saddr_p5 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = saddr, .b = c5 } });
    const dead_ok_ptr_add = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr_p5, .off = 0, .flags = .{ .align_log2 = 0 } },
    });
    // 2. Dead volatile stack load -> MUST NOT be removed.
    const dead_vol = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr, .off = 0, .flags = .{ .align_log2 = 0, .is_volatile = true } },
    });
    // 2b. Dead atomic (non-volatile) stack load -> MUST NOT be removed.
    const dead_atomic = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr, .off = 1, .flags = .{ .align_log2 = 0, .is_atomic = true } },
    });
    // 3. Wave I7: dead non-volatile, non-atomic loads (including arbitrary pointer params)
    //    are safely DCE'd when 0-use (`Inst.isDeadRemovable()`).
    const dead_oob = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr, .off = 16, .flags = .{ .align_log2 = 0 } },
    });
    const dead_ext = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = p_ext, .off = 0, .flags = .{ .align_log2 = 0 } },
    });

    _ = try f.addRet(gpa, bb0, &.{c42});

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expectEqual(ir.BlockId.none, f.instConst(dead_ok).block);
    try testing.expectEqual(ir.BlockId.none, f.instConst(dead_ok_ptr_add).block);
    try testing.expect(f.instConst(dead_vol).block != .none);
    try testing.expect(f.instConst(dead_atomic).block != .none);
    try testing.expectEqual(ir.BlockId.none, f.instConst(dead_oob).block);
    try testing.expectEqual(ir.BlockId.none, f.instConst(dead_ext).block);
}

test "zest-306: SysV CC hashes into func_cache key" {
    const gpa = testing.allocator;
    var f = Func.init("sysv_add", .{});
    defer f.deinit(gpa);

    try f.ret_types.append(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i64);
    const b = try f.addBlockParam(gpa, bb0, .i64);
    const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    // func_cache key MUST differ between .auto, .sysv, and .win64.
    const cfg_base = defaultTestCacheConfig();
    var k_auto = try func_cache.computeKey(gpa, &f, cfg_base);
    defer k_auto.deinit(gpa);
    f.abi_cc = .sysv;
    var k_sysv = try func_cache.computeKey(gpa, &f, cfg_base);
    defer k_sysv.deinit(gpa);
    f.abi_cc = .win64;
    var k_win64 = try func_cache.computeKey(gpa, &f, cfg_base);
    defer k_win64.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_auto.digest, &k_sysv.digest));
    try testing.expect(!std.mem.eql(u8, &k_auto.digest, &k_win64.digest));
    try testing.expect(!std.mem.eql(u8, &k_sysv.digest, &k_win64.digest));
}

test "zest-68t: emitConstEqlBytes lowers 0..16B to overlapping unaligned loads and folds rodata immediates" {
    const gpa = testing.allocator;

    // 1. All lengths 0..16 with runtime pointers produce valid IR with 0 calls and exact expected load counts.
    const expected_loads = [_]usize{
        0, // len 0 -> iconst(1)
        2, // len 1 -> 1x i8 per side
        2, // len 2 -> 1x i16 per side
        4, // len 3 -> 2x i16 per side
        2, // len 4 -> 1x i32 per side
        4, // len 5 -> 2x i32 per side
        4, // len 6 -> 2x i32 per side
        4, // len 7 -> 2x i32 per side
        2, // len 8 -> 1x i64 per side
        4, // len 9 -> 2x i64 per side
        4, // len 10
        4, // len 11
        4, // len 12
        4, // len 13
        4, // len 14
        4, // len 15
        4, // len 16 -> 2x i64 per side
    };
    for (0..17) |n| {
        var f = Func.init("const_eql_rt", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);

        const eq = try ir.emitConstEqlBytes(&f, gpa, bb0, p1, p2, n, null, null);
        _ = try f.addRet(gpa, bb0, &.{eq});
        try verify_mod.verify(gpa, &f);

        var loads: usize = 0;
        var calls: usize = 0;
        for (f.insts.items) |inst| {
            if (inst.op == .load) loads += 1;
            if (inst.op == .call or inst.op == .call_indirect) calls += 1;
        }
        try testing.expectEqual(@as(usize, 0), calls);
        try testing.expectEqual(expected_loads[n], loads);
    }

    // 2. When rhs is a constant literal (e.g. "const "), only lhs is loaded (2 loads, not 4)
    //    and rhs chunks are folded to immediates.
    {
        var f = Func.init("const_eql_lit", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);

        const eq = try ir.emitConstEqlBytes(&f, gpa, bb0, p1, p2, 6, null, "const ");
        _ = try f.addRet(gpa, bb0, &.{eq});
        try verify_mod.verify(gpa, &f);

        var loads: usize = 0;
        var saw_lo = false;
        var saw_hi = false;
        const exp_lo: u64 = std.mem.readInt(u32, "cons", .little);
        const exp_hi: u64 = std.mem.readInt(u32, "nst ", .little);
        for (f.insts.items) |inst| {
            if (inst.op == .load) loads += 1;
            if (inst.op == .iconst and inst.ty == .i32) {
                if (inst.data.imm64 == exp_lo) saw_lo = true;
                if (inst.data.imm64 == exp_hi) saw_hi = true;
            }
        }
        try testing.expectEqual(@as(usize, 2), loads);
        try testing.expect(saw_lo and saw_hi);
    }

    // 3. When both sides are constant literals, folds directly to a constant i1 with 0 loads.
    {
        var f = Func.init("const_eql_both", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);

        const eq_t = try ir.emitConstEqlBytes(&f, gpa, bb0, p1, p2, 5, "hello", "hello");
        const eq_f = try ir.emitConstEqlBytes(&f, gpa, bb0, p1, p2, 5, "hello", "world");
        try testing.expectEqual(@as(u64, 1), f.instConst(eq_t).data.imm64);
        try testing.expectEqual(@as(u64, 0), f.instConst(eq_f).data.imm64);
        _ = try f.addRet(gpa, bb0, &.{eq_t});
        try verify_mod.verify(gpa, &f);
    }

    // 4. Post-GVN `simplify_cfg.lowerConstEqlBytesCalls` lowers tagged calls (0..16B and
    //    mismatched const lengths), skips untagged calls, and `func_cache` hashes the tag.
    {
        var f = Func.init("const_eql_pass", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);
        const c6a = try f.addIconst(gpa, bb0, .i64, 6);
        const c6b = try f.addIconst(gpa, bb0, .i64, 6);
        const cid = try f.addCall(gpa, bb0, .i1, .nav, 99, 0, &.{ p1, c6a, p2, c6b });
        _ = try f.addRet(gpa, bb0, &.{cid});

        // Cache key MUST differ between untagged call and `is_std_eql_bytes = true`.
        const cfg_base = defaultTestCacheConfig();
        var k_plain = try func_cache.computeKey(gpa, &f, cfg_base);
        defer k_plain.deinit(gpa);
        f.instPtr(cid).data.call.flags.is_std_eql_bytes = true;
        var k_eql = try func_cache.computeKey(gpa, &f, cfg_base);
        defer k_eql.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_plain.digest, &k_eql.digest));

        // Now run `lowerConstEqlBytesCalls` -> call is eliminated and replaced with 4 i32 loads!
        const n_lowered = try simplify_cfg.lowerConstEqlBytesCalls(gpa, &f);
        try testing.expectEqual(@as(usize, 1), n_lowered);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.BlockId.none, f.instConst(cid).block);
        var loads: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            try testing.expect(inst.op != .call);
            if (inst.op == .load) loads += 1;
        }
        try testing.expectEqual(@as(usize, 4), loads);
    }
}

test "Wave P1: br_table jump threading with escaping loop-carried block params" {
    const gpa = testing.allocator;

    // Synthetic labeled-switch state machine (like `std.zig.Tokenizer.next`):
    //   bb0 -> bb_dispatch(state=0, tag=10, start=x)
    //   bb_dispatch(p_state, p_tag, p_start): br_table(p_state, 0 -> arm_start, 1 -> arm_ident, default -> arm_eof)
    //   arm_start: if (p_start == 0) -> bb_exit else -> bb_dispatch(1, 20, p_start + 1)
    //   arm_ident: if (p_start == 1) -> bb_dispatch(2, p_tag, p_start + 10) else -> bb_exit
    //   arm_eof:   jmp bb_exit
    //   bb_exit:   ret (p_tag + p_start)  -- directly uses `bb_dispatch`'s escaping params!
    var f = Func.init("br_table_escaping_params", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_dispatch = try f.addBlock(gpa);
    const arm_start = try f.addBlock(gpa);
    const arm_ident = try f.addBlock(gpa);
    const arm_eof = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const x = try f.addBlockParam(gpa, bb0, .i64);
    const s0 = try f.addIconst(gpa, bb0, .i8, 0);
    const s1 = try f.addIconst(gpa, bb0, .i8, 1);
    const s2 = try f.addIconst(gpa, bb0, .i8, 2);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c10 = try f.addIconst(gpa, bb0, .i64, 10);
    const c20 = try f.addIconst(gpa, bb0, .i64, 20);
    _ = try f.addJmp(gpa, bb0, bb_dispatch, &.{ s0, c10, x });

    const p_state = try f.addBlockParam(gpa, bb_dispatch, .i8);
    const p_tag = try f.addBlockParam(gpa, bb_dispatch, .i64);
    const p_start = try f.addBlockParam(gpa, bb_dispatch, .i64);
    _ = try f.addBrTable(gpa, bb_dispatch, p_state, arm_eof, &.{}, &.{
        .{ .lo = 0, .hi = 0, .target = arm_start, .args = &.{} },
        .{ .lo = 1, .hi = 1, .target = arm_ident, .args = &.{} },
    });

    const is_zero = try f.appendInst(gpa, arm_start, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_start, .b = c0 } });
    const start_plus_1 = try f.appendInst(gpa, arm_start, .add, .i64, .{ .bin = .{ .a = p_start, .b = c1 } });
    _ = try f.addBrIf(gpa, arm_start, is_zero, bb_exit, &.{}, bb_dispatch, &.{ s1, c20, start_plus_1 });

    const is_one = try f.appendInst(gpa, arm_ident, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_start, .b = c1 } });
    const start_plus_10 = try f.appendInst(gpa, arm_ident, .add, .i64, .{ .bin = .{ .a = p_start, .b = c10 } });
    _ = try f.addBrIf(gpa, arm_ident, is_one, bb_dispatch, &.{ s2, p_tag, start_plus_10 }, bb_exit, &.{});

    _ = try f.addJmp(gpa, arm_eof, bb_exit, &.{});

    const res = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = p_tag, .b = p_start } });
    _ = try f.addRet(gpa, bb_exit, &.{res});

    try verify_mod.verify(gpa, &f);

    // Evaluate semantics before optimization:
    // x = 0 -> arm_start -> bb_exit -> 10 + 0 = 10
    // x = 5 -> arm_start -> arm_ident (tag=20, start=6) -> bb_exit -> 20 + 6 = 26
    // x = maxInt(u64) -> arm_start (start+1 = 0) -> arm_ident (start=0 != 1) -> bb_exit -> 20 + 0 = 20
    const inputs = [_]u64{ 0, 1, 5, std.math.maxInt(u64) };
    var before_vals: [inputs.len]u64 = undefined;
    for (inputs, 0..) |inp, i| {
        before_vals[i] = evalSsaFunc(&f, &.{inp}).ok;
    }

    const st = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);

    try testing.expect(st.jumps_threaded >= 2);
    // All constant-state edges should have threaded through `bb_dispatch`, leaving zero `br_table`!
    var br_table_count: usize = 0;
    for (f.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            if (f.instConst(iid).op == .br_table) br_table_count += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), br_table_count);

    // Verify 100% semantic equivalence after threading!
    for (inputs, 0..) |inp, i| {
        const after_val = evalSsaFunc(&f, &.{inp}).ok;
        try testing.expectEqual(before_vals[i], after_val);
    }
}

test "Wave P1: GVN algebraic (x + y) - x -> y and disjoint bitfield conjunction fusion" {
    const gpa = testing.allocator;

    // 1. Algebraic `sub(add(x, y), x) -> y` and `sub(add(y, x), x) -> y`.
    {
        var f = Func.init("gvn_sub_add_cancel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const sum1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = y } });
        const diff1 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = sum1, .b = x } });
        const sum2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = y, .b = x } });
        const diff2 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = sum2, .b = x } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = diff1, .b = diff2 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        for (f.blockConst(bb0).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .sub);
        }
        try testing.expectEqual(@as(u64, 84), evalSsaFunc(&f, &.{ 12345, 42 }).ok);
    }

    // 2. Branchless disjoint bitfield conjunction fusion in GVN:
    //    `((m & 0x80) != 0) & ((m & 0x7f) == fp)` (where `fp = h & 0x7f`) -> `m == (fp | 0x80)`.
    {
        var f = Func.init("gvn_bitfield_conj_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const m = try f.addBlockParam(gpa, bb0, .i8);
        const h = try f.addBlockParam(gpa, bb0, .i8);
        const c80 = try f.addIconst(gpa, bb0, .i8, 0x80);
        const c7f = try f.addIconst(gpa, bb0, .i8, 0x7f);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);

        const fp = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = h, .b = c7f } });
        const m_hi = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c80 } });
        const is_used = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m_hi, .b = c0 } });
        const m_lo = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c7f } });
        const fp_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m_lo, .b = fp } });
        const both = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = is_used, .b = fp_eq } });
        _ = try f.addRet(gpa, bb0, &.{both});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var icmp_count: usize = 0;
        var bit_or_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .icmp) icmp_count += 1;
            if (inst.op == .bit_or) bit_or_count += 1;
            try testing.expect(!(inst.op == .bit_and and inst.ty == .i1));
        }
        try testing.expectEqual(@as(usize, 1), icmp_count);
        try testing.expectEqual(@as(usize, 1), bit_or_count);

        // Exhaustive spot check across edge values!
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x85, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x05, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x86, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x85, 0x85 }).ok);
    }

    // 3. Negative soundness test: `fp` does NOT have bit 7 proven 0 -> MUST NOT fuse!
    //    If `m = 0x85` and `fp = 0x85`: original `(0x85 & 0x7f) == 0x85` is FALSE,
    //    whereas fused `0x85 == (0x85 | 0x80)` would wrongly return TRUE!
    {
        var f = Func.init("gvn_bitfield_conj_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const m = try f.addBlockParam(gpa, bb0, .i8);
        const fp_unmasked = try f.addBlockParam(gpa, bb0, .i8);
        const c80 = try f.addIconst(gpa, bb0, .i8, 0x80);
        const c7f = try f.addIconst(gpa, bb0, .i8, 0x7f);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);

        const m_hi = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c80 } });
        const is_used = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m_hi, .b = c0 } });
        const m_lo = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c7f } });
        const fp_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m_lo, .b = fp_unmasked } });
        const both = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = is_used, .b = fp_eq } });
        _ = try f.addRet(gpa, bb0, &.{both});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x85, 0x85 }).ok);
    }

    // 4. Short-circuit CFG `if (m <s 0 and (m & 0x7f) == fp)` (exact `std.hash_map.getIndex` pattern):
    //    `simplify_cfg` + `gvn` MUST fuse the 2 branches into 1 `br_if` comparing `m == (fp | 0x80)`!
    {
        var f = Func.init("cfg_bitfield_branch_fuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_hit = try f.addBlock(gpa);
        const bb_miss = try f.addBlock(gpa);

        const m = try f.addBlockParam(gpa, bb0, .i8);
        const h = try f.addBlockParam(gpa, bb0, .i8);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const c7f = try f.addIconst(gpa, bb0, .i8, 0x7f);
        const fp = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = h, .b = c7f } });
        const is_used = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = m, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_used, bb1, &.{}, bb_miss, &.{});

        const m_lo = try f.appendInst(gpa, bb1, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c7f } });
        const fp_eq = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m_lo, .b = fp } });
        _ = try f.addBrIf(gpa, bb1, fp_eq, bb_hit, &.{}, bb_miss, &.{});

        const r_hit = try f.addIconst(gpa, bb_hit, .i64, 1);
        _ = try f.addRet(gpa, bb_hit, &.{r_hit});
        const r_miss = try f.addIconst(gpa, bb_miss, .i64, 0);
        _ = try f.addRet(gpa, bb_miss, &.{r_miss});

        _ = try simplify_cfg.run(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x85, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x05, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x86, 0x05 }).ok);
    }
}

test "wave P2: simplify_cfg range-check folding (x >= lo && x <= hi) -> (x - lo) <=u (hi - lo)" {
    const gpa = testing.allocator;

    // 1. Short-circuit CFG unsigned range `'a' <= c && c <= 'z'` -> 1 `br_if` with `sub` + `icmp(.ule, ..., 25)`.
    {
        var f = Func.init("cfg_range_fold_az", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const c = try f.addBlockParam(gpa, bb0, .i8);
        const ca = try f.addIconst(gpa, bb0, .i8, 'a');
        const ge_a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = c, .b = ca } });
        _ = try f.addBrIf(gpa, bb0, ge_a, bb1, &.{}, bb_f, &.{});

        const cz = try f.addIconst(gpa, bb1, .i8, 'z');
        const le_z = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = c, .b = cz } });
        _ = try f.addBrIf(gpa, bb1, le_z, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        var has_ule_25 = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op == .br_if) br_if_count += 1;
                if (inst.op == .icmp and inst.data.icmp.cond == .ule) {
                    const rhs = f.instConst(inst.data.icmp.b);
                    if (rhs.op == .iconst and rhs.data.imm64 == 25) has_ule_25 = true;
                }
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
        try testing.expect(has_ule_25);

        for (0..256) |b| {
            const want: u64 = if (b >= 'a' and b <= 'z') 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }

    // 2. Signed range check `x >=s -5 && x <=s 10` on `.i8` -> unsigned `(x - 0xfb) <=u 15`.
    {
        var f = Func.init("cfg_range_fold_signed", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i8);
        const clo = try f.addIconst(gpa, bb0, .i8, @as(u8, @bitCast(@as(i8, -5))));
        const ge_lo = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = x, .b = clo } });
        _ = try f.addBrIf(gpa, bb0, ge_lo, bb1, &.{}, bb_f, &.{});

        const chi = try f.addIconst(gpa, bb1, .i8, 10);
        const le_hi = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .sle, .a = x, .b = chi } });
        _ = try f.addBrIf(gpa, bb1, le_hi, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);

        for (0..256) |b| {
            const s: i8 = @bitCast(@as(u8, @intCast(b)));
            const want: u64 = if (s >= -5 and s <= 10) 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }

    // 3. Value-level `.i1` `bit_and(c >= 'a', c <= 'z')` -> single `icmp(.ule, sub(c, 'a'), 25)`.
    {
        var f = Func.init("val_range_fold_az", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i8);
        const ca = try f.addIconst(gpa, bb0, .i8, 'a');
        const cz = try f.addIconst(gpa, bb0, .i8, 'z');
        const ge_a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = c, .b = ca } });
        const le_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = c, .b = cz } });
        const both = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = ge_a, .b = le_z } });
        _ = try f.addRet(gpa, bb0, &.{both});

        _ = try simplify_cfg.run(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var icmp_count: usize = 0;
        for (f.blocks.items[0].insts.items) |iid| {
            if (f.instConst(iid).op == .icmp) icmp_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), icmp_count);

        for (0..256) |b| {
            const want: u64 = if (b >= 'a' and b <= 'z') 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }
}

test "wave P2: simplify_cfg multi-constant or-chain -> 64-bit bitmask test" {
    const gpa = testing.allocator;

    // 1. Short-circuit CFG JSON number chars:
    //    `c == '-' || (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+'`
    //    6 sequential branches MUST fold into 1 `br_if` using 64-bit bitmask!
    {
        var f = Func.init("cfg_bitmask_json_num", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_ge0 = try f.addBlock(gpa);
        const bb_le9 = try f.addBlock(gpa);
        const bb_dot = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const bb_E = try f.addBlock(gpa);
        const bb_plus = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const c = try f.addBlockParam(gpa, bb0, .i8);
        const c_minus = try f.addIconst(gpa, bb0, .i8, '-');
        const eq_minus = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_minus } });
        _ = try f.addBrIf(gpa, bb0, eq_minus, bb_t, &.{}, bb_ge0, &.{});

        const c0 = try f.addIconst(gpa, bb_ge0, .i8, '0');
        const ge0 = try f.appendInst(gpa, bb_ge0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = c, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_ge0, ge0, bb_le9, &.{}, bb_dot, &.{});

        const c9 = try f.addIconst(gpa, bb_le9, .i8, '9');
        const le9 = try f.appendInst(gpa, bb_le9, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = c, .b = c9 } });
        _ = try f.addBrIf(gpa, bb_le9, le9, bb_t, &.{}, bb_dot, &.{});

        const c_dot = try f.addIconst(gpa, bb_dot, .i8, '.');
        const eq_dot = try f.appendInst(gpa, bb_dot, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_dot } });
        _ = try f.addBrIf(gpa, bb_dot, eq_dot, bb_t, &.{}, bb_e, &.{});

        const c_e = try f.addIconst(gpa, bb_e, .i8, 'e');
        const eq_e = try f.appendInst(gpa, bb_e, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_e } });
        _ = try f.addBrIf(gpa, bb_e, eq_e, bb_t, &.{}, bb_E, &.{});

        const c_E = try f.addIconst(gpa, bb_E, .i8, 'E');
        const eq_E = try f.appendInst(gpa, bb_E, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_E } });
        _ = try f.addBrIf(gpa, bb_E, eq_E, bb_t, &.{}, bb_plus, &.{});

        const c_plus = try f.addIconst(gpa, bb_plus, .i8, '+');
        const eq_plus = try f.appendInst(gpa, bb_plus, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_plus } });
        _ = try f.addBrIf(gpa, bb_plus, eq_plus, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        var has_shr = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op == .br_if) br_if_count += 1;
                if (inst.op == .shr_u) has_shr = true;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
        try testing.expect(has_shr);

        for (0..256) |b| {
            const want: u64 = if (b == '-' or (b >= '0' and b <= '9') or b == '.' or b == 'e' or b == 'E' or b == '+') 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }

    // 2. Value-level `.i1` `bit_or` chain for ASCII whitespace `' ' || '\t' || '\n' || '\r'`:
    {
        var f = Func.init("val_bitmask_ws", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i8);
        const c_sp = try f.addIconst(gpa, bb0, .i8, ' ');
        const c_tab = try f.addIconst(gpa, bb0, .i8, '\t');
        const c_nl = try f.addIconst(gpa, bb0, .i8, '\n');
        const c_cr = try f.addIconst(gpa, bb0, .i8, '\r');
        const e1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_sp } });
        const e2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_tab } });
        const e3 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_nl } });
        const e4 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_cr } });
        const o1 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = e1, .b = e2 } });
        const o2 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = o1, .b = e3 } });
        const o3 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = o2, .b = e4 } });
        _ = try f.addRet(gpa, bb0, &.{o3});

        _ = try simplify_cfg.run(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var has_shr = false;
        for (f.blocks.items[0].insts.items) |iid| {
            if (f.instConst(iid).op == .shr_u) has_shr = true;
        }
        try testing.expect(has_shr);

        for (0..256) |b| {
            const want: u64 = if (b == ' ' or b == '\t' or b == '\n' or b == '\r') 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }
}

test "wave P2: licm.rotateLoops rotates top-tested while loops into bottom-tested latches" {
    const gpa = testing.allocator;

    // 1. `while (data[i] < pivot) i += 1;` (Spot #5 quicksortU64 inner scan loop):
    //    Top-tested header with load + icmp + br_if must rotate so the loop has
    //    1 conditional backedge (`br_if -> body`) and 0 unconditional `jmp` inside the loop.
    {
        var f = Func.init("rotate_qsort_scan", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb_pre, .ptr);
        const pivot = try f.addBlockParam(gpa, bb_pre, .i64);
        const c0 = try f.addIconst(gpa, bb_pre, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_pre, .i64, 1);
        const c8 = try f.addIconst(gpa, bb_pre, .i64, 8);
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const off = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = p_i, .b = c8 } });
        const elem_ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const elem = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{
            .ptr = elem_ptr,
            .off = 0,
            .flags = .{ .align_log2 = 3 },
        } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = elem, .b = pivot } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_i});

        const i_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{i_next});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        // Verify loop shape: 0 unconditional `jmp` in the function, and 1 self-backedge `br_if`.
        var jmp_count: usize = 0;
        var self_br_if_count: usize = 0;
        for (f.blocks.items, 0..) |*blk, bi| {
            const bid = ir.BlockId.fromIndex(@intCast(bi));
            if (blk.terminator()) |tid| {
                const term = f.instConst(tid);
                if (term.op == .jmp) jmp_count += 1;
                if (term.op == .br_if) {
                    const br = f.getBrIf(term.data.br_if.payload);
                    if (br.then_bb == bid or br.else_bb == bid) self_br_if_count += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 0), jmp_count);
        try testing.expectEqual(@as(usize, 1), self_br_if_count);

        // Semantic equivalence via IR interpreter (0, 1, and 4 iterations).
        var arr = [_]u64{ 10, 20, 30, 40, 50, 100 };
        const base_addr = @intFromPtr(&arr[0]);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ base_addr, 5 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ base_addr, 15 }).ok);
        try testing.expectEqual(@as(u64, 4), evalSsaFunc(&f, &.{ base_addr, 45 }).ok);
    }

    // 2. Top-tested loop where header block param `i` escapes directly into `bb_exit` (no exit_args):
    //    `while (i < n) i += 1; return i;`
    {
        var f = Func.init("rotate_escaping_header_param", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb_pre, .i64);
        const c0 = try f.addIconst(gpa, bb_pre, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_pre, .i64, 1);
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const i_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{i_next});

        _ = try f.addRet(gpa, bb_exit, &.{p_i});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{1}).ok);
        try testing.expectEqual(@as(u64, 7), evalSsaFunc(&f, &.{7}).ok);
    }
}

test "wave P2 Neon R1: rotateLoops skips irreducible CFG and non-2-pred headers" {
    const gpa = testing.allocator;

    // Irreducible CFG: `bb0 -> bb_hdr` and `bb0 -> bb_alt`, where `bb_alt` and `bb_body`
    // both enter `bb_hdr` (creating a 2-entry irreducible cycle), so `bb_hdr` has 3 preds
    // (`bb0`, `bb_alt`, `bb_body`) and `cfg.is_irreducible == true`.
    // `rotateLoops` MUST skip it cleanly without detaching `bb_hdr` or breaking `verify`.
    var f = Func.init("rotate_irreducible_skip", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_pre = try f.addBlock(gpa);
    const bb_alt = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const flag = try f.addBlockParam(gpa, bb0, .i1);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    _ = try f.addBrIf(gpa, bb0, flag, bb_pre, &.{}, bb_alt, &.{});

    _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{c0});
    _ = try f.addJmp(gpa, bb_alt, bb_body, &.{});

    const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_i});

    // Irreducible second entry: `bb_alt -> bb_body -> bb_hdr(c1)` while `bb_hdr -> bb_body`.
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{c1});

    const res = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{res});

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    try testing.expect(cfg.is_irreducible);

    const rotated = try licm.rotateLoops(gpa, &f, &cfg);
    try testing.expectEqual(@as(u32, 0), rotated);
    try verify_mod.verify(gpa, &f);
}

test "wave P2 Neon R1: range/bitmask folding preserves local values forwarded in terminator edge args" {
    const gpa = testing.allocator;

    // 1. `foldRangeCheckBranches`: `bb1` defines local `v = add(c, 1)` and forwards `v` in `succ_args`
    //    to `bb_t(v)`. Must NOT detach `bb1` (leaving `v` with `block == .none`)!
    {
        var f = Func.init("range_fold_local_edge_arg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const c = try f.addBlockParam(gpa, bb0, .i8);
        const ca = try f.addIconst(gpa, bb0, .i8, 'a');
        const ge_a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = c, .b = ca } });
        _ = try f.addBrIf(gpa, bb0, ge_a, bb1, &.{}, bb_f, &.{});

        const cz = try f.addIconst(gpa, bb1, .i8, 'z');
        const le_z = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = c, .b = cz } });
        const v_local = try f.appendInst(gpa, bb1, .zext, .i64, .{ .un = .{ .a = c } });
        _ = try f.addBrIf(gpa, bb1, le_z, bb_t, &.{v_local}, bb_f, &.{});

        const tp = try f.addBlockParam(gpa, bb_t, .i64);
        _ = try f.addRet(gpa, bb_t, &.{tp});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 'm'), evalSsaFunc(&f, &.{'m'}).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{'A'}).ok);
    }

    // 2. `foldOrChainToBitmaskBranches`: last chain block `bb2` defines local `v_local` and forwards
    //    it in `false_args` to `bb_f(v_local)`. Must NOT detach `bb2`!
    {
        var f = Func.init("bitmask_fold_local_false_arg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const c = try f.addBlockParam(gpa, bb0, .i8);
        const k1 = try f.addIconst(gpa, bb0, .i8, 'a');
        const e1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k1 } });
        _ = try f.addBrIf(gpa, bb0, e1, bb_t, &.{}, bb1, &.{});

        const k2 = try f.addIconst(gpa, bb1, .i8, 'b');
        const e2 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k2 } });
        _ = try f.addBrIf(gpa, bb1, e2, bb_t, &.{}, bb2, &.{});

        const k3 = try f.addIconst(gpa, bb2, .i8, 'c');
        const e3 = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k3 } });
        const v_local = try f.appendInst(gpa, bb2, .zext, .i64, .{ .un = .{ .a = c } });
        _ = try f.addBrIf(gpa, bb2, e3, bb_t, &.{}, bb_f, &.{v_local});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 999);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const fp = try f.addBlockParam(gpa, bb_f, .i64);
        _ = try f.addRet(gpa, bb_f, &.{fp});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 999), evalSsaFunc(&f, &.{'b'}).ok);
        try testing.expectEqual(@as(u64, 'z'), evalSsaFunc(&f, &.{'z'}).ok);
    }
}

test "wave P2 Neon R1: 64-bit bitmask folding handles maxInt(u64) without overflow" {
    const gpa = testing.allocator;
    const umax = std.math.maxInt(u64);
    const vals_to_test = [_]u64{ 0, 1, umax - 3, umax - 2, umax - 1, umax };

    // 1. Short-circuit CFG `or`-chain on `.i64`: `x == umax-2 || x == umax-1 || x == umax`
    {
        var f = Func.init("cfg_bitmask_u64_max", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k1 = try f.addIconst(gpa, bb0, .i64, umax - 2);
        const e1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k1 } });
        _ = try f.addBrIf(gpa, bb0, e1, bb_t, &.{}, bb1, &.{});

        const k2 = try f.addIconst(gpa, bb1, .i64, umax - 1);
        const e2 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k2 } });
        _ = try f.addBrIf(gpa, bb1, e2, bb_t, &.{}, bb2, &.{});

        const k3 = try f.addIconst(gpa, bb2, .i64, umax);
        const e3 = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k3 } });
        _ = try f.addBrIf(gpa, bb2, e3, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        for (vals_to_test) |v| {
            const want: u64 = if (v >= umax - 2) 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{v}).ok);
        }
    }

    // 2. Value-level `.i1` `bit_or` chain on `.i64`: `x == umax-2 | x == umax-1 | x == umax`
    {
        var f = Func.init("val_bitmask_u64_max", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k1 = try f.addIconst(gpa, bb0, .i64, umax - 2);
        const k2 = try f.addIconst(gpa, bb0, .i64, umax - 1);
        const k3 = try f.addIconst(gpa, bb0, .i64, umax);
        const e1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k1 } });
        const e2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k2 } });
        const e3 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k3 } });
        const o1 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = e1, .b = e2 } });
        const o2 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = o1, .b = e3 } });
        _ = try f.addRet(gpa, bb0, &.{o2});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        for (vals_to_test) |v| {
            const want: u64 = if (v >= umax - 2) 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{v}).ok);
        }
    }
}

test "wave P3: licm.unrollCountedLoops unrolls cyclic shift-register and non-cyclic counted loops" {
    const gpa = testing.allocator;

    // 1. 4-variable cyclic shift-register loop (N = 16, K = 4):
    //    `d' = c; c' = b; b' = a; a' = (a +% d) ^ i; i' = i + 1; while (i' < 16)`
    //    Must pick U = 4 and preserve exact semantics.
    {
        var f = Func.init("unroll_cyclic_4", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const a0 = try f.addBlockParam(gpa, bb0, .i32);
        const b0 = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addBlockParam(gpa, bb0, .i32);
        const d0 = try f.addBlockParam(gpa, bb0, .i32);
        const iv0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ iv0, a0, b0, c0, d0 });

        const p_i = try f.addBlockParam(gpa, bb_loop, .i32);
        const p_a = try f.addBlockParam(gpa, bb_loop, .i32);
        const p_b = try f.addBlockParam(gpa, bb_loop, .i32);
        const p_c = try f.addBlockParam(gpa, bb_loop, .i32);
        const p_d = try f.addBlockParam(gpa, bb_loop, .i32);

        const sum_ad = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = p_a, .b = p_d } });
        const next_a = try f.appendInst(gpa, bb_loop, .bit_xor, .i32, .{ .bin = .{ .a = sum_ad, .b = p_i } });
        const next_i = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = c16 } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ next_i, next_a, p_a, p_b, p_c }, bb_exit, &.{next_a});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        const before_val = evalSsaFunc(&f, &.{ 1, 2, 3, 4 }).ok;
        const orig_insts = f.blockConst(bb_loop).insts.items.len;

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), unrolled);
        try verify_mod.verify(gpa, &f);

        // Body was cloned 4x so inst count grew substantially.
        try testing.expect(f.blockConst(bb_loop).insts.items.len >= orig_insts * 3);
        const after_val = evalSsaFunc(&f, &.{ 1, 2, 3, 4 }).ok;
        try testing.expectEqual(before_val, after_val);
    }

    // 2. Non-cyclic counted loop with stack-array recurrence `w[i] = w[i-2] + 1` (i = 2..18, N = 16):
    //    After `unrollCountedLoops` (U = 4) + `gvn.run`, local store-to-load forwarding must
    //    forward `w[i]` (iter 0) -> `w[(i+2)-2]` (iter 2) and `w[i+1]` (iter 1) -> `w[(i+3)-2]` (iter 3),
    //    cutting the 4 loads in the unrolled body down to 2!
    {
        var f = Func.init("unroll_stl_forward", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const slot = try f.addSlot(gpa, .{ .size = 18 * 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const v0 = try f.addBlockParam(gpa, bb0, .i32);
        const v1 = try f.addBlockParam(gpa, bb0, .i32);
        const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = v0, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = v1, .off = 4, .flags = MemFlags.fromAlign(4) } });

        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        const c18 = try f.addIconst(gpa, bb0, .i64, 18);
        const sh2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{c2});

        const p_i = try f.addBlockParam(gpa, bb_loop, .i64);
        const im2 = try f.appendInst(gpa, bb_loop, .sub, .i64, .{ .bin = .{ .a = p_i, .b = c2 } });
        const off_r = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = im2, .b = sh2 } });
        const ptr_r = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off_r } });
        const ld = try f.appendInst(gpa, bb_loop, .load, .i32, .{ .load = .{ .ptr = ptr_r, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const val = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = ld, .b = c1_32 } });
        const off_w = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = p_i, .b = sh2 } });
        const ptr_w = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off_w } });
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = ptr_w, .val = val, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const next_i = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1_64 } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = c18 } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{next_i}, bb_exit, &.{val});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), unrolled);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // 4 iterations unrolled -> iter 2 and iter 3 loads must be forwarded from iter 0 and iter 1 stores!
        var loop_loads: usize = 0;
        for (f.blockConst(bb_loop).insts.items) |iid| {
            if (f.instConst(iid).op == .load) loop_loads += 1;
        }
        try testing.expectEqual(@as(usize, 2), loop_loads);
    }
}

test "wave P3: gvn.run distributive factoring (a & b) ^ (a & c) -> a & (b ^ c)" {
    const gpa = testing.allocator;
    var f = Func.init("distributive_xor_and", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);

    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i32);
    const b = try f.addBlockParam(gpa, bb0, .i32);
    const c = try f.addBlockParam(gpa, bb0, .i32);
    // SHA-256 maj = ((a & b) ^ (a & c)) ^ (b & c)
    const ab = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = a, .b = b } });
    const ac = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = c, .b = a } }); // swapped operand order
    const bc = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = b, .b = c } });
    const x1 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = ab, .b = ac } });
    const maj = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = x1, .b = bc } });
    _ = try f.addRet(gpa, bb0, &.{maj});

    const before_val = evalSsaFunc(&f, &.{ 0x12345678, 0x9abcdef0, 0x0fedcba9 }).ok;
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    // Must fold `(a & b) ^ (c & a)` into `a & (b ^ c)` -> total `bit_and` count drops from 3 to 2!
    var and_count: usize = 0;
    for (f.blockConst(bb0).insts.items) |iid| {
        if (f.instConst(iid).op == .bit_and) and_count += 1;
    }
    try testing.expectEqual(@as(usize, 2), and_count);
    try testing.expectEqual(before_val, evalSsaFunc(&f, &.{ 0x12345678, 0x9abcdef0, 0x0fedcba9 }).ok);
}

test "wave P3: gvn.run recognizes 4-byte big-endian load idiom as bswap(load32)" {
    const gpa = testing.allocator;

    // 1. Clean 4-byte BE load -> must fold to `bswap(load32(p))` and remove dead byte loads.
    {
        var f = Func.init("be_load32_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const s24 = try f.addIconst(gpa, bb0, .i32, 24);
        const s16 = try f.addIconst(gpa, bb0, .i32, 16);
        const s8 = try f.addIconst(gpa, bb0, .i32, 8);

        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = s24 } });

        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c1 } });
        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = s16 } });

        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c2 } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p2, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = s8 } });

        const p3 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c3 } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p3, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });

        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh0, .b = sh1 } });
        const o012 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = sh2 } });
        const o0123 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o012, .b = z3 } });
        _ = try f.addRet(gpa, bb0, &.{o0123});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var bswap_count: usize = 0;
        var load32_count: usize = 0;
        var load8_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .bswap and inst.ty == .i32) bswap_count += 1;
            if (inst.op == .load and inst.ty == .i32) load32_count += 1;
            if (inst.op == .load and inst.ty == .i8) load8_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), bswap_count);
        try testing.expectEqual(@as(usize, 1), load32_count);
        try testing.expectEqual(@as(usize, 0), load8_count);
    }

    // 2. Intervening store between byte 0 and byte 3 MUST inhibit folding!
    {
        var f = Func.init("be_load32_inhibited", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const zbyte = try f.addIconst(gpa, bb0, .i8, 0);
        const s24 = try f.addIconst(gpa, bb0, .i32, 24);
        const s16 = try f.addIconst(gpa, bb0, .i32, 16);
        const s8 = try f.addIconst(gpa, bb0, .i32, 8);

        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = s24 } });

        // Intervening potentially-aliasing store!
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = zbyte, .off = 0, .flags = MemFlags.fromAlign(1) } });

        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = MemFlags.fromAlign(1) } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = s16 } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = MemFlags.fromAlign(1) } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = s8 } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 3, .flags = MemFlags.fromAlign(1) } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });

        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh0, .b = sh1 } });
        const o012 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = sh2 } });
        const o0123 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o012, .b = z3 } });
        _ = try f.addRet(gpa, bb0, &.{o0123});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var bswap_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .bswap) bswap_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), bswap_count);
    }
}

test "wave P3: licm.rotateLoops handles multi-latch loops and br_if preheaders" {
    const gpa = testing.allocator;

    // 1. Multi-latch loop (3 latches ending in `jmp hdr`, like `scanJsonFnv1a` string loop):
    //    hdr(i, acc): if (i < n) goto body else goto exit(acc)
    //    body: if ((i & 1) == 0) goto latch_even else goto latch_odd_check
    //    latch_odd_check: if ((i & 3) == 1) goto latch_odd1 else goto latch_odd3
    //    All 3 latches jump back to `hdr` with different `(next_i, next_acc)`.
    {
        var f = Func.init("rotate_multi_latch_3", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_l0 = try f.addBlock(gpa);
        const bb_odd = try f.addBlock(gpa);
        const bb_l1 = try f.addBlock(gpa);
        const bb_l2 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const c10 = try f.addIconst(gpa, bb0, .i64, 10);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const p_acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_acc});

        const low1 = try f.appendInst(gpa, bb_body, .bit_and, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const is_even = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = low1, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_body, is_even, bb_l0, &.{}, bb_odd, &.{});

        // Latch 0 (even)
        const l0_i = try f.appendInst(gpa, bb_l0, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const l0_acc = try f.appendInst(gpa, bb_l0, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c1 } });
        _ = try f.addJmp(gpa, bb_l0, bb_hdr, &.{ l0_i, l0_acc });

        const low3 = try f.appendInst(gpa, bb_odd, .bit_and, .i64, .{ .bin = .{ .a = p_i, .b = c3 } });
        const is_1 = try f.appendInst(gpa, bb_odd, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = low3, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_odd, is_1, bb_l1, &.{}, bb_l2, &.{});

        // Latch 1 (i % 4 == 1)
        const l1_i = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = p_i, .b = c2 } });
        const l1_acc = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c10 } });
        _ = try f.addJmp(gpa, bb_l1, bb_hdr, &.{ l1_i, l1_acc });

        // Latch 2 (i % 4 == 3)
        const l2_i = try f.appendInst(gpa, bb_l2, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const l2_acc = try f.appendInst(gpa, bb_l2, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c3 } });
        _ = try f.addJmp(gpa, bb_l2, bb_hdr, &.{ l2_i, l2_acc });

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        const before_0 = evalSsaFunc(&f, &.{0}).ok;
        const before_11 = evalSsaFunc(&f, &.{11}).ok;

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);

        // Original header must be detached; all 3 latches must now end in `br_if`!
        try testing.expectEqual(@as(usize, 0), f.blockConst(bb_hdr).insts.items.len);
        try testing.expectEqual(ir.Opcode.br_if, f.instConst(f.blockConst(bb_l0).terminator().?).op);
        try testing.expectEqual(ir.Opcode.br_if, f.instConst(f.blockConst(bb_l1).terminator().?).op);
        try testing.expectEqual(ir.Opcode.br_if, f.instConst(f.blockConst(bb_l2).terminator().?).op);

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(before_0, evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(before_11, evalSsaFunc(&f, &.{11}).ok);
    }

    // 2. Single-latch loop entered via `br_if` preheader (`bb0: br_if(flag, hdr, done)`):
    {
        var f = Func.init("rotate_br_if_preheader", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addBrIf(gpa, bb0, flag, bb_hdr, &.{c0}, bb_exit, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_i});

        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{next_i});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0, 5 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 1, 0 }).ok);
        try testing.expectEqual(@as(u64, 5), evalSsaFunc(&f, &.{ 1, 5 }).ok);
    }
}

test "wave P3: gvn bswap32 on scaled+offset addresses and rotateLoops on br_if latches" {
    const gpa = testing.allocator;

    // 1. `block[i * 4 + 0..3]` using `ptr_add(p, add(shl(i, 2), k))` must fold to `bswap(load32)`.
    {
        var f = Func.init("be_load32_scaled_off", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const i = try f.addBlockParam(gpa, bb0, .i64);
        const sh2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const s24 = try f.addIconst(gpa, bb0, .i32, 24);
        const s16 = try f.addIconst(gpa, bb0, .i32, 16);
        const s8 = try f.addIconst(gpa, bb0, .i32, 8);

        const off0 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = i, .b = sh2 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off0 } });
        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p0, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = s24 } });

        const off1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = off0, .b = c1 } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off1 } });
        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = s16 } });

        const off2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = off0, .b = c2 } });
        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off2 } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p2, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const sh2_v = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = s8 } });

        const off3 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = off0, .b = c3 } });
        const p3 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off3 } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p3, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });

        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh0, .b = sh1 } });
        const o012 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = sh2_v } });
        const o0123 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o012, .b = z3 } });
        _ = try f.addRet(gpa, bb0, &.{o0123});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var bswap_count: usize = 0;
        var load8_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .bswap) bswap_count += 1;
            if (inst.op == .load and inst.ty == .i8) load8_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), bswap_count);
        try testing.expectEqual(@as(usize, 0), load8_count);
    }

    // 2. Multi-latch loop where one latch ends in `br_if(..., hdr)` (like `scanJsonFnv1a` escape-eof):
    {
        var f = Func.init("rotate_br_if_latch", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_esc = try f.addBlock(gpa);
        const bb_esc_in = try f.addBlock(gpa);
        const bb_norm = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const p_acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_acc});

        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const low1 = try f.appendInst(gpa, bb_body, .bit_and, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const is_esc = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = low1, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_body, is_esc, bb_esc, &.{}, bb_norm, &.{});

        // `bb_esc` ends in `br_if(next_i < n, bb_esc_in, bb_hdr(next_i, p_acc))` — a `br_if` latch!
        const has_more = try f.appendInst(gpa, bb_esc, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_esc, has_more, bb_esc_in, &.{}, bb_hdr, &.{ next_i, p_acc });

        const esc_i = try f.appendInst(gpa, bb_esc_in, .add, .i64, .{ .bin = .{ .a = next_i, .b = c1 } });
        const esc_acc = try f.appendInst(gpa, bb_esc_in, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c7 } });
        _ = try f.addJmp(gpa, bb_esc_in, bb_hdr, &.{ esc_i, esc_acc });

        const norm_acc = try f.appendInst(gpa, bb_norm, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c2 } });
        _ = try f.addJmp(gpa, bb_norm, bb_hdr, &.{ next_i, norm_acc });

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        const before_5 = evalSsaFunc(&f, &.{5}).ok;
        const before_6 = evalSsaFunc(&f, &.{6}).ok;

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(before_5, evalSsaFunc(&f, &.{5}).ok);
        try testing.expectEqual(before_6, evalSsaFunc(&f, &.{6}).ok);
    }
}

test "wave P3 Neon R1: nested rotateLoops recomputes CFG per loop, 32-bit ptr wraparound aliasing, and volatile vload_ext barrier" {
    const gpa = testing.allocator;

    // Finding 1: Nested outer + inner loops where outer has a `br_if` latch that creates a
    // `split_bb` referencing an inner-loop value; `rotateLoops` must recompute `Cfg` after
    // each rotated loop so `cfg.rpo` never misses `split_bb`.
    {
        var f = Func.init("rotate_nested_br_if_latch", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_ohdr = try f.addBlock(gpa);
        const bb_obody = try f.addBlock(gpa);
        const bb_ihdr = try f.addBlock(gpa);
        const bb_ibody = try f.addBlock(gpa);
        const bb_iexit = try f.addBlock(gpa);
        const bb_oalt = try f.addBlock(gpa);
        const bb_oexit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_ohdr, &.{ c0, c0 });

        // Outer header
        const oi = try f.addBlockParam(gpa, bb_ohdr, .i64);
        const oacc = try f.addBlockParam(gpa, bb_ohdr, .i64);
        const ocond = try f.appendInst(gpa, bb_ohdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = oi, .b = n } });
        _ = try f.addBrIf(gpa, bb_ohdr, ocond, bb_obody, &.{}, bb_oexit, &.{oacc});

        // Outer body enters inner loop
        _ = try f.addJmp(gpa, bb_obody, bb_ihdr, &.{ c0, oacc });

        // Inner header
        const ii = try f.addBlockParam(gpa, bb_ihdr, .i64);
        const iacc = try f.addBlockParam(gpa, bb_ihdr, .i64);
        const icond = try f.appendInst(gpa, bb_ihdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ii, .b = c2 } });
        _ = try f.addBrIf(gpa, bb_ihdr, icond, bb_ibody, &.{}, bb_iexit, &.{});

        // Inner body
        const ii_next = try f.appendInst(gpa, bb_ibody, .add, .i64, .{ .bin = .{ .a = ii, .b = c1 } });
        const iacc_next = try f.appendInst(gpa, bb_ibody, .add, .i64, .{ .bin = .{ .a = iacc, .b = c1 } });
        _ = try f.addJmp(gpa, bb_ibody, bb_ihdr, &.{ ii_next, iacc_next });

        // Inner exit uses `iacc` (defined in `bb_ihdr`!) directly in a `br_if` backedge to `bb_ohdr`!
        const oi_next = try f.appendInst(gpa, bb_iexit, .add, .i64, .{ .bin = .{ .a = oi, .b = c1 } });
        const low1 = try f.appendInst(gpa, bb_iexit, .bit_and, .i64, .{ .bin = .{ .a = oi, .b = c1 } });
        const is_even = try f.appendInst(gpa, bb_iexit, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = low1, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_iexit, is_even, bb_ohdr, &.{ oi_next, iacc }, bb_oalt, &.{});

        const oalt_acc = try f.appendInst(gpa, bb_oalt, .add, .i64, .{ .bin = .{ .a = iacc, .b = c2 } });
        _ = try f.addJmp(gpa, bb_oalt, bb_ohdr, &.{ oi_next, oalt_acc });

        const ores = try f.addBlockParam(gpa, bb_oexit, .i64);
        _ = try f.addRet(gpa, bb_oexit, &.{ores});

        const before_3 = evalSsaFunc(&f, &.{3}).ok;
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 2), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(before_3, evalSsaFunc(&f, &.{3}).ok);
    }

    // Finding 4: On 32-bit targets (`ptr_bits = 32`), `add(.i32, i, 0xffff_ffff)` and
    // `sub(.i32, i, 1)` are identical mod 2^32 (aliasing!). Storing to `p2` between two loads
    // from `p1` MUST NOT treat them as disjoint or forward the stale first load!
    {
        var f = Func.init("gvn_ptr32_wrap_alias", .{ .ptr_bits = 32, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const i = try f.addBlockParam(gpa, bb0, .i32);
        const val = try f.addBlockParam(gpa, bb0, .i32);
        const c_max32 = try f.addIconst(gpa, bb0, .i32, 0xffff_ffff);
        const c_1 = try f.addIconst(gpa, bb0, .i32, 1);

        const idx1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = i, .b = c_max32 } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = idx1 } });
        const ld1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(4) } });

        const idx2 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = i, .b = c_1 } });
        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = idx2 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p2, .val = val, .off = 0, .flags = MemFlags.fromAlign(4) } });

        const ld2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `ld2` MUST NOT be forwarded to `ld1` (which would leave `sum = add(ld1, ld1)`)!
        const sum_inst = f.instConst(sum);
        try testing.expect(sum_inst.data.bin.a != sum_inst.data.bin.b or sum_inst.data.bin.a != ld1);
    }

    // Finding 5: Volatile `.vload_ext` acts as a memory barrier that must inhibit BOTH
    // intra-block store-to-load forwarding AND `tryFoldBeLoad32` coalescing across it!
    {
        var f = Func.init("gvn_volatile_vload_ext_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const v_in = try f.addBlockParam(gpa, bb0, .i32);
        const s24 = try f.addIconst(gpa, bb0, .i32, 24);
        const s16 = try f.addIconst(gpa, bb0, .i32, 16);
        const s8 = try f.addIconst(gpa, bb0, .i32, 8);

        // Store `v_in` to `p`, load byte 0, then execute volatile `.vload_ext`, then load `p` and bytes 1..3.
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v_in, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = s24 } });

        var vflags = MemFlags.fromAlign(1);
        vflags.is_volatile = true;
        _ = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
            .ptr = q,
            .off = 0,
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = vflags,
        } });

        // This load from `p` MUST NOT be forwarded to `v_in` across volatile `vload_ext`!
        const ld_after = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });

        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = MemFlags.fromAlign(1) } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = s16 } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = MemFlags.fromAlign(1) } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = s8 } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 3, .flags = MemFlags.fromAlign(1) } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });

        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh0, .b = sh1 } });
        const o012 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = sh2 } });
        const o0123 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o012, .b = z3 } });
        const ret_v = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld_after, .b = o0123 } });
        _ = try f.addRet(gpa, bb0, &.{ret_v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var has_ld_after = false;
        var bswap_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (iid == ld_after) has_ld_after = true;
            if (f.instConst(iid).op == .bswap) bswap_count += 1;
        }
        try testing.expect(has_ld_after);
        try testing.expectEqual(@as(usize, 0), bswap_count);
    }
}

test "wave P3 Neon R2: rotateLoops terminates in 1 round on 2-exit loops and 32-bit isProvenDisjoint handles i32 end wrap" {
    const gpa = testing.allocator;

    // Finding 1: 2-exit loop (`while (i < n) { if (i == target) break; i += 1; }`).
    // After 1 rotation, all latches are `.br_if`; `rotateLoops` MUST stop at 1 rotation
    // (NOT ping-pong 64 rounds creating 128 split blocks!).
    {
        var f = Func.init("rotate_2exit_no_pingpong", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const target = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_i});

        const eq_t = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_i, .b = target } });
        _ = try f.addBrIf(gpa, bb_body, eq_t, bb_exit, &.{p_i}, bb_latch, &.{});

        const next_i = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{next_i});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(f.blocks.items.len <= 8);
        try testing.expectEqual(@as(u64, 4), evalSsaFunc(&f, &.{ 10, 4 }).ok);
        try testing.expectEqual(@as(u64, 10), evalSsaFunc(&f, &.{ 10, 99 }).ok);
    }

    // Finding 2: On 32-bit targets (`ptr_bits = 32`), `p + 0x7fff_fffe` (size 4, wraps to
    // `0x8000_0002`) overlaps `p + 0x8000_0000` (signed `-0x8000_0000`, size 4).
    // `CanonAddr.isProvenDisjoint` MUST NOT treat them as disjoint or forward stale `ld1`!
    {
        var f = Func.init("gvn_ptr32_end_wrap_overlap", .{ .ptr_bits = 32, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i32);
        const off_a = try f.addIconst(gpa, bb0, .i32, 0x7fff_fffe);
        const off_b = try f.addIconst(gpa, bb0, .i32, 0x8000_0000);

        const pa = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off_a } });
        const pb = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off_b } });

        const ld1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pb, .val = val, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const ld2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        const sum_inst = f.instConst(sum);
        try testing.expect(sum_inst.data.bin.a != sum_inst.data.bin.b);
    }
}

test "zest-hlo: vec_loop speculative stride-1 fast-arm vectorization (UTF-8 ASCII fast-path, bit-exact eval + AArch64 NEON)" {
    const gpa = testing.allocator;

    const buildUtf8Like = struct {
        fn build(alloc: std.mem.Allocator, volatile_load: bool) !Func {
            var f = Func.init("utf8_fast_arm_test", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const bb1 = try f.addBlock(alloc);
            const bb2 = try f.addBlock(alloc);
            const bb3 = try f.addBlock(alloc);
            const bb4 = try f.addBlock(alloc);
            const bb5 = try f.addBlock(alloc);
            const bb6 = try f.addBlock(alloc);
            const bb7 = try f.addBlock(alloc);
            const bb_err = try f.addBlock(alloc);

            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const len = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const c128 = try f.addIconst(alloc, bb0, .i8, 128);
            const c194 = try f.addIconst(alloc, bb0, .i8, 0xC2);
            const c192 = try f.addIconst(alloc, bb0, .i8, 0xC0);
            const has_any = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = len, .b = c0 } });
            _ = try f.addBrIf(alloc, bb0, has_any, bb2, &.{ c0, c0 }, bb1, &.{c0});

            const res = try f.addBlockParam(alloc, bb1, .i64);
            _ = try f.addRet(alloc, bb1, &.{res});

            const i = try f.addBlockParam(alloc, bb2, .i64);
            const cp = try f.addBlockParam(alloc, bb2, .i64);
            const p = try f.appendInst(alloc, bb2, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = i } });
            var mf = ir.MemFlags.fromAlign(1);
            mf.is_volatile = volatile_load;
            const b0 = try f.appendInst(alloc, bb2, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = mf } });
            const is_ascii = try f.appendInst(alloc, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b0, .b = c128 } });
            _ = try f.addBrIf(alloc, bb2, is_ascii, bb3, &.{}, bb4, &.{});

            const i_next1 = try f.appendInst(alloc, bb3, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const cp_next1 = try f.appendInst(alloc, bb3, .add, .i64, .{ .bin = .{ .a = cp, .b = c1 } });
            const more1 = try f.appendInst(alloc, bb3, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next1, .b = len } });
            _ = try f.addBrIf(alloc, bb3, more1, bb2, &.{ i_next1, cp_next1 }, bb1, &.{cp_next1});

            const bad_lead = try f.appendInst(alloc, bb4, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b0, .b = c194 } });
            _ = try f.addBrIf(alloc, bb4, bad_lead, bb_err, &.{}, bb5, &.{});

            const i_p1 = try f.appendInst(alloc, bb5, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const oob = try f.appendInst(alloc, bb5, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = i_p1, .b = len } });
            _ = try f.addBrIf(alloc, bb5, oob, bb_err, &.{}, bb6, &.{});

            const p1 = try f.appendInst(alloc, bb6, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = i_p1 } });
            const b1 = try f.appendInst(alloc, bb6, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const masked = try f.appendInst(alloc, bb6, .bit_and, .i8, .{ .bin = .{ .a = b1, .b = c192 } });
            const bad_cont = try f.appendInst(alloc, bb6, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = c128 } });
            _ = try f.addBrIf(alloc, bb6, bad_cont, bb_err, &.{}, bb7, &.{});

            const i_next2 = try f.appendInst(alloc, bb7, .add, .i64, .{ .bin = .{ .a = i, .b = c2 } });
            const cp_next2 = try f.appendInst(alloc, bb7, .add, .i64, .{ .bin = .{ .a = cp, .b = c1 } });
            const more2 = try f.appendInst(alloc, bb7, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next2, .b = len } });
            _ = try f.addBrIf(alloc, bb7, more2, bb2, &.{ i_next2, cp_next2 }, bb1, &.{cp_next2});

            _ = try f.addRet(alloc, bb_err, &.{c0});

            f.param_slice_len[0] = 1; // models `data: []const u8`
            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    // 1. Positive: vectorizes for v128 (NEON) and v256 (AVX2), bit-exact across edge cases.
    const vec_widths = [_]u8{ 16, 32 };
    for (vec_widths) |vw| {
        var orig = try buildUtf8Like(gpa, false);
        defer orig.deinit(gpa);
        var opt = try buildUtf8Like(gpa, false);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{
            .vec_bytes = vw,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expect(st.loops_vectorized >= 1);
        try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
        try verify_mod.verify(gpa, &opt);

        const samples = [_][]const u8{
            "",
            "A",
            "0123456789abcde",
            "0123456789abcdef",
            "0123456789abcdefX",
            "The quick brown fox jumps over the lazy dog. Caf\xc3\xa9 na\xc3\xafve r\xc3\xa9sum\xc3\xa9!",
            "\xc3\xa9\xc3\xaf\xc3\xa9\xc3\xaf",
            "The quick brown fox jumps over the lazy dog.\x80bad",
            "\xff",
        };
        var mem_buf: [256]u8 = @splat(0);
        for (samples) |s| {
            @memset(&mem_buf, 0xaa);
            @memcpy(mem_buf[0..s.len], s);
            const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, s.len });
            const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, s.len });
            try testing.expectEqual(r_orig, r_opt);
        }

        if (vw == 16) {
            var cfg_post = try Cfg.compute(gpa, &opt);
            defer cfg_post.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &opt, &cfg_post, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 2. Negative: volatile byte load MUST NOT vectorize.
    {
        var vol = try buildUtf8Like(gpa, true);
        defer vol.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &vol);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &vol, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }
}

test "zest-hlo: vec_loop speculative stride-1 fast-arm predicates, top-tested form, and safety guards" {
    const gpa = testing.allocator;

    const ScannerOpts = struct {
        top_tested: bool = false,
        cond: ir.ICmpCond = .ult,
        thresh: u8 = 0x80,
        commuted: bool = false,
        invert_branch: bool = false,
        store_in_fast_arm: bool = false,
        non_const_step: bool = false,
        non_const_thresh: bool = false,
        pass_param_before_on_exit: bool = false,
        direct_exit_use_in_top_tested: bool = false,
        hoisted_back_arg_exit: bool = false,
        local_const_limit: ?u64 = null,
        min_capped_limit: ?u64 = null,
        raw_ptr_unbounded: bool = false,
        narrow_acc_step: ?u8 = null,
        extra_load_before_byte: bool = false,
        early_ret_slow: bool = false,
    };

    const buildScanner = struct {
        fn build(alloc: std.mem.Allocator, opts: ScannerOpts) !Func {
            var f = Func.init("fast_arm_scanner_test", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = if (opts.top_tested) try f.addBlock(alloc) else bb_hdr;
            const bb_fast = try f.addBlock(alloc);
            const bb_slow = try f.addBlock(alloc);

            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const len = try f.addBlockParam(alloc, bb0, .i64);
            if (!opts.raw_ptr_unbounded) {
                f.param_slice_len[0] = 1; // models `data: []const u8`
            }
            const dyn_step = if (opts.non_const_step) try f.addBlockParam(alloc, bb0, .i64) else ir.InstId.none;
            const dyn_thresh = if (opts.non_const_thresh) try f.addBlockParam(alloc, bb0, .i8) else ir.InstId.none;
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const acc_ty: ir.ScalarType = if (opts.narrow_acc_step != null) .i8 else .i64;
            const acc_init = try f.addIconst(alloc, bb0, acc_ty, 0);
            const c_step = if (opts.narrow_acc_step) |ns|
                try f.addIconst(alloc, bb0, .i8, ns)
            else if (opts.non_const_step)
                dyn_step
            else
                c1;
            const c_thresh = if (opts.non_const_thresh)
                dyn_thresh
            else
                try f.addIconst(alloc, bb0, .i8, opts.thresh);

            const capped_limit: ir.InstId = if (opts.min_capped_limit) |cap| blk: {
                const c_cap = try f.addIconst(alloc, bb0, .i64, cap);
                const lt = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = len, .b = c_cap } });
                break :blk try f.appendInst(alloc, bb0, .select, .i64, .{ .select = .{ .cond = lt, .t = len, .f = c_cap } });
            } else len;

            if (opts.top_tested) {
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, acc_init });
            } else {
                const eff_len = if (opts.local_const_limit) |lm| try f.addIconst(alloc, bb0, .i64, lm) else capped_limit;
                const has_any = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = eff_len, .b = c0 } });
                _ = try f.addBrIf(alloc, bb0, has_any, bb_hdr, &.{ c0, acc_init }, bb_exit, &.{acc_init});
            }

            const i = try f.addBlockParam(alloc, bb_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_hdr, acc_ty);
            if (opts.direct_exit_use_in_top_tested) {
                const rv = if (acc_ty == .i8)
                    try f.appendInst(alloc, bb_exit, .zext, .i64, .{ .un = .{ .a = acc } })
                else
                    acc;
                _ = try f.addRet(alloc, bb_exit, &.{rv});
            } else {
                const res = try f.addBlockParam(alloc, bb_exit, acc_ty);
                const rv = if (acc_ty == .i8)
                    try f.appendInst(alloc, bb_exit, .zext, .i64, .{ .un = .{ .a = res } })
                else
                    res;
                _ = try f.addRet(alloc, bb_exit, &.{rv});
            }

            const hoisted_acc_next = if (opts.hoisted_back_arg_exit)
                try f.appendInst(alloc, bb_hdr, .add, acc_ty, .{ .bin = .{ .a = acc, .b = c_step } })
            else
                ir.InstId.none;

            const hdr_limit = if (opts.local_const_limit) |lm|
                try f.addIconst(alloc, bb_hdr, .i64, lm)
            else
                capped_limit;
            if (opts.top_tested) {
                const more = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = hdr_limit } });
                if (opts.direct_exit_use_in_top_tested) {
                    _ = try f.addBrIf(alloc, bb_hdr, more, bb_body, &.{}, bb_exit, &.{});
                } else {
                    const exit_arg = if (opts.hoisted_back_arg_exit) hoisted_acc_next else acc;
                    _ = try f.addBrIf(alloc, bb_hdr, more, bb_body, &.{}, bb_exit, &.{exit_arg});
                }
            }

            if (opts.extra_load_before_byte) {
                _ = try f.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = base, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            }
            const p = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = i } });
            const b = try f.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const cmp_a = if (opts.commuted) c_thresh else b;
            const cmp_b = if (opts.commuted) b else c_thresh;
            const raw_cond = try f.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = opts.cond, .a = cmp_a, .b = cmp_b } });
            if (opts.invert_branch) {
                _ = try f.addBrIf(alloc, bb_body, raw_cond, bb_slow, &.{}, bb_fast, &.{});
            } else {
                _ = try f.addBrIf(alloc, bb_body, raw_cond, bb_fast, &.{}, bb_slow, &.{});
            }

            if (opts.store_in_fast_arm) {
                _ = try f.appendInst(alloc, bb_fast, .store, .void, .{
                    .store = .{ .ptr = base, .val = b, .off = 0, .flags = ir.MemFlags.fromAlign(1) },
                });
            }
            const i_next1 = try f.appendInst(alloc, bb_fast, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const acc_next1 = if (opts.hoisted_back_arg_exit)
                hoisted_acc_next
            else
                try f.appendInst(alloc, bb_fast, .add, acc_ty, .{ .bin = .{ .a = acc, .b = c_step } });
            if (opts.top_tested) {
                _ = try f.addJmp(alloc, bb_fast, bb_hdr, &.{ i_next1, acc_next1 });
            } else {
                const fast_limit = if (opts.local_const_limit) |lm|
                    try f.addIconst(alloc, bb_fast, .i64, lm)
                else
                    capped_limit;
                const more1 = try f.appendInst(alloc, bb_fast, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next1, .b = fast_limit } });
                const exit_val = if (opts.pass_param_before_on_exit) acc else acc_next1;
                _ = try f.addBrIf(alloc, bb_fast, more1, bb_hdr, &.{ i_next1, acc_next1 }, bb_exit, &.{exit_val});
            }

            // Slow arm: either early-return current `acc` (for `limit == maxInt(u64)` testing)
            // or skip 2 bytes and add 3 (1 for narrow `i8`) so slow vs fast paths differ.
            if (opts.early_ret_slow) {
                _ = try f.addRet(alloc, bb_slow, &.{acc});
            } else {
                const i_next2 = try f.appendInst(alloc, bb_slow, .add, .i64, .{ .bin = .{ .a = i, .b = c2 } });
                const slow_step = if (acc_ty == .i8)
                    try f.addIconst(alloc, bb_slow, .i8, 1)
                else
                    try f.addIconst(alloc, bb_slow, .i64, 3);
                const acc_next2 = try f.appendInst(alloc, bb_slow, .add, acc_ty, .{ .bin = .{ .a = acc, .b = slow_step } });
                if (opts.top_tested) {
                    _ = try f.addJmp(alloc, bb_slow, bb_hdr, &.{ i_next2, acc_next2 });
                } else {
                    const slow_limit = if (opts.local_const_limit) |lm|
                        try f.addIconst(alloc, bb_slow, .i64, lm)
                    else
                        capped_limit;
                    const more2 = try f.appendInst(alloc, bb_slow, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next2, .b = slow_limit } });
                    const exit_val = if (opts.pass_param_before_on_exit) acc else acc_next2;
                    _ = try f.addBrIf(alloc, bb_slow, more2, bb_hdr, &.{ i_next2, acc_next2 }, bb_exit, &.{exit_val});
                }
            }

            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    const verifyPositive = struct {
        fn check(alloc: std.mem.Allocator, opts: ScannerOpts, samples: []const []const u8, vec_widths: []const u8) !void {
            for (vec_widths) |vw| {
                var orig = try buildScanner(alloc, opts);
                defer orig.deinit(alloc);
                var opt = try buildScanner(alloc, opts);
                defer opt.deinit(alloc);

                var cfg = try Cfg.compute(alloc, &opt);
                defer cfg.deinit(alloc);
                const st = try vec_loop.run(alloc, &opt, &cfg, .{
                    .vec_bytes = vw,
                    .unroll_factor = 4,
                    .has_int_minmax = true,
                    .has_vselect = true,
                });
                try testing.expect(st.loops_vectorized >= 1);
                try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
                try verify_mod.verify(alloc, &opt);

                var mem_buf: [256]u8 = @splat(0);
                for (samples) |s| {
                    @memset(&mem_buf, 0xaa);
                    @memcpy(mem_buf[0..s.len], s);
                    const lim = opts.local_const_limit orelse s.len;
                    const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, lim });
                    const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, lim });
                    try testing.expectEqual(r_orig, r_opt);
                }

                if (vw == 16) {
                    var cfg_post = try Cfg.compute(alloc, &opt);
                    defer cfg_post.deinit(alloc);
                    var isel_res = try a64_isel.select(alloc, &opt, &cfg_post, .{});
                    defer isel_res.deinit(alloc);
                    _ = try mach.splitCriticalEdges(alloc, &isel_res.vfunc);
                    var reg = try regalloc.allocate(alloc, &isel_res.vfunc);
                    defer reg.deinit(alloc);
                }
            }
        }
    }.check;

    const widths = [_]u8{ 16, 32 };
    const nl_samples = [_][]const u8{
        "a",
        "0123456789abcde",
        "0123456789abcdef",
        "0123456789abcdefX",
        "line1_with_more_than_thirty_two_chars_no_nl\nnext\n",
        "\n\n0123456789abcdef0123456789abcdef0123456789abcdef",
    };
    const ge_samples = [_][]const u8{
        "Z",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "0123456789012345678901234567890123456789!end",
        "!!ABCDEFGHIJKLMNOPQRSTUVWXYZ01234567890123456789",
    };

    // 1. `b != '\n'` (direct `ne` and inverted `==` -> `ne`).
    try verifyPositive(gpa, .{ .cond = .ne, .thresh = '\n' }, &nl_samples, &widths);
    try verifyPositive(gpa, .{ .cond = .eq, .thresh = '\n', .invert_branch = true }, &nl_samples, &widths);

    // 2. `b >= '0'` (direct `uge` and commuted `'0' <= b` -> `b >= '0'`).
    try verifyPositive(gpa, .{ .cond = .uge, .thresh = '0' }, &ge_samples, &widths);
    try verifyPositive(gpa, .{ .cond = .ule, .thresh = '0', .commuted = true }, &ge_samples, &widths);

    // 3. Top-tested loop forms: both direct exit (`exit_args`) and header-param use in `exit_bb`.
    try verifyPositive(gpa, .{ .top_tested = true, .cond = .ult, .thresh = 0x80 }, &nl_samples, &widths);
    try verifyPositive(gpa, .{ .top_tested = true, .cond = .ne, .thresh = '\n', .direct_exit_use_in_top_tested = true }, &nl_samples, &widths);

    // 4. Bottom-tested exit passing `header` param directly (pre-increment `param_before`).
    try verifyPositive(gpa, .{ .cond = .ult, .thresh = 0x80, .pass_param_before_on_exit = true }, &nl_samples, &widths);

    // 5. `@min(slice.len, 40)` clamped bound IS proven dereferenceable and vectorizes cleanly.
    try verifyPositive(gpa, .{ .cond = .ne, .thresh = '\n', .min_capped_limit = 40 }, &[_][]const u8{
        "0123456789012345678901234567890123456789",
        "01234567890123456789012345678901\n3456789",
        "short",
    }, &widths);

    // 5b. Finding 1 regression: top-tested loop with `header`-hoisted `acc_next = add acc, 1`
    //     passed in `exit_args` must fall back to `vec_step -> header` (exact at len=1 and len=17).
    try verifyPositive(gpa, .{ .top_tested = true, .cond = .ult, .thresh = 0x80, .hoisted_back_arg_exit = true }, &[_][]const u8{
        "A",
        "0123456789abcdefX",
        "0123456789abcdef0123456789abcdefX",
    }, &widths);

    // 6. Narrow `i8` accumulator wrapping increment `W *% step` (e.g. `32 *% 10 = 64 mod 256`).
    try verifyPositive(gpa, .{ .cond = .ult, .thresh = 0x80, .narrow_acc_step = 10 }, &[_][]const u8{
        "0123456789012345678901234567890123456789",
        "01234567890123456789\xc0\xc101234567890123456789",
    }, &widths);

    // 6b. Boundary thresholds `C = 0` and `C = 255` across all 5 predicates.
    const boundary_bytes = [_]u8{
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    };
    const all_ones: [40]u8 = @splat(0xff);
    const all_zeros: [40]u8 = @splat(0x00);
    const b_samples = [_][]const u8{ &boundary_bytes, &all_ones, &all_zeros };
    inline for (.{ ir.ICmpCond.ult, ir.ICmpCond.ule, ir.ICmpCond.ugt, ir.ICmpCond.uge, ir.ICmpCond.ne }) |pcond| {
        try verifyPositive(gpa, .{ .cond = pcond, .thresh = 0 }, &b_samples, &widths);
        try verifyPositive(gpa, .{ .cond = pcond, .thresh = 255 }, &b_samples, &widths);
    }

    // 6c. Wraparound check: `limit == maxInt(u64)` with early-returning mismatch inside `mem_buf`
    //     exercises `fast_arm -> vec_guard -> vec_body -> vec_step` without underflow or overflow.
    for (widths) |vw| {
        const wopts: ScannerOpts = .{ .cond = .ne, .thresh = 0xff, .early_ret_slow = true };
        var orig = try buildScanner(gpa, wopts);
        defer orig.deinit(gpa);
        var opt = try buildScanner(gpa, wopts);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{
            .vec_bytes = vw,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
        try verify_mod.verify(gpa, &opt);

        var mem_buf: [256]u8 = @splat('A');
        mem_buf[40] = 0xff;
        const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, std.math.maxInt(u64) });
        const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, std.math.maxInt(u64) });
        try testing.expectEqual(@as(u64, 40), r_orig);
        try testing.expectEqual(r_orig, r_opt);
    }

    // 7. Negative: `ne` requires `has_vselect`.
    {
        var f = try buildScanner(gpa, .{ .cond = .ne, .thresh = '\n' });
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = false,
        });
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 0), st.fast_arms_vectorized);
    }

    // 8. Negative safety guards: store in fast arm, non-const step, non-const threshold,
    //    extra load before byte, raw unbounded pointer (`param_slice_len[0] == 0xff`),
    //    and unprovable local constant limit (`40` vs unconstrained `slice.len`).
    const neg_cases = [_]ScannerOpts{
        .{ .store_in_fast_arm = true },
        .{ .non_const_step = true },
        .{ .non_const_thresh = true },
        .{ .extra_load_before_byte = true },
        .{ .raw_ptr_unbounded = true },
        .{ .cond = .ne, .thresh = '\n', .local_const_limit = 40 },
    };
    for (neg_cases) |neg| {
        var f = try buildScanner(gpa, neg);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 0), st.fast_arms_vectorized);
    }
}

test "zest-hlo: vectorizeSlpLoop remaps fast_arm invariant exit args" {
    const gpa = testing.allocator;

    const buildCombo = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("slp_feeds_fast_arm", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const bb_slp_hdr = try f.addBlock(alloc);
            const bb_slp_body = try f.addBlock(alloc);
            const bb_fast_entry = try f.addBlock(alloc);
            const bb_fast_hdr = try f.addBlock(alloc);
            const bb_fast_arm = try f.addBlock(alloc);
            const bb_fast_slow = try f.addBlock(alloc);
            const bb_ret = try f.addBlock(alloc);

            const byte_base = try f.addBlockParam(alloc, bb0, .ptr);
            const byte_len = try f.addBlockParam(alloc, bb0, .i64);
            const slp_base = try f.addBlockParam(alloc, bb0, .ptr);
            const slp_len = try f.addBlockParam(alloc, bb0, .i64);
            f.param_slice_len[0] = 1;

            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const c8 = try f.addIconst(alloc, bb0, .i64, 8);
            const c128 = try f.addIconst(alloc, bb0, .i8, 128);
            _ = try f.addJmp(alloc, bb0, bb_slp_hdr, &.{ c0, c0, c0 });

            // Loop 1: 2-lane `i64` SLP accumulator (`exit_unique_pred = true` into `bb_fast_entry`).
            const k = try f.addBlockParam(alloc, bb_slp_hdr, .i64);
            const s0 = try f.addBlockParam(alloc, bb_slp_hdr, .i64);
            const s1 = try f.addBlockParam(alloc, bb_slp_hdr, .i64);
            const slp_more = try f.appendInst(alloc, bb_slp_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = k, .b = slp_len } });
            _ = try f.addBrIf(alloc, bb_slp_hdr, slp_more, bb_slp_body, &.{}, bb_fast_entry, &.{});

            const k_sh = try f.appendInst(alloc, bb_slp_body, .shl, .i64, .{ .bin = .{ .a = k, .b = try f.addIconst(alloc, bb_slp_body, .i64, 3) } });
            const p0 = try f.appendInst(alloc, bb_slp_body, .ptr_add, .ptr, .{ .bin = .{ .a = slp_base, .b = k_sh } });
            const p1 = try f.appendInst(alloc, bb_slp_body, .ptr_add, .ptr, .{ .bin = .{ .a = p0, .b = c8 } });
            const v0 = try f.appendInst(alloc, bb_slp_body, .load, .i64, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const v1 = try f.appendInst(alloc, bb_slp_body, .load, .i64, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const s0_n = try f.appendInst(alloc, bb_slp_body, .add, .i64, .{ .bin = .{ .a = s0, .b = v0 } });
            const s1_n = try f.appendInst(alloc, bb_slp_body, .add, .i64, .{ .bin = .{ .a = s1, .b = v1 } });
            const k_n = try f.appendInst(alloc, bb_slp_body, .add, .i64, .{ .bin = .{ .a = k, .b = c2 } });
            _ = try f.addJmp(alloc, bb_slp_body, bb_slp_hdr, &.{ k_n, s0_n, s1_n });

            // Entry into Loop 2 uses `s0` directly (direct external use of SLP header param).
            const has_bytes = try f.appendInst(alloc, bb_fast_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = byte_len, .b = c0 } });
            _ = try f.addBrIf(alloc, bb_fast_entry, has_bytes, bb_fast_hdr, &.{ c0, c0 }, bb_ret, &.{ s0, c0 });

            // Loop 2: bottom-tested fast-arm scanner passing `s0` as an `.invariant` exit arg!
            const i = try f.addBlockParam(alloc, bb_fast_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_fast_hdr, .i64);
            const bp = try f.appendInst(alloc, bb_fast_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = byte_base, .b = i } });
            const b = try f.appendInst(alloc, bb_fast_hdr, .load, .i8, .{ .load = .{ .ptr = bp, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const is_ascii = try f.appendInst(alloc, bb_fast_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b, .b = c128 } });
            _ = try f.addBrIf(alloc, bb_fast_hdr, is_ascii, bb_fast_arm, &.{}, bb_fast_slow, &.{});

            const i_n1 = try f.appendInst(alloc, bb_fast_arm, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const acc1 = try f.appendInst(alloc, bb_fast_arm, .add, .i64, .{ .bin = .{ .a = acc, .b = c1 } });
            const more1 = try f.appendInst(alloc, bb_fast_arm, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_n1, .b = byte_len } });
            _ = try f.addBrIf(alloc, bb_fast_arm, more1, bb_fast_hdr, &.{ i_n1, acc1 }, bb_ret, &.{ s0, acc1 });

            const i_n2 = try f.appendInst(alloc, bb_fast_slow, .add, .i64, .{ .bin = .{ .a = i, .b = c2 } });
            const acc2 = try f.appendInst(alloc, bb_fast_slow, .add, .i64, .{ .bin = .{ .a = acc, .b = c1 } });
            const more2 = try f.appendInst(alloc, bb_fast_slow, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_n2, .b = byte_len } });
            _ = try f.addBrIf(alloc, bb_fast_slow, more2, bb_fast_hdr, &.{ i_n2, acc2 }, bb_ret, &.{ s0, acc2 });

            const ret_s0 = try f.addBlockParam(alloc, bb_ret, .i64);
            const ret_acc = try f.addBlockParam(alloc, bb_ret, .i64);
            const total = try f.appendInst(alloc, bb_ret, .add, .i64, .{ .bin = .{ .a = ret_s0, .b = ret_acc } });
            _ = try f.addRet(alloc, bb_ret, &.{total});

            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    var orig = try buildCombo(gpa);
    defer orig.deinit(gpa);
    var opt = try buildCombo(gpa);
    defer opt.deinit(gpa);

    var cfg = try Cfg.compute(gpa, &opt);
    defer cfg.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &cfg, .{
        .vec_bytes = 16,
        .unroll_factor = 4,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_vselect = true,
    });
    try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
    try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
    try verify_mod.verify(gpa, &opt);

    var mem_buf: [256]u8 = @splat(0);
    const msg = "0123456789abcdef0123456789abcdefX";
    @memcpy(mem_buf[0..msg.len], msg);
    // Store 4 `i64` values `[10, 20, 30, 40]` at offset 128 (`s0 = 10 + 30 = 40`).
    const slp_vals = [_]u64{ 10, 20, 30, 40 };
    for (slp_vals, 0..) |val, idx| {
        std.mem.writeInt(u64, mem_buf[128 + idx * 8 ..][0..8], val, .little);
    }
    const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, msg.len, 128, slp_vals.len });
    const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, msg.len, 128, slp_vals.len });
    try testing.expectEqual(@as(u64, 40 + msg.len), r_orig);
    try testing.expectEqual(r_orig, r_opt);
}

test "perf-hillclimb Rank 1: vectorizeFastArmLoop emits vmovemask+ctz partial-skip and stays bit-exact" {
    const gpa = testing.allocator;

    const buildUtf8TopOrBottom = struct {
        fn build(
            alloc: std.mem.Allocator,
            top_tested: bool,
            pred_cond: ir.ICmpCond,
            thresh: u8,
            acc_ty: ir.ScalarType,
            acc_step: u64,
        ) !Func {
            var f = Func.init("fast_arm_ctz_skip", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = if (top_tested) try f.addBlock(alloc) else bb_hdr;
            const bb_fast = try f.addBlock(alloc);
            const bb_slow = try f.addBlock(alloc);

            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const len = try f.addBlockParam(alloc, bb0, .i64);
            f.param_slice_len[0] = 1;
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const acc0 = try f.addIconst(alloc, bb0, acc_ty, 0);
            const c_step = try f.addIconst(alloc, bb0, acc_ty, acc_step);
            const c_slow_step = try f.addIconst(alloc, bb0, acc_ty, 7);
            const c_thresh = try f.addIconst(alloc, bb0, .i8, thresh);

            if (top_tested) {
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, acc0 });
            } else {
                const has_any = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = len, .b = c0 } });
                _ = try f.addBrIf(alloc, bb0, has_any, bb_hdr, &.{ c0, acc0 }, bb_exit, &.{acc0});
            }

            const i = try f.addBlockParam(alloc, bb_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_hdr, acc_ty);
            const res = try f.addBlockParam(alloc, bb_exit, acc_ty);
            const ret_v = if (acc_ty == .i64) res else try f.appendInst(alloc, bb_exit, .zext, .i64, .{ .un = .{ .a = res } });
            _ = try f.addRet(alloc, bb_exit, &.{ret_v});

            if (top_tested) {
                const more = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = len } });
                _ = try f.addBrIf(alloc, bb_hdr, more, bb_body, &.{}, bb_exit, &.{acc});
            }

            const p = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = i } });
            const b = try f.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
            const is_fast = try f.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = pred_cond, .a = b, .b = c_thresh } });
            _ = try f.addBrIf(alloc, bb_body, is_fast, bb_fast, &.{}, bb_slow, &.{});

            const idx1 = try f.appendInst(alloc, bb_fast, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const a1 = try f.appendInst(alloc, bb_fast, .add, acc_ty, .{ .bin = .{ .a = acc, .b = c_step } });
            if (top_tested) {
                _ = try f.addJmp(alloc, bb_fast, bb_hdr, &.{ idx1, a1 });
            } else {
                const m1 = try f.appendInst(alloc, bb_fast, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx1, .b = len } });
                _ = try f.addBrIf(alloc, bb_fast, m1, bb_hdr, &.{ idx1, a1 }, bb_exit, &.{a1});
            }

            // Slow arm advances by 2 bytes (clamped via loop check) and adds 7 so any skipped
            // or double-counted fast/slow byte immediately causes a checksum mismatch.
            const idx2 = try f.appendInst(alloc, bb_slow, .add, .i64, .{ .bin = .{ .a = i, .b = c2 } });
            const a2 = try f.appendInst(alloc, bb_slow, .add, acc_ty, .{ .bin = .{ .a = acc, .b = c_slow_step } });
            if (top_tested) {
                _ = try f.addJmp(alloc, bb_slow, bb_hdr, &.{ idx2, a2 });
            } else {
                const m2 = try f.appendInst(alloc, bb_slow, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx2, .b = len } });
                _ = try f.addBrIf(alloc, bb_slow, m2, bb_hdr, &.{ idx2, a2 }, bb_exit, &.{a2});
            }

            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    const Case = struct {
        top_tested: bool,
        cond: ir.ICmpCond,
        thresh: u8,
        acc_ty: ir.ScalarType,
        acc_step: u64,
        expect_movemask_ctz: bool,
        mismatch_byte: u8,
    };
    const cases = [_]Case{
        // ASCII `< 128` (bottom-tested & top-tested, unit step)
        .{ .top_tested = false, .cond = .ult, .thresh = 128, .acc_ty = .i64, .acc_step = 1, .expect_movemask_ctz = true, .mismatch_byte = 0xc3 },
        .{ .top_tested = true, .cond = .ult, .thresh = 128, .acc_ty = .i64, .acc_step = 1, .expect_movemask_ctz = true, .mismatch_byte = 0x80 },
        // ASCII `<= 127` with negative step (-1) and power-of-2 step (4)
        .{ .top_tested = false, .cond = .ule, .thresh = 127, .acc_ty = .i64, .acc_step = @bitCast(@as(i64, -1)), .expect_movemask_ctz = true, .mismatch_byte = 0xff },
        .{ .top_tested = true, .cond = .ule, .thresh = 127, .acc_ty = .i64, .acc_step = 4, .expect_movemask_ctz = true, .mismatch_byte = 0xe6 },
        // Narrow `i8` accumulator with non-power-of-2 step (`step = 3`) and `.ne` delimiter scan
        .{ .top_tested = false, .cond = .ne, .thresh = '\n', .acc_ty = .i8, .acc_step = 3, .expect_movemask_ctz = true, .mismatch_byte = '\n' },
        // Negative: non-128 `< 100` MUST NOT emit `vmovemask`/`ctz` (uses `vreduce`).
        .{ .top_tested = false, .cond = .ult, .thresh = 100, .acc_ty = .i64, .acc_step = 1, .expect_movemask_ctz = false, .mismatch_byte = 100 },
    };

    const widths = [_]u8{ 16, 32 };
    for (cases) |c| {
        for (widths) |vw| {
            var orig = try buildUtf8TopOrBottom(gpa, c.top_tested, c.cond, c.thresh, c.acc_ty, c.acc_step);
            defer orig.deinit(gpa);
            var opt = try buildUtf8TopOrBottom(gpa, c.top_tested, c.cond, c.thresh, c.acc_ty, c.acc_step);
            defer opt.deinit(gpa);

            var cfg = try Cfg.compute(gpa, &opt);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &cfg, .{
                .vec_bytes = vw,
                .unroll_factor = 4,
                .has_int_minmax = true,
                .has_vselect = true,
            });
            try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
            try verify_mod.verify(gpa, &opt);

            var saw_vmovemask = false;
            var saw_ctz = false;
            for (opt.insts.items) |inst| {
                if (inst.op == .vmovemask) saw_vmovemask = true;
                if (inst.op == .ctz) saw_ctz = true;
            }
            if (c.expect_movemask_ctz) {
                try testing.expect(saw_vmovemask);
                try testing.expect(saw_ctz);
            } else {
                try testing.expect(!saw_vmovemask);
                try testing.expect(!saw_ctz);
            }

            // Test exact bit-equivalence across mismatch positions:
            // lane 0 (idx 1 after scalar fast byte), lane 1 (idx 2), lane 15 (idx 16),
            // lane 16 (idx 17), lane 31 (idx 32), exact multiples (16, 32, 64), and multi-mismatch.
            const test_lens = [_]usize{ 0, 1, 2, 15, 16, 17, 31, 32, 33, 48, 64, 65, 97 };
            const mismatch_offsets = [_]?usize{ null, 0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 47, 63 };
            var buf: [128]u8 = undefined;
            for (test_lens) |tlen| {
                for (mismatch_offsets) |moff| {
                    @memset(&buf, 'A');
                    if (moff) |pos| {
                        if (pos < tlen) buf[pos] = c.mismatch_byte;
                        // Also place a second mismatch 13 bytes later to exercise re-entry + skip!
                        if (pos + 13 < tlen) buf[pos + 13] = c.mismatch_byte;
                    }
                    const r_orig = evalVecSsa(&orig, &buf, &.{ 0, tlen });
                    const r_opt = evalVecSsa(&opt, &buf, &.{ 0, tlen });
                    try testing.expectEqual(r_orig, r_opt);
                }
            }

            // Ensure AArch64 v128 selection + regalloc also succeeds cleanly.
            if (vw == 16) {
                var cfg_post = try Cfg.compute(gpa, &opt);
                defer cfg_post.deinit(gpa);
                var a64_res = try a64_isel.select(gpa, &opt, &cfg_post, .{});
                defer a64_res.deinit(gpa);
                _ = try mach.splitCriticalEdges(gpa, &a64_res.vfunc);
                var ra = try regalloc.allocate(gpa, &a64_res.vfunc);
                defer ra.deinit(gpa);
            }
        }
    }
}

test "phase2 rank5: gvn eliminates non-volatile non-atomic store(_, undef) while preserving volatile/atomic/poison stores" {
    const gpa = testing.allocator;
    var f = Func.init("store_undef_gvn", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const p0 = try f.addBlockParam(gpa, bb0, .ptr);
    const p1 = try f.addBlockParam(gpa, bb0, .ptr);
    const p2 = try f.addBlockParam(gpa, bb0, .ptr);
    const p3 = try f.addBlockParam(gpa, bb0, .ptr);

    const u = try f.appendInst(gpa, bb0, .undef, .i64, .{ .none = {} });
    const poison = try f.addIconst(gpa, bb0, .i64, 0xaaaa_aaaa_aaaa_aaaa);

    // 1. Plain non-volatile, non-atomic store of undef -> MUST be eliminated!
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = p0, .val = u, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
    });
    // 2. Volatile store of undef -> MUST be preserved!
    var vol_flags = ir.MemFlags.fromAlign(8);
    vol_flags.is_volatile = true;
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = p1, .val = u, .off = 0, .flags = vol_flags },
    });
    // 3. Atomic store of undef -> MUST be preserved!
    var atom_flags = ir.MemFlags.fromAlign(8);
    atom_flags.is_atomic = true;
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = p2, .val = u, .off = 0, .flags = atom_flags },
    });
    // 4. Plain store of 0xaa safety poison (ReleaseSafe `.store_safe`) -> MUST be preserved!
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = p3, .val = poison, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
    });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    var store_count: usize = 0;
    var saw_p0 = false;
    var saw_p1 = false;
    var saw_p2 = false;
    var saw_p3 = false;
    for (f.blockConst(bb0).insts.items) |iid| {
        const inst = f.instConst(iid);
        if (inst.op == .store) {
            store_count += 1;
            if (inst.data.store.ptr == p0) saw_p0 = true;
            if (inst.data.store.ptr == p1) saw_p1 = true;
            if (inst.data.store.ptr == p2) saw_p2 = true;
            if (inst.data.store.ptr == p3) saw_p3 = true;
        }
    }
    try testing.expectEqual(@as(usize, 3), store_count);
    try testing.expect(!saw_p0);
    try testing.expect(saw_p1);
    try testing.expect(saw_p2);
    try testing.expect(saw_p3);
}

test "phase2 rank6: cross-loop-exit sinkPureInsts and scaled eliminateDerivedPtrParams" {
    const gpa = testing.allocator;

    // 1. Cross-loop-exit sinking: `shl` + `ptr_add` inside inner loop only used in outer exit block
    //    must sink OUT of the inner loop into the exit block, while sibling-loop uses sink to the
    //    sibling preheader (never into the sibling loop) and hoisted preheader defs stay hoisted.
    {
        var f = Func.init("sink_cross_loop_exit", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb_entry = try f.addBlock(gpa);
        const bb_l1 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const bb_l2 = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb_entry, .ptr);
        const n = try f.addBlockParam(gpa, bb_entry, .i64);
        const c0 = try f.addIconst(gpa, bb_entry, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i64, 1);
        const c3 = try f.addIconst(gpa, bb_entry, .i64, 3);
        // Loop-invariant computation in entry used only inside bb_l1: MUST NOT sink into bb_l1!
        const inv_add = try f.appendInst(gpa, bb_entry, .add, .i64, .{ .bin = .{ .a = n, .b = c1 } });
        _ = try f.addJmp(gpa, bb_entry, bb_l1, &.{c0});

        // Inner loop L1: computes `shl` + `ptr_add` used ONLY in `bb_exit` (and `for_l2` used ONLY in `bb_l2`).
        const i = try f.addBlockParam(gpa, bb_l1, .i64);
        const i_next = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const sh_exit = try f.appendInst(gpa, bb_l1, .shl, .i64, .{ .bin = .{ .a = i_next, .b = c3 } });
        const ptr_exit = try f.appendInst(gpa, bb_l1, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh_exit } });
        const for_l2 = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = i_next, .b = c3 } });
        const cond1 = try f.appendInst(gpa, bb_l1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next, .b = inv_add } });
        _ = try f.addBrIf(gpa, bb_l1, cond1, bb_l1, &.{i_next}, bb_exit, &.{});

        // Exit block (depth 0, preheader of sibling loop L2): uses `ptr_exit`.
        const addr_int = try f.appendInst(gpa, bb_exit, .ptr_to_int, .i64, .{ .un = .{ .a = ptr_exit } });
        _ = try f.addJmp(gpa, bb_exit, bb_l2, &.{ c0, addr_int });

        // Sibling loop L2 (depth 1): uses `for_l2`.
        const j = try f.addBlockParam(gpa, bb_l2, .i64);
        const acc = try f.addBlockParam(gpa, bb_l2, .i64);
        const acc_n = try f.appendInst(gpa, bb_l2, .add, .i64, .{ .bin = .{ .a = acc, .b = for_l2 } });
        const j_n = try f.appendInst(gpa, bb_l2, .add, .i64, .{ .bin = .{ .a = j, .b = c1 } });
        const cond2 = try f.appendInst(gpa, bb_l2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = j_n, .b = n } });
        _ = try f.addBrIf(gpa, bb_l2, cond2, bb_l2, &.{ j_n, acc_n }, bb_ret, &.{acc_n});

        const res = try f.addBlockParam(gpa, bb_ret, .i64);
        _ = try f.addRet(gpa, bb_ret, &.{res});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const sunk = try licm.sinkPureInsts(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(sunk >= 3);
        try testing.expectEqual(bb_entry, f.instConst(inv_add).block);
        try testing.expectEqual(bb_exit, f.instConst(ptr_exit).block);
        try testing.expectEqual(bb_exit, f.instConst(sh_exit).block);
        // `for_l2` used only in sibling loop `bb_l2`: must sink out of `bb_l1` to `bb_exit`, NEVER into `bb_l2`!
        try testing.expectEqual(bb_exit, f.instConst(for_l2).block);
    }

    // 2. Scaled `eliminateDerivedPtrParams`: `ptr` param passing `ptr_add(base, shl(idx, 3))`
    //    on every incoming edge to a merge block (quicksort `bb32`/`bb23` pattern) is materialized
    //    inside the merge block so the inner loop doesn't keep `shl`/`ptr_add` live.
    {
        var f = Func.init("derived_scaled_ptr_param", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const pivot = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = c0, .b = c3 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh0 } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lt0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v0, .b = pivot } });
        _ = try f.addBrIf(gpa, bb0, lt0, bb_loop, &.{c0}, bb_merge, &.{ c0, p0, v0 });

        const i = try f.addBlockParam(gpa, bb_loop, .i64);
        const i_n = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const sh_n = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = i_n, .b = c3 } });
        const p_n = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = sh_n } });
        const v_n = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = p_n, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lt_n = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_n, .b = pivot } });
        _ = try f.addBrIf(gpa, bb_loop, lt_n, bb_loop, &.{i_n}, bb_merge, &.{ i_n, p_n, v_n });

        const m_i = try f.addBlockParam(gpa, bb_merge, .i64);
        const m_p = try f.addBlockParam(gpa, bb_merge, .ptr);
        const m_v = try f.addBlockParam(gpa, bb_merge, .i64);
        _ = try f.appendInst(gpa, bb_merge, .store, .void, .{ .store = .{ .ptr = m_p, .val = pivot, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb_merge, .add, .i64, .{ .bin = .{ .a = m_i, .b = m_v } });
        _ = try f.addRet(gpa, bb_merge, &.{sum});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        // `m_p` (the derived scaled `.ptr` block param) must have been eliminated from `bb_merge`!
        var merge_ptr_params: usize = 0;
        for (f.blocks.items) |blk| {
            for (blk.params.items) |pid| {
                if (f.instConst(pid).ty == .ptr and blk.insts.items.len > 0) {
                    const last = f.instConst(blk.insts.items[blk.insts.items.len - 1]);
                    if (last.op == .ret) merge_ptr_params += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 0), merge_ptr_params);
    }
}

test "phase2 rank7: simplify_cfg tail-merges identical ret const and ret void blocks" {
    const gpa = testing.allocator;

    // 1. Multiple `ret 0` blocks (both bb0-const, non-bb0-const, and local-const) collapse to 1,
    //    while distinct `ret 1` stays separate!
    {
        var f = Func.init("tail_merge_ret_const", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_chk1 = try f.addBlock(gpa);
        const bb_chk2 = try f.addBlock(gpa);
        const bb_ret0_a = try f.addBlock(gpa);
        const bb_ret0_b = try f.addBlock(gpa);
        const bb_ret0_c = try f.addBlock(gpa);
        const bb_ret1 = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c0_entry = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);

        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, eq1, bb_ret0_a, &.{}, bb_chk1, &.{});

        const eq2 = try f.appendInst(gpa, bb_chk1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c2 } });
        const c0_mid = try f.addIconst(gpa, bb_chk1, .i64, 0);
        _ = try f.addBrIf(gpa, bb_chk1, eq2, bb_ret0_b, &.{}, bb_chk2, &.{});

        const eq3 = try f.appendInst(gpa, bb_chk2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c3 } });
        _ = try f.addBrIf(gpa, bb_chk2, eq3, bb_ret0_c, &.{}, bb_ret1, &.{});

        // 3 identical `ret 0` blocks using entry const, mid-block const, and local const.
        _ = try f.addRet(gpa, bb_ret0_a, &.{c0_entry});
        _ = try f.addRet(gpa, bb_ret0_b, &.{c0_mid});
        const c0_local = try f.addIconst(gpa, bb_ret0_c, .i64, 0);
        _ = try f.addRet(gpa, bb_ret0_c, &.{c0_local});
        _ = try f.addRet(gpa, bb_ret1, &.{c1});
        try verify_mod.verify(gpa, &f);

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var ret_blocks: usize = 0;
        for (f.blocks.items) |blk| {
            if (blk.insts.items.len > 0 and f.instConst(blk.insts.items[blk.insts.items.len - 1]).op == .ret) {
                ret_blocks += 1;
            }
        }
        // Only 2 return blocks should remain: one canonical `ret 0` and one `ret 1`!
        try testing.expectEqual(@as(usize, 2), ret_blocks);

        // Verify exact semantics for every branch!
        for ([_]u64{ 0, 1, 2, 3, 4 }) |inp| {
            const expected: u64 = if (inp == 1 or inp == 2 or inp == 3) 0 else 1;
            const res = evalSsaFunc(&f, &.{inp});
            try testing.expect(EvalResult.eql(.{ .ok = expected }, res));
        }
    }

    // 2. Multiple `ret void` blocks collapse into 1 canonical `ret void` block.
    {
        var f = Func.init("tail_merge_ret_void", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_r1 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
        const bb_r3 = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const eq1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, eq1, bb_r1, &.{}, bb1, &.{});
        const eq2 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = c2 } });
        _ = try f.addBrIf(gpa, bb1, eq2, bb_r2, &.{}, bb_r3, &.{});
        _ = try f.addRet(gpa, bb_r1, &.{});
        _ = try f.addRet(gpa, bb_r2, &.{});
        _ = try f.addRet(gpa, bb_r3, &.{});
        try verify_mod.verify(gpa, &f);

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var ret_blocks: usize = 0;
        for (f.blocks.items) |blk| {
            if (blk.insts.items.len > 0 and f.instConst(blk.insts.items[blk.insts.items.len - 1]).op == .ret) {
                ret_blocks += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), ret_blocks);
    }
}

test "phase2 rank8: vinsert(vzero, 0) fold, single-IV SLP limit-K, and 2-exit rotateLoops" {
    const gpa = testing.allocator;

    // 1. GVN folds `vinsert(vzero, lane, +0.0)` and `vinsert(vzero, lane, 0)` -> `vzero`,
    //    but MUST NOT fold `-0.0` (`0x8000_0000_0000_0000`) or non-zero constants!
    {
        var f = Func.init("gvn_vinsert_vzero", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const vz = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
        const pz = try f.appendInst(gpa, bb0, .fconst, .f64, .{ .imm64 = @bitCast(@as(f64, 0.0)) });
        const nz = try f.appendInst(gpa, bb0, .fconst, .f64, .{ .imm64 = @bitCast(@as(f64, -0.0)) });
        var v_pos = vz;
        for (0..4) |lane| {
            v_pos = try f.appendInst(gpa, bb0, .vinsert, .v256, .{
                .vinsert = .{ .elem = .f64, .lane = @intCast(lane), .vec = v_pos, .val = pz },
            });
        }
        const v_neg = try f.appendInst(gpa, bb0, .vinsert, .v256, .{
            .vinsert = .{ .elem = .f64, .lane = 0, .vec = vz, .val = nz },
        });
        const e_pos = try f.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 3, .a = v_pos } });
        const e_neg = try f.appendInst(gpa, bb0, .vextract, .f64, .{ .vextract = .{ .elem = .f64, .lane = 0, .a = v_neg } });
        const out = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = e_pos, .b = e_neg } });
        _ = try f.addRet(gpa, bb0, &.{out});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // All 4 `+0.0` vinserts must collapse; the single `-0.0` vinsert must remain!
        var n_vinsert: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .vinsert) n_vinsert += 1;
        }
        try testing.expectEqual(@as(usize, 1), n_vinsert);
    }

    // 2. Single-IV `limit - K` in `vectorizeSlpLoop` for `.iv_plus_k_ule_limit` (`dot_f64` pattern).
    {
        const buildDotSlp = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("slp_dot_single_iv", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .f64);

                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const base_a = try f.addBlockParam(alloc, bb0, .ptr);
                const base_b = try f.addBlockParam(alloc, bb0, .ptr);
                const init_iv = try f.addBlockParam(alloc, bb0, .i64);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const zf = try f.addFconst(alloc, bb0, .f64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                const c4 = try f.addIconst(alloc, bb0, .i64, 4);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ init_iv, zf, zf, zf, zf });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const s0 = try f.addBlockParam(alloc, bb_hdr, .f64);
                const s1 = try f.addBlockParam(alloc, bb_hdr, .f64);
                const s2 = try f.addBlockParam(alloc, bb_hdr, .f64);
                const s3 = try f.addBlockParam(alloc, bb_hdr, .f64);
                const iv_p4 = try f.appendInst(alloc, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c4 } });
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv_p4, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const lane_offs = [4]ir.InstId{ .none, c1, c2, c3 };
                const accs = [4]ir.InstId{ s0, s1, s2, s3 };
                var nexts: [4]ir.InstId = undefined;
                for (0..4) |lane| {
                    const idx_l = if (lane == 0) iv else try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = lane_offs[lane] } });
                    const off_l = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = idx_l, .b = c3 } });
                    const pa = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base_a, .b = off_l } });
                    const pb = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base_b, .b = off_l } });
                    const la = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                    const lb = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                    const prod = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la, .b = lb } });
                    nexts[lane] = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = accs[lane], .b = prod } });
                }
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_p4, nexts[0], nexts[1], nexts[2], nexts[3] });

                const sum01 = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = s0, .b = s1 } });
                const sum23 = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = s2, .b = s3 } });
                const sum_all = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = sum01, .b = sum23 } });
                _ = try f.addRet(alloc, bb_exit, &.{sum_all});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildDotSlp(gpa);
        defer orig.deinit(gpa);
        var opt = try buildDotSlp(gpa);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{
            .vec_bytes = 32,
            .unroll_factor = 4,
            .has_float_vec = true,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
        _ = try simplify_cfg.run(gpa, &opt);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &opt);
        _ = try gvn.run(gpa, &opt, &cfg);
        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        // Verify the vectorized loop is a single-block bottom-tested loop with single IV (`v_iv <= limit_adj`)
        // and that `vinsert(vzero, 0.0)` collapsed completely (0 `vinsert` remaining)!
        var vec_self_loops: usize = 0;
        var n_vinsert: usize = 0;
        for (opt.blocks.items, 0..) |blk, bi| {
            const bid = ir.BlockId.fromIndex(@intCast(bi));
            var has_vbin = false;
            for (blk.insts.items) |iid| {
                const inst = opt.instConst(iid);
                if (inst.op == .vbin) has_vbin = true;
                if (inst.op == .vinsert) n_vinsert += 1;
            }
            if (has_vbin) {
                const term = opt.instConst(blk.terminator().?);
                if (term.op == .br_if) {
                    const br = opt.getBrIf(term.data.br_if.payload);
                    if (br.then_bb == bid or br.else_bb == bid) vec_self_loops += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 1), vec_self_loops);
        try testing.expectEqual(@as(usize, 0), n_vinsert);

        // Bit-exact verification across lengths 0..32, non-zero init_iv, and near-u64::MAX wraparound!
        var mem_buf: [64 * 8]u8 align(8) = undefined;
        const a_f64: []f64 = @alignCast(std.mem.bytesAsSlice(f64, mem_buf[0 .. 32 * 8]));
        const b_f64: []f64 = @alignCast(std.mem.bytesAsSlice(f64, mem_buf[32 * 8 .. 64 * 8]));
        for (0..32) |k| {
            a_f64[k] = @as(f64, @floatFromInt(k + 1)) * 0.25;
            b_f64[k] = @as(f64, @floatFromInt(32 - k)) * 0.5;
        }
        const ptr_a: u64 = 0;
        const ptr_b: u64 = 32 * 8;
        for ([_]u64{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 32 }) |len| {
            const r_orig = evalVecSsa(&orig, &mem_buf, &.{ ptr_a, ptr_b, 0, len });
            const r_opt = evalVecSsa(&opt, &mem_buf, &.{ ptr_a, ptr_b, 0, len });
            try testing.expectEqual(r_orig, r_opt);
        }
        // Non-zero start IV (e.g. start=3, len=15) and start > len-4 (0 trips).
        for ([_]struct { u64, u64 }{ .{ 3, 15 }, .{ 12, 15 }, .{ 5, 5 }, .{ 2, 1 } }) |pair| {
            const r_orig = evalVecSsa(&orig, &mem_buf, &.{ ptr_a, ptr_b, pair[0], pair[1] });
            const r_opt = evalVecSsa(&opt, &mem_buf, &.{ ptr_a, ptr_b, pair[0], pair[1] });
            try testing.expectEqual(r_orig, r_opt);
        }
        // Wraparound edge case: `init_iv = maxInt(u64) - 2, limit = 0` -> `(init_iv +% 4) == 1 > 0` -> 0 trips.
        {
            const max_u64 = std.math.maxInt(u64);
            const r_orig = evalVecSsa(&orig, &mem_buf, &.{ ptr_a, ptr_b, max_u64 - 2, 0 });
            const r_opt = evalVecSsa(&opt, &mem_buf, &.{ ptr_a, ptr_b, max_u64 - 2, 0 });
            try testing.expectEqual(r_orig, r_opt);
        }
    }

    // 3. 2-exit loop rotation (`mandelbrot` pattern: header exits to `bb_exit`, body also early-exits
    //    to `bb_exit`, and `bb_exit` uses header param `it`!).
    {
        const buildMandelLoop = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("rotate_2exit_mandelbrot", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);

                const bb_entry = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_latch = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const max_it = try f.addBlockParam(alloc, bb_entry, .i64);
                const thresh = try f.addBlockParam(alloc, bb_entry, .i64);
                const c0 = try f.addIconst(alloc, bb_entry, .i64, 0);
                const c1 = try f.addIconst(alloc, bb_entry, .i64, 1);
                _ = try f.addJmp(alloc, bb_entry, bb_hdr, &.{ c0, c0 });

                const it = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i64);
                const lt_max = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = it, .b = max_it } });
                _ = try f.addBrIf(alloc, bb_hdr, lt_max, bb_body, &.{}, bb_exit, &.{});

                // Early exit to the SAME `bb_exit` block!
                const esc = try f.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = acc, .b = thresh } });
                _ = try f.addBrIf(alloc, bb_body, esc, bb_exit, &.{}, bb_latch, &.{});

                const acc_n = try f.appendInst(alloc, bb_latch, .add, .i64, .{ .bin = .{ .a = acc, .b = it } });
                const it_n = try f.appendInst(alloc, bb_latch, .add, .i64, .{ .bin = .{ .a = it, .b = c1 } });
                _ = try f.addJmp(alloc, bb_latch, bb_hdr, &.{ it_n, acc_n });

                // `bb_exit` directly uses header params `it` and `acc`!
                const out = try f.appendInst(alloc, bb_exit, .add, .i64, .{ .bin = .{ .a = it, .b = acc } });
                _ = try f.addRet(alloc, bb_exit, &.{out});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildMandelLoop(gpa);
        defer orig.deinit(gpa);
        var opt = try buildMandelLoop(gpa);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &opt, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        // Verify ZERO unconditional `jmp` backedges remain in the loop!
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &opt);
        try testing.expectEqual(@as(usize, 1), cfg.loops.len);
        const latches = cfg.loopLatches(cfg_mod.LoopId.fromIndex(0));
        for (latches) |lbb| {
            try testing.expectEqual(ir.Opcode.br_if, opt.instConst(opt.blockConst(lbb).terminator().?).op);
        }

        // Exact semantic equivalence across 0-trip, early-exit, and max-iter-exit cases!
        for ([_]struct { u64, u64 }{ .{ 0, 10 }, .{ 1, 10 }, .{ 10, 0 }, .{ 10, 5 }, .{ 10, 100 }, .{ 20, 25 } }) |pair| {
            const r_orig = evalSsaFunc(&orig, &.{ pair[0], pair[1] });
            const r_opt = evalSsaFunc(&opt, &.{ pair[0], pair[1] });
            try testing.expect(EvalResult.eql(r_orig, r_opt));
        }
    }

    // 4. Negative guard for multi-exit `rotateLoops`: if `bb_hdr` exits to `bb_exit1`,
    //    `bb_body` exits to `bb_exit2`, and their merge `bb_post` directly uses header param `it`
    //    (not dominated by `bb_exit1` or `bb_body`), `rotateLoops` MUST skip cleanly!
    {
        var f = Func.init("rotate_multi_exit_merge_skip", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit1 = try f.addBlock(gpa);
        const bb_exit2 = try f.addBlock(gpa);
        const bb_post = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb_entry, .i64);
        const c0 = try f.addIconst(gpa, bb_entry, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i64, 1);
        const c5 = try f.addIconst(gpa, bb_entry, .i64, 5);
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{c0});

        const it = try f.addBlockParam(gpa, bb_hdr, .i64);
        const lt = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = it, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, lt, bb_body, &.{}, bb_exit1, &.{});

        const eq5 = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = it, .b = c5 } });
        _ = try f.addBrIf(gpa, bb_body, eq5, bb_exit2, &.{}, bb_latch, &.{});

        const it_n = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = it, .b = c1 } });
        _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{it_n});

        _ = try f.addJmp(gpa, bb_exit1, bb_post, &.{});
        _ = try f.addJmp(gpa, bb_exit2, bb_post, &.{});
        _ = try f.addRet(gpa, bb_post, &.{it});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rot = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), rot);
        try verify_mod.verify(gpa, &f);
    }
}

test "Phase 3B Rank 3: simplify_cfg if-converts same-target br_if (binary_search pattern) and guards illegal types" {
    const gpa = testing.allocator;

    // 1. Positive (1 differing i64 arg — binary_search_u64 inner step):
    //    `bb0 -> bb_loop(lo, len)`: `br_if cond, bb_join(mid, len), bb_join(lo, len)`
    {
        const buildSameTarget = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("rank3_same_target_1diff", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);

                const bb0 = try f.addBlock(alloc);
                const bb_join = try f.addBlock(alloc);

                const lo = try f.addBlockParam(alloc, bb0, .i64);
                const mid = try f.addBlockParam(alloc, bb0, .i64);
                const key = try f.addBlockParam(alloc, bb0, .i64);
                const len = try f.addBlockParam(alloc, bb0, .i64);

                const cond = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = mid, .b = key } });
                _ = try f.addBrIf(alloc, bb0, cond, bb_join, &.{ mid, len }, bb_join, &.{ lo, len });

                const p_lo = try f.addBlockParam(alloc, bb_join, .i64);
                const p_len = try f.addBlockParam(alloc, bb_join, .i64);
                const sum = try f.appendInst(alloc, bb_join, .add, .i64, .{ .bin = .{ .a = p_lo, .b = p_len } });
                _ = try f.addRet(alloc, bb_join, &.{sum});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;
        var orig = try buildSameTarget(gpa);
        defer orig.deinit(gpa);
        var opt = try buildSameTarget(gpa);
        defer opt.deinit(gpa);
        const stats = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);

        try testing.expect(stats.if_converted >= 1);
        var has_select = false;
        var has_br_if = false;
        for (opt.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (opt.instConst(iid).op == .select) has_select = true;
                if (opt.instConst(iid).op == .br_if) has_br_if = true;
            }
        }
        try testing.expect(has_select);
        try testing.expect(!has_br_if);

        // Exact semantic equivalence across true and false branches.
        for ([_][4]u64{ .{ 10, 20, 30, 5 }, .{ 10, 40, 30, 5 }, .{ 10, 30, 30, 7 } }) |args| {
            const r_orig = evalSsaFunc(&orig, &args);
            const r_opt = evalSsaFunc(&opt, &args);
            try testing.expect(EvalResult.eql(r_orig, r_opt));
        }
    }

    // 2. Positive (0 differing args): `br_if cond, bb_join(a), bb_join(a)` -> direct `jmp`, 0 `select`!
    {
        var f = Func.init("rank3_same_target_0diff", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_join, &.{a}, bb_join, &.{a});
        const p = try f.addBlockParam(gpa, bb_join, .i64);
        _ = try f.addRet(gpa, bb_join, &.{p});
        try verify_mod.verify(gpa, &f);

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                try testing.expect(f.instConst(iid).op != .br_if);
                try testing.expect(f.instConst(iid).op != .select);
            }
        }
    }

    // 3. Positive (2 differing args including f64): legal on BOTH x86_64 and AArch64!
    {
        var f = Func.init("rank3_same_target_2diff_f64", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const fa = try f.addBlockParam(gpa, bb0, .f64);
        const fb = try f.addBlockParam(gpa, bb0, .f64);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_join, &.{ a, fa }, bb_join, &.{ b, fb });

        _ = try f.addBlockParam(gpa, bb_join, .i64);
        const pf = try f.addBlockParam(gpa, bb_join, .f64);
        _ = try f.addRet(gpa, bb_join, &.{pf});
        try verify_mod.verify(gpa, &f);

        const stats = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(stats.if_converted >= 1);
    }

    // 4. Negative (non-selectable `.i128` and `.v128` types & 3 differing args): MUST NOT if-convert!
    inline for (.{ ir.ScalarType.i128, ir.ScalarType.v128 }) |bad_ty| {
        var f = Func.init("rank3_same_target_bad_ty", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, bad_ty);

        const bb0 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const va = try f.addBlockParam(gpa, bb0, bad_ty);
        const vb = try f.addBlockParam(gpa, bb0, bad_ty);
        _ = try f.addBrIf(gpa, bb0, c, bb_join, &.{va}, bb_join, &.{vb});

        const p = try f.addBlockParam(gpa, bb_join, bad_ty);
        _ = try f.addRet(gpa, bb_join, &.{p});
        try verify_mod.verify(gpa, &f);

        const stats = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), stats.if_converted);
        try testing.expectEqual(ir.Opcode.br_if, f.instConst(f.blockConst(bb0).terminator().?).op);
    }

    {
        var f = Func.init("rank3_same_target_3diff", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const a1 = try f.addBlockParam(gpa, bb0, .i64);
        const a2 = try f.addBlockParam(gpa, bb0, .i64);
        const b1 = try f.addBlockParam(gpa, bb0, .i64);
        const b2 = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addBlockParam(gpa, bb0, .i64);
        const c2 = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, c, bb_join, &.{ a1, b1, c1 }, bb_join, &.{ a2, b2, c2 });

        const pa = try f.addBlockParam(gpa, bb_join, .i64);
        const pb = try f.addBlockParam(gpa, bb_join, .i64);
        const pc = try f.addBlockParam(gpa, bb_join, .i64);
        const s1 = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = pa, .b = pb } });
        const s2 = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = s1, .b = pc } });
        _ = try f.addRet(gpa, bb_join, &.{s2});
        try verify_mod.verify(gpa, &f);

        const stats = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), stats.if_converted);
        try testing.expectEqual(ir.Opcode.br_if, f.instConst(f.blockConst(bb0).terminator().?).op);
    }
}

test "Phase 3C Rank 7: uniform block-param elimination and 2-step pipelined derived-IV elimination (with wraparound)" {
    const gpa = testing.allocator;

    // 1. Uniform block-param elimination (`base64Encode` `v204 = iconst 3` pattern):
    //    `bb_loop(i, k)` where `bb0` passes `(0, c3)` and `bb_loop` backedge passes `(i+3, c3)`.
    {
        const buildUniform = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("rank7_uniform_param", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);

                const bb0 = try f.addBlock(alloc);
                const bb_loop = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const len = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                _ = try f.addJmp(alloc, bb0, bb_loop, &.{ c0, c3, c0 });

                const pi = try f.addBlockParam(alloc, bb_loop, .i64);
                const pk = try f.addBlockParam(alloc, bb_loop, .i64);
                const pacc = try f.addBlockParam(alloc, bb_loop, .i64);
                const next_i = try f.appendInst(alloc, bb_loop, .add, .i64, .{ .bin = .{ .a = pi, .b = pk } });
                const next_acc = try f.appendInst(alloc, bb_loop, .add, .i64, .{ .bin = .{ .a = pacc, .b = next_i } });
                const cond = try f.appendInst(alloc, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = len } });
                _ = try f.addBrIf(alloc, bb_loop, cond, bb_loop, &.{ next_i, c3, next_acc }, bb_exit, &.{next_acc});

                const out = try f.addBlockParam(alloc, bb_exit, .i64);
                _ = try f.addRet(alloc, bb_exit, &.{out});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildUniform(gpa);
        defer orig.deinit(gpa);
        var opt = try buildUniform(gpa);
        defer opt.deinit(gpa);

        const stats = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);
        try testing.expect(stats.params_removed >= 1);
        // `bb_loop` must now have only 2 params (`pi`, `pacc`), NOT `pk`!
        try testing.expectEqual(@as(usize, 2), opt.blockConst(ir.BlockId.fromIndex(1)).params.items.len);

        for ([_]u64{ 0, 1, 3, 9, 20 }) |n| {
            try testing.expect(EvalResult.eql(evalSsaFunc(&orig, &.{n}), evalSsaFunc(&opt, &.{n})));
        }
    }

    // 2. Negative uniform block-param test: two edges pass DIFFERENT values -> MUST keep param.
    {
        var f = Func.init("rank7_non_uniform_param", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ c0, c3 });

        const pi = try f.addBlockParam(gpa, bb_loop, .i64);
        const pk = try f.addBlockParam(gpa, bb_loop, .i64);
        const next_i = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = pi, .b = pk } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ next_i, c4 }, bb_exit, &.{next_i});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});
        try verify_mod.verify(gpa, &f);

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 2), f.blockConst(ir.BlockId.fromIndex(1)).params.items.len);
    }

    // 3. Positive 2-step pipelined derived-IV elimination (`crc32cSlice8` / `base64Encode` pattern):
    //    `bb0` passes `(start, start +% 8)`, backedge passes `(p1, p1 +% 8)`.
    //    Includes explicit unsigned 64-bit wraparound test (`start = maxInt(u64) - 5`)!
    {
        const buildPipelined = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("rank7_pipelined_iv", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);

                const bb0 = try f.addBlock(alloc);
                const bb_loop = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const start = try f.addBlockParam(alloc, bb0, .i64);
                const trips = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c8 = try f.addIconst(alloc, bb0, .i64, 8);
                const start_p8 = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = start, .b = c8 } });
                _ = try f.addJmp(alloc, bb0, bb_loop, &.{ start, start_p8, c0, c0 });

                const p0 = try f.addBlockParam(alloc, bb_loop, .i64);
                const p1 = try f.addBlockParam(alloc, bb_loop, .i64);
                const pcnt = try f.addBlockParam(alloc, bb_loop, .i64);
                const pacc = try f.addBlockParam(alloc, bb_loop, .i64);
                const acc1 = try f.appendInst(alloc, bb_loop, .bit_xor, .i64, .{ .bin = .{ .a = pacc, .b = p0 } });
                const acc2 = try f.appendInst(alloc, bb_loop, .add, .i64, .{ .bin = .{ .a = acc1, .b = p1 } });
                const p1_next = try f.appendInst(alloc, bb_loop, .add, .i64, .{ .bin = .{ .a = p1, .b = c8 } });
                const cnt_next = try f.appendInst(alloc, bb_loop, .add, .i64, .{ .bin = .{ .a = pcnt, .b = c1 } });
                const more = try f.appendInst(alloc, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = cnt_next, .b = trips } });
                _ = try f.addBrIf(alloc, bb_loop, more, bb_loop, &.{ p1, p1_next, cnt_next, acc2 }, bb_exit, &.{ p1, acc2 });

                const ep = try f.addBlockParam(alloc, bb_exit, .i64);
                const ea = try f.addBlockParam(alloc, bb_exit, .i64);
                const res = try f.appendInst(alloc, bb_exit, .bit_xor, .i64, .{ .bin = .{ .a = ep, .b = ea } });
                _ = try f.addRet(alloc, bb_exit, &.{res});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildPipelined(gpa);
        defer orig.deinit(gpa);
        var opt = try buildPipelined(gpa);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const gstats = try gvn.run(gpa, &opt, &cfg);
        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);

        try testing.expect(gstats.insts_simplified >= 1);
        // `p1` must be eliminated -> only 3 params remain (`p0`, `pcnt`, `pacc`)!
        try testing.expectEqual(@as(usize, 3), opt.blockConst(ir.BlockId.fromIndex(1)).params.items.len);

        // Exact semantic equivalence including unsigned 64-bit wraparound!
        const cases = [_][2]u64{
            .{ 0, 1 },
            .{ 0, 5 },
            .{ std.math.maxInt(u64) - 5, 4 },
            .{ std.math.maxInt(u64) - 15, 6 },
        };
        for (cases) |c| {
            try testing.expect(EvalResult.eql(evalSsaFunc(&orig, &c), evalSsaFunc(&opt, &c)));
        }
    }

    // 4. Negative 2-step pipelined derived-IV test: init offset `4 != step 8` -> MUST NOT eliminate!
    {
        var f = Func.init("rank7_pipelined_iv_mismatch", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const c8 = try f.addIconst(gpa, bb0, .i64, 8);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ c0, c4 });

        const p0 = try f.addBlockParam(gpa, bb_loop, .i64);
        const p1 = try f.addBlockParam(gpa, bb_loop, .i64);
        const p1_next = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = p1, .b = c8 } });
        const more = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p1_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_loop, more, bb_loop, &.{ p1, p1_next }, bb_exit, &.{p0});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 2), f.blockConst(ir.BlockId.fromIndex(1)).params.items.len);
    }
}

test "Phase 3C Rank 10: gvn demanded-bits shift/or simplification (positive and negative soundness)" {
    const gpa = testing.allocator;

    // 1. Positive (Base64 bit-packing):
    //    `triple = ((zext(b0) << 16) | (zext(b1) << 8)) | zext(b2)`:
    //    - `(triple >> 18) & 0x3f` -> `zext(b0) >> 2` (eliminates `bit_and` AND `b1`/`b2` deps!)
    //    - `triple & 0x3f` -> `zext(b2) & 0x3f`
    //    - `(triple >> 6) & 0x3f` drops `b0 << 16`!
    {
        const buildBase64Bits = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("rank10_base64_pack", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i32);

                const bb0 = try f.addBlock(alloc);
                const b0_8 = try f.addBlockParam(alloc, bb0, .i8);
                const b1_8 = try f.addBlockParam(alloc, bb0, .i8);
                const b2_8 = try f.addBlockParam(alloc, bb0, .i8);

                const b0 = try f.appendInst(alloc, bb0, .zext, .i32, .{ .un = .{ .a = b0_8 } });
                const b1 = try f.appendInst(alloc, bb0, .zext, .i32, .{ .un = .{ .a = b1_8 } });
                const b2 = try f.appendInst(alloc, bb0, .zext, .i32, .{ .un = .{ .a = b2_8 } });

                const c16 = try f.addIconst(alloc, bb0, .i32, 16);
                const c8 = try f.addIconst(alloc, bb0, .i32, 8);
                const c18 = try f.addIconst(alloc, bb0, .i32, 18);
                const c6 = try f.addIconst(alloc, bb0, .i32, 6);
                const c3f = try f.addIconst(alloc, bb0, .i32, 0x3f);

                const s0 = try f.appendInst(alloc, bb0, .shl, .i32, .{ .bin = .{ .a = b0, .b = c16 } });
                const s1 = try f.appendInst(alloc, bb0, .shl, .i32, .{ .bin = .{ .a = b1, .b = c8 } });
                const o01 = try f.appendInst(alloc, bb0, .bit_or, .i32, .{ .bin = .{ .a = s0, .b = s1 } });
                const triple = try f.appendInst(alloc, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = b2 } });

                const t0_sh = try f.appendInst(alloc, bb0, .shr_u, .i32, .{ .bin = .{ .a = triple, .b = c18 } });
                const t0 = try f.appendInst(alloc, bb0, .bit_and, .i32, .{ .bin = .{ .a = t0_sh, .b = c3f } });
                const t2_sh = try f.appendInst(alloc, bb0, .shr_u, .i32, .{ .bin = .{ .a = triple, .b = c6 } });
                const t2 = try f.appendInst(alloc, bb0, .bit_and, .i32, .{ .bin = .{ .a = t2_sh, .b = c3f } });
                const t3 = try f.appendInst(alloc, bb0, .bit_and, .i32, .{ .bin = .{ .a = triple, .b = c3f } });

                const r1 = try f.appendInst(alloc, bb0, .add, .i32, .{ .bin = .{ .a = t0, .b = t2 } });
                const r2 = try f.appendInst(alloc, bb0, .add, .i32, .{ .bin = .{ .a = r1, .b = t3 } });
                _ = try f.addRet(alloc, bb0, &.{r2});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildBase64Bits(gpa);
        defer orig.deinit(gpa);
        var opt = try buildBase64Bits(gpa);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const stats = try gvn.run(gpa, &opt, &cfg);
        try verify_mod.verify(gpa, &opt);
        try testing.expect(stats.insts_simplified >= 3);

        // `s0 = shl(b0, 16)` must be completely dead & DCE'd because `t0` uses `b0 >> 2` directly
        // and `t2`/`t3` dropped `b0 << 16`! And only 2 `bit_and`s remain (`t2` and `t3`, NOT `t0`)!
        var and_count: usize = 0;
        var shl16_count: usize = 0;
        for (opt.blockConst(ir.BlockId.fromIndex(0)).insts.items) |iid| {
            const inst = opt.instConst(iid);
            if (inst.op == .bit_and) and_count += 1;
            if (inst.op == .shl and opt.instConst(inst.data.bin.b).op == .iconst and opt.instConst(inst.data.bin.b).data.imm64 == 16) {
                shl16_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 0), shl16_count);
        try testing.expectEqual(@as(usize, 2), and_count);

        for ([_][3]u64{ .{ 0, 0, 0 }, .{ 0xff, 0xff, 0xff }, .{ 0xab, 0xcd, 0xef }, .{ 0x12, 0x34, 0x56 } }) |args| {
            try testing.expect(EvalResult.eql(evalSsaFunc(&orig, &args), evalSsaFunc(&opt, &args)));
        }
    }

    // 2. Negative soundness test:
    //    - `((a << 16) >> 18)` when `a` is an unmasked `i32` MUST NOT fold to `a >> 2`
    //      (bits `[31:16]` were shifted off!).
    //    - `((a << 8) | b) >> 8` when `b` is an unmasked `i32` MUST NOT drop `b`!
    {
        const buildUnsafe = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("rank10_unsafe_shift_or", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i32);

                const bb0 = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i32);
                const b = try f.addBlockParam(alloc, bb0, .i32);
                const c16 = try f.addIconst(alloc, bb0, .i32, 16);
                const c18 = try f.addIconst(alloc, bb0, .i32, 18);
                const c8 = try f.addIconst(alloc, bb0, .i32, 8);

                const sh16 = try f.appendInst(alloc, bb0, .shl, .i32, .{ .bin = .{ .a = a, .b = c16 } });
                const r1 = try f.appendInst(alloc, bb0, .shr_u, .i32, .{ .bin = .{ .a = sh16, .b = c18 } });

                const sh8 = try f.appendInst(alloc, bb0, .shl, .i32, .{ .bin = .{ .a = a, .b = c8 } });
                const o = try f.appendInst(alloc, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh8, .b = b } });
                const r2 = try f.appendInst(alloc, bb0, .shr_u, .i32, .{ .bin = .{ .a = o, .b = c8 } });

                const sum = try f.appendInst(alloc, bb0, .add, .i32, .{ .bin = .{ .a = r1, .b = r2 } });
                _ = try f.addRet(alloc, bb0, &.{sum});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var orig = try buildUnsafe(gpa);
        defer orig.deinit(gpa);
        var opt = try buildUnsafe(gpa);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &opt, &cfg);
        try verify_mod.verify(gpa, &opt);

        for ([_][2]u64{ .{ 0xffff_ffff, 0xffff_ffff }, .{ 0x1234_5678, 0x8765_4321 }, .{ 0x8000_0001, 0x0000_0100 } }) |args| {
            try testing.expect(EvalResult.eql(evalSsaFunc(&orig, &args), evalSsaFunc(&opt, &args)));
        }
    }
}

test "Phase 3C R1 Defect 3: gvn bit_and peelDemandedOr handles func.insts reallocation without use-after-free" {
    const gpa = testing.allocator;

    const buildNested = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("r1_defect3_gvn_uaf", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i32);

            const bb0 = try f.addBlock(alloc);
            const b0_8 = try f.addBlockParam(alloc, bb0, .i8);
            const b1_8 = try f.addBlockParam(alloc, bb0, .i8);
            const b2_8 = try f.addBlockParam(alloc, bb0, .i8);

            const b0 = try f.appendInst(alloc, bb0, .zext, .i32, .{ .un = .{ .a = b0_8 } });
            const b1 = try f.appendInst(alloc, bb0, .zext, .i32, .{ .un = .{ .a = b1_8 } });
            const b2 = try f.appendInst(alloc, bb0, .zext, .i32, .{ .un = .{ .a = b2_8 } });

            const c16 = try f.addIconst(alloc, bb0, .i32, 16);
            const c8 = try f.addIconst(alloc, bb0, .i32, 8);
            const c6 = try f.addIconst(alloc, bb0, .i32, 6);
            const c3f = try f.addIconst(alloc, bb0, .i32, 0x3f);

            const s0 = try f.appendInst(alloc, bb0, .shl, .i32, .{ .bin = .{ .a = b0, .b = c16 } });
            const s1 = try f.appendInst(alloc, bb0, .shl, .i32, .{ .bin = .{ .a = b1, .b = c8 } });
            const o01 = try f.appendInst(alloc, bb0, .bit_or, .i32, .{ .bin = .{ .a = s0, .b = s1 } });
            const triple = try f.appendInst(alloc, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = b2 } });

            const shifted = try f.appendInst(alloc, bb0, .shr_u, .i32, .{ .bin = .{ .a = triple, .b = c6 } });
            const masked = try f.appendInst(alloc, bb0, .bit_and, .i32, .{ .bin = .{ .a = shifted, .b = c3f } });
            _ = try f.addRet(alloc, bb0, &.{masked});
            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    var orig = try buildNested(gpa);
    defer orig.deinit(gpa);
    var opt = try buildNested(gpa);
    defer opt.deinit(gpa);

    // Force `opt.insts.capacity == opt.insts.items.len` right before `gvn.run` so that
    // `peelDemandedOr` -> `insertInstBefore` is GUARANTEED to reallocate and free (with 0xaa
    // poisoning under `testing.allocator`) the old `opt.insts.items` buffer!
    opt.insts.shrinkAndFree(gpa, opt.insts.items.len);

    var cfg = try Cfg.compute(gpa, &opt);
    defer cfg.deinit(gpa);
    const stats = try gvn.run(gpa, &opt, &cfg);
    try verify_mod.verify(gpa, &opt);
    try testing.expect(stats.insts_simplified >= 1);

    for ([_][3]u64{ .{ 0, 0, 0 }, .{ 0xff, 0xff, 0xff }, .{ 0xab, 0xcd, 0xef }, .{ 0x12, 0x34, 0x56 } }) |args| {
        try testing.expect(EvalResult.eql(evalSsaFunc(&orig, &args), evalSsaFunc(&opt, &args)));
    }
}

test "Phase 4C Rank 4B: intra-block sinkLocalLoads (pos chains & neg barriers/multi-use)" {
    const gpa = testing.allocator;

    // 1. Positive (BLAKE3 quarter-round shape): two early load-chains (sched[0], sched[1])
    //    separated from their consumers by pure arithmetic sink immediately before their
    //    respective consumers while preserving exact evaluation results.
    {
        var f = Func.init("phase4c_rank4b_sink_load_chain", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const slot = try f.addSlot(gpa, .{ .size = 64, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addBlockParam(gpa, bb0, .i32);
        const b0 = try f.addBlockParam(gpa, bb0, .i32);
        const idx0 = try f.addBlockParam(gpa, bb0, .i64);

        const sa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c7 = try f.addIconst(gpa, bb0, .i32, 7);
        const c11 = try f.addIconst(gpa, bb0, .i32, 11);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sa, .val = c7, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const p4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = c4 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p4, .val = c11, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // Early load chain (after stores, before pure arithmetic):
        const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx0, .b = c2 } });
        const ld_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sa, .b = sh } });
        const ld_val = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ld_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        // Intervening pure arithmetic:
        const t1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = a0, .b = b0 } });
        const t2 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = t1, .b = b0 } });
        const t3 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = t2, .b = a0 } });
        // Consumer of `ld_val`:
        const out = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = t3, .b = ld_val } });
        _ = try f.addRet(gpa, bb0, &.{out});
        try verify_mod.verify(gpa, &f);

        const before_r0 = evalSsaFunc(&f, &.{ 5, 9, 0 });
        const before_r1 = evalSsaFunc(&f, &.{ 5, 9, 1 });

        const sunk = try licm.sinkLocalLoads(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(sunk >= 3); // `ld_val`, `ld_ptr`, `sh` all sank!

        const insts = f.blockConst(bb0).insts.items;
        const posOf = struct {
            fn find(list: []const ir.InstId, id: ir.InstId) usize {
                for (list, 0..) |x, idx| {
                    if (x == id) return idx;
                }
                unreachable;
            }
        }.find;
        // `sh`, `ld_ptr`, `ld_val` must all appear AFTER `t3` and right before `out`!
        try testing.expect(posOf(insts, t3) < posOf(insts, sh));
        try testing.expect(posOf(insts, sh) < posOf(insts, ld_ptr));
        try testing.expect(posOf(insts, ld_ptr) < posOf(insts, ld_val));
        try testing.expectEqual(posOf(insts, out) - 1, posOf(insts, ld_val));

        try testing.expect(EvalResult.eql(before_r0, evalSsaFunc(&f, &.{ 5, 9, 0 })));
        try testing.expect(EvalResult.eql(before_r1, evalSsaFunc(&f, &.{ 5, 9, 1 })));
    }

    // 2. Positive: `zext(load i8)` sinks together with its `load` immediately before consumer
    //    so `load` stays immediately adjacent to `zext` (preserving `fused_zext_load`).
    {
        var f = Func.init("phase4c_rank4b_sink_zext_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld } });
        const t1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = x } });
        const t2 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = t1, .b = x } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t2, .b = zx } });
        _ = try f.addRet(gpa, bb0, &.{out});
        try verify_mod.verify(gpa, &f);

        const sunk = try licm.sinkLocalLoads(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 2), sunk);
        const insts = f.blockConst(bb0).insts.items;
        try testing.expectEqual(t2, insts[1]);
        try testing.expectEqual(ld, insts[2]);
        try testing.expectEqual(zx, insts[3]);
        try testing.expectEqual(out, insts[4]);
    }

    // 3. Negative soundness guards: MUST NOT sink a load past:
    //    (a) `store`, (b) `call`, (c) `div_u` (trapping!), (d) `atomic_rmw`, (e) volatile load,
    //    AND MUST NOT sink a volatile/atomic load or multi-use load!
    {
        const BarrierKind = enum { store, call, div_u, atomic_rmw, volatile_load };
        inline for ([_]BarrierKind{ .store, .call, .div_u, .atomic_rmw, .volatile_load }) |bk| {
            var f = Func.init("phase4c_rank4b_neg_barrier", .{ .ptr_bits = 64, .endian = .little });
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i32);
            const bb0 = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb0, .ptr);
            const d = try f.addBlockParam(gpa, bb0, .i32);
            const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
            const c1 = try f.addIconst(gpa, bb0, .i32, 1);
            const barrier_id: ir.InstId = switch (bk) {
                .store => try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } }),
                .call => try f.addCall(gpa, bb0, .i32, .nav, 1, 0, &.{p}),
                .div_u => try f.appendInst(gpa, bb0, .div_u, .i32, .{ .bin = .{ .a = d, .b = c1 } }),
                .atomic_rmw => try f.appendInst(gpa, bb0, .atomic_rmw, .i32, .{ .atomic_rmw = .{ .op = .add, .flags = .{ .align_log2 = 2, .is_atomic = true }, .ptr = p, .val = c1 } }),
                .volatile_load => try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = .{ .align_log2 = 2, .is_volatile = true } } }),
            };
            const out = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld, .b = d } });
            _ = try f.addRet(gpa, bb0, &.{out});
            try verify_mod.verify(gpa, &f);

            const sunk = try licm.sinkLocalLoads(gpa, &f);
            try verify_mod.verify(gpa, &f);
            try testing.expectEqual(@as(u32, 0), sunk);
            // `ld` must still precede `barrier_id`!
            var ld_pos: usize = 0;
            var bar_pos: usize = 0;
            for (f.blockConst(bb0).insts.items, 0..) |x, idx| {
                if (x == ld) ld_pos = idx;
                if (x == barrier_id) bar_pos = idx;
            }
            try testing.expect(ld_pos < bar_pos);
        }

        // Volatile load & multi-use load MUST NOT sink even across pure arithmetic.
        var f2 = Func.init("phase4c_rank4b_neg_vol_multi", .{ .ptr_bits = 64, .endian = .little });
        defer f2.deinit(gpa);
        try f2.addRetType(gpa, .i32);
        const bb0 = try f2.addBlock(gpa);
        const p = try f2.addBlockParam(gpa, bb0, .ptr);
        const d = try f2.addBlockParam(gpa, bb0, .i32);
        const vld = try f2.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = .{ .align_log2 = 2, .is_volatile = true } } });
        const mld = try f2.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        const t = try f2.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = d, .b = d } });
        const s1 = try f2.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = t, .b = vld } });
        const s2 = try f2.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = mld } });
        const s3 = try f2.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s2, .b = mld } });
        _ = try f2.addRet(gpa, bb0, &.{s3});
        try verify_mod.verify(gpa, &f2);

        const sunk = try licm.sinkLocalLoads(gpa, &f2);
        try testing.expectEqual(@as(u32, 0), sunk);
    }
}

test "Phase 5 Rank 5.1: vectorizeFastArmLoop handles shared-latch eq/ne, invariant needle, and multi-pred select chains" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Positive: shared-latch `scanLines` shape (`if (b == '\n') { count += 1; hash = ... }`),
    //    with both v256 (32B) and v128 (16B) and constant needle `'\n'`.
    {
        const buildScanLines = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var base = Func.init("p5_rank51_scan_lines", t64);
                errdefer base.deinit(alloc);
                try base.addRetType(alloc, .i64);
                const bb_entry = try base.addBlock(alloc);
                const bb_hdr = try base.addBlock(alloc);
                const bb_body = try base.addBlock(alloc);
                const bb_slow = try base.addBlock(alloc);
                const bb_latch = try base.addBlock(alloc);
                const bb_exit = try base.addBlock(alloc);

                const p_ptr = try base.addBlockParam(alloc, bb_entry, .ptr);
                const p_len = try base.addBlockParam(alloc, bb_entry, .i64);
                base.param_slice_len[0] = 1;
                const c0 = try base.addIconst(alloc, bb_entry, .i64, 0);
                const c_seed = try base.addIconst(alloc, bb_entry, .i64, 0xcbf29ce484222325);
                const c_prime = try base.addIconst(alloc, bb_entry, .i64, 0x100000001b3);
                _ = try base.addJmp(alloc, bb_entry, bb_hdr, &.{ c0, c_seed, c0 });

                const iv = try base.addBlockParam(alloc, bb_hdr, .i64);
                const h_p = try base.addBlockParam(alloc, bb_hdr, .i64);
                const cnt_p = try base.addBlockParam(alloc, bb_hdr, .i64);
                const has_more = try base.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = p_len } });
                _ = try base.addBrIf(alloc, bb_hdr, has_more, bb_body, &.{}, bb_exit, &.{ h_p, cnt_p });

                const ptr_i = try base.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_ptr, .b = iv } });
                const b = try base.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = ptr_i, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const c_nl = try base.addIconst(alloc, bb_body, .i8, '\n');
                const is_nl = try base.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_nl } });
                _ = try base.addBrIf(alloc, bb_body, is_nl, bb_slow, &.{}, bb_latch, &.{ h_p, cnt_p });

                const c1_s = try base.addIconst(alloc, bb_slow, .i64, 1);
                const cnt1 = try base.appendInst(alloc, bb_slow, .add, .i64, .{ .bin = .{ .a = cnt_p, .b = c1_s } });
                const i_p1 = try base.appendInst(alloc, bb_slow, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_s } });
                const hx = try base.appendInst(alloc, bb_slow, .bit_xor, .i64, .{ .bin = .{ .a = h_p, .b = i_p1 } });
                const h1 = try base.appendInst(alloc, bb_slow, .mul, .i64, .{ .bin = .{ .a = hx, .b = c_prime } });
                _ = try base.addJmp(alloc, bb_slow, bb_latch, &.{ h1, cnt1 });

                const h_m = try base.addBlockParam(alloc, bb_latch, .i64);
                const cnt_m = try base.addBlockParam(alloc, bb_latch, .i64);
                const c1_l = try base.addIconst(alloc, bb_latch, .i64, 1);
                const iv_next = try base.appendInst(alloc, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_l } });
                _ = try base.addJmp(alloc, bb_latch, bb_hdr, &.{ iv_next, h_m, cnt_m });

                const h_out = try base.addBlockParam(alloc, bb_exit, .i64);
                const cnt_out = try base.addBlockParam(alloc, bb_exit, .i64);
                const out_res = try base.appendInst(alloc, bb_exit, .bit_xor, .i64, .{ .bin = .{ .a = h_out, .b = cnt_out } });
                _ = try base.addRet(alloc, bb_exit, &.{out_res});
                try verify_mod.verify(alloc, &base);
                return base;
            }
        }.build;

        var base = try buildScanLines(gpa);
        defer base.deinit(gpa);

        for ([_]u8{ 16, 32 }) |vb| {
            var opt = try buildScanLines(gpa);
            defer opt.deinit(gpa);
            var cfg = try Cfg.compute(gpa, &opt);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &cfg, .{
                .vec_bytes = vb,
                .has_int_minmax = true,
                .has_vselect = true,
            });
            try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
            try verify_mod.verify(gpa, &opt);

            var saw_vmovemask = false;
            var saw_ctz = false;
            for (opt.insts.items) |inst| {
                if (inst.op == .vmovemask) saw_vmovemask = true;
                if (inst.op == .ctz) saw_ctz = true;
            }
            try testing.expect(saw_vmovemask);
            try testing.expect(saw_ctz);

            // Bit-exact differential evaluation across edge lengths & match lane positions.
            const test_lens = [_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 64, 73 };
            for (test_lens) |len| {
                var mem: [128]u8 = @splat('a');
                const positions = [_]usize{ 0, 15, 16, 31, 32, 63 };
                for (positions) |pos| {
                    @memset(&mem, 'x');
                    if (pos < len) mem[pos] = '\n';
                    try testing.expectEqual(
                        evalVecSsa(&base, &mem, &.{ 0, len }),
                        evalVecSsa(&opt, &mem, &.{ 0, len }),
                    );
                }
                @memset(&mem, 'z');
                try testing.expectEqual(
                    evalVecSsa(&base, &mem, &.{ 0, len }),
                    evalVecSsa(&opt, &mem, &.{ 0, len }),
                );
                if (len > 40) {
                    mem[1] = '\n';
                    mem[17] = '\n';
                    mem[33] = '\n';
                    mem[34] = '\n';
                    try testing.expectEqual(
                        evalVecSsa(&base, &mem, &.{ 0, len }),
                        evalVecSsa(&opt, &mem, &.{ 0, len }),
                    );
                }
            }
            if (vb == 16) {
                var cfg_post = try Cfg.compute(gpa, &opt);
                defer cfg_post.deinit(gpa);
                var a64_res = try a64_isel.select(gpa, &opt, &cfg_post, .{});
                defer a64_res.deinit(gpa);
                _ = try mach.splitCriticalEdges(gpa, &a64_res.vfunc);
                var ra = try regalloc.allocate(gpa, &a64_res.vfunc);
                defer ra.deinit(gpa);
            }
        }
    }

    // 2. Positive: loop-invariant `u8` register `needle` (`memchr(data, needle)`) with direct backedge.
    {
        const buildMemchr = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var base = Func.init("p5_rank51_memchr_inv", t64);
                errdefer base.deinit(alloc);
                try base.addRetType(alloc, .i64);
                const bb_entry = try base.addBlock(alloc);
                const bb_hdr = try base.addBlock(alloc);
                const bb_body = try base.addBlock(alloc);
                const bb_found = try base.addBlock(alloc);
                const bb_exit = try base.addBlock(alloc);

                const p_ptr = try base.addBlockParam(alloc, bb_entry, .ptr);
                const p_len = try base.addBlockParam(alloc, bb_entry, .i64);
                const p_needle = try base.addBlockParam(alloc, bb_entry, .i8);
                base.param_slice_len[0] = 1;
                const c0 = try base.addIconst(alloc, bb_entry, .i64, 0);
                _ = try base.addJmp(alloc, bb_entry, bb_hdr, &.{c0});

                const iv = try base.addBlockParam(alloc, bb_hdr, .i64);
                const has_more = try base.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = p_len } });
                _ = try base.addBrIf(alloc, bb_hdr, has_more, bb_body, &.{}, bb_exit, &.{p_len});

                const ptr_i = try base.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_ptr, .b = iv } });
                const b = try base.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = ptr_i, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const c1 = try base.addIconst(alloc, bb_body, .i64, 1);
                const iv_next = try base.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                const is_ne = try base.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = p_needle } });
                _ = try base.addBrIf(alloc, bb_body, is_ne, bb_hdr, &.{iv_next}, bb_found, &.{});

                _ = try base.addJmp(alloc, bb_found, bb_exit, &.{iv});

                const res = try base.addBlockParam(alloc, bb_exit, .i64);
                _ = try base.addRet(alloc, bb_exit, &.{res});
                try verify_mod.verify(alloc, &base);
                return base;
            }
        }.build;

        var base = try buildMemchr(gpa);
        defer base.deinit(gpa);
        var opt = try buildMemchr(gpa);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{
            .vec_bytes = 32,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
        try verify_mod.verify(gpa, &opt);

        var mem: [96]u8 = @splat(0x41);
        mem[0] = 0x00;
        mem[31] = 0x80;
        mem[50] = 0xff;
        mem[70] = '\n';
        for ([_]u64{ 0x00, 0x80, 0xff, '\n', 0x55 }) |needle| {
            try testing.expectEqual(
                evalVecSsa(&base, &mem, &.{ 0, 80, needle }),
                evalVecSsa(&opt, &mem, &.{ 0, 80, needle }),
            );
        }
    }

    // 3. Positive: multi-predicate `json_escape_scan` chain (`b < 0x20 or b == '"' or b == '\\'`)
    //    with trailing `select`-folded `jmp latch(select(...))`.
    {
        const buildJsonEsc = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var base = Func.init("p5_rank51_json_escape", t64);
                errdefer base.deinit(alloc);
                try base.addRetType(alloc, .i64);
                const bb_entry = try base.addBlock(alloc);
                const bb_hdr = try base.addBlock(alloc);
                const bb_b1 = try base.addBlock(alloc);
                const bb_b2 = try base.addBlock(alloc);
                const bb_b3 = try base.addBlock(alloc);
                const bb_slow = try base.addBlock(alloc);
                const bb_latch = try base.addBlock(alloc);
                const bb_exit = try base.addBlock(alloc);

                const p_ptr = try base.addBlockParam(alloc, bb_entry, .ptr);
                const p_len = try base.addBlockParam(alloc, bb_entry, .i64);
                base.param_slice_len[0] = 1;
                const c0 = try base.addIconst(alloc, bb_entry, .i64, 0);
                _ = try base.addJmp(alloc, bb_entry, bb_hdr, &.{ c0, c0 });

                const iv = try base.addBlockParam(alloc, bb_hdr, .i64);
                const cnt = try base.addBlockParam(alloc, bb_hdr, .i64);
                const has_more = try base.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = p_len } });
                _ = try base.addBrIf(alloc, bb_hdr, has_more, bb_b1, &.{}, bb_exit, &.{cnt});

                const ptr_i = try base.appendInst(alloc, bb_b1, .ptr_add, .ptr, .{ .bin = .{ .a = p_ptr, .b = iv } });
                const b = try base.appendInst(alloc, bb_b1, .load, .i8, .{ .load = .{ .ptr = ptr_i, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const c_32 = try base.addIconst(alloc, bb_b1, .i8, 0x20);
                const is_ctrl = try base.appendInst(alloc, bb_b1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b, .b = c_32 } });
                _ = try base.addBrIf(alloc, bb_b1, is_ctrl, bb_slow, &.{}, bb_b2, &.{});

                const c_q = try base.addIconst(alloc, bb_b2, .i8, '"');
                const is_q = try base.appendInst(alloc, bb_b2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_q } });
                _ = try base.addBrIf(alloc, bb_b2, is_q, bb_slow, &.{}, bb_b3, &.{});

                const c_bs = try base.addIconst(alloc, bb_b3, .i8, '\\');
                const is_bs = try base.appendInst(alloc, bb_b3, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_bs } });
                const c1_3 = try base.addIconst(alloc, bb_b3, .i64, 1);
                const cnt_p1 = try base.appendInst(alloc, bb_b3, .add, .i64, .{ .bin = .{ .a = cnt, .b = c1_3 } });
                const sel = try base.appendInst(alloc, bb_b3, .select, .i64, .{ .select = .{ .cond = is_bs, .t = cnt_p1, .f = cnt } });
                _ = try base.addJmp(alloc, bb_b3, bb_latch, &.{sel});

                const c1_s = try base.addIconst(alloc, bb_slow, .i64, 1);
                const cnt_s = try base.appendInst(alloc, bb_slow, .add, .i64, .{ .bin = .{ .a = cnt, .b = c1_s } });
                _ = try base.addJmp(alloc, bb_slow, bb_latch, &.{cnt_s});

                const cnt_m = try base.addBlockParam(alloc, bb_latch, .i64);
                const c1_l = try base.addIconst(alloc, bb_latch, .i64, 1);
                const iv_next = try base.appendInst(alloc, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_l } });
                _ = try base.addJmp(alloc, bb_latch, bb_hdr, &.{ iv_next, cnt_m });

                const out_c = try base.addBlockParam(alloc, bb_exit, .i64);
                _ = try base.addRet(alloc, bb_exit, &.{out_c});
                try verify_mod.verify(alloc, &base);
                return base;
            }
        }.build;

        var base = try buildJsonEsc(gpa);
        defer base.deinit(gpa);

        for ([_]u8{ 16, 32 }) |vb| {
            var opt = try buildJsonEsc(gpa);
            defer opt.deinit(gpa);
            var cfg = try Cfg.compute(gpa, &opt);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &cfg, .{
                .vec_bytes = vb,
                .has_int_minmax = true,
                .has_vselect = true,
            });
            try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
            try verify_mod.verify(gpa, &opt);

            var mem: [256]u8 = undefined;
            for (0..256) |idx| mem[idx] = @intCast(idx);
            for ([_]usize{ 0, 1, 15, 16, 17, 31, 32, 33, 64, 128, 256 }) |len| {
                try testing.expectEqual(
                    evalVecSsa(&base, &mem, &.{ 0, len }),
                    evalVecSsa(&opt, &mem, &.{ 0, len }),
                );
            }
            @memset(&mem, 0x80);
            mem[0] = 'a';
            mem[31] = '"';
            mem[32] = '\\';
            mem[63] = 0x1f;
            mem[64] = 0x20;
            mem[95] = 0x00;
            mem[96] = 0xff;
            try testing.expectEqual(
                evalVecSsa(&base, &mem, &.{ 0, 110 }),
                evalVecSsa(&opt, &mem, &.{ 0, 110 }),
            );
            if (vb == 16) {
                var cfg_post = try Cfg.compute(gpa, &opt);
                defer cfg_post.deinit(gpa);
                var a64_res = try a64_isel.select(gpa, &opt, &cfg_post, .{});
                defer a64_res.deinit(gpa);
                _ = try mach.splitCriticalEdges(gpa, &a64_res.vfunc);
                var ra = try regalloc.allocate(gpa, &a64_res.vfunc);
                defer ra.deinit(gpa);
            }
        }
    }

    // 4. Negative soundness guard: shared latch containing a side-effecting `store` MUST NOT vectorize.
    {
        var f = Func.init("p5_rank51_neg_store_latch", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_ptr = try f.addBlockParam(gpa, bb_entry, .ptr);
        const p_len = try f.addBlockParam(gpa, bb_entry, .i64);
        const p_dst = try f.addBlockParam(gpa, bb_entry, .ptr);
        f.param_slice_len[0] = 1;
        const c0 = try f.addIconst(gpa, bb_entry, .i64, 0);
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cnt = try f.addBlockParam(gpa, bb_hdr, .i64);
        const has_more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = p_len } });
        _ = try f.addBrIf(gpa, bb_hdr, has_more, bb_body, &.{}, bb_exit, &.{cnt});

        const ptr_i = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_ptr, .b = iv } });
        const b = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = ptr_i, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const c_nl = try f.addIconst(gpa, bb_body, .i8, '\n');
        const is_nl = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_nl } });
        _ = try f.addBrIf(gpa, bb_body, is_nl, bb_slow, &.{}, bb_latch, &.{cnt});

        const c1_s = try f.addIconst(gpa, bb_slow, .i64, 1);
        const cnt1 = try f.appendInst(gpa, bb_slow, .add, .i64, .{ .bin = .{ .a = cnt, .b = c1_s } });
        _ = try f.addJmp(gpa, bb_slow, bb_latch, &.{cnt1});

        const cnt_m = try f.addBlockParam(gpa, bb_latch, .i64);
        _ = try f.appendInst(gpa, bb_latch, .store, .void, .{ .store = .{ .ptr = p_dst, .val = cnt_m, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const c1_l = try f.addIconst(gpa, bb_latch, .i64, 1);
        const iv_next = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_l } });
        _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{ iv_next, cnt_m });

        const out_c = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out_c});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 32,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 0), st.fast_arms_vectorized);
    }
}

test "Phase 5 Rank 5.3B: provably disjoint contiguous scalar copy coalescing (pos & neg)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Positive: 16x scalar i32 copy from entry param into local stack slot
    //    (BLAKE3 `m[i] = readInt(u32, block[4*i..])` shape!) coalesces to 2x v256 or 4x v128!
    for ([_]u8{ 16, 32 }) |vb| {
        var f = Func.init("p5_rank53_coalesce_b3", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const ss0 = try f.addSlot(gpa, .{ .size = 64, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dst = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss0, .off = 0 } });
        for (0..16) |i| {
            const off_c = try f.addIconst(gpa, bb0, .i64, i * 4);
            const sp = if (i == 0) src else try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = off_c } });
            const dp = if (i == 0) dst else try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off_c } });
            const v = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dp, .val = v, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        }
        const check_v = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = dst, .off = 60, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{check_v});
        try verify_mod.verify(gpa, &f);

        const coalesced = try vec_loop.coalesceContiguousCopies(gpa, &f, vb);
        try verify_mod.verify(gpa, &f);
        try testing.expect(coalesced > 0);

        var vec_loads: u32 = 0;
        var vec_stores: u32 = 0;
        const want_ty: ir.ScalarType = if (vb == 32) .v256 else .v128;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load and inst.ty == want_ty) vec_loads += 1;
            if (inst.op == .store and f.instConst(inst.data.store.val).ty == want_ty) vec_stores += 1;
        }
        const want_cnt: u32 = if (vb == 32) 2 else 4;
        try testing.expectEqual(want_cnt, vec_loads);
        try testing.expectEqual(want_cnt, vec_stores);
    }

    // 2. Negative: potentially aliasing entry params OR overlapping same-slot copy
    //    MUST NOT coalesce!
    {
        var f = Func.init("p5_rank53_neg_alias", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        for (0..8) |i| {
            const v = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = src, .off = @intCast(i * 4), .flags = ir.MemFlags.fromAlign(1) } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = v, .off = @intCast(i * 4), .flags = ir.MemFlags.fromAlign(1) } });
        }
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), try vec_loop.coalesceContiguousCopies(gpa, &f, 32));
    }
    {
        var f = Func.init("p5_rank53_neg_overlap_slot", t64);
        defer f.deinit(gpa);
        const ss0 = try f.addSlot(gpa, .{ .size = 64, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss0, .off = 0 } });
        for (0..4) |i| {
            const v = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = base, .off = @intCast(i * 4), .flags = ir.MemFlags.fromAlign(4) } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = v, .off = @intCast((i + 1) * 4), .flags = ir.MemFlags.fromAlign(4) } });
        }
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), try vec_loop.coalesceContiguousCopies(gpa, &f, 16));
    }
}

test "Phase 5 Rank 5.4B: strengthReduceScaledIvs eliminates shl/mul on counted IVs (pos & neg)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Positive: bottom-tested BLAKE3-like loop (`r = 0; do { use(r << 4); r += 1; } while (r < 7)`).
    //    Replaces `r` with `r_off` (`0..112` step `+16`) and eliminates `shl` completely!
    {
        const buildLoop = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("p5_rank54b_scaled_iv", t64);
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i64);
                const bb0 = try f.addBlock(alloc);
                const bb_loop = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                _ = try f.addJmp(alloc, bb0, bb_loop, &.{ c0, c0 });

                const r = try f.addBlockParam(alloc, bb_loop, .i64);
                const acc = try f.addBlockParam(alloc, bb_loop, .i64);
                const c4 = try f.addIconst(alloc, bb_loop, .i64, 4);
                const r_off = try f.appendInst(alloc, bb_loop, .shl, .i64, .{ .bin = .{ .a = r, .b = c4 } });
                const acc1 = try f.appendInst(alloc, bb_loop, .add, .i64, .{ .bin = .{ .a = acc, .b = r_off } });
                const c1 = try f.addIconst(alloc, bb_loop, .i64, 1);
                const r_next = try f.appendInst(alloc, bb_loop, .add, .i64, .{ .bin = .{ .a = r, .b = c1 } });
                const c7 = try f.addIconst(alloc, bb_loop, .i64, 7);
                const cmp = try f.appendInst(alloc, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = r_next, .b = c7 } });
                _ = try f.addBrIf(alloc, bb_loop, cmp, bb_loop, &.{ r_next, acc1 }, bb_exit, &.{acc1});

                const res = try f.addBlockParam(alloc, bb_exit, .i64);
                _ = try f.addRet(alloc, bb_exit, &.{res});
                try verify_mod.verify(alloc, &f);
                return f;
            }
        }.build;

        var base = try buildLoop(gpa);
        defer base.deinit(gpa);
        var opt = try buildLoop(gpa);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const reduced = try licm.strengthReduceScaledIvs(gpa, &opt, &cfg);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), reduced);

        // `shl` must have been removed from `bb_loop`!
        for (opt.blockConst(ir.BlockId.fromIndex(1)).insts.items) |iid| {
            try testing.expect(opt.instConst(iid).op != .shl);
        }
        // Must evaluate bit-exact (`0 + 16 + 32 + 48 + 64 + 80 + 96 = 336`).
        try testing.expect(EvalResult.eql(evalSsaFunc(&base, &.{}), evalSsaFunc(&opt, &.{})));
    }

    // 2. Negative: unscaled use of `r` (e.g. `acc += r` in addition to `r << 4`) MUST NOT transform!
    {
        var f = Func.init("p5_rank54b_neg_unscaled", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ c0, c0 });
        const r = try f.addBlockParam(gpa, bb_loop, .i64);
        const acc = try f.addBlockParam(gpa, bb_loop, .i64);
        const c4 = try f.addIconst(gpa, bb_loop, .i64, 4);
        const r_off = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = r, .b = c4 } });
        const t = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = acc, .b = r_off } });
        const acc1 = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = t, .b = r } });
        const c1 = try f.addIconst(gpa, bb_loop, .i64, 1);
        const r_next = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = r, .b = c1 } });
        const c7 = try f.addIconst(gpa, bb_loop, .i64, 7);
        const cmp = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = r_next, .b = c7 } });
        _ = try f.addBrIf(gpa, bb_loop, cmp, bb_loop, &.{ r_next, acc1 }, bb_exit, &.{acc1});
        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.strengthReduceScaledIvs(gpa, &f, &cfg));
    }

    // 3. Negative: overflow guard (`limit_c * scale` exceeds `i32` unsigned range) MUST NOT transform!
    {
        var f = Func.init("p5_rank54b_neg_ovf", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ c0, c0 });
        const r = try f.addBlockParam(gpa, bb_loop, .i32);
        const acc = try f.addBlockParam(gpa, bb_loop, .i32);
        const c4 = try f.addIconst(gpa, bb_loop, .i32, 4);
        const r_off = try f.appendInst(gpa, bb_loop, .shl, .i32, .{ .bin = .{ .a = r, .b = c4 } });
        const acc1 = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = acc, .b = r_off } });
        const c1 = try f.addIconst(gpa, bb_loop, .i32, 1);
        const r_next = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = r, .b = c1 } });
        const c_big = try f.addIconst(gpa, bb_loop, .i32, 0x2000_0000); // * 16 overflows u32!
        const cmp = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = r_next, .b = c_big } });
        _ = try f.addBrIf(gpa, bb_loop, cmp, bb_loop, &.{ r_next, acc1 }, bb_exit, &.{acc1});
        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.strengthReduceScaledIvs(gpa, &f, &cfg));
    }

    // 4. Phase 5 Round-1 Adversarial Review Defect 1 regressions (3 sub-cases):
    //    (a) Non-exiting inner `if (iv == 3)` compare MUST NOT be mistaken for a loop-exit bound.
    {
        var f = Func.init("p5_r1_defect1a_non_exiting_cmp", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_stop = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const c4 = try f.addIconst(gpa, bb_hdr, .i64, 4);
        const scaled = try f.appendInst(gpa, bb_hdr, .shl, .i64, .{ .bin = .{ .a = iv, .b = c4 } });
        const acc1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = scaled } });
        const c3 = try f.addIconst(gpa, bb_hdr, .i64, 3);
        const inner_cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = iv, .b = c3 } });
        // Non-exiting branch: BOTH successors stay inside the loop!
        _ = try f.addBrIf(gpa, bb_hdr, inner_cmp, bb_then, &.{}, bb_latch, &.{acc1});

        const c99 = try f.addIconst(gpa, bb_then, .i64, 99);
        const acc2 = try f.appendInst(gpa, bb_then, .add, .i64, .{ .bin = .{ .a = acc1, .b = c99 } });
        _ = try f.addJmp(gpa, bb_then, bb_latch, &.{acc2});

        const acc_m = try f.addBlockParam(gpa, bb_latch, .i64);
        const c1 = try f.addIconst(gpa, bb_latch, .i64, 1);
        const iv_next = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const exit_cmp = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = acc_m, .b = p_stop } });
        _ = try f.addBrIf(gpa, bb_latch, exit_cmp, bb_hdr, &.{ iv_next, acc_m }, bb_exit, &.{acc_m});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.strengthReduceScaledIvs(gpa, &f, &cfg));
    }

    //    (b) Lower-bounding `while (iv >= 10)` (`stay_cond == .uge`, wraps through maxInt!) MUST NOT transform.
    {
        var f = Func.init("p5_r1_defect1b_lower_bound_uge", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const c10 = try f.addIconst(gpa, bb0, .i32, 10);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c10, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i32);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const c4 = try f.addIconst(gpa, bb_hdr, .i32, 4);
        const scaled = try f.appendInst(gpa, bb_hdr, .shl, .i32, .{ .bin = .{ .a = iv, .b = c4 } });
        const acc1 = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = acc, .b = scaled } });
        const c1 = try f.addIconst(gpa, bb_hdr, .i32, 1);
        const iv_next = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
        const c10_cmp = try f.addIconst(gpa, bb_hdr, .i32, 10);
        const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = iv_next, .b = c10_cmp } });
        _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_hdr, &.{ iv_next, acc1 }, bb_exit, &.{acc1});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.strengthReduceScaledIvs(gpa, &f, &cfg));
    }

    //    (c) Post-increment `do { ...; iv += 1; } while (iv != 0)` with `init_c == 0` wraps around
    //        all 2^32 values (never exits on iter 0!) -> MUST NOT transform.
    {
        var f = Func.init("p5_r1_defect1c_postinc_ne_zero", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i32);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const c4 = try f.addIconst(gpa, bb_hdr, .i32, 4);
        const scaled = try f.appendInst(gpa, bb_hdr, .shl, .i32, .{ .bin = .{ .a = iv, .b = c4 } });
        const acc1 = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = acc, .b = scaled } });
        const c1 = try f.addIconst(gpa, bb_hdr, .i32, 1);
        const iv_next = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
        const c0_cmp = try f.addIconst(gpa, bb_hdr, .i32, 0);
        const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = iv_next, .b = c0_cmp } });
        _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_hdr, &.{ iv_next, acc1 }, bb_exit, &.{acc1});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectEqual(@as(u32, 0), try licm.strengthReduceScaledIvs(gpa, &f, &cfg));
    }
}

test "Phase 5 Round-1 Adversarial Review Defect 2 & 3: slow_bb > 8 params in vectorizeFastArmLoop and maxInt(i64) offset in coalesceContiguousCopies" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Defect 2: `slow_bb` has 10 block parameters (> MAX_FAST_ARM_PARAMS = 8) on a shared-latch
    // fast-arm loop -> MUST NOT assert/overflow a fixed stack buffer!
    {
        var f = Func.init("p5_r1_defect2_slow_10_params", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_slow = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_ptr = try f.addBlockParam(gpa, bb_entry, .ptr);
        const p_len = try f.addBlockParam(gpa, bb_entry, .i64);
        f.param_slice_len[0] = 1;
        const c0 = try f.addIconst(gpa, bb_entry, .i64, 0);
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cnt = try f.addBlockParam(gpa, bb_hdr, .i64);
        const has_more = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = p_len } });
        _ = try f.addBrIf(gpa, bb_hdr, has_more, bb_body, &.{}, bb_exit, &.{cnt});

        const ptr_i = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_ptr, .b = iv } });
        const b = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = ptr_i, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const c_nl = try f.addIconst(gpa, bb_body, .i8, '\n');
        const is_nl = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b, .b = c_nl } });
        var slow_args: [10]ir.InstId = undefined;
        for (0..10) |si| {
            slow_args[si] = try f.addIconst(gpa, bb_body, .i64, si + 1);
        }
        _ = try f.addBrIf(gpa, bb_body, is_nl, bb_slow, &slow_args, bb_latch, &.{cnt});

        var acc = cnt;
        for (0..10) |_| {
            const sp = try f.addBlockParam(gpa, bb_slow, .i64);
            acc = try f.appendInst(gpa, bb_slow, .add, .i64, .{ .bin = .{ .a = acc, .b = sp } });
        }
        _ = try f.addJmp(gpa, bb_slow, bb_latch, &.{acc});

        const cnt_m = try f.addBlockParam(gpa, bb_latch, .i64);
        const c1_l = try f.addIconst(gpa, bb_latch, .i64, 1);
        const iv_next = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = iv, .b = c1_l } });
        _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{ iv_next, cnt_m });

        const out_c = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out_c});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 32,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
        try verify_mod.verify(gpa, &f);
    }

    // Defect 3: `ptr_add(base, maxInt(i64) - 3)` in `coalesceContiguousCopies` MUST NOT
    // trigger signed `i64` addition overflow panic!
    {
        var f = Func.init("p5_r1_defect3_max_i64_off", t64);
        defer f.deinit(gpa);
        const ss0 = try f.addSlot(gpa, .{ .size = 64, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dst = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss0, .off = 0 } });
        const c_huge0 = try f.addIconst(gpa, bb0, .i64, @intCast(std.math.maxInt(i64) - 3));
        const sp0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = c_huge0 } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sp0, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = v0, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        const c_huge1 = try f.addIconst(gpa, bb0, .i64, @intCast(std.math.maxInt(i64) - 3));
        const sp1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = c_huge1 } });
        const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sp1, .off = 4, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = v1, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), try vec_loop.coalesceContiguousCopies(gpa, &f, 32));
    }
}

test "Wave F1: vec_loop signed i32/i64 IVs, sext/zext unwrapping, negative & INT32_MAX bounds, and alias safety" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 2,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
        .has_vshift = true,
    };

    // 1. Signed `i32` IV with `sext(iv -> i64)` (C `for (int i = start; i < len; i++) dst[i] = a[i] * b[i]`).
    {
        const buildSignedFmul = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("signed_i32_fmul", .{});
                errdefer f.deinit(alloc);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const dst = try f.addBlockParam(alloc, bb0, .ptr);
                const src0 = try f.addBlockParam(alloc, bb0, .ptr);
                const src1 = try f.addBlockParam(alloc, bb0, .ptr);
                const start_i = try f.addBlockParam(alloc, bb0, .i32);
                const limit_i = try f.addBlockParam(alloc, bb0, .i32);
                const c1 = try f.addIconst(alloc, bb0, .i32, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{start_i});

                const iv = try f.addBlockParam(alloc, bb_hdr, .i32);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = limit_i } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const iv64 = try f.appendInst(alloc, bb_body, .sext, .i64, .{ .un = .{ .a = iv } });
                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2 } });
                const p0 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src0, .b = off } });
                const p1 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src1, .b = off } });
                const pd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off } });
                const a = try f.appendInst(alloc, bb_body, .load, .f32, .{ .load = .{ .ptr = p0, .off = 0, .flags = MemFlags.fromAlign(4) } });
                const b = try f.appendInst(alloc, bb_body, .load, .f32, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(4) } });
                const prod = try f.appendInst(alloc, bb_body, .fmul, .f32, .{ .bin = .{ .a = a, .b = b } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = prod, .off = 0, .flags = MemFlags.fromAlign(4) } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{next_iv});

                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };

        var orig = try buildSignedFmul.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildSignedFmul.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        // Test disjoint, in-place, overlapping (+1 and -1), negative `len`, and negative `start_i` crossing 0!
        var base_mem: [1024]u8 = @splat(0);
        for (0..256) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.25;
            writeScalarMem(&base_mem, i * 4, .f32, @as(u32, @bitCast(v)));
        }

        const Case = struct { dst: u64, s0: u64, s1: u64, start: i32, lim: i32 };
        const cases = [_]Case{
            .{ .dst = 0, .s0 = 256, .s1 = 512, .start = 0, .lim = -5 },
            .{ .dst = 0, .s0 = 256, .s1 = 512, .start = 0, .lim = 0 },
            .{ .dst = 0, .s0 = 256, .s1 = 512, .start = 0, .lim = 1 },
            .{ .dst = 0, .s0 = 256, .s1 = 512, .start = 0, .lim = 7 },
            .{ .dst = 0, .s0 = 256, .s1 = 512, .start = 0, .lim = 8 },
            .{ .dst = 0, .s0 = 256, .s1 = 512, .start = 0, .lim = 17 },
            .{ .dst = 0, .s0 = 256, .s1 = 512, .start = 0, .lim = 35 },
            // Negative start crossing 0 (base pointers shifted +64 bytes so index -16..15 is in bounds)
            .{ .dst = 64, .s0 = 320, .s1 = 576, .start = -16, .lim = 17 },
            // In-place `dst == src0`
            .{ .dst = 256, .s0 = 256, .s1 = 512, .start = 0, .lim = 19 },
            // Overlapping `dst == src0 + 4` (+1 element) and `dst == src0 - 4` (-1 element)
            .{ .dst = 260, .s0 = 256, .s1 = 512, .start = 0, .lim = 19 },
            .{ .dst = 252, .s0 = 256, .s1 = 512, .start = 0, .lim = 19 },
        };
        for (cases) |tc| {
            var mem_orig = base_mem;
            var mem_opt = base_mem;
            const s_u: u64 = @as(u32, @bitCast(tc.start));
            const l_u: u64 = @as(u32, @bitCast(tc.lim));
            _ = evalVecSsa(&orig, &mem_orig, &.{ tc.dst, tc.s0, tc.s1, s_u, l_u });
            _ = evalVecSsa(&opt, &mem_opt, &.{ tc.dst, tc.s0, tc.s1, s_u, l_u });
            try testing.expectEqualSlices(u8, &mem_orig, &mem_opt);
        }
    }

    // 2. Signed `i32` IV with `zext(iv -> i64)` MUST guard `iv_in >= 0` so negative `iv_in`
    //    falls back to scalar (rather than jumping by 2^32 at 0), and positive `iv_in` vectorizes.
    {
        var orig = Func.init("signed_i32_zext_idx", .{});
        defer orig.deinit(gpa);
        const bb0 = try orig.addBlock(gpa);
        const bb_hdr = try orig.addBlock(gpa);
        const bb_body = try orig.addBlock(gpa);
        const bb_exit = try orig.addBlock(gpa);
        const dst = try orig.addBlockParam(gpa, bb0, .ptr);
        const src = try orig.addBlockParam(gpa, bb0, .ptr);
        const start_i = try orig.addBlockParam(gpa, bb0, .i32);
        const limit_i = try orig.addBlockParam(gpa, bb0, .i32);
        const c1 = try orig.addIconst(gpa, bb0, .i32, 1);
        const c2 = try orig.addIconst(gpa, bb0, .i64, 2);
        const ck = try orig.addIconst(gpa, bb0, .i32, 7);
        _ = try orig.addJmp(gpa, bb0, bb_hdr, &.{start_i});

        const iv = try orig.addBlockParam(gpa, bb_hdr, .i32);
        const cond = try orig.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = limit_i } });
        _ = try orig.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const iv64 = try orig.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = iv } });
        const off = try orig.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2 } });
        const ps = try orig.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = off } });
        const pd = try orig.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off } });
        const v = try orig.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = ps, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const sum = try orig.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = v, .b = ck } });
        _ = try orig.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = sum, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const next_iv = try orig.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try orig.addJmp(gpa, bb_body, bb_hdr, &.{next_iv});
        _ = try orig.addRet(gpa, bb_exit, &.{});

        var c = try Cfg.compute(gpa, &orig);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &orig, &c, vc);
        try verify_mod.verify(gpa, &orig);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        // Verify `vec_entry` contains an `sge` non-negative guard on `start_i`.
        var saw_sge = false;
        for (orig.insts.items) |inst| {
            if (inst.op == .icmp and inst.data.icmp.cond == .sge) saw_sge = true;
        }
        try testing.expect(saw_sge);

        // Also test `limit == INT32_MAX`, `start == INT32_MAX - 10` (wrap-free!).
        var mem: [256]u8 = @splat(0);
        for (0..32) |i| writeScalarMem(&mem, 128 + i * 4, .i32, @intCast(i * 3));
        _ = evalVecSsa(&orig, &mem, &.{ 0, 128, 0, 19 });
        for (0..19) |i| {
            try testing.expectEqual(@as(u32, @intCast(i * 3 + 7)), std.mem.readInt(u32, mem[i * 4 ..][0..4], .little));
        }
    }

    // 3. Signed `i32` IV reaching `INT32_MAX` (`start = INT32_MAX - 10, limit = INT32_MAX`):
    //    must execute exact 10 iterations without signed `i32` overflow.
    {
        var orig = Func.init("signed_i32_int32_max_red", .{});
        defer orig.deinit(gpa);
        try orig.addRetType(gpa, .i32);
        const bb0 = try orig.addBlock(gpa);
        const bb_hdr = try orig.addBlock(gpa);
        const bb_body = try orig.addBlock(gpa);
        const bb_exit = try orig.addBlock(gpa);
        const base = try orig.addBlockParam(gpa, bb0, .ptr);
        const start_i = try orig.addBlockParam(gpa, bb0, .i32);
        const limit_i = try orig.addBlockParam(gpa, bb0, .i32);
        const c0 = try orig.addIconst(gpa, bb0, .i32, 0);
        const c1 = try orig.addIconst(gpa, bb0, .i32, 1);
        _ = try orig.addJmp(gpa, bb0, bb_hdr, &.{ start_i, c0 });

        const iv = try orig.addBlockParam(gpa, bb_hdr, .i32);
        const acc = try orig.addBlockParam(gpa, bb_hdr, .i32);
        const cond = try orig.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = limit_i } });
        _ = try orig.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const iv64 = try orig.appendInst(gpa, bb_body, .sext, .i64, .{ .un = .{ .a = iv } });
        const p = try orig.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = iv64 } });
        const b = try orig.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const bx = try orig.appendInst(gpa, bb_body, .zext, .i32, .{ .un = .{ .a = b } });
        const next_acc = try orig.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = bx } });
        const next_iv = try orig.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try orig.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

        const out = try orig.addBlockParam(gpa, bb_exit, .i32);
        _ = try orig.addRet(gpa, bb_exit, &.{out});

        var opt = Func.init("signed_i32_int32_max_red_opt", .{});
        defer opt.deinit(gpa);
        // Build identical copy by running vec_loop on `orig` after computing reference? Wait: test directly.
        var c = try Cfg.compute(gpa, &orig);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &orig, &c, vc);
        try verify_mod.verify(gpa, &orig);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);

        var mem: [64]u8 = @splat(0);
        var expected: u32 = 0;
        for (0..10) |i| {
            mem[i] = @intCast(i + 1);
            expected += @intCast(i + 1);
        }
        const start_val: i32 = std.math.maxInt(i32) - 10;
        const limit_val: i32 = std.math.maxInt(i32);
        // `base` = 0 -% start_val so `base +% sext(start_val + k) == k` in flat 64-bit memory!
        const fake_base: u64 = @as(u64, 0) -% @as(u64, @intCast(start_val));
        const got = evalVecSsa(&orig, &mem, &.{ fake_base, @as(u32, @bitCast(start_val)), @as(u32, @bitCast(limit_val)) });
        try testing.expectEqual(@as(u64, expected), got);
    }
}

test "Wave F1: vec_loop multi-store elementwise maps (butterflies 2-store + aliasing fallback)" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 2,
        .has_float_vec = true,
    };

    const buildButterflies = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("butterflies_f32", .{});
            errdefer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const v1 = try f.addBlockParam(alloc, bb0, .ptr);
            const v2 = try f.addBlockParam(alloc, bb0, .ptr);
            const len = try f.addBlockParam(alloc, bb0, .i32);
            const c0 = try f.addIconst(alloc, bb0, .i32, 0);
            const c1 = try f.addIconst(alloc, bb0, .i32, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const iv = try f.addBlockParam(alloc, bb_hdr, .i32);
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = len } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            const iv64 = try f.appendInst(alloc, bb_body, .sext, .i64, .{ .un = .{ .a = iv } });
            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2 } });
            const p1 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = v1, .b = off } });
            const p2 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = v2, .b = off } });
            const a = try f.appendInst(alloc, bb_body, .load, .f32, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const b = try f.appendInst(alloc, bb_body, .load, .f32, .{ .load = .{ .ptr = p2, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const diff = try f.appendInst(alloc, bb_body, .fsub, .f32, .{ .bin = .{ .a = a, .b = b } });
            const sum = try f.appendInst(alloc, bb_body, .fadd, .f32, .{ .bin = .{ .a = a, .b = b } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = p1, .val = sum, .off = 0, .flags = MemFlags.fromAlign(4) } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = p2, .val = diff, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const next_iv = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{next_iv});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }
    };

    var orig = try buildButterflies.build(gpa);
    defer orig.deinit(gpa);
    var opt = try buildButterflies.build(gpa);
    defer opt.deinit(gpa);
    var c = try Cfg.compute(gpa, &opt);
    defer c.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &c, vc);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

    var base_mem: [512]u8 = @splat(0);
    for (0..128) |i| {
        const val: f32 = @as(f32, @floatFromInt(i)) * 0.5 - 10.0;
        writeScalarMem(&base_mem, i * 4, .f32, @as(u32, @bitCast(val)));
    }

    const Case = struct { v1: u64, v2: u64, len: i32 };
    const cases = [_]Case{
        // Disjoint buffers across edge lengths
        .{ .v1 = 0, .v2 = 256, .len = 0 },
        .{ .v1 = 0, .v2 = 256, .len = 1 },
        .{ .v1 = 0, .v2 = 256, .len = 7 },
        .{ .v1 = 0, .v2 = 256, .len = 8 },
        .{ .v1 = 0, .v2 = 256, .len = 17 },
        .{ .v1 = 0, .v2 = 256, .len = 33 },
        // Exact alias `v1 == v2` -> MUST fall back cleanly to scalar!
        .{ .v1 = 0, .v2 = 0, .len = 19 },
        // Partial overlap `v2 == v1 + 4` and `v1 == v2 + 4` -> MUST fall back cleanly to scalar!
        .{ .v1 = 0, .v2 = 4, .len = 19 },
        .{ .v1 = 4, .v2 = 0, .len = 19 },
    };
    for (cases) |tc| {
        var mem_orig = base_mem;
        var mem_opt = base_mem;
        _ = evalVecSsa(&orig, &mem_orig, &.{ tc.v1, tc.v2, @as(u32, @bitCast(tc.len)) });
        _ = evalVecSsa(&opt, &mem_opt, &.{ tc.v1, tc.v2, @as(u32, @bitCast(tc.len)) });
        try testing.expectEqualSlices(u8, &mem_orig, &mem_opt);
    }
}

test "Wave F1: vec_loop countdown pointer-IV loops with C integer-promotion narrowing (bswap16_buf)" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 2,
        .has_vshift = true,
    };

    const buildBswap16 = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("bswap16_countdown", .{});
            errdefer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const dst0 = try f.addBlockParam(alloc, bb0, .ptr);
            const src0 = try f.addBlockParam(alloc, bb0, .ptr);
            const len0 = try f.addBlockParam(alloc, bb0, .i32);
            const c0 = try f.addIconst(alloc, bb0, .i32, 0);
            const c1 = try f.addIconst(alloc, bb0, .i32, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const c8 = try f.addIconst(alloc, bb0, .i32, 8);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ dst0, src0, len0 });

            // Header computes `len_next = len - 1` and branches on `len != 0` (exact C `while (len-- != 0)`).
            const dst = try f.addBlockParam(alloc, bb_hdr, .ptr);
            const src = try f.addBlockParam(alloc, bb_hdr, .ptr);
            const len = try f.addBlockParam(alloc, bb_hdr, .i32);
            const len_next = try f.appendInst(alloc, bb_hdr, .sub, .i32, .{ .bin = .{ .a = len, .b = c1 } });
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = len, .b = c0 } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            // Body: `*dst++ = @truncate((@as(i32, @intCast(*src++)) >> 8) | (@as(i32, @intCast(x)) << 8))`.
            const dst_next = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = c2 } });
            const src_next = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = c2 } });
            const x16 = try f.appendInst(alloc, bb_body, .load, .i16, .{ .load = .{ .ptr = src, .off = 0, .flags = MemFlags.fromAlign(2) } });
            const x32 = try f.appendInst(alloc, bb_body, .zext, .i32, .{ .un = .{ .a = x16 } });
            const hi = try f.appendInst(alloc, bb_body, .shr_s, .i32, .{ .bin = .{ .a = x32, .b = c8 } });
            const lo = try f.appendInst(alloc, bb_body, .shl, .i32, .{ .bin = .{ .a = x32, .b = c8 } });
            const swapped32 = try f.appendInst(alloc, bb_body, .bit_or, .i32, .{ .bin = .{ .a = hi, .b = lo } });
            const swapped16 = try f.appendInst(alloc, bb_body, .trunc, .i16, .{ .un = .{ .a = swapped32 } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = dst, .val = swapped16, .off = 0, .flags = MemFlags.fromAlign(2) } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ dst_next, src_next, len_next });

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }
    };

    var orig = try buildBswap16.build(gpa);
    defer orig.deinit(gpa);
    var opt = try buildBswap16.build(gpa);
    defer opt.deinit(gpa);
    var c = try Cfg.compute(gpa, &opt);
    defer c.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &c, vc);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

    var base_mem: [512]u8 = @splat(0);
    for (0..256) |i| {
        writeScalarMem(&base_mem, i * 2, .i16, @as(u16, @truncate(0x1234 +% i * 0x0103)));
    }

    const Case = struct { dst: u64, src: u64, len: i32 };
    const cases = [_]Case{
        .{ .dst = 0, .src = 256, .len = 0 },
        .{ .dst = 0, .src = 256, .len = 1 },
        .{ .dst = 0, .src = 256, .len = 15 },
        .{ .dst = 0, .src = 256, .len = 16 },
        .{ .dst = 0, .src = 256, .len = 17 },
        .{ .dst = 0, .src = 256, .len = 33 },
        .{ .dst = 0, .src = 256, .len = 67 },
        // In-place `dst == src`
        .{ .dst = 256, .src = 256, .len = 35 },
        // Overlapping `dst == src + 2` and `dst == src - 2`
        .{ .dst = 258, .src = 256, .len = 35 },
        .{ .dst = 254, .src = 256, .len = 35 },
    };
    for (cases) |tc| {
        var mem_orig = base_mem;
        var mem_opt = base_mem;
        _ = evalVecSsa(&orig, &mem_orig, &.{ tc.dst, tc.src, @as(u32, @bitCast(tc.len)) });
        _ = evalVecSsa(&opt, &mem_opt, &.{ tc.dst, tc.src, @as(u32, @bitCast(tc.len)) });
        try testing.expectEqualSlices(u8, &mem_orig, &mem_opt);
    }
}

test "Wave F1: vec_loop constant vshift_imm and loop-invariant vshift (bswap32 + flac_wasted_32/33)" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 2,
        .has_load_ext = true,
        .has_vshift = true,
    };

    // 1. Loop-invariant shift count with widened `sext` load (`i32 -> i64`, `flac_wasted_33` pattern).
    {
        const buildWasted33 = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("wasted33_vshift", .{});
                errdefer f.deinit(alloc);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const dst = try f.addBlockParam(alloc, bb0, .ptr);
                const src = try f.addBlockParam(alloc, bb0, .ptr);
                const shift = try f.addBlockParam(alloc, bb0, .i64);
                const len = try f.addBlockParam(alloc, bb0, .i32);
                const c0 = try f.addIconst(alloc, bb0, .i32, 0);
                const c1 = try f.addIconst(alloc, bb0, .i32, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

                const iv = try f.addBlockParam(alloc, bb_hdr, .i32);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = len } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const iv64 = try f.appendInst(alloc, bb_body, .sext, .i64, .{ .un = .{ .a = iv } });
                const off_s = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2 } });
                const ps = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = off_s } });
                const x32 = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = ps, .off = 0, .flags = MemFlags.fromAlign(4) } });
                const x64 = try f.appendInst(alloc, bb_body, .sext, .i64, .{ .un = .{ .a = x32 } });
                const shv = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = x64, .b = shift } });
                const off_d = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c3 } });
                const pd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off_d } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = shv, .off = 0, .flags = MemFlags.fromAlign(8) } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{next_iv});

                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };

        var orig = try buildWasted33.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildWasted33.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var base_mem: [512]u8 = @splat(0);
        for (0..32) |i| {
            const v: i32 = @as(i32, @intCast(i * 13)) - 100;
            writeScalarMem(&base_mem, 256 + i * 4, .i32, @as(u32, @bitCast(v)));
        }
        // Test shift amounts including 0, 5, 31, and unmasked 69 (must mask mod 64 == 5!).
        for ([_]u64{ 0, 5, 31, 69 }) |sh| {
            for ([_]i32{ 0, 3, 4, 9, 17 }) |len| {
                var mem_orig = base_mem;
                var mem_opt = base_mem;
                _ = evalVecSsa(&orig, &mem_orig, &.{ 0, 256, sh, @as(u32, @bitCast(len)) });
                _ = evalVecSsa(&opt, &mem_opt, &.{ 0, 256, sh, @as(u32, @bitCast(len)) });
                try testing.expectEqualSlices(u8, &mem_orig, &mem_opt);
            }
        }
    }

    // 2. Constant shifts (`vshift_imm`) in a 32-bit byte-swap DAG (`bswap_buf` pattern).
    {
        const buildBswap32 = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("bswap32_vshift_imm", .{});
                errdefer f.deinit(alloc);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const dst = try f.addBlockParam(alloc, bb0, .ptr);
                const src = try f.addBlockParam(alloc, bb0, .ptr);
                const len = try f.addBlockParam(alloc, bb0, .i32);
                const c0 = try f.addIconst(alloc, bb0, .i32, 0);
                const c1 = try f.addIconst(alloc, bb0, .i32, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                const c8 = try f.addIconst(alloc, bb0, .i32, 8);
                const c16 = try f.addIconst(alloc, bb0, .i32, 16);
                const m_ff00 = try f.addIconst(alloc, bb0, .i32, 0xff00);
                const m_00ff = try f.addIconst(alloc, bb0, .i32, 0x00ff);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

                const iv = try f.addBlockParam(alloc, bb_hdr, .i32);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = len } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const iv64 = try f.appendInst(alloc, bb_body, .sext, .i64, .{ .un = .{ .a = iv } });
                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2 } });
                const ps = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = off } });
                const x = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = ps, .off = 0, .flags = MemFlags.fromAlign(4) } });
                const s1 = try f.appendInst(alloc, bb_body, .bit_and, .i32, .{ .bin = .{ .a = try f.appendInst(alloc, bb_body, .shl, .i32, .{ .bin = .{ .a = x, .b = c8 } }), .b = m_ff00 } });
                const s2 = try f.appendInst(alloc, bb_body, .bit_and, .i32, .{ .bin = .{ .a = try f.appendInst(alloc, bb_body, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c8 } }), .b = m_00ff } });
                const lo_sw = try f.appendInst(alloc, bb_body, .shl, .i32, .{ .bin = .{ .a = try f.appendInst(alloc, bb_body, .bit_or, .i32, .{ .bin = .{ .a = s1, .b = s2 } }), .b = c16 } });
                const xhi = try f.appendInst(alloc, bb_body, .shr_u, .i32, .{ .bin = .{ .a = x, .b = c16 } });
                const h1 = try f.appendInst(alloc, bb_body, .bit_and, .i32, .{ .bin = .{ .a = try f.appendInst(alloc, bb_body, .shl, .i32, .{ .bin = .{ .a = xhi, .b = c8 } }), .b = m_ff00 } });
                const h2 = try f.appendInst(alloc, bb_body, .shr_u, .i32, .{ .bin = .{ .a = xhi, .b = c8 } });
                const res = try f.appendInst(alloc, bb_body, .bit_or, .i32, .{ .bin = .{ .a = lo_sw, .b = try f.appendInst(alloc, bb_body, .bit_or, .i32, .{ .bin = .{ .a = h1, .b = h2 } }) } });
                const pd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = res, .off = 0, .flags = MemFlags.fromAlign(4) } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{next_iv});

                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };

        var orig = try buildBswap32.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildBswap32.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var base_mem: [512]u8 = @splat(0);
        for (0..64) |i| {
            writeScalarMem(&base_mem, 256 + i * 4, .i32, @as(u32, @truncate(0x1122_3344 +% i * 0x0102_0304)));
        }
        for ([_]i32{ 0, 1, 7, 8, 9, 17, 33 }) |len| {
            var mem_orig = base_mem;
            var mem_opt = base_mem;
            _ = evalVecSsa(&orig, &mem_orig, &.{ 0, 256, @as(u32, @bitCast(len)) });
            _ = evalVecSsa(&opt, &mem_opt, &.{ 0, 256, @as(u32, @bitCast(len)) });
            try testing.expectEqualSlices(u8, &mem_orig, &mem_opt);
        }
    }
}

test "Wave F1: i16 shift counts 16..31 and negative counts match scalar eval (runtime + constant)" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 1,
        .has_vshift = true,
    };

    // Build `for (i = 0; i < len; ++i) dst[i] = op(src[i], sh)` over `.i16`.
    // When `const_sh` is non-null, `sh` is an `.iconst` in the entry block; otherwise it is a
    // loop-invariant `.i16` function parameter.
    const buildI16Shift = struct {
        fn build(alloc: std.mem.Allocator, shift_op: ir.Opcode, const_sh: ?u64) !Func {
            var f = Func.init("i16_shift_mask31", .{});
            errdefer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const dst = try f.addBlockParam(alloc, bb0, .ptr);
            const src = try f.addBlockParam(alloc, bb0, .ptr);
            const len = try f.addBlockParam(alloc, bb0, .i32);
            const sh_val = if (const_sh) |cv|
                try f.addIconst(alloc, bb0, .i16, cv)
            else
                try f.addBlockParam(alloc, bb0, .i16);
            const c0 = try f.addIconst(alloc, bb0, .i32, 0);
            const c1 = try f.addIconst(alloc, bb0, .i32, 1);
            const c_elem_sh = try f.addIconst(alloc, bb0, .i64, 1);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const iv = try f.addBlockParam(alloc, bb_hdr, .i32);
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = len } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            const iv64 = try f.appendInst(alloc, bb_body, .sext, .i64, .{ .un = .{ .a = iv } });
            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c_elem_sh } });
            const ps = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = off } });
            const x = try f.appendInst(alloc, bb_body, .load, .i16, .{ .load = .{ .ptr = ps, .off = 0, .flags = MemFlags.fromAlign(2) } });
            const y = try f.appendInst(alloc, bb_body, shift_op, .i16, .{ .bin = .{ .a = x, .b = sh_val } });
            const pd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = y, .off = 0, .flags = MemFlags.fromAlign(2) } });
            const next_iv = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{next_iv});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }
    };

    // Populate 32 `.i16` inputs at offset 128 including extreme negative (`0x8000`, `0xFFFF`,
    // `0xCAFE`) and positive (`0x7FFF`, `0x1234`, `0x0001`) values across both vector lanes
    // (`0..15`) and scalar tail (`16`).
    var base_mem: [256]u8 = @splat(0xAA);
    const sample_inputs = [_]u16{
        0x8000, 0x7FFF, 0xFFFF, 0x0001, 0xCAFE, 0x1234, 0x8001, 0x4000,
        0xBEEF, 0x0000, 0x9ABC, 0x5555, 0xAAAA, 0x00FF, 0xFF00, 0x8765,
        0x8000, 0x7FFF, 0xC001, 0x3FFF, 0xABCD, 0x0F0F, 0xF0F0, 0x0002,
    };
    for (sample_inputs, 0..) |v, i| {
        writeScalarMem(&base_mem, 128 + i * 2, .i16, v);
    }

    const shift_ops = [_]ir.Opcode{ .shl, .shr_u, .shr_s };

    // (a) Loop-invariant runtime shift counts including 16, 17, 31, and -16 (0xFFF0) with n = 17
    //     so both the 16-lane AVX2 vector body and the 1-element scalar tail execute.
    for (shift_ops) |op| {
        var orig = try buildI16Shift.build(gpa, op, null);
        defer orig.deinit(gpa);
        var opt = try buildI16Shift.build(gpa, op, null);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        for ([_]u16{ 0, 1, 5, 15, 16, 17, 31, 32, 37, 0xFFF0 }) |sh| {
            var mem_orig = base_mem;
            var mem_opt = base_mem;
            _ = evalVecSsa(&orig, &mem_orig, &.{ 0, 128, 17, sh });
            _ = evalVecSsa(&opt, &mem_opt, &.{ 0, 128, 17, sh });
            try testing.expectEqualSlices(u8, &mem_orig, &mem_opt);

            // Spot-check saturated counts (amt in 16..31) on both vector lane 0 and tail lane 16.
            if ((sh & 31) >= 16) {
                const expected_neg: u16 = if (op == .shr_s) 0xFFFF else 0x0000;
                const lane0 = std.mem.readInt(u16, mem_opt[0..2], .little); // src[0] = 0x8000
                const lane1 = std.mem.readInt(u16, mem_opt[2..4], .little); // src[1] = 0x7FFF
                const lane16 = std.mem.readInt(u16, mem_opt[32..34], .little); // src[16] = 0x8000 (tail)
                try testing.expectEqual(expected_neg, lane0);
                try testing.expectEqual(@as(u16, 0x0000), lane1);
                try testing.expectEqual(expected_neg, lane16);
            }
        }
    }

    // (b) Constant `.i16` shifts by 16 and 17 must NOT wrap mod-16: `validateVecExpr` must
    //     reject constant shifts whose masked count `(c & 31) >= 16`, preserving exact
    //     `0x0000` / `0xFFFF` results matching scalar `eval.zig`.
    for (shift_ops) |op| {
        for ([_]u64{ 16, 17 }) |const_sh| {
            var orig = try buildI16Shift.build(gpa, op, const_sh);
            defer orig.deinit(gpa);
            var opt = try buildI16Shift.build(gpa, op, const_sh);
            defer opt.deinit(gpa);
            var c = try Cfg.compute(gpa, &opt);
            defer c.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &c, vc);
            try verify_mod.verify(gpa, &opt);
            try testing.expectEqual(@as(u32, 0), st.maps_vectorized);

            var mem_orig = base_mem;
            var mem_opt = base_mem;
            _ = evalVecSsa(&orig, &mem_orig, &.{ 0, 128, 17 });
            _ = evalVecSsa(&opt, &mem_opt, &.{ 0, 128, 17 });
            try testing.expectEqualSlices(u8, &mem_orig, &mem_opt);

            const expected_neg: u16 = if (op == .shr_s) 0xFFFF else 0x0000;
            const lane0 = std.mem.readInt(u16, mem_opt[0..2], .little);
            const lane1 = std.mem.readInt(u16, mem_opt[2..4], .little);
            const lane16 = std.mem.readInt(u16, mem_opt[32..34], .little);
            try testing.expectEqual(expected_neg, lane0);
            try testing.expectEqual(@as(u16, 0x0000), lane1);
            try testing.expectEqual(expected_neg, lane16);
        }
    }
}

test "Wave F4: widened-compute + narrowing-store (vstore_trunc), bitmask-clamp folding, aux ptr IV & 4x4 v128 step-down" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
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
    };

    // 1. HEVC-style residual add with bitmask clamp diamond (`if (a & ~255) (~a >> 31) else a`),
    //    signed i32 IV + auxiliary pointer IV (`res += 2`) escaping out of the inner loop!
    //    Also test constant small bound `limit == 4` stepping down from `v256` to `v128`!
    const buildAddRes = struct {
        fn build(alloc: std.mem.Allocator, const_limit: ?u64, mask_bits: u32) !Func {
            var f = Func.init("f4_add_res", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .ptr); // return final `res` ptr to test escaping aux ptr IV!
            const bb0 = try f.addBlock(alloc);
            const hdr = try f.addBlock(alloc);
            const body = try f.addBlock(alloc);
            const bb_clip = try f.addBlock(alloc);
            const bb_pass = try f.addBlock(alloc);
            const bb_join = try f.addBlock(alloc);
            const exit_bb = try f.addBlock(alloc);

            const dst_p = try f.addBlockParam(alloc, bb0, .ptr);
            const res_p = try f.addBlockParam(alloc, bb0, .ptr);
            const len_param = try f.addBlockParam(alloc, bb0, .i32);
            const c0 = try f.addIconst(alloc, bb0, .i32, 0);
            const lim = if (const_limit) |cl| try f.addIconst(alloc, bb0, .i32, cl) else len_param;
            const c_mask_hi = try f.addIconst(alloc, bb0, .i32, @as(u32, ~((@as(u32, 1) << @intCast(mask_bits)) - 1)));
            _ = try f.addJmp(alloc, bb0, hdr, &.{ c0, res_p });

            const iv = try f.addBlockParam(alloc, hdr, .i32);
            const rptr = try f.addBlockParam(alloc, hdr, .ptr);
            const cond = try f.appendInst(alloc, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = lim } });
            _ = try f.addBrIf(alloc, hdr, cond, body, &.{}, exit_bb, &.{});

            const iv64 = try f.appendInst(alloc, body, .sext, .i64, .{ .un = .{ .a = iv } });
            const dst_off = if (mask_bits == 8) iv64 else blk: {
                const sh1 = try f.addIconst(alloc, body, .i64, 1);
                break :blk try f.appendInst(alloc, body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = sh1 } });
            };
            const dp = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = dst_off } });
            const r16 = try f.appendInst(alloc, body, .load, .i16, .{ .load = .{ .ptr = rptr, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
            const r32 = try f.appendInst(alloc, body, .sext, .i32, .{ .un = .{ .a = r16 } });
            const pix_ty: ir.ScalarType = if (mask_bits == 8) .i8 else .i16;
            const p_raw = try f.appendInst(alloc, body, .load, pix_ty, .{ .load = .{ .ptr = dp, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const p32 = try f.appendInst(alloc, body, .zext, .i32, .{ .un = .{ .a = p_raw } });
            const sum = try f.appendInst(alloc, body, .add, .i32, .{ .bin = .{ .a = p32, .b = r32 } });
            const oob_bits = try f.appendInst(alloc, body, .bit_and, .i32, .{ .bin = .{ .a = sum, .b = c_mask_hi } });
            const oob = try f.appendInst(alloc, body, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = oob_bits, .b = c0 } });
            if (mask_bits == 8) {
                _ = try f.addBrIf(alloc, body, oob, bb_clip, &.{}, bb_pass, &.{});
                const not_s = try f.appendInst(alloc, bb_clip, .bit_not, .i32, .{ .un = .{ .a = sum } });
                const c31 = try f.addIconst(alloc, bb_clip, .i32, 31);
                const fill = try f.appendInst(alloc, bb_clip, .shr_s, .i32, .{ .bin = .{ .a = not_s, .b = c31 } });
                const t_clip = try f.appendInst(alloc, bb_clip, .trunc, .i8, .{ .un = .{ .a = fill } });
                _ = try f.addJmp(alloc, bb_clip, bb_join, &.{t_clip});
                const t_pass = try f.appendInst(alloc, bb_pass, .trunc, .i8, .{ .un = .{ .a = sum } });
                _ = try f.addJmp(alloc, bb_pass, bb_join, &.{t_pass});
            } else {
                _ = try f.addBrIf(alloc, body, oob, bb_clip, &.{}, bb_join, &.{sum});
                const not_s = try f.appendInst(alloc, bb_clip, .bit_not, .i32, .{ .un = .{ .a = sum } });
                const c31 = try f.addIconst(alloc, bb_clip, .i32, 31);
                const fill = try f.appendInst(alloc, bb_clip, .shr_s, .i32, .{ .bin = .{ .a = not_s, .b = c31 } });
                const c_max = try f.addIconst(alloc, bb_clip, .i32, (@as(u32, 1) << @intCast(mask_bits)) - 1);
                const clamped = try f.appendInst(alloc, bb_clip, .bit_and, .i32, .{ .bin = .{ .a = fill, .b = c_max } });
                _ = try f.addJmp(alloc, bb_clip, bb_join, &.{clamped});
                _ = try f.appendInst(alloc, bb_pass, .unreach, .void, .{ .none = {} });
            }

            const j_param = try f.addBlockParam(alloc, bb_join, if (mask_bits == 8) .i8 else .i32);
            const st_val = if (mask_bits == 8) j_param else try f.appendInst(alloc, bb_join, .trunc, .i16, .{ .un = .{ .a = j_param } });
            _ = try f.appendInst(alloc, bb_join, .store, .void, .{ .store = .{ .ptr = dp, .val = st_val, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const c2 = try f.addIconst(alloc, bb_join, .i64, 2);
            const rptr_next = try f.appendInst(alloc, bb_join, .ptr_add, .ptr, .{ .bin = .{ .a = rptr, .b = c2 } });
            const c1 = try f.addIconst(alloc, bb_join, .i32, 1);
            const iv_next = try f.appendInst(alloc, bb_join, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_join, hdr, &.{ iv_next, rptr_next });

            _ = try f.addRet(alloc, exit_bb, &.{rptr});
            return f;
        }
    };

    // Test 8-bit dynamic, 10-bit dynamic, and 8-bit constant-4 (`v128` step-down!).
    const ResCase = struct { const_limit: ?u64, bits: u32, expect_v128: bool };
    for ([_]ResCase{
        .{ .const_limit = null, .bits = 8, .expect_v128 = false },
        .{ .const_limit = null, .bits = 10, .expect_v128 = false },
        .{ .const_limit = 4, .bits = 8, .expect_v128 = true },
    }) |rc| {
        var orig = try buildAddRes.build(gpa, rc.const_limit, rc.bits);
        defer orig.deinit(gpa);
        var opt = try buildAddRes.build(gpa, rc.const_limit, rc.bits);
        defer opt.deinit(gpa);

        _ = try simplify_cfg.run(gpa, &opt);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        _ = try gvn.run(gpa, &opt, &c);
        _ = try simplify_cfg.run(gpa, &opt);
        c.deinit(gpa);
        c = try Cfg.compute(gpa, &opt);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var saw_vstore_trunc = false;
        var saw_v128_store = false;
        for (opt.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = opt.instConst(iid);
                if (inst.op == .vstore_trunc) {
                    saw_vstore_trunc = true;
                    if (opt.instConst(inst.data.vstore_trunc.val).ty == .v128) saw_v128_store = true;
                }
            }
        }
        try testing.expect(saw_vstore_trunc);
        try testing.expectEqual(rc.expect_v128, saw_v128_store);

        // Seed memory with edge-case pixels & residuals (underflow, overflow, exact bounds, wrap).
        var base_mem: [512]u8 = @splat(0);
        for (0..64) |i| {
            if (rc.bits == 8) {
                base_mem[i] = @truncate((i * 37 + 13) & 0xFF);
            } else {
                std.mem.writeInt(u16, base_mem[i * 2 ..][0..2], @truncate((i * 197 + 11) & 0x3FF), .little);
            }
            const rv: i16 = switch (i % 6) {
                0 => -30000,
                1 => 30000,
                2 => -255,
                3 => 255,
                4 => -1,
                else => @as(i16, @intCast(i * 17)) - 400,
            };
            std.mem.writeInt(i16, base_mem[256 + i * 2 ..][0..2], rv, .little);
        }

        const test_lens = if (rc.const_limit != null) &[_]u64{4} else &[_]u64{ 0, 1, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33 };
        for (test_lens) |n| {
            // Disjoint buffers
            var m0 = base_mem;
            var m1 = base_mem;
            const r0 = evalVecSsa(&orig, &m0, &.{ 0, 256, n });
            const r1 = evalVecSsa(&opt, &m1, &.{ 0, 256, n });
            try testing.expectEqual(r0, r1);
            try testing.expectEqualSlices(u8, &m0, &m1);

            // Overlapping buffers (`res` overlaps `dst` at offset +4): runtime alias guard MUST preserve scalar parity!
            var mo0 = base_mem;
            var mo1 = base_mem;
            const ro0 = evalVecSsa(&orig, &mo0, &.{ 0, 4, n });
            const ro1 = evalVecSsa(&opt, &mo1, &.{ 0, 4, n });
            try testing.expectEqual(ro0, ro1);
            try testing.expectEqualSlices(u8, &mo0, &mo1);
        }
    }
}

test "Wave F4: reverse-stride loads & stores (vrev), aux -1 int IV, in-place reversal guard, and hoisted ptr-table loads" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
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
    };

    // 1. Reverse-stride `vector_fmul_reverse` pattern: `dst[i] = src0[i] * src1_end[-i]` (f32, signed i32 IV)
    //    AND adversarial in-place reversal `dst[i] = dst[len - 1 - i]` (`allow_same` MUST be false!).
    {
        const buildRevMul = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("f4_rev_mul", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                const bb0 = try f.addBlock(alloc);
                const hdr = try f.addBlock(alloc);
                const body = try f.addBlock(alloc);
                const exit_bb = try f.addBlock(alloc);

                const dst = try f.addBlockParam(alloc, bb0, .ptr);
                const src0 = try f.addBlockParam(alloc, bb0, .ptr);
                const src1_end = try f.addBlockParam(alloc, bb0, .ptr);
                const iv_start = try f.addBlockParam(alloc, bb0, .i32);
                const len = try f.addBlockParam(alloc, bb0, .i32);
                const c0 = try f.addIconst(alloc, bb0, .i32, 0);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                _ = try f.addJmp(alloc, bb0, hdr, &.{iv_start});

                const iv = try f.addBlockParam(alloc, hdr, .i32);
                const cond = try f.appendInst(alloc, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = len } });
                _ = try f.addBrIf(alloc, hdr, cond, body, &.{}, exit_bb, &.{});

                const iv64 = try f.appendInst(alloc, body, .sext, .i64, .{ .un = .{ .a = iv } });
                const fwd_off = try f.appendInst(alloc, body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2 } });
                const p0 = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = src0, .b = fwd_off } });
                const a = try f.appendInst(alloc, body, .load, .f32, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

                const neg_iv = try f.appendInst(alloc, body, .sub, .i32, .{ .bin = .{ .a = c0, .b = iv } });
                const neg64 = try f.appendInst(alloc, body, .sext, .i64, .{ .un = .{ .a = neg_iv } });
                const rev_off = try f.appendInst(alloc, body, .shl, .i64, .{ .bin = .{ .a = neg64, .b = c2 } });
                const p1 = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = src1_end, .b = rev_off } });
                const b = try f.appendInst(alloc, body, .load, .f32, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

                const prod = try f.appendInst(alloc, body, .fmul, .f32, .{ .bin = .{ .a = a, .b = b } });
                const pd = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = fwd_off } });
                _ = try f.appendInst(alloc, body, .store, .void, .{ .store = .{ .ptr = pd, .val = prod, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                const c1 = try f.addIconst(alloc, body, .i32, 1);
                const iv_next = try f.appendInst(alloc, body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, body, hdr, &.{iv_next});
                _ = try f.addRet(alloc, exit_bb, &.{});
                return f;
            }
        };

        var orig = try buildRevMul.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildRevMul.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var saw_vrev = false;
        for (opt.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (opt.instConst(iid).op == .vrev) saw_vrev = true;
            }
        }
        try testing.expect(saw_vrev);

        var base_mem: [1024]u8 = @splat(0);
        for (0..128) |i| {
            const v0: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 40)) * 0.25;
            const v1: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) + 3)) * 0.5;
            std.mem.writeInt(u32, base_mem[i * 4 ..][0..4], @bitCast(v0), .little);
            std.mem.writeInt(u32, base_mem[512 + i * 4 ..][0..4], @bitCast(v1), .little);
        }

        for ([_]u64{ 0, 1, 3, 7, 8, 9, 15, 16, 17, 33 }) |n| {
            const src1_end: u64 = if (n == 0) 512 else 512 + (n - 1) * 4;
            // Disjoint
            var m0 = base_mem;
            var m1 = base_mem;
            _ = evalVecSsa(&orig, &m0, &.{ 256, 0, src1_end, 0, n });
            _ = evalVecSsa(&opt, &m1, &.{ 256, 0, src1_end, 0, n });
            try testing.expectEqualSlices(u8, &m0, &m1);

            // In-place reversal overlap: `dst` == `src1` (`dst` forward, `src1_end` reverse over same bytes!)
            const inpl_end: u64 = if (n == 0) 0 else (n - 1) * 4;
            var mo0 = base_mem;
            var mo1 = base_mem;
            _ = evalVecSsa(&orig, &mo0, &.{ 0, 0, inpl_end, 0, n });
            _ = evalVecSsa(&opt, &mo1, &.{ 0, 0, inpl_end, 0, n });
            try testing.expectEqualSlices(u8, &mo0, &mo1);
        }
    }

    // 2. Dual-IV `vector_fmul_window` pattern: primary `i` (`-len..0`, step `+1`) + aux `j` (`len-1..0`, step `-1`),
    //    both forward AND reverse loads and stores, plus `j_in = INT32_MIN + 2` wraparound guard!
    {
        const buildWindow = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("f4_fmul_window", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                const bb0 = try f.addBlock(alloc);
                const hdr = try f.addBlock(alloc);
                const body = try f.addBlock(alloc);
                const exit_bb = try f.addBlock(alloc);

                const dst_mid = try f.addBlockParam(alloc, bb0, .ptr);
                const src0_mid = try f.addBlockParam(alloc, bb0, .ptr);
                const src1 = try f.addBlockParam(alloc, bb0, .ptr);
                const win_mid = try f.addBlockParam(alloc, bb0, .ptr);
                const i_init = try f.addBlockParam(alloc, bb0, .i32);
                const j_init = try f.addBlockParam(alloc, bb0, .i32);
                const c0 = try f.addIconst(alloc, bb0, .i32, 0);
                const c1 = try f.addIconst(alloc, bb0, .i32, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                _ = try f.addJmp(alloc, bb0, hdr, &.{ i_init, j_init });

                const i = try f.addBlockParam(alloc, hdr, .i32);
                const j = try f.addBlockParam(alloc, hdr, .i32);
                const cond = try f.appendInst(alloc, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = i, .b = c0 } });
                _ = try f.addBrIf(alloc, hdr, cond, body, &.{}, exit_bb, &.{});

                const i64_v = try f.appendInst(alloc, body, .sext, .i64, .{ .un = .{ .a = i } });
                const i_off = try f.appendInst(alloc, body, .shl, .i64, .{ .bin = .{ .a = i64_v, .b = c2 } });
                const j64_v = try f.appendInst(alloc, body, .sext, .i64, .{ .un = .{ .a = j } });
                const j_off = try f.appendInst(alloc, body, .shl, .i64, .{ .bin = .{ .a = j64_v, .b = c2 } });

                const s0 = try f.appendInst(alloc, body, .load, .f32, .{ .load = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = src0_mid, .b = i_off } }),
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(4),
                } });
                const s1 = try f.appendInst(alloc, body, .load, .f32, .{ .load = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = src1, .b = j_off } }),
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(4),
                } });
                const wi = try f.appendInst(alloc, body, .load, .f32, .{ .load = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = win_mid, .b = i_off } }),
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(4),
                } });
                const wj = try f.appendInst(alloc, body, .load, .f32, .{ .load = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = win_mid, .b = j_off } }),
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(4),
                } });

                const d0 = try f.appendInst(alloc, body, .fsub, .f32, .{ .bin = .{
                    .a = try f.appendInst(alloc, body, .fmul, .f32, .{ .bin = .{ .a = s0, .b = wj } }),
                    .b = try f.appendInst(alloc, body, .fmul, .f32, .{ .bin = .{ .a = s1, .b = wi } }),
                } });
                const d1 = try f.appendInst(alloc, body, .fadd, .f32, .{ .bin = .{
                    .a = try f.appendInst(alloc, body, .fmul, .f32, .{ .bin = .{ .a = s0, .b = wi } }),
                    .b = try f.appendInst(alloc, body, .fmul, .f32, .{ .bin = .{ .a = s1, .b = wj } }),
                } });

                _ = try f.appendInst(alloc, body, .store, .void, .{ .store = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_mid, .b = i_off } }),
                    .val = d0,
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(4),
                } });
                _ = try f.appendInst(alloc, body, .store, .void, .{ .store = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_mid, .b = j_off } }),
                    .val = d1,
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(4),
                } });

                const i_next = try f.appendInst(alloc, body, .add, .i32, .{ .bin = .{ .a = i, .b = c1 } });
                const j_next = try f.appendInst(alloc, body, .sub, .i32, .{ .bin = .{ .a = j, .b = c1 } });
                _ = try f.addJmp(alloc, body, hdr, &.{ i_next, j_next });
                _ = try f.addRet(alloc, exit_bb, &.{});
                return f;
            }
        };

        var orig = try buildWindow.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildWindow.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var base_mem: [2048]u8 = @splat(0);
        for (0..512) |k| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(k % 47)) - 23)) * 0.125;
            std.mem.writeInt(u32, base_mem[k * 4 ..][0..4], @bitCast(v), .little);
        }
        for ([_]i32{ 0, 1, 7, 8, 9, 16, 17, 25 }) |len| {
            const len_u: u64 = @intCast(len);
            const i_init: u64 = @as(u32, @bitCast(-len));
            const j_init: u64 = @as(u32, @bitCast(len - 1));
            var m0 = base_mem;
            var m1 = base_mem;
            _ = evalVecSsa(&orig, &m0, &.{ 1024 + len_u * 4, 0 + len_u * 4, 256, 512 + len_u * 4, i_init, j_init });
            _ = evalVecSsa(&opt, &m1, &.{ 1024 + len_u * 4, 0 + len_u * 4, 256, 512 + len_u * 4, i_init, j_init });
            try testing.expectEqualSlices(u8, &m0, &m1);
        }
    }

    // 3. Runtime-guarded hoisting of loop-invariant pointer-table loads (`in[0][i]`, `in[1][i]`,
    //    `out[0][i]`, `out[1][i]`) with `.vstore_trunc` (`i32 -> i16`) AND adversarial aliasing
    //    where `out[0]` overlaps the `&out[1]` table slot!
    {
        const buildPlanar = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("f4_planar_decorr", .{ .ptr_bits = 64, .endian = .little });
                errdefer f.deinit(alloc);
                const bb0 = try f.addBlock(alloc);
                const hdr = try f.addBlock(alloc);
                const body = try f.addBlock(alloc);
                const exit_bb = try f.addBlock(alloc);

                const out_tbl = try f.addBlockParam(alloc, bb0, .ptr);
                const in_tbl = try f.addBlockParam(alloc, bb0, .ptr);
                const len = try f.addBlockParam(alloc, bb0, .i32);
                const shift = try f.addBlockParam(alloc, bb0, .i32);
                const c0 = try f.addIconst(alloc, bb0, .i32, 0);
                const c8 = try f.addIconst(alloc, bb0, .i64, 8);
                const in1_slot = try f.appendInst(alloc, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_tbl, .b = c8 } });
                const out1_slot = try f.appendInst(alloc, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_tbl, .b = c8 } });
                _ = try f.addJmp(alloc, bb0, hdr, &.{c0});

                const iv = try f.addBlockParam(alloc, hdr, .i32);
                const cond = try f.appendInst(alloc, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = len } });
                _ = try f.addBrIf(alloc, hdr, cond, body, &.{}, exit_bb, &.{});

                const iv64 = try f.appendInst(alloc, body, .sext, .i64, .{ .un = .{ .a = iv } });
                const c2 = try f.addIconst(alloc, body, .i64, 2);
                const c1_64 = try f.addIconst(alloc, body, .i64, 1);
                const off4 = try f.appendInst(alloc, body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2 } });
                const off2 = try f.appendInst(alloc, body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c1_64 } });

                const in0_p = try f.appendInst(alloc, body, .load, .ptr, .{ .load = .{ .ptr = in_tbl, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const a = try f.appendInst(alloc, body, .load, .i32, .{ .load = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = in0_p, .b = off4 } }),
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(4),
                } });
                const in1_p = try f.appendInst(alloc, body, .load, .ptr, .{ .load = .{ .ptr = in1_slot, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const b = try f.appendInst(alloc, body, .load, .i32, .{ .load = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = in1_p, .b = off4 } }),
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(4),
                } });

                const out0_p = try f.appendInst(alloc, body, .load, .ptr, .{ .load = .{ .ptr = out_tbl, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const v0 = try f.appendInst(alloc, body, .trunc, .i16, .{ .un = .{
                    .a = try f.appendInst(alloc, body, .shl, .i32, .{ .bin = .{ .a = a, .b = shift } }),
                } });
                _ = try f.appendInst(alloc, body, .store, .void, .{ .store = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = out0_p, .b = off2 } }),
                    .val = v0,
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(2),
                } });

                // Second pointer-table load AFTER first store (matches real C planar loop IR!).
                const out1_p = try f.appendInst(alloc, body, .load, .ptr, .{ .load = .{ .ptr = out1_slot, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const diff = try f.appendInst(alloc, body, .sub, .i32, .{ .bin = .{ .a = a, .b = b } });
                const v1 = try f.appendInst(alloc, body, .trunc, .i16, .{ .un = .{
                    .a = try f.appendInst(alloc, body, .shl, .i32, .{ .bin = .{ .a = diff, .b = shift } }),
                } });
                _ = try f.appendInst(alloc, body, .store, .void, .{ .store = .{
                    .ptr = try f.appendInst(alloc, body, .ptr_add, .ptr, .{ .bin = .{ .a = out1_p, .b = off2 } }),
                    .val = v1,
                    .off = 0,
                    .flags = ir.MemFlags.fromAlign(2),
                } });

                const c1 = try f.addIconst(alloc, body, .i32, 1);
                const iv_next = try f.appendInst(alloc, body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, body, hdr, &.{iv_next});
                _ = try f.addRet(alloc, exit_bb, &.{});
                return f;
            }
        };

        var orig = try buildPlanar.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildPlanar.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        // Layout in 1024B memory:
        // [0..16): out_tbl = {512, 640}; [16..32): in_tbl = {64, 256}
        var base_mem: [1024]u8 = @splat(0);
        std.mem.writeInt(u64, base_mem[0..8], 512, .little);
        std.mem.writeInt(u64, base_mem[8..16], 640, .little);
        std.mem.writeInt(u64, base_mem[16..24], 64, .little);
        std.mem.writeInt(u64, base_mem[24..32], 256, .little);
        for (0..36) |k| {
            const av: i32 = @as(i32, @intCast(k * 71)) - 1000;
            const bv: i32 = @as(i32, @intCast(k * 29)) - 500;
            std.mem.writeInt(i32, base_mem[64 + k * 4 ..][0..4], av, .little);
            std.mem.writeInt(i32, base_mem[256 + k * 4 ..][0..4], bv, .little);
        }
        for ([_]u64{ 0, 1, 7, 8, 9, 16, 17, 33 }) |n| {
            var m0 = base_mem;
            var m1 = base_mem;
            _ = evalVecSsa(&orig, &m0, &.{ 0, 16, n, 3 });
            _ = evalVecSsa(&opt, &m1, &.{ 0, 16, n, 3 });
            try testing.expectEqualSlices(u8, &m0, &m1);
        }

        // Adversarial table-slot aliasing: `out[0]` points at offset `8` (`&out[1]`, bytes `[8..16)`!),
        // while `in_tbl` sits safely at `[40..56)` so `out[0][0..10]` (`[8..28)`) overlaps ONLY `&out[1]`.
        // On iter 0, `out[0][0] = 768` overwrites the low 16 bits of `out[1]` (`640 -> 768`),
        // redirecting subsequent `out[1][k]` writes to offset `768`. The runtime table-slot
        // disjointness guard MUST catch this overlap and fall back to scalar!
        var adv_mem = base_mem;
        std.mem.writeInt(u64, adv_mem[0..8], 8, .little);
        std.mem.writeInt(u64, adv_mem[40..48], 64, .little);
        std.mem.writeInt(u64, adv_mem[48..56], 256, .little);
        std.mem.writeInt(i32, adv_mem[64 + 0 * 4 ..][0..4], 768, .little);
        for (1..10) |k| {
            std.mem.writeInt(i32, adv_mem[64 + k * 4 ..][0..4], 0, .little);
        }
        var am0 = adv_mem;
        var am1 = adv_mem;
        _ = evalVecSsa(&orig, &am0, &.{ 0, 40, 10, 0 });
        _ = evalVecSsa(&opt, &am1, &.{ 0, 40, 10, 0 });
        try testing.expectEqualSlices(u8, &am0, &am1);
        // Confirm `out[1]` was indeed redirected to offset `768` (non-trivial write occurred!).
        try testing.expectEqual(@as(u64, 768), std.mem.readInt(u64, am1[8..16], .little));
    }
}

test "Wave F4 R1: licm cross-block load forwarding respects intervening vstore_trunc clobber" {
    const gpa = testing.allocator;

    // Dominating block `bb0` writes `[dst + 0]` (`0x11`), `[dst + 3]` (`0x33`), and `[dst + 4]` (`0x44`).
    // Intervening block `bb_write` executes `.vstore_trunc` (`v128 i32->i8` = 4 bytes `[dst + 0..4)`).
    // Post block `bb_join` reloads `[dst + 0]`, `[dst + 3]`, and `[dst + 4]`:
    // - `[dst + 0]` and `[dst + 3]` overlap `[dst + 0..4)` -> MUST NOT forward stale `bb0` bytes!
    // - `[dst + 4]` is strictly disjoint from `[dst + 0..4)` -> MAY forward `0x44` cleanly.
    const buildFn = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("f4_r1_licm_vstore_trunc_clobber", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i32);

            const bb0 = try f.addBlock(alloc);
            const bb_write = try f.addBlock(alloc);
            const bb_join = try f.addBlock(alloc);

            const dst = try f.addBlockParam(alloc, bb0, .ptr);
            const src = try f.addBlockParam(alloc, bb0, .ptr);
            const cond_i32 = try f.addBlockParam(alloc, bb0, .i32);

            const c0 = try f.addIconst(alloc, bb0, .i32, 0);
            const c_old0 = try f.addIconst(alloc, bb0, .i8, 0x11);
            const c_old3 = try f.addIconst(alloc, bb0, .i8, 0x33);
            const c_old4 = try f.addIconst(alloc, bb0, .i8, 0x44);
            _ = try f.appendInst(alloc, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = c_old0, .off = 0, .flags = MemFlags.fromAlign(1) } });
            _ = try f.appendInst(alloc, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = c_old3, .off = 3, .flags = MemFlags.fromAlign(1) } });
            _ = try f.appendInst(alloc, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = c_old4, .off = 4, .flags = MemFlags.fromAlign(1) } });
            const cond = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = cond_i32, .b = c0 } });
            _ = try f.addBrIf(alloc, bb0, cond, bb_write, &.{}, bb_join, &.{});

            // Intervening block: `vstore_trunc` overwrites `[dst + 0..4)` with 4 truncated bytes.
            const vec = try f.appendInst(alloc, bb_write, .load, .v128, .{ .load = .{ .ptr = src, .off = 0, .flags = MemFlags.fromAlign(4) } });
            _ = try f.appendInst(alloc, bb_write, .vstore_trunc, .void, .{ .vstore_trunc = .{
                .src_elem = .i32,
                .dst_elem = .i8,
                .flags = MemFlags.fromAlign(1),
                .ptr = dst,
                .val = vec,
                .off = 0,
            } });
            _ = try f.addJmp(alloc, bb_write, bb_join, &.{});

            // Post-join loads: `[dst+0]` and `[dst+3]` are clobbered; `[dst+4]` is disjoint.
            const ld0 = try f.appendInst(alloc, bb_join, .load, .i8, .{ .load = .{ .ptr = dst, .off = 0, .flags = MemFlags.fromAlign(1) } });
            const ld3 = try f.appendInst(alloc, bb_join, .load, .i8, .{ .load = .{ .ptr = dst, .off = 3, .flags = MemFlags.fromAlign(1) } });
            const ld4 = try f.appendInst(alloc, bb_join, .load, .i8, .{ .load = .{ .ptr = dst, .off = 4, .flags = MemFlags.fromAlign(1) } });
            const z0 = try f.appendInst(alloc, bb_join, .zext, .i32, .{ .un = .{ .a = ld0 } });
            const z3 = try f.appendInst(alloc, bb_join, .zext, .i32, .{ .un = .{ .a = ld3 } });
            const z4 = try f.appendInst(alloc, bb_join, .zext, .i32, .{ .un = .{ .a = ld4 } });
            const s8 = try f.addIconst(alloc, bb_join, .i32, 8);
            const s16 = try f.addIconst(alloc, bb_join, .i32, 16);
            const sh3 = try f.appendInst(alloc, bb_join, .shl, .i32, .{ .bin = .{ .a = z3, .b = s8 } });
            const sh4 = try f.appendInst(alloc, bb_join, .shl, .i32, .{ .bin = .{ .a = z4, .b = s16 } });
            const p03 = try f.appendInst(alloc, bb_join, .bit_or, .i32, .{ .bin = .{ .a = z0, .b = sh3 } });
            const packed_res = try f.appendInst(alloc, bb_join, .bit_or, .i32, .{ .bin = .{ .a = p03, .b = sh4 } });
            _ = try f.addRet(alloc, bb_join, &.{packed_res});
            return f;
        }
    };

    var f = try buildFn.build(gpa);
    defer f.deinit(gpa);
    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const stats = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    // Only `[dst + 4]` may be forwarded (`loads_forwarded <= 1`); `[dst + 0]` and `[dst + 3]`
    // MUST remain live loads because `bb_write`'s `.vstore_trunc` clobbers `[dst + 0..4)`.
    try testing.expectEqual(@as(u32, 1), stats.loads_forwarded);

    // Verify exact runtime semantics via `evalVecSsa`:
    // `src` at offset 64 holds 4 x i32 = { 0x1234_007A, 0x0000_0055, 0x0000_0066, 0xABCD_009E }.
    var mem: [128]u8 = @splat(0);
    std.mem.writeInt(i32, mem[64..68], 0x1234_007A, .little);
    std.mem.writeInt(i32, mem[68..72], 0x0000_0055, .little);
    std.mem.writeInt(i32, mem[72..76], 0x0000_0066, .little);
    std.mem.writeInt(i32, mem[76..80], @bitCast(@as(u32, 0xABCD_009E)), .little);

    // Path with `cond = 1`: `vstore_trunc` runs -> byte0 = 0x7A, byte3 = 0x9E, byte4 = 0x44.
    var m_taken = mem;
    const r_taken = evalVecSsa(&f, &m_taken, &.{ 0, 64, 1 });
    try testing.expectEqual(@as(u64, 0x0044_9E7A), r_taken);

    // Path with `cond = 0`: `vstore_trunc` skipped -> byte0 = 0x11, byte3 = 0x33, byte4 = 0x44.
    var m_skip = mem;
    const r_skip = evalVecSsa(&f, &m_skip, &.{ 0, 64, 0 });
    try testing.expectEqual(@as(u64, 0x0044_3311), r_skip);
}

test "Wave F5: same-address store-diamond sinking + nested clamp vectorization & soundness guards" {
    const gpa = testing.allocator;
    const t64 = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };

    // 1. Nested 2-level store-diamond clamp inside an 8-element counted loop:
    //    `for (j = 0..8) { x = sext(src[j]); if (x < -128) dst[j] = 0; else if (x > 127) dst[j] = 255; else dst[j] = trunc(x + 128); }`
    //    Must sink both store diamonds in `simplify_cfg`, sink `trunc` across both `select`s in `gvn`,
    //    and auto-vectorize in `vec_loop` with `.vload_ext` + `.vselect` + `.vstore_trunc`,
    //    producing bit-exact results across edge inputs and overlapping buffers!
    {
        var f = Func.init("f5_nested_store_diamond_clamp", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_lt = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_gt = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const src_p = try f.addBlockParam(gpa, bb0, .ptr);
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const n_p = try f.addBlockParam(gpa, bb0, .i32);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_m128 = try f.addIconst(gpa, bb0, .i32, @as(u32, @bitCast(@as(i32, -128))));
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0_32, dst_p, src_p });

        const j_p = try f.addBlockParam(gpa, bb_hdr, .i32);
        const d_iv = try f.addBlockParam(gpa, bb_hdr, .ptr);
        const s_iv = try f.addBlockParam(gpa, bb_hdr, .ptr);
        const cond_loop = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = j_p, .b = n_p } });
        _ = try f.addBrIf(gpa, bb_hdr, cond_loop, bb_body, &.{}, bb_exit, &.{});

        const v_i16 = try f.appendInst(gpa, bb_body, .load, .i16, .{ .load = .{ .ptr = s_iv, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        const v_i32 = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = v_i16 } });
        const is_lt = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = v_i32, .b = c_m128 } });
        _ = try f.addBrIf(gpa, bb_body, is_lt, bb_lt, &.{}, bb_mid, &.{});

        // Arm 1: `dst[0] = 0` (align=4 to test alignment min-preservation against align=1)
        const c0_8 = try f.addIconst(gpa, bb_lt, .i8, 0);
        _ = try f.appendInst(gpa, bb_lt, .store, .void, .{ .store = .{ .ptr = d_iv, .val = c0_8, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_lt, bb_join, &.{});

        // Nested diamond: `if (x > 127) dst[0] = 255 else dst[0] = trunc(x + 128)`
        const c127 = try f.addIconst(gpa, bb_mid, .i32, 127);
        const is_gt = try f.appendInst(gpa, bb_mid, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = v_i32, .b = c127 } });
        _ = try f.addBrIf(gpa, bb_mid, is_gt, bb_gt, &.{}, bb_else, &.{});

        const c255_8 = try f.addIconst(gpa, bb_gt, .i8, 255);
        _ = try f.appendInst(gpa, bb_gt, .store, .void, .{ .store = .{ .ptr = d_iv, .val = c255_8, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
        _ = try f.addJmp(gpa, bb_gt, bb_join, &.{});

        const c128 = try f.addIconst(gpa, bb_else, .i32, 128);
        const sum = try f.appendInst(gpa, bb_else, .add, .i32, .{ .bin = .{ .a = v_i32, .b = c128 } });
        const tr = try f.appendInst(gpa, bb_else, .trunc, .i8, .{ .un = .{ .a = sum } });
        _ = try f.appendInst(gpa, bb_else, .store, .void, .{ .store = .{ .ptr = d_iv, .val = tr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        _ = try f.addJmp(gpa, bb_else, bb_join, &.{});

        const c1_64 = try f.addIconst(gpa, bb_join, .i64, 1);
        const c2_64 = try f.addIconst(gpa, bb_join, .i64, 2);
        const c1_32 = try f.addIconst(gpa, bb_join, .i32, 1);
        const d_next = try f.appendInst(gpa, bb_join, .ptr_add, .ptr, .{ .bin = .{ .a = d_iv, .b = c1_64 } });
        const s_next = try f.appendInst(gpa, bb_join, .ptr_add, .ptr, .{ .bin = .{ .a = s_iv, .b = c2_64 } });
        const j_next = try f.appendInst(gpa, bb_join, .add, .i32, .{ .bin = .{ .a = j_p, .b = c1_32 } });
        _ = try f.addJmp(gpa, bb_join, bb_hdr, &.{ j_next, d_next, s_next });

        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);

        const sc = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(sc.if_converted >= 2);
        // Inner loop must have collapsed to 2 blocks (`bb_hdr` + merged `bb_body`), total 4 blocks.
        try testing.expectEqual(@as(usize, 4), f.blocks.items.len);

        // Verify alignment of sunk store is `@min(4, 2, 1) == 1`.
        var saw_sunk_store = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op == .store) {
                    try testing.expectEqual(@as(u32, 1), inst.data.store.flags.alignment());
                    saw_sunk_store = true;
                }
            }
        }
        try testing.expect(saw_sunk_store);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        const vc: vec_loop.VecConfig = .{
            .vec_bytes = 32,
            .unroll_factor = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_float_vec = true,
            .has_int_minmax = true,
            .has_load_ext = true,
            .has_vselect = true,
            .has_vshift = true,
            .has_store_trunc = true,
            .has_vrev = true,
        };
        const vs = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), vs.maps_vectorized);

        // Bit-exact runtime check via `evalVecSsa` across edge inputs and lengths `0, 1, 7, 8, 9, 17`.
        const inputs = [_]i16{ -32768, -129, -128, -127, -1, 0, 1, 126, 127, 128, 129, 32767, -200, 200, -50, 50, 42 };
        for ([_]usize{ 0, 1, 7, 8, 9, 17 }) |n| {
            var mem: [128]u8 = @splat(0xCC);
            for (0..n) |i| {
                std.mem.writeInt(i16, mem[i * 2 ..][0..2], inputs[i], .little);
            }
            _ = evalVecSsa(&f, &mem, &.{ 0, 64, n });
            for (0..n) |i| {
                const x: i32 = inputs[i];
                const expected: u8 = if (x < -128) 0 else if (x > 127) 255 else @intCast(x + 128);
                try testing.expectEqual(expected, mem[64 + i]);
            }
            // Untouched sentinel byte after `dst[n]`.
            try testing.expectEqual(@as(u8, 0xCC), mem[64 + n]);
        }
    }

    // 2. Soundness negative cases: triangle, mismatched ptr, mismatched off, mismatched ty, volatile, atomic.
    const NegKind = enum { triangle, diff_ptr, diff_off, diff_ty, volatile_store, atomic_store };
    for ([_]NegKind{ .triangle, .diff_ptr, .diff_off, .diff_ty, .volatile_store, .atomic_store }) |kind| {
        var f = Func.init("f5_store_diamond_reject", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = if (kind != .triangle) try f.addBlock(gpa) else ir.BlockId.none;
        const bb_j = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p0 = try f.addBlockParam(gpa, bb0, .ptr);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        if (kind == .triangle) {
            _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_j, &.{});
        } else {
            _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});
        }

        const ct = try f.addIconst(gpa, bb_t, .i8, 1);
        var fl_t = ir.MemFlags.fromAlign(1);
        if (kind == .volatile_store) fl_t.is_volatile = true;
        if (kind == .atomic_store) fl_t.is_atomic = true;
        _ = try f.appendInst(gpa, bb_t, .store, .void, .{ .store = .{ .ptr = p0, .val = ct, .off = 0, .flags = fl_t } });
        _ = try f.addJmp(gpa, bb_t, bb_j, &.{});

        if (kind != .triangle) {
            const cf = try f.addIconst(gpa, bb_f, if (kind == .diff_ty) .i16 else .i8, 2);
            _ = try f.appendInst(gpa, bb_f, .store, .void, .{ .store = .{
                .ptr = if (kind == .diff_ptr) p1 else p0,
                .val = cf,
                .off = if (kind == .diff_off) 1 else 0,
                .flags = ir.MemFlags.fromAlign(1),
            } });
            _ = try f.addJmp(gpa, bb_f, bb_j, &.{});
        }

        _ = try f.addRet(gpa, bb_j, &.{});
        try verify_mod.verify(gpa, &f);

        const sc = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), sc.if_converted);
    }
}

test "Wave F5: stride-2 interleaved 2-store vectorization (i32, i32->i16, i64, indexed f32, ptr-table & overlap)" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_vselect = true,
        .has_vshift = true,
        .has_store_trunc = true,
        .has_vrev = true,
        .has_vinterleave = true,
    };

    // 1. Pointer-IV stride-2 `i32` with hoisted pointer-table loads `in[0][i]`, `in[1][i]`
    //    (audio mid-side decorrelation shape: `a -= b >> 1; *s++ = (a + b) << sh; *s++ = a << sh;`).
    {
        const B = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                const t64_c = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
                var f = Func.init("f5_interleave_ms_i32", t64_c);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const out_p = try f.addBlockParam(alloc, bb0, .ptr);
                const in_tbl = try f.addBlockParam(alloc, bb0, .ptr);
                const len_p = try f.addBlockParam(alloc, bb0, .i32);
                const sh_p = try f.addBlockParam(alloc, bb0, .i32);

                const c0_32 = try f.addIconst(alloc, bb0, .i32, 0);
                const c8_64 = try f.addIconst(alloc, bb0, .i64, 8);
                const in1_slot = try f.appendInst(alloc, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_tbl, .b = c8_64 } });
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0_32, out_p });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i32);
                const s_iv = try f.addBlockParam(alloc, bb_hdr, .ptr);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = len_p } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const iv64 = try f.appendInst(alloc, bb_body, .sext, .i64, .{ .un = .{ .a = iv } });
                const c2_64 = try f.addIconst(alloc, bb_body, .i64, 2);
                const c4_64 = try f.addIconst(alloc, bb_body, .i64, 4);
                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2_64 } });
                const p_in0 = try f.appendInst(alloc, bb_body, .load, .ptr, .{ .load = .{ .ptr = in_tbl, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const p_a = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_in0, .b = off } });
                const a0 = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = p_a, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                const p_in1 = try f.appendInst(alloc, bb_body, .load, .ptr, .{ .load = .{ .ptr = in1_slot, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const p_b = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = p_in1, .b = off } });
                const b0 = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = p_b, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                const c1_32 = try f.addIconst(alloc, bb_body, .i32, 1);
                const b_shr = try f.appendInst(alloc, bb_body, .shr_s, .i32, .{ .bin = .{ .a = b0, .b = c1_32 } });
                const a1 = try f.appendInst(alloc, bb_body, .sub, .i32, .{ .bin = .{ .a = a0, .b = b_shr } });
                const ab = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = a1, .b = b0 } });
                const even_v = try f.appendInst(alloc, bb_body, .shl, .i32, .{ .bin = .{ .a = ab, .b = sh_p } });
                const odd_v = try f.appendInst(alloc, bb_body, .shl, .i32, .{ .bin = .{ .a = a1, .b = sh_p } });
                const s_odd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = s_iv, .b = c4_64 } });
                const s_next = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = s_iv, .b = c8_64 } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = s_iv, .val = even_v, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = s_odd, .val = odd_v, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                const iv_next = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1_32 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_next, s_next });
                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };
        var f = try B.build(gpa);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        var orig = try B.build(gpa);
        defer orig.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var saw_lo = false;
        var saw_hi = false;
        for (f.insts.items) |inst| {
            if (inst.op == .vinterleave_lo) saw_lo = true;
            if (inst.op == .vinterleave_hi) saw_hi = true;
        }
        try testing.expect(saw_lo and saw_hi);

        // Disjoint buffers across edge lengths `0, 1, 3, 7, 8, 9, 15, 16, 17, 33`.
        for ([_]usize{ 0, 1, 3, 7, 8, 9, 15, 16, 17, 33 }) |n| {
            var mem_ref: [1024]u8 = @splat(0xA5);
            std.mem.writeInt(u64, mem_ref[0..8], 64, .little); // in[0] -> offset 64
            std.mem.writeInt(u64, mem_ref[8..16], 256, .little); // in[1] -> offset 256
            for (0..n) |i| {
                const av: i32 = @intCast(@as(i64, @intCast(i)) * 17 - 100);
                const bv: i32 = @intCast(@as(i64, @intCast(i)) * -9 + 55);
                std.mem.writeInt(i32, mem_ref[64 + i * 4 ..][0..4], av, .little);
                std.mem.writeInt(i32, mem_ref[256 + i * 4 ..][0..4], bv, .little);
            }
            var mem_opt = mem_ref;
            _ = evalVecSsa(&orig, &mem_ref, &.{ 512, 0, n, 2 });
            _ = evalVecSsa(&f, &mem_opt, &.{ 512, 0, n, 2 });
            try testing.expectEqualSlices(u8, &mem_ref, &mem_opt);
        }

        // Aliasing case A: `out == in[0]` (stride-2 store MUST NOT treat same-base as safe in-place!).
        {
            var mem_ref: [1024]u8 = @splat(0x5A);
            std.mem.writeInt(u64, mem_ref[0..8], 64, .little);
            std.mem.writeInt(u64, mem_ref[8..16], 512, .little);
            for (0..20) |i| {
                std.mem.writeInt(i32, mem_ref[64 + i * 4 ..][0..4], @intCast(i * 3 + 1), .little);
                std.mem.writeInt(i32, mem_ref[512 + i * 4 ..][0..4], @as(i32, @intCast(i)) * 5 - 20, .little);
            }
            var mem_opt = mem_ref;
            _ = evalVecSsa(&orig, &mem_ref, &.{ 64, 0, 20, 1 });
            _ = evalVecSsa(&f, &mem_opt, &.{ 64, 0, 20, 1 });
            try testing.expectEqualSlices(u8, &mem_ref, &mem_opt);
        }

        // Aliasing case B: `out` overlaps the pointer table `in_tbl` at offset 128 (second half of stride-2 span!).
        // `out = 56`, `len = 18`: unit-stride span would be `[56, 128)` (disjoint from `in_tbl = [128, 144)`!),
        // whereas the TRUE stride-2 span is `[56, 200)` which clobbers `in_tbl[0]` at iteration `i = 9`!
        {
            var mem_ref: [1024]u8 = @splat(0);
            const tbl_off: usize = 128;
            std.mem.writeInt(u64, mem_ref[tbl_off..][0..8], 512, .little);
            std.mem.writeInt(u64, mem_ref[tbl_off + 8 ..][0..8], 768, .little);
            // Redirected `in[0] = 0` holds distinct sentinel `99` at index 10..17, while original `512` holds `11`.
            // At `i = 9`, `a0 = 0, b0 = 0` overwrites `in_tbl[0]` from `512` -> `0`; at `i = 10`, scalar reads `99`
            // from `mem[40]` while a broken hoisted-vector path would read `11` from `mem[552]`!
            for (10..18) |i| {
                std.mem.writeInt(i32, mem_ref[i * 4 ..][0..4], 99, .little);
                std.mem.writeInt(i32, mem_ref[512 + i * 4 ..][0..4], 11, .little);
            }
            // Keep `i = 10` writing `0` into `in_tbl[1]` (`mem[136..144]`)? Wait: at `i = 10`, `out` writes
            // `mem[136..144]` = `(a+b, a)` = `(99, 99)` -> keep `in_tbl[1]` redirected within bounds by using `0` for `i=10`
            // and `99` for `i=11..17`!
            std.mem.writeInt(i32, mem_ref[10 * 4 ..][0..4], 0, .little);
            std.mem.writeInt(i32, mem_ref[512 + 10 * 4 ..][0..4], 0, .little);
            var mem_opt = mem_ref;
            _ = evalVecSsa(&orig, &mem_ref, &.{ 56, tbl_off, 18, 0 });
            _ = evalVecSsa(&f, &mem_opt, &.{ 56, tbl_off, 18, 0 });
            try testing.expectEqualSlices(u8, &mem_ref, &mem_opt);
            // Confirm scalar actually observed the clobbered pointer-table slots (`a=99, b=99 -> a1=50, a1+b=149`, not `11`)!
            try testing.expectEqual(@as(i32, 149), std.mem.readInt(i32, mem_opt[56 + 11 * 8 ..][0..4], .little));
        }
    }

    // 2. Pointer-IV stride-2 narrowed `i32 -> i16` (`vinterleave_lo/hi` + `vstore_trunc`).
    {
        const B = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                const t64_c = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
                var f = Func.init("f5_interleave_ls_i16", t64_c);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const out_p = try f.addBlockParam(alloc, bb0, .ptr);
                const in0_p = try f.addBlockParam(alloc, bb0, .ptr);
                const in1_p = try f.addBlockParam(alloc, bb0, .ptr);
                const len_p = try f.addBlockParam(alloc, bb0, .i32);
                const sh_p = try f.addBlockParam(alloc, bb0, .i32);

                const c0_32 = try f.addIconst(alloc, bb0, .i32, 0);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0_32, out_p });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i32);
                const s_iv = try f.addBlockParam(alloc, bb_hdr, .ptr);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = iv, .b = len_p } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const iv64 = try f.appendInst(alloc, bb_body, .sext, .i64, .{ .un = .{ .a = iv } });
                const c2_64 = try f.addIconst(alloc, bb_body, .i64, 2);
                const c4_64 = try f.addIconst(alloc, bb_body, .i64, 4);
                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv64, .b = c2_64 } });
                const p_a = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = in0_p, .b = off } });
                const a0 = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = p_a, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                const p_b = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = in1_p, .b = off } });
                const b0 = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = p_b, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                const diff = try f.appendInst(alloc, bb_body, .sub, .i32, .{ .bin = .{ .a = a0, .b = b0 } });
                const ev32 = try f.appendInst(alloc, bb_body, .shl, .i32, .{ .bin = .{ .a = a0, .b = sh_p } });
                const od32 = try f.appendInst(alloc, bb_body, .shl, .i32, .{ .bin = .{ .a = diff, .b = sh_p } });
                const ev16 = try f.appendInst(alloc, bb_body, .trunc, .i16, .{ .un = .{ .a = ev32 } });
                const od16 = try f.appendInst(alloc, bb_body, .trunc, .i16, .{ .un = .{ .a = od32 } });
                const s_odd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = s_iv, .b = c2_64 } });
                const s_next = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = s_iv, .b = c4_64 } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = s_iv, .val = ev16, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = s_odd, .val = od16, .off = 0, .flags = ir.MemFlags.fromAlign(2) } });
                const c1_32 = try f.addIconst(alloc, bb_body, .i32, 1);
                const iv_next = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1_32 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_next, s_next });
                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };
        var f = try B.build(gpa);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        var orig = try B.build(gpa);
        defer orig.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var saw_vstore_trunc = false;
        var saw_vinterleave = false;
        for (f.insts.items) |inst| {
            if (inst.op == .vstore_trunc) saw_vstore_trunc = true;
            if (inst.op == .vinterleave_lo) saw_vinterleave = true;
        }
        try testing.expect(saw_vstore_trunc and saw_vinterleave);

        for ([_]usize{ 0, 1, 3, 7, 8, 9, 15, 16, 17, 33 }) |n| {
            var mem_ref: [1024]u8 = @splat(0x7E);
            for (0..n) |i| {
                const av: i32 = @intCast(@as(i64, @intCast(i)) * 1234 - 5000);
                const bv: i32 = @intCast(@as(i64, @intCast(i)) * -777 + 3000);
                std.mem.writeInt(i32, mem_ref[0 + i * 4 ..][0..4], av, .little);
                std.mem.writeInt(i32, mem_ref[256 + i * 4 ..][0..4], bv, .little);
            }
            var mem_opt = mem_ref;
            _ = evalVecSsa(&orig, &mem_ref, &.{ 512, 0, 256, n, 3 });
            _ = evalVecSsa(&f, &mem_opt, &.{ 512, 0, 256, n, 3 });
            try testing.expectEqualSlices(u8, &mem_ref, &mem_opt);
        }
    }

    // 3. Pointer-IV stride-2 `i64` (16-byte pointer IV step, `shift = 4`).
    {
        const B = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                const t64_c = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
                var f = Func.init("f5_interleave_i64", t64_c);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const out_p = try f.addBlockParam(alloc, bb0, .ptr);
                const a_p = try f.addBlockParam(alloc, bb0, .ptr);
                const b_p = try f.addBlockParam(alloc, bb0, .ptr);
                const len_p = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, out_p });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const s_iv = try f.addBlockParam(alloc, bb_hdr, .ptr);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = len_p } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const c3 = try f.addIconst(alloc, bb_body, .i64, 3);
                const c16 = try f.addIconst(alloc, bb_body, .i64, 16);
                const c1 = try f.addIconst(alloc, bb_body, .i64, 1);
                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
                const pa = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_p, .b = off } });
                const pb = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_p, .b = off } });
                const va = try f.appendInst(alloc, bb_body, .load, .i64, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const vb = try f.appendInst(alloc, bb_body, .load, .i64, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const sum = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = va, .b = vb } });
                const diff = try f.appendInst(alloc, bb_body, .sub, .i64, .{ .bin = .{ .a = va, .b = vb } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = s_iv, .val = sum, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = s_iv, .val = diff, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
                const s_next = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = s_iv, .b = c16 } });
                const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_next, s_next });
                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };
        var f = try B.build(gpa);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        var orig = try B.build(gpa);
        defer orig.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        for ([_]usize{ 0, 1, 3, 4, 5, 9 }) |n| {
            var mem_ref: [512]u8 = @splat(0xEE);
            for (0..n) |i| {
                std.mem.writeInt(i64, mem_ref[i * 8 ..][0..8], @intCast(@as(i64, @intCast(i)) * 100000 + 7), .little);
                std.mem.writeInt(i64, mem_ref[128 + i * 8 ..][0..8], @intCast(@as(i64, @intCast(i)) * -42 + 13), .little);
            }
            var mem_opt = mem_ref;
            _ = evalVecSsa(&orig, &mem_ref, &.{ 256, 0, 128, n });
            _ = evalVecSsa(&f, &mem_opt, &.{ 256, 0, 128, n });
            try testing.expectEqualSlices(u8, &mem_ref, &mem_opt);
        }
    }

    // 4. Indexed stride-2 `dst[2*i] = a[i]; dst[2*i + 1] = b[i]` (`f32`).
    {
        const B = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                const t64_c = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
                var f = Func.init("f5_interleave_indexed_f32", t64_c);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const dst_p = try f.addBlockParam(alloc, bb0, .ptr);
                const a_p = try f.addBlockParam(alloc, bb0, .ptr);
                const b_p = try f.addBlockParam(alloc, bb0, .ptr);
                const len_p = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = len_p } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const c2 = try f.addIconst(alloc, bb_body, .i64, 2);
                const c3 = try f.addIconst(alloc, bb_body, .i64, 3);
                const c1 = try f.addIconst(alloc, bb_body, .i64, 1);
                const off_in = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
                const pa = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_p, .b = off_in } });
                const pb = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_p, .b = off_in } });
                const va = try f.appendInst(alloc, bb_body, .load, .f32, .{ .load = .{ .ptr = pa, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                const vb = try f.appendInst(alloc, bb_body, .load, .f32, .{ .load = .{ .ptr = pb, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                const off_out = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
                const p_dst = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off_out } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = p_dst, .val = va, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = p_dst, .val = vb, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
                const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});
                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };
        var f = try B.build(gpa);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        var orig = try B.build(gpa);
        defer orig.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        for ([_]usize{ 0, 1, 7, 8, 9, 17 }) |n| {
            var mem_ref: [512]u8 = @splat(0x42);
            for (0..n) |i| {
                const fa: f32 = @as(f32, @floatFromInt(i)) * 1.5;
                const fb: f32 = @as(f32, @floatFromInt(i)) * -2.25;
                std.mem.writeInt(u32, mem_ref[i * 4 ..][0..4], @bitCast(fa), .little);
                std.mem.writeInt(u32, mem_ref[128 + i * 4 ..][0..4], @bitCast(fb), .little);
            }
            var mem_opt = mem_ref;
            _ = evalVecSsa(&orig, &mem_ref, &.{ 256, 0, 128, n });
            _ = evalVecSsa(&f, &mem_opt, &.{ 256, 0, 128, n });
            try testing.expectEqualSlices(u8, &mem_ref, &mem_opt);
        }
    }
}

test "Wave F5 R1: SLP live-out accumulator used directly as odd_val_id in subsequent stride-2 store_map" {
    const gpa = testing.allocator;
    const B = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            const t64_c = ir.TargetConfig{ .ptr_bits = 64, .endian = .little };
            var f = Func.init("f5_slp_to_interleave_odd_val", t64_c);
            errdefer f.deinit(alloc);

            const bb0 = try f.addBlock(alloc);
            const bb_l1_hdr = try f.addBlock(alloc);
            const bb_l1_body = try f.addBlock(alloc);
            const bb_mid = try f.addBlock(alloc);
            const bb_l2_hdr = try f.addBlock(alloc);
            const bb_l2_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const dst_p = try f.addBlockParam(alloc, bb0, .ptr);
            const src_p = try f.addBlockParam(alloc, bb0, .ptr);
            const len_p = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const c3 = try f.addIconst(alloc, bb0, .i64, 3);
            const c4 = try f.addIconst(alloc, bb0, .i64, 4);
            const f0 = try f.addFconst(alloc, bb0, .f64, 0);
            _ = try f.addJmp(alloc, bb0, bb_l1_hdr, &.{ c0, f0, f0 });

            // Loop 1: 2-lane f64 `.slp_accum` in `.iv_ult_limit` form (`iv1 < len1`, `iv1 += 2`)
            // with `exit_unique_pred == true` (`bb_mid` has sole pred `bb_l1_hdr`),
            // exporting live-out header accumulator `acc0`.
            const iv1 = try f.addBlockParam(alloc, bb_l1_hdr, .i64);
            const acc0 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const acc1 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const cond1 = try f.appendInst(alloc, bb_l1_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv1, .b = len_p } });
            _ = try f.addBrIf(alloc, bb_l1_hdr, cond1, bb_l1_body, &.{}, bb_mid, &.{});

            const sh1_0 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = c3 } });
            const p1_0 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = src_p, .b = sh1_0 } });
            const l1_0 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const nacc0 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = acc0, .b = l1_0 } });
            const idx1_1 = try f.appendInst(alloc, bb_l1_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c1 } });
            const sh1_1 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = idx1_1, .b = c3 } });
            const p1_1 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = src_p, .b = sh1_1 } });
            const l1_1 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const nacc1 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = acc1, .b = l1_1 } });
            const iv1_p2 = try f.appendInst(alloc, bb_l1_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c2 } });
            _ = try f.addJmp(alloc, bb_l1_body, bb_l1_hdr, &.{ iv1_p2, nacc0, nacc1 });

            _ = try f.addJmp(alloc, bb_mid, bb_l2_hdr, &.{c0});

            // Loop 2: stride-2 interleaved `.store_map`:
            //   dst[2*i]     = src[i]
            //   dst[2*i + 1] = acc0  (directly references Loop 1's header param `acc0` as `st.odd_val_id`)
            const iv2 = try f.addBlockParam(alloc, bb_l2_hdr, .i64);
            const cond2 = try f.appendInst(alloc, bb_l2_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv2, .b = len_p } });
            _ = try f.addBrIf(alloc, bb_l2_hdr, cond2, bb_l2_body, &.{}, bb_exit, &.{});

            const off_in = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = iv2, .b = c3 } });
            const p_src = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = src_p, .b = off_in } });
            const v_src = try f.appendInst(alloc, bb_l2_body, .load, .f64, .{ .load = .{ .ptr = p_src, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const off_out = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = iv2, .b = c4 } });
            const p_dst = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off_out } });
            _ = try f.appendInst(alloc, bb_l2_body, .store, .void, .{ .store = .{ .ptr = p_dst, .val = v_src, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            _ = try f.appendInst(alloc, bb_l2_body, .store, .void, .{ .store = .{ .ptr = p_dst, .val = acc0, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });
            const iv2_next = try f.appendInst(alloc, bb_l2_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1 } });
            _ = try f.addJmp(alloc, bb_l2_body, bb_l2_hdr, &.{iv2_next});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }
    };

    var orig = try B.build(gpa);
    defer orig.deinit(gpa);
    try verify_mod.verify(gpa, &orig);

    var opt = try B.build(gpa);
    defer opt.deinit(gpa);

    var cfg = try Cfg.compute(gpa, &opt);
    defer cfg.deinit(gpa);
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 16,
        .has_float_vec = true,
        .has_vinterleave = true,
    };
    const st = try vec_loop.run(gpa, &opt, &cfg, vc);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
    try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

    for ([_]usize{ 0, 1, 2, 3, 4, 5, 9 }) |n| {
        var mem_ref: [512]u8 = @splat(0x5A);
        for (0..16) |i| {
            const v: f64 = @as(f64, @floatFromInt(i + 1)) * 1.25 - 3.5;
            std.mem.writeInt(u64, mem_ref[i * 8 ..][0..8], @bitCast(v), .little);
        }
        var mem_opt = mem_ref;
        _ = evalVecSsa(&orig, &mem_ref, &.{ 128, 0, n });
        _ = evalVecSsa(&opt, &mem_opt, &.{ 128, 0, n });
        try testing.expectEqualSlices(u8, &mem_ref, &mem_opt);
    }
}

test "zest-o72: gvn folds vsplat(0) to vzero for integers and +0.0 while preserving non-zero and -0.0" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    var f = Func.init("o72_vsplat_zero_fold", t64);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const dst = try f.addBlockParam(gpa, bb0, .ptr);

    const z8 = try f.addIconst(gpa, bb0, .i8, 0);
    const nz8 = try f.addIconst(gpa, bb0, .i8, 0x2a);
    const pz32 = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, 0.0))));
    const nz32 = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, -0.0))));

    const sp_z8 = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .elem = .i8, .a = z8 } });
    const sp_nz8 = try f.appendInst(gpa, bb0, .vsplat, .v256, .{ .vsplat = .{ .elem = .i8, .a = nz8 } });
    const sp_pz32 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .f32, .a = pz32 } });
    const sp_nz32 = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .f32, .a = nz32 } });

    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = sp_z8, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = sp_nz8, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = sp_pz32, .off = 64, .flags = ir.MemFlags.fromAlign(1) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = sp_nz32, .off = 80, .flags = ir.MemFlags.fromAlign(1) } });
    _ = try f.addRet(gpa, bb0, &.{});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expectEqual(ir.Opcode.vzero, f.instConst(sp_z8).op);
    try testing.expectEqual(ir.Opcode.vsplat, f.instConst(sp_nz8).op);
    try testing.expectEqual(ir.Opcode.vzero, f.instConst(sp_pz32).op);
    try testing.expectEqual(ir.Opcode.vsplat, f.instConst(sp_nz32).op);
}

test "zest-o72: vec_loop sentinel-scan vectorizes rotated, unrotated, and ptr-IV byte loops with full alignment parity" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Rotated 1-block `mem.findSentinel` / `strlen` shape with loop-invariant sentinel.
    const RotatedBuilder = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("o72_sentinel_rotated", t64);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const sent = try f.addBlockParam(alloc, bb0, .i8);
            const ret_v = try f.addBlockParam(alloc, bb_exit, .i64);
            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);

            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const b0 = try f.appendInst(alloc, bb0, .load, .i8, .{ .load = .{ .ptr = base, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const ne0 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b0, .b = sent } });
            _ = try f.addBrIf(alloc, bb0, ne0, bb_hdr, &.{c0}, bb_exit, &.{c0});

            _ = try f.addRet(alloc, bb_exit, &.{ret_v});

            const c1 = try f.addIconst(alloc, bb_hdr, .i64, 1);
            const iv_next = try f.appendInst(alloc, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            const ptr = try f.appendInst(alloc, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = iv_next } });
            const b = try f.appendInst(alloc, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const ne = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = sent } });
            _ = try f.addBrIf(alloc, bb_hdr, ne, bb_hdr, &.{iv_next}, bb_exit, &.{iv_next});
            return f;
        }
    };

    // 2. Unrotated 2-block `while (p[i] != 0) i += 1;` shape.
    const UnrotatedBuilder = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("o72_sentinel_unrotated", t64);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const ret_v = try f.addBlockParam(alloc, bb_exit, .i64);

            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const ptr = try f.appendInst(alloc, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = iv } });
            const b = try f.appendInst(alloc, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const z = try f.addIconst(alloc, bb_hdr, .i8, 0);
            const ne = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = z } });
            _ = try f.addBrIf(alloc, bb_hdr, ne, bb_body, &.{}, bb_exit, &.{iv});

            const c1 = try f.addIconst(alloc, bb_body, .i64, 1);
            const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});

            _ = try f.addRet(alloc, bb_exit, &.{ret_v});
            return f;
        }
    };

    // 3. Pointer-IV `while (p.* != 0) p += 1; return p - start;` shape.
    const PtrIvBuilder = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("o72_sentinel_ptr_iv", t64);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const p = try f.addBlockParam(alloc, bb_hdr, .ptr);
            const end_p = try f.addBlockParam(alloc, bb_exit, .ptr);

            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{base});

            const b = try f.appendInst(alloc, bb_hdr, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const z = try f.addIconst(alloc, bb_hdr, .i8, 0);
            const ne = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = z } });
            const c1 = try f.addIconst(alloc, bb_hdr, .i64, 1);
            const p_next = try f.appendInst(alloc, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c1 } });
            _ = try f.addBrIf(alloc, bb_hdr, ne, bb_hdr, &.{p_next}, bb_exit, &.{p});

            const end_i = try f.appendInst(alloc, bb_exit, .ptr_to_int, .i64, .{ .un = .{ .a = end_p } });
            const base_i = try f.appendInst(alloc, bb_exit, .ptr_to_int, .i64, .{ .un = .{ .a = base } });
            const diff = try f.appendInst(alloc, bb_exit, .sub, .i64, .{ .bin = .{ .a = end_i, .b = base_i } });
            _ = try f.addRet(alloc, bb_exit, &.{diff});
            return f;
        }
    };

    for ([_]u8{ 16, 32 }) |vb| {
        const vc: vec_loop.VecConfig = .{ .vec_bytes = vb };
        // Rotated shape: test across alignments 0..31, lengths 0..65, and sentinels 0x00 & 0xFF!
        {
            var orig = try RotatedBuilder.build(gpa);
            defer orig.deinit(gpa);
            var opt = try RotatedBuilder.build(gpa);
            defer opt.deinit(gpa);
            var cfg = try Cfg.compute(gpa, &opt);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &cfg, vc);
            try verify_mod.verify(gpa, &opt);
            try testing.expectEqual(@as(u32, 1), st.loops_vectorized);

            var mem: [256]u8 = undefined;
            for ([_]u8{ 0x00, 0xFF, 'Z' }) |sentinel| {
                const fill: u8 = if (sentinel == 0xFF) 0xAA else 0xFF;
                for ([_]usize{ 0, 1, 7, 15, 16, 17, 31 }) |align_off| {
                    for ([_]usize{ 0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65 }) |len| {
                        // Put sentinel BEFORE start_ptr too to verify misalign masking!
                        @memset(&mem, sentinel);
                        @memset(mem[align_off .. align_off + len], fill);
                        mem[align_off + len] = sentinel;
                        const r_ref = evalVecSsa(&orig, &mem, &.{ align_off, sentinel });
                        const r_opt = evalVecSsa(&opt, &mem, &.{ align_off, sentinel });
                        try testing.expectEqual(r_ref, r_opt);
                        try testing.expectEqual(@as(u64, len), r_opt);
                    }
                }
            }
        }
        // Unrotated shape.
        {
            var orig = try UnrotatedBuilder.build(gpa);
            defer orig.deinit(gpa);
            var opt = try UnrotatedBuilder.build(gpa);
            defer opt.deinit(gpa);
            var cfg = try Cfg.compute(gpa, &opt);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &cfg, vc);
            try verify_mod.verify(gpa, &opt);
            try testing.expectEqual(@as(u32, 1), st.loops_vectorized);

            var mem: [256]u8 = undefined;
            for ([_]usize{ 0, 3, 15, 16, 31 }) |align_off| {
                for ([_]usize{ 0, 1, 15, 16, 31, 32, 64, 65 }) |len| {
                    @memset(&mem, 0);
                    @memset(mem[align_off .. align_off + len], 0xFF);
                    mem[align_off + len] = 0;
                    const r_ref = evalVecSsa(&orig, &mem, &.{align_off});
                    const r_opt = evalVecSsa(&opt, &mem, &.{align_off});
                    try testing.expectEqual(r_ref, r_opt);
                    try testing.expectEqual(@as(u64, len), r_opt);
                }
            }
        }
        // Pointer-IV shape.
        {
            var orig = try PtrIvBuilder.build(gpa);
            defer orig.deinit(gpa);
            var opt = try PtrIvBuilder.build(gpa);
            defer opt.deinit(gpa);
            var cfg = try Cfg.compute(gpa, &opt);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &cfg, vc);
            try verify_mod.verify(gpa, &opt);
            try testing.expectEqual(@as(u32, 1), st.loops_vectorized);

            var mem: [256]u8 = undefined;
            for ([_]usize{ 0, 5, 15, 16, 31 }) |align_off| {
                for ([_]usize{ 0, 1, 15, 16, 31, 32, 64, 65 }) |len| {
                    @memset(&mem, 0);
                    @memset(mem[align_off .. align_off + len], 'x');
                    mem[align_off + len] = 0;
                    const r_ref = evalVecSsa(&orig, &mem, &.{align_off});
                    const r_opt = evalVecSsa(&opt, &mem, &.{align_off});
                    try testing.expectEqual(r_ref, r_opt);
                    try testing.expectEqual(@as(u64, len), r_opt);
                }
            }
        }
    }

    // 4. Direct-use unrotated shape (pre-rotation `mem.findSentinel`: `exit_bb` directly uses `iv` without a block param).
    {
        const DirectExtBuilder = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("o72_sentinel_direct_ext", t64);
                try f.addRetType(alloc, .i64);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const base = try f.addBlockParam(alloc, bb0, .ptr);
                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);

                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

                const ptr = try f.appendInst(alloc, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = iv } });
                const b = try f.appendInst(alloc, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const z = try f.addIconst(alloc, bb_hdr, .i8, 0);
                const ne = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = z } });
                _ = try f.addBrIf(alloc, bb_hdr, ne, bb_body, &.{}, bb_exit, &.{});

                const c1 = try f.addIconst(alloc, bb_body, .i64, 1);
                const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});

                _ = try f.addRet(alloc, bb_exit, &.{iv});
                return f;
            }
        };
        for ([_]u8{ 16, 32 }) |vb| {
            var orig = try DirectExtBuilder.build(gpa);
            defer orig.deinit(gpa);
            var opt = try DirectExtBuilder.build(gpa);
            defer opt.deinit(gpa);
            var cfg = try Cfg.compute(gpa, &opt);
            defer cfg.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &cfg, .{ .vec_bytes = vb });
            try verify_mod.verify(gpa, &opt);
            try testing.expectEqual(@as(u32, 1), st.sentinel_scans_vectorized);
            var mem: [256]u8 = undefined;
            for ([_]usize{ 0, 1, 15, 16, 31 }) |align_off| {
                for ([_]usize{ 0, 1, 15, 16, 31, 32, 64, 65 }) |len| {
                    @memset(&mem, 0);
                    @memset(mem[align_off .. align_off + len], 'q');
                    mem[align_off + len] = 0;
                    const r_ref = evalVecSsa(&orig, &mem, &.{align_off});
                    const r_opt = evalVecSsa(&opt, &mem, &.{align_off});
                    try testing.expectEqual(r_ref, r_opt);
                    try testing.expectEqual(@as(u64, len), r_opt);
                }
            }
        }
    }

    // 5. Negative soundness guard: volatile load MUST NOT be vectorized.
    {
        var f = Func.init("o72_sentinel_volatile_neg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const ret_v = try f.addBlockParam(gpa, bb_exit, .i64);

        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = iv } });
        const b = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{
            .ptr = ptr,
            .off = 0,
            .flags = .{ .align_log2 = 0, .is_volatile = true },
        } });
        const z = try f.addIconst(gpa, bb_hdr, .i8, 0);
        const ne = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = z } });
        const c1 = try f.addIconst(gpa, bb_hdr, .i64, 1);
        const iv_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_hdr, ne, bb_hdr, &.{iv_next}, bb_exit, &.{iv});
        _ = try f.addRet(gpa, bb_exit, &.{ret_v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, .{ .vec_bytes = 32 });
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }
}

test "zest-o72 R1 regressions: sentinel->vectorized header live_exit_bb, SLP->sentinel InstId remap, and chained sentinel scans" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // R1 Defect 1: Sentinel scan L1 exits directly into an SLP loop header L2.header.
    // `vectorizeSlpLoop` replaces L2.header's scalar params with packed vectors and redirects
    // L1's exit edge to L2's `pack_bb`; L1 MUST read `live_exit_bb` from its live terminator.
    {
        const B = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("o72_r1_d1_sentinel_to_slp", t64);
                try f.addRetType(alloc, .i64);
                const bb0 = try f.addBlock(alloc);
                const bb_s_hdr = try f.addBlock(alloc);
                const bb_s_body = try f.addBlock(alloc);
                const bb_l2_hdr = try f.addBlock(alloc);
                const bb_l2_body = try f.addBlock(alloc);
                const bb_ret = try f.addBlock(alloc);

                const str_p = try f.addBlockParam(alloc, bb0, .ptr);
                const arr_p = try f.addBlockParam(alloc, bb0, .ptr);
                const arr_n = try f.addBlockParam(alloc, bb0, .i64);

                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                const f0 = try f.addFconst(alloc, bb0, .f64, 0);
                _ = try f.addJmp(alloc, bb0, bb_s_hdr, &.{c0});

                // L1: sentinel scan `while (str_p[i] != 0) i += 1;` -> directly jumps to L2 header!
                const iv1 = try f.addBlockParam(alloc, bb_s_hdr, .i64);
                const sp = try f.appendInst(alloc, bb_s_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = str_p, .b = iv1 } });
                const ch = try f.appendInst(alloc, bb_s_hdr, .load, .i8, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const z8 = try f.addIconst(alloc, bb_s_hdr, .i8, 0);
                const ne = try f.appendInst(alloc, bb_s_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = ch, .b = z8 } });
                _ = try f.addBrIf(alloc, bb_s_hdr, ne, bb_s_body, &.{}, bb_l2_hdr, &.{ c0, f0, f0 });

                const iv1_next = try f.appendInst(alloc, bb_s_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c1 } });
                _ = try f.addJmp(alloc, bb_s_body, bb_s_hdr, &.{iv1_next});

                // L2: 2-lane f64 SLP accumulator loop whose header is directly L1's exit_bb!
                const iv2 = try f.addBlockParam(alloc, bb_l2_hdr, .i64);
                const acc0 = try f.addBlockParam(alloc, bb_l2_hdr, .f64);
                const acc1 = try f.addBlockParam(alloc, bb_l2_hdr, .f64);
                const cond2 = try f.appendInst(alloc, bb_l2_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv2, .b = arr_n } });
                _ = try f.addBrIf(alloc, bb_l2_hdr, cond2, bb_l2_body, &.{}, bb_ret, &.{});

                const off0 = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = iv2, .b = c3 } });
                const p0 = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = arr_p, .b = off0 } });
                const ld0 = try f.appendInst(alloc, bb_l2_body, .load, .f64, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const a0_n = try f.appendInst(alloc, bb_l2_body, .fadd, .f64, .{ .bin = .{ .a = acc0, .b = ld0 } });
                const iv2_p1 = try f.appendInst(alloc, bb_l2_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1 } });
                const off1 = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = iv2_p1, .b = c3 } });
                const p1 = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = arr_p, .b = off1 } });
                const ld1 = try f.appendInst(alloc, bb_l2_body, .load, .f64, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const a1_n = try f.appendInst(alloc, bb_l2_body, .fadd, .f64, .{ .bin = .{ .a = acc1, .b = ld1 } });
                const iv2_p2 = try f.appendInst(alloc, bb_l2_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c2 } });
                _ = try f.addJmp(alloc, bb_l2_body, bb_l2_hdr, &.{ iv2_p2, a0_n, a1_n });

                const sum_f = try f.appendInst(alloc, bb_ret, .fadd, .f64, .{ .bin = .{ .a = acc0, .b = acc1 } });
                _ = try f.appendInst(alloc, bb_ret, .store, .void, .{ .store = .{ .ptr = arr_p, .val = sum_f, .off = 64, .flags = ir.MemFlags.fromAlign(8) } });
                const out_bits = try f.appendInst(alloc, bb_ret, .load, .i64, .{ .load = .{ .ptr = arr_p, .off = 64, .flags = ir.MemFlags.fromAlign(8) } });
                _ = try f.addRet(alloc, bb_ret, &.{out_bits});
                return f;
            }
        };
        var orig = try B.build(gpa);
        defer orig.deinit(gpa);
        try verify_mod.verify(gpa, &orig);

        var opt = try B.build(gpa);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{ .vec_bytes = 16, .has_float_vec = true });
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
        try testing.expectEqual(@as(u32, 1), st.sentinel_scans_vectorized);

        var mem: [256]u8 = @splat(0);
        @memset(mem[0..23], 'x');
        mem[23] = 0;
        for (0..4) |k| {
            const v: f64 = @floatFromInt(k + 10);
            std.mem.writeInt(u64, mem[64 + k * 8 ..][0..8], @bitCast(v), .little);
        }
        const r_ref = evalVecSsa(&orig, &mem, &.{ 0, 64, 4 });
        const r_opt = evalVecSsa(&opt, &mem, &.{ 0, 64, 4 });
        try testing.expectEqual(r_ref, r_opt);
        try testing.expectEqual(@as(u64, @bitCast(@as(f64, 10 + 11 + 12 + 13))), r_opt);
    }

    // R1 Defect 2: SLP accumulator loop L1 live-out `acc0` is passed as an `.invariant` exit arg
    // of a subsequent sentinel scan loop L2; `vectorizeSlpLoop` must remap L2's cached `InstId`.
    {
        const B = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("o72_r1_d2_slp_to_sentinel", t64);
                try f.addRetType(alloc, .i64);
                const bb0 = try f.addBlock(alloc);
                const bb_l1_hdr = try f.addBlock(alloc);
                const bb_l1_body = try f.addBlock(alloc);
                const bb_mid = try f.addBlock(alloc);
                const bb_s_hdr = try f.addBlock(alloc);
                const bb_s_body = try f.addBlock(alloc);
                const bb_ret = try f.addBlock(alloc);

                const arr_p = try f.addBlockParam(alloc, bb0, .ptr);
                const arr_n = try f.addBlockParam(alloc, bb0, .i64);
                const str_p = try f.addBlockParam(alloc, bb0, .ptr);

                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                const f0 = try f.addFconst(alloc, bb0, .f64, 0);
                _ = try f.addJmp(alloc, bb0, bb_l1_hdr, &.{ c0, f0, f0 });

                // L1: 2-lane f64 SLP loop exiting to unique-pred `bb_mid`, exporting live-out `acc0`.
                const iv1 = try f.addBlockParam(alloc, bb_l1_hdr, .i64);
                const acc0 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
                const acc1 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
                const cond1 = try f.appendInst(alloc, bb_l1_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv1, .b = arr_n } });
                _ = try f.addBrIf(alloc, bb_l1_hdr, cond1, bb_l1_body, &.{}, bb_mid, &.{});

                const off0 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = c3 } });
                const p0 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = arr_p, .b = off0 } });
                const ld0 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const a0_n = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = acc0, .b = ld0 } });
                const iv1_p1 = try f.appendInst(alloc, bb_l1_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c1 } });
                const off1 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = iv1_p1, .b = c3 } });
                const p1 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = arr_p, .b = off1 } });
                const ld1 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
                const a1_n = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = acc1, .b = ld1 } });
                const iv1_p2 = try f.appendInst(alloc, bb_l1_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c2 } });
                _ = try f.addJmp(alloc, bb_l1_body, bb_l1_hdr, &.{ iv1_p2, a0_n, a1_n });

                _ = try f.addJmp(alloc, bb_mid, bb_s_hdr, &.{c0});

                // L2: sentinel scan passing live-out `acc0` as an `.invariant` exit arg to `bb_ret`.
                const iv2 = try f.addBlockParam(alloc, bb_s_hdr, .i64);
                const sp = try f.appendInst(alloc, bb_s_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = str_p, .b = iv2 } });
                const ch = try f.appendInst(alloc, bb_s_hdr, .load, .i8, .{ .load = .{ .ptr = sp, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const z8 = try f.addIconst(alloc, bb_s_hdr, .i8, 0);
                const ne = try f.appendInst(alloc, bb_s_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = ch, .b = z8 } });
                _ = try f.addBrIf(alloc, bb_s_hdr, ne, bb_s_body, &.{}, bb_ret, &.{ iv2, acc0 });

                const iv2_next = try f.appendInst(alloc, bb_s_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1 } });
                _ = try f.addJmp(alloc, bb_s_body, bb_s_hdr, &.{iv2_next});

                const out_len = try f.addBlockParam(alloc, bb_ret, .i64);
                const out_acc_f = try f.addBlockParam(alloc, bb_ret, .f64);
                _ = try f.appendInst(alloc, bb_ret, .store, .void, .{ .store = .{ .ptr = arr_p, .val = out_acc_f, .off = 128, .flags = ir.MemFlags.fromAlign(8) } });
                const out_acc_bits = try f.appendInst(alloc, bb_ret, .load, .i64, .{ .load = .{ .ptr = arr_p, .off = 128, .flags = ir.MemFlags.fromAlign(8) } });
                const tot = try f.appendInst(alloc, bb_ret, .add, .i64, .{ .bin = .{ .a = out_len, .b = out_acc_bits } });
                _ = try f.addRet(alloc, bb_ret, &.{tot});
                return f;
            }
        };
        var orig = try B.build(gpa);
        defer orig.deinit(gpa);
        try verify_mod.verify(gpa, &orig);

        var opt = try B.build(gpa);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{ .vec_bytes = 16, .has_float_vec = true });
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
        try testing.expectEqual(@as(u32, 1), st.sentinel_scans_vectorized);

        var mem: [256]u8 = @splat(0);
        for (0..4) |k| {
            const v: f64 = @floatFromInt(k + 1);
            std.mem.writeInt(u64, mem[k * 8 ..][0..8], @bitCast(v), .little);
        }
        @memset(mem[64 .. 64 + 19], 'a');
        mem[64 + 19] = 0;
        const r_ref = evalVecSsa(&orig, &mem, &.{ 0, 4, 64 });
        const r_opt = evalVecSsa(&opt, &mem, &.{ 0, 4, 64 });
        try testing.expectEqual(r_ref, r_opt);
        try testing.expectEqual(@as(u64, 19 +% @as(u64, @bitCast(@as(f64, 1 + 3)))), r_opt);
    }

    // R1 Defect 3: Two chained sentinel scans where loop 1 has `has_ext_use_loaded_iv`
    // (both unrotated and rotated forms) and loop 2's `base_ptr` IS loop 1's `loaded_iv`!
    for ([_]bool{ false, true }) |rotated_l1| {
        const B = struct {
            fn build(alloc: std.mem.Allocator, rotated: bool) !Func {
                var f = Func.init("o72_r1_d3_chained_sentinel", t64);
                try f.addRetType(alloc, .i64);
                const bb0 = try f.addBlock(alloc);
                const bb_l1_hdr = try f.addBlock(alloc);
                const bb_l1_body = if (!rotated) try f.addBlock(alloc) else ir.BlockId.none;
                const bb_mid = try f.addBlock(alloc);
                const bb_l2_hdr = try f.addBlock(alloc);
                const bb_l2_body = try f.addBlock(alloc);
                const bb_ret = try f.addBlock(alloc);

                const base = try f.addBlockParam(alloc, bb0, .ptr);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                _ = try f.addJmp(alloc, bb0, bb_l1_hdr, &.{base});

                // L1: pointer-IV scan to ':' (either unrotated `p` or rotated `p_next = p + 1`),
                // exiting to `bb_mid` (unique pred `bb_l1_hdr`) so `has_ext_use_loaded_iv == true`.
                const p1 = try f.addBlockParam(alloc, bb_l1_hdr, .ptr);
                const colon = try f.addIconst(alloc, bb_l1_hdr, .i8, ':');
                const loaded_p1: ir.InstId = if (rotated) blk: {
                    const c1 = try f.addIconst(alloc, bb_l1_hdr, .i64, 1);
                    const p1_next = try f.appendInst(alloc, bb_l1_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = p1, .b = c1 } });
                    const b1 = try f.appendInst(alloc, bb_l1_hdr, .load, .i8, .{ .load = .{ .ptr = p1_next, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                    const ne1 = try f.appendInst(alloc, bb_l1_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b1, .b = colon } });
                    _ = try f.addBrIf(alloc, bb_l1_hdr, ne1, bb_l1_hdr, &.{p1_next}, bb_mid, &.{});
                    break :blk p1_next;
                } else blk: {
                    const b1 = try f.appendInst(alloc, bb_l1_hdr, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                    const ne1 = try f.appendInst(alloc, bb_l1_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b1, .b = colon } });
                    _ = try f.addBrIf(alloc, bb_l1_hdr, ne1, bb_l1_body, &.{}, bb_mid, &.{});
                    const c1 = try f.addIconst(alloc, bb_l1_body, .i64, 1);
                    const p1_next = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = p1, .b = c1 } });
                    _ = try f.addJmp(alloc, bb_l1_body, bb_l1_hdr, &.{p1_next});
                    break :blk p1;
                };

                _ = try f.addJmp(alloc, bb_mid, bb_l2_hdr, &.{c0});

                // L2: index-IV scan from `loaded_p1` to '\0'!
                const iv2 = try f.addBlockParam(alloc, bb_l2_hdr, .i64);
                const p2 = try f.appendInst(alloc, bb_l2_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = loaded_p1, .b = iv2 } });
                const b2 = try f.appendInst(alloc, bb_l2_hdr, .load, .i8, .{ .load = .{ .ptr = p2, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
                const z8 = try f.addIconst(alloc, bb_l2_hdr, .i8, 0);
                const ne2 = try f.appendInst(alloc, bb_l2_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b2, .b = z8 } });
                _ = try f.addBrIf(alloc, bb_l2_hdr, ne2, bb_l2_body, &.{}, bb_ret, &.{iv2});

                const c1_2 = try f.addIconst(alloc, bb_l2_body, .i64, 1);
                const iv2_next = try f.appendInst(alloc, bb_l2_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1_2 } });
                _ = try f.addJmp(alloc, bb_l2_body, bb_l2_hdr, &.{iv2_next});

                const out_len = try f.addBlockParam(alloc, bb_ret, .i64);
                _ = try f.addRet(alloc, bb_ret, &.{out_len});
                return f;
            }
        };
        var orig = try B.build(gpa, rotated_l1);
        defer orig.deinit(gpa);
        try verify_mod.verify(gpa, &orig);

        var opt = try B.build(gpa, rotated_l1);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{ .vec_bytes = 32 });
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 2), st.sentinel_scans_vectorized);

        // String: 20 'a's, ':', 15 'b's, '\0' -> length from ':' to '\0' is 16 (not 36!).
        var mem: [128]u8 = @splat(0);
        @memset(mem[0..20], 'a');
        mem[20] = ':';
        @memset(mem[21..36], 'b');
        mem[36] = 0;
        const r_ref = evalVecSsa(&orig, &mem, &.{0});
        const r_opt = evalVecSsa(&opt, &mem, &.{0});
        try testing.expectEqual(r_ref, r_opt);
        try testing.expectEqual(@as(u64, 16), r_opt);
    }
}
